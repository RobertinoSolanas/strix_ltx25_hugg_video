"""Local browser front end for the app (everything stays on this machine).

A stdlib `http.server` that
  * serves a single-page UI,
  * proxies the handful of engine calls the UI needs (so no CORS, no tokens,
    nothing but 127.0.0.1),
  * runs renders in worker threads and exposes progress as plain JSON.

By default it binds 127.0.0.1: there are no accounts here, and a render costs the
whole machine. `--lan` binds 0.0.0.0 and arms a shared token (`authorized()`),
which every non-loopback request must present as `?token=`, `X-Auth-Token` or the
`ltx25` cookie that a tokened page view sets - that cookie is what lets
thumbnails, audio and video tags load afterwards. Loopback is always exempt, so
the machine's own user can never be locked out.
"""

from __future__ import annotations

import hmac
import json
import mimetypes
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib import parse

from . import config, engine as eng, modelzoo, specs
from .comfy import Comfy, ComfyError
from .render import (RenderError, adopt_audio_length as apply_audio_length,
                     apply_image_sizing, render)

STATIC = Path(__file__).resolve().parent / "static"


# ---------------------------------------------------------------------- job store


@dataclass
class Job:
    id: str
    spec: specs.RenderSpec
    label: str
    state: str = "queued"  # queued | running | done | error | cancelled
    progress: float = 0.0
    message: str = ""
    log: list[str] = field(default_factory=list)
    file: str = ""
    strip: str = ""
    started: float = field(default_factory=time.time)
    finished: float = 0.0
    error: str = ""
    meta: dict = field(default_factory=dict)
    # speech not yet synthesised: {"text":…, "voice":…, "language":…}. The job does
    # it on its own thread so the browser gets an answer and live progress.
    pending_say: dict | None = None

    def public(self) -> dict:
        return {
            "id": self.id, "label": self.label, "state": self.state,
            "progress": round(self.progress, 4), "message": self.message,
            "file": self.file, "strip": self.strip, "error": self.error,
            "seconds": round((self.finished or time.time()) - self.started, 1),
            "mode": self.spec.mode, "prompt": self.spec.prompt,
            "size": f"{self.spec.width}x{self.spec.height}",
            "frames": self.spec.frames, "fps": self.spec.fps,
            "seconds_clip": round(self.spec.real_seconds, 2), "seed": self.spec.seed,
            "audio": self.spec.audio, "preset": self.spec.preset,
            "refine": self.spec.refine and self.spec.mode != "flf2v",
            "audio_source": self.spec.audio_source or "",
            "audio_seconds": self.spec.audio_length or 0,
            "meta": self.meta,
        }


class Jobs:
    def __init__(self) -> None:
        self.items: "dict[str, Job]" = {}
        self.lock = threading.Lock()

    def submit(self, spec: specs.RenderSpec, host: str, label: str,
               strip: bool = True, pending_say: dict | None = None) -> Job:
        job = Job(id=uuid.uuid4().hex[:8], spec=spec, label=label, pending_say=pending_say)
        with self.lock:
            self.items[job.id] = job
        t = threading.Thread(target=self._run, args=(job, host, strip), daemon=True)
        t.start()
        return job

    def _run(self, job: Job, host: str, strip: bool) -> None:
        job.state, job.message = "running", "starting"

        def say(msg: str) -> None:
            if not msg:
                return
            job.message = msg[:200]
            stamp = time.strftime("%H:%M:%S")
            if msg.startswith("step "):
                try:
                    a, b = msg.split()[1].split("/")
                    job.progress = min(0.99, float(a) / max(float(b), 1))
                except Exception:
                    pass
            elif msg.startswith("done"):
                job.progress = 1.0
            job.log.append(f"{stamp} {msg}"[:300])
            del job.log[:-400]

        try:
            if job.pending_say:
                from . import tts
                text = job.pending_say.get("text") or ""
                say(f"synthesising speech ({job.pending_say.get('voice') or 'default voice'})…")
                wav = tts.synthesize(text, tts.tmp_dir_path(),
                                     voice=job.pending_say.get("voice"),
                                     language=job.pending_say.get("language"),
                                     on_status=say)
                job.spec.audio_source = str(wav)
                job.log.append(f"voice audio -> {wav} ({tts.duration(wav):.2f}s)")
                apply_audio_length(job.spec)
            # keep a floor: a render started onto a starved machine wedges this GPU,
            # and the browser gives no clue what else is running
            res = render(job.spec, host=host, auto_start=True, progress=say,
                         min_free_gib=12.0, make_strip=strip)
            job.file = str(res.path) if res.path else ""
            job.strip = str(res.strip) if res.strip else ""
            job.meta = res.meta
            job.state = "done" if res.ok else "error"
            job.progress = 1.0
            job.message = (res.probe.describe() if res.probe and res.probe.ok else
                           "gate: " + "; ".join(res.probe.problems if res.probe else ["no output"]))
        except (RenderError, ComfyError) as e:
            job.state, job.error = "error", str(e)
            job.message = "failed"
            job.log.append("ERROR " + str(e)[:500])
        except Exception as e:  # pragma: no cover - defensive
            job.state, job.error = "error", f"{e.__class__.__name__}: {e}"
            job.log.append(traceback.format_exc()[-1500:])
        finally:
            job.finished = time.time()

    def ordered(self) -> list[Job]:
        with self.lock:
            return sorted(self.items.values(), key=lambda j: j.started, reverse=True)

    def get(self, jid: str) -> Job | None:
        with self.lock:
            return self.items.get(jid)


JOBS = Jobs()


# ------------------------------------------------------------------------ handlers


def _safe_file(rel: str, roots: list[Path]) -> Path | None:
    p = Path(parse.unquote(rel)).expanduser().resolve()
    for r in roots:
        try:
            p.relative_to(r.resolve())
        except ValueError:
            continue
        if p.is_file():
            return p
    return None


def spec_from_payload(b: dict) -> tuple[specs.RenderSpec, dict | None]:
    """Turn a browser request into a RenderSpec (+ pending speech), or ValueError.

    Kept separate from the HTTP handler so the rules are testable.
    """
    mode = b.get("mode") or "t2v"
    if mode not in ("t2v", "i2v", "flf2v", "a2v"):
        raise ValueError(f"unknown mode {mode!r}")

    over = {}
    if b.get("size"):
        w, h = specs.parse_size(str(b["size"]))
        over.update(width=w, height=h)
    if b.get("megapixels"):
        over["megapixels"] = float(b["megapixels"])
    if b.get("fps"):
        over["fps"] = int(b["fps"])
    if b.get("refine_steps"):
        over["refine_steps"] = int(b["refine_steps"])

    s = specs.build(b.get("preset") or "standard", **over)
    s.mode = mode
    s.prompt = (b.get("prompt") or "").strip()
    s.negative = b.get("negative") or specs.NEGATIVE_DEFAULT
    s.specified_seconds = bool(b.get("seconds"))
    s.seconds = float(b.get("seconds") or 5)
    s.seed = int(b.get("seed") if b.get("seed") not in (None, "") else 42)
    s.audio = bool(b.get("audio", True))
    s.refine = bool(b.get("refine", True)) if mode != "flf2v" else False
    if mode in ("i2v", "flf2v", "a2v"):
        s.image = b.get("image_path")
    if mode == "flf2v":
        s.last_frame = b.get("last_frame_path")
        if not s.last_frame:
            raise ValueError("first+last mode needs a last frame too")
    if mode in ("i2v", "flf2v") and not s.image:
        raise ValueError("this mode needs a start image")

    # A2V has no last-frame guide in the official workflow: accepting it and then
    # ignoring it would silently render something different from what was asked.
    if mode == "a2v" and b.get("last_frame_path"):
        raise ValueError("voice mode takes one start frame only - a last frame is not "
                         "part of the audio-driven pipeline (use first+last mode, which "
                         "generates its own audio, or keep one start frame plus voice)")

    pending_say = None
    if mode == "a2v":
        text = (b.get("say") or "").strip()
        audio_path = b.get("audio_path")
        if text and audio_path:
            raise ValueError("choose one: drop an audio file, or type text to speak")
        if not text and not audio_path:
            raise ValueError("audio mode needs an audio file or text to speak")
        s.audio_start = float(b.get("audio_start") or 0)
        if b.get("audio_duration"):
            s.audio_duration = float(b["audio_duration"])
        if audio_path:
            s.audio_source = audio_path
            if not Path(audio_path).is_file():
                raise ValueError(f"audio file not found: {audio_path}")
            apply_audio_length(s)
        else:
            # synthesised in the job thread; length is unknown until then
            pending_say = {"text": text, "voice": b.get("voice") or None,
                           "language": b.get("language") or None}
            s.audio_source = None
    if not b.get("size"):
        apply_image_sizing(s)
    if not s.prompt:
        raise ValueError("the prompt is empty - describe the shot")
    return s, pending_say


# Test hook: force the token check even for loopback clients.
REQUIRE_TOKEN_FOR_LOOPBACK = False
LOOPBACK = {"127.0.0.1", "::1", "localhost"}


def authorized(client_ip: str, provided: str | None, required: str | None) -> bool:
    """Is this request allowed?

    Loopback is always allowed - the machine's own user must never be locked out
    by a token they cannot see. Anyone else needs the shared token when one is
    configured. Compared with compare_digest so a guess cannot be timed.
    """
    if not required:
        return True
    if client_ip in LOOPBACK and not REQUIRE_TOKEN_FOR_LOOPBACK:
        return True
    return bool(provided) and hmac.compare_digest(str(provided), str(required))


def new_token(nbytes: int = 16) -> str:
    return secrets.token_urlsafe(nbytes)[:22]


class Handler(BaseHTTPRequestHandler):
    host: str = config.DEFAULT_HOST
    token: str | None = None
    server_version = "ltx25/1.0"

    # --------------------------------------------------------------- plumbing

    def log_message(self, fmt: str, *args) -> None:  # quieter console
        if getattr(self.server, "verbose", False):
            super().log_message(fmt, *args)

    def _send(self, code: int, body: bytes, ctype: str = "application/json",
              extra: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(body)
        except BrokenPipeError:
            pass

    def json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj).encode())

    # ------------------------------------------------------------ access control
    def _provided_token(self) -> str | None:
        q = parse.parse_qs(parse.urlparse(self.path).query)
        if q.get("token"):
            return q["token"][0]
        hdr = self.headers.get("X-Auth-Token")
        if hdr:
            return hdr.strip()
        cookie = self.headers.get("Cookie", "")
        for part in cookie.split(";"):
            k, _, v = part.strip().partition("=")
            if k == "ltx25":
                return v
        return None

    def _guard(self) -> bool:
        """False (and a 401 already sent) when the caller may not use this server."""
        if authorized(self.client_address[0], self._provided_token(), self.token):
            return True
        if "text/html" in (self.headers.get("Accept") or ""):
            return self._token_page()
        self._send(401, json.dumps({
            "error": "this front end is reachable from the local network and needs the "
                     "token shown in the terminal that started it",
            "hint": "open http://<host>:<port>/?token=<token> once; a cookie is set "
                    "afterwards so images and audio load too",
        }).encode(), extra={"WWW-Authenticate": 'Bearer realm="ltx25"'})
        return False

    def _token_page(self) -> bool:
        """A minimal sign-in page so another device can paste the token once."""
        page = b"""<!doctype html><meta charset=utf-8>
<title>ltx25 - token required</title>
<style>body{background:#0c0e12;color:#e8ecf4;font:15px system-ui;display:grid;place-items:center;height:100vh;margin:0}
.c{background:#141821;border:1px solid #262d3a;border-radius:12px;padding:26px;max-width:430px}
input{width:100%;padding:10px;background:#0f131a;border:1px solid #262d3a;color:#e8ecf4;border-radius:8px;font:14px monospace;box-sizing:border-box;margin:12px 0}
button{background:#ff7a45;border:0;color:#1a0b04;font:700 14px system-ui;padding:10px 16px;border-radius:8px;cursor:pointer}
small{color:#9aa6bd}</style>
<div class=c><b>ltx25 is open on your network</b><br>
<small>Paste the token printed in the terminal that ran <code>ltx25 gui --lan</code>.</small>
<form onsubmit="location='/?token='+encodeURIComponent(document.getElementById('t').value);return false">
<input id=t placeholder="token" autocomplete="off"><button>Continue</button></form></div>
<script>document.getElementById('t').focus();
if(location.hash)document.getElementById('t').value=decodeURIComponent(location.hash.slice(1));</script>"""
        self._send(401, page, "text/html; charset=utf-8")
        return False

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b""
        if not raw:
            return {}
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {}

    # ------------------------------------------------------------------- routes

    def do_GET(self) -> None:  # noqa: N802
        u = parse.urlparse(self.path)
        path, q = u.path, parse.parse_qs(u.query)
        if not self._guard():
            return
        if path in ("/", "/index.html"):
            html = (STATIC / "index.html").read_text()
            head = ""
            if self.token:
                # the page must sign its own fetches and media URLs with the token
                head = f"<script>window.LTX_TOKEN={json.dumps(self.token)};</script>"
                html = html.replace("<script>", head + "<script>", 1)
            extra = {}
            tok = (q.get("token") or [""])[0]
            if tok and (not self.token or hmac.compare_digest(tok, self.token)):
                # remember it, so subresources without ?token= still load
                extra["Set-Cookie"] = f"ltx25={tok}; Path=/; Max-Age=86400; SameSite=Lax"
            return self._send(200, html.encode(), "text/html; charset=utf-8", extra)
        if path == "/api/status":
            return self.json(self.status())
        if path == "/api/jobs":
            return self.json([j.public() for j in JOBS.ordered()])
        if path.startswith("/api/jobs/"):
            job = JOBS.get(path.rsplit("/", 1)[1])
            if not job:
                return self.json({"error": "no such job"}, 404)
            d = job.public()
            if q.get("full", ["0"])[0] == "1":
                d["log"] = job.log[-120:]
            return self.json(d)
        if path == "/api/gallery":
            return self.json(self.gallery())
        if path in ("/api/voices", "/api/tts"):
            return self.json(tts_brief(self.tts_url()))
        if path == "/media":
            f = _safe_file(q.get("path", [""])[0], media_roots())
            if not f:
                return self.json({"error": "not found"}, 404)
            ctype = mimetypes.guess_type(str(f))[0] or "application/octet-stream"
            extra = {}
            if q.get("download"):
                # force a save dialog; the name is the file's own, never the query
                name = re.sub(r"[^A-Za-z0-9._-]", "_", f.name)[:120]
                extra["Content-Disposition"] = f'attachment; filename="{name}"'
            return self._send(200, f.read_bytes(), ctype, extra)
        if path == "/favicon.ico":
            return self._send(204, b"")
        return self.json({"error": "not found"}, 404)

    def do_POST(self) -> None:  # noqa: N802
        if not self._guard():
            return
        path = parse.urlparse(self.path).path
        if path == "/api/render":
            return self.api_render()
        if path == "/api/cancel":
            return self.api_cancel()
        if path == "/api/engine":
            body = self._body()
            try:
                if body.get("action") == "stop":
                    ok = eng.stop(self.host)
                    return self.json({"stopped": ok})
                st = eng.status(self.host)
                if not st["up"]:
                    eng.start(self.host, wait=240)
                    st = eng.status(self.host)
                return self.json(st)
            except Exception as e:
                return self.json({"error": str(e)}, 500)
        if path == "/api/upload":
            return self.api_upload()
        if path == "/api/say":
            return self.api_say()
        if path == "/api/save":
            return self.api_save()
        if path == "/api/tts":                       # POST {action:"start"}
            return self.api_tts()
        return self.json({"error": "not found"}, 404)

    # ---------------------------------------------------------------- endpoints

    def tts_url(self) -> str:
        from . import tts
        return os.environ.get("LTX25_TTS_URL", tts.DEFAULT_URL)

    def status(self) -> dict:
        hw = config.hardware()
        st = eng.status(self.host)
        names = modelzoo.resolve_names()
        return {
            "engine": st,
            "hardware": {
                "gpu": hw.gpu_name, "gfx": hw.gfx_version,
                "ram_total": round(hw.ram_total_gib), "ram_free": round(hw.ram_available_gib),
                "vram_reported": round(hw.vram_total_gib, 1), "unified": hw.is_unified,
                "disk_free": round(hw.disk_free_gib),
            },
            "weights": {"selected": names, "missing": modelzoo.missing_required()},
            "presets": {k: {"megapixels": p.megapixels, "fps": p.fps,
                            "refine_steps": p.refine_steps, "note": p.note}
                        for k, p in specs.PRESETS.items()},
            "output_dir": str(config.output_dir()),
            "ffmpeg": bool(shutil.which("ffmpeg")),
            "tts": tts_brief(self.tts_url()),
        }

    def gallery(self) -> list[dict]:
        out = []
        d = config.output_dir()
        vids = sorted(d.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)[:40]
        for v in vids:
            item = {"name": v.name, "path": str(v), "mib": round(v.stat().st_size / 1048576, 1),
                    "when": time.strftime("%Y-%m-%d %H:%M", time.localtime(v.stat().st_mtime))}
            # what went in, shown whenever the source files still exist
            spec: dict = {}
            side = v.with_suffix(".json")
            if side.exists():
                try:
                    m = json.loads(side.read_text())
                    spec = m.get("spec", {}) or {}
                    item.update(prompt=spec.get("prompt", ""), seed=spec.get("seed"),
                                seconds=m.get("gpu_seconds"),
                                w=m.get("probe", {}).get("width"),
                                h=m.get("probe", {}).get("height"),
                                audio=spec.get("audio"), mode=spec.get("mode"))
                except Exception:
                    spec = {}
            for key, src in (("image", spec.get("image")),
                             ("voice", spec.get("audio_source"))):
                if src and Path(str(src)).is_file():
                    item[key] = str(src)
            strip = v.with_suffix(".strip.jpg")
            item["strip"] = str(strip) if strip.exists() else ""
            out.append(item)
        return out

    def api_render(self) -> None:
        b = self._body()
        try:
            s, pending_say = spec_from_payload(b)
        except ValueError as e:
            return self.json({"error": str(e)}, 400)
        except Exception as e:
            return self.json({"error": f"{e.__class__.__name__}: {e}"}, 400)
        label = s.prompt[:60] or (f"audio {Path(s.audio_source).name}" if s.audio_source else s.mode)
        job = JOBS.submit(s, self.host, label=label, pending_say=pending_say)
        return self.json(job.public())

    def api_save(self) -> None:
        """Keep a recording or a dropped take out of the scratch pile.

        Uploads live in `.ltx25/uploads`, which `ltx25 clean` prunes; copying here
        makes a take the user recorded actually durable. Only files inside the
        scratch dirs can be saved, so this cannot be pointed at arbitrary paths.
        """
        b = self._body()
        raw = str(b.get("path") or "")
        src = scratch_file(raw)
        if src is None:
            return self.json({"error": "only uploaded recordings can be saved, and that "
                                       "file is no longer here"}, 400)
        dest_dir = config.recordings_dir()
        # the upload already stamped the name; do not stack a second timestamp on it
        stem = re.sub(r"[^A-Za-z0-9._-]+", "-", src.stem)[:48] or "take"
        stem = re.sub(r"^(mic-)?\d{8}-?\d{6}-?", "", stem) or "take"
        stamp = time.strftime("%Y%m%d-%H%M%S")
        dest = dest_dir / f"{stamp}-{stem}{src.suffix.lower()}"
        n = 0
        while dest.exists():
            n += 1
            dest = dest_dir / f"{stamp}-{stem}-{n}{src.suffix.lower()}"
        try:
            shutil.copyfile(src, dest)
        except OSError as e:
            return self.json({"error": f"could not save: {e}"}, 500)
        return self.json({"path": str(dest), "name": dest.name,
                          "mib": round(dest.stat().st_size / 1048576, 2),
                          "dir": str(dest_dir),
                          "url": "/media?path=" + parse.quote(str(dest))})

    def api_say(self) -> None:
        """Synthesize speech so the browser can hear it before any GPU time is spent.

        The returned file is what a following render reuses as its audio track, so a
        preview is never wasted.
        """
        from . import tts

        b = self._body()
        text = (b.get("text") or "").strip()
        if not text:
            return self.json({"error": "nothing to say"}, 400)
        url = self.tts_url()
        try:
            wav = tts.synthesize(text, tts.tmp_dir_path(), voice=b.get("voice") or None,
                                 language=b.get("language") or None, url=url,
                                 on_status=print)
        except tts.TTSError as e:
            return self.json({"error": str(e)}, 502)
        except Exception as e:
            return self.json({"error": f"{e.__class__.__name__}: {e}"}, 502)
        return self.json({"path": str(wav), "name": wav.name, "kind": "audio",
                          "duration": round(media_duration(wav), 2),
                          "mib": round(wav.stat().st_size / 1048576, 2),
                          "url": "/media?path=" + parse.quote(str(wav))})

    def api_tts(self) -> None:
        """Start the speech server on request, or report what a voice needs."""
        from . import tts

        body = self._body()
        url = self.tts_url()
        if body.get("action") == "start":
            try:
                tts.start(url, on_status=print)
                return self.json(tts_brief(url))
            except tts.TTSError as e:
                return self.json({"error": str(e)}, 500)
        return self.json(tts_brief(url))

    def api_cancel(self) -> None:
        try:
            c = Comfy(self.host)
            running, pending = c.queue_state()
            if not running:
                return self.json({"cancelled": False, "reason": "queue empty"})
            pid = running[0][1] if len(running[0]) > 1 else None
            c.interrupt(pid)
            return self.json({"cancelled": True, "prompt_id": pid})
        except Exception as e:
            return self.json({"error": str(e)}, 500)

    def api_upload(self) -> None:
        """Accept a still (field 'image') or a voice track (field 'audio')."""
        ctype = self.headers.get("Content-Type", "")
        if "multipart/form-data" not in ctype:
            return self.json({"error": "expected multipart/form-data"}, 400)
        boundary = ctype.split("boundary=")[-1].strip().encode()
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n)
        parts = parse_multipart(raw, boundary)
        got = parts.get("audio") or parts.get("image")
        if not got or not got[1]:
            return self.json({"error": "no file part named 'image' or 'audio'"}, 400)
        filename, data = got[0], got[1]
        audio = "audio" in parts or Path(filename or "").suffix.lower() in AUDIO_EXTS
        suffix = Path(filename or ("upload.wav" if audio else "upload.png")).suffix.lower() \
            or (".wav" if audio else ".png")
        if not audio and suffix not in IMAGE_EXTS:
            return self.json({"error": f"unsupported file type {suffix} "
                                       f"(images: {', '.join(sorted(IMAGE_EXTS))})"}, 400)
        if audio and suffix not in AUDIO_EXTS:
            return self.json({"error": f"unsupported audio type {suffix} "
                                       f"(use {', '.join(sorted(AUDIO_EXTS))})"}, 400)
        up = config.tmp_dir() / "uploads"
        up.mkdir(parents=True, exist_ok=True)
        # keep what the caller called it, so saved takes are recognisable later
        stem = re.sub(r"[^A-Za-z0-9._-]+", "-", Path(filename or "").stem)[:32].strip("-.")
        stem = stem or uuid.uuid4().hex[:6]
        dest = up / f"{time.strftime('%Y%m%d-%H%M%S')}-{stem}{suffix}"
        dup = 1
        while dest.exists():
            dup += 1
            dest = up / f"{time.strftime('%Y%m%d-%H%M%S')}-{stem}-{dup}{suffix}"
        dest.write_bytes(data)
        out = {"path": str(dest), "name": dest.name, "kind": "audio" if audio else "image",
               "mib": round(len(data) / 1048576, 2),
               "url": "/media?path=" + parse.quote(str(dest))}
        if audio:
            secs = media_duration(dest)
            if not secs:
                dest.unlink(missing_ok=True)
                return self.json({"error": "that audio file could not be read"}, 400)
            out["duration"] = round(secs, 2)
        else:
            try:
                from .imageutil import read_image_size

                out["width"], out["height"] = read_image_size(dest)
            except Exception:
                out["width"] = out["height"] = 0
        return self.json(out)


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
# .webm is what the browser's microphone produces (MediaRecorder/opus); ComfyUI's
# LoadAudio decodes it, so the bytes are stored and muxed exactly as uploaded.
AUDIO_EXTS = {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".aac", ".opus", ".webm"}


def scratch_file(raw: str) -> Path | None:
    """A real file inside the scratch dirs, or None. Refuses traversal and symlinks."""
    if not raw:
        return None
    try:
        p = Path(raw).expanduser()
        if p.is_symlink() or not p.is_file():
            return None
        p = p.resolve()
    except (OSError, ValueError):
        return None
    for root in config.scratch_dirs():
        try:
            p.relative_to(root.resolve())
            return p
        except ValueError:
            continue
    return None


def media_duration(path: Path) -> float:
    """Seconds in an audio file (0 when it cannot be read)."""
    exe = shutil.which("ffprobe")
    if not exe:
        return 0.0
    try:
        out = subprocess.run([exe, "-v", "error", "-show_entries", "format=duration",
                              "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
                             capture_output=True, text=True, timeout=30)
        return float(out.stdout.strip())
    except Exception:
        return 0.0


def tts_brief(url: str) -> dict:
    """What the browser needs to know about the speech server."""
    from . import tts

    up = tts.up(url)
    return {"url": url, "up": up, "voices": tts.voices(url) if up else [],
            "can_start": tts.START_SCRIPT.is_file()}


def parse_multipart(raw: bytes, boundary: bytes) -> dict:
    """Very small multipart reader (one file field is all the UI sends)."""
    out: dict[str, tuple[str | None, bytes]] = {}
    if not boundary:
        return out
    for chunk in raw.split(b"--" + boundary):
        chunk = chunk.strip(b"\r\n")
        if not chunk or chunk == b"--":
            continue
        head, _, body = chunk.partition(b"\r\n\r\n")
        headers = head.decode("utf-8", "replace")
        name = None
        fname = None
        for line in headers.split("\r\n"):
            if line.lower().startswith("content-disposition"):
                # filename= also contains `name=`, so match each attribute whole
                m = re.search(r';\s*name="([^"]*)"', line)
                if m:
                    name = m.group(1)
                m = re.search(r';\s*filename="([^"]*)"', line)
                if m:
                    fname = m.group(1)
        if name:
            out[name] = (fname, body)
    return out


def media_roots() -> list[Path]:
    roots = [config.output_dir(), config.recordings_dir(), *config.scratch_dirs()]
    out = config.comfy_dir() / "output"
    if out.exists():
        roots.append(out)
    return roots


def serve(host: str = config.DEFAULT_HOST, port: int | None = None,
          open_browser: bool = True, strict_port: bool = False,
          bind: str | None = None, token: str | None = None,
          no_token: bool = False) -> int:
    """Serve the front end.

    bind="0.0.0.0" opens it to the local network; that arms a shared token unless
    one is given or `no_token=True` accepts the risk explicitly.
    """
    Handler.host = host
    bind = config.gui_bind(bind)
    open_net = config.open_bind(bind)
    if open_net and not no_token:
        Handler.token = config.gui_token(token) or new_token()
    elif no_token:
        Handler.token = None
    else:
        Handler.token = config.gui_token(token)
    if port is None or not strict_port:
        port = config.pick_free_port(port or config.GUI_PORT)
    try:
        httpd = ThreadingHTTPServer((bind, port), Handler)
    except OSError as e:
        print(f"!! cannot listen on {bind}:{port}: {e}\n"
              f"   something else holds that port; drop --port to pick a free one",
              file=sys.stderr)
        return 1
    url = f"http://127.0.0.1:{port}/"
    print(BANNER_LINE, flush=True)
    print(f"  front end : {url}", flush=True)
    if open_net:
        for ip in (config.lan_ipv4() or ["<this-machine-ip>"]):
            share = f"http://{ip}:{port}/"
            if Handler.token:
                share += f"?token={Handler.token}"
            print(f"  on your network : {share}", flush=True)
        if Handler.token:
            print(f"  protected by token: {Handler.token}"
                  "  (loopback never needs it; ltx25 gui --no-token to drop it)", flush=True)
        else:
            print("  ⚠ NO TOKEN: anyone on the LAN can render, spend the GPU/RAM and read "
                  "files in the ComfyUI input/output trees.", file=sys.stderr, flush=True)
        print("  note: browsers only hand out the microphone on localhost/https, so the "
              "mic button stays disabled on http://<lan-ip>.", flush=True)
    print(f"  engine    : {host}"
          + ("" if Comfy(host).alive(3) else "   (start it: ltx25 serve)"), flush=True)
    print(f"  clips dir : {config.output_dir()}", flush=True)
    print("  Ctrl-C stops the front end; it never stops the engine.", flush=True)
    # housekeeping: dropped files and voice previews otherwise accumulate forever
    from .cleanup import auto_prune
    pl = auto_prune()
    if pl.remove:
        print(f"  cleaned   : removed {len(pl.remove)} old upload/preview file(s), "
              f"{pl.mib:.1f} MiB (see: ltx25 clean)", flush=True)
    if open_browser:
        threading.Timer(0.7, lambda: _open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        httpd.server_close()
    return 0


BANNER_LINE = "ltx25 - LTX-2.5 video studio (local)"


def _open(url: str) -> None:  # pragma: no cover - desktop only
    """Best-effort browser launch; the URL is printed either way."""
    import subprocess

    opener = shutil.which("xdg-open") or shutil.which("open")
    if not opener:
        return
    try:
        subprocess.Popen([opener, url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass
