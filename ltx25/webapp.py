"""Local browser front end for the app (everything stays on this machine).

A stdlib `http.server` that
  * serves a single-page UI,
  * proxies the handful of engine calls the UI needs (so no CORS, no tokens,
    nothing but 127.0.0.1),
  * runs renders in worker threads and exposes progress as plain JSON.

It binds to 127.0.0.1 only; the machine has no auth service and the queue is
open, so this is deliberately not exposed on the LAN.
"""

from __future__ import annotations

import json
import mimetypes
import re
import shutil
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
from .render import RenderError, apply_image_sizing, render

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
            "meta": self.meta,
        }


class Jobs:
    def __init__(self) -> None:
        self.items: "dict[str, Job]" = {}
        self.lock = threading.Lock()

    def submit(self, spec: specs.RenderSpec, host: str, label: str,
               strip: bool = True) -> Job:
        job = Job(id=uuid.uuid4().hex[:8], spec=spec, label=label)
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


class Handler(BaseHTTPRequestHandler):
    host: str = config.DEFAULT_HOST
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
        if path in ("/", "/index.html"):
            html = (STATIC / "index.html")
            return self._send(200, html.read_bytes(), "text/html; charset=utf-8")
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
        if path == "/media":
            f = _safe_file(q.get("path", [""])[0], media_roots())
            if not f:
                return self.json({"error": "not found"}, 404)
            ctype = mimetypes.guess_type(str(f))[0] or "application/octet-stream"
            return self._send(200, f.read_bytes(), ctype)
        if path == "/favicon.ico":
            return self._send(204, b"")
        return self.json({"error": "not found"}, 404)

    def do_POST(self) -> None:  # noqa: N802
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
        return self.json({"error": "not found"}, 404)

    # ---------------------------------------------------------------- endpoints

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
        }

    def gallery(self) -> list[dict]:
        out = []
        d = config.output_dir()
        vids = sorted(d.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)[:40]
        for v in vids:
            item = {"name": v.name, "path": str(v), "mib": round(v.stat().st_size / 1048576, 1),
                    "when": time.strftime("%Y-%m-%d %H:%M", time.localtime(v.stat().st_mtime))}
            side = v.with_suffix(".json")
            if side.exists():
                try:
                    m = json.loads(side.read_text())
                    s = m.get("spec", {})
                    item.update(prompt=s.get("prompt", ""), seed=s.get("seed"),
                                seconds=m.get("gpu_seconds"),
                                w=m.get("probe", {}).get("width"),
                                h=m.get("probe", {}).get("height"),
                                audio=s.get("audio"), mode=s.get("mode"))
                except Exception:
                    pass
            strip = v.with_suffix(".strip.jpg")
            item["strip"] = str(strip) if strip.exists() else ""
            out.append(item)
        return out

    def api_render(self) -> None:
        b = self._body()
        try:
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
            s.mode = b.get("mode") or "t2v"
            s.prompt = (b.get("prompt") or "").strip()
            s.negative = b.get("negative") or specs.NEGATIVE_DEFAULT
            s.seconds = float(b.get("seconds") or 5)
            s.seed = int(b.get("seed") if b.get("seed") not in (None, "") else 42)
            s.audio = bool(b.get("audio", True))
            s.refine = bool(b.get("refine", True)) if s.mode != "flf2v" else False
            if s.mode == "i2v":
                s.image = b.get("image_path")
            if s.mode == "flf2v":
                s.image, s.last_frame = b.get("image_path"), b.get("last_frame_path")
            if not b.get("size"):
                apply_image_sizing(s)
            if s.mode != "t2v" and not s.image:
                return self.json({"error": "this mode needs an image"}, 400)
            if not s.prompt:
                return self.json({"error": "prompt is empty"}, 400)
            job = JOBS.submit(s, self.host, label=s.prompt[:60])
            return self.json(job.public())
        except Exception as e:
            return self.json({"error": f"{e.__class__.__name__}: {e}"}, 400)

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
        ctype = self.headers.get("Content-Type", "")
        if "multipart/form-data" not in ctype:
            return self.json({"error": "expected multipart/form-data"}, 400)
        boundary = ctype.split("boundary=")[-1].strip().encode()
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n)
        parts = parse_multipart(raw, boundary)
        got = parts.get("image")
        if not got or not got[1]:
            return self.json({"error": "no file part named 'image'"}, 400)
        filename, data = got[0], got[1]
        suffix = Path(filename or "upload.png").suffix.lower() or ".png"
        up = config.tmp_dir() / "uploads"
        up.mkdir(parents=True, exist_ok=True)
        dest = up / f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}{suffix}"
        dest.write_bytes(data)
        try:
            from .imageutil import read_image_size

            w, h = read_image_size(dest)
        except Exception:
            w = h = 0
        return self.json({"path": str(dest), "name": dest.name, "width": w, "height": h,
                          "mib": round(len(data) / 1048576, 2),
                          "url": "/media?path=" + parse.quote(str(dest))})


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
    roots = [config.output_dir(), config.tmp_dir() / "uploads"]
    out = config.comfy_dir() / "output"
    if out.exists():
        roots.append(out)
    return roots


def serve(host: str = config.DEFAULT_HOST, port: int | None = None,
          open_browser: bool = True, strict_port: bool = False) -> int:
    """Serve the front end. `strict_port` refuses to silently move elsewhere."""
    Handler.host = host
    if port is None or not strict_port:
        port = config.pick_free_port(port or config.GUI_PORT)
    try:
        httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    except OSError as e:
        print(f"!! cannot listen on 127.0.0.1:{port}: {e}\n"
              f"   something else holds that port; drop --port to pick a free one",
              file=sys.stderr)
        return 1
    url = f"http://127.0.0.1:{port}/"
    print(BANNER_LINE, flush=True)
    print(f"  front end : {url}", flush=True)
    print(f"  engine    : {host}"
          + ("" if Comfy(host).alive(3) else "   (start it: ltx25 serve)"), flush=True)
    print(f"  clips dir : {config.output_dir()}", flush=True)
    print("  Ctrl-C stops the front end; it never stops the engine.", flush=True)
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
