"""Speech synthesis as an audio source: text -> a voice you own -> the video.

The video side (`a2v`) treats audio as an untouchable source. This module produces
that audio locally with the Chatterbox TTS server that lives on this machine, in
**clone** mode: a short reference recording of the target voice is enough, so the
words are exactly what you typed and the voice is the one in the reference.

Nothing here uploads anything: it is an HTTP call to 127.0.0.1.

Server facts (see the `reply-in-german-audio` notes on this box):
  * FastAPI server, default `http://127.0.0.1:8000`
  * health probe is `GET /` (there is NO `/health` - probing it always fails)
  * `POST /tts` with {"text", "voice_mode": "clone", "reference_audio_filename",
    "output_format": "wav", ...} answers with audio bytes
  * `GET /get_reference_files` lists the available reference voices
  * long text (>~700 characters) tends to exceed client timeouts, and a heavy
    ComfyUI render can push the model out of RAM (symptom: empty or tiny audio) -
    `POST /restart_server` reloads it
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_URL = os.environ.get("LTX25_TTS_URL", "http://127.0.0.1:8000")
START_SCRIPT = Path(os.environ.get(
    "LTX25_TTS_START", str(Path.home() / ".hermes/scripts/start_chatterbox.sh")))

# a single request should stay well inside the server's patience
SAFE_CHARS = 700


class TTSError(RuntimeError):
    pass


def _get(url: str, path: str, timeout: float = 6.0):
    req = urllib.request.Request(url.rstrip("/") + path, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read()


def up(url: str = DEFAULT_URL) -> bool:
    """True when the TTS server answers. `/` is the only reliable probe."""
    try:
        status, _ = _get(url, "/")
        return status == 200
    except Exception:
        return False


def start(url: str = DEFAULT_URL, wait: float = 150.0, on_status=None) -> None:
    """Launch the server through the machine's own start script, then wait."""
    say = on_status or (lambda _m: None)
    if up(url):
        return
    if not START_SCRIPT.is_file():
        raise TTSError(
            f"TTS server is not answering on {url} and no start script exists at "
            f"{START_SCRIPT}\n  set LTX25_TTS_START=/path/to/start_script.sh, or pass "
            "an audio file with --audio-file instead of --say"
        )
    say(f"starting the TTS server ({url})…")
    subprocess.Popen(["bash", str(START_SCRIPT)],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.time() + wait
    while time.time() < deadline:
        if up(url):
            say("TTS server ready")
            return
        time.sleep(2)
    raise TTSError(f"TTS server did not come up on {url} within {wait:.0f}s")


def voices(url: str = DEFAULT_URL) -> list[str]:
    """Reference voices the server can clone from."""
    try:
        status, body = _get(url, "/get_reference_files", timeout=15)
        data = json.loads(body)
        return list(data) if isinstance(data, list) else []
    except Exception:
        return []


def split_for_tts(text: str, limit: int = SAFE_CHARS) -> list[str]:
    """Cut text into <=limit chunks at sentence boundaries where possible."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return [text]
    parts: list[str] = []
    current = ""
    for sentence in text.replace("!? ", "!?|").replace(". ", ".|").split("|"):
        piece = sentence.strip()
        if not piece:
            continue
        if len(current) + len(piece) + 1 <= limit:
            current = (current + " " + piece).strip()
        else:
            if current:
                parts.append(current)
            # a single monster sentence: hard-split it
            while len(piece) > limit:
                parts.append(piece[:limit])
                piece = piece[limit:]
            current = piece
    if current:
        parts.append(current)
    return parts


def _post_tts(url: str, payload: dict, timeout: float) -> bytes:
    req = urllib.request.Request(
        url.rstrip("/") + "/tts",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace") if e.fp else ""
        raise TTSError(f"TTS request failed ({e.code}): {detail[:400]}") from None
    except urllib.error.URLError as e:
        raise TTSError(f"no answer from the TTS server at {url}: {e.reason}") from None


def concat(parts: list[Path], out: Path) -> Path:
    """Join chunk wavs into one file (ffmpeg; falls back to the first part)."""
    exe = shutil.which("ffmpeg")
    if not exe or len(parts) == 1:
        if len(parts) == 1 and parts[0] != out:
            shutil.copyfile(parts[0], out)
        return parts[0] if not out.exists() else out
    lst = out.with_suffix(".txt")
    lst.write_text("".join(f"file '{p}'\n" for p in parts))
    subprocess.run([exe, "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-c", "pcm_s16le", str(out)], check=True, timeout=300)
    lst.unlink(missing_ok=True)
    for p in parts:
        if p != out:
            p.unlink(missing_ok=True)
    return out


def tmp_dir_path(name: str | None = None) -> Path:
    """Where synthesized audio lands (app scratch dir, git-ignored)."""
    from . import config

    d = config.tmp_dir() / "tts"
    d.mkdir(parents=True, exist_ok=True)
    return d / (name or f"{time.strftime('%Y%m%d-%H%M%S')}.wav")


def synthesize(text: str, out: Path | None = None, voice: str | None = None,
               url: str = DEFAULT_URL, language: str | None = None,
               auto_start: bool = True, on_status=None,
               exaggeration: float | None = None) -> Path:
    """Turn text into speech in a chosen voice. Returns the wav path.

    `voice` is a reference-audio filename known to the server (see `voices()`),
    e.g. "user_mixed.wav"; with it the server runs in clone mode, without it the
    server's predefined voice is used.
    """
    say = on_status or (lambda _m: None)
    text = (text or "").strip()
    if not text:
        raise TTSError("no text to synthesize")
    if auto_start and not up(url):
        start(url, on_status=say)
    if not up(url):
        raise TTSError(f"TTS server is not running on {url}")

    out = out or tmp_dir_path()

    chunks = split_for_tts(text)
    if len(chunks) > 1:
        say(f"synthesising {len(chunks)} chunks ({len(text)} chars)")
    made: list[Path] = []
    for i, chunk in enumerate(chunks):
        payload: dict = {"text": chunk, "output_format": "wav"}
        if voice:
            payload["voice_mode"] = "clone"
            payload["reference_audio_filename"] = voice
        else:
            payload["voice_mode"] = "predefined"
        if language:
            payload["language"] = language
        if exaggeration is not None:
            payload["exaggeration"] = exaggeration
        # generous: synthesis of a full chunk takes about a minute when the GPU is free
        audio = _post_tts(url, payload, timeout=300.0)
        if len(audio) < 1024:
            # classic symptom of the model having been evicted from RAM
            say("TTS returned almost nothing - trying a server reload, then once more")
            if reload_server(url):
                audio = _post_tts(url, payload, timeout=300.0)
            if len(audio) < 1024:
                raise TTSError(
                    f"TTS produced {len(audio)} bytes for chunk {i + 1}. The engine most "
                    "likely lost its model to memory pressure: free RAM (a warm ComfyUI "
                    f"holds ~34 GiB) or run `curl -X POST {url}/restart_server` and retry."
                )
        part = out if len(chunks) == 1 else out.with_name(f"{out.stem}.part{i:02d}{out.suffix}")
        part.write_bytes(audio)
        made.append(part)
        if len(chunks) > 1:
            say(f"  chunk {i + 1}/{len(chunks)} done")

    result = concat(made, out) if len(made) > 1 else made[0]
    if not result.exists() or result.stat().st_size < 1024:
        raise TTSError(f"TTS output looks empty: {result}")
    return result


def reload_server(url: str = DEFAULT_URL, timeout: float = 120.0) -> bool:
    try:
        req = urllib.request.Request(url.rstrip("/") + "/restart_server", method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def duration(path: Path) -> float:
    exe = shutil.which("ffprobe")
    if not exe:
        return 0.0
    out = subprocess.run([exe, "-v", "error", "-show_entries", "format=duration",
                          "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
                         capture_output=True, text=True, timeout=60)
    try:
        return float(out.stdout.strip())
    except ValueError:
        return 0.0
