"""ComfyUI client: submit a graph, watch it run, pull the mp4 out.

Standard library only, so the app runs on the stock system python - no venv, no
pip install.  Progress comes from ComfyUI's `/ws` websocket; a ~120-line
RFC6455 client is included so this needs no dependency either, with plain
polling as the fallback.
"""

from __future__ import annotations

import base64
import json
import os
import socket
import ssl
import struct
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from urllib import error, parse, request

from . import config

ProgressCB = Callable[[str, float], None]


class ComfyError(RuntimeError):
    pass


# ------------------------------------------------------------------ tiny websocket


class MiniWS:
    """Just enough RFC6455 for ComfyUI's text frames (client->server masked)."""

    def __init__(self, url: str, timeout: float = 5.0):
        u = parse.urlparse(url)
        secure = u.scheme == "wss"
        host = u.hostname or "127.0.0.1"
        port = u.port or (443 if secure else 80)
        self.sock = socket.create_connection((host, port), timeout=timeout)
        if secure:
            self.sock = ssl.create_default_context().wrap_socket(self.sock, server_hostname=host)
        key = base64.b64encode(os.urandom(16)).decode()
        path = u.path or "/"
        if u.query:
            path += "?" + u.query
        req = (
            f"GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\n"
            "Upgrade: websocket\r\nConnection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode())
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ComfyError("websocket handshake closed")
            buf += chunk
        status = buf.split(b"\r\n", 1)[0]
        if b" 101" not in status:
            raise ComfyError(f"websocket handshake refused: {status!r}")
        self._pending = buf.split(b"\r\n\r\n", 1)[1]

    def recv(self, timeout: float | None = None) -> dict | None:
        """Next JSON message, or None on timeout."""
        self.sock.settimeout(timeout)
        while True:
            hdr = self._read_exact(2)
            opcode = hdr[0] & 0x0F
            ln = hdr[1] & 0x7F
            if ln == 126:
                ln = struct.unpack(">H", self._read_exact(2))[0]
            elif ln == 127:
                ln = struct.unpack(">Q", self._read_exact(8))[0]
            payload = self._read_exact(ln)
            if opcode == 0x8:  # close
                raise ComfyError("websocket closed by server")
            if opcode == 0x9:  # ping -> pong
                self._send_frame(0xA, payload)
                continue
            if opcode in (0x1, 0x2):
                try:
                    return json.loads(payload.decode("utf-8", "replace"))
                except json.JSONDecodeError:
                    continue
            return None

    def _read_exact(self, n: int) -> bytes:
        out = bytearray()
        if self._pending:
            take = min(n, len(self._pending))
            out += self._pending[:take]
            self._pending = self._pending[take:]
        while len(out) < n:
            c = self.sock.recv(n - len(out))
            if not c:
                raise ComfyError("websocket closed")
            out += c
        return bytes(out)

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        mask = os.urandom(4)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        hdr = bytes([0x80 | opcode])
        n = len(payload)
        if n < 126:
            hdr += bytes([0x80 | n])
        elif n < 65536:
            hdr += bytes([0x80 | 126]) + struct.pack(">H", n)
        else:
            hdr += bytes([0x80 | 127]) + struct.pack(">Q", n)
        self.sock.sendall(hdr + mask + masked)

    def close(self) -> None:
        try:
            self._send_frame(0x8, b"")
        except Exception:
            pass
        try:
            self.sock.close()
        except Exception:
            pass


# ---------------------------------------------------------------------- http layer


@dataclass
class Comfy:
    host: str = config.DEFAULT_HOST
    client_id: str = field(default_factory=lambda: str(uuid.uuid4()))

    def __post_init__(self) -> None:
        self.host = self.host.rstrip("/")
        if not self.host.startswith("http"):
            self.host = "http://" + self.host

    # ---------------------------------------------------------------- primitives

    def _req(self, path: str, data: Any = None, method: str | None = None,
             timeout: float = 30.0, raw: bool = False) -> Any:
        url = self.host + path
        body = None
        headers = {"Accept": "application/json"}
        if data is not None and not isinstance(data, (bytes, Multipart)):
            body = json.dumps(data).encode()
            headers["Content-Type"] = "application/json"
        elif isinstance(data, Multipart):
            body, ctype = data.encode()
            headers["Content-Type"] = ctype
        elif isinstance(data, bytes):
            body = data
        req = request.Request(url, data=body, method=method or ("POST" if body else "GET"),
                              headers=headers)
        try:
            with request.urlopen(req, timeout=timeout) as r:
                payload = r.read()
                if raw:
                    return payload
                if not payload:
                    return None
                try:
                    return json.loads(payload)
                except json.JSONDecodeError:
                    return payload.decode("utf-8", "replace")
        except error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace") if e.fp else ""
            raise ComfyError(f"HTTP {e.code} on {path}: {detail[:2000]}") from None
        except error.URLError as e:
            raise ComfyError(f"no answer from {url}: {e.reason}") from None

    # ------------------------------------------------------------------ liveness

    def alive(self, timeout: float | None = None) -> bool:
        try:
            self._req("/system_stats", timeout=timeout or config.CONNECT_TIMEOUT)
            return True
        except Exception:
            return False

    def system_stats(self) -> dict:
        return self._req("/system_stats", timeout=15) or {}

    def version(self) -> str:
        try:
            return str(self.system_stats()["system"]["comfyui_version"])
        except Exception:
            return "?"

    def object_info(self, node: str | None = None) -> dict:
        return self._req(f"/object_info{('/' + node) if node else ''}", timeout=120) or {}

    def model_names(self, field_name: str) -> list[str]:
        """Files a loader offers, e.g. field_name='unet_name' | 'clip_name' | 'vae_name'."""
        node = {"unet_name": "UNETLoader", "clip_name": "CLIPLoader",
                "vae_name": "VAELoader", "model_name": "LatentUpscaleModelLoader"}[field_name]
        info = self.object_info(node)
        try:
            combo = info[node]["input"]
            required, optional = combo.get("required", {}), combo.get("optional", {})
            opts = (required.get(field_name) or optional.get(field_name) or [None])[0]
            return list(opts) if isinstance(opts, list) else []
        except Exception:
            return []

    def queue_state(self) -> tuple[list, list]:
        q = self._req("/queue", timeout=10) or {}
        return q.get("queue_running", []), q.get("queue_pending", [])

    def history(self, prompt_id: str | None = None) -> dict:
        return self._req(f"/history{('/' + prompt_id) if prompt_id else ''}", timeout=30) or {}

    def drop_from_queue(self, queue_item_ids: list[Any]) -> None:
        self._req("/queue", data={"delete": queue_item_ids}, method="POST", timeout=20)

    def interrupt(self, prompt_id: str | None = None) -> None:
        self._req("/interrupt", data={"prompt_id": prompt_id} if prompt_id else {}, method="POST")

    def free(self, unload: bool = True, rest: bool = False) -> None:
        self._req("/free", data={"unload_models": unload, "free_memory": rest}, method="POST")

    # --------------------------------------------------------------------- inputs

    def upload_image(self, path: str | Path, subfolder: str = "ltx25",
                     overwrite: bool = True) -> dict:
        p = Path(path).expanduser()
        if not p.is_file():
            raise ComfyError(f"image not found: {p}")
        mp = Multipart()
        mp.add("image", p.name, p.read_bytes(), guess_type(p))
        mp.add("subfolder", None, subfolder)
        mp.add("type", None, "input")
        mp.add("overwrite", None, "true" if overwrite else "false")
        out = self._req("/upload/image", data=mp, method="POST", timeout=120)
        if not isinstance(out, dict) or "name" not in out:
            raise ComfyError(f"upload rejected: {out}")
        return out  # {"name":..., "subfolder":..., "type":"input"}

    # -------------------------------------------------------------------- outputs

    def fetch_view(self, filename: str, subfolder: str = "", type_: str = "output") -> bytes:
        q = parse.urlencode({"filename": filename, "subfolder": subfolder, "type": type_})
        return self._req("/view?" + q, timeout=600, raw=True)

    # --------------------------------------------------------------------- submit

    def submit(self, graph: dict, front: dict | None = None) -> str:
        payload = {"prompt": graph, "client_id": self.client_id}
        if front:
            payload["front"] = front
        try:
            out = self._req("/prompt", data=payload, method="POST", timeout=90)
        except ComfyError as e:
            raise ComfyError(f"graph rejected by the engine:\n{e}") from None
        if not isinstance(out, dict) or "prompt_id" not in out:
            raise ComfyError(f"unexpected /prompt reply: {out}")
        return str(out["prompt_id"])

    # ---------------------------------------------------------------------- watch

    def wait(self, prompt_id: str, timeout: float = 3600.0, on_progress: ProgressCB | None = None,
             poll: float = 1.0) -> dict:
        """Block until `prompt_id` finishes. Returns its history entry.

        Uses the websocket when available (per-step progress, precise errors) and
        degrades to /history polling otherwise.
        """
        start = time.time()
        ws_url = self.host.replace("http://", "ws://").replace("https://", "wss://")
        ws: MiniWS | None = None
        try:
            ws = MiniWS(f"{ws_url}/ws?clientId={self.client_id}", timeout=10)
        except Exception as e:
            if on_progress:
                on_progress(f"websocket unavailable ({e.__class__.__name__}), polling", 0.0)
        seen_error: dict | None = None
        stage = {"name": "queued", "value": 0.0, "max": 0.0}
        while True:
            if time.time() - start > timeout:
                raise ComfyError(f"render timed out after {timeout:.0f}s (prompt {prompt_id})")
            if ws:
                try:
                    msg = ws.recv(timeout=poll)
                except (TimeoutError, socket.timeout):
                    msg = None
                except ComfyError as e:
                    if on_progress:
                        on_progress(f"ws dropped ({e}), polling instead", 0.0)
                    ws = None
                    continue
                if msg:
                    t, d = msg.get("type"), msg.get("data", {}) or {}
                    if t == "progress" and d.get("prompt_id", prompt_id) == prompt_id:
                        stage["value"], stage["max"] = float(d.get("value", 0)), float(d.get("max", 1))
                        if on_progress:
                            frac = stage["value"] / max(stage["max"], 1)
                            on_progress(f"step {int(stage['value'])}/{int(stage['max'])}", frac)
                    elif t == "executing" and d.get("prompt_id") == prompt_id and d.get("node") is None:
                        break
                    elif t in ("execution_error", "execution_interrupted"):
                        seen_error = msg
                        break
                    elif t == "execution_cached":
                        if on_progress:
                            on_progress("cached nodes reused", 0.02)
                    continue
            # poll path
            h = self._safe_history(prompt_id)
            if h:
                break
        if ws:
            ws.close()
        hist = self._safe_history(prompt_id) or {}
        entry = hist.get(prompt_id, {})
        status = (entry.get("status") or {})
        if status.get("status_str") == "error" or seen_error:
            msgs = seen_error or {}
            details = _collect_errors(entry, msgs)
            raise ComfyError(f"execution failed:\n{details}")
        return entry

    def _safe_history(self, prompt_id: str) -> dict | None:
        try:
            h = self.history(prompt_id)
        except Exception:
            return None
        return h if h else None


def _collect_errors(entry: dict, msg: dict) -> str:
    lines: list[str] = []
    for node in (entry.get("outputs") or {}).values():
        for err in node.get("errors", []) or []:
            lines.append(f"  {err}")
    if msg.get("type") == "execution_error":
        d = msg.get("data", {})
        lines.append(f"  node {d.get('node_id')} ({d.get('node_type')}): {d.get('exception_message')}")
        for fline in (d.get("traceback") or [])[-4:]:
            lines.append("    " + fline.rstrip())
    if msg.get("type") == "execution_interrupted":
        lines.append("  execution interrupted")
    return "\n".join(lines) or "  (no detail reported by the engine)"


def guess_type(p: Path) -> str:
    return {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
            ".webp": "image/webp", ".bmp": "image/bmp", ".gif": "image/gif"}.get(
                p.suffix.lower(), "application/octet-stream")


class Multipart:
    def __init__(self, boundary: str | None = None):
        self.boundary = boundary or f"----ltx25{uuid.uuid4().hex}"
        self.parts: list[tuple[str, str | None, bytes, str]] = []

    def add(self, name: str, filename: str | None, value, ctype: str = "text/plain; charset=utf-8"):
        self.parts.append((name, filename, value if isinstance(value, bytes) else str(value).encode(), ctype))

    def encode(self) -> tuple[bytes, str]:
        out = bytearray()
        for name, filename, value, ctype in self.parts:
            out += f"--{self.boundary}\r\n".encode()
            disp = f'Content-Disposition: form-data; name="{name}"'
            if filename:
                disp += f'; filename="{filename}"'
            out += (disp + "\r\n").encode()
            if filename:
                out += (f"Content-Type: {ctype}\r\n").encode()
            out += b"\r\n" + value + b"\r\n"
        out += f"--{self.boundary}--\r\n".encode()
        return bytes(out), f"multipart/form-data; boundary={self.boundary}"
