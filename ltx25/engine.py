"""ComfyUI server lifecycle for the local engine.

The engine is a long-running process that keeps the 22B transformer resident;
this module starts it with the ROCm settings this APU needs, waits for it to
answer, and hands out a client.  Nothing here is required for rendering if a
server is already up - `ensure()` reuses whatever answers on the port.
"""

from __future__ import annotations

import os
import signal
import subprocess
import time
from pathlib import Path

from . import config
from .comfy import Comfy


class EngineError(RuntimeError):
    pass


def client(url: str | None = None) -> Comfy:
    return Comfy(url or config.DEFAULT_HOST)


def pid_on_port(url: str | None = None) -> int | None:
    """PID of the ComfyUI bound to the engine port (best effort, no sudo needed)."""
    u = url or config.DEFAULT_HOST
    port = _port_of(u)
    try:
        out = subprocess.run(["pgrep", "-f", f"main.py.*--port {port}"],
                             capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return None
    for line in out.split():
        try:
            pid = int(line)
        except ValueError:
            continue
        if pid != os.getpid():
            return pid
    return None


def _port_of(url: str) -> int:
    try:
        return int(url.rsplit(":", 1)[1].split("/")[0])
    except Exception:
        return 8188


def status(url: str | None = None) -> dict:
    """One round trip to /system_stats: liveness, version and device memory."""
    c = client(url)
    d: dict = {"url": c.host, "up": False, "server_pid": None}
    try:
        st = c.system_stats()
    except Exception:
        return d
    d["up"] = True
    d["version"] = str((st.get("system") or {}).get("comfyui_version") or "?")
    dev = (st.get("devices") or [{}])[0]
    for key, out in (("vram_total", "vram_total_gib"), ("vram_free", "vram_free_gib"),
                     ("torch_vram_total", "torch_vram_total_gib")):
        d[out] = round((dev.get(key) or 0) / 1073741824, 1)
    d["device"] = dev.get("name") or ""
    d["server_pid"] = pid_on_port(url)
    return d


def start(url: str | None = None, wait: float = 240.0, extra_args: list[str] | None = None,
          log_file: Path | None = None, foreground: bool = False) -> Comfy:
    """Launch the local ComfyUI server and wait until it answers."""
    c = client(url)
    if c.alive():
        return c
    main = config.comfy_dir() / "main.py"
    if not main.is_file():
        raise EngineError(
            f"no ComfyUI checkout at {config.comfy_dir()}\n"
            "        set LTX25_COMFY_HOME to the directory that contains ComfyUI/main.py"
        )
    py = config.comfy_venv_python()
    port = _port_of(c.host)
    args = [str(py), "main.py", "--listen", "127.0.0.1", "--port", str(port),
            *config.SERVER_ARGS, *(extra_args or [])]
    log_path = log_file or (config.log_dir() / f"comfyui-{time.strftime('%Y%m%d-%H%M%S')}.log")
    env = config.rocm_env()

    if foreground:  # pragma: no cover - exec replaces this process
        os.chdir(config.comfy_dir())
        os.execvpe(args[0], args, env)

    with open(log_path, "ab") as log:
        log.write(f"\n=== {time.strftime('%F %T')} ltx25 engine start ===\n".encode())
        log.write(("cwd=%s\nenv %s\nargs %s\n" % (config.comfy_dir(), config.ROCM_ENV, args)).encode())
        log.flush()
        subprocess.Popen(
            args, cwd=str(config.comfy_dir()), env=env, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    if not wait_until_ready(c, wait):
        tail = "\n".join(read_log(log_path)[-25:])
        raise EngineError(
            f"engine did not come up on {c.host} within {wait:.0f}s. log tail:\n{tail}"
        )
    return c


def wait_until_ready(c: Comfy, timeout: float) -> bool:
    start = time.time()
    while time.time() - start < timeout:
        if c.alive():
            return True
        time.sleep(1.5)
    return False


def stop(url: str | None = None, patient: float = 15.0) -> bool:
    pid = pid_on_port(url)
    if not pid:
        return False
    try:
        os.kill(pid, signal.SIGINT)
    except ProcessLookupError:
        return False
    except PermissionError as e:
        raise EngineError(f"cannot stop pid {pid}: {e}") from None
    start = time.time()
    while time.time() - start < patient:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.5)
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    return True


def read_log(path: Path | None = None, n: int = 40) -> list[str]:
    """Tail the newest engine log (or a specific one)."""
    if path is None:
        logs = sorted(config.log_dir().glob("comfyui-*.log"), key=lambda p: p.stat().st_mtime)
        if not logs:
            return []
        path = logs[-1]
    try:
        return path.read_text(errors="replace").splitlines()[-n:]
    except Exception:
        return []


def ensure(url: str | None = None, auto_start: bool = True, wait: float = 240.0,
           on_status=None) -> Comfy:
    """Return a live client, starting the engine when allowed."""
    c = client(url)
    if c.alive():
        return c
    if not auto_start:
        raise EngineError(
            f"no engine answering on {c.host}. Start it with: ltx25 serve"
            " (or pass --start to launch it here)"
        )
    if on_status:
        on_status("engine not running - starting ComfyUI (first start takes ~20 s)…")
    c = start(url=c.host, wait=wait)
    if on_status:
        on_status(f"engine ready on {c.host} (ComfyUI {c.version()})")
    return c
