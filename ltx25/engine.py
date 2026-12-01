"""ComfyUI server lifecycle for the local engine.

The engine is a long-running process that keeps the 22B transformer resident;
this module starts it with the ROCm settings this APU needs, waits for it to
answer, and hands out a client.  Nothing here is required for rendering if a
server is already up - `ensure()` reuses whatever answers on the port.
"""

from __future__ import annotations

import os
import re
import shutil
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


def pids_on_port(url: str | None = None) -> list[int]:
    """PIDs actually serving the engine port.

    Matching the *listener* matters: a launch through a shell leaves a `bash -c`
    wrapper whose command line also contains "main.py", and signalling that
    wrapper leaves ComfyUI running and orphaned. Ask the kernel who holds the
    socket, and only fall back to reading /proc command lines for python
    processes that carry `main.py --port N` themselves.
    """
    port = _port_of(url or config.DEFAULT_HOST)
    pids = _listener_pids_from_ss(port)
    if pids:
        return pids
    return _comfy_pids_from_proc(port)


def _listener_pids_from_ss(port: int) -> list[int]:
    exe = shutil.which("ss")
    if not exe:
        return []
    try:
        out = subprocess.run([exe, "-ltnp"], capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return []
    pids: list[int] = []
    for line in out.splitlines():
        if f":{port} " not in line and not line.rstrip().endswith(f":{port}"):
            continue
        for m in re.finditer(r"pid=(\d+)", line):
            pid = int(m.group(1))
            if pid != os.getpid() and pid not in pids:
                pids.append(pid)
    return pids


def _comfy_pids_from_proc(port: int) -> list[int]:
    found: list[int] = []
    needles = (f"--port {port}", f"--port={port}")
    for entry in Path("/proc").glob("[0-9]*"):
        try:
            argv = Path(entry, "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        argv = [a.decode("utf-8", "replace") for a in argv if a]
        if not argv:
            continue
        runner = Path(argv[0]).name
        if not (runner.startswith("python") or runner.startswith("comfy")):
            continue                    # skips the bash -c launcher
        if not any("main.py" in a for a in argv):
            continue
        joined = " ".join(argv)
        if any(n in joined for n in needles) and int(entry.name) != os.getpid():
            found.append(int(entry.name))
    return found


def pid_on_port(url: str | None = None) -> int | None:
    pids = pids_on_port(url)
    return pids[0] if pids else None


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
          log_file: Path | None = None, foreground: bool = False,
          listen: str = "127.0.0.1") -> Comfy:
    """Launch the local ComfyUI server and wait until it answers.

    `listen` stays on loopback by default: the front end proxies the engine, so
    other devices do not need it. Exposing ComfyUI hands out its whole queue and
    file tree to anyone on the network, with no authentication of any kind.
    """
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
    args = [str(py), "main.py", "--listen", listen, "--port", str(port),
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


def stop(url: str | None = None, patient: float = 20.0) -> bool:
    """SIGINT every process serving the engine port, SIGKILL the stubborn ones."""
    pids = pids_on_port(url)
    if not pids:
        return False
    for pid in pids:
        try:
            os.kill(pid, signal.SIGINT)
        except ProcessLookupError:
            continue
        except PermissionError as e:
            raise EngineError(f"cannot stop pid {pid}: {e}") from None
    start = time.time()
    while time.time() - start < patient:
        if not pids_on_port(url):
            return True
        time.sleep(0.5)
    for pid in pids_on_port(url):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    return not pids_on_port(url)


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
