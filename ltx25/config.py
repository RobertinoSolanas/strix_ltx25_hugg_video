"""Paths, environment and hardware facts for the local LTX-2.5 app.

Everything is discovered at runtime; nothing is hard-coded to one checkout
except the *candidate* lists, and every value can be overridden by an
environment variable or a CLI flag.
"""

from __future__ import annotations

import os
import re
import shutil
import socket
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------- paths

APP_NAME = "ltx25"

HOME = Path.home()
REPO_ROOT = Path(__file__).resolve().parent.parent

# Problems found while resolving the environment (e.g. a typo'd LTX25_COMFY_HOME).
# Surfaced by `doctor` and printed once by render commands.
ENV_NOTES: list[str] = []


def _env_path(*names: str) -> Path | None:
    for n in names:
        v = os.environ.get(n)
        if v:
            p = Path(v).expanduser()
            if p.exists():
                return p
    return None


def comfy_home() -> Path:
    """Root of the ComfyUI install that owns the already-downloaded LTX-2.5 weights.

    The root is the directory *containing* `ComfyUI/main.py`. Both obvious ways
    of pointing at it are accepted, because guessing which one a person meant is
    a needless footgun:

        LTX25_COMFY_HOME=~/src/comfyui_home            # the root
        LTX25_COMFY_HOME=~/src/comfyui_home/ComfyUI    # the checkout itself
    """
    for name in ("LTX25_COMFY_HOME", "COMFY_HOME"):
        v = os.environ.get(name)
        if not v:
            continue
        p = Path(v).expanduser()
        if (p / "main.py").is_file():                 # given the checkout itself
            return p.parent.resolve()
        if (p / "ComfyUI" / "main.py").is_file():     # given the root
            return p.resolve()
        # set but unusable: remember it so the CLI can say so instead of quietly
        # rendering against a tree the user did not ask for
        note = f"{name}={v} ignored - no ComfyUI/main.py found there"
        if note not in ENV_NOTES:
            ENV_NOTES.append(note)
    candidates = [
        HOME / "Documents/development/comfyui_flu2_strix_halo",
    ]
    for c in candidates:
        if (c / "ComfyUI" / "main.py").exists():
            return c.resolve()
    # last resort: a sibling checkout of this repo
    for c in sorted(REPO_ROOT.parent.glob("comfyui*")):
        if (c / "ComfyUI" / "main.py").exists():
            return c.resolve()
    return (HOME / "comfyui").resolve()


def comfy_dir() -> Path:
    return comfy_home() / "ComfyUI"


def home_dir() -> Path:
    return HOME


def comfy_venv_python() -> Path:
    """Interpreter used to run the ComfyUI *server* (its own deps live there)."""
    p = _env_path("LTX25_COMFY_PYTHON")
    if p:
        return p
    for cand in (".comfyui", "venv", ".venv"):
        exe = comfy_home() / cand / "bin" / "python"
        if exe.exists():
            return exe
    return Path(sys_executable())


def sys_executable() -> str:  # pragma: no cover - trivial
    import sys

    return sys.executable


def output_dir() -> Path:
    """Where the app copies finished clips (ComfyUI keeps its own copy)."""
    p = os.environ.get("LTX25_OUTPUT_DIR")
    return Path(p).expanduser().resolve() if p else (REPO_ROOT / "renders").resolve()


def recordings_dir() -> Path:
    """Durable home for voice recordings the user chose to keep.

    Deliberately outside the `.ltx25` scratch tree, which `ltx25 clean` prunes.
    """
    p = os.environ.get("LTX25_RECORDINGS_DIR")
    d = Path(p).expanduser().resolve() if p else (REPO_ROOT / "recordings").resolve()
    d.mkdir(parents=True, exist_ok=True)
    return d


def scratch_dirs() -> list[Path]:
    """Uploads and voice previews: temporary, safe to prune."""
    return [tmp_dir() / "uploads", tmp_dir() / "tts"]


def tmp_dir() -> Path:
    p = REPO_ROOT / ".ltx25"
    p.mkdir(parents=True, exist_ok=True)
    return p


def log_dir() -> Path:
    p = tmp_dir() / "logs"
    p.mkdir(parents=True, exist_ok=True)
    return p


# ------------------------------------------------------------------- engine address

DEFAULT_HOST = os.environ.get("LTX25_HOST", "http://127.0.0.1:8188")
GUI_PORT = int(os.environ.get("LTX25_GUI_PORT", "8899"))
CONNECT_TIMEOUT = float(os.environ.get("LTX25_CONNECT_TIMEOUT", "4"))


# --------------------------------------------------------------------- ROCm specifics

# Verified on gfx1151 (Strix Halo) unified-memory APUs.  Both flags are mandatory:
#   HSA_ENABLE_SDMA=0  - avoids kernel hangs under GTT pressure when the GPU
#                        allocates from system RAM (the usual UMA failure mode)
#   HSA_XNACK=1        - correct memory-fault semantics for GTT pages
ROCM_ENV = {
    "HSA_ENABLE_SDMA": "0",
    "HSA_XNACK": "1",
}

# Flags the local ComfyUI is started with.  `--use-ck-attention` measured ~9 %
# faster end-to-end than torch SDPA on gfx1151 with identical output.
SERVER_ARGS = [
    "--disable-smart-memory",
    "--use-ck-attention",
]


def rocm_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env.update(ROCM_ENV)
    if extra:
        env.update(extra)
    return env


# ----------------------------------------------------------------------- hardware


@dataclass
class Hardware:
    gpu_name: str = "unknown"
    gfx_version: str = ""
    vram_total_gib: float = 0.0
    ram_total_gib: float = 0.0
    ram_available_gib: float = 0.0
    disk_free_gib: float = 0.0
    is_unified: bool = True
    notes: list[str] = field(default_factory=list)


def _rocm_smi() -> dict[str, str]:
    exe = shutil.which("rocm-smi")
    if not exe:
        return {}
    try:
        out = subprocess.run(
            [exe, "--showproductname", "--showmeminfo", "vram", "--showid"],
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout
    except Exception:
        return {}
    info: dict[str, str] = {}
    for line in out.splitlines():
        m = re.match(r"^\s*(GPU\[\d+\])\s*:\s*([^:]+?)\s*:\s*(.*)$", line)
        if m:
            info[m.group(2).strip().lower()] = m.group(3).strip()
    return info


def _meminfo() -> tuple[float, float]:
    total = avail = 0.0
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, _, v = line.partition(":")
            kb = float(v.strip().split()[0])
            if k == "MemTotal":
                total = kb / 1048576.0
            elif k == "MemAvailable":
                avail = kb / 1048576.0
    except Exception:
        pass
    return total, avail


def hardware() -> Hardware:
    hw = Hardware()
    info = _rocm_smi()
    hw.gpu_name = info.get("card series") or info.get("card model") or "unknown"
    hw.gfx_version = info.get("gfx version") or ""
    vb = info.get("vram total memory (b)")
    if vb and vb.isdigit():
        hw.vram_total_gib = int(vb) / 1073741824.0
    hw.ram_total_gib, hw.ram_available_gib = _meminfo()
    try:
        hw.disk_free_gib = shutil.disk_usage(str(comfy_dir()))[2] / 1073741824.0
    except Exception:
        hw.disk_free_gib = 0.0
    # On an APU the "VRAM" reported by rocm-smi is a small carve-out; the real
    # budget is system RAM (unified).  1 GiB or less total => definitely unified.
    hw.is_unified = hw.vram_total_gib <= 4.0 or " Radeon " in hw.gpu_name
    if hw.is_unified:
        hw.notes.append(
            "unified memory: the GPU budget is system RAM "
            f"({hw.ram_total_gib:.0f} GiB), not the {hw.vram_total_gib:.1f} GiB "
            "carve-out rocm-smi reports"
        )
    if hw.gfx_version and hw.gfx_version not in ("gfx1151",):
        hw.notes.append(f"gfx target {hw.gfx_version}")
    return hw


# ------------------------------------------------------------------ LAN exposure

# The front end listens on loopback unless asked otherwise. Opening it to the
# local network is a real decision: this app has no accounts, and a render
# consumes most of the machine. So `--lan` binds 0.0.0.0 *and* arms a shared
# token, which every non-loopback request must present.
LAN_BIND = "0.0.0.0"


def gui_bind(explicit: str | None = None) -> str:
    """Bind address for the front end (CLI flag beats env beats loopback)."""
    return (explicit or os.environ.get("LTX25_GUI_BIND") or "127.0.0.1").strip()


def open_bind(bind: str) -> bool:
    return bind in ("0.0.0.0", "::", "*")


def gui_token(explicit: str | None = None) -> str | None:
    """Shared token required from non-loopback clients (None = open network)."""
    if explicit:
        return explicit
    v = os.environ.get("LTX25_GUI_TOKEN", "").strip()
    return v or None


def lan_ipv4() -> list[str]:
    """Reachable IPv4 addresses of this machine, primary first."""
    addrs: list[str] = []
    try:
        # the interface the default route uses is the one clients will reach
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("192.168.1.1", 1))
            addrs.append(s.getsockname()[0])
        finally:
            s.close()
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip not in addrs and not ip.startswith("127."):
                addrs.append(ip)
    except OSError:
        pass
    return addrs


def port_open(url: str = DEFAULT_HOST) -> bool:
    """True when something already answers on the engine's /system_stats."""
    from .comfy import Comfy

    return Comfy(url).alive()


def free_ram_gib() -> float:
    return _meminfo()[1]


def pick_free_port(preferred: int = GUI_PORT) -> int:
    for p in (preferred, preferred + 1, preferred + 7, 8901):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    return 0
