"""The LTX-2.5 file manifest (from https://huggingface.co/Lightricks/LTX-2.5)
and discovery of the weights that are already on this machine.

The model ships as a *split, Comfy-aligned pack*: one .safetensors per
component, and the ComfyUI folder names are the first path element.  That makes
"which files should exist" and "where do they go" the same question, so this
module can both verify an install and print the exact `hf download` command for
whatever is missing.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from . import config

HF_REPO = "Lightricks/LTX-2.5"

# role -> (ComfyUI model subfolder, official filename, bytes, notes)
MANIFEST: dict[str, tuple[str, str, int, str]] = {
    "unet_distilled_int8": (
        "diffusion_models",
        "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors",
        21_504_034_224,
        "distilled DiT, Comfy int8 - the right one for a 128 GiB unified-memory box",
    ),
    "unet_distilled_bf16": (
        "diffusion_models",
        "ltx-2.5-22b-distilled-transformer-bf16.safetensors",
        42_018_190_584,
        "distilled DiT, bf16 (8 steps, CFG 1)",
    ),
    "unet_dev_int8": (
        "diffusion_models",
        "ltx-2.5-22b-dev-transformer-comfy-int8-convrot.safetensors",
        21_504_034_224,
        "full/trainable DiT, Comfy int8",
    ),
    "unet_dev_bf16": (
        "diffusion_models",
        "ltx-2.5-22b-dev-transformer-bf16.safetensors",
        42_018_190_584,
        "full/trainable DiT, bf16",
    ),
    "clip_int8": (
        "text_encoders",
        "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors",
        15_372_969_374,
        "Gemma 4 12B text encoder + projections, Comfy int8",
    ),
    "clip_bf16": (
        "text_encoders",
        "gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
        26_263_858_182,
        "Gemma 4 12B text encoder + projections, bf16",
    ),
    "video_vae": (
        "vae",
        "ltx-2.5-video-vae-bf16.safetensors",
        1_472_223_346,
        "DiffVAE decoder - higher quality, heavier",
    ),
    "video_vae_conv": (
        "vae",
        "ltx-2.5-video-vae-conv-bf16.safetensors",
        1_452_269_922,
        "Conv VAE - faster, lighter",
    ),
    "audio_vae": (
        "vae",
        "ltx-2.5-audio-vae-bf16.safetensors",
        364_866_540,
        "audio VAE + vocoder (synchronised sound)",
    ),
    "spatial_upscaler": (
        "latent_upscale_models",
        "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
        995_778_752,
        "x2 latent upscaler - required by the two-stage pipeline",
    ),
    "temporal_upscaler": (
        "latent_upscale_models",
        "ltx-2.5-latent-temporal-upscaler-x2-bf16-1.0.safetensors",
        261_944_000,
        "x2 temporal upscaler",
    ),
    "distilled_lora": (
        "loras",
        "ltx-2.5-22b-distilled-lora-450-bf16.safetensors",
        8_899_889_568,
        "distilled LoRA for dev-transformer workflows",
    ),
    "duration_head": (
        "model_patches",
        "ltx-2.5-duration-head-bf16.safetensors",
        3_843_690,
        "auto duration from the prompt (ltx-pipelines / ModelPatchLoader)",
    ),
}

# what a render absolutely needs; everything else is optional quality-of-life
REQUIRED = ("unet", "clip", "video_vae", "audio_vae", "spatial_upscaler")

# search order for "already downloaded": ComfyUI's own tree first (that is what
# the engine can actually load by file name), then loose downloads and the
# huggingface hub cache.
def search_roots() -> list[Path]:
    roots: list[Path] = []
    for p in [
        config.comfy_dir() / "models",
        config.home_dir() / "Documents/development/ltx2-models",
        config.home_dir() / "Downloads",
        config.home_dir() / ".cache/huggingface/hub",
    ]:
        if p.exists() and p not in roots:
            roots.append(p)
    return roots


@dataclass
class Weight:
    role: str
    filename: str
    path: Path | None
    bytes_on_disk: int = 0
    expected_bytes: int = 0
    source: str = ""  # "comfy" | "cache" | "loose" | ""

    @property
    def present(self) -> bool:
        return self.path is not None and self.path.stat().st_size > 0 if self.path else False

    @property
    def size_ok(self) -> bool:
        return bool(self.expected_bytes) and self.bytes_on_disk >= self.expected_bytes * 0.995

    @property
    def gib(self) -> float:
        return self.bytes_on_disk / 1073741824.0


def _scan(root: Path, subdir: str, filename: str) -> Path | None:
    """Find one weight file under `root` without walking the whole tree.

    Order: the ComfyUI-layout path, then the flat path (loose downloads), then a
    depth-limited walk that still finds huggingface-hub snapshot symlinks.
    """
    for cand in (root / subdir / filename, root / filename):
        if cand.is_file():
            return cand
    # <hub>/models--Lightricks--LTX-2.5/snapshots/<rev>/<subdir>/<file>
    for snapshot in sorted(root.glob("models--*/snapshots/*")):
        cand = snapshot / subdir / filename
        if cand.is_file():
            return cand
        cand = snapshot / filename
        if cand.is_file():
            return cand
    # bounded walk (depth 4, hidden dirs skipped) for anything else
    best: Path | None = None
    root_str = str(root)
    for dirpath, dirnames, filenames in os.walk(root_str):
        depth = dirpath[len(root_str):].count(os.sep)
        if depth >= 4:
            dirnames[:] = []
            continue
        dirnames[:] = [d for d in dirnames if not d.startswith((".", "_")) and d != "node_modules"]
        if filename in filenames:
            p = Path(dirpath) / filename
            if ".lock" in dirpath or not p.is_file():
                continue
            if best is None or len(str(p)) < len(str(best)):
                best = p
    return best


def inventory() -> dict[str, Weight]:
    """Locate every manifest file on disk, cheapest root first."""
    out: dict[str, Weight] = {}
    comfy_models = config.comfy_dir() / "models"
    for role, (subdir, fname, size, _note) in MANIFEST.items():
        key = role
        found: Path | None = None
        source = ""
        for root in search_roots():
            p = _scan(root, subdir, fname)
            if p:
                found = p
                source = "comfy" if root == comfy_models else (
                    "cache" if "huggingface" in str(root) else "loose"
                )
                break
        out[key] = Weight(
            role=role,
            filename=fname,
            path=found,
            bytes_on_disk=found.stat().st_size if found and found.exists() else 0,
            expected_bytes=size,
            source=source,
        )
    return out


def resolve_names(inv: dict[str, Weight] | None = None) -> dict[str, str]:
    """ComfyUI-relative file names to use for the loaders.

    Prefers the quantised (int8) pair when both are present: on a 128 GiB
    unified-memory APU bf16 DiT (40 GiB) + bf16 Gemma (25 GiB) leaves too little
    headroom for a 720p decode.
    """
    inv = inv or inventory()

    def pick(*roles: str) -> str:
        for r in roles:
            w = inv.get(r)
            if w and w.present:
                return w.filename
        return ""

    return {
        "unet": pick("unet_distilled_int8", "unet_distilled_bf16", "unet_dev_int8", "unet_dev_bf16"),
        "clip": pick("clip_int8", "clip_bf16"),
        "video_vae": pick("video_vae", "video_vae_conv"),
        "audio_vae": pick("audio_vae"),
        "upscaler": pick("spatial_upscaler"),
    }


def missing_required(inv: dict[str, Weight] | None = None) -> list[str]:
    inv = inv or inventory()
    names = resolve_names(inv)
    out = []
    for slot, key in (("unet", "unet"), ("clip", "clip"), ("video_vae", "video_vae"),
                      ("audio_vae", "audio_vae"), ("upscaler", "spatial_upscaler")):
        if not names.get(slot):
            role = {
                "unet": "unet_distilled_int8",
                "clip": "clip_int8",
                "video_vae": "video_vae",
                "audio_vae": "audio_vae",
                "upscaler": "spatial_upscaler",
            }[key]
            out.append(MANIFEST[role][1])
    return out


def download_command(missing: list[str] | None = None, dest: Path | None = None) -> str:
    """The exact command to fetch what is absent (repo is gated - `hf auth login` first)."""
    missing = missing if missing is not None else missing_required()
    if not missing:
        return ""
    paths = []
    for f in missing:
        for _role, (subdir, fname, _s, _n) in MANIFEST.items():
            if fname == f:
                paths.append(f"{subdir}/{fname}")
                break
    dest = dest or (config.comfy_dir() / "models")
    lines = [f"hf auth login  # gated repo: accept the LTX-2.5 license first",
             f"hf download {HF_REPO} \\"]
    lines += [f"  {p} " + ("\\" if i < len(paths) - 1 else "") for i, p in enumerate(paths)]
    lines.append(f"  --local-dir {dest}")
    return "\n".join(lines)


def comfy_available_files(node_field: str, url: str | None = None) -> list[str]:
    """Live list from a running engine (what its loader combo box actually offers)."""
    from .comfy import Comfy

    c = Comfy(url or config.DEFAULT_HOST)
    try:
        return c.model_names(node_field)
    except Exception:
        return []


def report(url: str | None = None, as_json: bool = False) -> str:
    inv = inventory()
    names = resolve_names(inv)
    missing = missing_required(inv)
    if as_json:
        return json.dumps(
            {
                "repo": HF_REPO,
                "comfy_home": str(config.comfy_dir()),
                "weights": {
                    r: {"file": w.filename, "present": w.present, "gib": round(w.gib, 2),
                        "where": str(w.path) if w.path else None, "source": w.source,
                        "complete": w.size_ok}
                    for r, w in inv.items()
                },
                "selected": names,
                "missing_required": missing,
            },
            indent=2,
        )
    width = max(len(f) for _s, f, _b, _n in MANIFEST.values())
    subw = max(len(s) for s, _f, _b, _n in MANIFEST.values())
    lines = [f"model source: https://huggingface.co/{HF_REPO}",
             f"engine tree : {config.comfy_dir()}", ""]
    for role, (subdir, fname, _size, note) in MANIFEST.items():
        wt = inv[role]
        mark = "ok " if wt.present and wt.size_ok else ("?? " if wt.present else "-- ")
        size = f"{wt.gib:6.1f} GiB" if wt.present else "       -"
        lines.append(f" {mark}{subdir:<{subw}}  {fname:<{width}}  {size}  "
                     f"{wt.source or 'not downloaded'}")
    lines.append("")
    lines.append(f" key: ok = present and full size, ?? = present but smaller than the "
                 f"official file, -- = not on disk")
    lines.append("")
    lines.append("selected for rendering:")
    lines += [f"   {k:<10} {v}" for k, v in names.items() if v]
    if missing:
        lines.append("!! missing required files:")
        lines += [f"   - {m}" for m in missing]
        lines.append("")
        lines.append("   fetch with:")
        lines += ["   " + l for l in download_command(missing).splitlines()]
    else:
        lines.append("all required files present - nothing to download.")
    if url:
        live = comfy_available_files("unet_name", url)
        if live:
            lines.append("")
            lines.append(f"engine (running) offers {len(live)} diffusion model(s):")
            lines += [f"   - {x}" for x in live]
    return "\n".join(lines)
