"""One call: spec in, verified mp4 out.

`render()` drives the whole local pipeline - engine, uploads, graph, sampling,
download, ffprobe gate, metadata sidecar - and reports progress through a
callback so both the CLI and the GUI can show the same thing.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from . import config, engine as eng, graph as graphmod, modelzoo, specs, verify
from .comfy import Comfy
from .imageutil import aspect_string, read_image_size

ProgressCB = Callable[[str], None]


class RenderError(RuntimeError):
    pass


@dataclass
class Result:
    spec: specs.RenderSpec
    path: Path | None = None
    comfy_file: str = ""
    prompt_id: str = ""
    seconds_gpu: float = 0.0
    probe: verify.Probe | None = None
    strip: Path | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return bool(self.probe and self.probe.ok and self.path)

    def summary(self) -> str:
        if not self.path:
            return "no output"
        lines = [f"wrote {self.path}",
                 f"{self.probe.describe() if self.probe else ''}",
                 f"gpu time {self.seconds_gpu:.1f}s "
                 f"({self.spec.frames} frames, {self.spec.width}x{self.spec.height})"]
        if self.probe and self.probe.problems:
            lines.append("gate problems: " + "; ".join(self.probe.problems))
        if self.strip:
            lines.append(f"contact sheet {self.strip}")
        lines.append(f"prompt id {self.prompt_id}")
        return "\n".join(lines)


# ------------------------------------------------------------------ input helpers


def size_for_image(image: Path, megapixels: float, two_stage: bool = True) -> tuple[int, int]:
    """Output size matching the photo's aspect at the requested megapixels.

    Snapped to 64 in two-stage mode so the doubled stage-1 latents land exactly
    on the reported size, and so the conditioning image is not centre-cropped.
    """
    import math

    multiple = specs.DIM_2STAGE if two_stage else specs.DIM_MULTIPLE
    w, h = read_image_size(image)
    a = w / h
    hh = math.sqrt(megapixels * 1e6 / a)
    return specs.snap(hh * a, multiple), specs.snap(hh, multiple)


def _ref(upload: dict) -> str:
    """LoadImage wants `subfolder/name`; a bare name only resolves in input/."""
    sub, name = upload.get("subfolder") or "", upload["name"]
    return f"{sub}/{name}" if sub else name


def upload_inputs(c: Comfy, spec: specs.RenderSpec) -> tuple[str | None, str | None]:
    first = last = None
    if spec.mode in ("i2v", "flf2v"):
        src = Path(spec.image).expanduser()
        if not src.is_file():
            raise RenderError(f"first frame not found: {src}")
        first = _ref(c.upload_image(src))
    if spec.mode == "flf2v":
        src = Path(spec.last_frame).expanduser()
        if not src.is_file():
            raise RenderError(f"last frame not found: {src}")
        last = _ref(c.upload_image(src))
    return first, last


# ---------------------------------------------------------------------- preflight


def preflight(c: Comfy, spec: specs.RenderSpec, min_free_gib: float = 0.0,
              on_status: ProgressCB | None = None) -> dict:
    """Check weights, memory and node availability. Returns the engine's node catalog."""
    missing = modelzoo.missing_required()
    if missing:
        raise RenderError(
            "these required LTX-2.5 files are not on disk:\n  " + "\n  ".join(missing)
            + "\n\nfetch them with:\n" + modelzoo.download_command(missing)
        )
    avail = modelzoo.resolve_names()
    for slot, chosen in (("unet", spec.unet), ("clip", spec.clip),
                         ("video_vae", spec.video_vae), ("audio_vae", spec.audio_vae)):
        if chosen and avail.get(slot) and chosen != avail[slot]:
            # not fatal: the user may want bf16 over int8 - just say so
            if on_status:
                on_status(f"note: using {chosen} (auto-picked would be {avail[slot]})")
    if spec.refine and spec.mode != "flf2v" and not avail.get("upscaler"):
        raise RenderError(
            "the two-stage pipeline needs the x2 latent spatial upscaler, which is not "
            "installed. Render with --no-refine, or download "
            "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"
        )
    if min_free_gib:
        # Note: this is *free* RAM, not the model budget - the engine keeps ~90 GiB
        # of weights resident once warm, and renders fine with ~25 GiB left. The
        # guard exists to refuse when something else has already eaten the machine.
        free = config.free_ram_gib()
        if free < min_free_gib:
            raise RenderError(
                f"only {free:.0f} GiB RAM available, refusing to start "
                f"(needs {min_free_gib:.0f} GiB). Close other GPU work or pass --min-free-gib 0."
            )
    # cheap sanity check that the engine knows these node types at all
    try:
        info = c.object_info()
    except Exception:
        return {}
    have = set(info)
    need = {"LTXVConditioning", "LTXVDualCFGGuider", "LTXVEmptyLatentAudio", "LTXVConcatAVLatent",
            "LTXVSeparateAVLatent", "LTXVAudioVAEDecode", "SamplerCustomAdvanced",
            "ManualSigmas", "KSamplerSelect", "CreateVideo", "SaveVideo"}
    if spec.mode == "t2v":
        need |= {"EmptyLTXVLatentVideo"}
    if spec.mode in ("i2v", "flf2v"):
        need |= {"LTXVPreprocess", "LTXVImgToVideoInplace"}
    if spec.mode == "flf2v":
        need |= {"LTXVAddGuide", "LTXVCropGuides"}
    miss = sorted(n for n in need if n not in have)
    if miss:
        raise RenderError(
            f"this ComfyUI ({c.version()}) lacks nodes this graph needs: {', '.join(miss)}. "
            "Update ComfyUI (>= 0.46) and restart the engine."
        )

    return info


# ------------------------------------------------------------------------- render


def render(spec: specs.RenderSpec, host: str | None = None, auto_start: bool = True,
           out: Path | None = None, progress: ProgressCB | None = None,
           min_free_gib: float = 16.0, timeout: float = 5400.0, make_strip: bool = True,
           dry_run: bool = False) -> Result:
    say = progress or (lambda _m: None)

    if not spec.filename_prefix:
        # resolved once, so the graph and the sidecar agree on the name
        spec.filename_prefix = specs.default_prefix(spec)

    moved = snap_to_grid(spec)
    if moved:
        say(f"size snapped {moved[0]}x{moved[1]} -> {spec.width}x{spec.height}: "
            f"the two-stage path samples at half size and doubles, so sizes must sit "
            f"on a {specs.DIM_2STAGE}px grid")

    problems = spec.validate()
    if problems:
        raise RenderError("spec not renderable: " + "; ".join(problems))

    c = eng.ensure(host, auto_start=auto_start, on_status=say)
    res = Result(spec=spec)

    if dry_run:
        first, last = (spec.image, spec.last_frame)
        res.meta["graph"] = graphmod.build(spec, first, last)
        say("dry run: graph built, nothing sent to the GPU")
        return res

    t0 = time.time()
    catalog = preflight(c, spec, min_free_gib, say)

    if spec.mode in ("i2v", "flf2v"):
        say(f"uploading {Path(spec.image).name}"
            + (f" + {Path(spec.last_frame).name}" if spec.mode == "flf2v" else ""))
    first, last = upload_inputs(c, spec)

    g = graphmod.build(spec, first, last)
    if catalog:
        bad = graphmod.check_types(g, catalog)
        if bad:
            raise RenderError("graph does not type-check against this engine:\n  "
                              + "\n  ".join(bad))
    say(f"submitting {len(g)}-node graph to {c.host}")
    res.prompt_id = c.submit(g)
    say(f"prompt {res.prompt_id[:8]} queued")

    t_start = time.time()
    entry = c.wait(res.prompt_id, timeout=timeout,
                   on_progress=lambda label, frac: say(f"{label}" if label else ""))
    res.seconds_gpu = time.time() - t_start

    # where did the file go?
    ref = _find_video_ref(entry)
    if not ref:
        raise RenderError(
            "render finished but the engine reported no video output. "
            f"history outputs: {json.dumps((entry or {}).get('outputs', {}))[:600]}"
        )
    res.comfy_file = "/".join(x for x in (ref.get("subfolder", ""), ref["filename"]) if x)
    say(f"downloading {res.comfy_file}")
    blob = c.fetch_view(ref["filename"], ref.get("subfolder", ""), ref.get("type", "output"))

    dest = out or default_output_path(spec)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(blob)
    res.path = dest

    res.probe = verify.ffprobe(dest, expect_audio=spec.audio, expect_frames=spec.frames,
                              expect_seconds=spec.real_seconds)
    if make_strip and res.probe.ok:
        res.strip = verify.contact_sheet(dest)
    res.meta = {
        "prompt_id": res.prompt_id,
        "engine": c.host,
        "engine_version": c.version(),
        "comfy_output": res.comfy_file,
        "comfy_prefix": spec.filename_prefix,
        "gpu_seconds": round(res.seconds_gpu, 1),
        "wall_seconds": round(time.time() - t0, 1),
        "spec": spec.to_dict(),
        "probe": {k: getattr(res.probe, k) for k in
                  ("width", "height", "frames", "fps", "duration", "vcodec", "acodec", "bytes")},
    }
    sidecar = dest.with_suffix(".json")
    sidecar.write_text(json.dumps(res.meta, indent=2))
    if res.probe.ok:
        say(f"done in {res.seconds_gpu:.1f}s -> {dest}")
    else:
        say("finished but the gate did not pass: " + "; ".join(res.probe.problems))
    return res


def _find_video_ref(entry: dict) -> dict | None:
    """The file SaveVideo reported in this prompt's history entry.

    Only list-valued keys are considered: ComfyUI also puts a plain
    `"animated": true` flag on video outputs, which is not a file list.
    """
    for out in (entry or {}).get("outputs", {}).values():
        if not isinstance(out, dict):
            continue
        for key in ("videos", "gifs", "images"):
            items = out.get(key)
            if not isinstance(items, list):
                continue                      # e.g. "animated": true
            for it in items:
                if not isinstance(it, dict):
                    continue
                name = it.get("filename", "")
                if name.lower().endswith((".mp4", ".webm", ".mov", ".mkv")):
                    return it
    return None


def default_output_path(spec: specs.RenderSpec, stem: str | None = None) -> Path:
    out_dir = config.output_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    words = re.sub(r"[^a-z0-9]+", "-", (stem or spec.prompt).lower()).strip("-")[:44]
    tag = time.strftime("%Y%m%d-%H%M%S")
    name = f"{tag}_{words or spec.mode}_{spec.width}x{spec.height}_{spec.frames}f.mp4"
    return out_dir / name


# ------------------------------------------------------------------- queue helpers


def apply_image_sizing(spec: specs.RenderSpec) -> specs.RenderSpec:
    """For i2v/flf2v with no explicit --size: match the photo's aspect ratio."""
    if spec.mode in ("i2v", "flf2v") and spec.image and not spec.extra.get("size_explicit"):
        try:
            w, h = size_for_image(Path(spec.image), spec.megapixels(),
                                  two_stage=spec.refine and spec.mode != "flf2v")
            spec.width, spec.height = w, h
            spec.extra["aspect"] = aspect_string(w, h)
        except Exception:
            pass
    return spec


def snap_to_grid(spec: specs.RenderSpec) -> tuple[int, int] | None:
    """Move W/H onto the grid the pipeline needs; returns the old size if changed."""
    need = specs.DIM_2STAGE if (spec.refine and spec.mode != "flf2v") else specs.DIM_MULTIPLE
    w, h = specs.snap(spec.width, need), specs.snap(spec.height, need)
    if (w, h) == (spec.width, spec.height):
        return None
    old = (spec.width, spec.height)
    spec.width, spec.height = w, h
    spec.extra["size_snapped_from"] = f"{old[0]}x{old[1]}"
    return old
