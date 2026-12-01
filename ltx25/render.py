"""One call: spec in, verified mp4 out.

`render()` drives the whole local pipeline - engine, uploads, graph, sampling,
download, ffprobe gate, metadata sidecar - and reports progress through a
callback so both the CLI and the GUI can show the same thing.
"""

from __future__ import annotations

import json
import re
import shutil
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


def upload_inputs(c: Comfy, spec: specs.RenderSpec) -> tuple[str | None, str | None, str | None]:
    """Upload conditioning media. Returns (first_frame_ref, last_frame_ref, audio_ref)."""
    first = last = audio = None
    if spec.mode in ("i2v", "flf2v", "a2v") and spec.image:
        src = Path(spec.image).expanduser()
        if not src.is_file():
            raise RenderError(f"first frame not found: {src}")
        first = _ref(c.upload_image(src))
    if spec.mode == "flf2v":
        src = Path(spec.last_frame).expanduser()
        if not src.is_file():
            raise RenderError(f"last frame not found: {src}")
        last = _ref(c.upload_image(src))
    if spec.mode == "a2v":
        src = Path(spec.audio_source).expanduser()
        if not src.is_file():
            raise RenderError(f"audio file not found: {src}")
        # LoadAudio lists only input/ in its widget, but resolves subfolder paths
        audio = _ref(c.upload_image(src))
    return first, last, audio


# ---------------------------------------------------------------------- preflight


def audio_length(path: str | Path) -> float:
    """Seconds of audio in a file (ffprobe)."""
    import subprocess
    exe = shutil.which("ffprobe")
    if not exe:
        raise RenderError("ffprobe is needed to size the clip from the audio file")
    out = subprocess.run([exe, "-v", "error", "-show_entries", "format=duration",
                          "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
                         capture_output=True, text=True, timeout=60)
    try:
        return float(out.stdout.strip())
    except ValueError:
        raise RenderError(f"could not read the duration of {path}: {out.stdout!r}") from None


def adopt_audio_length(spec: specs.RenderSpec) -> None:
    """a2v: the clip length follows the audio, like the official workflow."""
    if spec.mode != "a2v" or not spec.audio_source:
        return
    total = audio_length(Path(spec.audio_source).expanduser()) - max(0.0, spec.audio_start)
    if spec.audio_duration:
        total = min(total, spec.audio_duration)
    if spec.specified_seconds:                      # -d wins if the user set it
        total = min(total, spec.seconds)
    total = max(0.5, min(total, specs.MAX_SECONDS))
    spec.audio_duration = round(total, 3)
    spec.seconds = round(total, 3)


def selected_weight_gib(spec: specs.RenderSpec) -> float:
    """Size of the files this render will page in (the real memory demand)."""
    inv = modelzoo.inventory()
    total = 0.0
    for name in (spec.unet, spec.clip, spec.video_vae, spec.audio_vae,
                 spec.upscaler if (spec.refine and spec.mode != "flf2v") else ""):
        if not name:
            continue
        for w in inv.values():
            if w.filename == name and w.present:
                total += w.gib
                break
    return total


def engine_resident_gib(c: Comfy) -> float:
    """What the engine already holds on device (0 when it evicted everything)."""
    try:
        st = c.system_stats()
        dev = (st.get("devices") or [{}])[0]
        return (dev.get("torch_vram_total") or 0) / 1073741824
    except Exception:
        return 0.0


def make_room(c: Comfy, want_gib: float, on_status: ProgressCB | None = None,
              wait: float = 25.0) -> float:
    """Ask the engine to release cached models, then report free RAM again."""
    say = on_status or (lambda _m: None)
    try:
        c.free(unload=True, rest=True)
    except Exception as e:
        say(f"could not ask the engine to free memory ({e.__class__.__name__})")
    deadline = time.time() + wait
    free = config.free_ram_gib()
    while time.time() < deadline and free < want_gib:
        time.sleep(2)
        free = config.free_ram_gib()
    return free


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
        # Two different situations look the same in `free`:
        #   * the engine still holds this render's weights  -> a few GiB headroom is fine
        #   * the engine evicted them (or just started)     -> it must page in ~35 GiB
        # The second one is what wedges a Strix Halo: the loader thrashes swap, the
        # GPU sits at 0 % and the render never finishes. So ask the engine how much
        # it already has, and demand the weight budget when it has nothing.
        say = on_status or (lambda _m: None)
        resident = engine_resident_gib(c)
        need = min_free_gib
        if resident < 8.0:
            need = max(min_free_gib, 1.2 * selected_weight_gib(spec))
        free = config.free_ram_gib()
        if free < need:
            say(f"{free:.0f} GiB free, this render wants ~{need:.0f} GiB "
                f"(engine holds {resident:.0f} GiB) - asking ComfyUI to release its cache")
            free = make_room(c, need, say)
        if free < need:
            raise RenderError(
                f"only {free:.0f} GiB RAM available; this render wants ~{need:.0f} GiB "
                f"(weights ~{selected_weight_gib(spec):.0f} GiB, engine resident "
                f"{resident:.0f} GiB).\n"
                f"  close other GPU users (TTS server, other ComfyUI instances, browsers)\n"
                f"  or shrink the job: --preset draft, fewer --megapixels, --no-refine\n"
                f"  or take the risk: --min-free-gib 0"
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
    if spec.mode == "a2v":
        need |= {"LoadAudio", "TrimAudioDuration", "LTXVAudioVAEEncode", "SolidMask",
                 "SetLatentNoiseMask", "CFGGuider"}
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

    adopt_audio_length(spec)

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
        # local paths stand in for uploaded names; nothing is submitted anyway
        res.meta["graph"] = graphmod.build(spec, spec.image, spec.last_frame, spec.audio_source)
        say("dry run: graph built, nothing sent to the GPU")
        return res

    t0 = time.time()
    catalog = preflight(c, spec, min_free_gib, say)

    media = []
    if spec.mode in ("i2v", "flf2v", "a2v") and spec.image:
        media.append(Path(spec.image).name)
    if spec.mode == "flf2v":
        media.append(Path(spec.last_frame).name)
    if spec.mode == "a2v":
        media.append(f"{Path(spec.audio_source).name} ({spec.audio_length or spec.seconds:.2f}s)")
    if media:
        say("uploading " + " + ".join(media))
    first, last, audio_up = upload_inputs(c, spec)

    g = graphmod.build(spec, first, last, audio_up)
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
    """For image-conditioned modes with no explicit --size: match the photo's aspect."""
    if spec.mode in ("i2v", "flf2v", "a2v") and spec.image and not spec.extra.get("size_explicit"):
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
