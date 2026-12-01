"""LTX-2.5 generation constraints, schedules and presets.

Sources (both authoritative, checked 2026-11-30):
  * model card  https://huggingface.co/Lightricks/LTX-2.5
      - "Frame count: num_frames % 8 == 1 (1, 9, 17, ..., 121, ...)"
      - "Width and height divisible by 32"
      - distilled DiT: "Fixed 8-step schedule, CFG=1"
      - two-stage recipe: stage 1 at half resolution, x2 latent spatial
        upscaler, stage 2 with the short `STAGE_2_DISTILLED_SIGMA_VALUES`
  * ComfyUI's shipped official templates
      `video_ltx2_5_{t2v,i2v,flf2v}.json` (subgraph "… (LTX-2.5)"), which carry
      the exact sigma strings, the euler_ancestral sampler, DualCFG(1, 1),
      img_compression 18, i2v strength 0.7 in stage 1 / 1.0 in stage 2 and a
      tiled VAE decode of 512/64/64/16.
"""

from __future__ import annotations

import math
import re
import time
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Any

# ----------------------------------------------------------------- hard constraints

FRAME_MODULUS = 8  # num_frames % 8 == 1
DIM_MULTIPLE = 32  # width & height divisible by 32
DIM_2STAGE = 64    # ... and by 64 when the x2 latent upscaler doubles stage 1
MIN_DIM = 64
MAX_SECONDS = 20.0

# ---------------------------------------------------------------------- schedules

# stage 1 of the distilled two-stage pipeline (8 steps)
STAGE1_SIGMAS: tuple[float, ...] = (
    1.0,
    0.99375,
    0.9875,
    0.98125,
    0.975,
    0.909375,
    0.725,
    0.421875,
    0.0,
)
# stage 2 (after the x2 latent upscaler) - 3 steps, noise_scale == sigmas[0]
STAGE2_SIGMAS: tuple[float, ...] = (0.85, 0.7250, 0.4219, 0.0)

NEGATIVE_DEFAULT = "pc game, console game, video game, cartoon, childish, ugly"

# The 16:9 menu from ComfyUI's LTX-2.5 template notes, as published (32-px grid).
# Reference only: the two-stage pipeline doubles half-size latents, so actual
# output sizes are chosen on a 64-px grid by resolution_for() below.
RES_TABLE_16_9 = {
    0.2: (608, 352),
    0.3: (736, 416),
    0.4: (864, 480),
    0.5: (960, 544),
    0.6: (1056, 608),
    0.7: (1152, 640),
    0.8: (1216, 672),
    0.9: (1280, 736),
    0.98: (1344, 768),
    1.0: (1376, 768),
    1.2: (1504, 832),
    1.5: (1664, 928),
    1.8: (1824, 1024),
    2.0: (1920, 1088),
}

ASPECTS = {
    "16:9": 16 / 9,
    "9:16": 9 / 16,
    "1:1": 1.0,
    "4:3": 4 / 3,
    "3:4": 3 / 4,
    "21:9": 21 / 9,
    "2.39:1": 2.39,
}


# ----------------------------------------------------------------------- helpers


def floor32(v: float) -> int:
    return max(MIN_DIM, int(v) // DIM_MULTIPLE * DIM_MULTIPLE)


def ceil32(v: float) -> int:
    return max(MIN_DIM, -(-int(v) // DIM_MULTIPLE) * DIM_MULTIPLE)


def normalize_frames(seconds: float, fps: float) -> int:
    """Clip length in frames satisfying the model's `frames % 8 == 1` rule."""
    n = int(round(float(seconds) * float(fps)))
    n = max(FRAME_MODULUS, n // FRAME_MODULUS * FRAME_MODULUS)
    return n + 1


def frames_to_seconds(frames: int, fps: float) -> float:
    return (frames - 1) / float(fps)


def parse_aspect(spec: str) -> float:
    if spec in ASPECTS:
        return ASPECTS[spec]
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*[:x/]\s*(\d+(?:\.\d+)?)\s*", spec)
    if not m:
        raise ValueError(f"cannot read aspect {spec!r} (try 16:9, 1:1, 9:16, 2.39:1)")
    return float(m.group(1)) / float(m.group(2))


def snap(v: float, multiple: int) -> int:
    """Nearest legal dimension (>= 2*multiple so a halved stage still works)."""
    return max(multiple, int(round(float(v) / multiple)) * multiple)


def resolution_for(megapixels: float, aspect: str | float = "16:9",
                   multiple: int = 64, max_side: int = 2560) -> tuple[int, int]:
    """Output size for a megapixel target on a grid that survives halving.

    Two-stage sampling runs at half size and doubles through the x2 latent
    upscaler, so the reachable sizes are multiples of 64 (2 x the model's 32-px
    grid) - and the file really is the size reported. Rather than rounding each
    side independently (which bends the aspect ratio), every legal width is
    scored: aspect error counts three times as much as area error, so 0.9 MP at
    16:9 becomes 1280x704 rather than 1280x768.
    """
    a = parse_aspect(aspect) if isinstance(aspect, str) else float(aspect)
    target = max(0.05, float(megapixels)) * 1e6
    best_size, best_score = None, float("inf")
    for w in range(multiple, max_side + 1, multiple):
        h = max(multiple, round(w / a / multiple) * multiple)
        score = 3.0 * abs(w / h - a) / a + abs(w * h - target) / target
        if score < best_score:
            best_size, best_score = (w, h), score
    return best_size or (snap(math.sqrt(target * a), multiple),
                         snap(math.sqrt(target / a), multiple))


def parse_size(spec: str) -> tuple[int, int]:
    m = re.fullmatch(r"\s*(\d{2,5})\s*[xX*]\s*(\d{2,5})\s*", spec)
    if not m:
        raise ValueError(f"cannot read size {spec!r} (expected e.g. 1280x720)")
    return (int(m.group(1)), int(m.group(2)))


def stage2_sigmas(steps: int) -> tuple[float, ...]:
    """Refine schedule for `steps` denoising steps, always starting at 0.85.

    3 steps -> the official string. Fewer steps drop intermediate points but keep
    the 0.85 entry, because that first step is what buries the upscaler's blur;
    more steps subdivide the 0.85 -> 0.4219 span geometrically, then go to 0.
    """
    steps = max(1, int(steps))
    body = STAGE2_SIGMAS[:-1]                      # (0.85, 0.725, 0.4219)
    if steps <= len(body):
        if steps == 1:
            return (body[0], 0.0)
        idx = [round(i * (len(body) - 1) / (steps - 1)) for i in range(steps)]
        return tuple(body[i] for i in idx) + (0.0,)
    top, last = body[0], body[-1]
    return tuple(round(top * (last / top) ** (i / (steps - 1)), 5) for i in range(steps)) + (0.0,)


def sigma_string(vals: tuple[float, ...]) -> str:
    """ComfyUI's ManualSigmas text, keeping the decimal point the template uses."""
    out = []
    for v in vals:
        s = f"{v:.6f}".rstrip("0")
        out.append(s + "0" if s.endswith(".") else s)
    return ", ".join(out)


# -------------------------------------------------------------------------- presets


@dataclass
class Preset:
    name: str
    megapixels: float
    fps: int
    refine_steps: int
    tile_size: int
    temporal_size: int
    img_compression: int
    note: str


PRESETS: dict[str, Preset] = {
    "draft": Preset(
        name="draft",
        megapixels=0.30,
        fps=24,
        refine_steps=1,
        tile_size=512,
        temporal_size=32,
        img_compression=18,
        note="~0.3 MP + 1 refine step: fastest look at an idea",
    ),
    "standard": Preset(
        name="standard",
        megapixels=0.9,
        fps=24,
        refine_steps=3,
        tile_size=512,
        temporal_size=64,
        img_compression=18,
        note="official template shape: 1280x736 + 3 refine steps",
    ),
    "quality": Preset(
        name="quality",
        megapixels=1.5,
        fps=24,
        refine_steps=3,
        tile_size=512,
        temporal_size=32,
        img_compression=15,
        note="1664x928 + 3 refine steps, slower decode; needs a quiet machine",
    ),
}


# --------------------------------------------------------------------------- spec


@dataclass
class RenderSpec:
    """Everything needed to build one graph.  Plain data - JSON round-trips."""

    mode: str = "t2v"  # t2v | i2v | flf2v
    prompt: str = ""
    negative: str = NEGATIVE_DEFAULT
    seconds: float = 5.0
    specified_seconds: bool = False   # a2v: the audio decides the length unless set
    fps: int = 24
    width: int = 1280
    height: int = 736
    preset: str = "standard"

    seed: int = 42
    cfg: float = 1.0
    audio_cfg: float = 1.0
    sampler: str = "euler_ancestral"

    # audio conditioning (a2v: the audio drives the picture and is muxed as-is)
    audio_source: str | None = None   # local wav/mp3/ogg path
    audio_start: float = 0.0
    audio_duration: float | None = None

    # image conditioning
    image: str | None = None  # first frame (i2v / flf2v / a2v)
    last_frame: str | None = None
    strength: float = 0.7  # stage 1, official i2v default
    end_strength: float = 1.0  # stage 2 re-anchor
    img_compression: int = 18

    # second stage
    refine: bool = True
    refine_steps: int = 3
    upscaler: str = "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"

    # audio
    audio: bool = True

    # decode / encode
    decode: str = "tiled"  # tiled | exact
    tile_size: int = 512
    tile_overlap: int = 64
    temporal_size: int = 64
    temporal_overlap: int = 8
    crf: float = 18.0

    # models (ComfyUI-relative file names)
    unet: str = "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"
    clip: str = "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors"
    video_vae: str = "ltx-2.5-video-vae-bf16.safetensors"
    audio_vae: str = "ltx-2.5-audio-vae-bf16.safetensors"

    filename_prefix: str = ""   # empty -> default_prefix(): ltx25/<ts>_<mode>_s<seed>
    extra: dict[str, Any] = field(default_factory=dict)

    def resolve_prefix(self) -> str:
        """The ComfyUI-side name this render will be saved under."""
        return self.filename_prefix or default_prefix(self)

    # ------------------------------------------------------------------ geometry

    @property
    def frames(self) -> int:
        return normalize_frames(self.seconds, self.fps)

    @property
    def real_seconds(self) -> float:
        return frames_to_seconds(self.frames, self.fps)

    @property
    def stage1_size(self) -> tuple[int, int]:
        """Stage 1 runs at half size; the x2 latent upscaler reaches full size.

        Exact because validate() keeps two-stage sizes on a 64-px grid.
        """
        if self.refine and self.mode != "flf2v":
            return (self.width // 2, self.height // 2)
        return (self.width, self.height)

    def validate(self) -> list[str]:
        """Human-readable problems; empty list == renderable."""
        e: list[str] = []
        if not self.prompt.strip():
            e.append("prompt is empty")
        for label, v in (("width", self.width), ("height", self.height)):
            need = DIM_2STAGE if (self.refine and self.mode != "flf2v") else DIM_MULTIPLE
            if v % need:
                why = (" (the x2 latent upscaler doubles the half-size stage 1)"
                       if need == DIM_2STAGE else "")
                e.append(f"{label} {v} is not a multiple of {need}{why}")
            if v < MIN_DIM:
                e.append(f"{label} {v} is below the {MIN_DIM}px minimum")
        if self.frames % FRAME_MODULUS != 1:
            e.append(f"frames {self.frames} violates frames % {FRAME_MODULUS} == 1")
        if not (0 < self.seconds <= MAX_SECONDS):
            e.append(f"seconds must be in (0, {MAX_SECONDS}] (got {self.seconds})")
        if not (0.0 <= self.strength <= 1.0):
            e.append("strength must be within 0..1")
        if self.mode in ("i2v", "flf2v") and not self.image:
            e.append(f"mode {self.mode} needs a first frame (--image)")
        if self.mode == "a2v" and not self.audio_source:
            e.append("mode a2v needs an audio file (--audio-file)")
        if self.mode == "a2v" and self.last_frame:
            # the official audio-driven pipeline has no end-frame guide - refuse
            # rather than quietly render something else
            e.append("mode a2v has no last frame (one start frame plus the audio)")
        if self.mode == "a2v" and self.audio_source and not Path(self.audio_source).expanduser().is_file():
            e.append(f"audio file not found: {self.audio_source}")
        if self.mode == "a2v" and self.audio_duration is not None and self.audio_duration <= 0:
            e.append("--audio-duration must be > 0")
        if self.mode == "flf2v" and not self.last_frame:
            e.append("mode flf2v needs a last frame (--last-frame)")
        if self.refine and self.refine_steps < 1:
            e.append("refine_steps must be >= 1")
        if self.decode not in ("tiled", "exact"):
            e.append("decode must be 'tiled' or 'exact'")
        return e

    def megapixels(self) -> float:
        return self.width * self.height / 1e6

    @property
    def audio_length(self) -> float | None:
        """Seconds of audio actually used (what the clip length follows)."""
        if self.mode != "a2v":
            return None
        return self.audio_duration if self.audio_duration else self.seconds

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["frames"] = self.frames
        return d


def megapixels_to(p: Preset, **over: Any) -> dict[str, Any]:
    """Apply a preset to kwargs, respecting an explicit --size from the caller.

    `megapixels` and `aspect` are consumed here (they are not RenderSpec fields):
    they pick the output size unless the caller passed width/height directly.
    """
    over.setdefault("fps", p.fps)
    over.setdefault("refine_steps", p.refine_steps)
    over.setdefault("tile_size", p.tile_size)
    over.setdefault("temporal_size", p.temporal_size)
    over.setdefault("img_compression", p.img_compression)
    mp = float(over.pop("megapixels", None) or p.megapixels)
    aspect = over.pop("aspect", None) or "16:9"
    w, h = resolution_for(mp, aspect)
    over.setdefault("width", w)
    over.setdefault("height", h)
    return over


def build(preset: str = "standard", **over: Any) -> RenderSpec:
    """Create a spec from a preset plus overrides; `megapixels`/`aspect` aware."""
    p = PRESETS.get(preset)
    if not p:
        raise ValueError(f"unknown preset {preset!r}; choose from {', '.join(PRESETS)}")
    return RenderSpec(preset=preset, **megapixels_to(p, **over))


def default_prefix(spec: RenderSpec) -> str:
    """Unique ComfyUI-side output name, so runs never overwrite each other."""
    return f"ltx25/{time.strftime('%Y%m%d-%H%M%S')}_{spec.mode}_s{spec.seed}"
