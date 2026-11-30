"""Post-render verification: is the file really a playable video, and what is in it?

An exit code alone does not prove a clip is good, so every render is probed with
ffprobe (streams, frame count, duration, audio) and a contact sheet of frames is
written next to it for a quick eyeball.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Probe:
    path: Path
    ok: bool = False
    width: int = 0
    height: int = 0
    duration: float = 0.0
    fps: float = 0.0
    frames: int = 0
    vcodec: str = ""
    acodec: str = ""
    bytes: int = 0
    problems: list[str] = field(default_factory=list)

    def describe(self) -> str:
        return (f"{self.width}x{self.height} {self.frames}f {self.fps:g}fps "
                f"{self.duration:.2f}s v={self.vcodec or '-'} a={self.acodec or '-'} "
                f"{self.bytes / 1048576:.1f} MiB")


def ffprobe(path: Path, expect_audio: bool = False, expect_frames: int = 0,
            expect_seconds: float = 0.0) -> Probe:
    pr = Probe(path=path)
    if not path.is_file():
        pr.problems.append("output file does not exist")
        return pr
    pr.bytes = path.stat().st_size
    if pr.bytes < 2048:
        pr.problems.append(f"output file is only {pr.bytes} bytes")
        return pr
    exe = shutil.which("ffprobe")
    if not exe:
        pr.problems.append("ffprobe not installed - cannot verify the file")
        return pr
    cmd = [exe, "-v", "error", "-print_format", "json",
           "-show_streams", "-show_format", str(path)]
    try:
        data = json.loads(subprocess.run(cmd, capture_output=True, text=True, timeout=120).stdout)
    except Exception as e:
        pr.problems.append(f"ffprobe failed: {e}")
        return pr

    for s in data.get("streams", []):
        if s.get("codec_type") == "video" and not pr.vcodec:
            pr.vcodec = s.get("codec_name", "")
            pr.width = int(s.get("width") or 0)
            pr.height = int(s.get("height") or 0)
            nb = s.get("nb_frames")
            if nb and str(nb).isdigit():
                pr.frames = int(nb)
            fr = s.get("avg_frame_rate") or "0/1"
            try:
                num, den = fr.split("/")
                pr.fps = float(num) / float(den) if float(den) else 0.0
            except Exception:
                pr.fps = 0.0
        elif s.get("codec_type") == "audio" and not pr.acodec:
            pr.acodec = s.get("codec_name", "")
    try:
        pr.duration = float(data.get("format", {}).get("duration") or 0.0)
    except Exception:
        pr.duration = 0.0
    if not pr.frames and pr.fps:
        pr.frames = int(round(pr.duration * pr.fps))

    if not pr.vcodec:
        pr.problems.append("no video stream")
    if expect_audio and not pr.acodec:
        pr.problems.append("audio was requested but the file has no audio stream")
    if expect_frames and pr.frames and abs(pr.frames - expect_frames) > max(2, 0.05 * expect_frames):
        pr.problems.append(f"{pr.frames} frames, expected ~{expect_frames}")
    if expect_seconds and pr.duration and abs(pr.duration - expect_seconds) > max(0.3, 0.06 * expect_seconds):
        pr.problems.append(f"{pr.duration:.2f}s long, expected ~{expect_seconds:.2f}s")
    pr.ok = not pr.problems
    return pr


def contact_sheet(video: Path, out: Path | None = None, n: int = 4, tile_h: int = 240) -> Path | None:
    """Grab `n` frames spread across the clip into one strip (needs ffmpeg)."""
    exe = shutil.which("ffmpeg")
    if not exe or not video.is_file():
        return None
    out = out or video.with_suffix(".strip.jpg")
    sel = "+".join(f"eq(n\\,{i})" for i in range(n))
    vf = f"select='{sel}',scale=-1:{tile_h},tile={n}x1"
    cmd = [exe, "-v", "error", "-y", "-i", str(video), "-vf", vf,
           "-frames:v", "1", str(out)]
    try:
        subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=True)
    except Exception:
        return None
    return out if out.exists() else None
