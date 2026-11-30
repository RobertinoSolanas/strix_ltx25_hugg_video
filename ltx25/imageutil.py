"""Pixel-size probing without Pillow (PNG / JPEG / WebP / BMP headers only).

Used to pick an output size that matches a photo's aspect ratio, so image-to-
video does not centre-crop the picture (LTXVImgToVideoInplace resamples the
conditioning image to the latent size).
"""

from __future__ import annotations

import struct
from pathlib import Path


def read_image_size(path: str | Path) -> tuple[int, int]:
    p = Path(path).expanduser()
    data = p.read_bytes()[:256 * 1024]
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        w, h = struct.unpack(">II", data[16:24])
        return int(w), int(h)
    if data[:2] == b"\xff\xd8":  # JPEG
        i = 2
        while i < len(data) - 9:
            if data[i] != 0xFF:
                i += 1
                continue
            marker = data[i + 1]
            if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
                i += 2
                continue
            (seg_len,) = struct.unpack(">H", data[i + 2:i + 4])
            # SOF0..SOF15 except DHT(C4)/JPGA(C8)/DAC(CC)
            if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
                h, w = struct.unpack(">HH", data[i + 5:i + 9])
                return int(w), int(h)
            i += 2 + seg_len
        raise ValueError(f"no JPEG size marker found in {p}")
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        fmt = data[12:16]
        if fmt == b"VP8X":
            w = int.from_bytes(data[24:27], "little") + 1
            h = int.from_bytes(data[27:30], "little") + 1
            return w, h
        if fmt == b"VP8L":
            b = data[21:25]
            n = int.from_bytes(b, "little")
            return (n & 0x3FFF) + 1, ((n >> 14) & 0x3FFF) + 1
        if fmt == b"VP8 ":
            w, h = struct.unpack("<HH", data[26:30])
            return (w & 0x3FFF), (h & 0x3FFF)
    if data[:2] == b"BM":
        w, h = struct.unpack("<ii", data[18:26])
        return abs(int(w)), abs(int(h))
    if data[:4] == b"GIF8":
        w, h = struct.unpack("<HH", data[6:10])
        return int(w), int(h)
    raise ValueError(f"cannot read the pixel size of {p} (unsupported format)")


def aspect_string(w: int, h: int) -> str:
    from math import gcd

    d = gcd(w, h) or 1
    rw, rh = w // d, h // d
    if rw <= 32 and rh <= 32:
        return f"{rw}:{rh}"
    for name, val in (("16:9", 16 / 9), ("9:16", 9 / 16), ("4:3", 4 / 3), ("3:4", 3 / 4),
                      ("2.39:1", 2.39), ("1:1", 1.0)):
        if abs(w / h - val) < 0.03:
            return name
    return f"{rw}:{rh}"
