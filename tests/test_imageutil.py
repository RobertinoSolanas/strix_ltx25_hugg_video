"""Image header probing and the web layer's multipart reader."""

import struct
import unittest
import zlib
from pathlib import Path
import tempfile

from ltx25 import imageutil
from ltx25.webapp import parse_multipart


def make_png(w: int, h: int) -> bytes:
    raw = b"".join(b"\x00" + b"\x7f\x40\x20" * w for _ in range(h))
    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw))
            + chunk(b"IEND", b""))


def make_bmp(w: int, h: int) -> bytes:
    row = b"\x00\x00\x00" * w
    pad = (4 - (len(row) % 4)) % 4
    pixels = (row + b"\x00" * pad) * h
    header = b"BM" + struct.pack("<IHHI", 14 + 40 + len(pixels), 0, 0, 54)
    dib = struct.pack("<IiiHHIIiiII", 40, w, h, 1, 24, 0, len(pixels), 2835, 2835, 0, 0)
    return header + dib + pixels


def make_webp_vp8x(w: int, h: int) -> bytes:
    # RIFF/WEBP -> "VP8X" chunk: 4-byte size, 4 bytes of flags, then 3+3 byte
    # canvas size minus one (that is exactly what imageutil.read_image_size reads)
    dims = int.to_bytes(w - 1, 3, "little") + int.to_bytes(h - 1, 3, "little")
    payload = b"\x00" * 10
    chunk = b"VP8X" + struct.pack("<I", 4 + len(dims) + len(payload)) + b"\x02\x00\x00\x00" + dims + payload
    return b"RIFF" + struct.pack("<I", 4 + len(chunk)) + b"WEBP" + chunk


class ImageSize(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def _write(self, name: str, data: bytes) -> Path:
        p = self.dir / name
        p.write_bytes(data)
        return p

    def test_png(self):
        for w, h in ((64, 64), (1080, 1920), (4096, 2160)):
            self.assertEqual(imageutil.read_image_size(self._write("a.png", make_png(w, h))),
                             (w, h))

    def test_bmp(self):
        self.assertEqual(imageutil.read_image_size(self._write("b.bmp", make_bmp(300, 200))),
                         (300, 200))

    def test_webp_extended(self):
        self.assertEqual(imageutil.read_image_size(self._write("c.webp", make_webp_vp8x(512, 320))),
                         (512, 320))

    def test_jpeg_from_ffmpeg_if_available(self):
        import shutil
        import subprocess
        if not shutil.which("ffmpeg"):
            self.skipTest("ffmpeg not installed")
        src = self._write("in.png", make_png(80, 50))
        out = self.dir / "out.jpg"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), str(out)], check=True)
        self.assertEqual(imageutil.read_image_size(out), (80, 50))

    def test_unreadable_format_raises(self):
        p = self._write("x.txt", b"not an image at all, definitely not")
        with self.assertRaises(ValueError):
            imageutil.read_image_size(p)

    def test_aspect_string(self):
        self.assertEqual(imageutil.aspect_string(1920, 1080), "16:9")
        self.assertEqual(imageutil.aspect_string(500, 500), "1:1")
        self.assertEqual(imageutil.aspect_string(1080, 1920), "9:16")
        self.assertEqual(imageutil.aspect_string(1000, 1500), "2:3")


class Multipart(unittest.TestCase):
    def test_reads_a_file_field(self):
        boundary = "----test1234"
        body = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="image"; filename="shot.jpg"\r\n'
            "Content-Type: image/jpeg\r\n\r\n"
        ).encode() + b"\xff\xd8fakejpeg\xff\xd9" + f"\r\n--{boundary}--\r\n".encode()
        parts = parse_multipart(body, boundary.encode())
        self.assertIn("image", parts)
        name, data = parts["image"]
        self.assertEqual(name, "shot.jpg")
        self.assertEqual(data, b"\xff\xd8fakejpeg\xff\xd9")

    def test_reads_plain_fields_too(self):
        boundary = "b"
        body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"mode\"\r\n\r\n"
                f"i2v\r\n--{boundary}--\r\n").encode()
        parts = parse_multipart(body, boundary.encode())
        self.assertEqual(parts["mode"][1], b"i2v")

    def test_empty_boundary_is_safe(self):
        self.assertEqual(parse_multipart(b"junk", b""), {})


if __name__ == "__main__":
    unittest.main()
