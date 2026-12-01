"""The browser's voice path: payload -> spec, uploads, and the status contract."""

import subprocess
import unittest
import tempfile
from pathlib import Path

from ltx25 import graph, specs
from ltx25.webapp import (AUDIO_EXTS, IMAGE_EXTS, media_duration, parse_multipart,
                          spec_from_payload)


def wav(seconds: float = 1.0, path: Path | None = None) -> Path:
    out = path or Path(tempfile.mktemp(suffix=".wav"))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi",
                    "-i", f"anullsrc=r=44100:cl=mono", "-t", str(seconds), str(out)],
                   check=True)
    return out


have_ffmpeg = subprocess.run(["which", "ffmpeg"], capture_output=True).returncode == 0


def base(**over) -> dict:
    b = {"mode": "a2v", "prompt": "portrait speaking to camera", "preset": "draft",
         "fps": 24, "seed": 7}
    b.update(over)
    return b


class Payload(unittest.TestCase):
    def test_a2v_with_a_file(self):
        if not have_ffmpeg:
            self.skipTest("ffmpeg not installed")
        f = wav(2.0)
        try:
            s, pending = spec_from_payload(base(audio_path=str(f)))
            self.assertEqual(s.mode, "a2v")
            self.assertIsNone(pending)
            self.assertEqual(s.audio_source, str(f))
            self.assertAlmostEqual(s.audio_duration, 2.0, places=1)
            self.assertEqual(s.frames % 8, 1)
            self.assertLessEqual(s.frames / s.fps, 2.0 + 1 / s.fps)
        finally:
            f.unlink(missing_ok=True)

    def test_a2v_with_text_defers_synthesis_to_the_job(self):
        s, pending = spec_from_payload(base(say="Hallo Welt"))
        self.assertEqual(s.mode, "a2v")
        self.assertIsNone(s.audio_source)
        self.assertEqual(pending["text"], "Hallo Welt")

    def test_a2v_rejects_both_or_neither(self):
        with self.assertRaises(ValueError):
            spec_from_payload(base(say="hi", audio_path="/tmp/x.wav"))
        with self.assertRaises(ValueError):
            spec_from_payload(base())

    def test_voice_and_picture_together_is_the_supported_pair(self):
        """The headline case: a face that speaks a given track."""
        if not have_ffmpeg:
            self.skipTest("ffmpeg not installed")
        f = wav(2.0)
        try:
            s, pending = spec_from_payload(base(audio_path=str(f), image_path="/tmp/face.png"))
            self.assertIsNotNone(s.image)
            self.assertEqual(s.audio_source, str(f))
            self.assertIsNone(pending)
            g = graph.build(s, image_ref="ltx25/face.png", audio_ref="ltx25/take.wav")
            cls = [n["class_type"] for n in g.values()]
            for needed in ("LoadImage", "LTXVPreprocess", "LTXVImgToVideoInplace",
                           "LoadAudio", "LTXVAudioVAEEncode", "SetLatentNoiseMask"):
                self.assertIn(needed, cls)
        finally:
            f.unlink(missing_ok=True)

    def test_last_frame_with_voice_is_refused_not_ignored(self):
        # the audio-driven pipeline has no end-frame guide; silently dropping it
        # would render something different from what was asked for
        with self.assertRaises(ValueError) as ctx:
            spec_from_payload(base(say="hi", image_path="/tmp/a.jpg",
                                   last_frame_path="/tmp/b.jpg"))
        self.assertIn("last frame", str(ctx.exception))

    def test_last_frame_with_voice_is_refused_by_the_spec_too(self):
        s = specs.build("draft", prompt="x")
        s.mode = "a2v"
        s.audio_source = "/tmp/a.wav"
        s.last_frame = "/tmp/b.jpg"
        self.assertTrue(any("last frame" in p for p in s.validate()))

    def test_a2v_rejects_a_missing_file(self):
        with self.assertRaises(ValueError) as ctx:
            spec_from_payload(base(audio_path="/nope/not/here.wav"))
        self.assertIn("not found", str(ctx.exception))

    def test_audio_start_and_duration_pass_through(self):
        if not have_ffmpeg:
            self.skipTest("ffmpeg not installed")
        f = wav(5.0)
        try:
            s, _ = spec_from_payload(base(audio_path=str(f), audio_start=1.5,
                                          audio_duration=2))
            self.assertEqual(s.audio_start, 1.5)
            # 2 s of audio starting at 1.5 s -> at most ~2 s of frames
            self.assertLessEqual(s.frames / s.fps, 2.0 + 1 / s.fps)
        finally:
            f.unlink(missing_ok=True)

    def test_voice_mode_still_needs_a_prompt(self):
        with self.assertRaises(ValueError):
            spec_from_payload({"mode": "a2v", "prompt": "  ", "say": "hello"})

    def test_unknown_mode(self):
        with self.assertRaises(ValueError):
            spec_from_payload({"mode": "vibes", "prompt": "x"})

    def test_photo_mode_still_requires_an_image(self):
        with self.assertRaises(ValueError):
            spec_from_payload({"mode": "i2v", "prompt": "x"})

    def test_flf2v_requires_both_frames(self):
        with self.assertRaises(ValueError):
            spec_from_payload({"mode": "flf2v", "prompt": "x", "image_path": "/tmp/a.jpg"})

    def test_a2v_without_image_is_allowed(self):
        s, pending = spec_from_payload(base(say="hello there"))
        self.assertIsNone(s.image)
        self.assertIsNotNone(pending)


class Uploads(unittest.TestCase):
    def test_audio_field_is_recognised(self):
        boundary = "b1"
        raw = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"audio\"; "
               f"filename=\"take.wav\"\r\nContent-Type: audio/wav\r\n\r\nRIFFxx"
               f"\r\n--{boundary}--\r\n").encode()
        parts = parse_multipart(raw, boundary.encode())
        self.assertIn("audio", parts)
        self.assertEqual(parts["audio"][0], "take.wav")

    def test_extension_gates(self):
        self.assertIn(".wav", AUDIO_EXTS)
        self.assertIn(".mp3", AUDIO_EXTS)
        self.assertIn(".png", IMAGE_EXTS)
        self.assertNotIn(".exe", AUDIO_EXTS | IMAGE_EXTS)

    def test_media_duration(self):
        if not have_ffmpeg:
            self.skipTest("ffmpeg not installed")
        f = wav(1.5)
        try:
            self.assertAlmostEqual(media_duration(f), 1.5, places=1)
        finally:
            f.unlink(missing_ok=True)

    def test_media_duration_on_junk(self):
        p = Path(tempfile.mktemp(suffix=".wav"))
        p.write_bytes(b"not audio at all")
        try:
            self.assertEqual(media_duration(p), 0.0)
        finally:
            p.unlink(missing_ok=True)


class StatusContract(unittest.TestCase):
    def test_job_public_reports_the_audio_source(self):
        from ltx25 import webapp
        s = specs.build("draft", prompt="x")
        s.mode = "a2v"
        s.audio_source = "/tmp/take.wav"
        s.audio_duration = 3.0
        job = webapp.Job(id="abc", spec=s, label="t")
        d = job.public()
        self.assertEqual(d["audio_source"], "/tmp/take.wav")
        self.assertEqual(d["audio_seconds"], 3.0)
        self.assertEqual(d["mode"], "a2v")

    def test_pending_say_defaults_to_none(self):
        from ltx25 import webapp
        job = webapp.Job(id="abc", spec=specs.build("draft", prompt="x"), label="t")
        self.assertIsNone(job.pending_say)


if __name__ == "__main__":
    unittest.main()
