"""The scratch cleaner: it must delete only old, unreferenced files it owns."""

import json
import os
import time
import unittest
from pathlib import Path
import tempfile

from ltx25 import cleanup, config


class Cleanup(unittest.TestCase):
    def setUp(self):
        self.base = Path(tempfile.mkdtemp())
        self.uploads = self.base / ".ltx25" / "uploads"
        self.tts = self.base / ".ltx25" / "tts"
        self.logs = self.base / ".ltx25" / "logs"
        self.renders = self.base / "renders"
        for d in (self.uploads, self.tts, self.logs, self.renders):
            d.mkdir(parents=True, exist_ok=True)
        self._saved = {k: os.environ.get(k) for k in
                       ("LTX25_OUTPUT_DIR", "LTX25_HOME")}
        os.environ["LTX25_OUTPUT_DIR"] = str(self.renders)
        # point the app's tmp dir at the sandbox
        self._orig_tmp = config.tmp_dir
        config.tmp_dir = lambda: self.base / ".ltx25"

        self.touched = {}

    def tearDown(self):
        config.tmp_dir = self._orig_tmp
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    # ------------------------------------------------------------------ helpers
    def mk(self, d: Path, name: str, age_days: float = 0.0, size: int = 10) -> Path:
        p = d / name
        p.write_bytes(b"x" * size)
        t = time.time() - age_days * 86400
        os.utime(p, (t, t))
        return p

    def sidecar(self, clip: str, **spec) -> Path:
        s = self.renders / f"{clip}.json"
        s.write_text(json.dumps({"spec": spec}))
        return s

    # -------------------------------------------------------------------- tests
    def test_roots_are_under_the_app_tmp_dir(self):
        got = cleanup.roots()
        self.assertEqual(got, [self.uploads, self.tts])

    def test_old_unreferenced_files_are_planned_for_removal(self):
        old = self.mk(self.uploads, "old.png", age_days=30)
        recent = self.mk(self.uploads, "new.png", age_days=0)
        pl = cleanup.plan(keep=0, older_days=7)
        self.assertIn(old, pl.remove)
        self.assertNotIn(recent, pl.remove)

    def test_keep_window_always_spares_the_newest(self):
        for i in range(6):
            self.mk(self.uploads, f"f{i}.png", age_days=40 + i)
        pl = cleanup.plan(keep=3, older_days=7)
        # newest three survive purely on recency, the three older go
        self.assertEqual(len(pl.remove), 3, [p.name for p in pl.remove])

    def test_files_referenced_by_a_render_are_never_removed(self):
        used = self.mk(self.tts, "voice.wav", age_days=90)
        self.mk(self.uploads, "free.png", age_days=90)
        self.sidecar("clip", audio_source=str(used))
        pl = cleanup.plan(keep=0, older_days=7)
        self.assertNotIn(used, pl.remove)
        self.assertIn(used, pl.kept_referenced)
        self.assertEqual(len(pl.remove), 1)

    def test_referenced_scans_image_and_last_frame_too(self):
        a = self.mk(self.uploads, "a.jpg", age_days=90)
        b = self.mk(self.uploads, "b.jpg", age_days=90)
        self.sidecar("clip", image=str(a), last_frame=str(b))
        pl = cleanup.plan(keep=0, older_days=7)
        self.assertEqual(pl.remove, [])
        self.assertEqual(len(pl.kept_referenced), 2)

    def test_prune_deletes_and_reports_space(self):
        p = self.mk(self.uploads, "junk.bin", age_days=40, size=2048)
        pl = cleanup.prune(keep=0, older_days=7, include_logs=False)
        self.assertFalse(p.exists())
        self.assertGreaterEqual(pl.mib, 0)
        self.assertIn("remove", pl.describe())

    def test_dry_run_touches_nothing(self):
        p = self.mk(self.uploads, "junk.bin", age_days=40)
        pl = cleanup.prune(keep=0, older_days=7, dry_run=True)
        self.assertIn(p, pl.remove)
        self.assertTrue(p.exists())

    def test_broken_sidecars_are_survivable(self):
        (self.renders / "clip.json").write_text("{not json")
        p = self.mk(self.uploads, "junk.bin", age_days=40)
        pl = cleanup.plan(keep=0, older_days=7)
        self.assertIn(p, pl.remove)          # still cleaned, no crash

    def test_symlinks_outside_the_root_are_left_alone(self):
        secret = self.base / "precious.txt"
        secret.write_text("do not delete me")
        link = self.uploads / "escape.png"
        link.symlink_to(secret)
        os.utime(link, (time.time() - 90 * 86400,) * 2)
        pl = cleanup.plan(keep=0, older_days=7)
        self.assertNotIn(link, pl.remove)
        cleanup.prune(keep=0, older_days=7)
        self.assertTrue(secret.exists())

    def test_only_files_inside_the_roots_are_ever_returned(self):
        outside = self.base / "elsewhere.wav"
        outside.write_bytes(b"x" * 8)
        os.utime(outside, (time.time() - 90 * 86400,) * 2)
        cleanup.prune(keep=0, older_days=7)
        self.assertTrue(outside.exists())

    def test_logs_are_pruned_to_a_small_fixed_count(self):
        for i in range(15):
            self.mk(self.logs, f"comfyui-{i}.log", age_days=60)
        pl = cleanup.plan(keep=99, older_days=7, include_logs=True)
        self.assertEqual(len(pl.remove), 15 - cleanup.LOG_KEEP)

    def test_auto_prune_never_raises_on_an_empty_tree(self):
        for d in (self.uploads, self.tts, self.logs):
            for f in d.iterdir():
                f.unlink()
        pl = cleanup.auto_prune()
        self.assertEqual(pl.remove, [])


if __name__ == "__main__":
    unittest.main()
