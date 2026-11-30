"""Constraints, schedules and preset math (see ltx25.specs for the sources)."""

import unittest

from ltx25 import specs


class Frames(unittest.TestCase):
    def test_satisfies_modulo_rule(self):
        for seconds in (1, 2, 3, 5, 8, 12.5, 20):
            for fps in (24, 25, 30):
                f = specs.normalize_frames(seconds, fps)
                self.assertEqual(f % specs.FRAME_MODULUS, 1, f"{seconds}s@{fps} -> {f}")

    def test_lands_near_requested_length(self):
        self.assertEqual(specs.normalize_frames(5, 24), 121)      # 120 -> 121
        self.assertAlmostEqual(specs.frames_to_seconds(121, 24), 5.0)
        self.assertEqual(specs.normalize_frames(3, 24), 73)
        self.assertEqual(specs.normalize_frames(0.02, 24), 9)     # never below one group

    def test_resolution_is_on_the_64_grid(self):
        for mp in (0.2, 0.3, 0.5, 0.9, 1.5, 2.0):
            for aspect in specs.ASPECTS:
                w, h = specs.resolution_for(mp, aspect)
                self.assertEqual(w % 64, 0, (mp, aspect, w))
                self.assertEqual(h % 64, 0, (mp, aspect, h))
                self.assertGreaterEqual(w, 64)
                self.assertGreater(h, 0)

    def test_sizes_hold_area_and_aspect_on_the_64_grid(self):
        for mp in (0.2, 0.3, 0.5, 0.7, 0.9, 1.0, 1.5, 2.0):
            w, h = specs.resolution_for(mp, "16:9")
            self.assertAlmostEqual(w * h / 1e6, mp, delta=mp * 0.15, msg=(mp, w, h))
            self.assertLess(abs(w / h - 16 / 9) / (16 / 9), 0.04, (mp, w, h))
        # documented points
        self.assertEqual(specs.resolution_for(0.9), (1280, 704))
        self.assertEqual(specs.resolution_for(0.6), (1024, 576))
        self.assertEqual(specs.resolution_for(1.0, "1:1"), (1024, 1024))

    def test_aspect_math(self):
        self.assertEqual(specs.parse_aspect("16:9"), 16 / 9)
        self.assertAlmostEqual(specs.parse_aspect("2.39:1"), 2.39)
        with self.assertRaises(ValueError):
            specs.parse_aspect("wide")


class Schedules(unittest.TestCase):
    def test_stage1_is_the_official_eight_step_string(self):
        self.assertEqual(specs.sigma_string(specs.STAGE1_SIGMAS),
                         "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0")

    def test_stage2_official_at_three_steps(self):
        self.assertEqual(specs.stage2_sigmas(3), specs.STAGE2_SIGMAS)
        self.assertEqual(specs.sigma_string(specs.STAGE2_SIGMAS), "0.85, 0.725, 0.4219, 0.0")

    def test_stage2_always_enters_at_085_and_ends_at_zero(self):
        for steps in (1, 2, 3, 4, 6, 10):
            s = specs.stage2_sigmas(steps)
            self.assertEqual(len(s), steps + 1, steps)
            self.assertAlmostEqual(s[0], 0.85, places=5)
            self.assertEqual(s[-1], 0.0)
            self.assertEqual(list(s), sorted(s, reverse=True), s)

    def test_sigma_string_keeps_decimal_points(self):
        self.assertEqual(specs.sigma_string((1.0, 0.5, 0.0)), "1.0, 0.5, 0.0")


class Spec(unittest.TestCase):
    def test_presets_build_valid_specs(self):
        for name in specs.PRESETS:
            s = specs.build(name, prompt="x")
            self.assertEqual(s.validate(), [], name)
            self.assertEqual(s.frames % 8, 1)
            self.assertEqual(s.width % 64, 0)
            self.assertEqual(s.stage1_size, (s.width // 2, s.height // 2))

    def test_draft_refines_once_and_standard_three_times(self):
        self.assertEqual(specs.build("draft", prompt="x").refine_steps, 1)
        self.assertEqual(specs.build("standard", prompt="x").refine_steps, 3)

    def test_megapixels_and_aspect_overrides(self):
        s = specs.build("standard", prompt="x", megapixels=0.4, aspect="9:16")
        self.assertLess(s.width, s.height)
        self.assertAlmostEqual(s.megapixels(), 0.4, delta=0.06)

    def test_validate_rejects_bad_geometry_and_missing_inputs(self):
        s = specs.build("standard", prompt="x")
        s.width = 1279
        self.assertTrue(any("width" in p for p in s.validate()))

        s = specs.build("standard", prompt="x")
        s.prompt = "  "
        self.assertTrue(any("prompt" in p for p in s.validate()))

        s = specs.build("standard", prompt="x", mode="i2v")
        self.assertTrue(any("first frame" in p for p in s.validate()))

        s = specs.build("standard", prompt="x")
        s.seconds = 99
        self.assertTrue(any("seconds" in p for p in s.validate()))

    def test_two_stage_needs_the_64_grid_single_stage_only_32(self):
        s = specs.build("standard", prompt="x")
        s.width, s.height = 1280, 736          # 32-ok, 64-broken
        self.assertTrue(any("width" in p or "height" in p for p in s.validate()))
        s.refine = False
        self.assertEqual(s.validate(), [])
        self.assertEqual(s.stage1_size, (1280, 736))

    def test_snap_helper(self):
        self.assertEqual(specs.snap(720, 64), 704)
        self.assertEqual(specs.snap(736, 64), 768)
        self.assertEqual(specs.snap(10, 32), 32)


if __name__ == "__main__":
    unittest.main()
