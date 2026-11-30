"""Path/env resolution — the settings that decide *which* install gets used."""

import os
import unittest
from pathlib import Path
import tempfile

from ltx25 import config


class ComfyHome(unittest.TestCase):
    def setUp(self):
        self._saved = {k: os.environ.get(k) for k in
                       ("LTX25_COMFY_HOME", "COMFY_HOME", "LTX25_OUTPUT_DIR")}
        config.ENV_NOTES.clear()

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        config.ENV_NOTES.clear()

    def test_both_ways_of_pointing_at_the_install_work(self):
        root = Path(tempfile.mkdtemp())
        checkout = root / "ComfyUI"
        checkout.mkdir()
        (checkout / "main.py").write_text("# fake\n")

        os.environ["LTX25_COMFY_HOME"] = str(root)
        self.assertEqual(config.comfy_home(), root.resolve())
        self.assertEqual(config.comfy_dir(), checkout.resolve())
        self.assertEqual(config.ENV_NOTES, [])

        os.environ["LTX25_COMFY_HOME"] = str(checkout)   # the checkout itself
        self.assertEqual(config.comfy_home(), root.resolve())
        self.assertEqual(config.comfy_dir(), checkout.resolve())
        self.assertEqual(config.ENV_NOTES, [])

    def test_legacy_var_name_also_works(self):
        root = Path(tempfile.mkdtemp())
        (root / "ComfyUI").mkdir()
        (root / "ComfyUI" / "main.py").write_text("# fake\n")
        os.environ.pop("LTX25_COMFY_HOME", None)
        os.environ["COMFY_HOME"] = str(root)
        self.assertEqual(config.comfy_dir(), (root / "ComfyUI").resolve())

    def test_typo_is_reported_not_swallowed(self):
        os.environ["LTX25_COMFY_HOME"] = "/definitely/not/here"
        config.comfy_home()                      # falls back to discovery
        config.comfy_home()                      # twice: the note must not duplicate
        self.assertEqual(len(config.ENV_NOTES), 1, config.ENV_NOTES)
        self.assertIn("LTX25_COMFY_HOME", config.ENV_NOTES[0])

    def test_discovered_install_is_the_real_one_on_this_box(self):
        os.environ.pop("LTX25_COMFY_HOME", None)
        os.environ.pop("COMFY_HOME", None)
        d = config.comfy_dir()
        self.assertTrue((d / "main.py").is_file(), f"no ComfyUI at {d}")

    def test_output_dir_override(self):
        tmp = Path(tempfile.mkdtemp())
        os.environ["LTX25_OUTPUT_DIR"] = str(tmp)
        self.assertEqual(config.output_dir(), tmp.resolve())


class EngineSetup(unittest.TestCase):
    def test_rocm_flags_required_by_a_unified_apu_are_set(self):
        self.assertEqual(config.ROCM_ENV.get("HSA_ENABLE_SDMA"), "0")
        self.assertEqual(config.ROCM_ENV.get("HSA_XNACK"), "1")

    def test_rocm_env_returns_a_copy(self):
        env = config.rocm_env()
        env["HSA_ENABLE_SDMA"] = "1"
        self.assertEqual(config.ROCM_ENV["HSA_ENABLE_SDMA"], "0")
        self.assertEqual(config.rocm_env({"X": "y"})["X"], "y")

    def test_server_args(self):
        self.assertIn("--use-ck-attention", config.SERVER_ARGS)
        self.assertIn("--disable-smart-memory", config.SERVER_ARGS)

    def test_port_parsing_and_free_port(self):
        self.assertEqual(engine_port("http://127.0.0.1:8188"), 8188)
        self.assertEqual(engine_port("127.0.0.1:9000"), 9000)
        self.assertGreaterEqual(config.pick_free_port(8899), 1024)


def engine_port(url: str) -> int:
    from ltx25.engine import _port_of

    return _port_of(url)


class Hardware(unittest.TestCase):
    def test_probe_returns_sane_numbers(self):
        hw = config.hardware()
        self.assertGreater(hw.ram_total_gib, 0)
        self.assertGreaterEqual(hw.ram_available_gib, 0)
        self.assertLessEqual(hw.ram_available_gib, hw.ram_total_gib + 1)
        self.assertIsInstance(hw.notes, list)


if __name__ == "__main__":
    unittest.main()
