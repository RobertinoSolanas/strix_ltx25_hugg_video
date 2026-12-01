"""The public API surface the README promises must keep working."""

import types
import unittest

import ltx25
from ltx25 import render as render_ns


class PublicNamespace(unittest.TestCase):
    def test_render_name_stays_the_module(self):
        """`from ltx25 import render; render.render(...)` is the documented call.

        Binding the function to `ltx25.render` in __init__ shadows the submodule
        and silently breaks that line, so it is asserted here.
        """
        self.assertIsInstance(render_ns, types.ModuleType)
        self.assertTrue(callable(render_ns.render))
        self.assertIs(ltx25.render, render_ns)

    def test_function_alias_exists_too(self):
        self.assertTrue(callable(ltx25.render_video))
        from ltx25.render import render as direct
        self.assertIs(direct, render_ns.render)

    def test_all_exports_resolve(self):
        for name in ltx25.__all__:
            self.assertTrue(hasattr(ltx25, name), f"__all__ lists missing {name}")

    def test_documented_module_members(self):
        expected = {
            ltx25.specs: ["build", "normalize_frames", "resolution_for", "stage2_sigmas",
                          "PRESETS", "RenderSpec", "STAGE1_SIGMAS", "STAGE2_SIGMAS"],
            ltx25.graph: ["build", "summary", "check_types", "Graph", "GraphError"],
            ltx25.engine: ["start", "stop", "status", "ensure", "pids_on_port", "read_log"],
            ltx25.modelzoo: ["inventory", "resolve_names", "missing_required",
                             "download_command", "report", "MANIFEST", "HF_REPO"],
            ltx25.verify: ["ffprobe", "contact_sheet", "Probe"],
            ltx25.imageutil: ["read_image_size", "aspect_string"],
            ltx25.comfy: ["Comfy", "ComfyError", "MiniWS", "Multipart"],
            ltx25.config: ["hardware", "comfy_dir", "output_dir", "free_ram_gib", "ROCM_ENV"],
            ltx25.cleanup: ["roots", "referenced", "plan", "prune", "auto_prune", "Plan"],
            ltx25.render: ["render", "RenderError", "Result", "preflight", "snap_to_grid",
                           "upload_inputs", "size_for_image"],
        }
        for mod, names in expected.items():
            for name in names:
                self.assertTrue(hasattr(mod, name), f"{mod.__name__}.{name} missing")

    def test_metadata(self):
        self.assertRegex(ltx25.__version__, r"^\d+\.\d+\.\d+$")
        self.assertIn("Lightricks/LTX-2.5", ltx25.MODEL_SOURCE)


class CommaApiSmoke(unittest.TestCase):
    """The exact snippet from README.md, minus the GPU call."""

    def test_readme_snippet_builds_a_valid_spec(self):
        spec = ltx25.specs.build("standard", seconds=5, megapixels=0.6,
                                 prompt="waves roll under a grey sky, gulls circle, spray hisses")
        spec.audio = True
        self.assertEqual(spec.validate(), [])
        self.assertEqual((spec.width, spec.height), (1024, 576))
        self.assertEqual(spec.frames, 121)
        g = ltx25.graph.build(spec)
        self.assertGreater(len(g), 20)
        self.assertIn("LTXVLatentUpsampler", [n["class_type"] for n in g.values()])


if __name__ == "__main__":
    unittest.main()
