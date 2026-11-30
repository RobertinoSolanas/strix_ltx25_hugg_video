"""The graph builder must keep emitting the official LTX-2.5 topology."""

import unittest

from ltx25 import graph, specs


def classes(g):
    return [n["class_type"] for n in g.values()]


def inputs_of(g, cls):
    out = []
    for n in g.values():
        if n["class_type"] == cls:
            out.append(n["inputs"])
    return out


def one(g, cls):
    got = inputs_of(g, cls)
    assert len(got) == 1, f"expected exactly one {cls}, got {len(got)}"
    return got[0]


class T2V(unittest.TestCase):
    def setUp(self):
        self.spec = specs.build("standard", prompt="a heron lifts off the reeds", seconds=5)
        self.spec.filename_prefix = "ltx25/unit_test"
        self.g = graph.build(self.spec)

    def test_required_nodes(self):
        for cls in ("UNETLoader", "CLIPLoader", "VAELoader", "CLIPTextEncode",
                    "LTXVConditioning", "EmptyLTXVLatentVideo", "LTXVEmptyLatentAudio",
                    "LTXVConcatAVLatent", "LTXVDualCFGGuider", "SamplerCustomAdvanced",
                    "LTXVSeparateAVLatent", "LTXVLatentUpsampler", "VAEDecodeTiled",
                    "LTXVAudioVAEDecode", "CreateVideo", "SaveVideo"):
            self.assertIn(cls, classes(self.g), cls)

    def test_two_samplers_with_official_sigmas(self):
        sig = inputs_of(self.g, "ManualSigmas")
        self.assertEqual(len(sig), 2)
        self.assertEqual(sig[0]["sigmas"],
                         "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0")
        self.assertEqual(sig[1]["sigmas"], "0.85, 0.725, 0.4219, 0.0")

    def test_stage1_is_half_and_stage2_full(self):
        e = one(self.g, "EmptyLTXVLatentVideo")
        self.assertEqual((e["width"], e["height"]), self.spec.stage1_size)
        self.assertEqual((e["width"] * 2, e["height"] * 2), (self.spec.width, self.spec.height))
        self.assertEqual(e["length"], self.spec.frames)

    def test_cfg_is_one_and_sampler_euler_ancestral(self):
        for gu in inputs_of(self.g, "LTXVDualCFGGuider"):
            self.assertEqual(gu["video_cfg"], 1.0)
            self.assertEqual(gu["audio_cfg"], 1.0)
        for ks in inputs_of(self.g, "KSamplerSelect"):
            self.assertEqual(ks["sampler_name"], "euler_ancestral")

    def test_frame_count_and_rate_match_the_spec(self):
        self.assertEqual(one(self.g, "LTXVConditioning")["frame_rate"], float(self.spec.fps))
        au = one(self.g, "LTXVEmptyLatentAudio")
        self.assertEqual(au["frames_number"], self.spec.frames)
        self.assertEqual(au["frame_rate"], float(self.spec.fps))

    def test_both_stages_use_the_same_seed(self):
        seeds = [n["inputs"]["noise_seed"] for n in self.g.values()
                 if n["class_type"] == "RandomNoise"]
        self.assertEqual(len(seeds), 2)
        self.assertEqual(set(seeds), {self.spec.seed})

    def test_saved_as_auto_format_under_the_prefix(self):
        sv = one(self.g, "SaveVideo")
        self.assertEqual(sv["format"], "auto")
        self.assertEqual(sv["filename_prefix"], self.spec.resolve_prefix())

    def test_empty_prefix_becomes_a_unique_one(self):
        s = specs.build("standard", prompt="x")
        s.seed = 7
        self.assertEqual(s.filename_prefix, "")
        first = specs.default_prefix(s)
        self.assertTrue(first.startswith("ltx25/"))
        self.assertTrue(first.endswith("_t2v_s7"))
        s.filename_prefix = first
        self.assertEqual(specs.default_prefix(s), first)   # explicit prefix wins
        self.assertEqual(one(graph.build(s), "SaveVideo")["filename_prefix"], first)

    def test_no_dangling_edges(self):
        ids = set(self.g)
        for nid, node in self.g.items():
            for key, v in node["inputs"].items():
                if isinstance(v, list):
                    self.assertIn(v[0], ids, f"{nid}.{key}")
                    self.assertIsInstance(v[1], int)

    def test_graph_class_rejects_references_to_unknown_nodes(self):
        g = graph.Graph()
        a = g.add("KSamplerSelect", {"sampler_name": "euler"})
        g.add("SamplerCustomAdvanced", {"sampler": ("999", 0), "noise": a, "guider": a,
                                        "sigmas": a, "latent_image": a})
        with self.assertRaises(graph.GraphError):
            g.out()


class I2V(unittest.TestCase):
    def setUp(self):
        self.spec = specs.build("standard", prompt="she turns and the firelight moves",
                                seconds=5)
        self.spec.mode = "i2v"
        self.spec.image = "ltx25/portrait.png"
        self.g = graph.build(self.spec, image_ref="ltx25/portrait.png")

    def test_preprocess_then_inplace_conditioning(self):
        cls = classes(self.g)
        self.assertIn("LoadImage", cls)
        self.assertIn("LTXVPreprocess", cls)
        self.assertEqual(cls.count("LTXVImgToVideoInplace"), 2,
                         "stage 1 conditions, stage 2 re-anchors after the upscaler")

    def test_official_strengths(self):
        strengths = [i["strength"] for i in inputs_of(self.g, "LTXVImgToVideoInplace")]
        self.assertEqual(strengths, [0.7, 1.0])

    def test_img_compression_is_the_template_value(self):
        self.assertEqual(one(self.g, "LTXVPreprocess")["img_compression"], 18)

    def test_uploaded_name_reaches_loadimage(self):
        self.assertEqual(one(self.g, "LoadImage")["image"], "ltx25/portrait.png")

    def test_no_cropguides_for_i2v(self):
        self.assertNotIn("LTXVCropGuides", classes(self.g))


class FLF2V(unittest.TestCase):
    def setUp(self):
        self.spec = specs.build("standard", prompt="the camera walks from the door to the window",
                                seconds=4)
        self.spec.mode = "flf2v"
        self.spec.image, self.spec.last_frame = "a.png", "b.png"
        self.g = graph.build(self.spec, "a.png", "b.png")

    def test_guided_single_pass_at_full_resolution(self):
        cls = classes(self.g)
        self.assertEqual(cls.count("LTXVAddGuide"), 2)
        self.assertIn("LTXVCropGuides", cls)
        self.assertNotIn("LTXVLatentUpsampler", cls)
        self.assertEqual(len(inputs_of(self.g, "SamplerCustomAdvanced")), 1)
        e = one(self.g, "EmptyLTXVLatentVideo")
        self.assertEqual((e["width"], e["height"]), (self.spec.width, self.spec.height))

    def test_second_guide_is_the_last_frame(self):
        idx = [i["frame_idx"] for i in inputs_of(self.g, "LTXVAddGuide")]
        self.assertEqual(idx, [0, -1])

    def test_guides_chain_into_the_crop_and_the_guider(self):
        guides = {nid: n for nid, n in self.g.items() if n["class_type"] == "LTXVAddGuide"}
        first = next(nid for nid, n in guides.items() if n["inputs"]["frame_idx"] == 0)
        second = next(nid for nid, n in guides.items() if n["inputs"]["frame_idx"] == -1)
        # guide 2 continues guide 1's latent and conditioning
        self.assertEqual(guides[second]["inputs"]["latent"][0], first)
        self.assertEqual(guides[second]["inputs"]["positive"][0], first)
        # the guider samples with the guided conditioning, and the guides are
        # cropped away again before decoding
        gu = one(self.g, "LTXVDualCFGGuider")
        self.assertEqual((gu["positive"][0], gu["negative"][0]), (second, second))
        crop = one(self.g, "LTXVCropGuides")
        self.assertEqual((crop["positive"][0], crop["negative"][0]), (second, second))


class Options(unittest.TestCase):
    def base(self):
        s = specs.build("standard", prompt="waves roll under a grey sky", seconds=3)
        return s

    def test_no_audio_drops_the_audio_branch(self):
        s = self.base()
        s.audio = False
        g = graph.build(s)
        cls = classes(g)
        for gone in ("LTXVEmptyLatentAudio", "LTXVConcatAVLatent", "LTXVAudioVAEDecode",
                     "LTXVSeparateAVLatent"):
            self.assertNotIn(gone, cls)
        self.assertIn("SamplerCustomAdvanced", cls)
        self.assertEqual(one(g, "CreateVideo").get("audio", None), None)

    def test_no_refine_is_a_single_full_size_pass(self):
        s = self.base()
        s.refine = False
        g = graph.build(s)
        self.assertNotIn("LTXVLatentUpsampler", classes(g))
        self.assertEqual(len(inputs_of(g, "SamplerCustomAdvanced")), 1)
        e = one(g, "EmptyLTXVLatentVideo")
        self.assertEqual((e["width"], e["height"]), (s.width, s.height))

    def test_exact_decode_swaps_the_tiled_node(self):
        s = self.base()
        s.decode = "exact"
        cls = classes(graph.build(s))
        self.assertIn("VAEDecode", cls)
        self.assertNotIn("VAEDecodeTiled", cls)

    def test_bf16_weights_can_be_selected(self):
        s = self.base()
        s.unet = "ltx-2.5-22b-distilled-transformer-bf16.safetensors"
        s.clip = "gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"
        g = graph.build(s)
        self.assertEqual(one(g, "UNETLoader")["unet_name"], s.unet)
        self.assertEqual(one(g, "CLIPLoader")["clip_name"], s.clip)
        self.assertEqual(one(g, "CLIPLoader")["type"], "ltxv")

    def test_invalid_spec_is_refused_before_submission(self):
        s = self.base()
        s.width = 1000
        with self.assertRaises(graph.GraphError):
            graph.build(s)

    def test_summary_mentions_the_stage_split(self):
        s = self.base()
        text = graph.summary(graph.build(s), s)
        self.assertIn("stage 1 at", text)
        self.assertIn("1280x704", text)


if __name__ == "__main__":
    unittest.main()
