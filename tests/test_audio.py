"""Audio as a source: the a2v graph must freeze the audio and pass it through."""

import unittest

from ltx25 import graph, specs, tts


def classes(g):
    return [n["class_type"] for n in g.values()]


def inputs_of(g, cls):
    return [n["inputs"] for n in g.values() if n["class_type"] == cls]


def one(g, cls):
    got = inputs_of(g, cls)
    assert len(got) == 1, f"expected one {cls}, got {len(got)}"
    return got[0]


def spec(**over):
    s = specs.build("standard", prompt="a person speaks to camera", **over)
    s.mode = "a2v"
    s.audio_source = "/tmp/speech_ref.wav"
    s.audio_duration = 5.0
    s.seconds = 5.0
    return s


class A2VGraph(unittest.TestCase):
    def setUp(self):
        self.s = spec()
        self.g = graph.build(self.s, image_ref=None, audio_ref="ltx25/speech_ref.wav")

    def test_audio_is_loaded_trimmed_and_encoded(self):
        cls = classes(self.g)
        self.assertEqual(one(self.g, "LoadAudio")["audio"], "ltx25/speech_ref.wav")
        trim = one(self.g, "TrimAudioDuration")
        self.assertEqual(trim["duration"], 5.0)
        self.assertEqual(trim["start_index"], 0.0)
        self.assertIn("LTXVAudioVAEEncode", cls)
        self.assertEqual(inputs_of(self.g, "LTXVAudioVAEEncode")[0]["audio"][0], next(
            nid for nid, n in self.g.items() if n["class_type"] == "TrimAudioDuration"))

    def test_audio_tokens_are_frozen_with_a_zero_mask(self):
        mask = one(self.g, "SolidMask")
        self.assertEqual(mask["value"], 0)
        freeze = one(self.g, "SetLatentNoiseMask")
        self.assertEqual(freeze["samples"][0], next(
            nid for nid, n in self.g.items() if n["class_type"] == "LTXVAudioVAEEncode"))
        self.assertEqual(freeze["mask"][0], next(
            nid for nid, n in self.g.items() if n["class_type"] == "SolidMask"))

    def test_original_waveform_is_muxed_not_decoded_from_latents(self):
        """The official A2V workflow never runs the audio VAE decoder."""
        cls = classes(self.g)
        self.assertNotIn("LTXVAudioVAEDecode", cls)
        cv = one(self.g, "CreateVideo")
        trim_id = next(nid for nid, n in self.g.items()
                       if n["class_type"] == "TrimAudioDuration")
        self.assertEqual(cv["audio"][0], trim_id)
        self.assertEqual(cv["fps"], float(self.s.fps))

    def test_plain_cfg_guider_and_two_stages(self):
        cls = classes(self.g)
        self.assertEqual(cls.count("CFGGuider"), 2)
        self.assertNotIn("LTXVDualCFGGuider", cls)
        self.assertEqual(cls.count("SamplerCustomAdvanced"), 2)
        self.assertIn("LTXVLatentUpsampler", cls)

    def test_the_frozen_tokens_feed_both_stages(self):
        """Stage 2 re-uses the ORIGINAL frozen audio, not stage 1's output."""
        freeze_id = next(nid for nid, n in self.g.items()
                         if n["class_type"] == "SetLatentNoiseMask")
        concats = inputs_of(self.g, "LTXVConcatAVLatent")
        self.assertEqual(len(concats), 2)
        self.assertEqual({c["audio_latent"][0] for c in concats}, {freeze_id})

    def test_stage1_is_half_size_and_length_matches_the_audio(self):
        e = one(self.g, "EmptyLTXVLatentVideo")
        self.assertEqual((e["width"] * 2, e["height"] * 2), (self.s.width, self.s.height))
        self.assertEqual(e["length"] % 8, 1)
        self.assertLessEqual(e["length"] / self.s.fps, 5.0 + 1 / self.s.fps)

    def test_optional_first_frame_conditioning(self):
        s = spec()
        s.image = "face.jpg"
        g = graph.build(s, image_ref="ltx25/face.jpg", audio_ref="ltx25/speech_ref.wav")
        cls = classes(g)
        self.assertIn("LoadImage", cls)
        self.assertIn("LTXVPreprocess", cls)
        self.assertIn("LTXVImgToVideoInplace", cls)
        self.assertEqual(one(g, "LoadImage")["image"], "ltx25/face.jpg")

    def test_without_image_it_is_pure_audio_to_video(self):
        cls = classes(self.g)
        self.assertNotIn("LoadImage", cls)
        self.assertNotIn("LTXVImgToVideoInplace", cls)


class A2VSpec(unittest.TestCase):
    def setUp(self):
        self.s = spec()

    def test_audio_source_is_required(self):
        s = spec()
        s.audio_source = None
        self.assertTrue(any("audio" in p for p in s.validate()))

    def test_missing_file_is_reported(self):
        s = spec()
        s.audio_source = "/definitely/not/here.wav"
        self.assertTrue(any("not found" in p for p in s.validate()))

    def test_audio_length_prefers_the_explicit_duration(self):
        s = spec()
        self.assertEqual(s.audio_length, 5.0)
        s.audio_duration = None
        self.assertEqual(s.audio_length, s.seconds)

    def test_summary_is_honest_about_the_audio(self):
        text = graph.summary(graph.build(self.s, audio_ref="a.wav"), self.s)
        self.assertIn("audio src", text)
        self.assertIn("never", text)      # "never re-generated"


class TTSHelpers(unittest.TestCase):
    def test_short_text_is_one_chunk(self):
        self.assertEqual(tts.split_for_tts("Hello there."), ["Hello there."])

    def test_long_text_splits_at_sentences_within_limit(self):
        text = " ".join(f"Sentence number {i} keeps going a while." for i in range(60))
        parts = tts.split_for_tts(text)
        self.assertGreater(len(parts), 1)
        self.assertLessEqual(max(len(p) for p in parts), 700)
        self.assertEqual(" ".join(parts), " ".join(text.split()))

    def test_one_monster_sentence_is_hard_split(self):
        text = "word " * 400
        parts = tts.split_for_tts(text)
        self.assertLessEqual(max(len(p) for p in parts), 700)
        self.assertEqual(sum(len(p.split()) for p in parts), 400)

    def test_empty_text_errors(self):
        with self.assertRaises(tts.TTSError):
            tts.synthesize("   ")

    def test_offline_probe_does_not_raise(self):
        self.assertIn(tts.up("http://127.0.0.1:1"), (True, False))


if __name__ == "__main__":
    unittest.main()
