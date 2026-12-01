"""Build LTX-2.5 graphs in ComfyUI **API format** (the `{"prompt": {...}}` body).

Topology is the official one from ComfyUI's shipped LTX-2.5 templates
(`video_ltx2_5_{t2v,i2v,flf2v}.json` -> subgraph "… (LTX-2.5)"), flattened to
native comfy-core nodes:

**t2v / i2v - the two-stage distilled pipeline**

    stage 1 (half resolution, fixed 8-step distilled schedule)
      CLIPLoader -> CLIPTextEncode(positive/negative) -> LTXVConditioning
      EmptyLTXVLatentVideo(W/2,H/2,frames)
          [i2v: LoadImage -> LTXVPreprocess -> LTXVImgToVideoInplace(strength)]
        + LTXVEmptyLatentAudio -> LTXVConcatAVLatent
      -> SamplerCustomAdvanced(LTXVDualCFGGuider cfg 1/1, euler_ancestral,
              sigmas 1.0,0.99375,...,0.421875,0.0)
    stage 2 (x2 latent spatial upscaler, short refine pass)
      LTXVSeparateAVLatent -> LTXVLatentUpsampler -> [i2v: LTXVImgToVideoInplace
              at end_strength, re-anchoring the first frame] -> LTXVConcatAVLatent
      -> SamplerCustomAdvanced(sigmas 0.85,0.725,0.4219,0.0)
    decode
      LTXVSeparateAVLatent -> VAEDecodeTiled/VAEDecode + LTXVAudioVAEDecode
      -> CreateVideo(fps, audio) -> SaveVideo

**flf2v - first & last frame, official single full-resolution pass**

      EmptyLTXVLatentVideo(W,H) -> LTXVAddGuide(frame_idx 0) -> LTXVAddGuide(frame_idx -1)
      -> concat audio -> sample -> separate -> LTXVCropGuides -> decode

(The `api_ltx2_5_*.json` templates instead use the `LtxApi25*` blueprint nodes.
Those are subgraph wrappers: POSTing one to /prompt fails with
`Ltx25ImageToVideoNode.execute() missing 1 required positional argument: 'model'`,
which is why this module builds the expanded graph.)
"""

from __future__ import annotations

from typing import Any

from .specs import STAGE1_SIGMAS, RenderSpec, sigma_string, stage2_sigmas

Ref = tuple[str, int]


class GraphError(ValueError):
    pass


class Graph:
    """Incremental builder for ComfyUI's API workflow format."""

    def __init__(self) -> None:
        self.nodes: dict[str, dict[str, Any]] = {}
        self._n = 0

    def add(self, class_type: str, inputs: dict[str, Any], label: str = "") -> Ref:
        self._n += 1
        nid = str(self._n)
        self.nodes[nid] = {"class_type": class_type, "inputs": dict(inputs),
                           "_meta": {"title": label or class_type}}
        return (nid, 0)

    @staticmethod
    def slot(ref: Ref, slot: int) -> Ref:
        return (ref[0], slot)

    def out(self) -> dict[str, dict[str, Any]]:
        ids = set(self.nodes)
        for nid, node in self.nodes.items():
            for key, val in node["inputs"].items():
                if (isinstance(val, (list, tuple)) and len(val) == 2
                        and isinstance(val[0], str) and isinstance(val[1], int)):
                    if val[0] not in ids:
                        raise GraphError(
                            f"node {nid} ({node['class_type']}).{key} references "
                            f"{val[0]!r}, which is not a node id"
                        )
        return self.nodes


def build(spec: RenderSpec, image_ref: str | None = None,
          last_frame_ref: str | None = None,
          audio_ref: str | None = None) -> dict[str, dict[str, Any]]:
    """Return the API workflow for `spec`.

    `image_ref` / `last_frame_ref` / `audio_ref` are the names ComfyUI knows the
    uploaded files under (what `/upload/image` returned), not local paths.
    """
    problems = spec.validate()
    if problems:
        raise GraphError("; ".join(problems))

    g = Graph()
    frames = spec.frames
    guides = spec.mode == "flf2v"
    # a2v: audio is the *source*. The official LTX-2.5 A2V workflow encodes it,
    # freezes those tokens with a zero noise mask in both stages, and muxes the
    # original waveform at the end - the audio is never re-generated.
    from_audio = spec.mode == "a2v"
    audio = bool(spec.audio) or from_audio
    with_image = spec.mode in ("i2v", "flf2v") or (from_audio and bool(spec.image))
    # flf2v runs one full-resolution pass (official template); t2v/i2v run the
    # two-stage pipeline, so stage 1 works at half resolution.
    base = (spec.width, spec.height) if (guides or not spec.refine) else spec.stage1_size

    # ------------------------------------------------------------------ models
    unet = g.add("UNETLoader", {"unet_name": spec.unet, "weight_dtype": "default"},
                 "LTX-2.5 transformer")
    clip = g.add("CLIPLoader", {"clip_name": spec.clip, "type": "ltxv", "device": "default"},
                 "Gemma 4 text encoder")
    vvae = g.add("VAELoader", {"vae_name": spec.video_vae}, "Video VAE")
    avae = g.add("VAELoader", {"vae_name": spec.audio_vae}, "Audio VAE")

    # ------------------------------------------------------------- conditioning
    pos = g.add("CLIPTextEncode", {"clip": Graph.slot(clip, 0), "text": spec.prompt},
                "Positive prompt")
    neg = g.add("CLIPTextEncode", {"clip": Graph.slot(clip, 0), "text": spec.negative},
                "Negative prompt")
    cond = g.add("LTXVConditioning", {"positive": Graph.slot(pos, 0),
                                      "negative": Graph.slot(neg, 0),
                                      "frame_rate": float(spec.fps)}, "LTXV conditioning")

    # ------------------------------------------------------------- first frames
    pre = pre_last = None
    if with_image:
        load = g.add("LoadImage", {"image": image_ref or spec.image or ""}, "First frame")
        pre = g.add("LTXVPreprocess", {"image": Graph.slot(load, 0),
                                       "img_compression": spec.img_compression},
                    "Preprocess first frame")
        if spec.mode == "flf2v":
            load_last = g.add("LoadImage", {"image": last_frame_ref or spec.last_frame or ""},
                              "Last frame")
            pre_last = g.add("LTXVPreprocess", {"image": Graph.slot(load_last, 0),
                                                "img_compression": spec.img_compression},
                             "Preprocess last frame")

    # --------------------------------------------------------------- stage one
    latent1 = g.add("EmptyLTXVLatentVideo",
                    {"width": base[0], "height": base[1], "length": frames, "batch_size": 1},
                    f"Stage-1 latent {base[0]}x{base[1]}")
    vid1, cond_out = Graph.slot(latent1, 0), cond
    if spec.mode in ("i2v", "a2v") and pre is not None:
        vid1 = Graph.slot(
            g.add("LTXVImgToVideoInplace", {"vae": Graph.slot(vvae, 0),
                                            "image": Graph.slot(pre, 0),
                                            "latent": Graph.slot(latent1, 0),
                                            "strength": spec.strength, "bypass": False},
                  "Condition on first frame"), 0)
    elif spec.mode == "flf2v":
        g1 = g.add("LTXVAddGuide", {"positive": Graph.slot(cond, 0),
                                    "negative": Graph.slot(cond, 1),
                                    "vae": Graph.slot(vvae, 0),
                                    "latent": Graph.slot(latent1, 0),
                                    "image": Graph.slot(pre, 0),
                                    "frame_idx": 0, "strength": spec.strength},
                   "Guide first frame")
        g2 = g.add("LTXVAddGuide", {"positive": Graph.slot(g1, 0),
                                    "negative": Graph.slot(g1, 1),
                                    "vae": Graph.slot(vvae, 0),
                                    "latent": Graph.slot(g1, 2),
                                    "image": Graph.slot(pre_last, 0),
                                    "frame_idx": -1, "strength": spec.strength},
                   "Guide last frame")
        vid1, cond_out = Graph.slot(g2, 2), g2

    lat1 = vid1
    alat1 = frozen = trim = None
    if from_audio:
        load_a = g.add("LoadAudio", {"audio": audio_ref or spec.audio_source or ""}, "Source audio")
        dur = float(spec.audio_length or spec.seconds)
        trim = g.add("TrimAudioDuration",
                     {"audio": Graph.slot(load_a, 0),
                      "start_index": float(spec.audio_start), "duration": dur},
                     f"Trim to {dur:g}s")
        aenc = g.add("LTXVAudioVAEEncode", {"audio": Graph.slot(trim, 0),
                                            "audio_vae": Graph.slot(avae, 0)},
                     "Encode audio to latents")
        mask = g.add("SolidMask", {"value": 0, "width": 1024, "height": 1024},
                     "Zero mask = freeze audio tokens")
        frozen = g.add("SetLatentNoiseMask", {"samples": Graph.slot(aenc, 0),
                                              "mask": Graph.slot(mask, 0)},
                       "Freeze audio (untouched in both stages)")
        audio_latent_ref: Ref = Graph.slot(frozen, 0)
    elif audio:
        alat1 = g.add("LTXVEmptyLatentAudio", {"audio_vae": Graph.slot(avae, 0),
                                               "frames_number": frames,
                                               "frame_rate": float(spec.fps), "batch_size": 1},
                      "Empty audio latent")
        audio_latent_ref = Graph.slot(alat1, 0)
    else:
        audio_latent_ref = None

    if audio:
        concat1 = g.add("LTXVConcatAVLatent", {"video_latent": vid1,
                                              "audio_latent": audio_latent_ref},
                        "Concat A+V (stage 1)")
        lat1 = Graph.slot(concat1, 0)

    def add_guider(label: str) -> Ref:
        """A2V uses plain CFG (the audio is fixed); generative audio uses dual CFG."""
        if from_audio:
            return g.add("CFGGuider", {"model": Graph.slot(unet, 0),
                                       "positive": Graph.slot(cond_out, 0),
                                       "negative": Graph.slot(cond_out, 1),
                                       "cfg": spec.cfg}, label)
        return g.add("LTXVDualCFGGuider", {"model": Graph.slot(unet, 0),
                                           "positive": Graph.slot(cond_out, 0),
                                           "negative": Graph.slot(cond_out, 1),
                                           "video_cfg": spec.cfg,
                                           "audio_cfg": spec.audio_cfg}, label)

    guider1 = add_guider("CFG guider (stage 1)")
    cur = g.add("SamplerCustomAdvanced", {
        "noise": g.add("RandomNoise", {"noise_seed": spec.seed}, "Seed"),
        "guider": Graph.slot(guider1, 0),
        "sampler": g.add("KSamplerSelect", {"sampler_name": spec.sampler}, "Sampler"),
        "sigmas": g.add("ManualSigmas", {"sigmas": sigma_string(STAGE1_SIGMAS)}, "Stage-1 sigmas"),
        "latent_image": lat1,
    }, f"Stage 1: {base[0]}x{base[1]} x {frames}f")

    audio_ref = audio_latent_ref

    # --------------------------------------------------------------- stage two
    if spec.refine and not guides:
        # only an A+V latent may be split; without audio stage 1 already produced
        # a plain video latent, which goes straight into the upsampler
        if audio:
            sep1 = g.add("LTXVSeparateAVLatent", {"av_latent": Graph.slot(cur, 0)},
                         "Split A+V (after stage 1)")
            video_in = Graph.slot(sep1, 0)
            if not from_audio:
                # generative audio continues from stage 1; a conditioned track does
                # not - the official A2V workflow re-feeds the ORIGINAL frozen
                # tokens so the picture cannot drift away from the source audio
                audio_ref = Graph.slot(sep1, 1)
        else:
            video_in = Graph.slot(cur, 0)
        upm = g.add("LatentUpscaleModelLoader", {"model_name": spec.upscaler},
                    "Latent spatial upscaler x2")
        up = g.add("LTXVLatentUpsampler", {"samples": video_in,
                                           "upscale_model": Graph.slot(upm, 0),
                                           "vae": Graph.slot(vvae, 0)},
                   f"Upscale latents -> {spec.width}x{spec.height}")
        vid2 = Graph.slot(up, 0)
        if with_image and spec.mode != "flf2v":
            vid2 = Graph.slot(
                g.add("LTXVImgToVideoInplace", {"vae": Graph.slot(vvae, 0),
                                                "image": Graph.slot(pre, 0),
                                                "latent": Graph.slot(up, 0),
                                                "strength": spec.end_strength, "bypass": False},
                      "Re-anchor first frame (stage 2)"), 0)
        lat2 = vid2
        if audio:
            # A2V re-uses the ORIGINAL frozen audio tokens, not stage 1's output
            c2 = g.add("LTXVConcatAVLatent", {"video_latent": vid2,
                                              "audio_latent": audio_ref},
                       "Concat A+V (stage 2)")
            lat2 = Graph.slot(c2, 0)
        cur = g.add("SamplerCustomAdvanced", {
            "noise": g.add("RandomNoise", {"noise_seed": spec.seed}, "Seed (refine)"),
            "guider": add_guider("CFG guider (stage 2)"),
            "sampler": g.add("KSamplerSelect", {"sampler_name": spec.sampler}, "Sampler (refine)"),
            "sigmas": g.add("ManualSigmas", {"sigmas": sigma_string(stage2_sigmas(spec.refine_steps))},
                            "Stage-2 sigmas"),
            "latent_image": lat2,
        }, f"Stage 2 refine ({spec.refine_steps} steps @ {spec.width}x{spec.height})")

    # ------------------------------------------------------------------- decode
    video_src, crop = Graph.slot(cur, 0), None
    audio_src = None
    if audio:
        sep = g.add("LTXVSeparateAVLatent", {"av_latent": Graph.slot(cur, 0)},
                    "Split A+V (final)")
        video_src, audio_src = Graph.slot(sep, 0), Graph.slot(sep, 1)
    if guides:
        # the guide frames are conditioning, not output: drop them again.
        # LTXVCropGuides returns (positive, negative, latent) - the latent is slot 2
        crop = g.add("LTXVCropGuides", {"positive": Graph.slot(cond_out, 0),
                                        "negative": Graph.slot(cond_out, 1),
                                        "latent": video_src}, "Crop guide frames")
        video_src = Graph.slot(crop, 2)

    if spec.decode == "tiled":
        dec = g.add("VAEDecodeTiled", {"samples": video_src, "vae": Graph.slot(vvae, 0),
                                       "tile_size": spec.tile_size,
                                       "overlap": spec.tile_overlap,
                                       "temporal_size": spec.temporal_size,
                                       "temporal_overlap": spec.temporal_overlap},
                    "Decode pixels (tiled)")
    else:
        dec = g.add("VAEDecode", {"samples": video_src, "vae": Graph.slot(vvae, 0)},
                    "Decode pixels")

    mk: dict[str, Any] = {"images": Graph.slot(dec, 0), "fps": float(spec.fps)}
    if from_audio:
        # the requested waveform goes straight into the container, unchanged
        mk["audio"] = Graph.slot(trim, 0)
    elif audio_src is not None:
        adec = g.add("LTXVAudioVAEDecode", {"samples": audio_src,
                                            "audio_vae": Graph.slot(avae, 0)}, "Decode audio")
        mk["audio"] = Graph.slot(adec, 0)
    video = g.add("CreateVideo", mk, "Mux video")
    g.add("SaveVideo", {"video": Graph.slot(video, 0), "filename_prefix": spec.resolve_prefix(),
                        "format": "auto"}, "Save mp4")
    return g.out()


def check_types(g: dict[str, dict[str, Any]], info: dict[str, Any]) -> list[str]:
    """Cross-check every edge against the engine's own node definitions.

    The engine only reports a slot mismatch after the whole prompt is submitted,
    with a message like "samples, received_type(CONDITIONING) mismatch
    input_type(LATENT)". Checking the links against /object_info first turns that
    into a readable local error, and catches a wrong slot index (e.g. reading a
    LATENT from slot 0 of a node that returns CONDITIONING there).
    """
    problems: list[str] = []
    for nid, node in g.items():
        cls = node["class_type"]
        for key, val in node["inputs"].items():
            if not (isinstance(val, (list, tuple)) and len(val) == 2
                    and isinstance(val[0], str) and isinstance(val[1], int)):
                continue
            src = g.get(val[0])
            if not src:
                problems.append(f"{nid} ({cls}).{key}: unknown source node {val[0]!r}")
                continue
            want = _input_type(info, cls, key)
            got = _output_type(info, src["class_type"], val[1])
            if want and got and want != got:
                problems.append(
                    f"{nid} ({cls}).{key} expects {want}, but {src['class_type']} "
                    f"slot {val[1]} gives {got}"
                )
            elif got is None and want:
                problems.append(
                    f"{nid} ({cls}).{key}: {src['class_type']} has no output slot {val[1]}"
                )
    return problems


def _input_type(info: dict, cls: str, key: str) -> str | None:
    node = info.get(cls)
    if not node:
        return None
    combo = {**node.get("input", {}).get("required", {}), **node.get("input", {}).get("optional", {})}
    spec = combo.get(key)
    if not spec:
        return None
    t = spec[0] if isinstance(spec, (list, tuple)) and spec else spec
    # widgets are lists of options or typed-input descriptors, not node types
    return t if isinstance(t, str) and t.isupper() else None


def _output_type(info: dict, cls: str, slot: int) -> str | None:
    node = info.get(cls)
    if not node:
        return None
    outs = node.get("output") or []
    if slot >= len(outs):
        return None
    return outs[slot]


def summary(graph: dict[str, dict[str, Any]], spec: RenderSpec) -> str:
    """Short digest of what a graph will do."""
    chain = list(dict.fromkeys(n["class_type"] for n in graph.values()))
    lines = [
        f"mode      : {spec.mode}" + (" (single full-res pass, guide frames cropped after sampling)"
                                     if spec.mode == "flf2v" else ""),
        f"clip      : {spec.frames} frames @ {spec.fps} fps = {spec.real_seconds:.2f}s",
        f"size      : {spec.width}x{spec.height}",
    ]
    if spec.refine and spec.mode != "flf2v":
        w, h = spec.stage1_size
        lines.append(f"            stage 1 at {w}x{h}, x2 latent upscaler, stage 2 at full size")
    lines.append(f"schedule  : stage 1 = {len(STAGE1_SIGMAS) - 1} distilled steps [{sigma_string(STAGE1_SIGMAS)}]")
    if spec.refine and spec.mode != "flf2v":
        lines.append(f"            stage 2 = {spec.refine_steps} steps [{sigma_string(stage2_sigmas(spec.refine_steps))}]")
    if spec.mode in ("i2v", "flf2v"):
        lines.append(f"condition : strength {spec.strength} on {spec.image}"
                     + (f", end_strength {spec.end_strength} on {spec.last_frame}"
                        if spec.mode == "flf2v" else f", re-anchored at {spec.end_strength}"))
    if spec.mode == "a2v":
        lines.append(f"audio src : {spec.audio_source}  (start {spec.audio_start:g}s, "
                     f"{spec.audio_length or spec.seconds:g}s of it, tokens frozen)")
        lines.append("            the original waveform is muxed into the mp4 - never "
                     "re-generated, so voice and words are exactly the input")
        if spec.image:
            lines.append(f"            first frame {spec.image} (strength {spec.strength})")
    lines.append(f"audio     : {'on' if spec.audio else 'off'} (audio_cfg {spec.audio_cfg})")
    lines.append(f"seed/cfg  : {spec.seed} / video_cfg {spec.cfg}, sampler {spec.sampler}")
    lines.append(f"decode    : {spec.decode} (tile {spec.tile_size}, temporal {spec.temporal_size})")
    lines.append(f"weights   : {spec.unet}")
    lines.append(f"            {spec.clip}")
    lines.append(f"            {spec.video_vae} + {spec.audio_vae}")
    lines.append(f"nodes     : {len(graph)}  {' -> '.join(chain)}")
    return "\n".join(lines)
