# ltx25 — LTX-2.5 video studio for this machine

Generate video (with synchronised audio) from **Lightricks LTX-2.5** on the local
GPU, from the CLI or a local browser front end. No cloud, no queue service, no
Python packages to install: the app is standard library only and drives the
weights that are already on disk.

```
prompt ─┐
        ├─► graph builder ─► ComfyUI HTTP API ─► AMD GPU (ROCm) ─► .mp4 + .json + contact sheet
photo ──┘                         ▲
                          the weights already installed
```

Model source: <https://huggingface.co/Lightricks/LTX-2.5> — the 22B distilled
DiT, the Gemma 4 12B text encoder, the video/audio VAEs and the x2 latent
upscaler. `ltx25 models` checks what is on disk against that repo's file list.

---

## Quick start

```bash
./bin/ltx25 doctor                  # GPU, engine, weights — what is ready?
./bin/ltx25 serve                   # start the GPU engine (ComfyUI + ROCm flags)
./bin/ltx25 gui                     # local app in the browser (127.0.0.1)

# three seconds of video with sound
./bin/ltx25 t2v -p "Slow push-in on a red fox shaking snow from its coat in a \
birch forest at dawn; breath fog rises, crows flap off the branches" -d 3 -o fox.mp4

# animate a photo
./bin/ltx25 i2v -i photo.jpg -p "The camera drifts closer; steam curls upward, \
soft café ambience" -d 5 --preset standard -o clip.mp4
```

Nothing is needed beyond Python ≥ 3.10 (`LTX25_PYTHON=/path/to/python` to choose
one). `--dry-run` / `preview` prints the exact graph without touching the GPU.

---

## Commands

| command | what it does |
|---|---|
| `doctor` | GPU/ROCm facts, engine status, weight inventory, paths |
| `models` | every LTX-2.5 file: present / size / where, plus the `hf download` command for what is missing |
| `serve` | start the engine (`--stop`, `--status`, `--foreground`, `--comfy-arg …`) |
| `t2v` | text → video |
| `i2v` | photo → video (output size follows the photo's aspect) |
| `flf2v` | first frame + last frame → video |
| `preview` | print the API graph and its digest, no GPU |
| `gui` | browser front end on `127.0.0.1` |
| `gallery` | recent clips with resolution, seed, GPU seconds |
| `log` | tail the engine log |
| `cancel` | interrupt the running job |

Useful render flags (all three render commands share them):

```
-d/--seconds  --preset draft|standard|quality  --megapixels 0.3  --aspect 9:16
--size 1280x704 (explicit)      --fps 24      --seed 42
--no-audio                      --no-refine   --refine-steps 1
--strength 0.7 (first frame)    --decode tiled|exact
--unet/--clip/--video-vae/--audio-vae/--upscaler  (any file in the model dirs)
--min-free-gib 32               --timeout 5400     --dry-run     --json
```

Exit codes: `0` rendered and passed the gate, `1` environment/request error,
`2` bad spec, `3` finished but failed the gate.

---

## What it builds, and why this shape

The graph is the one ComfyUI ships as the **official LTX-2.5 template**
(`video_ltx2_5_{t2v,i2v,flf2v}.json` → subgraph "… (LTX-2.5)"), expanded to
native comfy-core nodes and rebuilt per request:

```
stage 1 · half resolution · fixed 8-step distilled schedule
  CLIPLoader(gemma4-12b …) → CLIPTextEncode (+ negative) → LTXVConditioning
  EmptyLTXVLatentVideo(W/2,H/2,frames)
      i2v: LoadImage → LTXVPreprocess(img_compression 18)
                → LTXVImgToVideoInplace(strength 0.7)
  + LTXVEmptyLatentAudio → LTXVConcatAVLatent
  → SamplerCustomAdvanced( LTXVDualCFGGuider cfg 1/1, euler_ancestral,
        sigmas 1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0 )

stage 2 · x2 latent spatial upscaler · short refine pass
  LTXVSeparateAVLatent → LTXVLatentUpsampler
      i2v: LTXVImgToVideoInplace(strength 1.0) re-anchors the first frame
  → SamplerCustomAdvanced(sigmas 0.85, 0.725, 0.4219, 0.0)

decode
  LTXVSeparateAVLatent → VAEDecodeTiled(512/64/64/16) + LTXVAudioVAEDecode
  → CreateVideo(fps, audio) → SaveVideo
```

`flf2v` follows its own official template: one full-resolution pass with
`LTXVAddGuide` at `frame_idx 0` and `-1`, then `LTXVCropGuides` before decode.

Decisions worth knowing:

* **Why not the `LtxApi25*` blueprint node** in ComfyUI's `api_ltx2_5_*.json`
  templates: it is a subgraph wrapper, and `POST /prompt` on it dies with
  `Ltx25ImageToVideoNode.execute() missing 1 required positional argument: 'model'`.
* **Why the int8 files by default** (`*-comfy-int8-convrot`): the bf16 DiT is
  39 GiB and the bf16 encoder 25 GiB, which on a 128 GiB unified-memory APU
  leaves too little for a 720p decode. `--unet` / `--clip` switch to bf16 if you want.
* **`--min-free-gib 16`** is calibrated on a *warm* engine: with the int8 weights
  resident the machine sits around 26–31 GiB available and renders fine, so a
  larger guard would refuse perfectly good work. It is there to stop a render
  when something else has already eaten the box, not to budget the model.
* **Why sizes snap to a 64 px grid** in two-stage mode: stage 1 samples at half
  size and the upscaler doubles it, so only multiples of 64 come out at the size
  that is reported. 32-px sizes like the template's `1280x736` really render as
  704 high.
* **Slot types are checked locally** (`graph.check_types`) against the engine's
  `/object_info` before submitting, so a wrong slot index becomes a readable
  error instead of a 400 from the queue.

Model-card constraints the app enforces (`ltx25/specs.py`):

* frames must satisfy `frames % 8 == 1` — durations are converted as
  `seconds × fps → nearest 8n + 1`
* width/height divisible by 32 (64 in two-stage mode)
* distilled checkpoint: 8-step schedule, `video_cfg = audio_cfg = 1.0`

---

## Presets

| preset | target | stage-1 / stage-2 | refine steps | notes |
|---|---|---|---|---|
| `draft` | ~0.3 MP (e.g. 704×384) | 352×192 → 704×384 | 1 | idea check |
| `standard` | ~0.9 MP (1280×704) | 640×352 → 1280×704 | 3 | the official shape |
| `quality` | ~1.5 MP (1600×896) | 800×448 | 3 | slow; keep the machine quiet |

Measured on this box (Ryzen AI Max / Radeon 8060S, gfx1151, 128 GiB unified,
ROCm 7.2.4, ComfyUI 0.46, int8 weights, audio on):

| render | size · frames | GPU time |
|---|---|---|
| `t2v -d 2 --preset draft` (two-stage, audio) | 704×384 · 49 | ~35 s cold, 1.6 s when ComfyUI caches the identical graph |
| `t2v -d 2 --preset draft`, new seed | 704×384 · 49 | 39 s |
| `t2v -d 1 --no-audio --no-refine` | 704×384 · 25 | 30 s |
| `i2v -d 3 --preset draft` | 448×640 · 73 | 82 s |
| `flf2v -d 3 --preset draft` | 416×640 · 73 | 64 s |
| `flf2v -d 4 --preset standard` (single full-res pass) | 768×1152 · 97 | 220 s (~19 s/step) |
| first model load (20 GiB DiT + 14 GiB encoder) | — | ~40 s, then resident |

All four graph shapes (two-stage + audio, single stage, silent, guided) were
run end to end on this machine; the clips are in `renders/` with their sidecars.

Every render is gated, not trusted: `ffprobe` checks the container, resolution,
frame count, duration and the audio stream, and a 4-frame contact sheet is
written next to the clip (`<name>.strip.jpg`) because a zero exit code does not
prove the requested action happened.

---

## The local front end

```bash
./bin/ltx25 gui            # prints the URL and opens a browser
```

Mode tabs (text / photo / first+last), prompt, duration slider, preset, aspect,
seed, audio and refine switches, advanced block (negative prompt, conditioning
strength, refine steps, decode), live step progress from the engine's websocket,
a video player with the run's metadata, and a gallery of recent clips.

It binds to `127.0.0.1` only and has no authentication — the ComfyUI queue has
none either, so keep both off the LAN.

---

## Python API

```python
from ltx25 import specs, render

spec = specs.build("standard", prompt="waves roll under a grey sky, gulls circle",
                   seconds=5, megapixels=0.6)
spec.audio = True
result = render.render(spec, progress=print, out=None)

print(result.path, result.ok)
print(result.probe.describe())        # 1024x576 121f 24fps 5.04s v=h264 a=aac …
```

Other entry points: `engine.start/stop/status`, `modelzoo.inventory()`,
`graph.build(spec)`, `graph.summary(...)`, `Comfy(host).submit/wait`.

---

## Weights

`ltx25 models` prints this table live and offers the exact download command.
Files go into the ComfyUI tree (`models/<folder>/`), matching the HF repo layout:

| component | file | size |
|---|---|---|
| transformer (default) | `diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors` | 21 GB |
| transformer (bf16) | `diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors` | 40 GB |
| text encoder | `text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors` | 15 GB |
| video VAE | `vae/ltx-2.5-video-vae-bf16.safetensors` | 1.4 GB |
| audio VAE | `vae/ltx-2.5-audio-vae-bf16.safetensors` | 0.3 GB |
| x2 latent upscaler | `latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors` | 1 GB |
| duration head (optional) | `model_patches/ltx-2.5-duration-head-bf16.safetensors` | 3.8 MB |

The repo is gated: accept the LTX-2.x terms on the model page and run
`hf auth login` before downloading. `--*-int8-convrot` files are **ComfyUI-only**
by the model card — this app is a ComfyUI driver, so that is the right pack here.

Paths are discovered, not hard-coded; override with
`LTX25_COMFY_HOME`, `LTX25_COMFY_PYTHON`, `LTX25_HOST`, `LTX25_OUTPUT_DIR`.

---

## Environment notes (AMD / gfx1151)

The engine is launched with what a Strix Halo APU needs, set in `ltx25/config.py`:

```
HSA_ENABLE_SDMA=0   # kernel-hang guard under GTT pressure on unified memory
HSA_XNACK=1         # correct fault semantics for GTT pages
ComfyUI: --disable-smart-memory --use-ck-attention
```

* **The `ltx-pipelines` / PyTorch route from the model card does not work on
  this GPU** (see the `ltx2-python-rocm` notes: ROCm setup succeeds, generation
  segfaults, and the maintainer states AMD/ROCm is not planned). Driving the
  same weights through ComfyUI's native LTXV nodes is the working local path.
* Sizes that need more than ~40 GiB of headroom are better run after closing
  other GPU services; `--min-free-gib` refuses to start a render when RAM is
  already tight.
* Long first step: loading a 21 GiB transformer from NVMe takes tens of seconds.

## Troubleshooting

| symptom | cause / fix |
|---|---|
| `no engine answering on http://127.0.0.1:8188` | `ltx25 serve`, or `--start` on a render command |
| `graph rejected … Invalid image file: x.jpg` | the file must live in ComfyUI's `input/`; `ltx25` uploads it (`input/ltx25/…`) and references it with its subfolder |
| `width 1280 is not a multiple of 64` | two-stage doubles a half-size pass; use `--size 1280x704`, another 64-px size, or `--no-refine` |
| `graph does not type-check against this engine` | ComfyUI is older than the graph expects — update to ≥ 0.46 and restart the engine |
| render is silent | `--no-audio` was used, or the audio VAE is missing (`ltx25 models`) |
| clip is shorter than asked | durations round to `8n+1` frames; `preview` shows the exact frame count |
| `flf2v` barely moves | measured here: a 12 % crop shift between the two frames produced a *gentle* drift, not a full pan, and small objects (the toast) mutated a little. Keep the pair close, prefer `--preset standard`, and expect interpolation rather than a choreographed camera move |
| engine died mid-render | `ltx25 log --engine-log`, then `ltx25 serve` again |

## Layout

```
bin/ltx25              launcher (python3 -m ltx25 with PYTHONPATH set)
ltx25/cli.py           command line
ltx25/specs.py         model-card constraints, presets, sigma schedules
ltx25/graph.py         official LTX-2.5 topology → ComfyUI API format + type checker
ltx25/comfy.py         HTTP client, step progress (stdlib websocket), upload
ltx25/engine.py        engine lifecycle (start/stop/status) with ROCm env
ltx25/render.py        orchestration: preflight → submit → wait → fetch → gate
ltx25/verify.py        ffprobe gate + contact sheet
ltx25/modelzoo.py      HF file manifest and local inventory
ltx25/webapp.py        local browser front end (stdlib http.server)
ltx25/static/index.html
tests/                 48 unittest cases (no third-party deps)
renders/               output clips, sidecar .json and .strip.jpg
```

Run the tests: `python3 -m unittest discover -s tests`

## License & responsible use

The model weights are under the **LTX-2.x Community License Agreement**
(linked from the model card) — check it before publishing commercial work.
This code is MIT. LTX-2.5 is a generative model: it can produce plausible but
false content, and audio is generated too — label synthetic video accordingly.
