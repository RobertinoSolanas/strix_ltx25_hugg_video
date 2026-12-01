# ltx25 — LTX-2.5 video generation on this machine

A native app for generating **video with synchronised audio** from
[Lightricks LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) on the **local
GPU**, using the weights already installed on disk. No cloud, no account, no
upload. Standard library only — **nothing to install**; it runs on the stock
system Python (`pip install -e .` is optional, only to put `ltx25` on PATH).

Everything below was run and verified on this box. Clips land in
[`renders/`](renders/) (git-ignored) beside their metadata sidecar and contact
sheet.

```
prompt ─┐
        ├─► graph builder ─► ComfyUI HTTP API ─► AMD GPU (ROCm) ─► .mp4 + .json + .strip.jpg
photo ──┘                       ▲
                     the LTX-2.5 weights already installed
```

## Start here — the short version

```bash
# check what this machine has (GPU, weights, engine, paths)
./bin/ltx25 doctor

# 1. start the GPU engine  ->  ComfyUI on http://127.0.0.1:8188
./bin/ltx25 serve
./bin/ltx25 serve --status        # up? pid? which ComfyUI? how much memory?
./bin/ltx25 serve --stop          # stop it again

# 2. open the app in your browser  ->  http://127.0.0.1:8899
./bin/ltx25 gui
./bin/ltx25 gui --lan    # same app from a phone on your network, behind a token

# ...or skip the GUI: a render starts the engine on its own
./bin/ltx25 t2v -p "Slow push-in on a red fox shaking snow from its coat in a birch \
forest at dawn; breath fog rises, crows flap off the branches" -d 5 -o fox.mp4
```

Nothing else is needed: no install step, no account, no network (the only
internet use is downloading weights). Full details for both servers —
foreground mode, logs, extra ComfyUI flags, systemd autostart, remote access —
are in [Start here: the two servers](#start-here-the-two-servers).

### First run on a fresh checkout

1. **Python ≥ 3.10** and nothing else: `python3 --version`. No venv, no `pip install`.
2. **Point at the ComfyUI tree if it is not the usual place.** `doctor` prints
   which tree it found. To choose another, either form works — the folder that
   holds `main.py`, or its parent:

   ```bash
   export LTX25_COMFY_HOME=~/src/comfyui_home/ComfyUI   # the checkout itself
   export LTX25_COMFY_HOME=~/src/comfyui_home          # ...or the root above it
   ```

   A path that contains no ComfyUI is not silently ignored: `doctor` and every
   render print `!! config: LTX25_COMFY_HOME=… ignored`.
3. **Weights.** If `doctor` (or `models`) reports missing files, it prints the
   exact `hf download …` command — the repo is gated, so accept the LTX-2.x terms
   on the model page and `hf auth login` first. See [Weights](#weights).
4. **Start the engine:** `./bin/ltx25 serve` (ready in ~6 s).
5. **Render something small first** — the first job after a start has to page in
   ~34 GiB of weights, so allow **68–77 s**, then 30–39 s per comparable clip:
   `./bin/ltx25 i2v -i photo.jpg -p "camera drifts closer; steam curls upward" -d 3 --preset draft`

**Contents** ·
[Start here: the short version](#start-here--the-short-version) ·
[Start here: the two servers](#start-here-the-two-servers) ·
[Quick start](#quick-start-recipes) ·
[Speech in the video](#speech-in-the-video--audio-as-a-source) ·
[Memory & stalls](#memory-and-why-renders-stall) ·
[CLI reference](#cli-reference) ·
[Browser app](#browser-app) ·
[Python API](#python-api) ·
[How it works](#how-it-works) ·
[Presets & speed](#presets--measured-speed) ·
[Weights](#weights) ·
[Environment variables](#environment-variables) ·
[Troubleshooting](#troubleshooting) ·
[Development](#development)

---

## Start here: the two servers

There are two processes, and both are optional to manage by hand:

| server | what it is | default address | started by |
|---|---|---|---|
| **engine** | ComfyUI holding the 22B transformer in RAM | `http://127.0.0.1:8188` | `ltx25 serve` — or automatically by a render |
| **front end** | the browser app | `http://127.0.0.1:8899` | `ltx25 gui` |

### 1. Start the GPU engine

```bash
./bin/ltx25 serve                 # start it in the background and wait until ready
./bin/ltx25 serve --status        # is it up? which pid, which ComfyUI, how much memory
./bin/ltx25 serve --foreground    # run in this terminal (Ctrl-C stops it)
./bin/ltx25 serve --log /tmp/comfyui.log     # choose the log file
./bin/ltx25 serve --stop          # SIGINT the listener, SIGKILL if it ignores it

# pass extra flags to ComfyUI's main.py — two tokens, two forms (verified):
./bin/ltx25 serve --comfy-arg=--preview-method --comfy-arg=none
./bin/ltx25 serve -- --preview-method none
# (a single `--comfy-arg --highvram` cannot work: argparse would consume the
#  value as its own option — both forms above exist so you never hit that)
```

Ready state is verified by polling `/system_stats`, so `serve` returns only when
the engine actually answers — measured **~6 s** on this machine:

```
engine ready on http://127.0.0.1:8188 (ComfyUI 0.46.0), pid 91953
```

Under the hood `serve` runs exactly this (paths discovered at runtime):

```bash
cd ~/Documents/development/comfyui_flu2_strix_halo/ComfyUI
HSA_ENABLE_SDMA=0 HSA_XNACK=1 \
  ../.comfyui/bin/python main.py --listen 127.0.0.1 --port 8188 \
      --disable-smart-memory --use-ck-attention
```

Those two `HSA_` variables are **mandatory on a Strix Halo APU** (unified
memory): `HSA_ENABLE_SDMA=0` prevents kernel hangs under GTT pressure,
`HSA_XNACK=1` gives correct fault semantics for GTT pages. `--use-ck-attention`
measured ~9 % faster than torch SDPA here with identical output. If you prefer
to start ComfyUI yourself, that is fine — the app only needs something
answering on the port.

> **First render after a start is slow.** The engine answers in seconds, but the
> first job has to page in ~20 GiB of transformer + ~14 GiB of text encoder from
> NVMe. Measured: **68–77 s for the first render** after `serve`, then 30–39 s
> per comparable clip, and 1.6 s for an identical repeat (ComfyUI caches).

### 2. Start the browser app

```bash
./bin/ltx25 gui                   # prints the URL and opens a browser
./bin/ltx25 gui --port 9000       # exact port (fails instead of silently moving)
./bin/ltx25 gui --no-open         # server only
./bin/ltx25 gui --host http://127.0.0.1:8188   # point at another engine
```

It stays in the foreground; **Ctrl-C stops the front end and never touches the
engine.**

From another machine, tunnel instead of exposing it:

```bash
ssh -L 8899:127.0.0.1:8899 <this-box>
# then open http://localhost:8899 from your own machine
```

By default both bind to `127.0.0.1` only, and neither has accounts: ComfyUI's
queue has no authentication at all, so exposing it hands a stranger your GPU, RAM
and the files under the ComfyUI input/output trees.

### Reach it from a phone or another machine

```bash
./bin/ltx25 gui --lan                          # 0.0.0.0 + a printed token URL
./bin/ltx25 gui --lan --token pick-your-own-secret
./bin/ltx25 gui --bind 192.168.178.30 --port 8899    # one specific interface
./bin/ltx25 gui --lan --no-token --yes               # fully open - read the warning
```

`--lan` **arms a shared token** automatically and prints the URL to open:

```
  front end : http://127.0.0.1:8899/
  on your network : http://192.168.178.30:8899/?token=Syi0QO8WNjPoIc6eg4qZ0w
  protected by token: Syi0QO8WNjPoIc6eg4qZ0w  (loopback never needs it)
  note: browsers only hand out the microphone on localhost/https, so the mic
        button stays disabled on http://<lan-ip>.
```

How the gate behaves — each row is a test, not an intention:

| request | result |
|---|---|
| `http://127.0.0.1:8899/` on this machine | allowed; a token is never needed locally |
| LAN address, no token | `401`; a browser gets a small paste-the-token page |
| LAN with `?token=…` | allowed, and a `ltx25` cookie is set so **thumbnails, audio and video load** without a token on every URL |
| LAN with a wrong token | `401`, compared with `hmac.compare_digest` so it cannot be timing-attacked |
| `POST /api/render` from the LAN without the token | `401` — opening the box does not hand out the GPU |
| `--no-token` | prints a warning and refuses to start unless you also pass `--yes` |

The engine stays on loopback even with `gui --lan`, because the front end proxies
it. `serve --lan` exists for when you really want ComfyUI itself reachable and
also demands `--yes`.

Worth doing anyway: firewall it (`sudo ufw limit 8899/tcp`, or allow just your
subnet). The token appears in your shell history and in the shared URL, and plain
HTTP means it crosses the LAN in clear text — fine at home, not on a public
network.

### 3. You usually don't need either command

A render starts the engine on demand; the front end starts on demand. The
minimum session is one command:

```bash
./bin/ltx25 gui
# or
./bin/ltx25 t2v -p "…" -d 5 -o out.mp4        # engine auto-starts
./bin/ltx25 t2v -p "…" --no-start             # …or refuse if it isn't running
```

### 4. Optional: start the engine at login (systemd user unit)

```ini
# ~/.config/systemd/user/ltx25-engine.service
[Unit]
Description=LTX-2.5 ComfyUI engine
After=network.target

[Service]
WorkingDirectory=%h/Documents/development/comfyui_flu2_strix_halo/ComfyUI
Environment=HSA_ENABLE_SDMA=0
Environment=HSA_XNACK=1
ExecStart=%h/Documents/development/comfyui_flu2_strix_halo/.comfyui/bin/python main.py \
    --listen 127.0.0.1 --port 8188 --disable-smart-memory --use-ck-attention
Restart=on-failure

[Install]
WantedBy=default.target
```

```bash
systemctl --user daemon-reload && systemctl --user enable --now ltx25-engine
```

### 5. Check everything at once

```bash
./bin/ltx25 doctor [--engine-log]
```

```
hardware
  GPU        : AMD Radeon 8060S Graphics (gfx1151)
  RAM        : 51 / 123 GiB free
  VRAM       : 0.5 GiB reported by rocm-smi
  disk free  : 410 GiB at ~/Documents/development/comfyui_flu2_strix_halo/ComfyUI
  note       : unified memory: the GPU budget is system RAM (123 GiB), not the
               0.5 GiB carve-out rocm-smi reports

engine
  http://127.0.0.1:8188 is up (ComfyUI 0.46.0), pid 93443
  install    : ~/…/comfyui_flu2_strix_halo/ComfyUI (found)
  server py  : ~/…/comfyui_flu2_strix_halo/.comfyui/bin/python
  ROCm env   : {'HSA_ENABLE_SDMA': '0', 'HSA_XNACK': '1'}

weights
 ok diffusion_models  ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors  20.0 GiB  comfy
 …
all required files present - nothing to download.
```

---

## Quick start recipes

```bash
cd ~/Documents/development/pi/strix_ltx25_hugg_video

# text → video, 5 s, with sound
./bin/ltx25 t2v -p "Slow push-in on a red fox shaking snow from its coat in a birch \
forest at dawn; breath fog rises, crows flap off the branches" -d 5 -o fox.mp4

# photo → video (output size follows the photo's aspect ratio automatically)
./bin/ltx25 i2v -i photo.jpg -p "The camera drifts closer; steam curls upward in the \
warm window light, soft café ambience with cups clinking" -d 5 -o clip.mp4

# first frame → last frame
./bin/ltx25 flf2v -i start.jpg --last-frame end.jpg -p "Steady pan right; steam keeps rising" -d 4

# make a face say a sentence in a chosen voice, all local
# (same thing in the browser: ./bin/ltx25 gui  ->  "Voice" tab)
./bin/ltx25 voices
./bin/ltx25 a2v --say "Hello. This voice was synthesised on my own machine." \\
    --voice Gianna.wav -i portrait.jpg -p "portrait speaking to camera" -o speak.mp4

# portrait 9:16 at 0.4 MP, silent, one pass
./bin/ltx25 t2v -p "…" --aspect 9:16 --megapixels 0.4 --no-audio --no-refine

# fast idea check, then the good take
./bin/ltx25 i2v -i photo.jpg -p "…" -d 3 --preset draft -o take1_draft.mp4
./bin/ltx25 i2v -i photo.jpg -p "…" -d 5 --preset standard -o take2_good.mp4

# inspect the exact node graph before spending GPU time
./bin/ltx25 preview --mode i2v -i photo.jpg -p "…" -d 4 --preset standard | head -20
./bin/ltx25 t2v -p "…" --dry-run                 # graph JSON too

# prompt from a file or a pipe
./bin/ltx25 t2v -f shot.txt -d 6 -o out.mp4
echo "a slow aerial over coastal pines at dusk" | ./bin/ltx25 t2v -f - -d 4 -o out.mp4

# seed sweep, pick the best
for s in 11 22 33; do ./bin/ltx25 t2v -p "…" -d 3 --preset draft --seed $s -o sweep_$s.mp4; done

# what have I made, with which settings?
./bin/ltx25 gallery
```

Output goes to `renders/<timestamp>_<prompt-slug>_<WxH>_<frames>f.mp4`, plus:

| file | contents |
|---|---|
| `<name>.json` | full spec (prompt, seed, sizes, weights), prompt id, GPU seconds, ffprobe results |
| `<name>.strip.jpg` | 4-frame contact sheet, for a one-glance reality check |
| ComfyUI's own copy | `…/ComfyUI/output/ltx25/<timestamp>_<mode>_s<seed>_NNNNN_.mp4` |

---

## Speech in the video — audio as a source

Want a person in frame saying **exact words** in an **original voice**? Do not let
the model invent the speech: give it the audio and make the picture fit.

```
text ─► TTS in your voice ─► audio tokens FROZEN ─► LTX-2.5 video ─► mp4
           (Chatterbox)         (noise mask = 0)      (lips follow)   └─ the ORIGINAL
                                                                    waveform is muxed in
```

```bash
# 1. audio you already have
./bin/ltx25 a2v -a take.wav -i portrait.jpg -p "head-and-shoulders portrait speaking to \
camera, natural lip movement, subtle nodding, soft key light" -o speak.mp4

# 2. or let the local TTS server speak it in a cloned voice
./bin/ltx25 voices                      # reference voices the server can clone from
./bin/ltx25 a2v --say "Guten Tag, schon dass du da bist." --voice user_mixed.wav \
    --language de -i portrait.jpg -p "portrait speaking to camera, natural lips" -o de.mp4

# trim the source: skip 2 s, use 6 s (the clip length follows the audio)
./bin/ltx25 a2v -a interview.wav --audio-start 2 --audio-duration 6 -i face.jpg -p "…"

# no image is fine - the audio alone drives the scene
./bin/ltx25 a2v -a song.mp3 -p "rain on a neon street, reflections ripple, slow push-in"
```

In the browser this is the **Voice** tab: type the sentence (or drop a file), pick
the voice, press **▶ Hear this voice** to listen before spending GPU time, and the
chosen picture and audio stay visible at the top of the panel — the voice as a
playable player — until you remove them. Render then reuses the take you heard.

| flag | meaning |
|---|---|
| `-a`, `--audio-file` | wav/mp3/ogg driving the video (exclusive with `--say`) |
| `--say "text"` | synthesize the speech first via the local TTS server (also the **Voice** tab in the browser app) |
| `--voice FILE` | reference-audio filename to clone (see `ltx25 voices`) |
| `--language de` | passed to the TTS server |
| `--tts-url` | TTS address (default `http://127.0.0.1:8000`, env `LTX25_TTS_URL`) |
| `--audio-start` / `--audio-duration` | trim the source; sets the clip length |
| `-i`, `--image` | optional first frame (the face that speaks) |

### How it works — and what is guaranteed

Follows Lightricks' official **`LTX-2.5_A2V_Two_Stage_Distilled`** workflow,
rebuilt from comfy-core nodes: the audio is encoded with the audio VAE and those
tokens get a **zero noise mask**, so they are never noised in either stage —
diffusion runs on the video tokens only, against frozen audio. Stage 2 re-feeds
the **original** frozen tokens (not stage 1's output), and the container gets the
**original trimmed waveform**, never a VAE reconstruction.

So the words and the voice cannot drift: they *are* the input. Measured here
(Gianna.wav, 9.7 s public sample voice, and a synthetic portrait — no real person
was put in anyone's mouth):

| check | result |
|---|---|
| audio preserved | mean level −17.1 dB (input −17.0 dB); 9.708 s vs 9.729 s input |
| words intact (ASR of the mp4 track, faster-whisper) | *“This voice was synthesized on my own machine and the model is moving my mouth to match every word.”* — 18/19 words; only the leading “hello” lost to the `8n+1` frame rounding |
| mouth really moves | mouth-region motion **8.75 vs 6.67** for the same seed/prompt driven by **silence** (+31 %), while collar motion stayed equal (10.33 vs 10.17) — the gain is mouth-specific, not camera drift |
| visemes | a 6 fps mouth montage shows closed → parted → teeth → rounded shapes across consecutive frames |

**Not proven: frame-accurate sync.** Motion-energy vs loudness correlated poorly
(r ≈ 0.05, no better than control boxes), which says more about that crude metric
than about the model — judge the eye test yourself, and prefer `--preset standard`
(0.3 MP `draft` softens mouths). The A2V template also lists decode tile recipes
(`512/64/128/32`, `768/192/128/32`, …) worth trying for sharper faces.

Ethics, concretely: a cloned voice + a real person's face is a deepfake waiting to
happen. Use your own voice and your own or synthetic faces, get consent for
anything else, and label synthetic video when anyone else sees it.

### Other audio routes

| want | route | status here |
|---|---|---|
| speech in *your* voice, exact words | TTS (Chatterbox clone) → `a2v` | **works — implemented above** |
| a *generated* voice matching a person | comfy-core `LTXVReferenceAudio` (~5 s reference, identity-guidance) on a normal i2v | node present; the words then come from the model, so not for exact scripts |
| dub an **existing video** to new audio | Lightricks **IC-LoRA Dub-It** (`LTX-2.3-22b-IC-LoRA-DubIt`; file already in `~/Downloads`) per `LTX-2.3_ICLoRA_DubIt_Two_Stage_Distilled.json` | needs the `ComfyUI-LTXVideo` custom pack (`LTXAddVideoICLoRAGuide`, `LTXVSetAudioRefTokens`, `LTXICLoRALoaderModelOnly`), not installed in the running ComfyUI — not wired up yet |
| audio-only generation (T2A) | `LTX-2.5_T2A_Single_Stage_Distilled` + `LTXVAudioOnlyModel` | custom-pack territory |

### TTS server on this machine

`--say` talks to Chatterbox on `http://127.0.0.1:8000`, starting it through
`~/.hermes/scripts/start_chatterbox.sh` if it is down (override with
`LTX25_TTS_START`). The lessons baked into `ltx25/tts.py`: health is `GET /`
(there is **no** `/health`); text over ~700 characters is split at sentence
boundaries and stitched with ffmpeg; a near-empty response means the model lost
RAM, so it retries once after `POST /restart_server`. That server binds
`0.0.0.0:8000` with no auth, so it is reachable from your LAN — consider
firewalling it.

---

## Memory, and why renders stall

LTX-2.5 int8 pages in roughly **37 GiB** (20 GiB transformer + 14 GiB encoder +
VAEs/upscaler). Two situations look identical in `free`, and only one is safe:

| engine state | free RAM that is fine |
|---|---|
| already holds this render's weights | a few GiB |
| just started, or evicted them | needs the full ~37 GiB, otherwise the loader thrashes swap: GPU sits at **0 %** and the job never finishes |

That second case happened while writing this: ComfyUI with
`--disable-smart-memory` was holding ~89 GiB, a render arrived, and it stalled
until the client's 5400 s timeout. The guard (`--min-free-gib`, default 16) now
asks the engine how much it has resident and demands ~1.2× the weight budget when
it holds nothing; if that is not met it first tries `POST /free` to release the
cache, then refuses with concrete options (close other GPU users, `--preset
draft`, `--no-refine`, or `--min-free-gib 0` to accept the risk).

---

## CLI reference

```
ltx25 <command> [options]        (or ./bin/ltx25, or `pip install -e .` → ltx25)
```

| command | purpose |
|---|---|
| `t2v` | text → video |
| `i2v` | photo → video (`-i/--image` required) |
| `flf2v` | first + last frame → video (`-i`, `--last-frame`) |
| `a2v` | **audio → video**: the track drives the picture and is muxed in unchanged (`-a` file or `--say` text, optional `-i` face) |
| `voices` | list reference voices the local TTS server can clone |
| `preview` | print the graph digest and full API JSON; no GPU, no engine needed |
| `doctor` | GPU/ROCm facts, engine status, weight inventory, paths |
| `models` | every LTX-2.5 file on disk vs the HF repo's list; `--json` |
| `serve` | engine lifecycle: default start, `--stop`, `--status`, `--foreground`, `--log`, `--comfy-arg=FLAG`, `serve -- <flags>`, `--wait` |
| `gui` | browser front end; `--port`, `--no-open`, `--lan`, `--bind`, `--token`, `--no-token` |
| `serve --lan` | expose ComfyUI itself on `0.0.0.0` (needs `--yes`; normally unneeded) |
| `gallery` | recent clips with resolution, seed, GPU seconds; `--dir`, `--limit` |
| `clean` | remove old uploads/voice previews the app left behind; `--keep`, `--older-days`, `--dry-run`, `--no-logs` |
| `log` | tail the engine log; `-n/--lines`, `--file` |
| `cancel` | interrupt the running job; `--clear-pending` drops queued ones |
| `version` | version and resolved paths |

### Render options (shared by `t2v`, `i2v`, `flf2v`, `preview`)

| flag | default | meaning |
|---|---|---|
| `-p`, `--prompt` / `-f`, `--prompt-file` | — | the shot description (`-f -` reads stdin) |
| `-i`, `--image` / `--last-frame` | — | conditioning images for `i2v` / `flf2v` (must exist, else exit 2) |
| `-d`, `--seconds` | 5 | clip length; rounded to the nearest `8n+1` frames |
| `--preset` | `standard` | `draft` · `standard` · `quality` |
| `--megapixels` / `--aspect` | preset / `16:9` | size target (mutually exclusive with `--size`) |
| `--size WxH` | — | explicit size; multiples of 32, or **64** in two-stage mode (snapped, with a note) |
| `--fps` | 24 | 24/25/30/50 |
| `--seed` | 42 | same seed + same settings ⇒ same clip |
| `--negative` | `pc game, console game, …` | negative prompt |
| `--cfg`, `--audio-cfg` | 1.0 / 1.0 | the distilled checkpoint is trained at CFG 1 |
| `--sampler` | `euler_ancestral` | any ComfyUI sampler name |
| `--refine-steps` | 3 (1 on draft) | stage-2 steps |
| `--no-refine` | — | single pass, no x2 latent upscaler |
| `--no-audio` | — | silent, skips the audio latents (a bit faster) |
| `--strength` | 0.7 | first-frame conditioning, stage 1 (official) |
| `--end-strength` | 1.0 | stage-2 re-anchor (official) |
| `--img-compression` | 18 | `LTXVPreprocess` amount 0–100 (official 18) |
| `--decode tiled\|exact` | `tiled` | tiled decode keeps memory bounded |
| `--tile-size` | 512 | VAE decode tile |
| `--unet`, `--clip`, `--video-vae`, `--audio-vae`, `--upscaler` | auto-picked | any file name in the model dirs (see `models`) |
| `-o`, `--out` | `renders/…` | output path |
| `--min-free-gib` | 16 | refuse to start with less free RAM (0 disables) |
| `--timeout` | 5400 | give up after N seconds |
| `--dry-run` | — | build the graph, touch no GPU |
| `--json` | — | machine-readable `RESULT {…}` line |
| `--quiet` | — | errors and final summary only |
| `--no-strip` | — | skip the contact sheet |
| `--host` | `http://127.0.0.1:8188` | engine URL |
| `--start` / `--no-start` | start allowed | auto-launch the engine or refuse |

### Exit codes

| code | meaning |
|---|---|
| 0 | rendered and passed the gate |
| 1 | environment or request error (engine down, weights missing, graph rejected) |
| 2 | bad input (empty prompt, size/length not renderable, image file not found) |
| 3 | finished but failed the gate (wrong length, missing audio, unreadable file) |

---

## Browser app

`./bin/ltx25 gui` — a single page, no build step, no CDN, nothing leaves the machine:

* **mode tabs** Text / Photo / First+Last / **Voice** (`/?mode=a2v` deep-links),
  with drag-and-drop upload and a preview of what was accepted
* **Voice tab** speaks a sentence for you: type the words and pick a clone voice
  (list loaded from the TTS server, with a *start it* link when it is down), or
  drop your own recording with skip/use fields — the duration slider greyes out
  because **the audio sets the clip length**, and the optional start frame is the
  face that speaks
* **Selected inputs are always visible**: a strip under the tabs shows the start
  frame and last frame as thumbnails and the voice as a **playable audio player**
  labelled `9.73 s · your file` or `4.48 s · synthesised`, each removable with ✕
  (clearing the picture also resets the aspect used for sizing)
* **● Record from mic** captures your voice right in the browser (MediaRecorder →
  webm/opus, live timer, auto-stop at 20 s) and it lands in the same strip as a
  `mic take` — no transcoding anywhere, ComfyUI reads the uploaded bytes as they are
* **keeping a recording**: the voice chip carries **💾 save on this machine** (copies
  into `recordings/`, which `ltx25 clean` never touches) and **⤓ download** to the
  device you are on. A mic take is saved automatically and the button turns into a
  green **✓** with the folder in its tooltip; saving the same take twice creates a
  second copy instead of overwriting. Uploaded filenames are preserved, so a take
  stays recognisable (`20261201-152438-voice-take.wav`)
* **the mic needs a trusted origin**: browsers only expose `getUserMedia` on
  `localhost`/`https`, so on `http://192.168.178.30:8899` the record button is
  **disabled with the reason shown**, not a mystery failure — open
  `http://127.0.0.1:8899` on the machine itself, tunnel it
  (`ssh -L 8899:127.0.0.1:8899 <box>` then open localhost), or serve over https.
  Voice picker and file drop still work from any device
* **▶ Hear this voice** synthesises the typed sentence and puts it in that strip,
  so you can listen before any GPU time is spent — and Render then **reuses that
  exact audio** instead of synthesising again (editing the text, voice or language
  drops the preview, so a stale take can never be rendered)
* the **gallery** shows, for every past clip that still has its sources on disk,
  the start-frame thumbnail and a player for its voice track
* **prompt**, duration slider (1–20 s), preset, aspect, fps, seed (+ dice),
  a live *quality check* showing exactly what will be rendered
  (`1280×704 · 121f · 5.00s · stage1 640×352`)
* **synchronised audio** and **two-stage refine** switches; **Advanced** holds the
  negative prompt, conditioning strength, refine steps and decode mode
* **live progress** from the engine's websocket (`step 4/8`, stage transitions) with
  elapsed time, an engine log panel, and a **Cancel GPU job** button
* **status pills** — engine version, RAM, disk, weight inventory — refreshed continuously
* **player + gallery** of recent clips with their contact sheets and settings

The front end proxies every engine call, so the browser never talks to ComfyUI
directly and no CORS/token setup is involved. Its own JSON API — `GET /api/status`,
`/api/jobs[/<id>?full=1]`, `/api/gallery`, `/api/voices`, `/api/tts`, `/media?path=`
and `POST /api/render|/api/upload|/api/say|/api/cancel|/api/engine|/api/tts` — is what
`tests/test_webapi.py` drives against a live server on an ephemeral port.

---

## Python API

```python
from ltx25 import specs, render

spec = specs.build("standard", seconds=5, megapixels=0.6,
                   prompt="waves roll under a grey sky, gulls circle, spray hisses")
spec.audio = True
result = render.render(spec, progress=print)          # starts the engine if needed
# `ltx25.render` is deliberately the *module*; the same function is also
# reachable as ltx25.render_video(...) — pinned by tests/test_api.py

print(result.path, result.ok)
print(result.probe.describe())   # 1024x576 121f 24fps 5.04s v=h264 a=aac 2.1 MiB
print(result.meta["gpu_seconds"], result.meta["comfy_output"])
```

Other entry points, all importable:

| module | use |
|---|---|
| `specs` | `build()`, `normalize_frames()`, `resolution_for()`, `stage2_sigmas()`, `PRESETS`, `RenderSpec.validate()` |
| `graph` | `build(spec)`, `summary()`, `check_types(graph, object_info)` |
| `comfy` | `Comfy(url)`: `.submit()`, `.wait()`, `.upload_image()`, `.queue_state()`, `.interrupt()`, `.model_names()` |
| `engine` | `start()`, `stop()`, `status()`, `ensure()`, `pids_on_port()`, `read_log()` |
| `modelzoo` | `inventory()`, `resolve_names()`, `missing_required()`, `download_command()`, `report()` |
| `verify` | `ffprobe()`, `contact_sheet()` |
| `tts` | `synthesize(text, voice=…)`, `voices()`, `up()`, `start()`, `split_for_tts()` |

---

## How it works

### The pipeline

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
`LTXVAddGuide` at `frame_idx 0` and `-1` chained, then `LTXVCropGuides` before
decode (the guide frames are conditioning, not output — their LATENT is slot 2).

`a2v` keeps this shape but swaps the audio side: instead of an empty audio latent
and an audio-VAE decode, the input file is encoded and **frozen** with a zero
noise mask (re-fed unchanged into stage 2), plain `CFGGuider` replaces the dual
guidance, and `CreateVideo` receives the original waveform. See
[Speech in the video](#speech-in-the-video--audio-as-a-source).

### Where the design comes from

* **Model card** — <https://huggingface.co/Lightricks/LTX-2.5> (gated; fetch it
  with an authenticated `hf` token). Source of the hard constraints, the
  distilled 8-step/CFG-1 recipe, the two-stage structure and the file manifest
  encoded in `ltx25/modelzoo.py`.
* **ComfyUI's official LTX-2.5 templates** — `video_ltx2_5_{t2v,i2v,flf2v}.json`
  in the `comfyui_workflow_templates_json` package. Their subgraphs are the
  reference topology: sigma strings, `euler_ancestral`, DualCFG (1, 1),
  `img_compression` 18, i2v strengths 0.7 → 1.0, tiled decode 512/64/64/16.

### Decisions worth knowing

* **Why ComfyUI rather than `ltx-pipelines`** (the Python route in the model
  card): on this ROCm/gfx1151 machine the pip route sets up fine and then
  segfaults during generation, and Lightricks state AMD/ROCm is not planned.
  Driving the *same* weights through ComfyUI's native LTXV nodes works, so this
  app is a ComfyUI driver.
* **Why not the `LtxApi25*` blueprint node** used by ComfyUI's `api_ltx2_5_*.json`
  templates: it is a subgraph wrapper, and `POST /prompt` on it dies with
  `Ltx25ImageToVideoNode.execute() missing 1 required positional argument: 'model'`.
  The graph is therefore expanded and rebuilt per request.
* **Why int8 files by default** (`*-comfy-int8-convrot`): bf16 is 39 GiB (DiT) +
  25 GiB (encoder), which on 128 GiB unified memory leaves too little for a
  720p decode. `--unet` / `--clip` switch to bf16 if you want it.
* **Why sizes snap to a 64 px grid** in two-stage mode: stage 1 samples at half
  size and the upscaler doubles it, so only multiples of 64 come out at the size
  that gets reported. The template's 32-px sizes (e.g. `1280x736`) actually
  render 704 high — this app refuses to lie about output size.
* **Edges are type-checked locally** (`graph.check_types`) against the engine's
  `/object_info` before submission, so a wrong slot index becomes a readable
  error instead of an opaque HTTP 400.
* **Every render is gated, not trusted**: `ffprobe` verifies container,
  resolution, frame count, duration and the audio stream, and a 4-frame contact
  sheet is written next to the clip — a zero exit code does not prove the
  requested action is in the video.
* **`--min-free-gib 16`** is calibrated on a *warm* engine: with int8 weights
  resident the machine sits around 26–32 GiB available and renders fine, so a
  larger guard would block good work. It exists to stop a render when something
  else has already eaten the box.

### Model constraints enforced in `ltx25/specs.py`

| rule | source | how it is applied |
|---|---|---|
| `frames % 8 == 1` | model card | durations become the nearest `8n+1` frames; `preview` shows the result |
| width/height `% 32` | model card | validated; `--size` is snapped with a printed note |
| width/height `% 64` in two-stage | consequence of the x2 upscaler | validated, so reported size == real size |
| distilled: 8 steps, CFG 1 | model card | fixed stage-1 sigma schedule, `cfg = audio_cfg = 1.0` |

---

## Presets & measured speed

| preset | target | stage 1 → stage 2 | refine steps | decode |
|---|---|---|---|---|
| `draft` | ~0.3 MP (e.g. 704×384) | 352×192 → 704×384 | 1 | tiled 512, temporal 32 |
| `standard` | ~0.9 MP (1280×704) | 640×352 → 1280×704 | 3 | tiled 512, temporal 64 |
| `quality` | ~1.5 MP (1600×896) | 800×448 → 1600×896 | 3 | tiled 512, temporal 32 |

Measured on this machine — Ryzen AI Max / Radeon 8060S (`gfx1151`), 128 GiB
unified, ROCm 7.2.4, ComfyUI 0.46.0, int8 weights, audio on:

| render | output | GPU time |
|---|---|---|
| `a2v -d…` 9.7 s speech + portrait, draft | 704×384 · 233f | 302 s |
| `a2v` 3 s, no image, draft (cold engine) | 704×384 · 73f | 94 s |
| `a2v --say` 6.7 s (TTS + render, warm) | 704×384 · 161f | 115 s (TTS ~19 s of it) |
| **first render after `serve`** (weights load) | 704×384 · 49f | **77 s** |
| `t2v -d 2 --preset draft`, fresh seed | 704×384 · 49f | 39 s |
| `t2v -d 1 --no-audio --no-refine` | 704×384 · 25f, no audio stream | 30 s |
| identical repeat (ComfyUI caches everything) | 704×384 · 49f | 1.6 s |
| `i2v -d 3 --preset draft` | 448×640 · 73f | 82 s |
| `flf2v -d 3 --preset draft` | 416×640 · 73f | 64 s |
| `flf2v -d 4 --preset standard` (one full-res pass) | 768×1152 · 97f | 220 s (~19 s/step) |
| render submitted from the browser app | 704×384 · 49f | 39 s |

Rough model: ~1 s per stage-1 step at 0.3 MP, ~19 s per step for a
full-resolution pass near 0.9 MP; `standard` at 5 s of 16:9 video lands in the
low single-digit minutes. Add 40–70 s once per engine start for weight loading.

---

## Weights

`ltx25 models` compares what is on disk against the official file list and
prints the download command for anything absent. Files go into the ComfyUI tree
(`models/<folder>/`), mirroring the HF repo layout:

| component | file | size |
|---|---|---|
| transformer (default here) | `diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors` | 21 GB |
| transformer bf16 | `diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors` | 40 GB |
| text encoder (default) | `text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors` | 15 GB |
| text encoder bf16 | `text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors` | 25 GB |
| video VAE | `vae/ltx-2.5-video-vae-bf16.safetensors` | 1.4 GB |
| audio VAE | `vae/ltx-2.5-audio-vae-bf16.safetensors` | 0.3 GB |
| x2 latent upscaler (two-stage) | `latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors` | 1 GB |
| duration head (optional) | `model_patches/ltx-2.5-duration-head-bf16.safetensors` | 3.8 MB |

The repository is **gated**: accept the LTX-2.x terms on the model page, then

```bash
hf auth login
hf download Lightricks/LTX-2.5 \
  diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors \
  text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors \
  vae/ltx-2.5-video-vae-bf16.safetensors \
  vae/ltx-2.5-audio-vae-bf16.safetensors \
  latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors \
  --local-dir <COMFY_HOME>/ComfyUI/models
```

`*-comfy-int8-convrot` files are **ComfyUI-only** per the model card — which is
exactly what this app is. Discovery order for existing files: ComfyUI's `models/`
tree, `~/Documents/development/ltx2-models`, `~/Downloads`, then the
Hugging Face hub cache.

---

## Environment variables

| variable | effect |
|---|---|
| `LTX25_PYTHON` | interpreter for the launcher (needs Python ≥ 3.10) |
| `LTX25_COMFY_HOME` (or `COMFY_HOME`) | the ComfyUI checkout **or** the directory above it; a bad value is reported, not ignored |
| `LTX25_COMFY_PYTHON` | interpreter used to run the **engine** (its venv has the model runtime) |
| `LTX25_HOST` | engine URL (default `http://127.0.0.1:8188`) |
| `LTX25_GUI_PORT` | front-end port (default 8899) |
| `LTX25_GUI_BIND` | bind address; `0.0.0.0` opens the local network (same as `--lan`) |
| `LTX25_GUI_TOKEN` | token required from non-loopback clients (`--token` beats it) |
| `LTX25_OUTPUT_DIR` | where clips land (default `<repo>/renders`) |
| `LTX25_RECORDINGS_DIR` | where kept voice takes go (default `<repo>/recordings`) |
| `LTX25_CONNECT_TIMEOUT` | engine liveness timeout (default 4 s) |
| `LTX25_TTS_URL` | TTS server for `--say` (default `http://127.0.0.1:8000`) |
| `LTX25_TTS_START` | script used to start that server (default `~/.hermes/scripts/start_chatterbox.sh`) |
| `HSA_ENABLE_SDMA`, `HSA_XNACK` | set by the app for the engine; see [servers](#1-start-the-gpu-engine) |

## Scratch space and cleanup

Dropped photos, mic takes and voice previews accumulate under `.ltx25/`:

| folder | holds |
|---|---|
| `recordings/` | **kept** voice takes (`💾`) — durable, never pruned |
| `.ltx25/uploads/` | images, audio files and mic recordings the browser sent |
| `.ltx25/tts/` | synthesised previews from **Hear this voice** / `--say` |
| `.ltx25/logs/` | engine logs written by `ltx25 serve` |

`ltx25 clean` prunes them: the newest **24** files per folder are always kept,
older ones go, engine logs are trimmed to the newest 10, and **anything a
finished render still points at is never deleted** (the gallery keeps showing its
thumbnails and players). The front end runs a quiet pass on startup; check first
with `ltx25 clean --dry-run`, tune with `--keep` / `--older-days`.

Verified on real data: an aggressive `--keep 2 --older-days 0` planned 7 removals
while explicitly sparing 9 files referenced by renders. Nothing outside those
roots is ever touched, symlinks are skipped, and a corrupt sidecar cannot make it
over-delete.

State that the app writes: `renders/` (clips + sidecars) and the `.ltx25/` scratch
tree above. All git-ignored.

---

## Troubleshooting

| symptom | cause and fix |
|---|---|
| `no engine answering on http://127.0.0.1:8188` | `./bin/ltx25 serve`; or allow auto-start (default) and it launches itself |
| `serve --status` says `up: false` but a ComfyUI window exists | different port — `./bin/ltx25 serve --host http://127.0.0.1:<port>` |
| `cannot listen on 127.0.0.1:8899` | something holds the port: `ss -ltnp \| grep 8899`, or drop `--port` |
| `these required LTX-2.5 files are not on disk` | run the printed `hf download` (repo is gated → `hf auth login` first), or point `LTX25_COMFY_HOME` at the right tree |
| `!! config: LTX25_COMFY_HOME=… ignored - no ComfyUI/main.py found there` | the path is wrong (typo, unmounted disk): `ltx25 doctor` shows which tree it fell back to; set the variable to the folder holding `main.py` or its parent |
| `install : … (MISSING)` in `doctor` | the resolved tree has no `ComfyUI/main.py` — fix `LTX25_COMFY_HOME` |
| `graph rejected … Invalid image file: x.jpg` | the file must be inside ComfyUI's `input/`; the app uploads it to `input/ltx25/` and references it with its subfolder — this error usually means a stale/renamed file |
| `width 1280 is not a multiple of 64 …` | two-stage doubles a half-size pass: use a 64-px size (`1280x704`), or `--no-refine` |
| `graph does not type-check against this engine` | ComfyUI is older than the graph expects: update to ≥ 0.46 and restart the engine |
| `this ComfyUI … lacks nodes this graph needs` | same: update ComfyUI |
| only renderable at tiny sizes | another GPU service holds RAM: `ltx25 doctor`, close it, or lower `--megapixels` |
| `only N GiB RAM available, refusing to start` | the guard is working; close GPU work, or `--min-free-gib 0` if you accept the risk |
| clip is silent | `--no-audio`, or the audio VAE is missing (`models`), or the gate flagged it (`finished but the gate did not pass`) |
| clip is shorter than requested | durations round to `8n+1` frames; `preview` shows the exact frame count and duration |
| `flf2v` barely moves | measured here: a 12 % crop shift produced a *gentle* drift and slight mutation of small objects. Keep the frame pair close, use `--preset standard`, expect interpolation rather than a choreographed camera move |
| face/detail soft in `draft` | expected: draft is 0.3 MP with one refine step. Re-render `--preset standard` with the same seed |
| render hangs with **no** `step x/y` lines, GPU at 0 % | memory starvation: the loader is thrashing swap. `free -g`, close other GPU users, `./bin/ltx25 serve --stop && ./bin/ltx25 serve`; the `--min-free-gib` guard is meant to refuse before this (see [Memory](#memory-and-why-renders-stall)) |
| engine died mid-render | `./bin/ltx25 doctor --engine-log` or `./bin/ltx25 log -n 100`, then `./bin/ltx25 serve` |
| another device gets **401 / "token required"** | paste the token printed by `ltx25 gui --lan`; lost it? restart the front end or start it with `--token <yours>` — loopback always works without one |
| phone connects but thumbnails or sound are missing | the cookie was blocked (private browsing); reopen the `?token=…` URL in a normal tab |
| `serve --lan` refuses to start | it demands `--yes`: ComfyUI has no auth, so that opens queue, interrupt and file reads to the whole LAN |
| **● Record from mic is greyed out** | expected on a plain `http://<lan-ip>` address: browsers only give a microphone to `localhost`/`https`. Use `http://127.0.0.1:8899` on the machine, `ssh -L 8899:127.0.0.1:8899 <box>`, or https; meanwhile the voice picker and file drop work |
| recorded but want the file | **✓ / 💾** on the voice chip copies it to `recordings/`; **⤓** downloads it to the device you are on |
| mic button does nothing / says unavailable | browsers block `getUserMedia` off `localhost`/`https` — open `http://localhost:8899` through `ssh -L 8899:127.0.0.1:8899 <this-box>`, and check the OS microphone permission for the browser |
| `--say` produced almost nothing | the TTS model lost RAM to a warm ComfyUI: `curl -X POST http://127.0.0.1:8000/restart_server`, free RAM, retry (the app already retries once) |
| `a2v` clip is 1 frame shorter than the audio | intentional: length rounds to `8n+1` frames, and the tail of the waveform is cut, not the head — trim with `--audio-start` if the first syllable matters |
| want to stop the current job | `./bin/ltx25 cancel` (or the button in the app); `--clear-pending` for the queue |
| first step takes minutes | normal for the first job after a start: the transformer is being paged in from NVMe |

Reading a failure: engine-side detail is in the log —
`./bin/ltx25 log -n 80` shows the ComfyUI traceback, and the CLI prints the
engine's own validation message verbatim.

---

## Development

```bash
python3 -m unittest discover -s tests        # 140 tests, no third-party deps
./bin/ltx25 preview -p "…" --dry-run         # graph digest + JSON to stdout
pip install -e .                             # optional: `ltx25` on PATH (verified)
```

```
bin/ltx25                launcher (sets PYTHONPATH, execs python -m ltx25)
ltx25/cli.py             command line and argument surface
ltx25/config.py          paths, engine address, ROCm env, hardware probing
ltx25/specs.py           model-card constraints, presets, sigma schedules, RenderSpec
ltx25/graph.py           official topology → ComfyUI API format + /object_info type check
ltx25/comfy.py           HTTP client, step progress via a stdlib websocket, uploads
ltx25/engine.py          engine lifecycle (start/stop/status), ROCm env, listener PIDs
ltx25/render.py          orchestration: preflight → upload → submit → wait → fetch → gate
ltx25/verify.py          ffprobe gate + contact sheet
ltx25/tts.py             text -> speech on the local Chatterbox server (--say)
ltx25/cleanup.py         safe pruning of .ltx25 scratch files (keeps referenced ones)
ltx25/modelzoo.py        HF manifest, local inventory, download command
ltx25/imageutil.py       PNG/JPEG/WebP/BMP size probing without Pillow
ltx25/webapp.py          browser front end (stdlib http.server, job threads)
ltx25/static/index.html  the page itself
tests/                   specs, graph topology, public API surface, image parsing, multipart
```

Conventions: stdlib only (adding a dependency needs a good reason); every node
name and slot in `graph.py` must come from ComfyUI's own templates or
`/object_info`, never from memory; user-visible failures name the file, port or
setting that caused them.

---

## Limitations, license, responsible use

* The **app** is MIT (`LICENSE`). The **weights** are Lightricks'
  **LTX-2.x Community License Agreement** — check it before publishing
  commercial work, and note it differs from an Apache-style grant.
* `flf2v` is the weakest path in practice (see the troubleshooting row);
  `t2v`/`i2v` two-stage is the recommended route.

* The `ltx-pipelines` and Diffusers paths in the model card are not used here
  and do not work on this GPU stack; only the ComfyUI-native route is supported.
* Neither server has accounts. Both bind to loopback unless you pass `--lan`, in
  which case the front end requires a shared token (`--no-token --yes` opts out of
  that knowingly). The engine has no token of its own — keep it on loopback.
* LTX-2.5 is a generative model: it produces plausible but fictional video
  **and audio**. Label synthetic media, do not present it as documentary
  footage, and do not use it to misrepresent real people or events.
