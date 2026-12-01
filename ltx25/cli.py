"""`ltx25` command line - the native app's front end.

Subcommands
  t2v      text -> video            `ltx25 t2v -p "a fox in snow" -d 5 -o fox.mp4`
  i2v      photo -> video           `ltx25 i2v -i photo.jpg -p "…" -d 5`
  flf2v    first + last frame       `ltx25 flf2v -i a.jpg --last-frame b.jpg -p "…"`
  preview  print the graph, no GPU
  doctor   hardware / weights / engine check
  models   inventory against the HF file list
  serve    start / stop / show the GPU engine
  gui      local browser front end
  gallery  list finished clips with their settings
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from . import config, engine as eng, graph as graphmod, modelzoo, specs
from .comfy import Comfy, ComfyError

import shutil  # noqa: E402  (kept next to the ffmpeg probe it feeds)
from .render import RenderError, apply_image_sizing, render, snap_to_grid

BANNER = "ltx25 - LTX-2.5 video on the local GPU"


def _shared(p: argparse.ArgumentParser) -> None:
    p.add_argument("--host", default=config.DEFAULT_HOST,
                   help=f"engine URL (default {config.DEFAULT_HOST})")


def _start_flag(p: argparse.ArgumentParser) -> None:
    """Only render commands launch the engine; the rest just talk to it."""
    p.add_argument("--start", action="store_true", default=None,
                   help="start the engine first if it is not running (this is the default)")
    p.add_argument("--no-start", action="store_false", dest="start",
                   help="fail instead of starting the engine")


def _render_args(p: argparse.ArgumentParser) -> None:
    _shared(p)
    _start_flag(p)
    src = p.add_mutually_exclusive_group()
    src.add_argument("-p", "--prompt", help="the shot description")
    src.add_argument("-f", "--prompt-file", help="read the prompt from a file (or - for stdin)")
    p.add_argument("-d", "--seconds", type=float, default=None,
                   help="clip length in seconds (default 5; for a2v the audio length wins)")
    p.add_argument("--fps", type=int, default=None, help="frames per second (preset default 24)")
    p.add_argument("--preset", choices=list(specs.PRESETS), default="standard",
                   help="quality preset (default standard)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--size", help="explicit WxH, e.g. 1280x704 - multiples of 32, or of 64 "
                                  "in two-stage mode (snapped if needed)")
    g.add_argument("--megapixels", type=float, default=None,
                   help="target pixel count, e.g. 0.3 / 0.9 / 1.5")
    p.add_argument("--aspect", default=None, help="aspect for --megapixels (16:9, 9:16, 1:1, …)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--negative", default=specs.NEGATIVE_DEFAULT)
    p.add_argument("--cfg", dest="cfg", type=float, default=1.0,
                   help="video CFG (the distilled checkpoint is trained for 1.0)")
    p.add_argument("--audio-cfg", type=float, default=1.0)
    p.add_argument("--sampler", default="euler_ancestral")
    p.add_argument("--refine-steps", type=int, default=None,
                   help="stage-2 steps (official 3; 1 for a fast pass)")
    g2 = p.add_mutually_exclusive_group()
    g2.add_argument("--refine", dest="refine", action="store_true", default=None,
                    help="two-stage: x2 latent upscaler + refine pass (default on)")
    g2.add_argument("--no-refine", dest="refine", action="store_false",
                    help="single pass at full size (no upscaler, no stage 2)")
    p.add_argument("--audio", dest="audio", action="store_true", default=None,
                   help="generate synchronised audio (default on)")
    p.add_argument("--no-audio", dest="audio", action="store_false",
                   help="silent: skips the audio latents, a little faster")
    p.add_argument("--strength", type=float, default=None,
                   help="first-frame conditioning strength (official 0.7)")
    p.add_argument("--end-strength", type=float, default=None,
                   help="stage-2 re-anchor strength (official 1.0)")
    p.add_argument("--img-compression", type=int, default=None,
                   help="LTXVPreprocess amount 0-100 (official 18)")
    p.add_argument("--decode", choices=["tiled", "exact"], default="tiled")
    p.add_argument("--tile-size", type=int, default=None, help="VAE decode tile (default 512)")
    p.add_argument("--unet", default=None, help="diffusion_models/ file name")
    p.add_argument("--clip", default=None, help="text_encoders/ file name")
    p.add_argument("--video-vae", default=None)
    p.add_argument("--audio-vae", default=None)
    p.add_argument("--upscaler", default=None, help="latent_upscale_models/ file name")
    p.add_argument("-o", "--out", help="output mp4 path")
    p.add_argument("--min-free-gib", type=float, default=16.0,
                   help="refuse to start below this much free RAM; the engine's own "
                        "resident weights are not counted (0 disables)")
    p.add_argument("--timeout", type=float, default=5400.0)
    p.add_argument("--dry-run", action="store_true", help="print the graph, touch no GPU")
    p.add_argument("--json", action="store_true", help="machine-readable result line at the end")
    p.add_argument("--quiet", action="store_true", help="only errors and the final line")
    p.add_argument("--no-strip", action="store_true", help="skip the contact-sheet frame grab")


def spec_from_args(a: argparse.Namespace, mode: str, image: str | None = None,
                   last_frame: str | None = None,
                   audio_file: str | None = None) -> specs.RenderSpec:
    prompt = a.prompt or ""
    if a.prompt_file:
        prompt = (sys.stdin.read() if a.prompt_file == "-"
                  else Path(a.prompt_file).expanduser().read_text())
    prompt = prompt.strip()

    over: dict[str, Any] = {}
    if a.size:
        w, h = specs.parse_size(a.size)
        over.update(width=w, height=h)
        over.setdefault("aspect", None)
    if a.megapixels:
        over["megapixels"] = a.megapixels
    if a.aspect:
        over["aspect"] = a.aspect
    if a.fps:
        over["fps"] = a.fps
    if a.refine_steps:
        over["refine_steps"] = a.refine_steps
    if a.tile_size:
        over["tile_size"] = a.tile_size
    if a.img_compression is not None:
        over["img_compression"] = a.img_compression

    s = specs.build(a.preset, **over)
    s.mode = mode
    s.prompt = prompt
    s.negative = a.negative
    s.seconds = 5.0 if a.seconds is None else a.seconds
    s.specified_seconds = a.seconds is not None
    s.seed = a.seed
    s.cfg = a.cfg
    s.audio_cfg = a.audio_cfg
    s.sampler = a.sampler
    s.decode = a.decode
    if a.refine is not None:
        s.refine = a.refine
    if a.audio is not None:
        s.audio = a.audio
    if a.strength is not None:
        s.strength = a.strength
    if a.end_strength is not None:
        s.end_strength = a.end_strength
    s.image = image
    s.last_frame = last_frame
    s.audio_source = audio_file
    if getattr(a, "audio_start", None) is not None:
        s.audio_start = a.audio_start
    if getattr(a, "audio_duration", None) is not None:
        s.audio_duration = a.audio_duration
    if mode == "a2v":
        # the clip length comes from the audio, not from -d, unless -d was given
        from .render import adopt_audio_length
        adopt_audio_length(s)
    for attr, val in (("unet", a.unet), ("clip", a.clip), ("video_vae", a.video_vae),
                      ("audio_vae", a.audio_vae), ("upscaler", a.upscaler)):
        if val:
            setattr(s, attr, val)
    for label, path in (("first frame", image), ("last frame", last_frame),
                        ("audio file", audio_file)):
        if path and not Path(path).expanduser().is_file():
            raise ValueError(f"{mode} {label} not found: {path}")
    if a.size:
        s.extra["size_explicit"] = True
        moved = snap_to_grid(s)
        if moved:
            print(f"note: {moved[0]}x{moved[1]} snapped to {s.width}x{s.height} "
                  f"({'two-stage needs multiples of 64' if s.refine and s.mode != 'flf2v' else 'multiples of 32'})")
    else:
        apply_image_sizing(s)
    return s


# ------------------------------------------------------------------------- commands


def cmd_render(a: argparse.Namespace, mode: str, image: str | None = None,
               last_frame: str | None = None, audio_file: str | None = None) -> int:
    _env_notes()
    try:
        s = spec_from_args(a, mode, image, last_frame, audio_file)
    except ValueError as e:
        print(f"!! {e}", file=sys.stderr)
        return 2
    # a bad spec is the user's edit, not an environment failure: distinct exit code
    problems = s.validate()
    if problems:
        print("!! " + "; ".join(problems), file=sys.stderr)
        return 2
    if a.dry_run:
        try:
            g = graphmod.build(s, s.image, s.last_frame)
        except Exception as e:  # validation problems are the point of a dry run
            print(f"!! {e}", file=sys.stderr)
            return 2
        print(graphmod.summary(g, s))
        if not a.quiet:
            print("\n--- API graph ---")
            print(json.dumps(g, indent=2))
        return 0

    t0 = time.time()
    out = Path(a.out).expanduser() if a.out else None

    def say(msg: str) -> None:
        if msg and not a.quiet:
            print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)

    try:
        res = render(s, host=a.host, auto_start=True if a.start is None else a.start,
                     out=out, progress=say, min_free_gib=a.min_free_gib,
                     timeout=a.timeout, make_strip=not a.no_strip, dry_run=False)
    except (RenderError, ComfyError) as e:
        print(f"!! {e}", file=sys.stderr)
        return 1
    print()
    print(res.summary())
    if a.json:
        print("RESULT " + json.dumps({**res.meta, "file": str(res.path), "ok": res.ok}))
    return 0 if res.ok else 3


def cmd_a2v(a: argparse.Namespace) -> int:
    """a2v with either a file you already have, or text spoken in a chosen voice."""
    if not a.audio_file and not a.say:
        print("!! a2v needs -a/--audio-file or --say \"text\"", file=sys.stderr)
        return 2
    if a.audio_file and a.say:
        print("!! choose one: -a/--audio-file (existing recording) or --say (synthesize)",
              file=sys.stderr)
        return 2
    audio = a.audio_file
    if a.say:
        from . import tts
        out = tts.tmp_dir_path()
        try:
            audio = str(tts.synthesize(a.say, out, voice=a.voice, url=a.tts_url or tts.DEFAULT_URL,
                                       language=a.language,
                                       on_status=(lambda m: print(m, flush=True) if not a.quiet else None)))
        except tts.TTSError as e:
            print(f"!! {e}", file=sys.stderr)
            return 1
        if not a.quiet:
            print(f"voice: {a.voice or 'server default'} -> {audio} "
                  f"({tts.duration(Path(audio)):.2f}s)", flush=True)
    return cmd_render(a, "a2v", a.image, None, audio)


def cmd_voices(a: argparse.Namespace) -> int:
    from . import tts
    url = a.url or tts.DEFAULT_URL
    if not tts.up(url):
        print(f"TTS server is not answering on {url}\n"
              f"  start it:  bash {tts.START_SCRIPT}", file=sys.stderr)
        return 1
    got = tts.voices(url)
    if not got:
        print(f"no reference voices reported by {url}")
        return 1
    print(f"reference voices on {url} ({len(got)}):")
    for v in got:
        print(f"  {v}")
    print('\nuse one with:  ltx25 a2v --say "…" --voice <file>')
    return 0


def cmd_preview(a: argparse.Namespace) -> int:
    try:
        s = spec_from_args(a, a.mode, getattr(a, "image", None), getattr(a, "last_frame", None))
    except ValueError as e:
        print(f"!! {e}", file=sys.stderr)
        return 2
    try:
        g = graphmod.build(s, s.image, s.last_frame)
    except graphmod.GraphError as e:
        print(f"!! {e}", file=sys.stderr)
        return 2
    print(graphmod.summary(g, s))
    print("\n--- API graph (POST /prompt body: {\"prompt\": <this>}) ---")
    print(json.dumps(g, indent=2))
    return 0


def _env_notes() -> None:
    """Warn about unusable environment settings before doing work with them."""
    for note in config.ENV_NOTES:
        print(f"!! config: {note}", file=sys.stderr)


def cmd_doctor(a: argparse.Namespace) -> int:
    hw = config.hardware()
    print(BANNER)
    print(f"\nhardware")
    print(f"  GPU        : {hw.gpu_name} {('(' + hw.gfx_version + ')') if hw.gfx_version else ''}")
    print(f"  RAM        : {hw.ram_available_gib:.0f} / {hw.ram_total_gib:.0f} GiB free")
    print(f"  VRAM       : {hw.vram_total_gib:.1f} GiB reported by rocm-smi")
    print(f"  disk free  : {hw.disk_free_gib:.0f} GiB at {config.comfy_dir()}")
    for n in hw.notes:
        print(f"  note       : {n}")
    print(f"\nengine")
    st = eng.status(a.host)
    if st["up"]:
        print(f"  {st['url']} is up (ComfyUI {st.get('version')}), pid {st.get('server_pid')}")
        if st.get("torch_vram_total_gib"):
            print(f"  torch device: {st.get('vram_total_gib')} GiB total, "
                  f"{st.get('torch_vram_total_gib')} GiB reserved")
    else:
        print(f"  {st['url']} is not answering -> start it with: ltx25 serve")
    print(f"  install    : {config.comfy_dir()} ({'found' if (config.comfy_dir() / 'main.py').exists() else 'MISSING'})")
    print(f"  server py  : {config.comfy_venv_python()}")
    print(f"  ROCm env   : {config.ROCM_ENV}")
    if a.host_engine_log:
        print("  last engine log lines:")
        for line in eng.read_log(n=12):
            print("    " + line)
    print(f"\nweights")
    print(modelzoo.report(url=a.host if st["up"] else None))
    print(f"\nmisc")
    for note in config.ENV_NOTES:
        print(f"  !! {note}")
    print(f"  outputs    : {config.output_dir()}")
    print(f"  logs       : {config.log_dir()}")
    print(f"  ffmpeg     : {'yes' if shutil.which('ffmpeg') else 'MISSING (contact sheets off)'}")
    print(f"\nnext: ltx25 i2v -i photo.jpg -p '…' -d 5   or   ltx25 gui")
    return 0


def cmd_models(a: argparse.Namespace) -> int:
    print(modelzoo.report(url=a.host if Comfy(a.host).alive() else None, as_json=a.json))
    return 0


def cmd_serve(a: argparse.Namespace) -> int:
    if a.stop:
        ok = eng.stop(a.host)
        print("engine stopped" if ok else "no engine process found on that port")
        return 0
    if a.status:
        print(json.dumps(eng.status(a.host), indent=2))
        return 0
    if a.foreground:
        print(f"starting ComfyUI in the foreground on {a.host}")
        print(f"  home {config.comfy_dir()}\n  env  {config.ROCM_ENV}")
        eng.start(a.host, foreground=True)
        return 0
    # `--comfy-arg=--highvram` and `serve -- --highvram` both work; a bare
    # `--comfy-arg --highvram` cannot, argparse would eat the value
    extra = list(a.comfy_arg or []) + list(a.comfy_extra or [])
    listen = "127.0.0.1"
    if getattr(a, "lan", False):
        if not a.yes:
            print("!! exposing the engine (ComfyUI) on 0.0.0.0 means anyone on your LAN can "
                  "queue jobs, interrupt renders and read files under the ComfyUI tree - "
                  "there is no authentication.\n"
                  "   the web app already proxies it, so phones and laptops do not need this.\n"
                  "   repeat with --yes to accept.", file=sys.stderr)
            return 2
        listen = "0.0.0.0"
        print("!! warning: engine open on 0.0.0.0 - unauthenticated queue and file access "
              "for the whole local network", file=sys.stderr)
    try:
        c = eng.start(a.host, wait=a.wait, extra_args=extra,
                      log_file=Path(a.log) if a.log else None, listen=listen)
    except Exception as e:
        print(f"!! {e}", file=sys.stderr)
        return 1
    st = eng.status(a.host)
    print(f"engine ready on {c.host} (ComfyUI {st.get('version')}), pid {st.get('server_pid')}")
    if a.log:
        print(f"log -> {a.log}")
    return 0


def cmd_clean(a: argparse.Namespace) -> int:
    from . import cleanup

    if a.dry_run:
        pl = cleanup.plan(keep=a.keep, older_days=a.older_days,
                          include_logs=not a.no_logs)
    else:
        pl = cleanup.prune(keep=a.keep, older_days=a.older_days,
                           include_logs=not a.no_logs)
    print(("dry run - " if a.dry_run else "") + pl.describe())
    for p in pl.remove:
        print(f"   remove {p.relative_to(config.tmp_dir())}")
    for p in pl.kept_referenced:
        print(f"   keep   {p.relative_to(config.tmp_dir())}  (a render points at it)")
    for root in cleanup.roots():
        left = len([p for p in root.iterdir() if p.is_file()]) if root.is_dir() else 0
        print(f"   {root}  -> {left} file(s) left")
    return 0


def cmd_gallery(a: argparse.Namespace) -> int:
    d = Path(a.dir).expanduser() if a.dir else config.output_dir()
    vids = sorted(list(d.glob("*.mp4")) + list(d.glob("**/*.mp4")), key=lambda p: p.stat().st_mtime)
    vids = list(dict.fromkeys(vids))[-a.limit:]
    if not vids:
        print(f"no clips in {d}")
        return 0
    for v in vids:
        side = v.with_suffix(".json")
        stamp = time.strftime("%m-%d %H:%M", time.localtime(v.stat().st_mtime))
        line = f"{stamp}  {v.name:<52} {v.stat().st_size / 1048576:7.1f} MiB"
        if side.exists():
            try:
                m = json.loads(side.read_text())
                s = m.get("spec", {})
                line += (f"  {m.get('probe', {}).get('width')}x{m.get('probe', {}).get('height')}"
                         f" {m.get('gpu_seconds')}s seed={s.get('seed')} "
                         f"{'AUD' if s.get('audio') else '   '}")
                pr = (s.get("prompt") or "")[:44]
                line += f"  {pr}"
            except Exception:
                pass
        print(line)
    return 0


def cmd_log(a: argparse.Namespace) -> int:
    for line in eng.read_log(Path(a.file) if a.file else None, n=a.lines):
        print(line)
    return 0


def cmd_cancel(a: argparse.Namespace) -> int:
    c = Comfy(a.host)
    running, pending = c.queue_state()
    if not running and not pending:
        print("queue already empty")
        return 0
    pid = running[0][1] if running and len(running[0]) > 1 else None
    c.interrupt(pid)
    print(f"interrupted {pid or 'current job'} ({len(pending)} job(s) still queued)")
    if a.clear_pending and pending:
        try:
            c.drop_from_queue([item[0] for item in pending])
            print(f"dropped {len(pending)} queued job(s)")
        except Exception as e:
            print(f"!! could not clear the queue: {e}", file=sys.stderr)
    return 0


def cmd_gui(a: argparse.Namespace) -> int:
    from .webapp import serve

    bind = config.LAN_BIND if a.lan else a.bind
    if a.lan and a.no_token and not a.yes:
        print("!! opening 0.0.0.0 without a token lets anyone on your network render,"
              " spend the GPU and read files in the ComfyUI trees.\n"
              "   repeat with --yes to accept, or drop --no-token to use a token.",
              file=sys.stderr)
        return 2
    # an explicit --port must be honoured (a silently moved port breaks bookmarks)
    return serve(host=a.host, port=a.port, open_browser=not a.no_open,
                 strict_port=a.port is not None, bind=bind,
                 token=a.token, no_token=a.no_token)


# -------------------------------------------------------------------- parser wiring


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ltx25", description=BANNER,
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    for name, help_ in (("t2v", "text to video (with synchronised audio)"),
                        ("i2v", "image to video: animate a photo"),
                        ("flf2v", "first frame + last frame to video")):
        # defaults are spelled out in the help strings themselves
        sp = sub.add_parser(name, help=help_)
        _render_args(sp)
        if name in ("i2v", "flf2v"):
            sp.add_argument("-i", "--image", required=True, help="first frame (jpg/png/webp)")
        if name == "flf2v":
            sp.add_argument("--last-frame", required=True, help="final frame of the clip")
        sp.set_defaults(func=lambda a, m=name: cmd_render(a, m,
                                                          getattr(a, "image", None),
                                                          getattr(a, "last_frame", None)))

    # audio-driven: the picture is generated to fit a spoken track
    av = sub.add_parser("a2v", help="audio (+ optional photo) → lip-synced video; "
                                    "the audio itself is kept untouched")
    _render_args(av)
    av.add_argument("-a", "--audio-file", help="speech/music to drive the video (wav/mp3/ogg)")
    av.add_argument("--say", help='synthesize this text instead: "…" (needs the local TTS server)')
    av.add_argument("--voice", help="TTS reference-audio filename to clone, e.g. user_mixed.wav "
                                    "(see: ltx25 voices)")
    av.add_argument("--tts-url", default=None, help="TTS server (default http://127.0.0.1:8000)")
    av.add_argument("--language", help="TTS language code, e.g. de")
    av.add_argument("-i", "--image", help="optional first frame (e.g. the face that speaks)")
    av.add_argument("--audio-start", type=float, default=0.0, help="skip N seconds of the input")
    av.add_argument("--audio-duration", type=float,
                    help="use N seconds of the input (default: all of it, max 20)")
    av.set_defaults(func=cmd_a2v)

    pv = sub.add_parser("preview", help="print the graph that would be submitted (no GPU)")
    _render_args(pv)          # same knobs as a real render; nothing is submitted
    pv.add_argument("--mode", choices=["t2v", "i2v", "flf2v"], default="t2v")
    pv.add_argument("-i", "--image")
    pv.add_argument("--last-frame")
    pv.set_defaults(func=cmd_preview)

    d = sub.add_parser("doctor", help="check GPU, engine, weights")
    _shared(d)
    d.add_argument("--engine-log", action="store_true", dest="host_engine_log",
                   help="also show the tail of the engine log")
    d.set_defaults(func=cmd_doctor, host_engine_log=False)

    m = sub.add_parser("models", help="LTX-2.5 files on disk vs the HF file list")
    _shared(m)
    m.add_argument("--json", action="store_true")
    m.set_defaults(func=cmd_models)

    s = sub.add_parser("serve", help="start/stop the GPU engine")
    _shared(s)
    s.add_argument("--stop", action="store_true")
    s.add_argument("--status", action="store_true")
    s.add_argument("--foreground", action="store_true", help="run in this terminal")
    s.add_argument("--wait", type=float, default=240.0)
    s.add_argument("--log", help="write the engine log here")
    s.add_argument("--lan", action="store_true",
                   help="also expose ComfyUI itself on 0.0.0.0 - usually unnecessary: the "
                        "front end proxies it, and this gives the whole network an "
                        "unauthenticated queue and file browser")
    s.add_argument("--yes", action="store_true", help="confirm --lan for the engine")
    s.add_argument("--comfy-arg", action="append",
                   help="extra flag for ComfyUI's main.py, e.g. --comfy-arg=--highvram "
                        "(repeatable); everything after `--` is passed through too")
    s.add_argument("comfy_extra", nargs="*",
                   help=argparse.SUPPRESS)   # `serve -- --highvram` passthrough
    s.set_defaults(func=cmd_serve, stop=False, status=False, foreground=False, log=None)

    cl = sub.add_parser("clean", help="remove old uploads/voice previews the app left behind")
    cl.add_argument("--keep", type=int, default=24,
                    help="newest files per folder that are always kept (default 24)")
    cl.add_argument("--older-days", type=float, default=7.0,
                    help="remove files older than this beyond --keep (default 7)")
    cl.add_argument("--dry-run", action="store_true", help="show what would go, delete nothing")
    cl.add_argument("--no-logs", action="store_true", help="leave engine logs alone")
    cl.set_defaults(func=cmd_clean)

    g = sub.add_parser("gallery", help="list finished clips and their settings")
    g.add_argument("--dir", help="folder to scan (default the app output dir)")
    g.add_argument("--limit", type=int, default=20)
    g.set_defaults(func=cmd_gallery)

    lg = sub.add_parser("log", help="tail the engine log")
    lg.add_argument("-n", "--lines", type=int, default=40)
    lg.add_argument("--file")
    lg.set_defaults(func=cmd_log)

    x = sub.add_parser("cancel", help="interrupt the running job")
    _shared(x)
    x.add_argument("--clear-pending", action="store_true")
    x.set_defaults(func=cmd_cancel, clear_pending=False)

    u = sub.add_parser("gui", help="local browser front end (renders stay on this machine)")
    _shared(u)
    u.set_defaults(start=None)
    u.add_argument("--port", type=int, default=None,
                   help=f"front-end port (default {config.GUI_PORT}, or the next free one)")
    u.add_argument("--no-open", action="store_true", help="do not open a browser")
    u.add_argument("--lan", action="store_true",
                   help="listen on 0.0.0.0 so other devices on the local network can connect "
                        "(arms a shared token; env LTX25_GUI_BIND does the same)")
    u.add_argument("--bind", default=None, help="explicit bind address (default 127.0.0.1)")
    u.add_argument("--token", default=None,
                   help="token required from non-localhost clients (default: generated)")
    u.add_argument("--no-token", action="store_true",
                   help="with --lan, allow the whole local network without any token (risky)")
    u.add_argument("--yes", action="store_true", help="confirm --lan --no-token")
    u.set_defaults(func=cmd_gui, lan=False, bind=None, token=None, no_token=False, yes=False)

    vc = sub.add_parser("voices", help="list reference voices on the local TTS server")
    vc.add_argument("--url", help="TTS server URL (default http://127.0.0.1:8000)")
    vc.set_defaults(func=cmd_voices)

    v = sub.add_parser("version", help="version and paths")
    v.set_defaults(func=lambda _a: (print(_version()), 0)[1])
    return p


def _version() -> str:
    from . import __version__

    return (f"ltx25 {__version__}\n  repo    {config.REPO_ROOT}\n"
            f"  engine  {config.DEFAULT_HOST}\n  comfy   {config.comfy_dir()}\n"
            f"  output  {config.output_dir()}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
    except (RenderError, ComfyError) as e:
        print(f"!! {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
