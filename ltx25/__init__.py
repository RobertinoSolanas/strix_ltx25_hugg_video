"""ltx25 - LTX-2.5 video generation on this machine's GPU.

Public API::

    from ltx25 import specs, render
    spec = specs.build("standard", prompt="...", seconds=5, mode="t2v")
    result = render.render(spec, progress=print)
    print(result.path, result.probe.describe())

The engine is the local ComfyUI install; the graph is built from ComfyUI's own
official LTX-2.5 template topology and uses only comfy-core nodes.
"""

from __future__ import annotations

__version__ = "1.0.0"
MODEL_SOURCE = "https://huggingface.co/Lightricks/LTX-2.5"

from . import (cleanup, config, engine, graph, imageutil, modelzoo, specs, tts,
               verify)  # noqa: E402,F401
from . import render as render_module  # noqa: F401  (keeps ltx25.render the *module*)
from .comfy import Comfy, ComfyError  # noqa: E402,F401
from .render import RenderError, render as render_video  # noqa: E402,F401

# Deliberate: the name `ltx25.render` stays the submodule, so the documented
#   from ltx25 import render
#   render.render(spec)
# works. Binding the function to that name here would shadow the module and
# break both `render.render(...)` and `from ltx25.render import ...` semantics.
# The function is also available as `ltx25.render_video` and, of course,
# `from ltx25.render import render`.

__all__ = [
    "Comfy", "ComfyError", "RenderError", "render_video",
    "cleanup", "config", "engine", "graph", "imageutil", "modelzoo", "render",
    "specs", "tts", "verify", "__version__", "MODEL_SOURCE",
]
