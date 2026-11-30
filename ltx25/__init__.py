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

from . import config, engine, graph, imageutil, modelzoo, specs, verify  # noqa: E402,F401
from .comfy import Comfy, ComfyError  # noqa: E402,F401
from .render import RenderError, render  # noqa: E402,F401

__all__ = [
    "Comfy", "ComfyError", "RenderError", "render",
    "config", "engine", "graph", "imageutil", "modelzoo", "specs", "verify",
    "__version__", "MODEL_SOURCE",
]
