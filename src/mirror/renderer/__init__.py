"""Real-time OpenGL EWA 3D Gaussian Splatting renderer and 4-sided Pepper's Ghost composer."""

import os
import sys

import moderngl

from .gsplat_gl import HologramRenderer
from .hud import OperatorHUD

__all__ = ["HologramRenderer", "OperatorHUD", "create_preview_context"]


def create_preview_context() -> moderngl.Context:
    """Use offscreen EGL on Linux when no X display is available."""
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        return moderngl.create_standalone_context(backend="egl")
    return moderngl.create_standalone_context()
