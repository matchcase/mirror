"""Real-time OpenGL EWA 3D Gaussian Splatting renderer and 4-sided Pepper's Ghost composer."""

from .gsplat_gl import HologramRenderer
from .hud import OperatorHUD

__all__ = ["HologramRenderer", "OperatorHUD"]
