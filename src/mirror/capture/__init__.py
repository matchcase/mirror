"""Multi-camera capture, perception (MediaPipe + Depth Anything V2), and 3D UV-Gaussian baking."""

from .cameras import CameraFrame, MultiCameraRig, discover_capture_devices
from .perception import FaceObservation, VisionPerception
from .multiview_baker import MultiViewGaussianBaker, VisitorCapture

__all__ = [
    "CameraFrame",
    "MultiCameraRig",
    "discover_capture_devices",
    "FaceObservation",
    "VisionPerception",
    "MultiViewGaussianBaker",
    "VisitorCapture",
]
