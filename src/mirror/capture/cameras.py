"""Threaded 1–3 camera capture manager with V4L2 auto-discovery and graceful fallback."""

from __future__ import annotations

from dataclasses import dataclass
import fcntl
from pathlib import Path
import struct
import threading
import time
from typing import List, Optional, Sequence

import cv2
import numpy as np


@dataclass
class CameraFrame:
    camera_index: int
    slot_id: int              # 0, 1, or 2 inside the rig
    rgb: np.ndarray           # (H, W, 3) uint8 RGB
    timestamp: float


_V4L2_BUF_TYPE_VIDEO_CAPTURE = 1
_VIDIOC_ENUM_FMT = 0xC0405602  # _IOWR('V', 2, struct v4l2_fmtdesc)
_IR_OR_GRAY_FOURCCS = {"GREY", "Y10 ", "Y12 ", "Y16 ", "Z16 ", "Y8  "}


def _is_v4l2_color_camera(dev_path: Path) -> bool:
    """Inspect V4L2 pixel formats via ioctl to reject IR/greyscale-only cameras (e.g. Windows Hello IR)."""
    if not dev_path.exists():
        return True
    try:
        with dev_path.open("rb", buffering=0) as fd:
            formats: List[str] = []
            for i in range(32):
                # struct v4l2_fmtdesc: u32 index, u32 type, u32 flags, char desc[32], u32 pixelformat, u32 reserved[4]
                buf = bytearray(64)
                struct.pack_into("II", buf, 0, i, _V4L2_BUF_TYPE_VIDEO_CAPTURE)
                try:
                    fcntl.ioctl(fd, _VIDIOC_ENUM_FMT, buf)
                except OSError:
                    break
                pixfmt = struct.unpack_from("4s", buf, 44)[0].decode("ascii", errors="ignore")
                formats.append(pixfmt)
            if not formats:
                return False
            # Accept if at least one non-greyscale/non-IR format (e.g. MJPG, YUYV, NV12, RGB3) is supported
            return any(fmt not in _IR_OR_GRAY_FOURCCS for fmt in formats)
    except OSError:
        return True


def discover_capture_devices(
    max_cameras: int = 3,
    max_index: int = 12,
    skip_ir_cameras: bool = True,
) -> List[int]:
    """Probe /dev/video* and return up to `max_cameras` working RGB capture indices.

    V4L2 exposes two /dev/video nodes per physical USB camera (capture + metadata), and
    laptops often expose an 8-bit GREY infrared camera; we filter both out cleanly.
    """
    candidates: List[int] = []
    dev_dir = Path("/dev")
    if dev_dir.exists():
        for p in sorted(dev_dir.glob("video*")):
            suffix = p.name.replace("video", "")
            if suffix.isdigit():
                idx = int(suffix)
                if idx <= max_index:
                    if skip_ir_cameras and not _is_v4l2_color_camera(p):
                        continue
                    candidates.append(idx)
    else:
        candidates = list(range(max_index))

    found: List[int] = []
    for idx in candidates:
        if len(found) >= max_cameras:
            break
        cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        ok = False
        for _ in range(3):
            ret, frame = cap.read()
            if ret and frame is not None and frame.size > 0 and frame.ndim == 3:
                ok = True
                break
            time.sleep(0.03)
        cap.release()
        if ok:
            found.append(idx)
    return found


class _CameraWorker:
    """Dedicated background reader thread for a single camera."""

    def __init__(self, camera_index: int, slot_id: int, width: int, height: int, fps: int) -> None:
        self.camera_index = camera_index
        self.slot_id = slot_id
        self.width = width
        self.height = height
        self.fps = fps
        self._lock = threading.Lock()
        self._latest: Optional[CameraFrame] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._cap: Optional[cv2.VideoCapture] = None
        self.active = False

    def start(self) -> bool:
        cap = cv2.VideoCapture(self.camera_index, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            return False

        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # Grab one warmup frame to verify this is a real video stream
        ok = False
        for _ in range(5):
            ret, frame = cap.read()
            if ret and frame is not None and frame.ndim == 3:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                with self._lock:
                    self._latest = CameraFrame(self.camera_index, self.slot_id, rgb, time.monotonic())
                ok = True
                break
            time.sleep(0.03)

        if not ok:
            cap.release()
            return False

        self._cap = cap
        self.active = True
        self._thread = threading.Thread(target=self._run, name=f"mirror-cam-{self.camera_index}", daemon=True)
        self._thread.start()
        return True

    def _run(self) -> None:
        assert self._cap is not None
        while not self._stop.is_set():
            ret, frame = self._cap.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            cf = CameraFrame(self.camera_index, self.slot_id, rgb, time.monotonic())
            with self._lock:
                self._latest = cf

    def latest(self) -> Optional[CameraFrame]:
        with self._lock:
            return self._latest

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self.active = False


class MultiCameraRig:
    """Manages 1 to 3 synchronized live cameras inside the MIRROR installation."""

    def __init__(
        self,
        indices: Sequence[int] = (),
        max_cameras: int = 3,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        demo_mode: bool = False,
    ) -> None:
        self.requested_indices = list(indices)
        self.max_cameras = min(int(max_cameras), 3)
        self.width = width
        self.height = height
        self.fps = fps
        self.demo_mode = demo_mode
        self._workers: List[_CameraWorker] = []

    @property
    def num_cameras(self) -> int:
        return len(self._workers)

    @property
    def camera_indices(self) -> List[int]:
        return [w.camera_index for w in self._workers]

    def start(self) -> int:
        if self.demo_mode:
            return 0
        indices = self.requested_indices[: self.max_cameras]
        if not indices:
            indices = discover_capture_devices(max_cameras=self.max_cameras)

        for idx in indices:
            worker = _CameraWorker(
                camera_index=idx,
                slot_id=len(self._workers),
                width=self.width,
                height=self.height,
                fps=self.fps,
            )
            if worker.start():
                self._workers.append(worker)
        return len(self._workers)

    def get_frames(self, max_age_sec: float = 1.0) -> List[CameraFrame]:
        now = time.monotonic()
        frames: List[CameraFrame] = []
        for w in self._workers:
            cf = w.latest()
            if cf is not None and (now - cf.timestamp) <= max_age_sec:
                frames.append(cf)
        return frames

    def stop(self) -> None:
        for w in self._workers:
            w.stop()
        self._workers.clear()
