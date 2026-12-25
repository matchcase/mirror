"""Multi-viewer real-time webcam eye-tracking using MediaPipe Iris landmarks + Eye-Look blendshapes + 3D head pose.

Supports up to 4 simultaneous viewers standing in front of the screen ("whatever the user(s)
look at gains more attention"), plus optional 4-corner affine screen calibration ([C] key)
and blink-freezing so blinks never kick the gaze cursor downward.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import threading
import time
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np

from mirror.assets import ensure_asset
from mirror.capture.cameras import MultiCameraRig


@dataclass
class ViewerGaze:
    """Tracked gaze point in normalized screen coordinates [0, 1]^2 for one viewer."""

    viewer_id: int
    x: float                       # 0.0 = left edge, 1.0 = right edge
    y: float                       # 0.0 = top edge, 1.0 = bottom edge
    confidence: float              # [0, 1]
    blinking: bool
    raw_vec: np.ndarray            # (4,) [head_yaw, head_pitch, eye_dx, eye_dy] for calibration
    face_box_norm: Tuple[float, float, float, float]  # (x0, y0, x1, y1) in webcam coords


def _euler_from_fmat(fmat: np.ndarray) -> Tuple[float, float, float]:
    R = fmat[:3, :3]
    sy = float(np.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0]))
    if sy > 1e-5:
        pitch = float(np.arctan2(R[2, 1], R[2, 2]))
        yaw = float(np.arctan2(-R[2, 0], sy))
        roll = float(np.arctan2(R[1, 0], R[0, 0]))
    else:
        pitch = float(np.arctan2(-R[1, 2], R[1, 1]))
        yaw = float(np.arctan2(-R[2, 0], sy))
        roll = 0.0
    return pitch, yaw, roll


class GazeCalibration:
    """Lightweight ridge-regressed affine mapping from 4D gaze feature [yaw, pitch, eye_dx, eye_dy, 1] -> (sx, sy)."""

    def __init__(self, path: str | Path = "config/gaze_calibration.json") -> None:
        self.path = Path(path)
        # Sensible uncalibrated default weights for standard top-of-monitor webcam
        self.weights_x = np.array([-0.82, 0.0, 0.55, 0.0, 0.50], dtype=np.float32)
        self.weights_y = np.array([0.0, -0.95, 0.0, 0.52, 0.56], dtype=np.float32)
        self.calibrated = False
        self.load()

    def predict(self, raw_vec: np.ndarray) -> Tuple[float, float]:
        feat = np.append(raw_vec.astype(np.float32), 1.0)
        sx = float(np.clip(np.dot(self.weights_x, feat), 0.02, 0.98))
        sy = float(np.clip(np.dot(self.weights_y, feat), 0.02, 0.98))
        return sx, sy

    def fit(self, raw_samples: List[np.ndarray], target_xy: List[Tuple[float, float]]) -> bool:
        if len(raw_samples) < 4:
            return False
        X = np.array([np.append(v, 1.0) for v in raw_samples], dtype=np.float64)
        tx = np.array([p[0] for p in target_xy], dtype=np.float64)
        ty = np.array([p[1] for p in target_xy], dtype=np.float64)

        # Ridge regression anchored gently toward default prior so 4 points generalize smoothly
        reg = np.diag([0.08, 0.08, 0.12, 0.12, 1e-4])
        prior_x = np.array([-0.82, 0.0, 0.55, 0.0, 0.50], dtype=np.float64)
        prior_y = np.array([0.0, -0.95, 0.0, 0.52, 0.56], dtype=np.float64)

        A = X.T @ X + reg
        self.weights_x = np.linalg.solve(A, X.T @ tx + reg @ prior_x).astype(np.float32)
        self.weights_y = np.linalg.solve(A, X.T @ ty + reg @ prior_y).astype(np.float32)
        self.calibrated = True
        self.save()
        return True

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "calibrated": self.calibrated,
                    "weights_x": self.weights_x.tolist(),
                    "weights_y": self.weights_y.tolist(),
                },
                f,
                indent=2,
            )

    def load(self) -> None:
        if not self.path.exists():
            return
        try:
            with self.path.open("r", encoding="utf-8") as f:
                d = json.load(f)
            wx = np.asarray(d["weights_x"], dtype=np.float32)
            wy = np.asarray(d["weights_y"], dtype=np.float32)
            if wx.shape == (5,) and wy.shape == (5,):
                self.weights_x = wx
                self.weights_y = wy
                self.calibrated = bool(d.get("calibrated", True))
        except Exception:
            pass


class MultiViewerEyeTracker:
    """Asynchronous MediaPipe multi-face (up to 4 viewers) iris + head-pose gaze tracker."""

    def __init__(
        self,
        camera_indices: List[int] | None = None,
        max_viewers: int = 4,
        calibration_path: str | Path = "config/gaze_calibration.json",
        demo_mode: bool = False,
    ) -> None:
        self.max_viewers = max_viewers
        self.demo_mode = demo_mode
        self.calibration = GazeCalibration(calibration_path)

        self.rig = MultiCameraRig(
            indices=camera_indices or [],
            max_cameras=1,  # Single front RGB camera tracks up to 4 simultaneous viewers cleanly
            width=640,
            height=480,
            fps=30,
            demo_mode=demo_mode,
        )
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._landmarker = None

        self._viewers: List[ViewerGaze] = []
        self._smoothed: Dict[int, Tuple[float, float]] = {}
        self._latest_rgb: Optional[np.ndarray] = None
        self.active_cameras = 0

    def start(self) -> int:
        if self.demo_mode:
            return 0
        self.active_cameras = self.rig.start()
        if self.active_cameras == 0:
            self.demo_mode = True
            return 0

        face_model = str(ensure_asset("face_landmarker"))
        opts = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=face_model),
            running_mode=mp_vision.RunningMode.IMAGE,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            num_faces=self.max_viewers,
            min_face_detection_confidence=0.45,
            min_face_presence_confidence=0.45,
        )
        self._landmarker = mp_vision.FaceLandmarker.create_from_options(opts)
        self._thread = threading.Thread(target=self._loop, name="gaze-eye-tracker", daemon=True)
        self._thread.start()
        return self.active_cameras

    def _extract_viewer_gaze(self, idx: int, lms, fmat: np.ndarray, bs_list) -> ViewerGaze:
        xs = np.array([p.x for p in lms[:468]], dtype=np.float32)
        ys = np.array([p.y for p in lms[:468]], dtype=np.float32)
        box = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))

        pitch, yaw, _ = _euler_from_fmat(fmat)

        bs: Dict[str, float] = {}
        if bs_list is not None:
            for c in bs_list:
                bs[c.category_name] = float(c.score)

        blink_l = bs.get("eyeBlinkLeft", 0.0)
        blink_r = bs.get("eyeBlinkRight", 0.0)
        blinking = (blink_l > 0.55) and (blink_r > 0.55)

        # Neural eye-look blendshapes (viewer looking toward screen RIGHT -> eyeLookOutRight / eyeLookInLeft)
        bs_dx = 0.5 * (
            (bs.get("eyeLookOutRight", 0.0) - bs.get("eyeLookInRight", 0.0))
            + (bs.get("eyeLookInLeft", 0.0) - bs.get("eyeLookOutLeft", 0.0))
        )
        bs_dy = 0.5 * (
            (bs.get("eyeLookDownLeft", 0.0) - bs.get("eyeLookUpLeft", 0.0))
            + (bs.get("eyeLookDownRight", 0.0) - bs.get("eyeLookUpRight", 0.0))
        )

        # Geometric iris-in-eye-socket ratio using landmarks 468 (left iris) and 473 (right iris)
        iris_dx, iris_dy = 0.0, 0.0
        if len(lms) >= 478:
            # Left eye corners: 33 (outer), 133 (inner); lids: 159 (top), 145 (bottom); iris: 468
            l_w = abs(lms[133].x - lms[33].x) + 1e-5
            l_h = abs(lms[145].y - lms[159].y) + 1e-5
            l_rx = ((lms[468].x - 0.5 * (lms[33].x + lms[133].x)) / l_w) * 2.0
            l_ry = ((lms[468].y - 0.5 * (lms[159].y + lms[145].y)) / l_h) * 2.0

            # Right eye corners: 362 (inner), 263 (outer); lids: 386 (top), 374 (bottom); iris: 473
            r_w = abs(lms[263].x - lms[362].x) + 1e-5
            r_h = abs(lms[374].y - lms[386].y) + 1e-5
            r_rx = ((lms[473].x - 0.5 * (lms[362].x + lms[263].x)) / r_w) * 2.0
            r_ry = ((lms[473].y - 0.5 * (lms[386].y + lms[374].y)) / r_h) * 2.0

            # Camera image is horizontally mirrored relative to screen -> negate horizontal iris shift
            iris_dx = -0.5 * (l_rx + r_rx)
            iris_dy = 0.5 * (l_ry + r_ry)

        # Fuse neural eye-look blendshapes + geometric iris landmarks
        eye_dx = float(np.clip(0.65 * bs_dx + 0.35 * iris_dx, -1.2, 1.2))
        eye_dy = float(np.clip(0.65 * bs_dy + 0.35 * iris_dy, -1.2, 1.2))
        raw_vec = np.array([yaw, pitch, eye_dx, eye_dy], dtype=np.float32)

        sx, sy = self.calibration.predict(raw_vec)

        # Adaptive velocity-aware smoothing (silky steady on fixation, crisp on saccades; frozen during blink)
        if idx in self._smoothed:
            px, py = self._smoothed[idx]
            if blinking:
                sx, sy = px, py
            else:
                speed = math.hypot(sx - px, sy - py)
                alpha = float(np.clip(0.14 + speed * 1.6, 0.14, 0.62))
                sx = (1.0 - alpha) * px + alpha * sx
                sy = (1.0 - alpha) * py + alpha * sy
        self._smoothed[idx] = (sx, sy)

        conf = 0.35 if blinking else float(np.clip(1.0 - abs(yaw) * 0.6, 0.45, 1.0))
        return ViewerGaze(
            viewer_id=idx,
            x=sx,
            y=sy,
            confidence=conf,
            blinking=blinking,
            raw_vec=raw_vec,
            face_box_norm=box,
        )

    def _loop(self) -> None:
        assert self._landmarker is not None
        while not self._stop.is_set():
            frames = self.rig.get_frames()
            if not frames:
                time.sleep(0.02)
                continue
            rgb = frames[0].rgb
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            res = self._landmarker.detect(mp_img)

            viewers: List[ViewerGaze] = []
            if res.face_landmarks:
                # Sort faces left-to-right by nose x so viewer_id stays stable across frames
                order = sorted(range(len(res.face_landmarks)), key=lambda i: res.face_landmarks[i][1].x)
                for slot, fi in enumerate(order):
                    lms = res.face_landmarks[fi]
                    fmat = (
                        np.asarray(res.facial_transformation_matrixes[fi], dtype=np.float32).reshape(4, 4)
                        if res.facial_transformation_matrixes and fi < len(res.facial_transformation_matrixes)
                        else np.eye(4, dtype=np.float32)
                    )
                    bs_list = (
                        res.face_blendshapes[fi]
                        if res.face_blendshapes and fi < len(res.face_blendshapes)
                        else None
                    )
                    viewers.append(self._extract_viewer_gaze(slot, lms, fmat, bs_list))

            with self._lock:
                self._viewers = viewers
                self._latest_rgb = rgb

            time.sleep(0.015)

    def snapshot(self) -> Tuple[List[ViewerGaze], Optional[np.ndarray]]:
        with self._lock:
            return list(self._viewers), self._latest_rgb

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
        self.rig.stop()
