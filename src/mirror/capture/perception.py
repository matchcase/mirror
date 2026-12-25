"""Real-time face landmarks, 52 ARKit blendshapes, multiclass person segmentation, and optional Depth Anything V2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
from PIL import Image
import torch

from mirror.assets import ensure_asset
from mirror.geometry.canonical_bust import EXPR_NAMES


# Multiclass Selfie Segmenter classes:
# 0 = background, 1 = hair, 2 = body-skin, 3 = face-skin, 4 = clothes, 5 = others (glasses/accessories)
SEG_BACKGROUND = 0
SEG_HAIR = 1
SEG_BODY_SKIN = 2
SEG_FACE_SKIN = 3
SEG_CLOTHES = 4
SEG_OTHERS = 5


@dataclass
class FaceObservation:
    """All perception outputs extracted from a single camera view."""

    camera_index: int
    slot_id: int
    rgb: np.ndarray                          # (H, W, 3) uint8
    landmarks_2d: np.ndarray                 # (468, 2) float32 pixel coords
    landmarks_3d: np.ndarray                 # (468, 3) float32 normalized coords
    facial_matrix: np.ndarray                # (4, 4) float32 MediaPipe face-to-camera transform
    head_euler_rad: Tuple[float, float, float]  # (pitch, yaw, roll)
    expr_vector: np.ndarray                  # (len(EXPR_NAMES),) float32 in [0, 1]
    blendshapes: Dict[str, float]
    seg_classes: Optional[np.ndarray] = None # (H, W) uint8 multiclass mask 0..5
    fg_prob: Optional[np.ndarray] = None     # (H, W) float32 foreground probability [0, 1]
    depth_map: Optional[np.ndarray] = None   # (H, W) float32 relative depth (higher = closer)
    frontal_score: float = 0.0               # Higher when face is front-facing & centered


def _euler_from_matrix(R: np.ndarray) -> Tuple[float, float, float]:
    """Extract (pitch, yaw, roll) in radians from a 3x3 rotation matrix."""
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


class _DepthAnythingEstimator:
    """Lazy-loaded GPU fp16 Depth-Anything-V2-Small estimator for volumetric bust lifting."""

    def __init__(self, model_id: str, device: torch.device) -> None:
        self.model_id = model_id
        self.device = device
        self._model = None
        self._processor = None
        self._failed = False

    def _ensure_loaded(self) -> bool:
        if self._model is not None:
            return True
        if self._failed:
            return False
        try:
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation

            print(f"[mirror.perception] Loading depth model '{self.model_id}' on {self.device} ...")
            self._processor = AutoImageProcessor.from_pretrained(self.model_id)
            dtype = torch.float16 if self.device.type == "cuda" else torch.float32
            self._model = (
                AutoModelForDepthEstimation.from_pretrained(self.model_id, dtype=dtype)
                .to(self.device)
                .eval()
            )
            print("[mirror.perception] Depth Anything V2 ready.")
            return True
        except Exception as exc:
            print(f"[mirror.perception] Depth model unavailable ({exc}); using geometric depth fallback.")
            self._failed = True
            return False

    @torch.inference_mode()
    def predict(self, rgb: np.ndarray) -> Optional[np.ndarray]:
        if not self._ensure_loaded():
            return None
        H, W = rgb.shape[:2]
        pil = Image.fromarray(rgb)
        inputs = self._processor(images=pil, return_tensors="pt")
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        pixel_values = inputs["pixel_values"].to(device=self.device, dtype=dtype)
        outputs = self._model(pixel_values=pixel_values)
        pred = outputs.predicted_depth.float()  # (1, h', w')
        pred = torch.nn.functional.interpolate(
            pred.unsqueeze(1), size=(H, W), mode="bilinear", align_corners=False
        )[0, 0]
        depth = pred.cpu().numpy().astype(np.float32)
        # Normalize to [0, 1] where higher = closer to camera
        d_min, d_max = float(np.percentile(depth, 2)), float(np.percentile(depth, 98))
        if d_max - d_min > 1e-5:
            depth = np.clip((depth - d_min) / (d_max - d_min), 0.0, 1.0)
        else:
            depth = np.full((H, W), 0.5, dtype=np.float32)
        return depth


class VisionPerception:
    """Extracts 3D facial geometry, expression, multiclass segmentation, and depth from camera frames."""

    def __init__(
        self,
        use_depth_anything: bool = True,
        depth_model_id: str = "depth-anything/Depth-Anything-V2-Small-hf",
        device: Optional[torch.device] = None,
    ) -> None:
        self.device = device if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        face_model = str(ensure_asset("face_landmarker"))
        seg_model = str(ensure_asset("selfie_segmenter"))

        fl_opts = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=face_model),
            running_mode=mp_vision.RunningMode.IMAGE,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            num_faces=1,
            min_face_detection_confidence=0.45,
            min_face_presence_confidence=0.45,
        )
        self._face_landmarker = mp_vision.FaceLandmarker.create_from_options(fl_opts)

        seg_opts = mp_vision.ImageSegmenterOptions(
            base_options=mp_python.BaseOptions(model_asset_path=seg_model),
            running_mode=mp_vision.RunningMode.IMAGE,
            output_category_mask=True,
            output_confidence_masks=True,
        )
        self._segmenter = mp_vision.ImageSegmenter.create_from_options(seg_opts)

        self._depth_estimator = (
            _DepthAnythingEstimator(depth_model_id, self.device) if use_depth_anything else None
        )

    def warmup_depth(self) -> None:
        if self._depth_estimator is not None:
            self._depth_estimator._ensure_loaded()

    def analyze(
        self,
        rgb: np.ndarray,
        *,
        camera_index: int = 0,
        slot_id: int = 0,
        with_segmentation: bool = False,
        with_depth: bool = False,
    ) -> Optional[FaceObservation]:
        """Run face tracking (fast) and optionally segmentation + Depth Anything V2 (for capture)."""
        H, W = rgb.shape[:2]
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = self._face_landmarker.detect(mp_img)
        if not result.face_landmarks:
            return None

        lms = result.face_landmarks[0]
        if len(lms) < 468:
            return None

        lm2d = np.array([[lms[i].x * W, lms[i].y * H] for i in range(468)], dtype=np.float32)
        lm3d = np.array([[lms[i].x, lms[i].y, lms[i].z] for i in range(468)], dtype=np.float32)

        if result.facial_transformation_matrixes:
            fmat = np.asarray(result.facial_transformation_matrixes[0], dtype=np.float32).reshape(4, 4)
        else:
            fmat = np.eye(4, dtype=np.float32)
            fmat[2, 3] = -50.0

        pitch, yaw, roll = _euler_from_matrix(fmat[:3, :3])

        bs_dict: Dict[str, float] = {}
        if result.face_blendshapes:
            for cat in result.face_blendshapes[0]:
                bs_dict[cat.category_name] = float(cat.score)
        expr_vec = np.array([bs_dict.get(name, 0.0) for name in EXPR_NAMES], dtype=np.float32)

        # Frontal quality score: prefers near-zero yaw/pitch and well-sized centered face
        face_span = float(np.linalg.norm(lm2d[454] - lm2d[234]) / max(W, 1))
        frontal_score = float(
            np.cos(np.clip(yaw, -1.4, 1.4)) * np.cos(np.clip(pitch, -1.0, 1.0)) * np.clip(face_span * 3.5, 0.2, 1.2)
        )

        seg_classes: Optional[np.ndarray] = None
        fg_prob: Optional[np.ndarray] = None
        if with_segmentation:
            seg_res = self._segmenter.segment(mp_img)
            cat_mask = np.squeeze(seg_res.category_mask.numpy_view())
            if cat_mask.shape[:2] != (H, W):
                seg_classes = cv2.resize(cat_mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
            else:
                seg_classes = cat_mask.astype(np.uint8).copy()

            if seg_res.confidence_masks and len(seg_res.confidence_masks) > 0:
                bg_conf = np.squeeze(seg_res.confidence_masks[0].numpy_view()).astype(np.float32)
                if bg_conf.shape[:2] != (H, W):
                    bg_conf = cv2.resize(bg_conf, (W, H), interpolation=cv2.INTER_LINEAR)
                fg_prob = np.clip(1.0 - bg_conf, 0.0, 1.0)
            else:
                fg_prob = (seg_classes != SEG_BACKGROUND).astype(np.float32)

        depth_map: Optional[np.ndarray] = None
        if with_depth and self._depth_estimator is not None:
            depth_map = self._depth_estimator.predict(rgb)

        return FaceObservation(
            camera_index=camera_index,
            slot_id=slot_id,
            rgb=rgb,
            landmarks_2d=lm2d,
            landmarks_3d=lm3d,
            facial_matrix=fmat,
            head_euler_rad=(pitch, yaw, roll),
            expr_vector=expr_vec,
            blendshapes=bs_dict,
            seg_classes=seg_classes,
            fg_prob=fg_prob,
            depth_map=depth_map,
            frontal_score=frontal_score,
        )

    def close(self) -> None:
        self._face_landmarker.close()
        self._segmenter.close()
