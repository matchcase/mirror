"""Canonical 360-degree Head-and-Shoulders 3D Gaussian Splat UV Atlas Template.

Every pixel (i, j) on the (H, W) structured UV grid defines one 3D Gaussian primitive
anchored to an anatomical head-and-shoulders bust surface:
  - Front face region is bound with exact barycentric coordinates to MediaPipe's
    official 468-vertex canonical face mesh so eyes, nose, lips, and brows align
    with sub-pixel correspondence across every gallery visitor.
  - Surrounding cranium, hair shell, ears, neck, and shoulders form a watertight
    360-degree bust with circular azimuth continuity (zero back seam).
  - Real-time ARKit/MediaPipe expression blendshape deformation fields enable
    60 FPS "Living Mirror" puppeteering directly on the 3D Gaussians.

UV-Gaussian Attribute Tensor layout: [C=10, H, W], values normalized to [-1, 1]:
  0..2 : dxyz          — 3D displacement from canonical surface (in max_displacement units)
  3..5 : rgb           — sRGB albedo mapped from [0, 1] -> [-1, 1]
  6..8 : log_scale_off — log-multiplier offset on base tangent/normal Gaussian scales
  9    : opacity_norm  — opacity mapped from [0, 1] -> [-1, 1]
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
import torch

from mirror.assets import ensure_asset


# Semantic region IDs on the canonical UV atlas
REGION_FACE = 1
REGION_HAIR_CRANIUM = 2
REGION_NECK = 3
REGION_SHOULDERS = 4

# Key MediaPipe 468 landmark groups used for expression basis generation
_MP_LEFT_EYE_UPPER = [159, 160, 161, 158, 157, 173, 246]
_MP_LEFT_EYE_LOWER = [145, 144, 153, 154, 155, 163, 7]
_MP_RIGHT_EYE_UPPER = [386, 387, 388, 385, 384, 398, 466]
_MP_RIGHT_EYE_LOWER = [374, 373, 380, 381, 382, 390, 249]
_MP_LEFT_BROW = [70, 63, 105, 66, 107, 46, 53, 52, 65, 55]
_MP_RIGHT_BROW = [300, 293, 334, 296, 336, 276, 283, 282, 295, 285]
_MP_INNER_BROW = [107, 55, 336, 285, 9]
_MP_MOUTH_CORNER_L = [61, 185, 40, 146, 91]
_MP_MOUTH_CORNER_R = [291, 409, 270, 375, 321]
_MP_LOWER_LIP_JAW = [14, 15, 16, 17, 18, 152, 148, 176, 149, 150, 377, 400, 378, 379]
_MP_UPPER_LIP = [0, 13, 37, 39, 267, 269, 82, 312]

EXPR_NAMES = (
    "jawOpen",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthPucker",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "browDownLeft",
    "browDownRight",
)


@dataclass
class GaussianCloud:
    """Explicit 3D Gaussian Splat primitives ready for rendering or PLY export."""

    means: torch.Tensor       # (N, 3) float32 world positions
    scales: torch.Tensor      # (N, 3) float32 positive radii (sx, sy, sz)
    quats: torch.Tensor       # (N, 4) float32 unit quaternions (w, x, y, z)
    colors: torch.Tensor      # (N, 3) float32 RGB in [0, 1]
    opacities: torch.Tensor   # (N,)   float32 opacity in [0, 1]
    normals: torch.Tensor     # (N, 3) float32 outward unit normals (for holographic rim lighting)


def load_canonical_face_obj(obj_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load MediaPipe 468-vertex canonical face mesh (normalized so 1.0 = 10 cm)."""
    verts = []
    tris = []
    with obj_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith("f "):
                parts = line.split()[1:]
                idx = [int(p.split("/")[0]) - 1 for p in parts[:3]]
                tris.append(idx)
    verts_np = np.asarray(verts, dtype=np.float32) / 10.0  # cm -> decimeter bust units
    tris_np = np.asarray(tris, dtype=np.int32)
    return verts_np, tris_np


def _rotation_matrices_to_quats(R: np.ndarray) -> np.ndarray:
    """Convert (..., 3, 3) rotation matrices to unit quaternions (w, x, y, z)."""
    shape = R.shape[:-2]
    Rm = R.reshape(-1, 3, 3)
    N = Rm.shape[0]
    q = np.zeros((N, 4), dtype=np.float32)
    trace = Rm[:, 0, 0] + Rm[:, 1, 1] + Rm[:, 2, 2]

    m0 = trace > 0.0
    if np.any(m0):
        s = np.sqrt(np.maximum(trace[m0] + 1.0, 1e-8)) * 2.0
        q[m0, 0] = 0.25 * s
        q[m0, 1] = (Rm[m0, 2, 1] - Rm[m0, 1, 2]) / s
        q[m0, 2] = (Rm[m0, 0, 2] - Rm[m0, 2, 0]) / s
        q[m0, 3] = (Rm[m0, 1, 0] - Rm[m0, 0, 1]) / s

    m1 = (~m0) & (Rm[:, 0, 0] >= Rm[:, 1, 1]) & (Rm[:, 0, 0] >= Rm[:, 2, 2])
    if np.any(m1):
        s = np.sqrt(np.maximum(1.0 + Rm[m1, 0, 0] - Rm[m1, 1, 1] - Rm[m1, 2, 2], 1e-8)) * 2.0
        q[m1, 0] = (Rm[m1, 2, 1] - Rm[m1, 1, 2]) / s
        q[m1, 1] = 0.25 * s
        q[m1, 2] = (Rm[m1, 0, 1] + Rm[m1, 1, 0]) / s
        q[m1, 3] = (Rm[m1, 0, 2] + Rm[m1, 2, 0]) / s

    m2 = (~m0) & (~m1) & (Rm[:, 1, 1] >= Rm[:, 2, 2])
    if np.any(m2):
        s = np.sqrt(np.maximum(1.0 + Rm[m2, 1, 1] - Rm[m2, 0, 0] - Rm[m2, 2, 2], 1e-8)) * 2.0
        q[m2, 0] = (Rm[m2, 0, 2] - Rm[m2, 2, 0]) / s
        q[m2, 1] = (Rm[m2, 0, 1] + Rm[m2, 1, 0]) / s
        q[m2, 2] = 0.25 * s
        q[m2, 3] = (Rm[m2, 1, 2] + Rm[m2, 2, 1]) / s

    m3 = (~m0) & (~m1) & (~m2)
    if np.any(m3):
        s = np.sqrt(np.maximum(1.0 + Rm[m3, 2, 2] - Rm[m3, 0, 0] - Rm[m3, 1, 1], 1e-8)) * 2.0
        q[m3, 0] = (Rm[m3, 1, 0] - Rm[m3, 0, 1]) / s
        q[m3, 1] = (Rm[m3, 0, 2] + Rm[m3, 2, 0]) / s
        q[m3, 2] = (Rm[m3, 1, 2] + Rm[m3, 2, 1]) / s
        q[m3, 3] = 0.25 * s

    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    q = q / np.maximum(norms, 1e-8)
    return q.reshape(*shape, 4)


def _rotation_matrices_to_quats_torch(R: torch.Tensor) -> torch.Tensor:
    """Differentiable GPU conversion from (N, 3, 3) rotation matrix to (N, 4) (w,x,y,z)."""
    trace = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    qw = 0.5 * torch.sqrt(torch.clamp(1.0 + trace, min=1e-6))
    qx = 0.5 * torch.sqrt(torch.clamp(1.0 + R[:, 0, 0] - R[:, 1, 1] - R[:, 2, 2], min=1e-6))
    qy = 0.5 * torch.sqrt(torch.clamp(1.0 - R[:, 0, 0] + R[:, 1, 1] - R[:, 2, 2], min=1e-6))
    qz = 0.5 * torch.sqrt(torch.clamp(1.0 - R[:, 0, 0] - R[:, 1, 1] + R[:, 2, 2], min=1e-6))
    qx = torch.copysign(qx, R[:, 2, 1] - R[:, 1, 2])
    qy = torch.copysign(qy, R[:, 0, 2] - R[:, 2, 0])
    qz = torch.copysign(qz, R[:, 1, 0] - R[:, 0, 1])
    q = torch.stack([qw, qx, qy, qz], dim=-1)
    return q / torch.clamp(torch.norm(q, dim=-1, keepdim=True), min=1e-8)


class CanonicalBustTemplate:
    """Watertight 360-degree Head-and-Shoulders 3D Gaussian UV Atlas Template.

    Coordinate conventions (1 unit ≈ 10 cm):
      +X : subject's left (viewer's right when looking at front)
      +Y : up (crown at ~+1.18, chin at ~-0.94, bust bottom at ~-2.18)
      +Z : forward (nose tip at ~+0.75, cranium back at ~-1.15)
    """

    HEAD_CENTER = np.array([0.0, 0.12, -0.25], dtype=np.float32)
    Y_TOP = 1.22
    Y_BOTTOM = -2.18

    def __init__(
        self,
        height: int = 160,
        width: int = 160,
        front_focus_warp: float = 0.42,
        max_displacement: float = 0.45,
        aura_gaussians: int = 2400,
        obj_path: Path | None = None,
    ) -> None:
        self.H = height
        self.W = width
        self.front_focus_warp = float(front_focus_warp)
        self.max_displacement = float(max_displacement)
        self.aura_count = int(aura_gaussians)

        obj = obj_path if obj_path is not None else ensure_asset("canonical_face_model")
        self.mp_verts, self.mp_tris = load_canonical_face_obj(obj)

        # 1. Build non-uniform UV -> (theta, y) mapping with extra front-face density
        u_1d = (np.arange(self.W, dtype=np.float32) + 0.5) / self.W
        v_1d = (np.arange(self.H, dtype=np.float32) + 0.5) / self.H
        self.u_grid, self.v_grid = np.meshgrid(u_1d, v_1d)  # (H, W)

        self.theta_grid = self.u_to_theta(self.u_grid)
        self.y_grid = self.v_to_y(self.v_grid)

        # 2. Build analytic smooth 360° cranium + ears + neck + shoulders surface
        analytic_pos = self._build_analytic_bust(self.theta_grid, self.y_grid)

        # 3. Rasterize MediaPipe 468-vertex face mesh onto the exact same UV grid
        (
            self.face_mask,
            self.face_tri_vidx,
            self.face_bary,
            mp_face_pos,
        ) = self._rasterize_mediapipe_face()

        # 4. Blend face mesh seamlessly into analytic cranium/neck/shoulders
        self.base_pos = self._blend_face_and_cranium(analytic_pos, mp_face_pos, self.face_mask)

        # Shift vertical center so the full head + hair + shoulders bust sits balanced at y=0
        self.bust_center_offset = np.array([0.0, -0.45, -0.16], dtype=np.float32)
        self.base_pos_centered = self.base_pos - self.bust_center_offset[None, None, :]

        # 5. Compute tangent frames, outward normals, quaternions, and base anisotropic scales
        self.base_normals, self.base_quats, self.base_scales = self._compute_surface_frames(
            self.base_pos_centered
        )

        # 6. Precompute semantic region masks & anatomical bust fade
        self.region_id, self.bust_fade, self.hair_zone = self._build_semantic_masks()

        # 7. Precompute real-time expression blendshape displacement basis (E, H, W, 3)
        self.expr_basis = self._build_expression_basis()

        # 8. Precompute static anchor indices & seeds for luminous diffusion aura Gaussians
        self._init_aura_anchors()

        # Cached torch buffers per device
        self._torch_cache: Dict[str, Dict[str, torch.Tensor]] = {}

    # ------------------------------------------------------------------
    # UV <-> (theta, y) bijections
    # ------------------------------------------------------------------
    def u_to_theta(self, u: np.ndarray) -> np.ndarray:
        s = 2.0 * u - 1.0
        return (np.pi * s - self.front_focus_warp * np.sin(np.pi * s)).astype(np.float32)

    def theta_to_u(self, theta: np.ndarray) -> np.ndarray:
        """Invert theta(u) via vectorized Newton-Raphson iterations."""
        theta_wrap = (theta + np.pi) % (2.0 * np.pi) - np.pi
        s = theta_wrap / np.pi
        w = self.front_focus_warp
        for _ in range(7):
            f = np.pi * s - w * np.sin(np.pi * s) - theta_wrap
            df = np.pi * (1.0 - w * np.cos(np.pi * s))
            s = np.clip(s - f / np.maximum(df, 1e-4), -1.0, 1.0)
        return (0.5 * (s + 1.0)).astype(np.float32)

    def v_to_y(self, v: np.ndarray) -> np.ndarray:
        """Piecewise smooth monotonic mapping concentrating rows on the face band."""
        v_c = np.clip(v, 0.0, 1.0)
        warped_exact = v_c - 0.08 * np.sin(2.0 * np.pi * v_c) + 0.03 * np.sin(4.0 * np.pi * v_c)
        return (self.Y_TOP + (self.Y_BOTTOM - self.Y_TOP) * warped_exact).astype(np.float32)

    def y_to_v(self, y: np.ndarray) -> np.ndarray:
        """Invert v_to_y via Newton-Raphson."""
        target = np.clip((y - self.Y_TOP) / (self.Y_BOTTOM - self.Y_TOP), 0.0, 1.0)
        v = target.copy()
        for _ in range(8):
            f = v - 0.08 * np.sin(2.0 * np.pi * v) + 0.03 * np.sin(4.0 * np.pi * v) - target
            df = 1.0 - 0.16 * np.pi * np.cos(2.0 * np.pi * v) + 0.12 * np.pi * np.cos(4.0 * np.pi * v)
            v = np.clip(v - f / np.maximum(df, 0.15), 0.0, 1.0)
        return v.astype(np.float32)

    # ------------------------------------------------------------------
    # Analytic 360° anatomical bust geometry
    # ------------------------------------------------------------------
    def _build_analytic_bust(self, theta: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Construct an anatomically proportioned 3D head, neck, and shoulders bust."""
        cx, cy, cz = self.HEAD_CENTER
        sin_t = np.sin(theta)
        cos_t = np.cos(theta)

        # --- 1. Cranium & Jaw (y from -1.05 to +1.22) ---
        # Vertical normalized coordinate inside skull ellipsoid
        y_head = (y - 0.12) / 1.10
        r_cap = np.sqrt(np.clip(1.0 - np.clip(y_head, -1.0, 1.0) ** 2, 0.0, 1.0))

        # Slight narrowing toward the chin, fuller occiput at the back
        chin_taper = 1.0 - 0.24 * np.clip(-y_head, 0.0, 1.0) ** 1.35 * (0.55 + 0.45 * np.maximum(cos_t, 0.0))
        back_fullness = 1.0 + 0.14 * np.clip(-cos_t, 0.0, 1.0) * np.exp(-((y - 0.22) / 0.65) ** 2)

        rx_head = 0.80 * r_cap * chin_taper
        rz_head = 0.94 * r_cap * back_fullness * (1.0 - 0.10 * np.clip(-y_head, 0.0, 1.0))

        # Subtle sculpted ears around theta = +/- 98 deg, y in [-0.30, +0.25]
        ear_l = np.exp(-((theta - 1.72) / 0.20) ** 2 - ((y + 0.02) / 0.26) ** 2)
        ear_r = np.exp(-((theta + 1.72) / 0.20) ** 2 - ((y + 0.02) / 0.26) ** 2)
        ear_bump = 0.11 * (ear_l + ear_r)

        x_head = cx + (rx_head + ear_bump) * sin_t
        z_head = cz + rz_head * cos_t + 0.04 * np.clip(cos_t, 0.0, 1.0) * np.exp(-((y + 0.12) / 0.45) ** 2)

        # --- 2. Neck (y from -1.55 to -0.82) ---
        # Smooth anatomical cylinder centered slightly rearward
        neck_center_z = -0.34 - 0.04 * np.clip((-0.95 - y) / 0.6, 0.0, 1.0)
        neck_rx = 0.47 + 0.06 * np.clip((-1.15 - y) / 0.45, 0.0, 1.0) ** 2
        neck_rz = 0.50 + 0.04 * np.clip((-1.15 - y) / 0.45, 0.0, 1.0)
        x_neck = neck_rx * sin_t
        z_neck = neck_center_z + neck_rz * cos_t

        # --- 3. Shoulders & Upper Torso Bust (y from -2.18 to -1.35) ---
        # Smooth trapezius slope + broad elliptical shoulders + upper chest curvature
        t_sh = np.clip((-1.32 - y) / 0.78, 0.0, 1.0)
        # S-curve broadening from neck base into shoulders
        shoulder_profile = 0.5 - 0.5 * np.cos(np.pi * np.clip(t_sh * 1.18, 0.0, 1.0))
        # Subtle classical portrait-bust taper at the very bottom
        bottom_taper = 1.0 - 0.14 * np.clip((-1.95 - y) / 0.28, 0.0, 1.0) ** 2

        sh_rx = (0.50 + 1.42 * shoulder_profile) * bottom_taper
        sh_rz = (0.52 + 0.34 * shoulder_profile) * bottom_taper
        # Slight anterior chest projection & scapular back curve
        chest_z_off = -0.34 + 0.10 * shoulder_profile * np.clip(cos_t, 0.0, 1.0)
        x_sh = sh_rx * sin_t
        z_sh = chest_z_off + sh_rz * cos_t

        # --- Smooth vertical blending across Head -> Neck -> Shoulders ---
        def sigmoid(x: np.ndarray) -> np.ndarray:
            return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))

        # Under-chin transition is higher in back (nape) and lower in front (chin)
        chin_line = -0.88 + 0.18 * np.clip(-cos_t, 0.0, 1.0)
        w_head = sigmoid((y - chin_line) / 0.11)
        w_sh = sigmoid((-1.38 - y) / 0.13)
        w_neck = np.clip(1.0 - w_head - w_sh, 0.0, 1.0)
        w_sum = np.maximum(w_head + w_neck + w_sh, 1e-6)
        w_head /= w_sum
        w_neck /= w_sum
        w_sh /= w_sum

        x = w_head * x_head + w_neck * x_neck + w_sh * x_sh
        z = w_head * z_head + w_neck * z_neck + w_sh * z_sh

        # Gently round the crown pole (avoid zero-radius degenerate normals)
        crown_r = np.maximum(np.sqrt(x * x + (z - cz) ** 2), 0.04)
        pole_mask = y > 1.16
        if np.any(pole_mask):
            scale = np.where(pole_mask, np.maximum(crown_r, 0.06) / crown_r, 1.0)
            x = x * scale
            z = cz + (z - cz) * scale

        return np.stack([x, y, z], axis=-1).astype(np.float32)

    # ------------------------------------------------------------------
    # Exact MediaPipe 468-vertex canonical face rasterization onto UV grid
    # ------------------------------------------------------------------
    def _rasterize_mediapipe_face(
        self,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Project MediaPipe's 898 face triangles into (u, v) and store exact barycentrics."""
        cx, _, cz = self.HEAD_CENTER
        v_theta = np.arctan2(self.mp_verts[:, 0] - cx, self.mp_verts[:, 2] - cz)
        v_u = self.theta_to_u(v_theta)
        v_v = self.y_to_v(self.mp_verts[:, 1])

        # Pixel coordinates (col=x, row=y)
        px = v_u * self.W - 0.5
        py = v_v * self.H - 0.5

        face_mask = np.zeros((self.H, self.W), dtype=bool)
        tri_vidx = np.zeros((self.H, self.W, 3), dtype=np.int32)
        bary = np.zeros((self.H, self.W, 3), dtype=np.float32)
        mp_pos = np.zeros((self.H, self.W, 3), dtype=np.float32)
        best_z = np.full((self.H, self.W), -1e9, dtype=np.float32)

        for tri in self.mp_tris:
            i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
            x0, y0 = px[i0], py[i0]
            x1, y1 = px[i1], py[i1]
            x2, y2 = px[i2], py[i2]

            # Skip any seam-crossing triangle (shouldn't happen on front face)
            if max(abs(x0 - x1), abs(x1 - x2), abs(x2 - x0)) > self.W * 0.4:
                continue

            min_c = max(0, int(np.floor(min(x0, x1, x2))))
            max_c = min(self.W - 1, int(np.ceil(max(x0, x1, x2))))
            min_r = max(0, int(np.floor(min(y0, y1, y2))))
            max_r = min(self.H - 1, int(np.ceil(max(y0, y1, y2))))
            if min_c > max_c or min_r > max_r:
                continue

            denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            if abs(denom) < 1e-8:
                continue

            cols = np.arange(min_c, max_c + 1, dtype=np.float32)[None, :]
            rows = np.arange(min_r, max_r + 1, dtype=np.float32)[:, None]

            w0 = ((y1 - y2) * (cols - x2) + (x2 - x1) * (rows - y2)) / denom
            w1 = ((y2 - y0) * (cols - x2) + (x0 - x2) * (rows - y2)) / denom
            w2 = 1.0 - w0 - w1

            inside = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
            if not np.any(inside):
                continue

            # Front-most surface wins in case of minor lip/nostril overlap
            z_interp = (
                w0 * self.mp_verts[i0, 2]
                + w1 * self.mp_verts[i1, 2]
                + w2 * self.mp_verts[i2, 2]
            )
            sub_best = best_z[min_r : max_r + 1, min_c : max_c + 1]
            upd = inside & (z_interp > sub_best)
            if not np.any(upd):
                continue

            rr, cc = np.where(upd)
            gr = rr + min_r
            gc = cc + min_c

            ww0 = np.clip(w0[rr, cc], 0.0, 1.0)
            ww1 = np.clip(w1[rr, cc], 0.0, 1.0)
            ww2 = np.clip(w2[rr, cc], 0.0, 1.0)
            wsum = np.maximum(ww0 + ww1 + ww2, 1e-6)
            ww0 /= wsum
            ww1 /= wsum
            ww2 /= wsum

            face_mask[gr, gc] = True
            best_z[gr, gc] = z_interp[rr, cc]
            tri_vidx[gr, gc, 0] = i0
            tri_vidx[gr, gc, 1] = i1
            tri_vidx[gr, gc, 2] = i2
            bary[gr, gc, 0] = ww0
            bary[gr, gc, 1] = ww1
            bary[gr, gc, 2] = ww2
            mp_pos[gr, gc] = (
                ww0[:, None] * self.mp_verts[i0]
                + ww1[:, None] * self.mp_verts[i1]
                + ww2[:, None] * self.mp_verts[i2]
            )

        return face_mask, tri_vidx, bary, mp_pos

    def _blend_face_and_cranium(
        self,
        analytic_pos: np.ndarray,
        mp_face_pos: np.ndarray,
        face_mask: np.ndarray,
    ) -> np.ndarray:
        """Seamlessly fuse the MediaPipe face surface into the 360° analytic bust."""
        # Distance inward from face boundary -> feather over 5 pixels for C1 smoothness
        dist_in = distance_transform_edt(face_mask).astype(np.float32)
        alpha = np.clip(dist_in / 5.5, 0.0, 1.0)
        # Smoothstep
        alpha = alpha * alpha * (3.0 - 2.0 * alpha)

        # Also gently pull analytic surface just outside the face boundary toward face rim
        dist_out, nearest_idx = distance_transform_edt(~face_mask, return_indices=True)
        nearest_face = mp_face_pos[nearest_idx[0], nearest_idx[1]]
        nearest_analytic = analytic_pos[nearest_idx[0], nearest_idx[1]]
        boundary_delta = nearest_face - nearest_analytic
        outer_decay = np.exp(-((dist_out.astype(np.float32)) / 8.0) ** 2) * (~face_mask)

        blended = analytic_pos + outer_decay[..., None] * boundary_delta * 0.75
        blended = alpha[..., None] * mp_face_pos + (1.0 - alpha[..., None]) * blended

        # Mild smoothing right along the seam band (never blurring nose/eyes/lips!)
        seam_band = (dist_in > 0) & (dist_in < 5.5) | ((dist_out > 0) & (dist_out < 7.0))
        smooth_pos = np.stack(
            [gaussian_filter(blended[..., c], sigma=1.8, mode=("nearest", "wrap")) for c in range(3)],
            axis=-1,
        )
        seam_w = gaussian_filter(seam_band.astype(np.float32), sigma=1.8, mode=("nearest", "wrap")) * 0.72
        blended = (1.0 - seam_w[..., None]) * blended + seam_w[..., None] * smooth_pos
        return blended.astype(np.float32)

    def _compute_surface_frames(
        self, pos: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute tangent-aligned quaternions, outward normals, and base Gaussian scales."""
        # Circular horizontal derivative (u wraps 360°)
        dp_du = 0.5 * (np.roll(pos, -1, axis=1) - np.roll(pos, 1, axis=1))
        # Clamped vertical derivative (v goes top -> bottom)
        dp_dv = np.zeros_like(pos)
        dp_dv[1:-1] = 0.5 * (pos[2:] - pos[:-2])
        dp_dv[0] = pos[1] - pos[0]
        dp_dv[-1] = pos[-1] - pos[-2]

        du_len = np.linalg.norm(dp_du, axis=-1, keepdims=True)
        dv_len = np.linalg.norm(dp_dv, axis=-1, keepdims=True)

        t_u = dp_du / np.maximum(du_len, 1e-6)
        t_v = dp_dv / np.maximum(dv_len, 1e-6)

        # Outward normal: check orientation against radial vector from vertical axis
        normal = np.cross(t_v, t_u)
        n_len = np.linalg.norm(normal, axis=-1, keepdims=True)
        normal = normal / np.maximum(n_len, 1e-6)

        radial = pos.copy()
        radial[..., 1] = 0.0  # radial in XZ plane
        radial[..., 2] += 0.08
        flip = np.sum(normal * radial, axis=-1, keepdims=True) < 0.0
        normal = np.where(flip, -normal, normal)

        # Re-orthogonalize tangent basis [t_u, t_v_ortho, normal] with det = +1
        t_v_ortho = np.cross(normal, t_u)
        t_v_ortho = t_v_ortho / np.maximum(np.linalg.norm(t_v_ortho, axis=-1, keepdims=True), 1e-6)
        t_u_ortho = np.cross(t_v_ortho, normal)
        t_u_ortho = t_u_ortho / np.maximum(np.linalg.norm(t_u_ortho, axis=-1, keepdims=True), 1e-6)

        R = np.stack([t_u_ortho, t_v_ortho, normal], axis=-1)  # (H, W, 3, 3)
        quats = _rotation_matrices_to_quats(R)

        # Base anisotropic surfel radii: generous overlap in tangent plane, thin along normal
        sx = np.clip(0.76 * du_len[..., 0], 0.010, 0.095)
        sy = np.clip(0.76 * dv_len[..., 0], 0.010, 0.095)
        sz = np.clip(0.32 * np.minimum(sx, sy), 0.004, 0.032)
        scales = np.stack([sx, sy, sz], axis=-1).astype(np.float32)

        return normal.astype(np.float32), quats.astype(np.float32), scales

    def _build_semantic_masks(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build region IDs, classical sculptural bottom fade, and hair-zone soft mask."""
        region = np.full((self.H, self.W), REGION_HAIR_CRANIUM, dtype=np.int32)
        region[self.y_grid < -0.82] = REGION_NECK
        region[self.y_grid < -1.32] = REGION_SHOULDERS
        region[self.face_mask] = REGION_FACE

        # Sculptural museum-bust curved fade at the bottom edge (longer in front chest, slightly higher on sides)
        cut_y = -2.02 + 0.24 * (1.0 - np.clip(np.cos(self.theta_grid), 0.0, 1.0)) ** 1.3
        fade = np.clip((self.y_grid - (cut_y - 0.16)) / 0.34, 0.0, 1.0)
        fade = fade * fade * (3.0 - 2.0 * fade)

        # Soft hair zone mask (top, sides, back of cranium)
        hair_zone = (
            (~self.face_mask)
            & (self.y_grid > -0.85)
            & ((self.y_grid > 0.45) | (np.abs(self.theta_grid) > 0.95))
        ).astype(np.float32)
        hair_zone = gaussian_filter(hair_zone, sigma=2.5, mode=("nearest", "wrap"))
        return region, fade.astype(np.float32), hair_zone.astype(np.float32)

    def _build_expression_basis(self) -> np.ndarray:
        """Build (E, H, W, 3) smooth Gaussian displacement basis for live facial puppeteering."""
        E = len(EXPR_NAMES)
        basis = np.zeros((E, self.H, self.W, 3), dtype=np.float32)
        pos = self.base_pos  # unshifted MediaPipe units

        def landmark_center(indices: list[int]) -> np.ndarray:
            return self.mp_verts[indices].mean(axis=0)

        def radial_weight(center: np.ndarray, rx: float, ry: float, rz: float = 0.65) -> np.ndarray:
            d = pos - center[None, None, :]
            w = np.exp(-((d[..., 0] / rx) ** 2 + (d[..., 1] / ry) ** 2 + (d[..., 2] / rz) ** 2))
            return w * self.face_mask.astype(np.float32)

        idx = {name: i for i, name in enumerate(EXPR_NAMES)}

        # 1. jawOpen: hinge lower jaw, chin, lower lip, and upper neck downward/backward
        chin_c = landmark_center(_MP_LOWER_LIP_JAW)
        w_jaw = np.clip((-0.36 - pos[..., 1]) / 0.58, 0.0, 1.0) * np.exp(-((pos[..., 0] / 0.80) ** 2))
        w_jaw *= np.clip((pos[..., 2] + 0.20) / 0.55, 0.0, 1.0) * np.clip((pos[..., 1] + 1.25) / 0.40, 0.0, 1.0)
        basis[idx["jawOpen"], :, :, 1] = -0.22 * w_jaw
        basis[idx["jawOpen"], :, :, 2] = -0.055 * w_jaw

        # 2. Eye blinks (upper lid drops down toward lower lid)
        l_up = landmark_center(_MP_LEFT_EYE_UPPER)
        r_up = landmark_center(_MP_RIGHT_EYE_UPPER)
        w_le = radial_weight(l_up, 0.24, 0.13, 0.40)
        w_re = radial_weight(r_up, 0.24, 0.13, 0.40)
        basis[idx["eyeBlinkLeft"], :, :, 1] = -0.105 * w_le
        basis[idx["eyeBlinkRight"], :, :, 1] = -0.105 * w_re

        # 3. Smiles & Frowns at mouth corners
        mc_l = landmark_center(_MP_MOUTH_CORNER_L)
        mc_r = landmark_center(_MP_MOUTH_CORNER_R)
        w_ml = radial_weight(mc_l, 0.26, 0.22, 0.45)
        w_mr = radial_weight(mc_r, 0.26, 0.22, 0.45)
        basis[idx["mouthSmileLeft"], :, :, 0] = -0.085 * w_ml
        basis[idx["mouthSmileLeft"], :, :, 1] = 0.095 * w_ml
        basis[idx["mouthSmileLeft"], :, :, 2] = -0.04 * w_ml
        basis[idx["mouthSmileRight"], :, :, 0] = 0.085 * w_mr
        basis[idx["mouthSmileRight"], :, :, 1] = 0.095 * w_mr
        basis[idx["mouthSmileRight"], :, :, 2] = -0.04 * w_mr

        basis[idx["mouthFrownLeft"], :, :, 1] = -0.085 * w_ml
        basis[idx["mouthFrownRight"], :, :, 1] = -0.085 * w_mr

        # 4. Mouth pucker (lips push forward and inward)
        mouth_c = 0.5 * (landmark_center(_MP_UPPER_LIP) + landmark_center(_MP_LOWER_LIP_JAW[:4]))
        w_mp = radial_weight(mouth_c, 0.30, 0.20, 0.45)
        basis[idx["mouthPucker"], :, :, 0] = -0.16 * (pos[..., 0] - mouth_c[0]) * w_mp
        basis[idx["mouthPucker"], :, :, 2] = 0.095 * w_mp

        # 5. Eyebrow motion
        bl_c = landmark_center(_MP_LEFT_BROW)
        br_c = landmark_center(_MP_RIGHT_BROW)
        bi_c = landmark_center(_MP_INNER_BROW)
        w_bl = radial_weight(bl_c, 0.30, 0.17, 0.45)
        w_br = radial_weight(br_c, 0.30, 0.17, 0.45)
        w_bi = radial_weight(bi_c, 0.28, 0.18, 0.45)

        basis[idx["browInnerUp"], :, :, 1] = 0.095 * w_bi
        basis[idx["browOuterUpLeft"], :, :, 1] = 0.090 * w_bl
        basis[idx["browOuterUpRight"], :, :, 1] = 0.090 * w_br
        basis[idx["browDownLeft"], :, :, 1] = -0.085 * w_bl
        basis[idx["browDownRight"], :, :, 1] = -0.085 * w_br

        # Smooth spatially to prevent any sharp kinks
        for e in range(E):
            for c in range(3):
                basis[e, :, :, c] = gaussian_filter(basis[e, :, :, c], sigma=1.2, mode=("nearest", "wrap"))
        return basis

    def _init_aura_anchors(self) -> None:
        """Deterministic sampling of peripheral halo Gaussians around the head/shoulders."""
        rng = np.random.default_rng(4207)
        # Prefer hair, silhouette, and upper shoulders for ethereal luminous particles
        weights = (0.25 + 1.4 * self.hair_zone + 0.6 * (self.region_id == REGION_SHOULDERS)) * self.bust_fade
        probs = weights.reshape(-1)
        probs = probs / np.maximum(probs.sum(), 1e-8)

        flat_idx = rng.choice(self.H * self.W, size=self.aura_count, replace=True, p=probs)
        self.aura_rows = (flat_idx // self.W).astype(np.int64)
        self.aura_cols = (flat_idx % self.W).astype(np.int64)
        self.aura_phases = rng.uniform(0.0, 2.0 * np.pi, size=(self.aura_count, 3)).astype(np.float32)
        self.aura_radial = rng.uniform(0.05, 0.28, size=(self.aura_count,)).astype(np.float32)
        self.aura_size = rng.uniform(0.012, 0.036, size=(self.aura_count,)).astype(np.float32)

    # ------------------------------------------------------------------
    # Torch GPU buffers & Decoding Atlas -> Explicit 3D Gaussians
    # ------------------------------------------------------------------
    def _get_torch_buffers(self, device: torch.device) -> Dict[str, torch.Tensor]:
        key = str(device)
        if key not in self._torch_cache:
            self._torch_cache[key] = {
                "base_pos": torch.from_numpy(self.base_pos_centered).to(device),
                "base_normals": torch.from_numpy(self.base_normals).to(device),
                "base_quats": torch.from_numpy(self.base_quats).to(device),
                "base_scales": torch.from_numpy(self.base_scales).to(device),
                "bust_fade": torch.from_numpy(self.bust_fade).to(device),
                "hair_zone": torch.from_numpy(self.hair_zone).to(device),
                "expr_basis": torch.from_numpy(self.expr_basis).to(device),
                "aura_rows": torch.from_numpy(self.aura_rows).to(device),
                "aura_cols": torch.from_numpy(self.aura_cols).to(device),
                "aura_phases": torch.from_numpy(self.aura_phases).to(device),
                "aura_radial": torch.from_numpy(self.aura_radial).to(device),
                "aura_size": torch.from_numpy(self.aura_size).to(device),
                "y_grid": torch.from_numpy(self.y_grid).to(device),
            }
        return self._torch_cache[key]

    def decode_atlas(
        self,
        atlas: torch.Tensor,
        *,
        head_euler_rad: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        expr_weights: torch.Tensor | None = None,
        breath_phase: float = 0.0,
        diffusion_energy: float = 0.0,
        time_sec: float = 0.0,
        splat_scale_mult: float = 1.28,
        include_aura: bool = True,
    ) -> GaussianCloud:
        """Decode a [10, H, W] UV-Gaussian Atlas into live animated 3D Gaussians.

        Args:
            atlas: Tensor of shape (10, H, W) or (1, 10, H, W) in roughly [-1, 1].
            head_euler_rad: (pitch, yaw, roll) head rotation for Living Mirror mode.
            expr_weights: Optional (E,) expression blendshape intensities in [0, 1].
            breath_phase: Continuous phase for subtle chest/shoulder breathing.
            diffusion_energy: [0, 1] glow/turbulence intensity during reverse diffusion.
            time_sec: Wall-clock time for subtle organic shimmer.
            splat_scale_mult: Multiplier on Gaussian radii for watertight overlap.
            include_aura: Whether to append peripheral holographic aura Gaussians.
        """
        if atlas.ndim == 4:
            atlas = atlas[0]
        device = atlas.device
        buf = self._get_torch_buffers(device)

        # Unpack 10 normalized channels
        dxyz = torch.tanh(atlas[0:3]).permute(1, 2, 0) * self.max_displacement  # (H, W, 3)
        rgb = torch.clamp(0.5 * (atlas[3:6] + 1.0), 0.0, 1.0).permute(1, 2, 0)  # (H, W, 3)
        log_s = torch.clamp(atlas[6:9], -1.2, 1.2).permute(1, 2, 0) * 0.55      # (H, W, 3)
        opac_raw = torch.clamp(0.5 * (atlas[9] + 1.0), 0.0, 1.0)                # (H, W)

        pos = buf["base_pos"] + dxyz
        scales = buf["base_scales"] * torch.exp(log_s) * float(splat_scale_mult)
        opacities = opac_raw * buf["bust_fade"]
        normals = buf["base_normals"]
        quats = buf["base_quats"]

        # Real-time Living Mirror facial expression deformation
        if expr_weights is not None:
            ew = expr_weights.to(device=device, dtype=pos.dtype)
            expr_disp = torch.einsum("e,ehwc->hwc", ew, buf["expr_basis"])
            pos = pos + expr_disp

        # Subtle organic breathing in shoulders/chest
        shoulder_w = torch.clamp((-1.05 - buf["y_grid"]) / 0.85, 0.0, 1.0)
        breath = float(np.sin(breath_phase)) * 0.028
        pos = pos.clone()
        pos[..., 1] = pos[..., 1] + breath * shoulder_w
        pos[..., 2] = pos[..., 2] + breath * 0.7 * shoulder_w

        # Head rotation smoothly articulated above neck pivot (so shoulders stay grounded!)
        pitch, yaw, roll = head_euler_rad
        if abs(pitch) + abs(yaw) + abs(roll) > 1e-4:
            # Smooth weight: 1.0 on head, transitioning smoothly to 0.15 on shoulders
            head_w = torch.sigmoid((buf["y_grid"] + 1.18) / 0.24) * 0.90 + 0.10
            pivot = torch.tensor([0.0, -0.78, -0.18], device=device, dtype=pos.dtype)

            # Build per-vertex weighted rotation via small-angle/Rodrigues around neck pivot
            cp, sp = np.cos(pitch), np.sin(pitch)
            cy, sy = np.cos(yaw), np.sin(yaw)
            cr, sr = np.cos(roll), np.sin(roll)
            Rx = torch.tensor([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], device=device, dtype=pos.dtype)
            Ry = torch.tensor([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], device=device, dtype=pos.dtype)
            Rz = torch.tensor([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]], device=device, dtype=pos.dtype)
            R_full = Ry @ Rx @ Rz  # (3, 3)

            rel = pos - pivot
            rot_rel = torch.einsum("ij,hwj->hwi", R_full, rel)
            pos = pivot + (1.0 - head_w[..., None]) * rel + head_w[..., None] * rot_rel

            # Rotate normals and Gaussian orientations coherently
            rot_n = torch.einsum("ij,hwj->hwi", R_full, normals)
            normals = (1.0 - head_w[..., None]) * normals + head_w[..., None] * rot_n
            normals = normals / torch.clamp(torch.norm(normals, dim=-1, keepdim=True), min=1e-6)

            # Approximate quaternion rotation for head splats
            q_head = _rotation_matrices_to_quats_torch(R_full.unsqueeze(0))[0]  # (4,)
            q_ident = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device, dtype=pos.dtype)
            q_lerp = (1.0 - head_w[..., None]) * q_ident + head_w[..., None] * q_head
            q_lerp = q_lerp / torch.clamp(torch.norm(q_lerp, dim=-1, keepdim=True), min=1e-6)
            quats = _quat_mul(q_lerp, quats)

        # Living diffusion turbulence: during reverse diffusion, splats breathe outward & shimmer
        if diffusion_energy > 1e-3:
            e = float(diffusion_energy)
            phases = (
                pos[..., 0] * 5.2 + time_sec * 3.8,
                pos[..., 1] * 6.1 - time_sec * 2.9,
                pos[..., 2] * 5.5 + time_sec * 4.3,
            )
            swirl = torch.stack(
                [torch.sin(phases[1]), torch.cos(phases[2]), torch.sin(phases[0])],
                dim=-1,
            )
            pos = pos + swirl * (0.045 * e) + normals * (0.03 * e * (0.4 + 0.6 * buf["hair_zone"])[..., None])
            # Slight pearl-cyan luminous lift during mutation
            glow_tint = torch.tensor([0.78, 0.94, 1.0], device=device, dtype=rgb.dtype)
            rgb = torch.clamp(rgb * (1.0 - 0.18 * e) + glow_tint * (0.22 * e), 0.0, 1.0)

        means_flat = pos.reshape(-1, 3)
        scales_flat = scales.reshape(-1, 3)
        quats_flat = quats.reshape(-1, 4)
        colors_flat = rgb.reshape(-1, 3)
        opacs_flat = opacities.reshape(-1)
        normals_flat = normals.reshape(-1, 3)

        if include_aura and self.aura_count > 0:
            ar = buf["aura_rows"]
            ac = buf["aura_cols"]
            a_pos = pos[ar, ac]
            a_n = normals[ar, ac]
            a_col = rgb[ar, ac]
            a_op = opacities[ar, ac]
            ph = buf["aura_phases"]

            drift_amp = 0.035 + 0.14 * float(diffusion_energy)
            orbit = torch.stack(
                [
                    torch.sin(time_sec * 1.1 + ph[:, 0]),
                    torch.cos(time_sec * 0.9 + ph[:, 1]) * 0.8 + 0.25,
                    torch.sin(time_sec * 1.3 + ph[:, 2]),
                ],
                dim=-1,
            )
            radial_dist = buf["aura_radial"][:, None] * (0.55 + 1.45 * float(diffusion_energy))
            aura_means = a_pos + a_n * radial_dist + orbit * drift_amp

            s_val = buf["aura_size"] * (0.85 + 0.75 * float(diffusion_energy))
            aura_scales = s_val[:, None].expand(-1, 3)
            aura_quats = torch.zeros((self.aura_count, 4), device=device, dtype=pos.dtype)
            aura_quats[:, 0] = 1.0

            tint = torch.tensor([0.72, 0.92, 1.0], device=device, dtype=rgb.dtype)
            aura_colors = torch.clamp(0.55 * a_col + 0.45 * tint, 0.0, 1.0)
            aura_opacs = a_op * (0.09 + 0.34 * float(diffusion_energy))

            means_flat = torch.cat([means_flat, aura_means], dim=0)
            scales_flat = torch.cat([scales_flat, aura_scales], dim=0)
            quats_flat = torch.cat([quats_flat, aura_quats], dim=0)
            colors_flat = torch.cat([colors_flat, aura_colors], dim=0)
            opacs_flat = torch.cat([opacs_flat, aura_opacs], dim=0)
            normals_flat = torch.cat([normals_flat, a_n], dim=0)

        return GaussianCloud(
            means=means_flat,
            scales=scales_flat,
            quats=quats_flat,
            colors=colors_flat,
            opacities=opacs_flat,
            normals=normals_flat,
        )


def _quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Hamilton product of unit quaternions (..., 4) in (w, x, y, z) convention."""
    w1, x1, y1, z1 = q1.unbind(dim=-1)
    w2, x2, y2, z2 = q2.unbind(dim=-1)
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )
