"""Procedural diverse 3D human bust UV-Gaussian generator for prior warm-start & demo visitors.

Synthesizes anatomically coherent, visually sculptural 3D human portraits directly in
the canonical [10, H, W] UV-Gaussian Atlas format — covering diverse skin tones, bone
structures, eyes, brows, lip tones, hairstyles (short, wavy, curly halo, sleek, bald),
and minimalist garments.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter
import torch

from mirror.geometry.canonical_bust import CanonicalBustTemplate


@dataclass
class SyntheticVisitor:
    name: str
    atlas: torch.Tensor        # (10, H, W) float32 in [-1, 1]
    confidence: torch.Tensor   # (1, H, W) float32
    preview_rgb: np.ndarray    # (128, 128, 3) uint8


class ProceduralBustGenerator:
    """Generates rich canonical 3D Gaussian human busts for prior bootstrapping and simulation."""

    def __init__(self, template: CanonicalBustTemplate) -> None:
        self.template = template
        self._precompute_feature_masks()

    def _precompute_feature_masks(self) -> None:
        tpl = self.template
        pos = tpl.base_pos  # unshifted MediaPipe units (H, W, 3)

        def lm_center(indices: list[int]) -> np.ndarray:
            return tpl.mp_verts[indices].mean(axis=0)

        def gauss3d(center: np.ndarray, rx: float, ry: float, rz: float = 0.6) -> np.ndarray:
            d = pos - center[None, None, :]
            return np.exp(-((d[..., 0] / rx) ** 2 + (d[..., 1] / ry) ** 2 + (d[..., 2] / rz) ** 2)).astype(np.float32)

        # Exact anatomical anchors derived directly from canonical_face_model.obj
        self.c_eye_l = lm_center([33, 133, 159, 145])
        self.c_eye_r = lm_center([362, 263, 386, 374])
        self.c_brow_l = lm_center([70, 63, 105, 66, 107])
        self.c_brow_r = lm_center([300, 293, 334, 296, 336])
        self.c_nose_tip = tpl.mp_verts[1]
        self.c_nose_bridge = lm_center([6, 168, 197, 195])
        self.c_lips = lm_center([0, 13, 14, 17, 61, 291])
        self.c_cheek_l = lm_center([50, 101, 118, 123, 205])
        self.c_cheek_r = lm_center([280, 330, 347, 352, 425])
        self.c_chin = tpl.mp_verts[152]

        fm = tpl.face_mask.astype(np.float32)
        self.m_eye_l = gauss3d(self.c_eye_l, 0.16, 0.085, 0.40) * fm
        self.m_eye_r = gauss3d(self.c_eye_r, 0.16, 0.085, 0.40) * fm
        self.m_iris_l = gauss3d(self.c_eye_l, 0.075, 0.068, 0.35) * fm
        self.m_iris_r = gauss3d(self.c_eye_r, 0.075, 0.068, 0.35) * fm
        self.m_pupil_l = gauss3d(self.c_eye_l, 0.036, 0.036, 0.30) * fm
        self.m_pupil_r = gauss3d(self.c_eye_r, 0.036, 0.036, 0.30) * fm
        self.m_eye_socket = (
            gauss3d(self.c_eye_l, 0.25, 0.16, 0.45) + gauss3d(self.c_eye_r, 0.25, 0.16, 0.45)
        ) * fm

        self.m_brow = (
            gauss3d(self.c_brow_l, 0.24, 0.055, 0.42) + gauss3d(self.c_brow_r, 0.24, 0.055, 0.42)
        ) * fm
        self.m_nose = (
            gauss3d(self.c_nose_tip, 0.17, 0.16, 0.50) + 0.7 * gauss3d(self.c_nose_bridge, 0.11, 0.28, 0.45)
        ) * fm
        self.m_lips = gauss3d(self.c_lips, 0.28, 0.10, 0.42) * fm
        self.m_lip_line = gauss3d(self.c_lips + np.array([0.0, 0.01, 0.0], dtype=np.float32), 0.26, 0.025, 0.38) * fm
        self.m_cheeks = (
            gauss3d(self.c_cheek_l, 0.30, 0.26, 0.50) + gauss3d(self.c_cheek_r, 0.30, 0.26, 0.50)
        ) * fm
        self.m_chin = gauss3d(self.c_chin, 0.30, 0.22, 0.50) * fm
        self.m_jaw = np.clip((-0.30 - pos[..., 1]) / 0.65, 0.0, 1.0) * (pos[..., 1] > -1.05).astype(np.float32)

        # Neck/collar garment mask
        self.m_garment = np.clip((-1.32 - tpl.y_grid) / 0.18, 0.0, 1.0).astype(np.float32)

    def sample(
        self,
        seed: Optional[int] = None,
        device: Optional[torch.device] = None,
        ethereal_seed: bool = False,
    ) -> SyntheticVisitor:
        """Sample a single diverse 3D bust atlas."""
        rng = np.random.default_rng(seed)
        tpl = self.template
        H, W = tpl.H, tpl.W

        if ethereal_seed:
            # Visitor #0: Luminous sculptural alabaster/opalescent collective archetype awaiting visitors
            skin_base = np.array([0.62, 0.67, 0.74], dtype=np.float32)
            hair_col = np.array([0.26, 0.34, 0.44], dtype=np.float32)
            iris_col = np.array([0.22, 0.56, 0.76], dtype=np.float32)
            lip_tint = np.array([0.48, 0.52, 0.60], dtype=np.float32)
            garment_col = np.array([0.16, 0.20, 0.28], dtype=np.float32)
            hair_style = "wavy"
            name = "Archetype-0"
        else:
            # Diverse human skin tones spanning Fitzpatrick I–VI
            skin_palette = np.array(
                [
                    [0.92, 0.78, 0.70],
                    [0.87, 0.71, 0.59],
                    [0.80, 0.62, 0.48],
                    [0.70, 0.51, 0.37],
                    [0.56, 0.38, 0.26],
                    [0.42, 0.27, 0.19],
                    [0.30, 0.19, 0.14],
                ],
                dtype=np.float32,
            )
            i0 = int(rng.integers(0, len(skin_palette) - 1))
            t_s = float(rng.uniform(0.0, 1.0))
            skin_base = (1.0 - t_s) * skin_palette[i0] + t_s * skin_palette[i0 + 1]
            skin_base = np.clip(skin_base + rng.uniform(-0.04, 0.04, size=3).astype(np.float32), 0.18, 0.96)

            hair_palette = np.array(
                [
                    [0.08, 0.07, 0.07],  # jet black
                    [0.18, 0.12, 0.09],  # espresso
                    [0.34, 0.21, 0.13],  # chestnut
                    [0.54, 0.36, 0.18],  # auburn/copper
                    [0.74, 0.62, 0.38],  # warm blonde
                    [0.72, 0.74, 0.77],  # silver/white
                    [0.24, 0.16, 0.32],  # dyed plum
                    [0.16, 0.30, 0.36],  # dyed teal
                ],
                dtype=np.float32,
            )
            hair_col = hair_palette[int(rng.integers(0, len(hair_palette)))]
            hair_col = np.clip(hair_col + rng.uniform(-0.04, 0.04, size=3).astype(np.float32), 0.04, 0.92)

            iris_palette = np.array(
                [
                    [0.18, 0.12, 0.08],
                    [0.36, 0.24, 0.12],
                    [0.26, 0.42, 0.28],
                    [0.22, 0.44, 0.62],
                    [0.38, 0.44, 0.48],
                ],
                dtype=np.float32,
            )
            iris_col = iris_palette[int(rng.integers(0, len(iris_palette)))]
            lip_tint = np.clip(
                skin_base * np.array([0.86, 0.62, 0.60], dtype=np.float32) + np.array([0.14, 0.04, 0.06], dtype=np.float32),
                0.15,
                0.90,
            )
            garment_col = rng.uniform(0.10, 0.48, size=3).astype(np.float32)
            hair_style = str(rng.choice(["short", "wavy", "curly", "bob", "bald"]))
            name = f"Visitor-{int(rng.integers(100, 999))}"

        # --- Base Skin Shading with soft natural directional & ambient occlusion lighting ---
        n_y = tpl.base_normals[..., 1]
        n_z = tpl.base_normals[..., 2]
        soft_shade = 0.84 + 0.16 * np.clip(0.55 * n_y + 0.65 * n_z + 0.25, 0.0, 1.0)
        # Subtle under-chin & eye-socket AO
        ao = 1.0 - 0.18 * self.m_eye_socket - 0.14 * np.exp(-((tpl.y_grid + 0.96) / 0.16) ** 2)
        rgb = skin_base[None, None, :] * (soft_shade * ao)[..., None]

        # Subtle cheek warmth & freckles/skin variation
        blush = np.array([0.10, -0.02, -0.02], dtype=np.float32) * (0.3 if ethereal_seed else float(rng.uniform(0.25, 0.9)))
        rgb = rgb + self.m_cheeks[..., None] * blush[None, None, :]

        # Eyebrows
        brow_col = 0.72 * hair_col + 0.28 * skin_base * 0.5
        brow_w = np.clip(self.m_brow * (0.75 if ethereal_seed else float(rng.uniform(0.65, 1.05))), 0.0, 0.92)
        rgb = (1.0 - brow_w[..., None]) * rgb + brow_w[..., None] * brow_col[None, None, :]

        # Eyes: sclera + iris + pupil + subtle specular glint
        sclera_col = np.array([0.92, 0.92, 0.93], dtype=np.float32)
        m_eye = np.clip(self.m_eye_l + self.m_eye_r, 0.0, 1.0)
        m_iris = np.clip(self.m_iris_l + self.m_iris_r, 0.0, 1.0)
        m_pupil = np.clip(self.m_pupil_l + self.m_pupil_r, 0.0, 1.0)
        rgb = (1.0 - 0.85 * m_eye[..., None]) * rgb + 0.85 * m_eye[..., None] * sclera_col[None, None, :]
        rgb = (1.0 - 0.90 * m_iris[..., None]) * rgb + 0.90 * m_iris[..., None] * iris_col[None, None, :]
        rgb = (1.0 - 0.95 * m_pupil[..., None]) * rgb + 0.95 * m_pupil[..., None] * np.array([0.04, 0.04, 0.05], dtype=np.float32)

        # Lips & mouth crease
        rgb = (1.0 - 0.78 * self.m_lips[..., None]) * rgb + 0.78 * self.m_lips[..., None] * lip_tint[None, None, :]
        rgb = rgb * (1.0 - 0.42 * self.m_lip_line[..., None])

        # --- Structural 3D Displacement (unique facial bone geometry!) ---
        dxyz = np.zeros((H, W, 3), dtype=np.float32)
        if not ethereal_seed:
            nose_proj = float(rng.uniform(-0.08, 0.12))
            cheek_prom = float(rng.uniform(-0.06, 0.09))
            jaw_width = float(rng.uniform(-0.09, 0.10))
            chin_proj = float(rng.uniform(-0.07, 0.08))
            head_stretch = float(rng.uniform(-0.05, 0.06))
        else:
            nose_proj, cheek_prom, jaw_width, chin_proj, head_stretch = 0.02, 0.02, 0.0, 0.0, 0.0

        dxyz[..., 2] += self.m_nose * nose_proj + self.m_chin * chin_proj
        dxyz += tpl.base_normals * (self.m_cheeks * cheek_prom)[..., None]
        dxyz[..., 0] += np.sign(tpl.base_pos[..., 0]) * self.m_jaw * jaw_width
        dxyz[..., 1] += tpl.y_grid * head_stretch * 0.4

        # --- Hair Mask, Volume & Strand Texture ---
        theta = tpl.theta_grid
        y = tpl.y_grid
        # Hairline dips slightly on temples, rises on forehead, extends down on back
        forehead_line = 0.56 + (0.0 if ethereal_seed else float(rng.uniform(-0.10, 0.12)))
        back_drop = -0.82 if hair_style in ("short", "bald") else (-1.35 if hair_style == "bob" else -1.62)
        side_drop = -0.15 if hair_style == "short" else (-0.85 if hair_style == "bob" else -1.20)

        front_factor = np.clip(np.cos(theta), 0.0, 1.0)
        back_factor = np.clip(-np.cos(theta), 0.0, 1.0)
        side_factor = np.abs(np.sin(theta))
        hair_bottom = forehead_line * front_factor + back_drop * back_factor + side_drop * (side_factor ** 2) * (1.0 - front_factor)

        hair_mask = ((y > hair_bottom) & (~tpl.face_mask)).astype(np.float32)
        # Keep slight fringe on upper forehead for wavy/bob styles
        if hair_style in ("wavy", "bob"):
            fringe = ((y > forehead_line + 0.08) & (np.abs(theta) < 0.9)).astype(np.float32)
            hair_mask = np.maximum(hair_mask, fringe * 0.85)
        hair_mask = gaussian_filter(hair_mask, sigma=1.8, mode=("nearest", "wrap"))

        if hair_style == "bald":
            hair_mask *= 0.05
            hair_vol = np.zeros((H, W), dtype=np.float32)
        elif hair_style == "short":
            hair_vol = 0.07 * hair_mask
        elif hair_style == "wavy":
            wave = 1.0 + 0.25 * np.sin(theta * 7.0 + y * 5.0)
            hair_vol = 0.14 * hair_mask * wave
        elif hair_style == "bob":
            hair_vol = 0.16 * hair_mask * (0.85 + 0.35 * side_factor)
        else:  # curly halo
            curl = 1.0 + 0.30 * np.sin(theta * 15.0) * np.cos(y * 14.0)
            hair_vol = 0.25 * hair_mask * curl

        # Hair strand luminance variation
        strand_freq = 44.0 if hair_style != "curly" else 26.0
        strand = 0.88 + 0.22 * np.sin(tpl.u_grid * strand_freq + 1.4 * np.sin(y * 6.0))
        hair_shaded = np.clip(hair_col[None, None, :] * (strand * soft_shade)[..., None], 0.03, 0.96)
        rgb = (1.0 - hair_mask[..., None]) * rgb + hair_mask[..., None] * hair_shaded
        dxyz += tpl.base_normals * hair_vol[..., None]

        # --- Shoulders / Garment ---
        collar_cut = -1.36 + 0.16 * np.clip(np.cos(theta), 0.0, 1.0) ** 2
        garment_m = np.clip((collar_cut - y) / 0.12, 0.0, 1.0).astype(np.float32)
        garment_m = gaussian_filter(garment_m, sigma=1.2, mode=("nearest", "wrap"))
        # Hair draping over back shoulders stays on top of garment
        garment_vis = garment_m * (1.0 - 0.85 * hair_mask)
        garment_shaded = np.clip(garment_col[None, None, :] * soft_shade[..., None], 0.04, 0.95)
        rgb = (1.0 - garment_vis[..., None]) * rgb + garment_vis[..., None] * garment_shaded
        dxyz += tpl.base_normals * (0.04 * garment_vis)[..., None]

        # --- Gaussian Scales & Opacity ---
        log_scale = np.zeros((H, W, 3), dtype=np.float32)
        log_scale[..., 0] = 0.26 * hair_mask - 0.06 * tpl.face_mask.astype(np.float32)
        log_scale[..., 1] = 0.26 * hair_mask - 0.06 * tpl.face_mask.astype(np.float32)
        log_scale[..., 2] = 0.42 * hair_mask - 0.10 * tpl.face_mask.astype(np.float32)
        opacity = np.full((H, W), 0.96, dtype=np.float32)
        opacity = np.where(hair_mask > 0.25, 0.90, opacity)

        # Normalize into [-1, 1] 10-channel UV-Gaussian Atlas
        dxyz_norm = np.clip(dxyz / tpl.max_displacement, -1.0, 1.0)
        rgb_norm = np.clip(rgb * 2.0 - 1.0, -1.0, 1.0)
        lscale_norm = np.clip(log_scale, -1.0, 1.0)
        opac_norm = np.clip(opacity * 2.0 - 1.0, -1.0, 1.0)

        atlas_np = np.concatenate(
            [
                dxyz_norm.transpose(2, 0, 1),
                rgb_norm.transpose(2, 0, 1),
                lscale_norm.transpose(2, 0, 1),
                opac_norm[None, :, :],
            ],
            axis=0,
        ).astype(np.float32)
        conf_np = np.ones((1, H, W), dtype=np.float32)

        # Thumbnail cropped around front face UV region
        c0, c1 = int(W * 0.22), int(W * 0.78)
        r0, r1 = int(H * 0.08), int(H * 0.68)
        thumb = np.clip(rgb[r0:r1, c0:c1] * 255.0, 0, 255).astype(np.uint8)
        import cv2
        thumb = cv2.resize(thumb, (128, 128), interpolation=cv2.INTER_AREA)

        dev = device if device is not None else torch.device("cpu")
        return SyntheticVisitor(
            name=name,
            atlas=torch.from_numpy(atlas_np).to(dev),
            confidence=torch.from_numpy(conf_np).to(dev),
            preview_rgb=thumb,
        )

    def sample_batch(self, batch_size: int, device: torch.device) -> torch.Tensor:
        atlases = [self.sample(device=device).atlas for _ in range(batch_size)]
        return torch.stack(atlases, dim=0)
