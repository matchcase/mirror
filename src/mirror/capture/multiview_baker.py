"""Self-calibrating 1–3 camera multi-view 3D UV-Gaussian Baker.

Fuses simultaneous observations from 1, 2, or 3 arbitrary cameras inside the
installation into a single canonical [10, H, W] UV-Gaussian Attribute Atlas
without manual checkerboard calibration:
  1. Per-camera pinhole pose solved directly from 468 3D-to-2D MediaPipe face landmarks.
  2. Face interior warped via exact barycentric triangle correspondence so pupils,
     brows, nose, and mouth align sub-pixel across every visitor.
  3. Cranium, hair, ears, neck, and shoulders projected via the solved camera pose,
     volumetrically sculpted with metric-aligned Depth-Anything-V2 depth + hair silhouette
     expansion from multiclass segmentation.
  4. Multi-camera exposure harmonization + cosine viewing-angle weighted fusion +
     seamless 360° back-of-head hair/neck completion.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
import torch

from mirror.capture.perception import (
    FaceObservation,
    SEG_BACKGROUND,
    SEG_BODY_SKIN,
    SEG_CLOTHES,
    SEG_FACE_SKIN,
    SEG_HAIR,
    SEG_OTHERS,
)
from mirror.geometry.canonical_bust import CanonicalBustTemplate


@dataclass
class VisitorCapture:
    """Canonicalized 3D UV-Gaussian capture of a gallery visitor."""

    atlas: torch.Tensor            # (10, H, W) float32 normalized in [-1, 1]
    confidence: torch.Tensor       # (1, H, W) float32 observation confidence in [0, 1]
    preview_rgb: np.ndarray        # (160, 160, 3) uint8 portrait thumbnail for gallery memory
    num_views_fused: int


def _solve_camera_pose(
    canonical_verts_cm: np.ndarray,
    landmarks_2d: np.ndarray,
    img_w: int,
    img_h: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve camera intrinsics K and extrinsics (R, t) from 468 canonical 3D-2D correspondences."""
    f = float(max(img_w, img_h)) * 0.95
    K = np.array([[f, 0.0, img_w * 0.5], [0.0, f, img_h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.zeros((4, 1), dtype=np.float64)

    # Use stable rigid facial landmarks (bridge of nose, eye corners, temples, brow ridge, chin)
    rigid_idx = np.array(
        [1, 4, 6, 9, 10, 33, 61, 133, 152, 168, 197, 234, 263, 291, 362, 454, 127, 356, 70, 300],
        dtype=np.int32,
    )
    obj_pts = canonical_verts_cm[rigid_idx].astype(np.float64)
    img_pts = landmarks_2d[rigid_idx].astype(np.float64)

    # Solve globally with SQPNP (avoids flipped/behind-camera local minima) and refine with LM
    ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist, flags=cv2.SOLVEPNP_SQPNP)
    if not ok or tvec[2, 0] <= 1.0:
        rvec_init = np.array([[np.pi], [0.0], [0.0]], dtype=np.float64)
        tvec_init = np.array([[0.0], [0.0], [55.0]], dtype=np.float64)
        ok, rvec, tvec = cv2.solvePnP(
            obj_pts,
            img_pts,
            K,
            dist,
            rvec=rvec_init,
            tvec=tvec_init,
            useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
    if not ok or tvec[2, 0] <= 1.0:
        # Canonical +Y up / +Z forward -> OpenCV +Y down / +Z away is diag(1, -1, -1)
        R = np.diag([1.0, -1.0, -1.0]).astype(np.float32)
        t = np.array([0.0, 0.0, 55.0], dtype=np.float32)
        return K.astype(np.float32), R, t

    rvec, tvec = cv2.solvePnPRefineLM(obj_pts, img_pts, K, dist, rvec, tvec)
    R, _ = cv2.Rodrigues(rvec)
    return K.astype(np.float32), R.astype(np.float32), tvec.reshape(3).astype(np.float32)


def _procrustes_face_displacement(
    template: CanonicalBustTemplate,
    obs: FaceObservation,
) -> np.ndarray:
    """Estimate individual 3D facial geometry offset (dxyz) from observed 468 landmarks."""
    # MediaPipe landmarks_3d are in image-normalized (x, y, z) where z is scaled like x
    H, W = obs.rgb.shape[:2]
    aspect = float(H) / max(float(W), 1.0)
    pts = obs.landmarks_3d.copy()
    pts[:, 0] = (pts[:, 0] - 0.5)
    pts[:, 1] = -(pts[:, 1] - 0.5) * aspect
    pts[:, 2] = -pts[:, 2]

    src = pts.astype(np.float64)
    dst = template.mp_verts.astype(np.float64)  # bust units

    # Similarity alignment (Kabsch) from observed 3D landmarks -> canonical face mesh
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_c = src - src_mean
    dst_c = dst - dst_mean

    H_cov = src_c.T @ dst_c
    U, S, Vt = np.linalg.svd(H_cov)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    denom = float(np.sum(src_c ** 2)) + 1e-8
    scale = float(np.sum(S)) / denom
    aligned = scale * (src_c @ R.T) + dst_mean

    # Clamp extreme expression spikes; keep authentic structural shape (nose, jaw, cheekbones)
    delta_v = np.clip(aligned - dst, -0.22, 0.22).astype(np.float32)

    # Interpolate onto the face UV pixels via exact barycentrics
    dxyz = np.zeros((template.H, template.W, 3), dtype=np.float32)
    fm = template.face_mask
    vidx = template.face_tri_vidx[fm]
    bary = template.face_bary[fm]
    dxyz[fm] = (
        bary[:, 0:1] * delta_v[vidx[:, 0]]
        + bary[:, 1:2] * delta_v[vidx[:, 1]]
        + bary[:, 2:3] * delta_v[vidx[:, 2]]
    )
    return dxyz


def _bilinear_sample(img: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Fast OpenCV bilinear sampling of 2D or 3D image at floating-point pixel coordinates."""
    map_x = xs.astype(np.float32)
    map_y = ys.astype(np.float32)
    return cv2.remap(
        img,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


class MultiViewGaussianBaker:
    """Fuses 1–3 live camera observations into a canonical [10, H, W] UV-Gaussian Atlas."""

    def __init__(self, template: CanonicalBustTemplate) -> None:
        self.template = template
        # Canonical coordinates in cm matching MediaPipe's canonical_face_model.obj
        self._bust_cm = (template.base_pos * 10.0).astype(np.float32)
        self._mp_verts_cm = (template.mp_verts * 10.0).astype(np.float32)

    def _bake_single_view(
        self,
        obs: FaceObservation,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Bake one camera view into (rgb, dxyz, log_scale, opacity, weight, hair_color_sample)."""
        tpl = self.template
        H_uv, W_uv = tpl.H, tpl.W
        img_h, img_w = obs.rgb.shape[:2]
        rgb_f = obs.rgb.astype(np.float32) / 255.0

        # 1. Solve camera pose K, R, t from the 468 face landmarks
        K, R, t = _solve_camera_pose(self._mp_verts_cm, obs.landmarks_2d, img_w, img_h)

        # Project entire 360° canonical bust into this camera
        pts_cam = np.einsum("ij,hwj->hwi", R, self._bust_cm) + t[None, None, :]
        z_cam = np.maximum(pts_cam[..., 2], 1.0)
        proj_x = (K[0, 0] * pts_cam[..., 0] / z_cam + K[0, 2]).astype(np.float32)
        proj_y = (K[1, 1] * pts_cam[..., 1] / z_cam + K[1, 2]).astype(np.float32)

        # 2. Override face interior pixel projections with exact MediaPipe barycentric 2D coords
        #    -> guarantees exact pupil/nose/lip alignment regardless of lens/perspective!
        fm = tpl.face_mask
        vidx = tpl.face_tri_vidx[fm]
        bary = tpl.face_bary[fm]
        lm2d = obs.landmarks_2d
        face_px = (
            bary[:, 0] * lm2d[vidx[:, 0], 0]
            + bary[:, 1] * lm2d[vidx[:, 1], 0]
            + bary[:, 2] * lm2d[vidx[:, 2], 0]
        )
        face_py = (
            bary[:, 0] * lm2d[vidx[:, 0], 1]
            + bary[:, 1] * lm2d[vidx[:, 1], 1]
            + bary[:, 2] * lm2d[vidx[:, 2], 1]
        )

        # Blend smoothly from exact landmark projection inside face -> PnP projection outside
        dist_in = distance_transform_edt(fm).astype(np.float32)
        face_blend = np.clip(dist_in / 4.0, 0.0, 1.0)
        sample_x = proj_x.copy()
        sample_y = proj_y.copy()
        sample_x[fm] = face_blend[fm] * face_px + (1.0 - face_blend[fm]) * proj_x[fm]
        sample_y[fm] = face_blend[fm] * face_py + (1.0 - face_blend[fm]) * proj_y[fm]

        in_bounds = (
            (sample_x >= 1.0)
            & (sample_x <= img_w - 2.0)
            & (sample_y >= 1.0)
            & (sample_y <= img_h - 2.0)
            & (pts_cam[..., 2] > 5.0)
        )

        # 3. Compute viewing-angle visibility weight from surface normals in camera frame
        normals_cam = np.einsum("ij,hwj->hwi", R, tpl.base_normals)
        view_dir = -pts_cam / np.maximum(np.linalg.norm(pts_cam, axis=-1, keepdims=True), 1e-6)
        ndotv = np.sum(normals_cam * view_dir, axis=-1)
        angle_weight = np.clip(ndotv, 0.0, 1.0) ** 2.2
        # Give slightly broader graze tolerance to hair/silhouette so side profiles capture nicely
        hair_graze = np.clip((ndotv + 0.12) / 1.12, 0.0, 1.0) ** 1.6
        vis_weight = np.where(fm, angle_weight, 0.55 * angle_weight + 0.45 * hair_graze)
        vis_weight *= in_bounds.astype(np.float32)

        # 4. Sample RGB, segmentation, and Depth Anything V2
        sampled_rgb = _bilinear_sample(rgb_f, sample_x, sample_y)
        if obs.seg_classes is not None and obs.fg_prob is not None:
            seg_nn = cv2.remap(
                obs.seg_classes,
                sample_x,
                sample_y,
                interpolation=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            fg = _bilinear_sample(obs.fg_prob, sample_x, sample_y)
        else:
            seg_nn = np.where(fm, SEG_FACE_SKIN, SEG_BODY_SKIN).astype(np.uint8)
            fg = np.ones((H_uv, W_uv), dtype=np.float32)

        # 5. Volumetric hair radial expansion: probe outward along normal to capture tall/wide hair!
        hair_expand = np.zeros((H_uv, W_uv), dtype=np.float32)
        if obs.seg_classes is not None:
            hair_mask_img = (obs.seg_classes == SEG_HAIR).astype(np.float32)
            # Probe 4 radial steps outward (up to +3.2 cm hair volume)
            best_step = np.zeros((H_uv, W_uv), dtype=np.float32)
            best_x = sample_x.copy()
            best_y = sample_y.copy()
            non_face = (~fm) & (tpl.y_grid > -0.90) & (vis_weight > 0.08)
            for step_cm in (1.0, 2.0, 3.0, 4.0):
                p_out = self._bust_cm + tpl.base_normals * step_cm
                pc = np.einsum("ij,hwj->hwi", R, p_out) + t[None, None, :]
                zc = np.maximum(pc[..., 2], 1.0)
                px_o = (K[0, 0] * pc[..., 0] / zc + K[0, 2]).astype(np.float32)
                py_o = (K[1, 1] * pc[..., 1] / zc + K[1, 2]).astype(np.float32)
                is_hair = _bilinear_sample(hair_mask_img, px_o, py_o) > 0.45
                hit = non_face & is_hair
                best_step = np.where(hit, step_cm * 0.1, best_step)  # cm -> bust units
                best_x = np.where(hit, px_o, best_x)
                best_y = np.where(hit, py_o, best_y)
            hair_expand = gaussian_filter(best_step, sigma=1.4, mode=("nearest", "wrap"))
            # Sample hair color at half the expansion depth so we stay cleanly inside hair (no background fringe bleed)
            mid_p = self._bust_cm + tpl.base_normals * (hair_expand * 5.0)[..., None]
            mid_pc = np.einsum("ij,hwj->hwi", R, mid_p) + t[None, None, :]
            mid_zc = np.maximum(mid_pc[..., 2], 1.0)
            mid_x = (K[0, 0] * mid_pc[..., 0] / mid_zc + K[0, 2]).astype(np.float32)
            mid_y = (K[1, 1] * mid_pc[..., 1] / mid_zc + K[1, 2]).astype(np.float32)
            hair_rgb = _bilinear_sample(rgb_f, mid_x, mid_y)
            is_hair_uv = (seg_nn == SEG_HAIR) | (hair_expand > 0.05)
            sampled_rgb = np.where(is_hair_uv[..., None], hair_rgb, sampled_rgb)
            fg = np.where(hair_expand > 0.05, np.maximum(fg, 0.92), fg)
        else:
            is_hair_uv = np.zeros((H_uv, W_uv), dtype=bool)

        # 6. Build 3D displacement dxyz (face Procrustes + metric-aligned Depth Anything V2 + hair volume)
        dxyz = _procrustes_face_displacement(tpl, obs)

        if obs.depth_map is not None:
            # Align Depth-Anything-V2 (higher = closer) to camera Z (lower = closer) on face landmarks
            sampled_d = _bilinear_sample(obs.depth_map, sample_x, sample_y)
            valid_cal = fm & (vis_weight > 0.35)
            if int(valid_cal.sum()) > 50:
                d_vals = sampled_d[valid_cal]
                # Expected relative depth (-z_cam in bust units)
                z_target = -(pts_cam[valid_cal, 2] / 10.0)
                d_mean, z_mean = float(d_vals.mean()), float(z_target.mean())
                d_std = float(d_vals.std()) + 1e-5
                z_std = float(z_target.std()) + 1e-5
                # Linear metric alignment
                pred_rel_z = (sampled_d - d_mean) * (z_std / d_std) + z_mean
                canon_rel_z = -(pts_cam[..., 2] / 10.0)
                depth_residual = np.clip(pred_rel_z - canon_rel_z, -0.26, 0.28)
                depth_residual = gaussian_filter(depth_residual, sigma=1.6, mode=("nearest", "wrap"))
                # Apply depth residual mostly outside core facial features and only on front-facing visible pixels
                vis_gate = np.clip(vis_weight * 2.5, 0.0, 1.0)
                outer_w = np.where(fm, 0.22, 0.72) * np.clip(fg, 0.0, 1.0) * vis_gate
                dxyz = dxyz + tpl.base_normals * (depth_residual * outer_w)[..., None]

        # Add volumetric hair expansion along outward normal
        dxyz = dxyz + tpl.base_normals * hair_expand[..., None]

        # 7. Scale & opacity maps
        log_scale = np.zeros((H_uv, W_uv, 3), dtype=np.float32)
        # Hair splats slightly fuller and softer; face splats crisp and tight
        log_scale[..., 0] = np.where(is_hair_uv, 0.28, -0.05)
        log_scale[..., 1] = np.where(is_hair_uv, 0.28, -0.05)
        log_scale[..., 2] = np.where(is_hair_uv, 0.45, -0.10)

        opacity = np.where(fm, np.maximum(fg, 0.94), np.clip(fg * 1.15, 0.0, 1.0))
        # Ensure glasses / accessories / clothes stay visible
        acc_mask = (seg_nn == SEG_OTHERS) | (seg_nn == SEG_CLOTHES)
        opacity = np.where(acc_mask, np.maximum(opacity, 0.92), opacity)

        # Extract representative hair & neck/clothes swatch for 360° back-of-head synthesis
        hair_swatch = np.array([0.16, 0.13, 0.11], dtype=np.float32)
        if obs.seg_classes is not None:
            hpix = rgb_f[obs.seg_classes == SEG_HAIR]
            if hpix.shape[0] > 40:
                hair_swatch = np.median(hpix, axis=0).astype(np.float32)
            else:
                # Fallback: crown / upper forehead edge
                crown = sampled_rgb[(tpl.y_grid > 0.65) & (vis_weight > 0.2)]
                if crown.shape[0] > 20:
                    hair_swatch = np.median(crown, axis=0).astype(np.float32)

        return sampled_rgb, dxyz, log_scale, opacity, vis_weight, hair_swatch

    def fuse_observations(
        self,
        observations: List[FaceObservation],
        device: Optional[torch.device] = None,
    ) -> VisitorCapture:
        """Fuse 1 to 3 simultaneous camera views into one 360° VisitorCapture."""
        assert len(observations) >= 1, "Need at least one FaceObservation"
        tpl = self.template
        H_uv, W_uv = tpl.H, tpl.W

        # Sort so most front-facing camera is primary reference for exposure harmonization
        obs_sorted = sorted(observations, key=lambda o: o.frontal_score, reverse=True)
        baked = [self._bake_single_view(o) for o in obs_sorted]

        ref_rgb, _, _, _, ref_w, _ = baked[0]
        ref_skin = tpl.face_mask & (ref_w > 0.45)
        ref_mean = ref_rgb[ref_skin].mean(axis=0) if np.any(ref_skin) else np.array([0.5, 0.45, 0.4])
        ref_std = ref_rgb[ref_skin].std(axis=0) + 1e-4 if np.any(ref_skin) else np.array([0.15, 0.15, 0.15])

        acc_rgb = np.zeros((H_uv, W_uv, 3), dtype=np.float32)
        acc_dxyz = np.zeros((H_uv, W_uv, 3), dtype=np.float32)
        acc_lscale = np.zeros((H_uv, W_uv, 3), dtype=np.float32)
        acc_opac = np.zeros((H_uv, W_uv), dtype=np.float32)
        acc_w = np.zeros((H_uv, W_uv), dtype=np.float32)
        hair_swatches = []

        for idx, (rgb, dxyz, lscale, opac, w, h_swatch) in enumerate(baked):
            hair_swatches.append(h_swatch)
            if idx > 0:
                # Color-harmonize side cameras to front camera's overlapping skin exposure
                ov = tpl.face_mask & (w > 0.30) & (ref_w > 0.30)
                if int(ov.sum()) > 40:
                    c_mean = rgb[ov].mean(axis=0)
                    c_std = rgb[ov].std(axis=0) + 1e-4
                    gain = np.clip(ref_std / c_std, 0.72, 1.38)
                    rgb = np.clip((rgb - c_mean) * gain + ref_mean, 0.0, 1.0)

            acc_rgb += rgb * w[..., None]
            acc_dxyz += dxyz * w[..., None]
            acc_lscale += lscale * w[..., None]
            acc_opac += opac * w
            acc_w += w

        # Normalize where observed
        observed = acc_w > 0.06
        denom = np.maximum(acc_w, 1e-5)
        fused_rgb = np.where(observed[..., None], acc_rgb / denom[..., None], 0.0)
        fused_dxyz = np.where(observed[..., None], acc_dxyz / denom[..., None], 0.0)
        fused_lscale = np.where(observed[..., None], acc_lscale / denom[..., None], 0.0)
        fused_opac = np.where(observed, acc_opac / denom, 0.0)

        # Complete unobserved 360° regions (back of head, rear neck/shoulders) seamlessly
        hair_col = np.median(np.stack(hair_swatches, axis=0), axis=0).astype(np.float32)

        # Pull nearest observed boundary colors across unobserved areas
        if np.any(observed) and not np.all(observed):
            dist_unobs, nearest_idx = distance_transform_edt(~observed, return_indices=True)
            prop_rgb = fused_rgb[nearest_idx[0], nearest_idx[1]]
            prop_dxyz = fused_dxyz[nearest_idx[0], nearest_idx[1]]
            prop_opac = fused_opac[nearest_idx[0], nearest_idx[1]]

            # On back cranium, blend propagated color smoothly into the visitor's hair swatch
            # with subtle organic hair strand luminance modulation
            u_phase = tpl.u_grid * 48.0
            v_phase = tpl.v_grid * 14.0
            strand = 1.0 + 0.09 * np.sin(u_phase + 0.6 * np.sin(v_phase)) * np.cos(u_phase * 0.5)
            back_hair_col = np.clip(hair_col[None, None, :] * strand[..., None], 0.03, 0.96)

            hair_pull = np.clip(tpl.hair_zone * (1.0 - np.exp(-dist_unobs / 10.0)), 0.0, 0.92)
            fill_rgb = (1.0 - hair_pull[..., None]) * prop_rgb + hair_pull[..., None] * back_hair_col
            fill_dxyz = prop_dxyz * np.exp(-dist_unobs / 14.0)[..., None]
            fill_opac = np.where(tpl.hair_zone > 0.35, np.maximum(prop_opac, 0.90), np.clip(prop_opac, 0.55, 0.95))

            obs_soft = np.clip((acc_w - 0.04) / 0.22, 0.0, 1.0)
            obs_soft = gaussian_filter(obs_soft, sigma=1.5, mode=("nearest", "wrap"))
            fused_rgb = obs_soft[..., None] * fused_rgb + (1.0 - obs_soft[..., None]) * fill_rgb
            fused_dxyz = obs_soft[..., None] * fused_dxyz + (1.0 - obs_soft[..., None]) * fill_dxyz
            fused_opac = obs_soft * fused_opac + (1.0 - obs_soft) * fill_opac
            fused_lscale = np.where(
                (obs_soft < 0.5)[..., None] & (tpl.hair_zone > 0.35)[..., None],
                np.array([0.24, 0.24, 0.35], dtype=np.float32),
                fused_lscale,
            )

        # Gentle seam-free smoothing on displacement only (keeps facial RGB crisp!)
        for c in range(3):
            fused_dxyz[..., c] = gaussian_filter(fused_dxyz[..., c], sigma=0.85, mode=("nearest", "wrap"))

        # Pack into canonical [10, H, W] tensor normalized to [-1, 1]
        dxyz_norm = np.clip(fused_dxyz / tpl.max_displacement, -1.0, 1.0)
        rgb_norm = np.clip(fused_rgb * 2.0 - 1.0, -1.0, 1.0)
        lscale_norm = np.clip(fused_lscale, -1.0, 1.0)
        opac_norm = np.clip(fused_opac * 2.0 - 1.0, -1.0, 1.0)

        atlas_np = np.concatenate(
            [
                dxyz_norm.transpose(2, 0, 1),   # 0..2
                rgb_norm.transpose(2, 0, 1),    # 3..5
                lscale_norm.transpose(2, 0, 1), # 6..8
                opac_norm[None, :, :],          # 9
            ],
            axis=0,
        ).astype(np.float32)

        conf_np = np.clip(acc_w / (acc_w + 0.35), 0.12, 1.0)[None, :, :].astype(np.float32)

        # Crop a clean square portrait thumbnail from primary camera for gallery memory HUD
        preview = self._crop_preview_thumbnail(obs_sorted[0])

        dev = device if device is not None else torch.device("cpu")
        return VisitorCapture(
            atlas=torch.from_numpy(atlas_np).to(dev),
            confidence=torch.from_numpy(conf_np).to(dev),
            preview_rgb=preview,
            num_views_fused=len(obs_sorted),
        )

    @staticmethod
    def _crop_preview_thumbnail(obs: FaceObservation, size: int = 128) -> np.ndarray:
        H, W = obs.rgb.shape[:2]
        xs, ys = obs.landmarks_2d[:, 0], obs.landmarks_2d[:, 1]
        cx, cy = float(xs.mean()), float(ys.mean())
        span = max(float(xs.max() - xs.min()), float(ys.max() - ys.min())) * 1.15
        x0 = max(0, int(cx - span))
        y0 = max(0, int(cy - span * 1.1))
        x1 = min(W, int(cx + span))
        y1 = min(H, int(cy + span * 0.9))
        crop = obs.rgb[y0:y1, x0:x1]
        if crop.size == 0:
            crop = obs.rgb
        return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)

    @staticmethod
    def aggregate_captures(captures: List[VisitorCapture]) -> VisitorCapture:
        """Temporally combine multiple frames during visitor scan-lock for crisp noise-free capture."""
        if len(captures) == 1:
            return captures[0]
        # Median suppresses momentary blinks/tracking jitters; blend 65% median + 35% mean
        atlases = torch.stack([c.atlas for c in captures], dim=0)
        confs = torch.stack([c.confidence for c in captures], dim=0)
        med = torch.median(atlases, dim=0).values
        avg = atlases.mean(dim=0)
        fused_atlas = 0.65 * med + 0.35 * avg
        fused_conf = confs.mean(dim=0)
        best = captures[len(captures) // 2]
        return VisitorCapture(
            atlas=fused_atlas,
            confidence=fused_conf,
            preview_rgb=best.preview_rgb,
            num_views_fused=max(c.num_views_fused for c in captures),
        )
