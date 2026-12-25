"""End-to-end tests: OpenGL EWA 3DGS rendering across all 3 hologram layouts + HUD + multi-view baker."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mirror.assets import ASSET_URLS
from mirror.capture import FaceObservation, MultiViewGaussianBaker
from mirror.config import HologramConfig
from mirror.diffusion import ProceduralBustGenerator
from mirror.geometry import CanonicalBustTemplate
from mirror.geometry.canonical_bust import EXPR_NAMES
from mirror.renderer import HologramRenderer, OperatorHUD, create_preview_context


def test_opengl_hologram_renderer_all_modes() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tpl = CanonicalBustTemplate(height=128, width=128, aura_gaussians=600)
    gen = ProceduralBustGenerator(tpl)
    bust = gen.sample(seed=7, device=device)
    cloud = tpl.decode_atlas(bust.atlas, diffusion_energy=0.25, include_aura=True)

    ctx = create_preview_context()
    cfg = HologramConfig(view_resolution=256)
    renderer = HologramRenderer(ctx, cfg)
    try:
        for mode in ("pyramid4", "peppers_single", "orbit3d"):
            cfg.mode = mode
            img = renderer.render_to_numpy(cloud, width=512, height=512, diffusion_energy=0.2)
            assert img.shape == (512, 512, 3)
            assert img.dtype == np.uint8
            # Verify pure black background corners AND non-empty bright floating hologram
            assert img[0, 0].sum() == 0
            assert img.max() > 80
            assert img.mean() > 1.5

        # In pyramid4 mode, verify the center apex dead-zone is pure black
        cfg.mode = "pyramid4"
        pyr = renderer.render_to_numpy(cloud, width=512, height=512)
        assert pyr[256, 256].sum() == 0
        # Verify all 4 quadrants contain visible rendered hologram pixels
        assert pyr[40:210, 180:330].max() > 60    # Top quadrant (Back)
        assert pyr[300:470, 180:330].max() > 60   # Bottom quadrant (Front)
        assert pyr[180:330, 40:210].max() > 60    # Left quadrant (Left profile)
        assert pyr[180:330, 300:470].max() > 60   # Right quadrant (Right profile)

        # Verify Operator HUD renders valid RGBA overlay
        hud = OperatorHUD()
        overlay = hud.render_overlay(
            512,
            512,
            state_name="diffusing",
            fps=60.0,
            visitor_count=3,
            online_steps=250,
            last_loss=0.12,
            diffusion_progress=0.6,
            scan_progress=0.0,
            hologram_cfg=cfg,
            atlas=bust.atlas,
            frames=[],
            observations=[],
            recent_thumbs=[bust.preview_rgb],
            num_gaussians=cloud.means.shape[0],
            demo_mode=True,
        )
        assert overlay.shape == (512, 512, 4)
        assert overlay[..., 3].max() > 200
    finally:
        renderer.release()
        ctx.release()


def test_multiview_baker_two_synthetic_cameras() -> None:
    tpl = CanonicalBustTemplate(height=128, width=128)
    baker = MultiViewGaussianBaker(tpl)

    # Synthesize two oblique camera views (+/- 25 deg yaw) observing canonical face landmarks
    img_h, img_w = 480, 640
    f = 600.0
    K = np.array([[f, 0.0, img_w * 0.5], [0.0, f, img_h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float32)
    verts_cm = tpl.mp_verts * 10.0

    observations = []
    for slot, yaw_deg in enumerate([-22.0, 22.0]):
        ang = np.radians(yaw_deg)
        R = np.array(
            [[np.cos(ang), 0, np.sin(ang)], [0, 1, 0], [-np.sin(ang), 0, np.cos(ang)]],
            dtype=np.float32,
        )
        # Flip Y for image coordinates; place head 50cm in front of camera
        R_cv = np.diag([1.0, -1.0, -1.0]).astype(np.float32) @ R
        t_cv = np.array([0.0, 0.0, 50.0], dtype=np.float32)
        pts_cam = verts_cm @ R_cv.T + t_cv
        u = K[0, 0] * pts_cam[:, 0] / pts_cam[:, 2] + K[0, 2]
        v = K[1, 1] * pts_cam[:, 1] / pts_cam[:, 2] + K[1, 2]
        lm2d = np.stack([u, v], axis=-1).astype(np.float32)
        lm3d = np.stack([u / img_w, v / img_h, -pts_cam[:, 2] / 100.0], axis=-1).astype(np.float32)

        rgb = np.full((img_h, img_w, 3), (185, 145, 120), dtype=np.uint8)
        seg = np.full((img_h, img_w), 3, dtype=np.uint8)
        seg[:140, :] = 1  # hair band at top
        fg = np.ones((img_h, img_w), dtype=np.float32)

        fmat = np.eye(4, dtype=np.float32)
        fmat[:3, :3] = R
        observations.append(
            FaceObservation(
                camera_index=slot * 2,
                slot_id=slot,
                rgb=rgb,
                landmarks_2d=lm2d,
                landmarks_3d=lm3d,
                facial_matrix=fmat,
                head_euler_rad=(0.0, float(ang), 0.0),
                expr_vector=np.zeros(len(EXPR_NAMES), dtype=np.float32),
                blendshapes={},
                seg_classes=seg,
                fg_prob=fg,
                depth_map=None,
                frontal_score=float(np.cos(ang)),
            )
        )

    cap = baker.fuse_observations(observations)
    assert cap.num_views_fused == 2
    assert cap.atlas.shape == (10, 128, 128)
    assert cap.confidence.shape == (1, 128, 128)
    assert torch.all(torch.isfinite(cap.atlas))


def test_real_mediapipe_perception_and_baker_integration() -> None:
    """Exercise actual MediaPipe FaceLandmarker + Multiclass ImageSegmenter + MultiViewGaussianBaker."""
    from pathlib import Path
    from PIL import Image
    from mirror.capture import VisionPerception

    preview_path = Path("data/exports/preview/mirror_evolution_v0_to_v4.png")
    if not preview_path.exists():
        pytest.skip("Run scripts/render_preview.py to supply the synthetic portrait")
    for name in ("face_landmarker", "selfie_segmenter"):
        path, _ = ASSET_URLS[name]
        if not path.is_file() or path.stat().st_size <= 1024:
            pytest.skip(f"Missing local MediaPipe asset: {name}")
    sheet = np.array(Image.open(preview_path))
    face_crop = sheet[:, -360:, :]

    vp = VisionPerception(use_depth_anything=False)
    try:
        obs = vp.analyze(face_crop, camera_index=0, slot_id=0, with_segmentation=True, with_depth=False)
        assert obs is not None, "MediaPipe should detect the rendered face bust"
        assert obs.seg_classes is not None and obs.seg_classes.ndim == 2
        assert obs.fg_prob is not None and obs.fg_prob.ndim == 2

        tpl = CanonicalBustTemplate(height=128, width=128)
        baker = MultiViewGaussianBaker(tpl)
        cap = baker.fuse_observations([obs])
        assert cap.atlas.shape == (10, 128, 128)
        assert torch.all(torch.isfinite(cap.atlas))
    finally:
        vp.close()
