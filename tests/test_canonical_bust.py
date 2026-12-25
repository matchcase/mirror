"""Unit tests for the Canonical 360° Head-and-Shoulders 3D Gaussian Template & PLY export."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from mirror.geometry import CanonicalBustTemplate, export_gaussians_to_ply
from mirror.geometry.canonical_bust import EXPR_NAMES


def test_canonical_bust_geometry_and_bijections() -> None:
    tpl = CanonicalBustTemplate(height=128, width=128)
    assert tpl.face_mask.shape == (128, 128)
    assert int(tpl.face_mask.sum()) > 2500

    # Check UV <-> (theta, y) roundtrip accuracy
    u_test = np.linspace(0.02, 0.98, 50, dtype=np.float32)
    theta = tpl.u_to_theta(u_test)
    u_back = tpl.theta_to_u(theta)
    assert np.max(np.abs(u_test - u_back)) < 1e-4

    v_test = np.linspace(0.02, 0.98, 50, dtype=np.float32)
    y = tpl.v_to_y(v_test)
    v_back = tpl.y_to_v(y)
    assert np.max(np.abs(v_test - v_back)) < 1e-4

    # Normals should be unit vectors with no NaNs
    norms = np.linalg.norm(tpl.base_normals, axis=-1)
    assert np.all(np.isfinite(norms))
    assert np.max(np.abs(norms - 1.0)) < 1e-3

    # Quaternions should be unit length
    q_norms = np.linalg.norm(tpl.base_quats, axis=-1)
    assert np.max(np.abs(q_norms - 1.0)) < 1e-3


def test_decode_atlas_expressions_and_ply_export(tmp_path: Path) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tpl = CanonicalBustTemplate(height=96, width=96, aura_gaussians=400)
    atlas = torch.zeros(10, 96, 96, device=device)
    atlas[9] = 0.8  # high opacity

    cloud_neutral = tpl.decode_atlas(atlas, include_aura=True)
    assert cloud_neutral.means.shape == (96 * 96 + 400, 3)
    assert torch.all(torch.isfinite(cloud_neutral.means))
    assert torch.all(cloud_neutral.scales > 0.0)

    expr = torch.zeros(len(EXPR_NAMES), device=device)
    expr[0] = 0.9  # jawOpen
    expr[1] = 1.0  # eyeBlinkLeft
    cloud_expr = tpl.decode_atlas(
        atlas,
        head_euler_rad=(0.15, -0.25, 0.05),
        expr_weights=expr,
        diffusion_energy=0.6,
        time_sec=2.0,
        include_aura=False,
    )
    assert cloud_expr.means.shape == (96 * 96, 3)
    diff = torch.norm(cloud_expr.means - cloud_neutral.means[: 96 * 96], dim=-1).mean().item()
    assert diff > 0.02

    ply_path = export_gaussians_to_ply(cloud_expr, tmp_path / "test_bust.ply")
    assert ply_path.exists()
    raw = ply_path.read_bytes()
    assert raw.startswith(b"ply\nformat binary_little_endian 1.0\n")
    assert b"property float f_dc_0" in raw
    assert b"property float rot_3" in raw
