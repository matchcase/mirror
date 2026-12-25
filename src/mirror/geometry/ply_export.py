"""Standard 3D Gaussian Splatting (.ply) exporter compatible with SuperSplat, Blender, and Nerfstudio."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from .canonical_bust import GaussianCloud


C0_SH = 0.28209479177387814  # Y_0^0 spherical harmonic constant


def export_gaussians_to_ply(
    cloud: GaussianCloud,
    output_path: str | Path,
    min_opacity: float = 0.02,
) -> Path:
    """Export a GaussianCloud to binary little-endian 3DGS .ply format."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    means = cloud.means.detach().cpu().numpy().astype(np.float32)
    scales = cloud.scales.detach().cpu().numpy().astype(np.float32)
    quats = cloud.quats.detach().cpu().numpy().astype(np.float32)
    colors = cloud.colors.detach().cpu().numpy().astype(np.float32)
    opacities = cloud.opacities.detach().cpu().numpy().astype(np.float32)
    normals = cloud.normals.detach().cpu().numpy().astype(np.float32)

    keep = opacities >= float(min_opacity)
    if not np.any(keep):
        keep = np.ones_like(opacities, dtype=bool)

    means = means[keep]
    scales = np.log(np.clip(scales[keep], 1e-6, 10.0))
    quats = quats[keep]
    quats = quats / np.maximum(np.linalg.norm(quats, axis=-1, keepdims=True), 1e-8)
    f_dc = (np.clip(colors[keep], 0.0, 1.0) - 0.5) / C0_SH
    op_clip = np.clip(opacities[keep], 1e-4, 1.0 - 1e-4)
    op_logit = np.log(op_clip / (1.0 - op_clip))
    normals = normals[keep]

    n = means.shape[0]
    dtype = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("nx", "<f4"),
            ("ny", "<f4"),
            ("nz", "<f4"),
            ("f_dc_0", "<f4"),
            ("f_dc_1", "<f4"),
            ("f_dc_2", "<f4"),
            ("opacity", "<f4"),
            ("scale_0", "<f4"),
            ("scale_1", "<f4"),
            ("scale_2", "<f4"),
            ("rot_0", "<f4"),
            ("rot_1", "<f4"),
            ("rot_2", "<f4"),
            ("rot_3", "<f4"),
        ]
    )
    arr = np.empty(n, dtype=dtype)
    arr["x"], arr["y"], arr["z"] = means[:, 0], means[:, 1], means[:, 2]
    arr["nx"], arr["ny"], arr["nz"] = normals[:, 0], normals[:, 1], normals[:, 2]
    arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"] = f_dc[:, 0], f_dc[:, 1], f_dc[:, 2]
    arr["opacity"] = op_logit
    arr["scale_0"], arr["scale_1"], arr["scale_2"] = scales[:, 0], scales[:, 1], scales[:, 2]
    arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"] = (
        quats[:, 0],
        quats[:, 1],
        quats[:, 2],
        quats[:, 3],
    )

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property float nx\n"
        "property float ny\n"
        "property float nz\n"
        "property float f_dc_0\n"
        "property float f_dc_1\n"
        "property float f_dc_2\n"
        "property float opacity\n"
        "property float scale_0\n"
        "property float scale_1\n"
        "property float scale_2\n"
        "property float rot_0\n"
        "property float rot_1\n"
        "property float rot_2\n"
        "property float rot_3\n"
        "end_header\n"
    )
    with path.open("wb") as f:
        f.write(header.encode("ascii"))
        arr.tofile(f)
    return path
