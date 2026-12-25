"""Headless visual verification script: simulates 4 gallery visitors mutating the 3DGS hologram.

Renders:
  - 4-sided Pepper's Ghost pyramid layout PNG (with pure black center & 4 orthogonal 3D views)
  - Multi-angle 3D inspection sheet (Front, Left 3/4, Right 3/4, Back, Mid-Diffusion Glow)
  - Evolution strip showing Visitor #0 -> #1 -> #2 -> #3 -> #4 collective mutation
  - Standard 3DGS .ply export ready for Blender / SuperSplat
"""

from __future__ import annotations

from pathlib import Path
import time

import moderngl
import numpy as np
from PIL import Image
import torch

from mirror.config import MirrorConfig
from mirror.diffusion import MirrorDiffusionEngine
from mirror.geometry import CanonicalBustTemplate, export_gaussians_to_ply
from mirror.renderer import HologramRenderer


def main() -> None:
    out_dir = Path("data/exports/preview")
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = MirrorConfig.load("config/default.yaml")
    # Isolate preview memory from real gallery memory
    cfg.diffusion.memory_dir = str(out_dir / "sim_memory")
    cfg.diffusion.online_train_steps = 12
    cfg.diffusion.reverse_steps = 16
    cfg.diffusion.reverse_step_interval = 0.001
    cfg.diffusion.forward_anim_seconds = 0.01

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tpl = CanonicalBustTemplate(
        height=cfg.atlas.height,
        width=cfg.atlas.width,
        front_focus_warp=cfg.atlas.front_focus_warp,
        max_displacement=cfg.atlas.max_displacement,
        aura_gaussians=cfg.atlas.aura_gaussians,
    )
    engine = MirrorDiffusionEngine(tpl, cfg.diffusion, device=device)
    engine.reset_gallery()

    ctx = moderngl.create_standalone_context()
    renderer = HologramRenderer(ctx, cfg.hologram)

    def render_front(atlas: torch.Tensor, yaw: float = 0.0, energy: float = 0.0, size: int = 512) -> np.ndarray:
        cfg.hologram.mode = "orbit3d"
        renderer.orbit_yaw = yaw
        renderer.orbit_pitch = 0.04
        renderer.orbit_dist = 6.2
        cloud = tpl.decode_atlas(
            atlas,
            diffusion_energy=energy,
            time_sec=1.5,
            splat_scale_mult=cfg.hologram.splat_scale_mult,
            include_aura=True,
        )
        return renderer.render_to_numpy(cloud, width=size, height=size, diffusion_energy=energy)

    evolution_panels = [render_front(engine.current_atlas, yaw=0.0, size=360)]
    mid_diffusion_panel = None

    for i, seed in enumerate([101, 207, 319, 442], start=1):
        synth = engine.prior_gen.sample(seed=seed, device=device)
        session = engine.absorb_visitor(
            synth.atlas, synth.confidence, synth.preview_rgb, async_train=False
        )
        t_sim = session.start_time
        while True:
            t_sim += 0.05
            out = session.step(now=t_sim)
            if i == 2 and mid_diffusion_panel is None and out.phase == "reverse_flow" and out.progress > 0.45:
                mid_diffusion_panel = render_front(out.atlas, yaw=0.25, energy=out.diffusion_energy, size=360)
            if out.done:
                engine.current_atlas = out.atlas.clone()
                break
        evolution_panels.append(render_front(engine.current_atlas, yaw=0.0, size=360))
        print(f"[preview] Mutated collective figure with simulated visitor #{i} ({synth.name})")

    # 1. Save 4-sided Pepper's Ghost Pyramid output PNG
    cfg.hologram.mode = "pyramid4"
    final_cloud = tpl.decode_atlas(
        engine.current_atlas,
        splat_scale_mult=cfg.hologram.splat_scale_mult,
        include_aura=True,
    )
    pyr_img = renderer.render_to_numpy(final_cloud, width=1080, height=1080, diffusion_energy=0.0)
    pyr_path = out_dir / "mirror_pyramid4.png"
    Image.fromarray(pyr_img).save(pyr_path)

    # 2. Save 360-degree turntable + mid-diffusion inspection sheet
    angles = [0.0, 0.75, -0.75, np.pi]
    angle_imgs = [render_front(engine.current_atlas, yaw=float(a), size=360) for a in angles]
    if mid_diffusion_panel is not None:
        angle_imgs.append(mid_diffusion_panel)
    sheet = np.concatenate(angle_imgs, axis=1)
    sheet_path = out_dir / "mirror_360_and_diffusion.png"
    Image.fromarray(sheet).save(sheet_path)

    # 3. Save Visitor #0 -> #4 evolution strip
    evo = np.concatenate(evolution_panels, axis=1)
    evo_path = out_dir / "mirror_evolution_v0_to_v4.png"
    Image.fromarray(evo).save(evo_path)

    # 4. Export standard 3DGS .ply
    ply_path = out_dir / "mirror_collective_final.ply"
    export_gaussians_to_ply(final_cloud, ply_path)

    renderer.release()
    ctx.release()
    print(f"[preview] Saved:\n  - {pyr_path}\n  - {sheet_path}\n  - {evo_path}\n  - {ply_path}")


if __name__ == "__main__":
    main()
