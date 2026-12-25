"""Standalone CLI to warm-start or pretrain the custom MirrorFlow UV-Gaussian Diffusion model."""

from __future__ import annotations

import argparse
from pathlib import Path
import torch

from mirror.config import MirrorConfig
from mirror.diffusion import MirrorDiffusionEngine
from mirror.geometry import CanonicalBustTemplate


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain / warm-start MirrorFlow UV-Gaussian diffusion prior.")
    parser.add_argument("--config", type=str, default="config/default.yaml")
    parser.add_argument("--steps", type=int, default=300, help="Number of Rectified Flow training steps.")
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--force", action="store_true", help="Retrain from scratch even if checkpoint exists.")
    args = parser.parse_args()

    cfg = MirrorConfig.load(args.config)
    if args.force:
        ckpt = Path(cfg.diffusion.checkpoint_path)
        if ckpt.exists():
            ckpt.unlink()
    cfg.diffusion.auto_warmstart_steps = 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tpl = CanonicalBustTemplate(
        height=cfg.atlas.height,
        width=cfg.atlas.width,
        front_focus_warp=cfg.atlas.front_focus_warp,
        max_displacement=cfg.atlas.max_displacement,
        aura_gaussians=cfg.atlas.aura_gaussians,
    )
    engine = MirrorDiffusionEngine(tpl, cfg.diffusion, device=device)
    engine.warmstart_prior(steps=args.steps, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
