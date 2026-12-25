"""Unit tests for the custom MirrorFlow UV-Gaussian Diffusion Model & GalleryMemoryBank."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from mirror.config import DiffusionConfig
from mirror.diffusion import (
    GalleryMemoryBank,
    MirrorDiffusionEngine,
    MirrorFlowModel,
    slerp,
)
from mirror.geometry import CanonicalBustTemplate


def test_mirrorflow_model_shapes_and_gradients() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MirrorFlowModel(in_channels=10, base_channels=24, latent_dim=32).to(device)
    x = torch.randn(2, 10, 64, 64, device=device)
    t = torch.tensor([0.25, 0.75], device=device)

    z = model.encode_identity(x)
    assert z.shape == (2, 32)
    z_norms = torch.norm(z, dim=-1)
    assert torch.allclose(z_norms, torch.ones_like(z_norms), atol=1e-4)

    v = model.predict_velocity(x, t, z, cfg_scale=2.0)
    assert v.shape == x.shape
    assert torch.all(torch.isfinite(v))

    loss = (v ** 2).mean()
    loss.backward()
    grad_norm = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
    assert grad_norm > 0.0


def test_slerp_and_memory_bank_persistence(tmp_path: Path) -> None:
    z1 = torch.randn(32)
    z2 = torch.randn(32)
    z_mid = slerp(z1, z2, 0.5)
    assert abs(torch.norm(z_mid).item() - 1.0) < 1e-4

    bank = GalleryMemoryBank(tmp_path / "mem", latent_dim=32, max_visitors=4)
    for i in range(6):
        atlas = torch.randn(10, 32, 32)
        conf = torch.ones(1, 32, 32)
        z = torch.randn(32)
        thumb = np.full((128, 128, 3), i * 40, dtype=np.uint8)
        bank.add_visitor(atlas, conf, z, thumb)
    bank.save_collective_atlas(torch.zeros(10, 32, 32))

    # Reload from disk
    bank2 = GalleryMemoryBank(tmp_path / "mem", latent_dim=32, max_visitors=4)
    assert bank2.total_visitors == 6
    assert len(bank2.visitors) == 4  # reservoir capped at max_visitors
    assert bank2.collective_latent is not None
    assert bank2.collective_atlas is not None


def test_engine_absorb_and_animated_reverse_diffusion(tmp_path: Path) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tpl = CanonicalBustTemplate(height=64, width=64, aura_gaussians=200)
    cfg = DiffusionConfig(
        latent_dim=32,
        base_channels=24,
        checkpoint_path=str(tmp_path / "ckpt.pt"),
        memory_dir=str(tmp_path / "mem"),
        auto_warmstart_steps=6,
        online_train_steps=4,
        forward_anim_seconds=0.01,
        reverse_steps=6,
        reverse_step_interval=0.001,
    )
    engine = MirrorDiffusionEngine(tpl, cfg, device=device)
    assert Path(cfg.checkpoint_path).exists()

    before = engine.current_atlas.clone()
    v1 = engine.prior_gen.sample(seed=42, device=device)
    session = engine.absorb_visitor(v1.atlas, v1.confidence, v1.preview_rgb, async_train=False)

    t_sim = session.start_time
    final_out = None
    for _ in range(30):
        t_sim += 0.02
        out = session.step(now=t_sim)
        assert torch.all(torch.isfinite(out.atlas))
        if out.done:
            final_out = out
            break

    assert final_out is not None and final_out.done
    assert engine.memory.total_visitors == 1
    delta = torch.abs(final_out.atlas - before).mean().item()
    assert delta > 0.03, "Collective hologram should visibly mutate after absorbing a visitor"
