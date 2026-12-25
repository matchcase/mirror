"""Continual-Learning Rectified Flow Trainer + Animated SDEdit UV-Gaussian Mutation Engine.

How MIRROR blends every visitor into one coherent, ever-evolving 3D Gaussian person:
  1. Warm-Start Prior: Bootstraps MirrorFlowModel on diverse procedural 3D human busts
     so the custom UNet starts with an anatomical 3D Gaussian denoising manifold.
  2. Online Continual Learning with Cross-Visitor Chimeras: Whenever a new person views
     the installation, a background CUDA worker trains the custom Rectified Flow model on
     batches mixing (a) the new visitor, (b) replayed past gallery visitors, and (c)
     feathered anatomical chimeras (eyes/brows from Visitor A + nose/lips from Visitor B
     + hair/shoulders from Visitor C). This teaches the velocity field true compositional
     human synthesis instead of blurry averaging!
  3. Live Animated Reverse Diffusion: Visually dissolves the hologram's 3D Gaussians
     into glowing noise along the forward flow path, then integrates reverse Rectified
     Flow steps (with Classifier-Free Guidance + spatial visitor trait guidance) streamed
     live into the 60 FPS Pepper's Ghost 3DGS renderer!
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import os
from pathlib import Path
import threading
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter
import torch
import torch.nn.functional as F

from mirror.config import DiffusionConfig
from mirror.diffusion.memory import GalleryMemoryBank, StoredVisitor, slerp
from mirror.diffusion.model import MirrorFlowModel
from mirror.diffusion.prior_data import ProceduralBustGenerator
from mirror.geometry.canonical_bust import CanonicalBustTemplate


def _build_semantic_graft_masks(template: CanonicalBustTemplate) -> Dict[str, np.ndarray]:
    """Precompute smooth anatomical region masks for cross-visitor compositional chimeras."""
    pos = template.base_pos
    fm = template.face_mask.astype(np.float32)

    # Upper face (eyes + brows + forehead)
    upper_face = ((pos[..., 1] > 0.02) & template.face_mask).astype(np.float32)
    # Mid/lower face (nose + cheeks + lips + chin)
    lower_face = ((pos[..., 1] <= 0.05) & template.face_mask).astype(np.float32)
    # Hair & cranium crown
    hair_cranium = template.hair_zone.copy()
    # Neck & shoulders
    neck_shoulders = (template.y_grid < -0.82).astype(np.float32)

    masks = {
        "upper_face": gaussian_filter(upper_face, sigma=3.5, mode=("nearest", "wrap")),
        "lower_face": gaussian_filter(lower_face, sigma=3.5, mode=("nearest", "wrap")),
        "face": gaussian_filter(fm, sigma=4.0, mode=("nearest", "wrap")),
        "hair": gaussian_filter(hair_cranium, sigma=4.0, mode=("nearest", "wrap")),
        "shoulders": gaussian_filter(neck_shoulders, sigma=4.0, mode=("nearest", "wrap")),
    }
    return {k: np.clip(v, 0.0, 1.0).astype(np.float32) for k, v in masks.items()}


@dataclass
class DiffusionStepOutput:
    atlas: torch.Tensor       # (10, H, W) current animated 3D Gaussian atlas on device
    diffusion_energy: float   # [0, 1] glow/turbulence intensity for renderer
    progress: float           # [0, 1] overall mutation progress
    phase: str                # "forward_noise" | "reverse_flow" | "complete"
    done: bool


class DiffusionMutationSession:
    """Stateful real-time animated SDEdit / Rectified Flow mutation stream."""

    def __init__(
        self,
        engine: "MirrorDiffusionEngine",
        start_atlas: torch.Tensor,
        visitor_atlas: torch.Tensor,
        visitor_conf: torch.Tensor,
        target_latent: torch.Tensor,
        blend_alpha: float,
    ) -> None:
        self.engine = engine
        self.cfg = engine.cfg
        self.device = engine.device

        self.start_atlas = start_atlas.detach().to(self.device).float()
        self.visitor_atlas = visitor_atlas.detach().to(self.device).float()
        self.visitor_conf = visitor_conf.detach().to(self.device).float()
        self.target_latent = F.normalize(target_latent.detach().to(self.device).float().reshape(1, -1), dim=-1)
        self.blend_alpha = float(blend_alpha)

        # Build a spatially varied compositional guidance target (traits weave cleanly!)
        self.chimera_target, self.trait_mask = self.engine.compose_trait_target(
            self.start_atlas,
            self.visitor_atlas,
            self.visitor_conf,
            self.blend_alpha,
        )

        # Fixed noise realization for deterministic smooth forward -> reverse SDEdit path
        self.noise = torch.randn_like(self.start_atlas)
        self.t_peak = float(self.cfg.diffusion_peak_noise)
        self.forward_duration = max(float(self.cfg.forward_anim_seconds), 0.2)
        self.total_reverse_steps = max(int(self.cfg.reverse_steps), 6)
        self.step_interval = max(float(self.cfg.reverse_step_interval), 0.02)

        self.start_time = time.monotonic()
        self.reverse_step_idx = 0
        self.last_step_time = 0.0
        self.phase = "forward_noise"
        self.x_t = self.start_atlas.clone()
        self.done = False

    @torch.inference_mode()
    def step(self, now: Optional[float] = None) -> DiffusionStepOutput:
        """Advance the live diffusion mutation and return the current frame's 3D Gaussian atlas."""
        t_now = time.monotonic() if now is None else now
        if self.done:
            return DiffusionStepOutput(self.x_t, 0.0, 1.0, "complete", True)

        elapsed = t_now - self.start_time

        # --- Phase 1: Forward Noise Dissolution (x_0 -> x_{t_peak}) ---
        if self.phase == "forward_noise":
            u = min(elapsed / self.forward_duration, 1.0)
            # Smooth ease-in-out noise ramp
            u_smooth = u * u * (3.0 - 2.0 * u)
            t_cur = u_smooth * self.t_peak
            # Partially shift underlying base halfway toward chimera under cover of noise
            base_mix = (1.0 - 0.35 * u_smooth) * self.start_atlas + (0.35 * u_smooth) * self.chimera_target
            self.x_t = (1.0 - t_cur) * base_mix + t_cur * self.noise
            if u >= 1.0:
                self.phase = "reverse_flow"
                self.last_step_time = t_now
            # Render an ethereal sculptural mist (dispersed geometry + soft shimmering color, never blown-out confetti)
            vis_atlas = self._make_display_atlas(base_mix, self.x_t, energy=float(u_smooth))
            return DiffusionStepOutput(
                atlas=vis_atlas,
                diffusion_energy=float(u_smooth),
                progress=0.30 * u,
                phase="forward_noise",
                done=False,
            )

        # --- Phase 2: Guided Reverse Rectified Flow Denoising (t_peak -> 0) ---
        if (t_now - self.last_step_time) >= self.step_interval or self.reverse_step_idx == 0:
            self.last_step_time = t_now
            k = self.reverse_step_idx
            N = self.total_reverse_steps
            t_hi = self.t_peak * (1.0 - k / N)
            t_lo = self.t_peak * (1.0 - (k + 1) / N)
            dt = t_hi - t_lo

            # Predict Rectified Flow velocity using EMA shadow model with CFG
            x_in = self.x_t.unsqueeze(0)
            t_tensor = torch.tensor([t_hi], device=self.device, dtype=torch.float32)

            with self.engine.model_lock:
                ema_model = self.engine.ema_model
                with torch.amp.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16 if self.device.type == "cuda" else torch.float32,
                    enabled=self.device.type == "cuda",
                ):
                    v_pred = ema_model.predict_velocity(
                        x_in,
                        t_tensor,
                        self.target_latent,
                        cfg_scale=float(self.cfg.cfg_scale),
                    )[0].float()

            # Compute implied clean estimate x0_hat = x_t - t * v_pred
            x0_hat = torch.clamp(self.x_t - t_hi * v_pred, -1.0, 1.0)
            self._last_x0_hat = x0_hat

            # Soft multi-scale compositional guidance toward the blended visitor+collective target:
            # Keeps eyes/lips crisp and prevents drift while letting the custom UNet synthesize
            # seamless transitions, cohesive skin tone, and 360° hair volume!
            guidance_w = float(self.cfg.visitor_guidance) * (0.45 + 0.55 * (1.0 - t_hi / max(self.t_peak, 1e-4)))
            spatial_g = guidance_w * (0.55 + 0.45 * self.trait_mask)
            x0_guided = (1.0 - spatial_g) * x0_hat + spatial_g * self.chimera_target

            # Recompute guided velocity & take Rectified Flow Euler step
            v_guided = (self.x_t - x0_guided) / max(t_hi, 1e-4)
            self.x_t = self.x_t - dt * v_guided

            # Subtle Langevin stochastic churn in middle steps for painterly generative variety
            if 0 < k < N - 4:
                churn = 0.04 * dt * (t_lo / max(self.t_peak, 1e-4))
                self.x_t = self.x_t + torch.randn_like(self.x_t) * churn

            self.x_t = torch.clamp(self.x_t, -1.05, 1.05)
            self.reverse_step_idx += 1

            if self.reverse_step_idx >= N:
                # Final clean clamp + light anatomical high-frequency crispness preservation
                self.x_t = torch.clamp(0.82 * self.x_t + 0.18 * self.chimera_target, -1.0, 1.0)
                self._last_x0_hat = self.x_t
                self.phase = "complete"
                self.done = True
                self.engine.memory.save_collective_atlas(self.x_t)

        frac = self.reverse_step_idx / float(self.total_reverse_steps)
        energy = float(max(0.0, (1.0 - frac) ** 1.3))
        x0_vis = getattr(self, "_last_x0_hat", self.x_t)
        vis_atlas = self.x_t if self.done else self._make_display_atlas(x0_vis, self.x_t, energy=energy)
        return DiffusionStepOutput(
            atlas=vis_atlas,
            diffusion_energy=energy,
            progress=0.30 + 0.70 * frac,
            phase=self.phase,
            done=self.done,
        )

    @staticmethod
    def _make_display_atlas(clean_est: torch.Tensor, noisy_state: torch.Tensor, energy: float) -> torch.Tensor:
        """Blend clean denoised estimate with noisy diffusion state for gorgeous crystalline 3D mist.

        Lets 3D position displacement disperse visibly into floating luminous stardust while
        preventing Gaussian scale/RGB channels from exploding into overexposed white confetti.
        """
        e = float(np.clip(energy, 0.0, 1.0))
        vis = clean_est.clone()
        # Visible 3D particle scatter in XYZ displacement
        vis[0:3] = (1.0 - 0.55 * e) * clean_est[0:3] + (0.55 * e) * noisy_state[0:3]
        # Subtle painterly color shimmer instead of harsh RGB whiteout
        vis[3:6] = torch.clamp((1.0 - 0.18 * e) * clean_est[3:6] + (0.18 * e) * noisy_state[3:6], -1.0, 0.92)
        # Slightly smaller crystalline Gaussian grains during peak mist so individual splats sparkle!
        vis[6:9] = torch.clamp(clean_est[6:9] - 0.35 * e, -0.95, 0.65)
        # Gently lower surface opacity during peak dissolution so interior volumetric mist glows
        vis[9] = torch.clamp(clean_est[9] - 0.38 * e, -0.85, 0.95)
        return vis


class MirrorDiffusionEngine:
    """Manages the custom MirrorFlow model, continual online learning, and live mutations."""

    def __init__(
        self,
        template: CanonicalBustTemplate,
        cfg: DiffusionConfig,
        device: Optional[torch.device] = None,
    ) -> None:
        self.template = template
        self.cfg = cfg
        self.device = device if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model = MirrorFlowModel(
            in_channels=10,
            base_channels=cfg.base_channels,
            latent_dim=cfg.latent_dim,
        ).to(self.device)
        self.ema_model = copy.deepcopy(self.model).eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=cfg.online_lr,
            weight_decay=1e-4,
        )
        self.model_lock = threading.Lock()
        self._train_thread: Optional[threading.Thread] = None
        self.online_steps_completed: int = 0
        self.last_train_loss: float = 0.0

        self.prior_gen = ProceduralBustGenerator(template)
        self.memory = GalleryMemoryBank(
            memory_dir=cfg.memory_dir,
            latent_dim=cfg.latent_dim,
            max_visitors=cfg.max_memory_visitors,
        )

        # Precompute smooth anatomical graft masks on device
        masks_np = _build_semantic_graft_masks(template)
        self.graft_masks: Dict[str, torch.Tensor] = {
            k: torch.from_numpy(v).unsqueeze(0).to(self.device) for k, v in masks_np.items()
        }

        self._load_or_warmstart()

        # Initialize collective atlas if gallery is brand new
        if self.memory.collective_atlas is None:
            archetype = self.prior_gen.sample(seed=777, device=self.device, ethereal_seed=True)
            self.current_atlas = archetype.atlas.clone()
            with torch.inference_mode():
                z0 = self.ema_model.encode_identity(self.current_atlas)[0].cpu()
            self.memory.collective_latent = z0
            self.memory.save_collective_atlas(self.current_atlas)
        else:
            self.current_atlas = self.memory.collective_atlas.to(self.device).clone()

    @property
    def checkpoint_path(self) -> Path:
        return Path(self.cfg.checkpoint_path)

    def _load_or_warmstart(self) -> None:
        ckpt = self.checkpoint_path
        if ckpt.exists():
            try:
                payload = torch.load(ckpt, map_location=self.device, weights_only=True)
                self.model.load_state_dict(payload["model"])
                self.ema_model.load_state_dict(payload["ema_model"])
                self.online_steps_completed = int(payload.get("steps", 0))
                print(
                    f"[mirror.diffusion] Loaded MirrorFlow checkpoint ({self.model.count_parameters():,} params, "
                    f"{self.online_steps_completed} trained steps) from {ckpt}"
                )
                return
            except Exception as exc:
                if self.cfg.auto_warmstart_steps <= 0:
                    raise
                print(f"[mirror.diffusion] Checkpoint mismatch ({exc}); retraining prior.")

        if self.cfg.auto_warmstart_steps > 0:
            self.warmstart_prior(steps=self.cfg.auto_warmstart_steps)

    def save_checkpoint(self, path: Optional[Path] = None) -> Path:
        out = path if path is not None else self.checkpoint_path
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".pt.tmp")
        with self.model_lock:
            torch.save(
                {
                    "model": self.model.state_dict(),
                    "ema_model": self.ema_model.state_dict(),
                    "steps": self.online_steps_completed,
                    "base_channels": self.cfg.base_channels,
                    "latent_dim": self.cfg.latent_dim,
                },
                tmp,
            )
            os.replace(tmp, out)
        return out

    def _update_ema(self, decay: float) -> None:
        with torch.no_grad():
            for p_ema, p in zip(self.ema_model.parameters(), self.model.parameters()):
                p_ema.mul_(decay).add_(p, alpha=1.0 - decay)

    def _rectified_flow_step(
        self,
        x0: torch.Tensor,
        conf: Optional[torch.Tensor] = None,
        z_override: Optional[torch.Tensor] = None,
        cfg_drop_prob: float = 0.15,
    ) -> float:
        """Execute one Rectified Flow velocity-matching training step on (B, 10, H, W)."""
        B = x0.shape[0]
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        # Logit-normal timestep sampling concentrates capacity on visually critical mid-noise levels
        t = torch.sigmoid(torch.randn(B, device=self.device) * 0.9)
        t = torch.clamp(t, 0.01, 0.99)
        eps = torch.randn_like(x0)
        t_view = t[:, None, None, None]
        x_t = (1.0 - t_view) * x0 + t_view * eps
        target_v = eps - x0

        with torch.amp.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16 if self.device.type == "cuda" else torch.float32,
            enabled=self.device.type == "cuda",
        ):
            z = self.model.encode_identity(x0) if z_override is None else z_override
            # Randomly drop conditioning for Classifier-Free Guidance training
            drop_mask = (torch.rand(B, 1, device=self.device) < cfg_drop_prob).float()
            z_null = self.model.unet.null_latent.expand(B, -1)
            z_in = drop_mask * z_null + (1.0 - drop_mask) * z

            v_pred = self.model.unet(x_t, t, z_in)
            sq_err = (v_pred - target_v) ** 2

            # Upweight RGB & facial geometry slightly so faces stay crisp
            ch_w = torch.tensor(
                [1.3, 1.3, 1.3, 1.8, 1.8, 1.8, 0.7, 0.7, 0.7, 1.0],
                device=self.device,
                dtype=sq_err.dtype,
            )[None, :, None, None]
            loss_map = sq_err * ch_w
            if conf is not None:
                loss_map = loss_map * (0.25 + 0.75 * conf)
            loss = loss_map.mean()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        self.online_steps_completed += 1
        self.last_train_loss = float(loss.detach().item())
        return self.last_train_loss

    def warmstart_prior(self, steps: int = 220, batch_size: int = 6) -> float:
        """Fast local GPU warm-start training on diverse procedural 3D human busts."""
        print(
            f"[mirror.diffusion] Warm-starting custom MirrorFlow model "
            f"({self.model.count_parameters():,} params) for {steps} steps on {self.device} ..."
        )
        t0 = time.monotonic()
        # Pre-generate a diverse pool of 48 busts + compose random chimeras on the fly
        pool = [self.prior_gen.sample(seed=1000 + i, device=self.device).atlas for i in range(48)]
        pool_tensor = torch.stack(pool, dim=0)
        pool_n = pool_tensor.shape[0]

        # Temporarily use slightly higher LR for fast warm-start
        for pg in self.optimizer.param_groups:
            pg["lr"] = 8e-4

        last_loss = 0.0
        for step in range(steps):
            idx = torch.randint(0, pool_n, (batch_size,), device=self.device)
            batch = pool_tensor[idx].clone()
            # 40% of warm-start samples are smooth anatomical chimeras to teach composition early
            for b in range(batch_size):
                if b % 2 == 1:
                    j = int(torch.randint(0, pool_n, (1,)).item())
                    mask_name = ("upper_face", "lower_face", "hair", "shoulders")[step % 4]
                    m = self.graft_masks[mask_name]
                    batch[b] = (1.0 - m) * batch[b] + m * pool_tensor[j]

            with self.model_lock:
                last_loss = self._rectified_flow_step(batch, cfg_drop_prob=0.15)
                self._update_ema(0.92 if step < 80 else 0.97)

            if (step + 1) % 50 == 0 or step == steps - 1:
                dt = time.monotonic() - t0
                print(f"  step {step + 1:3d}/{steps} | flow_loss={last_loss:.4f} | elapsed={dt:.1f}s")

        # Restore continual-learning LR
        for pg in self.optimizer.param_groups:
            pg["lr"] = self.cfg.online_lr

        self.save_checkpoint()
        print(f"[mirror.diffusion] Saved warm-start checkpoint -> {self.checkpoint_path}")
        return last_loss

    def compose_trait_target(
        self,
        collective_atlas: torch.Tensor,
        visitor_atlas: torch.Tensor,
        visitor_conf: torch.Tensor,
        blend_alpha: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Create a spatially expressive chimera target blending new visitor traits into collective bust.

        Instead of flat global opacity averaging (which turns faces gray after 10 visitors),
        each visitor leaves stronger localized imprints in randomized anatomical regions
        (e.g., eyes/brows OR lips/jaw OR hair volume + skin undertone) while softly blending
        overall geometry and color!
        """
        rng = np.random.default_rng()
        a = float(np.clip(blend_alpha, 0.16, 0.78))

        # Choose 2 salient anatomical regions for this visitor to leave a distinctive signature
        region_keys = list(self.graft_masks.keys())
        chosen = rng.choice(region_keys, size=2, replace=False)
        trait_mask = torch.full((1, self.template.H, self.template.W), a * 0.72, device=self.device)
        for key in chosen:
            boost = float(rng.uniform(0.32, 0.56)) * min(1.0, a * 2.2)
            trait_mask = torch.clamp(trait_mask + self.graft_masks[key] * boost, 0.0, 0.88)

        # Weight by how confidently the cameras observed each region of the visitor
        eff_mask = trait_mask * (0.35 + 0.65 * visitor_conf)

        # Slight saturation/contrast preservation so repeated blending stays sculptural and vivid
        blended = (1.0 - eff_mask) * collective_atlas + eff_mask * visitor_atlas
        # Keep subtle skin/color vibrancy around channel mean (RGB = channels 3..5)
        rgb = blended[3:6]
        luma = rgb.mean(dim=0, keepdim=True)
        blended[3:6] = torch.clamp(luma + (rgb - luma) * 1.06, -1.0, 1.0)
        return blended, eff_mask

    @torch.inference_mode()
    def encode_visitor(self, atlas: torch.Tensor) -> torch.Tensor:
        with self.model_lock:
            return self.ema_model.encode_identity(atlas.to(self.device))[0]

    def _run_online_continual_training(
        self,
        new_visitor: StoredVisitor,
        steps: int,
    ) -> None:
        """Background continual-learning loop mixing new visitor + gallery replay + chimeras."""
        if steps <= 0:
            return
        replay_pool = self.memory.sample_replay(min(8, len(self.memory.visitors)))
        v_atlas = new_visitor.atlas.to(self.device)
        v_conf = new_visitor.confidence.to(self.device)

        mask_names = list(self.graft_masks.keys())
        for s in range(steps):
            batch_x = [v_atlas]
            batch_c = [v_conf]

            # Add 2 replayed past visitors + 1 cross-visitor compositional chimera
            if replay_pool:
                for _ in range(min(2, len(replay_pool))):
                    past = replay_pool[int(np.random.randint(0, len(replay_pool)))]
                    batch_x.append(past.atlas.to(self.device))
                    batch_c.append(past.confidence.to(self.device))
                donor = replay_pool[int(np.random.randint(0, len(replay_pool)))]
                m = self.graft_masks[mask_names[s % len(mask_names)]]
                chimera = (1.0 - m) * donor.atlas.to(self.device) + m * v_atlas
                chimera_c = torch.maximum(donor.confidence.to(self.device), v_conf)
                batch_x.append(chimera)
                batch_c.append(chimera_c)

            x0 = torch.stack(batch_x, dim=0)
            conf = torch.stack(batch_c, dim=0)
            with self.model_lock:
                self._rectified_flow_step(x0, conf=conf, cfg_drop_prob=0.15)
                self._update_ema(self.cfg.ema_decay)

        # Persist updated custom diffusion weights every few visitors
        if self.memory.total_visitors % 3 == 0:
            self.save_checkpoint()

    def absorb_visitor(
        self,
        visitor_atlas: torch.Tensor,
        visitor_conf: torch.Tensor,
        preview_rgb: np.ndarray,
        async_train: bool = True,
    ) -> DiffusionMutationSession:
        """Absorb a newly captured gallery visitor into memory, continual learning, and live diffusion."""
        z_v = self.encode_visitor(visitor_atlas)
        stored, collective_z, blend_alpha = self.memory.add_visitor(
            atlas=visitor_atlas,
            confidence=visitor_conf,
            latent=z_v,
            preview_rgb=preview_rgb,
            min_blend=self.cfg.min_identity_blend,
        )

        # Launch continual online training in a background thread so 60 FPS rendering never stalls
        if async_train:
            if self._train_thread is None or not self._train_thread.is_alive():
                self._train_thread = threading.Thread(
                    target=self._run_online_continual_training,
                    args=(stored, self.cfg.online_train_steps),
                    name="mirror-online-diffusion-train",
                    daemon=True,
                )
                self._train_thread.start()
        else:
            self._run_online_continual_training(stored, self.cfg.online_train_steps)

        session = DiffusionMutationSession(
            engine=self,
            start_atlas=self.current_atlas,
            visitor_atlas=visitor_atlas,
            visitor_conf=visitor_conf,
            target_latent=collective_z,
            blend_alpha=blend_alpha,
        )
        return session

    def wait_for_training(self, timeout: float = 5.0) -> None:
        if self._train_thread is not None and self._train_thread.is_alive():
            self._train_thread.join(timeout=timeout)

    def shutdown(self) -> None:
        """Cleanly finish any in-flight background continual learning before process exit."""
        self.wait_for_training(timeout=5.0)

    def reset_gallery(self) -> None:
        self.wait_for_training(timeout=3.0)
        self.memory.reset()
        archetype = self.prior_gen.sample(seed=777, device=self.device, ethereal_seed=True)
        self.current_atlas = archetype.atlas.clone()
        with torch.inference_mode(), self.model_lock:
            self.memory.collective_latent = self.ema_model.encode_identity(self.current_atlas)[0].cpu()
        self.memory.save_collective_atlas(self.current_atlas)
