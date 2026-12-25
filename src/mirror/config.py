"""Configuration schema and YAML loader/saver for MIRROR."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List
import yaml


@dataclass
class AtlasConfig:
    height: int = 160
    width: int = 160
    front_focus_warp: float = 0.42
    max_displacement: float = 0.45
    aura_gaussians: int = 2400


@dataclass
class CameraConfig:
    indices: List[int] = field(default_factory=list)
    max_cameras: int = 3
    width: int = 640
    height: int = 480
    fps: int = 30
    yaw_priors_deg: List[float] = field(default_factory=lambda: [0.0, -45.0, 45.0])
    use_depth_anything: bool = True
    depth_model_id: str = "depth-anything/Depth-Anything-V2-Small-hf"
    demo_mode: bool = False


@dataclass
class DiffusionConfig:
    latent_dim: int = 64
    base_channels: int = 48
    checkpoint_path: str = "checkpoints/mirror_prior.pt"
    memory_dir: str = "data/gallery_memory"
    export_dir: str = "data/exports"
    auto_warmstart_steps: int = 220
    online_train_steps: int = 28
    online_lr: float = 2.5e-4
    ema_decay: float = 0.96
    max_memory_visitors: int = 64
    diffusion_peak_noise: float = 0.44
    forward_anim_seconds: float = 1.1
    reverse_steps: int = 24
    reverse_step_interval: float = 0.09
    cfg_scale: float = 2.0
    visitor_guidance: float = 0.42
    min_identity_blend: float = 0.20


@dataclass
class InteractionConfig:
    scan_hold_seconds: float = 1.8
    scan_samples: int = 6
    re_mutate_cooldown: float = 14.0
    new_visitor_threshold: float = 0.34
    mirror_pose_strength: float = 0.65
    mirror_expr_strength: float = 0.78
    idle_breath_speed: float = 0.85
    idle_sway_deg: float = 7.0


@dataclass
class HologramConfig:
    mode: str = "pyramid4"
    fullscreen: bool = False
    window_width: int = 1080
    window_height: int = 1080
    view_resolution: int = 420
    mirror_horizontal: bool = True
    invert_pyramid: bool = False
    center_gap: float = 0.13
    view_scale: float = 0.92
    camera_distance: float = 6.5
    fov_deg: float = 34.0
    brightness: float = 1.04
    contrast: float = 1.10
    rim_glow: float = 0.26
    splat_scale_mult: float = 1.06
    show_hud: bool = False


@dataclass
class MirrorConfig:
    atlas: AtlasConfig = field(default_factory=AtlasConfig)
    cameras: CameraConfig = field(default_factory=CameraConfig)
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)
    interaction: InteractionConfig = field(default_factory=InteractionConfig)
    hologram: HologramConfig = field(default_factory=HologramConfig)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "MirrorConfig":
        cfg = cls()
        if path is None:
            return cfg
        p = Path(path)
        if not p.exists():
            return cfg
        with p.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

        for section_name, section_cls in [
            ("atlas", AtlasConfig),
            ("cameras", CameraConfig),
            ("diffusion", DiffusionConfig),
            ("interaction", InteractionConfig),
            ("hologram", HologramConfig),
        ]:
            if section_name in raw and isinstance(raw[section_name], dict):
                valid = {
                    k: v
                    for k, v in raw[section_name].items()
                    if hasattr(section_cls, k)
                }
                setattr(cfg, section_name, section_cls(**valid))
        return cfg

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            yaml.safe_dump(asdict(self), f, sort_keys=False)
