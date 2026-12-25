"""Persistent Gallery Memory Bank with reservoir sampling and hyperspherical SLERP collective identity."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import random
import threading
import time
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def slerp(z1: torch.Tensor, z2: torch.Tensor, alpha: float) -> torch.Tensor:
    """Spherical linear interpolation on the unit hypersphere S^{D-1}."""
    z1_n = F.normalize(z1, dim=-1, eps=1e-6)
    z2_n = F.normalize(z2, dim=-1, eps=1e-6)
    dot = torch.clamp(torch.sum(z1_n * z2_n, dim=-1, keepdim=True), -0.9995, 0.9995)
    omega = torch.acos(dot)
    sin_omega = torch.sin(omega)
    t = float(np.clip(alpha, 0.0, 1.0))
    use_lerp = sin_omega.abs() < 1e-4
    w1 = torch.sin((1.0 - t) * omega) / torch.where(use_lerp, torch.ones_like(sin_omega), sin_omega)
    w2 = torch.sin(t * omega) / torch.where(use_lerp, torch.ones_like(sin_omega), sin_omega)
    res = torch.where(use_lerp, (1.0 - t) * z1_n + t * z2_n, w1 * z1_n + w2 * z2_n)
    return F.normalize(res, dim=-1, eps=1e-6)


@dataclass
class StoredVisitor:
    visitor_id: int
    timestamp: float
    atlas: torch.Tensor        # (10, H, W) CPU float32
    confidence: torch.Tensor   # (1, H, W) CPU float32
    latent: torch.Tensor       # (D,) CPU float32 unit vector
    preview_rgb: np.ndarray    # (128, 128, 3) uint8


class GalleryMemoryBank:
    """Stores past visitors on disk and maintains the collective identity across gallery restarts."""

    def __init__(
        self,
        memory_dir: str | Path,
        latent_dim: int = 64,
        max_visitors: int = 64,
    ) -> None:
        self.memory_dir = Path(memory_dir)
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        self.latent_dim = latent_dim
        self.max_visitors = max_visitors

        self.total_visitors: int = 0
        self.visitors: List[StoredVisitor] = []
        self.collective_latent: Optional[torch.Tensor] = None
        self.collective_atlas: Optional[torch.Tensor] = None
        self._lock = threading.RLock()
        self._load_from_disk()

    @property
    def state_file(self) -> Path:
        return self.memory_dir / "gallery_state.json"

    @property
    def collective_file(self) -> Path:
        return self.memory_dir / "collective_atlas.npz"

    def _load_from_disk(self) -> None:
        if not self.state_file.exists():
            return
        try:
            with self.state_file.open("r", encoding="utf-8") as f:
                meta = json.load(f)
            self.total_visitors = int(meta.get("total_visitors", 0))
            if "collective_latent" in meta and meta["collective_latent"] is not None:
                z = torch.tensor(meta["collective_latent"], dtype=torch.float32)
                if z.numel() == self.latent_dim:
                    self.collective_latent = F.normalize(z, dim=-1)

            if self.collective_file.exists():
                data = np.load(self.collective_file)
                self.collective_atlas = torch.from_numpy(data["atlas"].astype(np.float32))

            for entry in meta.get("stored_files", []):
                vp = self.memory_dir / entry
                if not vp.exists():
                    continue
                d = np.load(vp)
                self.visitors.append(
                    StoredVisitor(
                        visitor_id=int(d["visitor_id"]),
                        timestamp=float(d["timestamp"]),
                        atlas=torch.from_numpy(d["atlas"].astype(np.float32)),
                        confidence=torch.from_numpy(d["confidence"].astype(np.float32)),
                        latent=torch.from_numpy(d["latent"].astype(np.float32)),
                        preview_rgb=d["preview_rgb"].astype(np.uint8),
                    )
                )
        except Exception as exc:
            print(f"[mirror.memory] Warning: could not load gallery memory ({exc}); starting fresh.")
            self.visitors.clear()
            self.total_visitors = 0

    def _save_state_meta(self) -> None:
        with self._lock:
            stored_files = [f"visitor_{v.visitor_id:05d}.npz" for v in self.visitors]
            meta = {
                "total_visitors": self.total_visitors,
                "collective_latent": (
                    self.collective_latent.detach().cpu().tolist()
                    if self.collective_latent is not None
                    else None
                ),
                "stored_files": stored_files,
            }
            tmp_path = self.state_file.with_suffix(".json.tmp")
            with tmp_path.open("w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)
            os.replace(tmp_path, self.state_file)

    def save_collective_atlas(self, atlas: torch.Tensor) -> None:
        with self._lock:
            self.collective_atlas = atlas.detach().cpu().float().clone()
            tmp_path = self.memory_dir / "collective_atlas.tmp.npz"
            np.savez_compressed(tmp_path, atlas=self.collective_atlas.numpy())
            os.replace(tmp_path, self.collective_file)
            self._save_state_meta()

    def add_visitor(
        self,
        atlas: torch.Tensor,
        confidence: torch.Tensor,
        latent: torch.Tensor,
        preview_rgb: np.ndarray,
        min_blend: float = 0.20,
    ) -> Tuple[StoredVisitor, torch.Tensor, float]:
        """Register a new visitor, update collective identity via SLERP, and persist to disk."""
        with self._lock:
            self.total_visitors += 1
            vid = self.total_visitors
            z_cpu = F.normalize(latent.detach().cpu().float().reshape(-1), dim=-1)
            a_cpu = atlas.detach().cpu().float().clone()
            c_cpu = confidence.detach().cpu().float().clone()

            # Adaptive SLERP blend: early visitors reshape strongly; later visitors still leave a clear mark
            alpha = max(float(min_blend), 1.0 / float(np.sqrt(self.total_visitors + 0.5)))
            if self.collective_latent is None:
                self.collective_latent = z_cpu.clone()
            else:
                self.collective_latent = slerp(self.collective_latent, z_cpu, alpha)

            sv = StoredVisitor(
                visitor_id=vid,
                timestamp=time.time(),
                atlas=a_cpu,
                confidence=c_cpu,
                latent=z_cpu,
                preview_rgb=preview_rgb.astype(np.uint8),
            )

            # Reservoir-like eviction preserving both early & recent gallery history
            if len(self.visitors) < self.max_visitors:
                self.visitors.append(sv)
            else:
                replace_idx = random.randrange(0, self.max_visitors)
                old = self.visitors[replace_idx]
                old_path = self.memory_dir / f"visitor_{old.visitor_id:05d}.npz"
                if old_path.exists():
                    old_path.unlink(missing_ok=True)
                self.visitors[replace_idx] = sv

            v_final = self.memory_dir / f"visitor_{vid:05d}.npz"
            v_tmp = self.memory_dir / f"visitor_{vid:05d}.tmp.npz"
            np.savez_compressed(
                v_tmp,
                visitor_id=np.int64(vid),
                timestamp=np.float64(sv.timestamp),
                atlas=a_cpu.numpy(),
                confidence=c_cpu.numpy(),
                latent=z_cpu.numpy(),
                preview_rgb=sv.preview_rgb,
            )
            os.replace(v_tmp, v_final)
            self._save_state_meta()
            return sv, self.collective_latent.clone(), alpha

    def sample_replay(self, count: int) -> List[StoredVisitor]:
        with self._lock:
            if not self.visitors:
                return []
            k = min(count, len(self.visitors))
            return random.sample(self.visitors, k)

    def recent_thumbnails(self, limit: int = 8) -> List[np.ndarray]:
        with self._lock:
            ordered = sorted(self.visitors, key=lambda v: v.visitor_id, reverse=True)
            return [v.preview_rgb for v in ordered[:limit]]

    def reset(self) -> None:
        with self._lock:
            for p in self.memory_dir.glob("*.npz"):
                p.unlink(missing_ok=True)
            if self.state_file.exists():
                self.state_file.unlink(missing_ok=True)
            self.visitors.clear()
            self.total_visitors = 0
            self.collective_latent = None
            self.collective_atlas = None
