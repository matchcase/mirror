"""Toggleable Operator Studio HUD rendered into a lightweight RGBA overlay.

Press [Tab] at runtime to reveal/hide:
  - Installation state (IDLE / TRACKING / SCANNING / DIFFUSING / LIVING MIRROR)
  - Active cameras (1–3) with live face landmark bounding overlays
  - Live 10-channel UV-Gaussian Atlas preview (RGB albedo + 3D depth displacement)
  - Persistent Gallery Memory filmstrip of past visitors + total visitor count
  - Live optical calibration readouts & hotkeys
"""

from __future__ import annotations

from typing import List, Optional

import cv2
import numpy as np
import torch

from mirror.capture.cameras import CameraFrame
from mirror.capture.perception import FaceObservation
from mirror.config import HologramConfig


class OperatorHUD:
    """Draws a crisp semi-transparent studio diagnostic overlay over the hologram display."""

    def __init__(self) -> None:
        self._font = cv2.FONT_HERSHEY_SIMPLEX

    def render_overlay(
        self,
        width: int,
        height: int,
        *,
        state_name: str,
        fps: float,
        visitor_count: int,
        online_steps: int,
        last_loss: float,
        diffusion_progress: float,
        scan_progress: float,
        hologram_cfg: HologramConfig,
        atlas: torch.Tensor,
        frames: List[CameraFrame],
        observations: List[FaceObservation],
        recent_thumbs: List[np.ndarray],
        num_gaussians: int,
        demo_mode: bool = False,
    ) -> np.ndarray:
        """Return (H, W, 4) uint8 RGBA HUD overlay."""
        canvas = np.zeros((height, width, 4), dtype=np.uint8)

        # --- Top status bar ---
        bar_h = 54
        canvas[:bar_h, :, :3] = (10, 14, 22)
        canvas[:bar_h, :, 3] = 205

        title = (
            f"MIRROR  |  STATE: {state_name.upper()}  |  VISITORS: {visitor_count}  |  "
            f"3DGS: {num_gaussians:,}  |  {fps:4.1f} FPS"
        )
        self._put_text(canvas, title, (16, 22), 0.55, (210, 245, 255))

        sub = (
            f"MODE: {hologram_cfg.mode}  |  MIRROR-H: {int(hologram_cfg.mirror_horizontal)}  |  "
            f"INVERT: {int(hologram_cfg.invert_pyramid)}  |  GAP: {hologram_cfg.center_gap:.2f}  |  "
            f"SCALE: {hologram_cfg.view_scale:.2f}  |  FLOW STEPS: {online_steps} (loss {last_loss:.3f})"
        )
        if demo_mode:
            sub += "  |  [DEMO SIM]"
        self._put_text(canvas, sub, (16, 44), 0.42, (150, 190, 215))

        # --- Left panel: Live Camera Feeds (up to 3) ---
        cam_w, cam_h = 192, 144
        x0 = 14
        y0 = bar_h + 14
        obs_by_slot = {o.slot_id: o for o in observations}

        if frames:
            for idx, cf in enumerate(frames[:3]):
                cy = y0 + idx * (cam_h + 10)
                if cy + cam_h > height - 80:
                    break
                thumb = cv2.resize(cf.rgb, (cam_w, cam_h), interpolation=cv2.INTER_AREA)
                # Draw subtle landmark dots if face detected in this camera
                obs = obs_by_slot.get(cf.slot_id)
                if obs is not None:
                    sx = cam_w / max(cf.rgb.shape[1], 1)
                    sy = cam_h / max(cf.rgb.shape[0], 1)
                    pts = obs.landmarks_2d[::6]
                    for px, py in pts:
                        ix, iy = int(px * sx), int(py * sy)
                        if 0 <= ix < cam_w and 0 <= iy < cam_h:
                            thumb[iy, ix] = (90, 240, 255)
                    pitch, yaw, _ = obs.head_euler_rad
                    lbl = f"CAM {cf.camera_index}  yaw:{np.degrees(yaw):+.0f}deg"
                    border_col = (80, 235, 255)
                else:
                    lbl = f"CAM {cf.camera_index}  (no face)"
                    border_col = (90, 100, 120)

                canvas[cy : cy + cam_h, x0 : x0 + cam_w, :3] = thumb
                canvas[cy : cy + cam_h, x0 : x0 + cam_w, 3] = 235
                cv2.rectangle(canvas, (x0, cy), (x0 + cam_w, cy + cam_h), (*border_col, 255), 1)
                self._put_text(canvas, lbl, (x0 + 6, cy + 16), 0.38, border_col)
        else:
            box_h = 64
            canvas[y0 : y0 + box_h, x0 : x0 + cam_w, :3] = (16, 20, 30)
            canvas[y0 : y0 + box_h, x0 : x0 + cam_w, 3] = 200
            msg = "DEMO SIMULATOR ACTIVE" if demo_mode else "NO PHYSICAL CAMERA"
            self._put_text(canvas, msg, (x0 + 10, y0 + 28), 0.40, (120, 225, 255))
            self._put_text(canvas, "[SPACE] Summon visitor", (x0 + 10, y0 + 48), 0.38, (180, 200, 220))

        # --- Right panel: Live 10-Channel UV-Gaussian Atlas (RGB + 3D Depth Offset) ---
        uv_size = 164
        rx = width - uv_size - 14
        ry = bar_h + 14
        if rx > cam_w + 30 and ry + uv_size * 2 + 40 < height:
            a_np = atlas.detach().cpu().float().numpy()
            rgb_uv = np.clip((a_np[3:6].transpose(1, 2, 0) + 1.0) * 127.5, 0, 255).astype(np.uint8)
            rgb_uv = cv2.resize(rgb_uv, (uv_size, uv_size), interpolation=cv2.INTER_LINEAR)
            canvas[ry : ry + uv_size, rx : rx + uv_size, :3] = rgb_uv
            canvas[ry : ry + uv_size, rx : rx + uv_size, 3] = 235
            cv2.rectangle(canvas, (rx, ry), (rx + uv_size, ry + uv_size), (100, 210, 255, 255), 1)
            self._put_text(canvas, "UV-GS ALBEDO (360)", (rx + 6, ry + 16), 0.38, (220, 245, 255))

            ry2 = ry + uv_size + 12
            disp_mag = np.linalg.norm(a_np[0:3], axis=0)
            disp_u8 = np.clip(disp_mag * 260.0, 0, 255).astype(np.uint8)
            disp_col = cv2.applyColorMap(disp_u8, cv2.COLORMAP_INFERNO)
            disp_col = cv2.cvtColor(disp_col, cv2.COLOR_BGR2RGB)
            disp_col = cv2.resize(disp_col, (uv_size, uv_size), interpolation=cv2.INTER_LINEAR)
            canvas[ry2 : ry2 + uv_size, rx : rx + uv_size, :3] = disp_col
            canvas[ry2 : ry2 + uv_size, rx : rx + uv_size, 3] = 235
            cv2.rectangle(canvas, (rx, ry2), (rx + uv_size, ry2 + uv_size), (255, 160, 100, 255), 1)
            self._put_text(canvas, "3D GEOMETRY DELTA", (rx + 6, ry2 + 16), 0.38, (255, 225, 190))

        # --- Bottom bar: Progress bar + Gallery Memory Filmstrip + Hotkeys ---
        bot_h = 86
        by = height - bot_h
        canvas[by:, :, :3] = (10, 14, 22)
        canvas[by:, :, 3] = 205

        # Scan / Diffusion progress bar
        if scan_progress > 0.01 or diffusion_progress > 0.01:
            is_diff = diffusion_progress > 0.01
            prog = diffusion_progress if is_diff else scan_progress
            bar_col = (90, 230, 255) if is_diff else (130, 255, 175)
            bx0, bx1 = 16, width - 16
            bw = int((bx1 - bx0) * np.clip(prog, 0.0, 1.0))
            canvas[by + 4 : by + 10, bx0 : bx0 + bw, :3] = bar_col
            canvas[by + 4 : by + 10, bx0 : bx0 + bw, 3] = 255

        # Recent visitor memory filmstrip
        th_sz = 46
        tx = 16
        ty = by + 16
        for thumb in recent_thumbs[:8]:
            if tx + th_sz > width - 320:
                break
            sm = cv2.resize(thumb, (th_sz, th_sz), interpolation=cv2.INTER_AREA)
            canvas[ty : ty + th_sz, tx : tx + th_sz, :3] = sm
            canvas[ty : ty + th_sz, tx : tx + th_sz, 3] = 240
            cv2.rectangle(canvas, (tx, ty), (tx + th_sz, ty + th_sz), (130, 190, 220, 255), 1)
            tx += th_sz + 6

        help_line = (
            "[Tab] HUD  [M] Mode  [F] Mirror  [I] InvertPyr  [ / ] Gap  -/= Scale  "
            "[Space] Mutate  [S] Export .PLY  [Ctrl+S] Save Calib  [R] Reset  [Esc] Quit"
        )
        self._put_text(canvas, help_line, (16, height - 10), 0.37, (175, 205, 225))
        return canvas

    def _put_text(
        self,
        canvas: np.ndarray,
        text: str,
        org: tuple[int, int],
        scale: float,
        color_rgb: tuple[int, int, int],
    ) -> None:
        # Shadow + crisp foreground text in RGBA
        cv2.putText(canvas, text, (org[0] + 1, org[1] + 1), self._font, scale, (0, 0, 0, 220), 2, cv2.LINE_AA)
        cv2.putText(canvas, text, org, self._font, scale, (*color_rgb, 255), 1, cv2.LINE_AA)
