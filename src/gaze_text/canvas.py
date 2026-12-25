"""Full-screen gallery typography renderer and spatial gaze-attention field for GAZE-TEXT."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Optional, Tuple

import cv2
import numpy as np
import pygame

from gaze_text.eye_tracker import ViewerGaze


# Soft per-viewer halo colors when multiple gallery visitors read together
VIEWER_HALO_COLORS = [
    (255, 196, 108),  # Warm amber-gold
    (126, 224, 255),  # Pale cyan-ice
    (255, 146, 168),  # Soft rose
    (168, 240, 188),  # Sage-mint
]


@dataclass
class TokenLayout:
    token_idx: int
    text: str
    is_masked: bool
    x: float
    y: float
    w: float
    h: float

    @property
    def cx(self) -> float:
        return self.x + 0.5 * self.w

    @property
    def cy(self) -> float:
        return self.y + 0.5 * self.h


class GazeAttentionField:
    """Tracks continuous per-token gaze attention accumulated across 1–4 simultaneous viewers."""

    def __init__(self, seq_len: int) -> None:
        self.seq_len = seq_len
        self.attention = np.zeros(seq_len, dtype=np.float32)         # [0, 1] accumulated gaze energy
        self.instant_heat = np.zeros(seq_len, dtype=np.float32)      # [0, 1] instantaneous fixation glow
        self.birth_flash = np.zeros(seq_len, dtype=np.float32)       # [0, 1] flash when token crystallizes
        self.anchor_mask = np.zeros(seq_len, dtype=bool)             # tokens preserved from previous pass

    def reset_for_new_pass(self, kept_mask: np.ndarray) -> None:
        self.anchor_mask = kept_mask.astype(bool).copy()
        # Preserve glowing warmth on anchored tokens; clear peripheral tokens for fresh accumulation
        self.attention = np.where(kept_mask, np.clip(self.attention * 0.75, 0.35, 1.0), 0.0).astype(np.float32)
        self.instant_heat[:] = 0.0

    def trigger_birth(self, just_unmasked: np.ndarray) -> None:
        self.birth_flash = np.where(just_unmasked, 1.0, self.birth_flash).astype(np.float32)

    def update(
        self,
        dt: float,
        layouts: List[TokenLayout],
        viewers: List[ViewerGaze],
        win_w: int,
        win_h: int,
        accumulating: bool = True,
    ) -> None:
        dt = float(np.clip(dt, 0.0, 0.1))
        # Decay birth sparkles & instantaneous gaze spotlight smoothly
        self.birth_flash = np.maximum(0.0, self.birth_flash - dt * 1.55)
        self.instant_heat *= math.exp(-dt * 5.5)

        if not layouts:
            return

        if accumulating:
            # Gentle decay on unattended words so lingered phrases retain memory during the reading cycle
            self.attention *= math.exp(-dt * 0.065)

        if not viewers:
            return

        # Elliptical reading perceptual span: wider horizontally along text lines than vertically
        ry = max(44.0, 0.085 * min(win_w, win_h))
        rx = ry * 1.65
        inv_2rx2 = 1.0 / (2.0 * rx * rx)
        inv_2ry2 = 1.0 / (2.0 * ry * ry)

        cxs = np.array([tl.cx for tl in layouts], dtype=np.float32)
        cys = np.array([tl.cy for tl in layouts], dtype=np.float32)
        idxs = np.array([tl.token_idx for tl in layouts], dtype=np.int32)
        unmasked = np.array([not tl.is_masked for tl in layouts], dtype=bool)

        for v in viewers:
            px = float(v.x) * win_w
            py = float(v.y) * win_h
            dx = cxs - px
            dy = cys - py
            w = np.exp(-(dx * dx * inv_2rx2 + dy * dy * inv_2ry2)) * float(v.confidence)
            self.instant_heat[idxs] = np.maximum(self.instant_heat[idxs], w)
            if accumulating:
                gain = np.where(unmasked, w * dt * 0.72, 0.0)
                self.attention[idxs] = np.clip(self.attention[idxs] + gain, 0.0, 1.0)

    def select_anchors_for_next_pass(
        self,
        token_texts: List[str],
        keep_fraction: float = 0.24,
        min_keep: int = 12,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Choose gazed high-attention tokens to anchor intact + compute Transformer gaze_weights.

        Expands kept positions to complete whole words and 1-neighbor context so anchored
        phrases stay syntactically clean when the rest of the screen re-diffuses around them.
        """
        S = self.seq_len
        att = self.attention.copy()
        max_att = float(att.max())

        if max_att < 0.08:
            # If nobody looked yet, preserve a small poetic scattering so the canvas still evolves organically
            rng = np.random.default_rng()
            kept = np.zeros(S, dtype=bool)
            centers = rng.choice(np.arange(4, max(5, S - 4)), size=min(4, max(1, S // 40)), replace=False)
            for c in centers:
                kept[max(0, c - 2) : min(S, c + 3)] = True
            gaze_w = kept.astype(np.float32) * 0.6
            return kept, gaze_w

        # Pick top gazed tokens above threshold
        target_k = max(min_keep, int(S * float(np.clip(keep_fraction, 0.08, 0.55))))
        order = np.argsort(att)[::-1]
        thresh = max(0.14, float(att[order[min(target_k, S - 1)]]))
        kept = att >= thresh

        # Complete whole BPE words: if a subword is kept, also keep its leading/trailing subword pieces
        for i in range(S):
            if kept[i]:
                # Walk backward to word start (token starting with space or newline)
                j = i
                while j > 0 and token_texts[j] and not token_texts[j][0].isspace():
                    j -= 1
                    kept[j] = True
                # Walk forward to word end
                j = i + 1
                while j < S and token_texts[j] and not token_texts[j][0].isspace():
                    kept[j] = True
                    j += 1

        # Normalize Transformer attention bias weights (strongest on the exact gazed words!)
        gaze_w = np.clip(att / max(max_att, 1e-4), 0.0, 1.0)
        # Boost kept anchors gently so MDLM self-attention locks tightly onto their semantics
        gaze_w = np.where(kept, np.maximum(gaze_w, 0.55), gaze_w * 0.20).astype(np.float32)
        return kept, gaze_w


class TypographyCanvas:
    """Museum-grade Pygame typography renderer for full-screen live text diffusion."""

    _MASK_GLYPHS = ("·", "░", "▒", "∘", "∶", "⋯")

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self._font_size = 0
        self._font: Optional[pygame.font.Font] = None
        self._font_bold: Optional[pygame.font.Font] = None
        self._font_hud: Optional[pygame.font.Font] = None
        self._halo_surf_cache: dict[tuple[int, tuple[int, int, int]], pygame.Surface] = {}
        self._ensure_fonts(width, height, seq_len=240)

    def _ensure_fonts(self, width: int, height: int, seq_len: int) -> None:
        # Choose crisp editorial serif/sans font scaled dynamically to fill the whole screen
        area = float(width * height)
        # Heuristic: target ~85% screen text fill for `seq_len` tokens (~5.5 chars avg per token)
        est_px = int(math.sqrt(area / max(seq_len * 3.8, 100.0)))
        size = int(np.clip(est_px, 18, 44))
        if size == self._font_size and self._font is not None:
            return
        self._font_size = size
        candidates = ["DejaVu Serif", "Liberation Serif", "Georgia", "Noto Serif", "DejaVu Sans", "monospace"]
        self._font = pygame.font.SysFont(candidates, size)
        self._font_bold = pygame.font.SysFont(candidates, size, bold=True)
        self._font_hud = pygame.font.SysFont(["DejaVu Sans Mono", "monospace"], 14)

    def _get_radial_halo(self, radius: int, color: Tuple[int, int, int]) -> pygame.Surface:
        r = max(24, (radius // 8) * 8)
        key = (r, color)
        if key in self._halo_surf_cache:
            return self._halo_surf_cache[key]
        d = r * 2
        yy, xx = np.mgrid[0:d, 0:d].astype(np.float32)
        dist2 = ((xx - r) ** 2 + (yy - r) ** 2) / float(r * r)
        # Smooth radial falloff that reaches exact 0 at circle edge -> zero square seam!
        radial = np.exp(-dist2 * 3.2) * np.clip(1.0 - dist2, 0.0, 1.0)
        # Premultiply RGB directly for pygame.BLEND_RGB_ADD (which ignores alpha channel!)
        surf = pygame.Surface((d, d))
        arr_rgb = pygame.surfarray.pixels3d(surf)
        intensity = 0.22
        arr_rgb[:, :, 0] = np.clip(color[0] * radial.T * intensity, 0, 255).astype(np.uint8)
        arr_rgb[:, :, 1] = np.clip(color[1] * radial.T * intensity, 0, 255).astype(np.uint8)
        arr_rgb[:, :, 2] = np.clip(color[2] * radial.T * intensity, 0, 255).astype(np.uint8)
        del arr_rgb
        self._halo_surf_cache[key] = surf
        return surf

    def compute_layout(
        self,
        token_ids: np.ndarray,
        token_texts: List[str],
        ghost_texts: List[str],
        mask_id: int,
        width: int,
        height: int,
    ) -> List[TokenLayout]:
        """Flow all tokens edge-to-edge across the display with whole-word line wrapping."""
        S = len(token_ids)
        self._ensure_fonts(width, height, seq_len=S)
        assert self._font is not None

        margin_x = int(width * 0.065)
        margin_y = int(height * 0.075)
        max_x = width - margin_x
        line_h = int(self._font.get_linesize() * 1.24)
        mask_w_unit = self._font.size("m")[0]

        layouts: List[TokenLayout] = []
        cur_x = float(margin_x)
        cur_y = float(margin_y)

        i = 0
        while i < S:
            is_m = int(token_ids[i]) == mask_id
            raw = token_texts[i] if not is_m else ghost_texts[i]

            # Handle explicit paragraph newlines gracefully without eating too much vertical space
            if not is_m and "\n" in raw:
                cleaned = raw.replace("\n", " ")
                if raw.count("\n") >= 2 and cur_x > margin_x + 40:
                    cur_x = float(margin_x)
                    cur_y += line_h * 1.15
                raw = cleaned

            # Group contiguous unmasked subwords so words never break mid-word across lines
            if not is_m:
                group_indices = [i]
                group_texts = [raw]
                j = i + 1
                while j < S and int(token_ids[j]) != mask_id:
                    nxt = token_texts[j]
                    if not nxt or nxt[0].isspace() or "\n" in nxt:
                        break
                    group_indices.append(j)
                    group_texts.append(nxt)
                    j += 1

                # Strip leading space if at start of a line
                if cur_x <= margin_x + 1.0 and group_texts[0].startswith(" "):
                    group_texts[0] = group_texts[0].lstrip(" ")

                word_w = sum(self._font.size(t)[0] for t in group_texts)
                if cur_x + word_w > max_x and cur_x > margin_x + 1.0:
                    cur_x = float(margin_x)
                    cur_y += line_h
                    if group_texts[0].startswith(" "):
                        group_texts[0] = group_texts[0].lstrip(" ")

                for gi, gt in zip(group_indices, group_texts):
                    tw, th = self._font.size(gt if gt else " ")
                    if cur_y + th <= height - margin_y * 0.5:
                        layouts.append(TokenLayout(gi, gt, False, cur_x, cur_y, float(max(tw, 4)), float(th)))
                    cur_x += tw
                i = j
            else:
                # Masked slot: reserve clean probabilistic ghost width
                g_clean = (raw or "").replace("\n", " ").strip()
                if not g_clean:
                    g_clean = "····"
                display = (" " if cur_x > margin_x + 1.0 else "") + g_clean[:9]
                tw = max(self._font.size(display)[0], int(mask_w_unit * 2.4))
                th = self._font.get_height()
                if cur_x + tw > max_x and cur_x > margin_x + 1.0:
                    cur_x = float(margin_x)
                    cur_y += line_h
                    display = display.lstrip(" ")
                    tw = max(self._font.size(display)[0], int(mask_w_unit * 2.4))
                if cur_y + th <= height - margin_y * 0.5:
                    layouts.append(TokenLayout(i, display, True, cur_x, cur_y, float(tw), float(th)))
                cur_x += tw
                i += 1

        return layouts

    def draw(
        self,
        surface: pygame.Surface,
        layouts: List[TokenLayout],
        field: GazeAttentionField,
        viewers: List[ViewerGaze],
        *,
        time_sec: float,
        phase: str,
        pass_num: int,
        phase_progress: float,
        gaze_strength: float,
        fps: float,
        show_hud: bool = False,
        webcam_rgb: Optional[np.ndarray] = None,
        top_words: List[str] | None = None,
        calibration_target: Optional[Tuple[float, float, int, float]] = None,
    ) -> None:
        """Render the complete gallery text-diffusion artwork onto `surface`."""
        W, H = surface.get_size()
        assert self._font is not None and self._font_bold is not None and self._font_hud is not None

        # Deep gallery obsidian backdrop
        surface.fill((7, 9, 13))

        # 1. Soft radial gaze halos beneath text (one subtle luminous pool per tracked viewer)
        halo_r = int(max(112, 0.16 * min(W, H)))
        for idx, v in enumerate(viewers):
            col = VIEWER_HALO_COLORS[idx % len(VIEWER_HALO_COLORS)]
            halo = self._get_radial_halo(halo_r, col)
            gx, gy = int(v.x * W), int(v.y * H)
            surface.blit(
                halo,
                (gx - halo.get_width() // 2, gy - halo.get_height() // 2),
                special_flags=pygame.BLEND_RGB_ADD,
            )

        # 2. Render every token with attention-driven luminance, warm gold highlights, & diffusion shimmer
        for tl in layouts:
            idx = tl.token_idx
            att = float(field.attention[idx])
            inst = float(field.instant_heat[idx])
            flash = float(field.birth_flash[idx])
            is_anchor = bool(field.anchor_mask[idx])

            if tl.is_masked:
                # Shimmering masked probability mist: faint fluctuating candidate ghost + subtle density glyph
                wave = 0.5 + 0.5 * math.sin(time_sec * 9.0 + idx * 0.73)
                c_r = int(28 + 26 * wave + 35 * inst)
                c_g = int(42 + 34 * wave + 35 * inst)
                c_b = int(60 + 46 * wave + 45 * inst)
                # Alternate subtly between candidate ghost word and shimmering mask dots
                if ((int(time_sec * 11) + idx * 3) % 7) == 0:
                    glyph = self._MASK_GLYPHS[(idx + int(time_sec * 8)) % len(self._MASK_GLYPHS)]
                    txt_show = (" " if tl.text.startswith(" ") else "") + glyph * max(2, min(len(tl.text.strip()), 5))
                else:
                    txt_show = tl.text
                surf_t = self._font.render(txt_show, True, (c_r, c_g, c_b))
                jitter_y = math.sin(time_sec * 16.0 + idx * 1.9) * 1.2
                surface.blit(surf_t, (int(tl.x), int(tl.y + jitter_y)))
            else:
                heat = float(np.clip(att * 0.90 + inst * 0.55 + (0.28 if is_anchor else 0.0), 0.0, 1.0))

                # Subtle warm amber highlight veil behind high-attention phrases (no jarring box seams)
                if heat > 0.30:
                    glow_a = int(np.clip((heat - 0.30) * 38.0, 0, 26))
                    glow_box = pygame.Surface((int(tl.w) + 2, int(tl.h)), pygame.SRCALPHA)
                    glow_box.fill((255, 198, 92, glow_a))
                    surface.blit(glow_box, (int(tl.x) - 1, int(tl.y)))

                # Interpolate ink color: cool pewter -> warm ivory -> incandescent amber-gold + cyan birth flash
                base_r = 96 + 159 * heat
                base_g = 106 + 124 * heat - 14 * (heat ** 2)
                base_b = 124 + 54 * heat - 58 * (heat ** 2)

                # Blend pale-cyan crystallization spark when newly unmasked
                r = int(np.clip(base_r * (1.0 - flash) + 165 * flash, 0, 255))
                g = int(np.clip(base_g * (1.0 - flash) + 245 * flash, 0, 255))
                b = int(np.clip(base_b * (1.0 - flash) + 255 * flash, 0, 255))

                # Keep exact regular-font metrics so kerning never collides when words heat up
                surf_t = self._font.render(tl.text, True, (r, g, b))
                surface.blit(surf_t, (int(tl.x), int(tl.y)))

                # Delicate golden attention underline for strongly gazed words
                if att > 0.42:
                    ua = int(np.clip((att - 0.42) * 260, 0, 165))
                    u_line = pygame.Surface((max(2, int(tl.w) - 2), 2), pygame.SRCALPHA)
                    u_line.fill((255, 206, 112, ua))
                    surface.blit(u_line, (int(tl.x) + 1, int(tl.y + tl.h - 2)))

        # 3. Ultra-subtle bottom timeline hair-line indicating dwell / diffusion progress
        bar_w = int((W - 80) * float(np.clip(phase_progress, 0.0, 1.0)))
        bar_col = (120, 225, 255) if phase == "diffusing" else (245, 195, 108)
        pygame.draw.rect(surface, (22, 26, 34), (40, H - 14, W - 80, 2))
        if bar_w > 0:
            pygame.draw.rect(surface, bar_col, (40, H - 14, bar_w, 2))

        # 4. Interactive 4-Corner Eye Calibration Overlay (when [C] is active)
        if calibration_target is not None:
            tx, ty, step_idx, hold_frac = calibration_target
            cx, cy = int(tx * W), int(ty * H)
            dim = pygame.Surface((W, H), pygame.SRCALPHA)
            dim.fill((5, 7, 11, 175))
            surface.blit(dim, (0, 0))
            rad = int(28 - 10 * hold_frac)
            pygame.draw.circle(surface, (255, 210, 120), (cx, cy), rad, 2)
            pygame.draw.circle(surface, (255, 240, 200), (cx, cy), 5)
            msg = f"EYE CALIBRATION ({step_idx + 1}/4) — Look steadily at the glowing ring..."
            t_s = self._font_hud.render(msg, True, (235, 240, 245))
            surface.blit(t_s, (W // 2 - t_s.get_width() // 2, H // 2))

        # 5. Optional Operator Studio HUD ([Tab] key)
        if show_hud:
            self._draw_hud(
                surface,
                viewers=viewers,
                phase=phase,
                pass_num=pass_num,
                gaze_strength=gaze_strength,
                fps=fps,
                webcam_rgb=webcam_rgb,
                top_words=top_words or [],
            )

    def _draw_hud(
        self,
        surface: pygame.Surface,
        *,
        viewers: List[ViewerGaze],
        phase: str,
        pass_num: int,
        gaze_strength: float,
        fps: float,
        webcam_rgb: Optional[np.ndarray],
        top_words: List[str],
    ) -> None:
        W, H = surface.get_size()
        assert self._font_hud is not None

        bar = pygame.Surface((W, 48), pygame.SRCALPHA)
        bar.fill((8, 12, 18, 215))
        surface.blit(bar, (0, 0))

        focus_str = ", ".join(top_words[:6]) if top_words else "(scanning...)"
        line1 = (
            f"GAZE-TEXT (MDLM-OWT)  |  PASS #{pass_num}  |  PHASE: {phase.upper()}  |  "
            f"VIEWERS: {len(viewers)}  |  ATTN BIAS: +{gaze_strength:.1f}  |  {fps:4.1f} FPS"
        )
        line2 = (
            f"ANCHORS: {focus_str}  |  "
            "[Tab]HUD [Space]Re-Diffuse [C]Calib [G]Mouse [+/-]Bias [R]Reset [F11]Full"
        )
        surface.blit(self._font_hud.render(line1, True, (215, 240, 255)), (14, 7))
        surface.blit(self._font_hud.render(line2, True, (245, 206, 130)), (14, 26))

        # Draw subtle gaze reticle markers for each tracked viewer in HUD mode
        for idx, v in enumerate(viewers):
            col = VIEWER_HALO_COLORS[idx % len(VIEWER_HALO_COLORS)]
            gx, gy = int(v.x * W), int(v.y * H)
            pygame.draw.circle(surface, col, (gx, gy), 14, 2)
            lbl = self._font_hud.render(f"V{v.viewer_id + 1}", True, col)
            surface.blit(lbl, (gx + 16, gy - 8))

        # Small corner webcam inset showing tracked faces
        if webcam_rgb is not None:
            cw, ch = 176, 132
            thumb = cv2.resize(webcam_rgb, (cw, ch), interpolation=cv2.INTER_AREA)
            # Flip horizontally for intuitive mirror feedback
            thumb = np.ascontiguousarray(thumb[:, ::-1, :])
            surf_cam = pygame.surfarray.make_surface(thumb.swapaxes(0, 1))
            px, py = W - cw - 14, H - ch - 26
            surface.blit(surf_cam, (px, py))
            pygame.draw.rect(surface, (110, 210, 245), (px, py, cw, ch), 1)
