"""Headless visual preview for GAZE-TEXT: renders Pass 1 mid-diffusion, multi-viewer gaze fixation, and Pass 2 re-diffusion."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pygame
import torch

from gaze_text.canvas import GazeAttentionField, TypographyCanvas
from gaze_text.eye_tracker import ViewerGaze
from gaze_text.mdlm import TextDiffusionEngine


def main() -> None:
    out_dir = Path("data/exports/gaze_preview")
    out_dir.mkdir(parents=True, exist_ok=True)

    pygame.init()
    W, H = 1280, 720
    surf = pygame.Surface((W, H))
    canvas = TypographyCanvas(W, H)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    engine = TextDiffusionEngine(device=device)

    S = 210
    field = GazeAttentionField(S)
    init_ids = np.full((S,), engine.mask_id, dtype=np.int64)

    # --- 1. Pass 1: Diffuse full screen from 100% [MASK] ---
    mid_saved = False
    last_st = None
    for st in engine.diffuse_stream(init_ids, steps=52, temperature=0.94):
        field.trigger_birth(st.just_unmasked)
        tok_txt = engine.decode_tokens(st.token_ids)
        ghost_txt = engine.decode_tokens(st.ghost_ids)
        layouts = canvas.compute_layout(st.token_ids, tok_txt, ghost_txt, engine.mask_id, W, H)
        field.update(0.05, layouts, [], W, H, accumulating=False)
        if not mid_saved and st.step_idx >= 26:
            canvas.draw(
                surf,
                layouts,
                field,
                [],
                time_sec=1.4,
                phase="diffusing",
                pass_num=1,
                phase_progress=st.step_idx / st.total_steps,
                gaze_strength=1.4,
                fps=60.0,
                show_hud=False,
            )
            pygame.image.save(surf, str(out_dir / "gaze_01_mid_diffusion.png"))
            mid_saved = True
        last_st = st

    assert last_st is not None
    tok_txt = engine.decode_tokens(last_st.token_ids)
    ghost_txt = engine.decode_tokens(last_st.ghost_ids)
    layouts = canvas.compute_layout(last_st.token_ids, tok_txt, ghost_txt, engine.mask_id, W, H)

    # --- 2. Simulate 2 gallery viewers gazing at two regions of the full-screen text ---
    viewers = [
        ViewerGaze(0, 0.30, 0.36, 0.95, False, np.zeros(4, dtype=np.float32), (0, 0, 1, 1)),
        ViewerGaze(1, 0.72, 0.64, 0.92, False, np.zeros(4, dtype=np.float32), (0, 0, 1, 1)),
    ]
    for _ in range(90):
        field.update(0.05, layouts, viewers, W, H, accumulating=True)

    canvas.draw(
        surf,
        layouts,
        field,
        viewers,
        time_sec=5.2,
        phase="reading",
        pass_num=1,
        phase_progress=0.85,
        gaze_strength=1.4,
        fps=60.0,
        show_hud=True,
        top_words=[w.strip() for i, w in enumerate(tok_txt) if field.attention[i] > 0.55 and len(w.strip()) >= 4][:6],
    )
    pygame.image.save(surf, str(out_dir / "gaze_02_reading_attention.png"))

    # --- 3. Pass 2: Anchor gazed phrases, re-mask periphery, and re-diffuse with in-Transformer gaze bias ---
    kept, gaze_w = field.select_anchors_for_next_pass(tok_txt, keep_fraction=0.24)
    remasked = last_st.token_ids.copy()
    remasked[~kept] = engine.mask_id
    field.reset_for_new_pass(kept)

    last_st2 = None
    for st in engine.diffuse_stream(remasked, gaze_weights=gaze_w, steps=52, gaze_attn_strength=1.4):
        field.trigger_birth(st.just_unmasked)
        tok_txt2 = engine.decode_tokens(st.token_ids)
        ghost_txt2 = engine.decode_tokens(st.ghost_ids)
        layouts2 = canvas.compute_layout(st.token_ids, tok_txt2, ghost_txt2, engine.mask_id, W, H)
        field.update(0.04, layouts2, viewers, W, H, accumulating=False)
        last_st2 = st

    assert last_st2 is not None
    canvas.draw(
        surf,
        layouts2,
        field,
        viewers,
        time_sec=9.0,
        phase="reading",
        pass_num=2,
        phase_progress=0.15,
        gaze_strength=1.4,
        fps=60.0,
        show_hud=False,
    )
    pygame.image.save(surf, str(out_dir / "gaze_03_gaze_rediffusion.png"))

    print("[gaze_preview] Pass 1 excerpt:", engine.tokenizer.decode(last_st.token_ids[:70]).replace("\n", " "))
    print("[gaze_preview] Anchored tokens:", int(kept.sum()), "/", S)
    print("[gaze_preview] Pass 2 excerpt:", engine.tokenizer.decode(last_st2.token_ids[:70]).replace("\n", " "))
    print(f"[gaze_preview] Saved PNGs in {out_dir}")
    pygame.quit()


if __name__ == "__main__":
    main()
