"""Unit and integration tests for GAZE-TEXT (MDLM text diffusion + multi-viewer eye-tracking canvas)."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pygame
import torch

from gaze_text.canvas import GazeAttentionField, TypographyCanvas
from gaze_text.eye_tracker import GazeCalibration, ViewerGaze
from gaze_text.mdlm import GazeAwareMDLM, TextDiffusionEngine


def test_gaze_calibration_affine_fit(tmp_path: Path) -> None:
    cal = GazeCalibration(tmp_path / "cal.json")
    raws = [
        np.array([0.3, 0.2, -0.4, -0.3], dtype=np.float32),
        np.array([-0.3, 0.2, 0.4, -0.3], dtype=np.float32),
        np.array([-0.3, -0.2, 0.4, 0.3], dtype=np.float32),
        np.array([0.3, -0.2, -0.4, 0.3], dtype=np.float32),
    ]
    targets = [(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)]
    assert cal.fit(raws, targets)
    assert cal.calibrated

    # Reload from disk and verify corner mapping accuracy
    cal2 = GazeCalibration(tmp_path / "cal.json")
    assert cal2.calibrated
    sx, sy = cal2.predict(raws[0])
    assert sx < 0.35 and sy < 0.35
    sx2, sy2 = cal2.predict(raws[2])
    assert sx2 > 0.65 and sy2 > 0.65


def test_gaze_attention_field_whole_word_anchoring_and_canvas() -> None:
    pygame.init()
    try:
        W, H = 960, 540
        surf = pygame.Surface((W, H))
        canvas = TypographyCanvas(W, H)

        words = [" The", " glass", " mirror", " holds", " every", " watch", "ing", " eye", " across", " the", " dark", " room", "."] * 5
        S = len(words)
        ids = np.arange(100, 100 + S, dtype=np.int64)
        layouts = canvas.compute_layout(ids, words, words, mask_id=50257, width=W, height=H)
        assert len(layouts) > 20

        field = GazeAttentionField(S)
        # Focus viewer directly onto the word "watch" + "ing" (indices 5, 6)
        target_tl = layouts[5]
        v = ViewerGaze(
            viewer_id=0,
            x=target_tl.cx / W,
            y=target_tl.cy / H,
            confidence=1.0,
            blinking=False,
            raw_vec=np.zeros(4, dtype=np.float32),
            face_box_norm=(0, 0, 1, 1),
        )
        for _ in range(30):
            field.update(0.05, layouts, [v], W, H, accumulating=True)

        assert field.attention[5] > 0.5
        kept, gaze_w = field.select_anchors_for_next_pass(words, keep_fraction=0.2)
        # Whole BPE word (" watch" + "ing") should be kept together!
        assert kept[5] and kept[6]
        assert gaze_w[5] >= 0.55

        canvas.draw(
            surf,
            layouts,
            field,
            [v],
            time_sec=1.0,
            phase="reading",
            pass_num=1,
            phase_progress=0.5,
            gaze_strength=1.4,
            fps=60.0,
            show_hud=True,
            top_words=["watching", "mirror"],
        )
        arr = pygame.surfarray.array3d(surf)
        assert arr.shape == (W, H, 3)
        assert arr.max() > 150
    finally:
        pygame.quit()


def test_mdlm_gaze_attention_bias_shifts_logits_and_diffuses() -> None:
    """Verify real MDLM weights load cleanly and in-Transformer gaze bias genuinely alters logits."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eng = TextDiffusionEngine(device=device)

    S = 48
    init_ids = np.full((S,), eng.mask_id, dtype=np.int64)
    seed_toks = eng.tokenizer.encode(" The silver ocean reflected the moonlight", add_special_tokens=False)
    init_ids[16 : 16 + len(seed_toks)] = seed_toks

    gaze_zero = torch.zeros(S, device=device)
    gaze_high = torch.zeros(S, device=device)
    gaze_high[16 : 16 + len(seed_toks)] = 1.0

    x = torch.from_numpy(init_ids).unsqueeze(0).to(device)
    with torch.inference_mode():
        l0 = eng.model(x, gaze_weights=gaze_zero, gaze_attn_strength=0.0).float()
        l1 = eng.model(x, gaze_weights=gaze_high, gaze_attn_strength=2.5).float()
    diff = torch.abs(l1 - l0).mean().item()
    assert diff > 0.05, "Gaze attention bias inside DiT blocks must measurably shift output logits"

    # Run a fast 16-step reverse diffusion pass and ensure all masked tokens resolve cleanly
    last = None
    for st in eng.diffuse_stream(init_ids, gaze_weights=gaze_high.cpu().numpy(), steps=16):
        last = st
    assert last is not None and last.done
    assert int((last.token_ids == eng.mask_id).sum()) == 0
    # Preserved gazed seed tokens must stay strictly intact
    assert np.array_equal(last.token_ids[16 : 16 + len(seed_toks)], np.array(seed_toks))
