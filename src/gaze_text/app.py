"""Main interactive runtime for GAZE-TEXT: Eye-Tracked Masked Text Diffusion Installation."""

from __future__ import annotations

import argparse
import math
import queue
import threading
import time
from typing import List, Optional, Tuple

import numpy as np
import pygame
import torch

from gaze_text.canvas import GazeAttentionField, TypographyCanvas
from gaze_text.eye_tracker import MultiViewerEyeTracker, ViewerGaze
from gaze_text.mdlm import TextDiffusionEngine, TextDiffusionStep


_CALIBRATION_CORNERS = [
    (0.10, 0.12),
    (0.90, 0.12),
    (0.90, 0.88),
    (0.10, 0.88),
]


class _DemoReadingSimulator:
    """Simulates 2 natural gallery viewers reading lines and fixating on salient words."""

    def __init__(self, num_readers: int = 2) -> None:
        self.num_readers = num_readers
        self._targets: List[Tuple[float, float]] = [(0.3, 0.35), (0.7, 0.65)]
        self._pos: List[Tuple[float, float]] = [(0.3, 0.35), (0.7, 0.65)]
        self._next_saccade: List[float] = [0.0, 0.0]
        self._rng = np.random.default_rng(314)

    def sample(self, now: float, layouts, width: int, height: int) -> List[ViewerGaze]:
        viewers: List[ViewerGaze] = []
        unmasked = [tl for tl in layouts if not tl.is_masked and len(tl.text.strip()) >= 5]
        for i in range(self.num_readers):
            if now >= self._next_saccade[i]:
                if unmasked:
                    # Pick an evocative multi-letter content word to read & linger on
                    tl = unmasked[int(self._rng.integers(0, len(unmasked)))]
                    self._targets[i] = (
                        float(np.clip(tl.cx / max(width, 1), 0.08, 0.92)),
                        float(np.clip(tl.cy / max(height, 1), 0.10, 0.90)),
                    )
                else:
                    self._targets[i] = (
                        float(self._rng.uniform(0.15, 0.85)),
                        float(self._rng.uniform(0.18, 0.82)),
                    )
                self._next_saccade[i] = now + float(self._rng.uniform(1.4, 2.8))

            tx, ty = self._targets[i]
            px, py = self._pos[i]
            px = 0.88 * px + 0.12 * tx + math.sin(now * 2.1 + i * 2.0) * 0.002
            py = 0.88 * py + 0.12 * ty + math.cos(now * 1.7 + i * 1.3) * 0.0015
            self._pos[i] = (px, py)
            viewers.append(
                ViewerGaze(
                    viewer_id=i,
                    x=float(np.clip(px, 0.02, 0.98)),
                    y=float(np.clip(py, 0.02, 0.98)),
                    confidence=0.92,
                    blinking=False,
                    raw_vec=np.zeros(4, dtype=np.float32),
                    face_box_norm=(0.3, 0.3, 0.6, 0.6),
                )
            )
        return viewers


class GazeTextInstallationApp:
    """Fullscreen eye-tracked MDLM text-diffusion installation."""

    def __init__(
        self,
        *,
        seq_len: int = 220,
        diffusion_steps: int = 56,
        dwell_seconds: float = 6.5,
        gaze_attn_strength: float = 1.4,
        temperature: float = 0.94,
        keep_fraction: float = 0.24,
        cameras: List[int] | None = None,
        demo_mode: bool = False,
        mouse_gaze: bool = False,
        fullscreen: bool = False,
        show_hud: bool = False,
        seed_text: str = "",
        window_size: Tuple[int, int] = (1440, 860),
    ) -> None:
        self.seq_len = int(np.clip(seq_len, 64, 512))
        self.diffusion_steps = max(12, int(diffusion_steps))
        self.dwell_seconds = max(2.0, float(dwell_seconds))
        self.gaze_attn_strength = float(gaze_attn_strength)
        self.temperature = float(temperature)
        self.keep_fraction = float(keep_fraction)
        self.demo_mode = demo_mode
        self.mouse_gaze = mouse_gaze
        self.fullscreen = fullscreen
        self.show_hud = show_hud
        self.seed_text = seed_text
        self.window_size = window_size

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.engine = TextDiffusionEngine(device=self.device)
        self.tracker = MultiViewerEyeTracker(
            camera_indices=cameras,
            max_viewers=4,
            demo_mode=demo_mode,
        )
        cams_found = self.tracker.start()
        if cams_found == 0 and not self.demo_mode:
            print("[gaze_text] No RGB camera found — enabling simulated viewers + mouse gaze.")
            self.demo_mode = True
            self.mouse_gaze = True

        self.demo_sim = _DemoReadingSimulator(num_readers=2)
        self.field = GazeAttentionField(self.seq_len)

        # Token buffers & async MDLM worker state
        self.token_ids = np.full((self.seq_len,), self.engine.mask_id, dtype=np.int64)
        self.ghost_ids = np.full((self.seq_len,), self.engine.mask_id, dtype=np.int64)
        self.token_texts = [""] * self.seq_len
        self.ghost_texts = [""] * self.seq_len

        self._step_queue: queue.Queue[TextDiffusionStep] = queue.Queue()
        self._diff_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        self.pass_num = 0
        self.phase = "diffusing"  # "diffusing" | "reading" | "remasking"
        self.phase_start = time.monotonic()
        self._pending_remask_kept: Optional[np.ndarray] = None
        self._pending_gaze_weights: Optional[np.ndarray] = None
        self._remask_order: Optional[np.ndarray] = None

        # Interactive 4-corner eye calibration state
        self._calibrating = False
        self._calib_idx = 0
        self._calib_start = 0.0
        self._calib_raws: List[np.ndarray] = []
        self._calib_targets: List[Tuple[float, float]] = []

    def _launch_diffusion_pass(
        self,
        initial_ids: np.ndarray,
        gaze_weights: Optional[np.ndarray],
    ) -> None:
        self.pass_num += 1
        self.phase = "diffusing"
        self.phase_start = time.monotonic()

        # Drain any stale steps
        while not self._step_queue.empty():
            try:
                self._step_queue.get_nowait()
            except queue.Empty:
                break

        def _worker() -> None:
            for st in self.engine.diffuse_stream(
                initial_ids,
                gaze_weights=gaze_weights,
                steps=self.diffusion_steps,
                temperature=self.temperature,
                gaze_attn_strength=self.gaze_attn_strength,
            ):
                if self._stop_event.is_set():
                    break
                self._step_queue.put(st)

        self._diff_thread = threading.Thread(target=_worker, name=f"mdlm-pass-{self.pass_num}", daemon=True)
        self._diff_thread.start()

    def _begin_remask_and_rediffuse(self) -> None:
        kept, gaze_w = self.field.select_anchors_for_next_pass(
            self.token_texts,
            keep_fraction=self.keep_fraction,
        )
        self._pending_remask_kept = kept
        self._pending_gaze_weights = gaze_w
        # Dissolve lowest-attention tokens first over ~0.75s
        unkept_idx = np.where(~kept)[0]
        order = unkept_idx[np.argsort(self.field.attention[unkept_idx])]
        self._remask_order = order
        self.phase = "remasking"
        self.phase_start = time.monotonic()

    def _top_gazed_words(self, limit: int = 6) -> List[str]:
        order = np.argsort(self.field.attention)[::-1]
        words: List[str] = []
        seen = set()
        for idx in order:
            if self.field.attention[idx] < 0.15:
                break
            w = self.token_texts[int(idx)].strip()
            if len(w) >= 3 and w.lower() not in seen:
                seen.add(w.lower())
                words.append(w)
                if len(words) >= limit:
                    break
        return words

    def run(self) -> None:
        pygame.init()
        pygame.display.set_caption("GAZE-TEXT — Eye-Tracked Text Diffusion")
        flags = pygame.FULLSCREEN if self.fullscreen else pygame.RESIZABLE
        size = (0, 0) if self.fullscreen else self.window_size
        screen = pygame.display.set_mode(size, flags)
        win_w, win_h = screen.get_size()
        windowed_size = self.window_size

        canvas = TypographyCanvas(win_w, win_h)
        clock = pygame.time.Clock()

        # Kick off Pass #1: fill the entire screen from 100% [MASK] (or optional opening seed)
        init_ids, _ = self.engine.encode_seed_prompt(self.seed_text, self.seq_len)
        self.token_ids = init_ids.copy()
        self.token_texts = self.engine.decode_tokens(self.token_ids)
        self._launch_diffusion_pass(init_ids, gaze_weights=None)

        print(
            "[gaze_text] Running! Look at words to give them attention. "
            "[Tab] HUD, [Space] trigger re-diffusion now, [C] 4-point eye calibration, "
            "[G] toggle mouse gaze, [+/-] attention bias, [R] fresh screen, [Esc] quit."
        )

        running = True
        t0 = time.monotonic()
        last_frame = t0
        last_step_consume = t0
        step_anim_interval = 0.048  # ~2.7s per 56-step visible crystallization
        diff_step_progress = 0.0
        layouts = canvas.compute_layout(
            self.token_ids, self.token_texts, self.ghost_texts, self.engine.mask_id, win_w, win_h
        )

        try:
            while running:
                now = time.monotonic()
                dt = now - last_frame
                last_frame = now
                elapsed = now - t0
                win_w, win_h = screen.get_size()

                # --- 1. Input Events ---
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        running = False
                    elif event.type == pygame.VIDEORESIZE:
                        layouts = canvas.compute_layout(
                            self.token_ids, self.token_texts, self.ghost_texts, self.engine.mask_id, event.w, event.h
                        )
                    elif event.type == pygame.KEYDOWN:
                        if event.key in (pygame.K_ESCAPE, pygame.K_q):
                            running = False
                        elif event.key == pygame.K_TAB:
                            self.show_hud = not self.show_hud
                        elif event.key == pygame.K_g:
                            self.mouse_gaze = not self.mouse_gaze
                            print(f"[gaze_text] Mouse gaze hybrid -> {self.mouse_gaze}")
                        elif event.key == pygame.K_EQUALS:
                            self.gaze_attn_strength = min(6.0, self.gaze_attn_strength + 0.4)
                        elif event.key == pygame.K_MINUS:
                            self.gaze_attn_strength = max(0.0, self.gaze_attn_strength - 0.4)
                        elif event.key == pygame.K_SPACE:
                            if self.phase == "reading":
                                self._begin_remask_and_rediffuse()
                        elif event.key == pygame.K_r:
                            if self.phase != "diffusing":
                                fresh = np.full((self.seq_len,), self.engine.mask_id, dtype=np.int64)
                                self.field.reset_for_new_pass(np.zeros(self.seq_len, dtype=bool))
                                self.token_ids = fresh.copy()
                                self.token_texts = self.engine.decode_tokens(self.token_ids)
                                self._launch_diffusion_pass(fresh, gaze_weights=None)
                        elif event.key == pygame.K_c:
                            if not self.demo_mode:
                                self._calibrating = True
                                self._calib_idx = 0
                                self._calib_start = now
                                self._calib_raws.clear()
                                self._calib_targets.clear()
                        elif event.key == pygame.K_F11:
                            self.fullscreen = not self.fullscreen
                            if self.fullscreen:
                                windowed_size = (win_w, win_h)
                                screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
                            else:
                                screen = pygame.display.set_mode(windowed_size, pygame.RESIZABLE)

                # --- 2. Gather Multi-Viewer Gaze Points ---
                cam_viewers, webcam_rgb = self.tracker.snapshot()
                viewers: List[ViewerGaze] = list(cam_viewers)
                if self.demo_mode and not viewers:
                    viewers = self.demo_sim.sample(now, layouts, win_w, win_h)
                if self.mouse_gaze:
                    mx, my = pygame.mouse.get_pos()
                    viewers.append(
                        ViewerGaze(
                            viewer_id=len(viewers),
                            x=float(np.clip(mx / max(win_w, 1), 0.01, 0.99)),
                            y=float(np.clip(my / max(win_h, 1), 0.01, 0.99)),
                            confidence=1.0,
                            blinking=False,
                            raw_vec=np.zeros(4, dtype=np.float32),
                            face_box_norm=(0.0, 0.0, 0.0, 0.0),
                        )
                    )

                # Handle interactive 4-corner eye calibration
                calib_overlay = None
                if self._calibrating:
                    tx, ty = _CALIBRATION_CORNERS[self._calib_idx]
                    hold = (now - self._calib_start) / 1.6
                    calib_overlay = (tx, ty, self._calib_idx, float(np.clip(hold, 0.0, 1.0)))
                    if 0.35 < hold < 0.95 and cam_viewers and not cam_viewers[0].blinking:
                        self._calib_raws.append(cam_viewers[0].raw_vec.copy())
                        self._calib_targets.append((tx, ty))
                    if hold >= 1.0:
                        self._calib_idx += 1
                        self._calib_start = now
                        if self._calib_idx >= len(_CALIBRATION_CORNERS):
                            ok = self.tracker.calibration.fit(self._calib_raws, self._calib_targets)
                            print(f"[gaze_text] Eye calibration {'saved' if ok else 'skipped (no face)'}.")
                            self._calibrating = False

                # --- 3. Advance Diffusion / Reading / Re-Masking State Machine ---
                phase_progress = 0.0
                if self.phase == "diffusing":
                    if (now - last_step_consume) >= step_anim_interval:
                        try:
                            st = self._step_queue.get_nowait()
                            last_step_consume = now
                            self.token_ids = st.token_ids
                            self.ghost_ids = st.ghost_ids
                            self.token_texts = self.engine.decode_tokens(self.token_ids)
                            self.ghost_texts = self.engine.decode_tokens(self.ghost_ids)
                            self.field.trigger_birth(st.just_unmasked)
                            layouts = canvas.compute_layout(
                                self.token_ids, self.token_texts, self.ghost_texts, self.engine.mask_id, win_w, win_h
                            )
                            diff_step_progress = st.step_idx / float(max(st.total_steps, 1))
                            if st.done:
                                self.phase = "reading"
                                self.phase_start = now
                        except queue.Empty:
                            pass
                    phase_progress = diff_step_progress

                elif self.phase == "reading":
                    dwell_elapsed = now - self.phase_start
                    phase_progress = min(dwell_elapsed / self.dwell_seconds, 1.0)
                    if dwell_elapsed >= self.dwell_seconds and not self._calibrating:
                        self._begin_remask_and_rediffuse()

                elif self.phase == "remasking":
                    remask_dur = 0.72
                    frac = min((now - self.phase_start) / remask_dur, 1.0)
                    phase_progress = 1.0 - frac
                    if self._remask_order is not None:
                        n_dissolve = int(len(self._remask_order) * frac)
                        if n_dissolve > 0:
                            dissolve_idx = self._remask_order[:n_dissolve]
                            self.token_ids[dissolve_idx] = self.engine.mask_id
                            self.token_texts = self.engine.decode_tokens(self.token_ids)
                            layouts = canvas.compute_layout(
                                self.token_ids, self.token_texts, self.ghost_texts, self.engine.mask_id, win_w, win_h
                            )
                    if frac >= 1.0 and self._pending_remask_kept is not None:
                        kept = self._pending_remask_kept
                        gaze_w = self._pending_gaze_weights
                        self.token_ids[~kept] = self.engine.mask_id
                        self.field.reset_for_new_pass(kept)
                        self._launch_diffusion_pass(self.token_ids.copy(), gaze_weights=gaze_w)

                # --- 4. Update Spatial Gaze Attention Field ---
                self.field.update(
                    dt=dt,
                    layouts=layouts,
                    viewers=viewers if not self._calibrating else [],
                    win_w=win_w,
                    win_h=win_h,
                    accumulating=(self.phase == "reading"),
                )

                # --- 5. Draw Frame (60 FPS) ---
                canvas.draw(
                    screen,
                    layouts,
                    self.field,
                    viewers,
                    time_sec=elapsed,
                    phase=self.phase,
                    pass_num=self.pass_num,
                    phase_progress=phase_progress,
                    gaze_strength=self.gaze_attn_strength,
                    fps=clock.get_fps(),
                    show_hud=self.show_hud,
                    webcam_rgb=webcam_rgb,
                    top_words=self._top_gazed_words(),
                    calibration_target=calib_overlay,
                )
                pygame.display.flip()
                clock.tick(60)
        finally:
            self._stop_event.set()
            if self._diff_thread is not None and self._diff_thread.is_alive():
                self._diff_thread.join(timeout=2.0)
            self.tracker.stop()
            pygame.quit()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="gaze-text",
        description="GAZE-TEXT — Multi-viewer eye-tracked Masked Text Diffusion (MDLM) art installation",
    )
    parser.add_argument("--tokens", type=int, default=220, help="Number of diffused tokens filling the screen (64..512).")
    parser.add_argument("--steps", type=int, default=56, help="Reverse diffusion unmasking steps per pass.")
    parser.add_argument("--dwell", type=float, default=6.5, help="Seconds of gazing/reading before next generation pass.")
    parser.add_argument("--attn-bias", type=float, default=1.4, help="In-Transformer gaze attention logit bias strength.")
    parser.add_argument("--temperature", type=float, default=0.94, help="Sampling temperature.")
    parser.add_argument("--keep", type=float, default=0.24, help="Fraction of highest-attention gazed tokens anchored.")
    parser.add_argument("--cameras", type=str, default=None, help="Optional webcam index (e.g. '0'). Default: auto RGB.")
    parser.add_argument("--seed", type=str, default="", help="Optional opening seed phrase on Pass #1.")
    parser.add_argument("--demo", action="store_true", help="Simulate 2 gallery viewers reading without webcam.")
    parser.add_argument("--mouse", action="store_true", help="Also allow mouse cursor to act as a gaze point.")
    parser.add_argument("--fullscreen", action="store_true", help="Launch directly in fullscreen gallery mode.")
    parser.add_argument("--hud", action="store_true", help="Show Operator HUD on startup.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cams = [int(x.strip()) for x in args.cameras.split(",") if x.strip()] if args.cameras else None
    app = GazeTextInstallationApp(
        seq_len=args.tokens,
        diffusion_steps=args.steps,
        dwell_seconds=args.dwell,
        gaze_attn_strength=args.attn_bias,
        temperature=args.temperature,
        keep_fraction=args.keep,
        cameras=cams,
        demo_mode=args.demo,
        mouse_gaze=args.mouse,
        fullscreen=args.fullscreen,
        show_hud=args.hud,
        seed_text=args.seed,
    )
    app.run()


if __name__ == "__main__":
    main()
