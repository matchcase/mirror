"""Main MIRROR interactive 3D Gaussian Splatting Pepper's Ghost installation runtime."""

from __future__ import annotations

import argparse
from datetime import datetime
import math
from pathlib import Path
import threading
import time
from typing import List, Optional, Tuple

import moderngl
import numpy as np
from PIL import Image
import pygame
import torch
import torch.nn.functional as F

from mirror.capture import (
    CameraFrame,
    FaceObservation,
    MultiCameraRig,
    MultiViewGaussianBaker,
    VisionPerception,
    VisitorCapture,
)
from mirror.config import MirrorConfig
from mirror.diffusion import DiffusionMutationSession, MirrorDiffusionEngine
from mirror.geometry import CanonicalBustTemplate, export_gaussians_to_ply
from mirror.geometry.canonical_bust import EXPR_NAMES
from mirror.renderer import HologramRenderer, OperatorHUD


class _PerceptionBridge:
    """Runs multi-camera face tracking & 3D UV-Gaussian capture asynchronously off the render thread."""

    def __init__(
        self,
        rig: MultiCameraRig,
        perception: VisionPerception,
        baker: MultiViewGaussianBaker,
        device: torch.device,
    ) -> None:
        self.rig = rig
        self.perception = perception
        self.baker = baker
        self.device = device

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self.face_present = False
        self.last_face_time = 0.0
        self.head_euler = (0.0, 0.0, 0.0)
        self.expr_vec = np.zeros(len(EXPR_NAMES), dtype=np.float32)
        self.latest_frames: List[CameraFrame] = []
        self.latest_observations: List[FaceObservation] = []

        # Scan request state
        self._scan_requested = False
        self._scan_target_samples = 6
        self._scan_captures: List[VisitorCapture] = []
        self._completed_capture: Optional[VisitorCapture] = None

    def start(self) -> None:
        if self.rig.num_cameras == 0:
            return
        self._thread = threading.Thread(target=self._loop, name="mirror-perception", daemon=True)
        self._thread.start()

    def request_scan(self, num_samples: int = 6) -> None:
        with self._lock:
            self._scan_captures.clear()
            self._completed_capture = None
            self._scan_target_samples = max(1, int(num_samples))
            self._scan_requested = True

    def cancel_scan(self) -> None:
        with self._lock:
            self._scan_requested = False
            self._scan_captures.clear()

    def poll_completed_capture(self) -> Tuple[Optional[VisitorCapture], float]:
        with self._lock:
            prog = (
                len(self._scan_captures) / float(max(self._scan_target_samples, 1))
                if self._scan_requested
                else 0.0
            )
            cap = self._completed_capture
            if cap is not None:
                self._completed_capture = None
                self._scan_requested = False
            return cap, prog

    def snapshot_tracking(self) -> Tuple[bool, Tuple[float, float, float], np.ndarray, List[CameraFrame], List[FaceObservation]]:
        with self._lock:
            return (
                self.face_present,
                self.head_euler,
                self.expr_vec.copy(),
                list(self.latest_frames),
                list(self.latest_observations),
            )

    def _loop(self) -> None:
        while not self._stop.is_set():
            frames = self.rig.get_frames()
            if not frames:
                time.sleep(0.02)
                continue

            with self._lock:
                scanning = self._scan_requested
                sample_idx = len(self._scan_captures)

            observations: List[FaceObservation] = []
            # Run Depth Anything V2 on alternate scan samples to keep capture fast & rich
            want_depth = scanning and (sample_idx % 2 == 0)

            for cf in frames:
                obs = self.perception.analyze(
                    cf.rgb,
                    camera_index=cf.camera_index,
                    slot_id=cf.slot_id,
                    with_segmentation=scanning,
                    with_depth=want_depth,
                )
                if obs is not None:
                    observations.append(obs)

            now = time.monotonic()
            if observations:
                primary = max(observations, key=lambda o: o.frontal_score)
                with self._lock:
                    self.face_present = True
                    self.last_face_time = now
                    # Exponential smoothing for silky Living Mirror motion
                    a_pose = 0.28
                    self.head_euler = tuple(
                        (1.0 - a_pose) * prev + a_pose * cur
                        for prev, cur in zip(self.head_euler, primary.head_euler_rad)
                    )  # type: ignore[assignment]
                    self.expr_vec = 0.68 * self.expr_vec + 0.32 * primary.expr_vector
                    self.latest_frames = frames
                    self.latest_observations = observations

                if scanning:
                    cap = self.baker.fuse_observations(observations, device=torch.device("cpu"))
                    with self._lock:
                        if self._scan_requested:
                            self._scan_captures.append(cap)
                            if len(self._scan_captures) >= self._scan_target_samples:
                                self._completed_capture = MultiViewGaussianBaker.aggregate_captures(
                                    self._scan_captures
                                )
                                self._scan_captures.clear()
                                self._scan_requested = False
            else:
                with self._lock:
                    self.latest_frames = frames
                    self.latest_observations = []
                    if (now - self.last_face_time) > 1.2:
                        self.face_present = False
                        # Gently decay pose/expression back toward neutral when nobody is present
                        self.head_euler = tuple(v * 0.90 for v in self.head_euler)  # type: ignore[assignment]
                        self.expr_vec *= 0.85

            time.sleep(0.01)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)


class MirrorInstallationApp:
    """Interactive fullscreen / windowed MIRROR hologram installation."""

    MODES = ("pyramid4", "peppers_single", "orbit3d")

    def __init__(self, cfg: MirrorConfig, config_path: Optional[Path] = None) -> None:
        self.cfg = cfg
        self.config_path = config_path or Path("config/default.yaml")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        print(f"[mirror] Initializing on device: {self.device}")
        self.template = CanonicalBustTemplate(
            height=cfg.atlas.height,
            width=cfg.atlas.width,
            front_focus_warp=cfg.atlas.front_focus_warp,
            max_displacement=cfg.atlas.max_displacement,
            aura_gaussians=cfg.atlas.aura_gaussians,
        )
        self.diffusion = MirrorDiffusionEngine(self.template, cfg.diffusion, device=self.device)
        self.baker = MultiViewGaussianBaker(self.template)

        # Initialize 1–3 cameras unless in pure --demo mode
        self.rig = MultiCameraRig(
            indices=cfg.cameras.indices,
            max_cameras=cfg.cameras.max_cameras,
            width=cfg.cameras.width,
            height=cfg.cameras.height,
            fps=cfg.cameras.fps,
            demo_mode=cfg.cameras.demo_mode,
        )
        num_cams = self.rig.start()
        if num_cams > 0:
            print(f"[mirror] Connected {num_cams} camera(s): indices={self.rig.camera_indices}")
            self.perception: Optional[VisionPerception] = VisionPerception(
                use_depth_anything=cfg.cameras.use_depth_anything,
                depth_model_id=cfg.cameras.depth_model_id,
                device=self.device,
            )
            self.bridge: Optional[_PerceptionBridge] = _PerceptionBridge(
                self.rig, self.perception, self.baker, self.device
            )
            self.bridge.start()
        else:
            if not cfg.cameras.demo_mode:
                print("[mirror] No live cameras detected — automatically entering DEMO simulation mode.")
                cfg.cameras.demo_mode = True
            self.perception = None
            self.bridge = None

        # Runtime state machine
        self.state = "idle"
        self.active_session: Optional[DiffusionMutationSession] = None
        self.display_atlas = self.diffusion.current_atlas.clone()
        self.last_mutation_time = 0.0
        self.presence_start_time: Optional[float] = None
        self.absence_start_time: Optional[float] = None
        self.last_visitor_geom_sig: Optional[np.ndarray] = None
        self.demo_next_arrival = time.monotonic() + 3.5
        self.demo_visitor_seed = 2000 + self.diffusion.memory.total_visitors
        self.dragging = False
        self.last_mouse = (0, 0)
        self._windowed_size = (cfg.hologram.window_width, cfg.hologram.window_height)

    def _trigger_demo_visitor(self) -> None:
        self.demo_visitor_seed += 1
        synth = self.diffusion.prior_gen.sample(seed=self.demo_visitor_seed, device=self.device)
        print(
            f"[mirror] Synthetic visitor '{synth.name}' arrived — "
            f"absorbing into collective gallery memory (#{self.diffusion.memory.total_visitors + 1})"
        )
        self.active_session = self.diffusion.absorb_visitor(
            visitor_atlas=synth.atlas,
            visitor_conf=synth.confidence,
            preview_rgb=synth.preview_rgb,
            async_train=True,
        )
        self.state = "diffusing"
        self.last_mutation_time = time.monotonic()

    def _export_snapshot_and_ply(self, renderer: HologramRenderer, cloud) -> None:
        export_dir = Path(self.cfg.diffusion.export_dir)
        export_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        vcount = self.diffusion.memory.total_visitors
        ply_path = export_dir / f"mirror_collective_v{vcount:03d}_{stamp}.ply"
        png_path = export_dir / f"mirror_hologram_v{vcount:03d}_{stamp}.png"
        export_gaussians_to_ply(cloud, ply_path)
        img = renderer.render_to_numpy(cloud, width=1080, height=1080, diffusion_energy=0.0)
        Image.fromarray(img).save(png_path)
        print(f"[mirror] Exported 3DGS PLY -> {ply_path} & hologram PNG -> {png_path}")

    def run(self) -> None:
        pygame.init()
        pygame.display.set_caption("MIRROR — 3D Gaussian Splatting Hologram")
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
        pygame.display.gl_set_attribute(pygame.GL_DOUBLEBUFFER, 1)

        flags = pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE
        if self.cfg.hologram.fullscreen:
            flags |= pygame.FULLSCREEN
        win_w, win_h = self.cfg.hologram.window_width, self.cfg.hologram.window_height
        pygame.display.set_mode((win_w, win_h), flags)

        ctx = moderngl.create_context()
        renderer = HologramRenderer(ctx, self.cfg.hologram)
        hud = OperatorHUD()
        clock = pygame.time.Clock()

        print(
            "[mirror] Running! Press [Tab] for Operator HUD, [M] to switch pyramid/single/orbit, "
            "[F] mirror flip, [I] invert pyramid, [Space] trigger mutation, [S] export .PLY, [Esc] quit."
        )

        running = True
        t0 = time.monotonic()
        smooth_pose = [0.0, 0.0, 0.0]
        smooth_expr = np.zeros(len(EXPR_NAMES), dtype=np.float32)

        try:
            while running:
                now = time.monotonic()
                elapsed = now - t0
                win_w, win_h = pygame.display.get_surface().get_size()

                # --- 1. Handle Input Events ---
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        running = False
                    elif event.type == pygame.VIDEORESIZE:
                        win_w, win_h = event.w, event.h
                    elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                        self.dragging = True
                        self.last_mouse = event.pos
                    elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                        self.dragging = False
                    elif event.type == pygame.MOUSEMOTION and self.dragging:
                        dx = event.pos[0] - self.last_mouse[0]
                        dy = event.pos[1] - self.last_mouse[1]
                        self.last_mouse = event.pos
                        renderer.orbit_yaw += dx * 0.008
                        renderer.orbit_pitch = float(np.clip(renderer.orbit_pitch + dy * 0.006, -1.0, 1.0))
                    elif event.type == pygame.MOUSEWHEEL:
                        renderer.orbit_dist = float(np.clip(renderer.orbit_dist - event.y * 0.35, 3.0, 11.0))
                    elif event.type == pygame.KEYDOWN:
                        mods = pygame.key.get_mods()
                        if event.key in (pygame.K_ESCAPE, pygame.K_q):
                            running = False
                        elif event.key == pygame.K_TAB:
                            self.cfg.hologram.show_hud = not self.cfg.hologram.show_hud
                        elif event.key == pygame.K_m:
                            cur_idx = self.MODES.index(self.cfg.hologram.mode) if self.cfg.hologram.mode in self.MODES else 0
                            self.cfg.hologram.mode = self.MODES[(cur_idx + 1) % len(self.MODES)]
                            print(f"[mirror] Hologram mode -> {self.cfg.hologram.mode}")
                        elif event.key == pygame.K_f:
                            self.cfg.hologram.mirror_horizontal = not self.cfg.hologram.mirror_horizontal
                            print(f"[mirror] Mirror horizontal -> {self.cfg.hologram.mirror_horizontal}")
                        elif event.key == pygame.K_i:
                            self.cfg.hologram.invert_pyramid = not self.cfg.hologram.invert_pyramid
                            print(f"[mirror] Invert pyramid -> {self.cfg.hologram.invert_pyramid}")
                        elif event.key == pygame.K_LEFTBRACKET:
                            self.cfg.hologram.center_gap = float(np.clip(self.cfg.hologram.center_gap - 0.02, 0.04, 0.34))
                        elif event.key == pygame.K_RIGHTBRACKET:
                            self.cfg.hologram.center_gap = float(np.clip(self.cfg.hologram.center_gap + 0.02, 0.04, 0.34))
                        elif event.key == pygame.K_MINUS:
                            self.cfg.hologram.view_scale = float(np.clip(self.cfg.hologram.view_scale - 0.04, 0.45, 1.30))
                        elif event.key == pygame.K_EQUALS:
                            self.cfg.hologram.view_scale = float(np.clip(self.cfg.hologram.view_scale + 0.04, 0.45, 1.30))
                        elif event.key == pygame.K_COMMA:
                            self.cfg.hologram.brightness = float(np.clip(self.cfg.hologram.brightness - 0.08, 0.5, 2.2))
                        elif event.key == pygame.K_PERIOD:
                            self.cfg.hologram.brightness = float(np.clip(self.cfg.hologram.brightness + 0.08, 0.5, 2.2))
                        elif event.key == pygame.K_F11:
                            self.cfg.hologram.fullscreen = not self.cfg.hologram.fullscreen
                            if self.cfg.hologram.fullscreen:
                                self._windowed_size = (win_w, win_h)
                                pygame.display.set_mode((0, 0), pygame.OPENGL | pygame.DOUBLEBUF | pygame.FULLSCREEN)
                            else:
                                pygame.display.set_mode(
                                    self._windowed_size, pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE
                                )
                        elif event.key == pygame.K_SPACE:
                            if self.active_session is None:
                                if self.cfg.cameras.demo_mode or self.bridge is None:
                                    self._trigger_demo_visitor()
                                else:
                                    self.state = "scanning"
                                    self.bridge.request_scan(self.cfg.interaction.scan_samples)
                        elif event.key == pygame.K_s:
                            if mods & pygame.KMOD_CTRL:
                                self.cfg.save(self.config_path)
                                print(f"[mirror] Saved calibration -> {self.config_path}")
                            else:
                                cloud_snap = self.template.decode_atlas(
                                    self.display_atlas,
                                    splat_scale_mult=self.cfg.hologram.splat_scale_mult,
                                    include_aura=False,
                                )
                                self._export_snapshot_and_ply(renderer, cloud_snap)
                        elif event.key == pygame.K_r:
                            print("[mirror] Resetting collective gallery memory to Archetype-0.")
                            self.active_session = None
                            self.diffusion.reset_gallery()
                            self.display_atlas = self.diffusion.current_atlas.clone()
                            self.state = "idle"

                # --- 2. Update Perception & Installation State Machine ---
                scan_progress = 0.0
                diffusion_progress = 0.0
                diffusion_energy = 0.0
                frames: List[CameraFrame] = []
                observations: List[FaceObservation] = []

                if self.bridge is not None and not self.cfg.cameras.demo_mode:
                    face_present, head_euler, expr_vec, frames, observations = self.bridge.snapshot_tracking()

                    if self.state == "diffusing" and self.active_session is not None:
                        step_out = self.active_session.step(now)
                        self.display_atlas = step_out.atlas
                        diffusion_energy = step_out.diffusion_energy
                        diffusion_progress = step_out.progress
                        if step_out.done:
                            self.diffusion.current_atlas = step_out.atlas.clone()
                            self.active_session = None
                            self.state = "living_mirror" if face_present else "idle"
                            self.last_mutation_time = now
                    else:
                        if face_present:
                            self.absence_start_time = None
                            if self.presence_start_time is None:
                                self.presence_start_time = now

                            # Compute scale-invariant facial ratio signature to spot a swapped-in new viewer immediately
                            cur_sig = self._face_geometry_signature(observations)
                            distinct_person = False
                            if cur_sig is not None and self.last_visitor_geom_sig is not None:
                                dist = float(np.linalg.norm(cur_sig - self.last_visitor_geom_sig))
                                distinct_person = dist >= self.cfg.interaction.new_visitor_threshold * 0.45

                            cap, scan_progress = self.bridge.poll_completed_capture()
                            if cap is not None:
                                self.last_visitor_geom_sig = cur_sig
                                print(
                                    f"[mirror] Captured visitor from {cap.num_views_fused} camera(s) -> "
                                    f"mutating collective figure (#{self.diffusion.memory.total_visitors + 1})"
                                )
                                self.active_session = self.diffusion.absorb_visitor(
                                    visitor_atlas=cap.atlas,
                                    visitor_conf=cap.confidence,
                                    preview_rgb=cap.preview_rgb,
                                    async_train=True,
                                )
                                self.state = "diffusing"
                            elif self.state != "scanning":
                                held = now - self.presence_start_time
                                cooled = (now - self.last_mutation_time) >= self.cfg.interaction.re_mutate_cooldown
                                if held >= self.cfg.interaction.scan_hold_seconds and (
                                    self.last_mutation_time == 0.0 or cooled or distinct_person
                                ):
                                    self.state = "scanning"
                                    self.bridge.request_scan(self.cfg.interaction.scan_samples)
                                else:
                                    self.state = "living_mirror"
                        else:
                            if self.state == "scanning":
                                self.bridge.cancel_scan()
                            self.presence_start_time = None
                            if self.absence_start_time is None:
                                self.absence_start_time = now
                            elif (now - self.absence_start_time) >= 2.0:
                                # Visitor left the piece -> reset cooldown so the next visitor triggers immediately!
                                self.last_mutation_time = 0.0
                                self.last_visitor_geom_sig = None
                            self.state = "idle"

                    # Compute damped Living Mirror head pose & expression
                    ps = self.cfg.interaction.mirror_pose_strength
                    es = self.cfg.interaction.mirror_expr_strength
                    if face_present:
                        # Mirror yaw so looking left makes the reflection look left like a real mirror
                        target_pose = [
                            float(np.clip(head_euler[0] * ps, -0.35, 0.35)),
                            float(np.clip(-head_euler[1] * ps, -0.52, 0.52)),
                            float(np.clip(-head_euler[2] * ps * 0.7, -0.25, 0.25)),
                        ]
                        target_expr = np.clip(expr_vec * es, 0.0, 1.0)
                    else:
                        sway = math.radians(self.cfg.interaction.idle_sway_deg)
                        target_pose = [
                            math.sin(elapsed * 0.45) * 0.04,
                            math.sin(elapsed * 0.32) * sway,
                            math.sin(elapsed * 0.27) * 0.025,
                        ]
                        # Occasional organic idle blink
                        blink = max(0.0, math.sin(elapsed * 0.9) ** 48)
                        target_expr = np.zeros(len(EXPR_NAMES), dtype=np.float32)
                        target_expr[1] = blink
                        target_expr[2] = blink
                else:
                    # --- Synthetic Gallery Simulation Mode (--demo) ---
                    if self.active_session is not None:
                        step_out = self.active_session.step(now)
                        self.display_atlas = step_out.atlas
                        diffusion_energy = step_out.diffusion_energy
                        diffusion_progress = step_out.progress
                        if step_out.done:
                            self.diffusion.current_atlas = step_out.atlas.clone()
                            self.active_session = None
                            self.state = "living_mirror"
                            self.demo_next_arrival = now + 5.5
                    elif now >= self.demo_next_arrival:
                        self._trigger_demo_visitor()

                    sway = math.radians(self.cfg.interaction.idle_sway_deg * 1.4)
                    target_pose = [
                        math.sin(elapsed * 0.6) * 0.07,
                        math.sin(elapsed * 0.42) * sway,
                        math.sin(elapsed * 0.31) * 0.04,
                    ]
                    blink = max(0.0, math.sin(elapsed * 1.1) ** 44)
                    smile = max(0.0, math.sin(elapsed * 0.35)) * 0.25
                    target_expr = np.zeros(len(EXPR_NAMES), dtype=np.float32)
                    target_expr[1] = blink
                    target_expr[2] = blink
                    target_expr[3] = smile
                    target_expr[4] = smile

                # Smooth interpolation every render frame (60 FPS)
                for i in range(3):
                    smooth_pose[i] = 0.88 * smooth_pose[i] + 0.12 * target_pose[i]
                smooth_expr = 0.84 * smooth_expr + 0.16 * target_expr

                # --- 3. Decode Atlas -> Live Animated 3D Gaussian Cloud ---
                expr_t = torch.from_numpy(smooth_expr).to(self.device)
                cloud = self.template.decode_atlas(
                    self.display_atlas,
                    head_euler_rad=(smooth_pose[0], smooth_pose[1], smooth_pose[2]),
                    expr_weights=expr_t,
                    breath_phase=elapsed * self.cfg.interaction.idle_breath_speed,
                    diffusion_energy=diffusion_energy,
                    time_sec=elapsed,
                    splat_scale_mult=self.cfg.hologram.splat_scale_mult,
                    include_aura=True,
                )

                # --- 4. Render 3D Gaussian Splats + 4-Side Pepper's Ghost Composer ---
                hud_rgba = None
                if self.cfg.hologram.show_hud:
                    hud_rgba = hud.render_overlay(
                        win_w,
                        win_h,
                        state_name=self.state,
                        fps=clock.get_fps(),
                        visitor_count=self.diffusion.memory.total_visitors,
                        online_steps=self.diffusion.online_steps_completed,
                        last_loss=self.diffusion.last_train_loss,
                        diffusion_progress=diffusion_progress,
                        scan_progress=scan_progress,
                        hologram_cfg=self.cfg.hologram,
                        atlas=self.display_atlas,
                        frames=frames,
                        observations=observations,
                        recent_thumbs=self.diffusion.memory.recent_thumbnails(8),
                        num_gaussians=cloud.means.shape[0],
                        demo_mode=self.cfg.cameras.demo_mode,
                    )

                renderer.render(
                    cloud,
                    (win_w, win_h),
                    diffusion_energy=diffusion_energy,
                    hud_rgba=hud_rgba,
                )

                pygame.display.flip()
                clock.tick(60)
        finally:
            if self.bridge is not None:
                self.bridge.stop()
            if self.perception is not None:
                self.perception.close()
            self.diffusion.shutdown()
            self.rig.stop()
            renderer.release()
            ctx.release()
            pygame.quit()

    @staticmethod
    def _face_geometry_signature(observations: List[FaceObservation]) -> Optional[np.ndarray]:
        """Scale-invariant facial proportion signature to detect a new person stepping in."""
        if not observations:
            return None
        obs = max(observations, key=lambda o: o.frontal_score)
        lm = obs.landmarks_2d
        inter_ocular = float(np.linalg.norm(lm[263] - lm[33])) + 1e-5
        ratios = np.array(
            [
                np.linalg.norm(lm[454] - lm[234]) / inter_ocular,  # face width
                np.linalg.norm(lm[152] - lm[10]) / inter_ocular,   # face height
                np.linalg.norm(lm[1] - lm[168]) / inter_ocular,    # nose length
                np.linalg.norm(lm[291] - lm[61]) / inter_ocular,   # mouth width
                np.linalg.norm(lm[152] - lm[1]) / inter_ocular,    # lower face length
                np.linalg.norm(lm[172] - lm[397]) / inter_ocular,  # jaw width
            ],
            dtype=np.float32,
        )
        return ratios


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="mirror",
        description="MIRROR — 3D Gaussian Splatting Pepper's Ghost Hologram Art Installation",
    )
    parser.add_argument("--config", type=str, default="config/default.yaml", help="Path to YAML config file.")
    parser.add_argument(
        "--cameras",
        type=str,
        default=None,
        help="Comma-separated V4L2 camera indices (max 3), e.g. '0' or '0,2' or '0,2,4'. Default: auto-detect.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["pyramid4", "peppers_single", "orbit3d"],
        default=None,
        help="Initial hologram projection layout.",
    )
    parser.add_argument("--demo", action="store_true", help="Run synthetic gallery visitor simulation without cameras.")
    parser.add_argument("--no-depth", action="store_true", help="Disable Depth-Anything-V2 (faster CPU/low-VRAM mode).")
    parser.add_argument("--fullscreen", action="store_true", help="Launch directly in borderless fullscreen mode.")
    parser.add_argument("--hud", action="store_true", help="Show Operator Studio HUD on startup.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg_path = Path(args.config)
    cfg = MirrorConfig.load(cfg_path)

    if args.cameras is not None:
        cfg.cameras.indices = [int(x.strip()) for x in args.cameras.split(",") if x.strip()][:3]
    if args.mode is not None:
        cfg.hologram.mode = args.mode
    if args.demo:
        cfg.cameras.demo_mode = True
    if args.no_depth:
        cfg.cameras.use_depth_anything = False
    if args.fullscreen:
        cfg.hologram.fullscreen = True
    if args.hud:
        cfg.hologram.show_hud = True

    app = MirrorInstallationApp(cfg, config_path=cfg_path)
    app.run()


if __name__ == "__main__":
    main()
