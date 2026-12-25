"""60 FPS OpenGL (ModernGL) True Anisotropic EWA 3D Gaussian Splatting + 4-Sided Pepper's Ghost Renderer.

Supports both interactive Pygame-OpenGL display windows AND headless standalone EGL
offscreen rendering (for automated visual verification and high-res snapshot exports).
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import moderngl
import numpy as np
import torch

from mirror.config import HologramConfig
from mirror.geometry.canonical_bust import GaussianCloud
from mirror.renderer.shaders import (
    COMPOSER_FRAG_SHADER,
    COMPOSER_VERT_SHADER,
    GAUSSIAN_FRAG_SHADER,
    GAUSSIAN_VERT_SHADER,
    OVERLAY_FRAG_SHADER,
)


def _look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Standard right-handed OpenGL look-at view matrix (camera looks down -Z)."""
    f = target - eye
    f = f / max(float(np.linalg.norm(f)), 1e-6)
    s = np.cross(f, up)
    s = s / max(float(np.linalg.norm(s)), 1e-6)
    u = np.cross(s, f)

    M = np.eye(4, dtype=np.float32)
    M[0, :3] = s
    M[1, :3] = u
    M[2, :3] = -f
    M[0, 3] = -float(np.dot(s, eye))
    M[1, 3] = -float(np.dot(u, eye))
    M[2, 3] = float(np.dot(f, eye))
    return M


def _perspective(fov_y_deg: float, aspect: float, z_near: float = 0.15, z_far: float = 30.0) -> Tuple[np.ndarray, float]:
    """OpenGL perspective projection matrix + vertical focal multiplier."""
    f = 1.0 / math.tan(math.radians(fov_y_deg) * 0.5)
    P = np.zeros((4, 4), dtype=np.float32)
    P[0, 0] = f / aspect
    P[1, 1] = f
    P[2, 2] = (z_far + z_near) / (z_near - z_far)
    P[2, 3] = (2.0 * z_far * z_near) / (z_near - z_far)
    P[3, 2] = -1.0
    return P, f


class HologramRenderer:
    """Renders 3D Gaussian Splats into 4-sided Pepper's Ghost pyramid, single pane, or 3D orbit."""

    MODE_IDS = {"pyramid4": 0, "peppers_single": 1, "orbit3d": 2, "studio": 2}

    def __init__(
        self,
        ctx: moderngl.Context,
        cfg: HologramConfig,
    ) -> None:
        self.ctx = ctx
        self.cfg = cfg
        self.tile_res = int(cfg.view_resolution)

        # Interactive orbit camera parameters (used in orbit3d / studio modes)
        self.orbit_yaw = 0.0
        self.orbit_pitch = 0.06
        self.orbit_dist = float(cfg.camera_distance)

        # 1. Compile EWA 3D Gaussian Splatting program
        self.gs_prog = ctx.program(
            vertex_shader=GAUSSIAN_VERT_SHADER,
            fragment_shader=GAUSSIAN_FRAG_SHADER,
        )
        quad_verts = np.array(
            [-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0],
            dtype=np.float32,
        )
        self.quad_vbo = ctx.buffer(quad_verts.tobytes())
        # Dynamic per-instance Gaussian buffer (resized automatically if cloud grows)
        self._inst_capacity = 32768
        self._inst_stride_floats = 17  # 3+3+4+3+1+3
        self.inst_vbo = ctx.buffer(reserve=self._inst_capacity * self._inst_stride_floats * 4, dynamic=True)
        self.gs_vao = ctx.vertex_array(
            self.gs_prog,
            [
                (self.quad_vbo, "2f", "in_quad"),
                (
                    self.inst_vbo,
                    "3f 3f 4f 3f 1f 3f /i",
                    "in_mean",
                    "in_scale",
                    "in_quat",
                    "in_color",
                    "in_opacity",
                    "in_normal",
                ),
            ],
        )

        # 2. Offscreen 2x2 multi-view atlas FBO (Front, Right, Back, Left)
        atlas_dim = self.tile_res * 2
        self.views_tex = ctx.texture((atlas_dim, atlas_dim), 4, dtype="f2")
        self.views_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.views_tex.repeat_x = False
        self.views_tex.repeat_y = False
        self.views_fbo = ctx.framebuffer(color_attachments=[self.views_tex])

        # 3. Fullscreen Pepper's Ghost composer & HUD overlay blitter
        fs_quad = np.array(
            [
                -1.0, -1.0, 0.0, 0.0,
                 1.0, -1.0, 1.0, 0.0,
                -1.0,  1.0, 0.0, 1.0,
                 1.0,  1.0, 1.0, 1.0,
            ],
            dtype=np.float32,
        )
        self.fs_vbo = ctx.buffer(fs_quad.tobytes())
        self.comp_prog = ctx.program(
            vertex_shader=COMPOSER_VERT_SHADER,
            fragment_shader=COMPOSER_FRAG_SHADER,
        )
        self.comp_vao = ctx.vertex_array(self.comp_prog, [(self.fs_vbo, "2f 2f", "in_pos", "in_uv")])

        self.overlay_prog = ctx.program(
            vertex_shader=COMPOSER_VERT_SHADER,
            fragment_shader=OVERLAY_FRAG_SHADER,
        )
        self.overlay_vao = ctx.vertex_array(self.overlay_prog, [(self.fs_vbo, "2f 2f", "in_pos", "in_uv")])
        self._hud_tex: Optional[moderngl.Texture] = None

    def _ensure_instance_capacity(self, count: int) -> None:
        if count <= self._inst_capacity:
            return
        self._inst_capacity = int(count * 1.25)
        self.inst_vbo.release()
        self.gs_vao.release()
        self.inst_vbo = self.ctx.buffer(
            reserve=self._inst_capacity * self._inst_stride_floats * 4,
            dynamic=True,
        )
        self.gs_vao = self.ctx.vertex_array(
            self.gs_prog,
            [
                (self.quad_vbo, "2f", "in_quad"),
                (
                    self.inst_vbo,
                    "3f 3f 4f 3f 1f 3f /i",
                    "in_mean",
                    "in_scale",
                    "in_quat",
                    "in_color",
                    "in_opacity",
                    "in_normal",
                ),
            ],
        )

    @staticmethod
    def _pack_cloud_tensor(cloud: GaussianCloud) -> torch.Tensor:
        """Pack GaussianCloud into contiguous (N, 17) float32 tensor on its current device."""
        return torch.cat(
            [
                cloud.means,
                cloud.scales,
                cloud.quats,
                cloud.colors,
                cloud.opacities.unsqueeze(-1),
                cloud.normals,
            ],
            dim=-1,
        ).contiguous()

    def _render_single_view(
        self,
        packed: torch.Tensor,
        means: torch.Tensor,
        view_mat: np.ndarray,
        proj_mat: np.ndarray,
        focal_px: Tuple[float, float],
        viewport_xywh: Tuple[int, int, int, int],
        diffusion_energy: float,
    ) -> None:
        """GPU-sort Gaussians back-to-front for this camera and draw instanced EWA splats."""
        # Fast GPU depth projection along camera -Z axis (third row of view matrix)
        vz = torch.tensor(view_mat[2, :3], device=means.device, dtype=means.dtype)
        # Smaller view-space z = farther from camera (since camera looks down -Z)
        # Sorting ascending puts farthest Gaussians FIRST -> exact back-to-front alpha compositing!
        cam_z = torch.mv(means, vz)
        order = torch.argsort(cam_z, dim=0, descending=False)
        sorted_np = packed.index_select(0, order).detach().cpu().numpy()

        n = sorted_np.shape[0]
        self._ensure_instance_capacity(n)
        self.inst_vbo.write(sorted_np.tobytes())

        vx, vy, vw, vh = viewport_xywh
        self.ctx.viewport = (vx, vy, vw, vh)

        # GLSL expects column-major matrices -> transpose row-major numpy matrices
        self.gs_prog["u_view"].write(view_mat.T.astype(np.float32).tobytes())
        self.gs_prog["u_proj"].write(proj_mat.T.astype(np.float32).tobytes())
        self.gs_prog["u_viewport"].value = (float(vw), float(vh))
        self.gs_prog["u_focal"].value = (float(focal_px[0]), float(focal_px[1]))
        self.gs_prog["u_rim_glow"].value = float(self.cfg.rim_glow)
        self.gs_prog["u_brightness"].value = float(self.cfg.brightness)
        self.gs_prog["u_contrast"].value = float(self.cfg.contrast)
        self.gs_prog["u_diffusion_energy"].value = float(diffusion_energy)

        self.gs_vao.render(moderngl.TRIANGLE_STRIP, instances=n)

    def render(
        self,
        cloud: GaussianCloud,
        window_size: Tuple[int, int],
        *,
        diffusion_energy: float = 0.0,
        target_fbo: Optional[moderngl.Framebuffer] = None,
        hud_rgba: Optional[np.ndarray] = None,
    ) -> None:
        """Render the 3D Gaussian cloud into the active hologram layout (and optional HUD)."""
        mode_id = self.MODE_IDS.get(self.cfg.mode, 0)
        packed = self._pack_cloud_tensor(cloud)
        means = cloud.means

        proj_mat, f_norm = _perspective(self.cfg.fov_deg, aspect=1.0)
        focal_px = (0.5 * self.tile_res * f_norm, 0.5 * self.tile_res * f_norm)

        # --- Pass 1: Render 1 or 4 orthogonal 3DGS views into the 2x2 FBO ---
        self.views_fbo.use()
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.BLEND)
        # Premultiplied alpha blending (back-to-front)
        self.ctx.blend_func = (moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA)
        self.ctx.clear(0.0, 0.0, 0.0, 0.0)

        target = np.array([0.0, -0.05, 0.0], dtype=np.float32)
        up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        r = float(self.cfg.camera_distance)

        if mode_id == 0:
            # 4-sided Pepper's Ghost Pyramid: Front (0°), Right (+90°), Back (180°), Left (-90°)
            angles = [0.0, math.pi * 0.5, math.pi, -math.pi * 0.5]
            tiles = [
                (0, 0, self.tile_res, self.tile_res),
                (self.tile_res, 0, self.tile_res, self.tile_res),
                (0, self.tile_res, self.tile_res, self.tile_res),
                (self.tile_res, self.tile_res, self.tile_res, self.tile_res),
            ]
            for ang, vp in zip(angles, tiles):
                eye = np.array([r * math.sin(ang), 0.05, r * math.cos(ang)], dtype=np.float32)
                view_mat = _look_at(eye, target, up)
                self._render_single_view(
                    packed, means, view_mat, proj_mat, focal_px, vp, diffusion_energy
                )
        elif mode_id == 1:
            # Single 45° Pepper's Ghost pane: Front view
            eye = np.array([0.0, 0.05, r], dtype=np.float32)
            view_mat = _look_at(eye, target, up)
            self._render_single_view(
                packed,
                means,
                view_mat,
                proj_mat,
                focal_px,
                (0, 0, self.tile_res, self.tile_res),
                diffusion_energy,
            )
        else:
            # Interactive 3D Orbit Inspector
            dist = self.orbit_dist
            cy = math.cos(self.orbit_pitch)
            eye = np.array(
                [
                    dist * math.sin(self.orbit_yaw) * cy,
                    dist * math.sin(self.orbit_pitch),
                    dist * math.cos(self.orbit_yaw) * cy,
                ],
                dtype=np.float32,
            )
            view_mat = _look_at(eye, target, up)
            self._render_single_view(
                packed,
                means,
                view_mat,
                proj_mat,
                focal_px,
                (0, 0, self.tile_res, self.tile_res),
                diffusion_energy,
            )

        # --- Pass 2: Compose onto display screen (pure black background + optical flips) ---
        if target_fbo is not None:
            target_fbo.use()
        else:
            self.ctx.screen.use()
        win_w, win_h = int(window_size[0]), int(window_size[1])
        self.ctx.viewport = (0, 0, win_w, win_h)
        self.ctx.disable(moderngl.BLEND)
        self.ctx.clear(0.0, 0.0, 0.0, 1.0)

        self.views_tex.use(location=0)
        self.comp_prog["u_views_tex"].value = 0
        self.comp_prog["u_mode"].value = mode_id
        self.comp_prog["u_window_size"].value = (float(win_w), float(win_h))
        # In orbit3d/studio mode disable optical mirroring so mouse drag feels natural
        mirror_h = 1 if (self.cfg.mirror_horizontal and mode_id != 2) else 0
        self.comp_prog["u_mirror_h"].value = mirror_h
        self.comp_prog["u_invert_pyramid"].value = 1 if self.cfg.invert_pyramid else 0
        self.comp_prog["u_center_gap"].value = float(self.cfg.center_gap)
        self.comp_prog["u_view_scale"].value = float(self.cfg.view_scale)
        self.comp_prog["u_diffusion_energy"].value = float(diffusion_energy)
        self.comp_vao.render(moderngl.TRIANGLE_STRIP)

        # --- Pass 3: Optional Toggleable Operator Studio HUD ---
        if hud_rgba is not None:
            hh, hw = hud_rgba.shape[:2]
            if self._hud_tex is None or self._hud_tex.size != (hw, hh):
                if self._hud_tex is not None:
                    self._hud_tex.release()
                self._hud_tex = self.ctx.texture((hw, hh), 4, dtype="f1")
                self._hud_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self._hud_tex.write(np.ascontiguousarray(hud_rgba).tobytes())
            self.ctx.enable(moderngl.BLEND)
            self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
            self._hud_tex.use(location=1)
            self.overlay_prog["u_hud_tex"].value = 1
            self.overlay_vao.render(moderngl.TRIANGLE_STRIP)

    def render_to_numpy(
        self,
        cloud: GaussianCloud,
        width: int = 1080,
        height: int = 1080,
        diffusion_energy: float = 0.0,
    ) -> np.ndarray:
        """Offscreen render to an (H, W, 3) uint8 RGB image (for snapshots & headless testing)."""
        tex = self.ctx.texture((width, height), 4, dtype="f1")
        fbo = self.ctx.framebuffer(color_attachments=[tex])
        try:
            self.render(cloud, (width, height), diffusion_energy=diffusion_energy, target_fbo=fbo)
            raw = fbo.read(components=3, alignment=1)
            img = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3)
            # Flip vertically from OpenGL bottom-up origin to standard top-down image
            return np.flipud(img).copy()
        finally:
            fbo.release()
            tex.release()

    def release(self) -> None:
        for obj in [
            self._hud_tex,
            self.overlay_vao,
            self.overlay_prog,
            self.comp_vao,
            self.comp_prog,
            self.fs_vbo,
            self.views_fbo,
            self.views_tex,
            self.gs_vao,
            self.inst_vbo,
            self.quad_vbo,
            self.gs_prog,
        ]:
            if obj is not None:
                obj.release()
