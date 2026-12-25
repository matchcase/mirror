"""100% Custom PyTorch UV-Gaussian Diffusion Model ('MirrorFlow').

Operates natively on the 10-channel [C=10, H, W] canonical 3D Gaussian Splat UV Atlas:
  - CylindricalConv2d uses circular horizontal padding (zero 360-degree seam around
    the back of the head!) and replicate vertical padding.
  - GaussianIdentityEncoder maps any visitor's 3D Gaussian atlas onto a hyperspherical
    identity manifold S^{D-1} so collective blending via SLERP stays on-manifold.
  - MirrorFlowUNet predicts the Rectified Flow velocity field v_theta(X_t, t, z) using
    Sinusoidal time embeddings, Adaptive GroupNorm (AdaGN), and bottleneck Multi-Head
    Spatial Self-Attention for global facial symmetry and 360° anatomical coherence.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class CylindricalConv2d(nn.Module):
    """2D convolution with circular wrap padding on width (azimuth) and replicate on height."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        groups: int = 1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.pad = kernel_size // 2
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
            groups=groups,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad > 0:
            x = F.pad(x, (self.pad, self.pad, 0, 0), mode="circular")
            x = F.pad(x, (0, 0, self.pad, self.pad), mode="replicate")
        return self.conv(x)


class SinusoidalTimeEmbedding(nn.Module):
    """Fourier sinusoidal embedding for continuous Rectified Flow time t in [0, 1]."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / max(half - 1, 1)
        )
        args = t[:, None] * freqs[None, :] * 1000.0
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class AdaGNResBlock(nn.Module):
    """Residual block with Adaptive GroupNorm conditioning on (time + identity latent)."""

    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, groups: int = 8) -> None:
        super().__init__()
        g1 = min(groups, in_ch)
        while in_ch % g1 != 0:
            g1 -= 1
        g2 = min(groups, out_ch)
        while out_ch % g2 != 0:
            g2 -= 1

        self.norm1 = nn.GroupNorm(g1, in_ch)
        self.conv1 = CylindricalConv2d(in_ch, out_ch, 3)
        self.norm2 = nn.GroupNorm(g2, out_ch)
        self.conv2 = CylindricalConv2d(out_ch, out_ch, 3)
        self.cond_proj = nn.Linear(cond_dim, out_ch * 2)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

        # Zero-init final conv for stable residual diffusion dynamics
        nn.init.zeros_(self.conv2.conv.weight)
        nn.init.zeros_(self.conv2.conv.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.cond_proj(F.silu(cond)).chunk(2, dim=-1)
        h = self.norm2(h) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv2(F.silu(h))
        return h + self.skip(x)


class SpatialSelfAttention2d(nn.Module):
    """Multi-head self-attention at bottleneck resolution for global symmetry & 360° coherence."""

    def __init__(self, channels: int, num_heads: int = 4) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.norm = nn.GroupNorm(min(8, channels), channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        h = self.norm(x)
        qkv = self.qkv(h).reshape(B, 3, self.num_heads, C // self.num_heads, H * W)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]  # (B, heads, head_dim, N)
        q = q.transpose(-2, -1)  # (B, heads, N, head_dim)
        k = k.transpose(-2, -1)
        v = v.transpose(-2, -1)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(-2, -1).reshape(B, C, H, W)
        return x + self.proj(attn)


class GaussianIdentityEncoder(nn.Module):
    """Encodes a [C=10, H, W] 3D Gaussian UV Atlas into a hyperspherical identity vector z in S^{D-1}."""

    def __init__(self, in_channels: int = 10, latent_dim: int = 64, base_ch: int = 32) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.net = nn.Sequential(
            CylindricalConv2d(in_channels, base_ch, 3, stride=2),
            nn.GroupNorm(8, base_ch),
            nn.SiLU(),
            CylindricalConv2d(base_ch, base_ch * 2, 3, stride=2),
            nn.GroupNorm(8, base_ch * 2),
            nn.SiLU(),
            CylindricalConv2d(base_ch * 2, base_ch * 4, 3, stride=2),
            nn.GroupNorm(8, base_ch * 4),
            nn.SiLU(),
            CylindricalConv2d(base_ch * 4, base_ch * 4, 3, stride=2),
            nn.GroupNorm(8, base_ch * 4),
            nn.SiLU(),
        )
        # Attention-weighted pooling focuses automatically on expressive facial & hair traits
        self.attn_pool = nn.Conv2d(base_ch * 4, 1, 1)
        self.head = nn.Sequential(
            nn.Linear(base_ch * 8, base_ch * 4),
            nn.SiLU(),
            nn.Linear(base_ch * 4, latent_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.net(x)  # (B, C, h, w)
        B, C, h, w = feat.shape
        weights = torch.softmax(self.attn_pool(feat).reshape(B, 1, h * w), dim=-1)
        pooled_attn = torch.sum(feat.reshape(B, C, h * w) * weights, dim=-1)
        pooled_mean = feat.mean(dim=(-2, -1))
        z = self.head(torch.cat([pooled_attn, pooled_mean], dim=-1))
        return F.normalize(z, dim=-1, eps=1e-6)


class MirrorFlowUNet(nn.Module):
    """Custom 4-scale Cylindrical Residual-Attention UNet predicting Rectified Flow velocity."""

    def __init__(
        self,
        in_channels: int = 10,
        base_channels: int = 48,
        latent_dim: int = 64,
    ) -> None:
        super().__init__()
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 3
        c4 = base_channels * 4
        cond_dim = base_channels * 4

        self.time_embed = nn.Sequential(
            SinusoidalTimeEmbedding(base_channels * 2),
            nn.Linear(base_channels * 2, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.cond_embed = nn.Sequential(
            nn.Linear(latent_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        # Learnable unconditional embedding for Classifier-Free Guidance
        self.null_latent = nn.Parameter(torch.zeros(1, latent_dim))

        # Encoder
        self.in_conv = CylindricalConv2d(in_channels, c1, 3)
        self.enc1 = AdaGNResBlock(c1, c1, cond_dim)
        self.down1 = CylindricalConv2d(c1, c2, 3, stride=2)

        self.enc2 = AdaGNResBlock(c2, c2, cond_dim)
        self.down2 = CylindricalConv2d(c2, c3, 3, stride=2)

        self.enc3 = AdaGNResBlock(c3, c3, cond_dim)
        self.down3 = CylindricalConv2d(c3, c4, 3, stride=2)

        # Bottleneck (20x20 for 160x160 atlas)
        self.mid1 = AdaGNResBlock(c4, c4, cond_dim)
        self.mid_attn = SpatialSelfAttention2d(c4, num_heads=4)
        self.mid2 = AdaGNResBlock(c4, c4, cond_dim)

        # Decoder
        self.up3 = CylindricalConv2d(c4, c3, 3)
        self.dec3 = AdaGNResBlock(c3 + c3, c3, cond_dim)

        self.up2 = CylindricalConv2d(c3, c2, 3)
        self.dec2 = AdaGNResBlock(c2 + c2, c2, cond_dim)

        self.up1 = CylindricalConv2d(c2, c1, 3)
        self.dec1 = AdaGNResBlock(c1 + c1, c1, cond_dim)

        self.out_norm = nn.GroupNorm(min(8, c1), c1)
        self.out_conv = CylindricalConv2d(c1, in_channels, 3)

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        z_cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B = x_t.shape[0]
        if z_cond is None:
            z_cond = self.null_latent.expand(B, -1)
        cond = self.time_embed(t) + self.cond_embed(z_cond)

        h0 = self.in_conv(x_t)
        s1 = self.enc1(h0, cond)
        h = self.down1(s1)

        s2 = self.enc2(h, cond)
        h = self.down2(s2)

        s3 = self.enc3(h, cond)
        h = self.down3(s3)

        h = self.mid1(h, cond)
        h = self.mid_attn(h)
        h = self.mid2(h, cond)

        h = F.interpolate(h, size=s3.shape[-2:], mode="bilinear", align_corners=False)
        h = self.up3(h)
        h = self.dec3(torch.cat([h, s3], dim=1), cond)

        h = F.interpolate(h, size=s2.shape[-2:], mode="bilinear", align_corners=False)
        h = self.up2(h)
        h = self.dec2(torch.cat([h, s2], dim=1), cond)

        h = F.interpolate(h, size=s1.shape[-2:], mode="bilinear", align_corners=False)
        h = self.up1(h)
        h = self.dec1(torch.cat([h, s1], dim=1), cond)

        return self.out_conv(F.silu(self.out_norm(h)))


class MirrorFlowModel(nn.Module):
    """Joint Identity Encoder + Rectified Flow UV-Gaussian Diffusion Network."""

    def __init__(
        self,
        in_channels: int = 10,
        base_channels: int = 48,
        latent_dim: int = 64,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.latent_dim = latent_dim
        self.encoder = GaussianIdentityEncoder(in_channels=in_channels, latent_dim=latent_dim)
        self.unet = MirrorFlowUNet(
            in_channels=in_channels,
            base_channels=base_channels,
            latent_dim=latent_dim,
        )

    def encode_identity(self, atlas: torch.Tensor) -> torch.Tensor:
        if atlas.ndim == 3:
            atlas = atlas.unsqueeze(0)
        return self.encoder(atlas)

    def predict_velocity(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        z_cond: Optional[torch.Tensor] = None,
        cfg_scale: float = 1.0,
    ) -> torch.Tensor:
        """Predict Rectified Flow velocity with optional Classifier-Free Guidance."""
        if z_cond is None or abs(cfg_scale - 1.0) < 1e-4:
            return self.unet(x_t, t, z_cond)
        # Batched CFG evaluation (single GPU kernel pass!)
        x_cat = torch.cat([x_t, x_t], dim=0)
        t_cat = torch.cat([t, t], dim=0)
        z_null = self.unet.null_latent.expand(x_t.shape[0], -1)
        z_cat = torch.cat([z_null, z_cond], dim=0)
        v_uncond, v_cond = self.unet(x_cat, t_cat, z_cat).chunk(2, dim=0)
        return v_uncond + cfg_scale * (v_cond - v_uncond)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
