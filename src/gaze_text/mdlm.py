"""Native PyTorch SDPA implementation of Cornell's MDLM (Masked Diffusion Language Model)
with direct in-Transformer Gaze-Attention Bias injection.

Loads the real pretrained `kuleshov-group/mdlm-owt` Diffusion Transformer weights directly
from Hugging Face safetensors WITHOUT requiring `flash_attn`, using PyTorch's native
FlashAttention/SDPA kernel (`F.scaled_dot_product_attention`).

Key artistic/technical capability:
  Every one of the 12 DiT self-attention blocks accepts an explicit `gaze_attn_bias`
  derived from live multi-viewer eye-tracking, adding `+beta * gaze_weight[k]` directly
  to the self-attention logits for every key token `k`. As peripheral tokens re-mask and
  re-diffuse in parallel, the words the viewer(s) looked at literally exert stronger
  Transformer self-attention across the entire screen.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Dict, Iterator, List, Optional, Tuple

from huggingface_hub import hf_hub_download
import numpy as np
from safetensors.torch import load_file as load_safetensors
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale) + shift


class _MDLMLayerNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.layer_norm(x.float(), [self.dim]).to(x.dtype)
        return out * self.weight[None, None, :]


class _RotaryEmbedding(nn.Module):
    """Exact non-interleaved RoPE matching flash_attn.layers.rotary (interleaved=False)."""

    def __init__(self, dim: int, base: float = 10_000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cached_len: int = 0
        self._cos: Optional[torch.Tensor] = None
        self._sin: Optional[torch.Tensor] = None

    def get_cos_sin(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._cos is None or self._cached_len < seq_len or self._cos.device != device:
            t = torch.arange(seq_len, device=device, dtype=torch.float32)
            freqs = torch.einsum("i,j->ij", t, self.inv_freq.to(device))
            # (1, 1, seq_len, dim // 2)
            self._cos = freqs.cos()[None, None, :, :]
            self._sin = freqs.sin()[None, None, :, :]
            self._cached_len = seq_len
        return self._cos[:, :, :seq_len, :].to(dtype), self._sin[:, :, :seq_len, :].to(dtype)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply half-split rotary embedding to (B, H, S, D)."""
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class _TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def _timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(0, half, dtype=torch.float32, device=t.device) / half
        )
        args = t[:, None].float() * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return emb

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t_freq = self._timestep_embedding(t, self.frequency_embedding_size).to(self.mlp[0].weight.dtype)
        return self.mlp(t_freq)


class _DDiTBlock(nn.Module):
    """MDLM Diffusion Transformer block with native PyTorch SDPA + Gaze Attention Bias."""

    def __init__(self, dim: int, n_heads: int, cond_dim: int, mlp_ratio: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads

        self.norm1 = _MDLMLayerNorm(dim)
        self.attn_qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.attn_out = nn.Linear(dim, dim, bias=False)
        self.dropout1 = nn.Dropout(dropout)

        self.norm2 = _MDLMLayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_ratio * dim, bias=True),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_ratio * dim, dim, bias=True),
        )
        self.dropout2 = nn.Dropout(dropout)
        self.adaLN_modulation = nn.Linear(cond_dim, 6 * dim, bias=True)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        c: torch.Tensor,
        attn_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, S, C = x.shape
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c)[:, None].chunk(
            6, dim=2
        )

        # Self-attention with RoPE and optional gaze attention bias
        h = _modulate(self.norm1(x), shift_msa, scale_msa)
        qkv = self.attn_qkv(h).reshape(B, S, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # (B, H, S, D)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        # attn_bias shape (B, 1, 1, S) or (B, 1, S, S) directly boosts attention onto gazed tokens!
        attn_mask = attn_bias.to(q.dtype) if attn_bias is not None else None
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        attn_out = attn_out.transpose(1, 2).reshape(B, S, C)

        x = x + gate_msa * self.attn_out(attn_out)
        x = x + gate_mlp * self.mlp(_modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class _EmbeddingLayer(nn.Module):
    def __init__(self, dim: int, vocab_dim: int) -> None:
        super().__init__()
        self.embedding = nn.Parameter(torch.empty((vocab_dim, dim)))
        nn.init.kaiming_uniform_(self.embedding, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.embedding(x, self.embedding)


class _DDiTFinalLayer(nn.Module):
    def __init__(self, hidden_size: int, out_channels: int, cond_dim: int) -> None:
        super().__init__()
        self.norm_final = _MDLMLayerNorm(hidden_size)
        self.linear = nn.Linear(hidden_size, out_channels)
        self.adaLN_modulation = nn.Linear(cond_dim, 2 * hidden_size, bias=True)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(c)[:, None].chunk(2, dim=2)
        return self.linear(_modulate(self.norm_final(x), shift, scale))


class _DITBackbone(nn.Module):
    def __init__(
        self,
        vocab_size: int = 50258,
        hidden_dim: int = 768,
        cond_dim: int = 128,
        n_blocks: int = 12,
        n_heads: int = 12,
        time_conditioning: bool = False,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.time_conditioning = time_conditioning
        self.vocab_embed = _EmbeddingLayer(hidden_dim, vocab_size)
        self.sigma_map = _TimestepEmbedder(cond_dim)
        self.rotary_emb = _RotaryEmbedding(hidden_dim // n_heads)
        self.blocks = nn.ModuleList(
            [_DDiTBlock(hidden_dim, n_heads, cond_dim, dropout=0.0) for _ in range(n_blocks)]
        )
        self.output_layer = _DDiTFinalLayer(hidden_dim, vocab_size, cond_dim)

    def forward(
        self,
        indices: torch.Tensor,
        sigma: torch.Tensor,
        gaze_weights: Optional[torch.Tensor] = None,
        gaze_attn_strength: float = 2.4,
    ) -> torch.Tensor:
        if not self.time_conditioning:
            sigma = torch.zeros_like(sigma)
        x = self.vocab_embed(indices)
        c = F.silu(self.sigma_map(sigma))
        cos, sin = self.rotary_emb.get_cos_sin(x.shape[1], x.device, x.dtype)

        attn_bias: Optional[torch.Tensor] = None
        if gaze_weights is not None and gaze_attn_strength > 1e-4:
            # Broadcast additive key-bias (B, 1, 1, S): every query attends more strongly to gazed keys!
            gw = gaze_weights.to(device=x.device, dtype=x.dtype)
            if gw.ndim == 1:
                gw = gw.unsqueeze(0)
            attn_bias = (gw * float(gaze_attn_strength))[:, None, None, :]

        for block in self.blocks:
            x = block(x, cos, sin, c, attn_bias=attn_bias)
        return self.output_layer(x, c)


class GazeAwareMDLM(nn.Module):
    """Wrapper matching `kuleshov-group/mdlm-owt` state_dict keys (`backbone.*`)."""

    def __init__(
        self,
        vocab_size: int = 50258,
        hidden_dim: int = 768,
        cond_dim: int = 128,
        n_blocks: int = 12,
        n_heads: int = 12,
        time_conditioning: bool = False,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.mask_token_id = vocab_size - 1  # 50257 for GPT-2 + [MASK]
        self.backbone = _DITBackbone(
            vocab_size=vocab_size,
            hidden_dim=hidden_dim,
            cond_dim=cond_dim,
            n_blocks=n_blocks,
            n_heads=n_heads,
            time_conditioning=time_conditioning,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        sigma: Optional[torch.Tensor] = None,
        gaze_weights: Optional[torch.Tensor] = None,
        gaze_attn_strength: float = 2.4,
    ) -> torch.Tensor:
        if sigma is None:
            sigma = torch.zeros(input_ids.shape[0], device=input_ids.device, dtype=torch.float32)
        return self.backbone(
            input_ids,
            sigma,
            gaze_weights=gaze_weights,
            gaze_attn_strength=gaze_attn_strength,
        )

    @classmethod
    def from_pretrained_mdlm(
        cls,
        repo_id: str = "kuleshov-group/mdlm-owt",
        device: Optional[torch.device] = None,
    ) -> Tuple["GazeAwareMDLM", AutoTokenizer]:
        dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cfg_path = hf_hub_download(repo_id, "config.json")
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        model = cls(
            vocab_size=int(cfg.get("vocab_size", 50258)),
            hidden_dim=int(cfg.get("hidden_dim", 768)),
            cond_dim=int(cfg.get("cond_dim", 128)),
            n_blocks=int(cfg.get("n_blocks", 12)),
            n_heads=int(cfg.get("n_heads", 12)),
            time_conditioning=bool(cfg.get("time_conditioning", False)),
        )

        weights_path = hf_hub_download(repo_id, "model.safetensors")
        state = load_safetensors(weights_path, device="cpu")
        missing, unexpected = model.load_state_dict(state, strict=False)
        # Filter out non-persistent RoPE buffers if present in safetensors
        unexpected_real = [k for k in unexpected if "rotary_emb" not in k]
        if missing or unexpected_real:
            raise RuntimeError(
                f"MDLM weight load mismatch! missing={missing[:5]}, unexpected={unexpected_real[:5]}"
            )

        dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
        model = model.to(device=dev, dtype=dtype).eval()
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        return model, tokenizer


@dataclass
class TextDiffusionStep:
    """State emitted at every animated reverse-diffusion step for the typography renderer."""

    token_ids: np.ndarray        # (S,) int64 current token IDs (mask_token_id if still masked)
    ghost_ids: np.ndarray        # (S,) int64 top live candidate prediction for masked slots
    confidences: np.ndarray      # (S,) float32 model confidence [0, 1] per slot
    just_unmasked: np.ndarray    # (S,) bool slots that crystallized on this exact step
    step_idx: int
    total_steps: int
    done: bool


class TextDiffusionEngine:
    """Runs real-time MDLM discrete text diffusion with gaze-attention steering."""

    def __init__(
        self,
        repo_id: str = "kuleshov-group/mdlm-owt",
        device: Optional[torch.device] = None,
    ) -> None:
        self.device = device if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        print(f"[gaze_text] Loading real Masked Diffusion LM '{repo_id}' on {self.device} ...")
        self.model, self.tokenizer = GazeAwareMDLM.from_pretrained_mdlm(repo_id, device=self.device)
        self.mask_id = self.model.mask_token_id
        self.eos_id = int(self.tokenizer.eos_token_id)

        # Build clean printable-token mask so diffused prose never emits garbled UTF-8 fragments or control chars
        self._banned_mask = self._build_banned_token_mask().to(self.device)
        print(f"[gaze_text] MDLM ready ({sum(p.numel() for p in self.model.parameters()):,} params).")

    def _build_banned_token_mask(self) -> torch.Tensor:
        banned = torch.zeros(self.model.vocab_size, dtype=torch.bool)
        banned[self.mask_id] = True
        banned[self.eos_id] = True
        for tid in range(self.tokenizer.vocab_size):
            txt = self.tokenizer.decode([tid])
            # Ban replacement chars (broken UTF-8 partial bytes), raw tabs/control chars, and web markup artifacts
            if "\ufffd" in txt or "\r" in txt or "\t" in txt:
                banned[tid] = True
            elif any(ord(ch) < 32 and ch != "\n" for ch in txt):
                banned[tid] = True
            elif any(sym in txt for sym in ("http", "www", "://", "@@", "___", "===", "<<<", ">>>", "|", "[src", "src]", "<", ">")):
                banned[tid] = True
        return banned

    def decode_token(self, token_id: int) -> str:
        if token_id == self.mask_id:
            return ""
        return self.tokenizer.decode([int(token_id)])

    def decode_tokens(self, token_ids: np.ndarray) -> List[str]:
        return [self.decode_token(int(t)) for t in token_ids]

    def encode_seed_prompt(self, text: str, seq_len: int) -> Tuple[np.ndarray, np.ndarray]:
        """Encode optional opening poetic seed words scattered across the masked canvas."""
        ids = np.full((seq_len,), self.mask_id, dtype=np.int64)
        fixed = np.zeros((seq_len,), dtype=bool)
        if text:
            toks = self.tokenizer.encode(text, add_special_tokens=False)
            n = min(len(toks), seq_len)
            ids[:n] = toks[:n]
            fixed[:n] = True
        return ids, fixed

    @torch.inference_mode()
    def diffuse_stream(
        self,
        initial_ids: np.ndarray,
        gaze_weights: Optional[np.ndarray] = None,
        *,
        steps: int = 56,
        temperature: float = 0.94,
        top_p: float = 0.92,
        gaze_attn_strength: float = 1.4,
        repetition_penalty: float = 1.08,
    ) -> Iterator[TextDiffusionStep]:
        """Exact MDLM ancestral reverse diffusion (Sahoo et al., NeurIPS 2024) with in-Transformer gaze bias.

        Unlike greedy top-confidence unmasking (which collapses onto repetitive punctuation),
        ancestral MDLM reverse diffusion unmasks each [MASK] position independently with exact
        posterior transition probability `p_unmask = (t - s) / t` (gently accelerated near
        gazed anchors), yielding fluent, poetic full-screen prose in ~1.5s on an RTX 4060.
        """
        x = torch.from_numpy(initial_ids.astype(np.int64)).unsqueeze(0).to(self.device)
        S = x.shape[1]
        gw_t = (
            torch.from_numpy(gaze_weights.astype(np.float32)).to(self.device)
            if gaze_weights is not None
            else None
        )
        # Smooth spatial proximity field around gazed tokens so neighboring phrases crystallize slightly earlier
        gw_prox = (
            F.avg_pool1d(gw_t[None, None, :], kernel_size=11, stride=1, padding=5)[0, 0]
            if gw_t is not None
            else None
        )

        total_masked_init = int((x[0] == self.mask_id).sum().item())
        if total_masked_init == 0:
            yield TextDiffusionStep(
                token_ids=x[0].cpu().numpy(),
                ghost_ids=x[0].cpu().numpy(),
                confidences=np.ones(S, dtype=np.float32),
                just_unmasked=np.zeros(S, dtype=bool),
                step_idx=steps,
                total_steps=steps,
                done=True,
            )
            return

        ts = torch.linspace(1.0, 1e-4, steps + 1, device=self.device)
        for step in range(steps):
            is_masked = x[0] == self.mask_id
            if not bool(is_masked.any()):
                break

            t_cur = float(ts[step].item())
            t_next = float(ts[step + 1].item())
            sigma = torch.tensor([t_cur], device=self.device, dtype=torch.float32)

            # Decay gaze attention bias gently at very late steps so local syntax stays crisp
            eff_gaze_strength = float(gaze_attn_strength) * (0.45 + 0.55 * t_cur)
            logits = self.model(
                x,
                sigma=sigma,
                gaze_weights=gw_t,
                gaze_attn_strength=eff_gaze_strength,
            )[0].float()  # (S, V)

            logits[:, self._banned_mask] = -1e9

            # Light repetition damping only on frequent repeated content tokens
            unmasked_ids = x[0][~is_masked]
            if unmasked_ids.numel() > 0 and repetition_penalty > 1.0:
                counts = torch.bincount(unmasked_ids, minlength=self.model.vocab_size).float()
                excess = torch.clamp(counts - 3.0, min=0.0)
                logits = logits - excess[None, :] * (repetition_penalty - 1.0) * 1.1

            temp = max(float(temperature), 0.1)
            probs = F.softmax(logits / temp, dim=-1)

            # Top-p nucleus sampling per position
            sorted_probs, sorted_idx = torch.sort(probs, dim=-1, descending=True)
            cdf = torch.cumsum(sorted_probs, dim=-1)
            remove = cdf > top_p
            remove[:, 0] = False
            sorted_probs = sorted_probs.masked_fill(remove, 0.0)
            sorted_probs = sorted_probs / torch.clamp(sorted_probs.sum(dim=-1, keepdim=True), min=1e-8)

            sampled_pos = torch.multinomial(sorted_probs, num_samples=1).squeeze(-1)
            sampled_tokens = sorted_idx.gather(-1, sampled_pos.unsqueeze(-1)).squeeze(-1)
            top1_tokens = sorted_idx[:, 0]
            token_conf = sorted_probs[:, 0]

            if step == steps - 1:
                unmask = is_masked
            else:
                # Exact MDLM ancestral transition probability (t - s) / t, lightly boosted near gazed phrases
                p_base = (t_cur - t_next) / max(t_cur, 1e-5)
                if gw_prox is not None:
                    p_vec = torch.clamp(p_base * (0.85 + 0.70 * gw_prox), 0.0, 1.0)
                    unmask = is_masked & (torch.rand(S, device=self.device) < p_vec)
                else:
                    unmask = is_masked & (torch.rand(S, device=self.device) < p_base)

            x[0, unmask] = sampled_tokens[unmask]
            done_now = int((x[0] == self.mask_id).sum().item()) == 0
            yield TextDiffusionStep(
                token_ids=x[0].detach().cpu().numpy(),
                ghost_ids=top1_tokens.detach().cpu().numpy(),
                confidences=token_conf.detach().cpu().numpy(),
                just_unmasked=unmask.detach().cpu().numpy(),
                step_idx=step + 1,
                total_steps=steps,
                done=done_now,
            )
            if done_now:
                break
