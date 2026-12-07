"""Aria-STT: FastConformer (8x depthwise-separable subsampling) + Self-Conditioned InterCTC.

Architecture overview:
  1. DepthwiseSubsampling (8x): 3 strided Conv2D stages (10 ms Mel -> 80 ms frames, 64x less attention).
  2. N Conformer blocks (Macaron 0.5*FFN -> MHSA with RoPE -> ConvModule with GLU -> 0.5*FFN).
  3. Self-Conditioned InterCTC at intermediate layers (e.g. layers 4 & 8): provisional CTC probs are
     projected back into the hidden stream so deeper layers can refine the full utterance in parallel.
     Optionally, the first InterCTC layer can predict Italian phonemes (2-stage Phoneme -> Orthography).
  4. Final CTC linear head -> [B, T_out, vocab_size + 1] (blank at index 0).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from aria_stt.text import BLANK_ID, Tokenizer
from aria_stt.transducer import (
    StatelessPredictor,
    TransducerJoiner,
    compute_rnnt_with_silence,
)


@dataclass
class Config:
    vocab_size: int = 512  # non-blank tokens; output classes = vocab_size + 1
    n_mels: int = 80
    d_model: int = 192
    n_layers: int = 12
    n_heads: int = 4
    ff_mult: int = 4
    conv_kernel: int = 9
    dropout: float = 0.1
    interctc_layers: tuple[int, ...] = (4, 8)  # 1-indexed layers with Self-Conditioned InterCTC
    phoneme_vocab_size: int = 0  # >0: first InterCTC layer predicts phonemes (2-stage ablation)
    phoneme_upsample: int = 1  # >1: temporal upsample factor (e.g. 2 -> 40 ms) for phoneme InterCTC head
    dual_speed: bool = False  # True: 4x (40 ms) layers 1..phoneme_layer -> 2x downsample -> 8x (80 ms) deeper layers
    causal_conv: bool = False  # True: causal depthwise ConvModule (left_pad=k-1, right_pad=0) for O(1) streaming
    mel_pad_mode: str = "reflect"  # "constant" matches StreamingLogMel bit-for-bit (used in v2); "reflect" for v0/v1
    transducer: bool = False  # True: Hybrid Stateless Transducer (RNN-T) + CTC/InterCTC
    transducer_pred_dim: int = 192
    transducer_joiner_dim: int = 256
    transducer_context_size: int = 2

    def to_dict(self) -> dict:
        d = asdict(self)
        d["interctc_layers"] = list(self.interctc_layers)
        return d

    @classmethod
    def from_dict(cls, data: dict) -> Config:
        d = dict(data)
        if "interctc_layers" in d:
            d["interctc_layers"] = tuple(int(x) for x in d["interctc_layers"])
        return cls(**d)


def subsampled_lengths(mel_lengths: torch.Tensor, stages: int = 3) -> torch.Tensor:
    """Exact output time length after `stages` stride-2 layers (kernel=3, padding=1)."""
    lengths = mel_lengths
    for _ in range(stages):
        lengths = torch.div(lengths + 1, 2, rounding_mode="floor")
    return lengths.clamp_min(1)


class DepthwiseSubsampling(nn.Module):
    """FastConformer depthwise-separable Conv2D downsampler (8x for stages=3, 4x for stages=2)."""

    def __init__(self, n_mels: int, d_model: int, stages: int = 3):
        super().__init__()
        if stages not in (2, 3):
            raise ValueError(f"stages must be 2 or 3, got {stages}")
        self.stages = stages
        self.conv1 = nn.Conv2d(1, d_model, kernel_size=3, stride=2, padding=1)
        self.dw2 = nn.Conv2d(d_model, d_model, kernel_size=3, stride=2, padding=1, groups=d_model)
        self.pw2 = nn.Conv2d(d_model, d_model, kernel_size=1)
        if stages == 3:
            self.dw3: nn.Conv2d | None = nn.Conv2d(
                d_model, d_model, kernel_size=3, stride=2, padding=1, groups=d_model
            )
            self.pw3: nn.Conv2d | None = nn.Conv2d(d_model, d_model, kernel_size=1)
        else:
            self.dw3 = None
            self.pw3 = None

        freq_out = n_mels
        for _ in range(stages):
            freq_out = (freq_out + 1) // 2
        self.proj = nn.Linear(d_model * freq_out, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, mel: torch.Tensor, mel_lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # mel: [B, T, n_mels] -> [B, 1, T, n_mels]
        def _mask_t(t: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
            m = torch.arange(t.shape[2], device=t.device).unsqueeze(0) < lens.unsqueeze(1)
            return t * m[:, None, :, None]

        x = _mask_t(mel.unsqueeze(1), mel_lengths)
        l_cur = torch.div(mel_lengths + 1, 2, rounding_mode="floor").clamp_min(1)
        x = _mask_t(F.silu(self.conv1(x)), l_cur)
        l_cur = torch.div(l_cur + 1, 2, rounding_mode="floor").clamp_min(1)
        x = _mask_t(F.silu(self.pw2(self.dw2(x))), l_cur)
        if self.dw3 is not None and self.pw3 is not None:
            l_cur = torch.div(l_cur + 1, 2, rounding_mode="floor").clamp_min(1)
            x = _mask_t(F.silu(self.pw3(self.dw3(x))), l_cur)

        bsz, ch, t_out, f_out = x.shape
        x = x.permute(0, 2, 1, 3).reshape(bsz, t_out, ch * f_out)
        x = self.norm(self.proj(x))
        out_lengths = l_cur.clamp(max=t_out)
        return x, out_lengths

    def forward_chunk(
        self,
        mel_chunk: torch.Tensor,
        sub1: torch.Tensor,
        sub2: torch.Tensor,
        sub3: torch.Tensor | None = None,
        core_mel: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Exact zero-lookahead streaming subsampling for chunks of length multiple of 2^stages.

        When `core_mel` is given (Emformer right-context lookahead, `mel_chunk.shape[1] = core_mel + 8*R`),
        computes subsampling over the full chunk+lookahead window but commits only the `core_mel` boundary
        frame into `(new_sub1, new_sub2, new_sub3)`.
        """
        c0 = mel_chunk.shape[1] if core_mel is None else core_mel
        c1 = c0 // 2
        c2 = c1 // 2

        x0 = mel_chunk.unsqueeze(1)  # [B, 1, T_c, F]
        inp1 = torch.cat([sub1, x0], dim=2)
        x1 = F.silu(
            F.conv2d(inp1, self.conv1.weight, self.conv1.bias, stride=2, padding=(0, 1))
        )
        new_sub1 = x0[:, :, c0 - 1 : c0, :]

        inp2 = torch.cat([sub2, x1], dim=2)
        x2 = F.silu(
            self.pw2(
                F.conv2d(inp2, self.dw2.weight, self.dw2.bias, stride=2, padding=(0, 1), groups=self.dw2.groups)
            )
        )
        new_sub2 = x1[:, :, c1 - 1 : c1, :]

        new_sub3: torch.Tensor | None = None
        x_out = x2
        if self.dw3 is not None and self.pw3 is not None:
            if sub3 is None:
                raise ValueError("sub3 cache is required when DepthwiseSubsampling has stages=3")
            inp3 = torch.cat([sub3, x2], dim=2)
            x_out = F.silu(
                self.pw3(
                    F.conv2d(inp3, self.dw3.weight, self.dw3.bias, stride=2, padding=(0, 1), groups=self.dw3.groups)
                )
            )
            new_sub3 = x2[:, :, c2 - 1 : c2, :]

        bsz, ch, t_out, f_out = x_out.shape
        out = self.norm(self.proj(x_out.permute(0, 2, 1, 3).reshape(bsz, t_out, ch * f_out)))
        return out, new_sub1, new_sub2, new_sub3


class TemporalDownsample(nn.Module):
    """Masked 2x temporal downsampler (40 ms -> 80 ms) with strided residual highway."""

    def __init__(self, d_model: int):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.dw = nn.Conv1d(d_model, d_model, kernel_size=3, stride=2, padding=1, groups=d_model)
        self.pw = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        valid = torch.arange(x.shape[1], device=x.device).unsqueeze(0) < lengths.unsqueeze(1)
        h = self.norm(x) * valid.unsqueeze(-1)
        y = self.dw(h.transpose(1, 2)).transpose(1, 2)
        skip = (x * valid.unsqueeze(-1))[:, ::2, :]
        out_lengths = torch.div(lengths + 1, 2, rounding_mode="floor").clamp_min(1).clamp(max=y.shape[1])
        out_valid = torch.arange(y.shape[1], device=y.device).unsqueeze(0) < out_lengths.unsqueeze(1)
        out = (skip + self.pw(F.silu(y))) * out_valid.unsqueeze(-1)
        return out, out_lengths

    def forward_emformer(
        self,
        x_core: torch.Tensor,
        x_r: torch.Tensor,
        lengths: torch.Tensor,
        chunk_size_40: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Downsamples both core `[B, T_40, D]` and Emformer right-context `[B, K, 2R, D]` -> `[B, K, R, D]`."""
        out_core, out_lengths = self.forward(x_core, lengths)
        bsz, t_40, d_model = x_core.shape
        _, n_chunks, r_40, _ = x_r.shape
        valid_40 = torch.arange(t_40, device=x_core.device).unsqueeze(0) < lengths.unsqueeze(1)
        h_core = self.norm(x_core) * valid_40.unsqueeze(-1)

        end_pos = torch.arange(1, n_chunks + 1, device=x_core.device) * chunk_size_40 - 1
        in_b = end_pos < t_40
        left_1 = h_core[:, end_pos.clamp(max=max(t_40 - 1, 0)), :] * in_b[None, :, None]  # [B, K, D]

        h_r = self.norm(x_r)  # [B, K, 2R, D]
        h_cat = torch.cat([left_1.unsqueeze(2), h_r], dim=2)  # [B, K, 1 + 2R, D]
        h_flat = h_cat.reshape(bsz * n_chunks, 1 + r_40, d_model).transpose(1, 2)
        y_r = F.conv1d(h_flat, self.dw.weight, self.dw.bias, stride=2, padding=0, groups=self.dw.groups)
        y_r = y_r.transpose(1, 2).reshape(bsz, n_chunks, r_40 // 2, d_model)
        out_r = x_r[:, :, ::2, :] + self.pw(F.silu(y_r))
        return out_core, out_r, out_lengths

    def forward_chunk(
        self,
        x_chunk: torch.Tensor,
        down_cache: torch.Tensor,
        core_len: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact zero-lookahead streaming 2x downsample for even-length 40 ms chunks (`[B, 2C (+ 2R), D]`)."""
        c_len = x_chunk.shape[1] if core_len is None else core_len
        h_t = self.norm(x_chunk).transpose(1, 2)  # [B, D, 2C + 2R]
        h_cat = torch.cat([down_cache, h_t], dim=2)
        y = F.conv1d(h_cat, self.dw.weight, self.dw.bias, stride=2, padding=0, groups=self.dw.groups).transpose(1, 2)
        out = x_chunk[:, ::2, :] + self.pw(F.silu(y))
        new_cache = h_t[:, :, c_len - 1 : c_len]
        return out, new_cache


def _rope_from_positions(
    pos: torch.Tensor,
    head_dim: int,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=pos.device, dtype=torch.float32) / half))
    angles = torch.outer(pos.to(torch.float32), inv_freq)  # [T, half]
    cos = angles.cos().to(dtype)[None, None, :, :]
    sin = angles.sin().to(dtype)[None, None, :, :]
    return cos, sin


def _rope_cos_sin(
    seq_len: int,
    head_dim: int,
    device: torch.device,
    dtype: torch.dtype,
    offset: int | torch.Tensor = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-real RoPE tables (ONNX-safe, no complex tensors) with optional streaming position offset."""
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    if isinstance(offset, torch.Tensor):
        pos = pos + offset.to(device=device, dtype=torch.float32).reshape(())
    elif offset != 0:
        pos = pos + float(offset)
    return _rope_from_positions(pos, head_dim, dtype)


def _emformer_rope_cos_sin(
    t_len: int,
    chunk_size: int,
    right_context: int,
    head_dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact physical RoPE positions for concatenated `[core (0..T-1), right_context ((c+1)*C + j)]`."""
    n_chunks = (t_len + chunk_size - 1) // chunk_size
    core_pos = torch.arange(t_len, device=device, dtype=torch.float32)
    starts = (torch.arange(1, n_chunks + 1, device=device, dtype=torch.float32) * float(chunk_size)).unsqueeze(1)
    offs = torch.arange(right_context, device=device, dtype=torch.float32).unsqueeze(0)
    right_pos = (starts + offs).reshape(-1)
    return _rope_from_positions(torch.cat([core_pos, right_pos], dim=0), head_dim, dtype)


def _chunk_attention_mask(
    seq_len: int,
    chunk_size: int,
    left_chunks: int | None,
    device: torch.device,
) -> torch.Tensor:
    """Boolean `[T, T]` mask (`True` = allowed) for causal Dynamic Chunk Attention with bounded left context."""
    chunk_ids = torch.div(torch.arange(seq_len, device=device), chunk_size, rounding_mode="floor")
    allowed = chunk_ids.unsqueeze(0) <= chunk_ids.unsqueeze(1)
    if left_chunks is not None:
        allowed = allowed & (chunk_ids.unsqueeze(0) >= chunk_ids.unsqueeze(1) - left_chunks)
    return allowed


def _emformer_attention_mask(
    t_len: int,
    chunk_size: int,
    left_chunks: int | None,
    right_context: int,
    device: torch.device,
) -> torch.Tensor:
    """Exact Emformer `[T + K*R, T + K*R]` mask with ZERO multi-hop future leakage across layers.

    Queries in chunk `c` (both core and right-context) attend to core keys in `[c - left_chunks .. c]`
    and ONLY to chunk `c`'s own cloned right-context keys (never to chunk `c+1`'s core or other chunks' right keys).
    """
    n_chunks = (t_len + chunk_size - 1) // chunk_size
    core_cid = torch.div(torch.arange(t_len, device=device), chunk_size, rounding_mode="floor")
    r_cid = torch.arange(n_chunks, device=device).repeat_interleave(right_context)
    cid = torch.cat([core_cid, r_cid], dim=0)  # [T_all]
    is_key_right = torch.cat(
        [
            torch.zeros(t_len, dtype=torch.bool, device=device),
            torch.ones(n_chunks * right_context, dtype=torch.bool, device=device),
        ],
        dim=0,
    )
    core_allowed = cid.unsqueeze(0) <= cid.unsqueeze(1)
    if left_chunks is not None:
        core_allowed = core_allowed & (cid.unsqueeze(0) >= cid.unsqueeze(1) - left_chunks)
    same_chunk = cid.unsqueeze(0) == cid.unsqueeze(1)
    return torch.where(is_key_right.unsqueeze(0), same_chunk, core_allowed)


def _clone_right_context(
    x: torch.Tensor,
    valid_mask: torch.Tensor,
    chunk_size: int,
    right_context: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extracts `[B, K, R, D]` lookahead frames and `[B, K, R]` validity mask for `K = ceil(T / C)` chunks."""
    t_len = x.shape[1]
    n_chunks = (t_len + chunk_size - 1) // chunk_size
    starts = (torch.arange(1, n_chunks + 1, device=x.device) * chunk_size).unsqueeze(1)
    offs = torch.arange(right_context, device=x.device).unsqueeze(0)
    idx = starts + offs  # [K, R]
    in_bounds = idx < t_len
    idx_clamped = idx.clamp(max=max(t_len - 1, 0))
    x_r = x[:, idx_clamped, :] * in_bounds[None, :, :, None]
    r_valid = valid_mask[:, idx_clamped] & in_bounds[None, :, :]
    return x_r, r_valid


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D]
    x1, x2 = x[..., ::2], x[..., 1::2]
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return torch.stack((y1, y2), dim=-1).flatten(-2)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, ff_mult: int, dropout: float):
        super().__init__()
        hidden = d_model * ff_mult
        self.norm = nn.LayerNorm(d_model)
        self.w1 = nn.Linear(d_model, hidden)
        self.w2 = nn.Linear(hidden, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w2(self.drop(F.silu(self.w1(self.norm(x))))))


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        if d_model % n_heads != 0 or (d_model // n_heads) % 2 != 0:
            raise ValueError(f"d_model={d_model} must divide into even head_dim for n_heads={n_heads}")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.out_drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # x: [B, T, D], valid_mask: [B, T] bool (True = real frame, False = padding)
        bsz, t_len, d_model = x.shape
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=-1)
        q = q.view(bsz, t_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, t_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, t_len, self.n_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        allowed = valid_mask[:, None, None, :].expand(bsz, 1, t_len, t_len)
        if attn_mask is not None:
            allowed = allowed & attn_mask[None, None, :, :]
        # Guard padded query rows (which can have all keys masked when left_chunks is bounded) against NaN softmax
        t_idx = torch.arange(t_len, device=x.device)
        eye = (t_idx.unsqueeze(1) == t_idx.unsqueeze(0))[None, None, :, :]
        allowed = allowed | ((~valid_mask[:, None, :, None]) & eye)

        if torch.onnx.is_in_onnx_export():
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            scores = scores.masked_fill(~allowed, -1e9)
            attn = self.attn_drop(F.softmax(scores, dim=-1))
            ctx = torch.matmul(attn, v)
        else:
            ctx = F.scaled_dot_product_attention(
                q, k, v, attn_mask=allowed, dropout_p=self.attn_drop.p if self.training else 0.0
            )
        ctx = ctx.transpose(1, 2).reshape(bsz, t_len, d_model)
        return self.out_drop(self.out(ctx)) * valid_mask.unsqueeze(-1)

    def forward_chunk(
        self,
        x: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        cache_len: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        core_len: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """O(1) streaming attention with fixed-size right-aligned KV cache (`[B, H, M, head_dim]`).

        When `core_len` is set (Emformer lookahead `x.shape[1] = core_len + R`), attends across
        `[k_cache, k_core, k_r]` but commits ONLY `k_core, v_core` into `(new_k, new_v)`.
        """
        bsz, t_len, d_model = x.shape
        c_len = t_len if core_len is None else core_len
        m_cap = k_cache.shape[2]
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=-1)
        q = q.view(bsz, t_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, t_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, t_len, self.n_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        k_all = torch.cat([k_cache, k], dim=2)  # [B, H, M + T, head_dim]
        v_all = torch.cat([v_cache, v], dim=2)

        scores = torch.matmul(q, k_all.transpose(-2, -1)) * self.scale  # [B, H, T, M + T]
        if m_cap > 0:
            key_pos = torch.arange(m_cap + t_len, device=x.device, dtype=torch.long)
            valid_cached = cache_len.reshape(()).clamp(min=0, max=m_cap)
            disallow = (key_pos < (m_cap - valid_cached))[None, None, None, :]
            scores = scores.masked_fill(disallow, -1e9)
        attn = self.attn_drop(F.softmax(scores, dim=-1))
        ctx = torch.matmul(attn, v_all).transpose(1, 2).reshape(bsz, t_len, d_model)

        if m_cap > 0:
            new_k = torch.cat([k_cache, k[:, :, :c_len, :]], dim=2)[:, :, -m_cap:, :]
            new_v = torch.cat([v_cache, v[:, :, :c_len, :]], dim=2)[:, :, -m_cap:, :]
        else:
            new_k, new_v = k_cache, v_cache
        return self.out_drop(self.out(ctx)), new_k, new_v


class ConvModule(nn.Module):
    """Conformer local acoustic block: LayerNorm -> Linear -> GLU -> DepthwiseConv1d -> LayerNorm -> SiLU -> Linear."""

    def __init__(self, d_model: int, kernel_size: int, dropout: float, causal: bool = False):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("conv_kernel must be odd for symmetric padding")
        self.kernel_size = kernel_size
        self.causal = causal
        self.norm = nn.LayerNorm(d_model)
        self.pw1 = nn.Linear(d_model, 2 * d_model)
        self.dw = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=0 if causal else kernel_size // 2,
            groups=d_model,
        )
        # Per-frame LayerNorm (instead of BatchNorm/GroupNorm over T) guarantees strict padding invariance
        self.conv_norm = nn.LayerNorm(d_model)
        self.pw2 = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        h = F.glu(self.pw1(self.norm(x)), dim=-1)
        h = h * valid_mask.unsqueeze(-1)  # zero padded frames before depthwise conv
        h_t = h.transpose(1, 2)
        if self.causal:
            h_t = F.pad(h_t, (self.kernel_size - 1, 0))
        h = self.dw(h_t).transpose(1, 2)
        h = F.silu(self.conv_norm(h))
        return self.drop(self.pw2(h))

    def forward_emformer(
        self,
        x_core: torch.Tensor,
        x_r: torch.Tensor,
        valid_core: torch.Tensor,
        valid_r: torch.Tensor,
        chunk_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Vectorized causal ConvModule on both core `[B, T, D]` and Emformer right-context `[B, K, R, D]`."""
        if not self.causal:
            raise RuntimeError("Emformer right-context requires Config(causal_conv=True).")
        bsz, t_len, d_model = x_core.shape
        _, n_chunks, r_len, _ = x_r.shape
        k_pad = self.kernel_size - 1

        h_core = F.glu(self.pw1(self.norm(x_core)), dim=-1) * valid_core.unsqueeze(-1)
        h_r = F.glu(self.pw1(self.norm(x_r)), dim=-1) * valid_r.unsqueeze(-1)

        # Core causal conv
        h_core_pad = F.pad(h_core.transpose(1, 2), (k_pad, 0))
        y_core = self.dw(h_core_pad).transpose(1, 2)
        out_core = self.drop(self.pw2(F.silu(self.conv_norm(y_core))))

        # Right-context causal conv: chunk c's R frames read the k_pad core frames ending at (c+1)*C - 1
        pad_right = max(0, n_chunks * chunk_size - t_len)
        h_full_pad = F.pad(h_core_pad, (0, pad_right)) if pad_right > 0 else h_core_pad
        win_starts = (torch.arange(1, n_chunks + 1, device=x_core.device) * chunk_size).unsqueeze(1)
        win_idx = win_starts + torch.arange(k_pad, device=x_core.device).unsqueeze(0)  # [K, k_pad]
        left_ctx = h_full_pad[:, :, win_idx].permute(0, 2, 1, 3)  # [B, K, D, k_pad]
        h_r_cat = torch.cat([left_ctx, h_r.permute(0, 1, 3, 2)], dim=3)  # [B, K, D, k_pad + R]
        y_r = F.conv1d(
            h_r_cat.reshape(bsz * n_chunks, d_model, k_pad + r_len),
            self.dw.weight,
            self.dw.bias,
            groups=self.dw.groups,
        )
        y_r = y_r.transpose(1, 2).reshape(bsz, n_chunks, r_len, d_model)
        out_r = self.drop(self.pw2(F.silu(self.conv_norm(y_r))))
        return out_core, out_r

    def forward_chunk(
        self,
        x: torch.Tensor,
        conv_cache: torch.Tensor,
        core_len: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact causal streaming ConvModule using a `[B, D, kernel_size - 1]` left cache."""
        if not self.causal:
            raise RuntimeError("forward_chunk requires Config(causal_conv=True).")
        c_len = x.shape[1] if core_len is None else core_len
        k_pad = self.kernel_size - 1
        h_t = F.glu(self.pw1(self.norm(x)), dim=-1).transpose(1, 2)
        h_cat = torch.cat([conv_cache, h_t], dim=2)
        y = F.conv1d(h_cat, self.dw.weight, self.dw.bias, groups=self.dw.groups).transpose(1, 2)
        y = F.silu(self.conv_norm(y))
        # Commit ONLY up to the end of `core_len` (discarding any lookahead frames from cache)
        new_cache = h_cat[:, :, c_len : c_len + k_pad]
        return self.drop(self.pw2(y)), new_cache


class ConformerBlock(nn.Module):
    """Pre-Norm Macaron Conformer block: 0.5*FFN -> MHSA(RoPE) -> ConvModule -> 0.5*FFN.

    Every sublayer applies its own Pre-LayerNorm; omitting per-block post-norm preserves an
    unattenuated residual highway from the final CTC head all the way to the acoustic frontend.
    """

    def __init__(self, c: Config):
        super().__init__()
        self.ff1 = FeedForward(c.d_model, c.ff_mult, c.dropout)
        self.attn = MultiHeadAttention(c.d_model, c.n_heads, c.dropout)
        self.conv = ConvModule(c.d_model, c.conv_kernel, c.dropout, causal=c.causal_conv)
        self.ff2 = FeedForward(c.d_model, c.ff_mult, c.dropout)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + 0.5 * self.ff1(x)
        x = x + self.attn(x, valid_mask, cos, sin, attn_mask=attn_mask)
        x = x + self.conv(x, valid_mask)
        x = x + 0.5 * self.ff2(x)
        return x

    def forward_emformer(
        self,
        x_core: torch.Tensor,
        x_r: torch.Tensor,
        valid_core: torch.Tensor,
        valid_r: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor,
        chunk_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact Emformer forward on `(x_core [B, T, D], x_r [B, K, R, D])` with zero multi-hop leakage."""
        bsz, t_core, d_model = x_core.shape
        _, n_chunks, r_len, _ = x_r.shape
        x_core = x_core + 0.5 * self.ff1(x_core)
        x_r = x_r + 0.5 * self.ff1(x_r)

        x_all = torch.cat([x_core, x_r.reshape(bsz, n_chunks * r_len, d_model)], dim=1)
        valid_all = torch.cat([valid_core, valid_r.reshape(bsz, n_chunks * r_len)], dim=1)
        attn_all = self.attn(x_all, valid_all, cos, sin, attn_mask=attn_mask)
        x_core = x_core + attn_all[:, :t_core, :]
        x_r = x_r + attn_all[:, t_core:, :].reshape(bsz, n_chunks, r_len, d_model)

        conv_core, conv_r = self.conv.forward_emformer(x_core, x_r, valid_core, valid_r, chunk_size)
        x_core = x_core + conv_core
        x_r = x_r + conv_r

        x_core = x_core + 0.5 * self.ff2(x_core)
        x_r = x_r + 0.5 * self.ff2(x_r)
        return x_core, x_r

    def forward_chunk(
        self,
        x: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        conv_cache: torch.Tensor,
        cache_len: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        core_len: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = x + 0.5 * self.ff1(x)
        attn_out, new_k, new_v = self.attn.forward_chunk(
            x, k_cache, v_cache, cache_len, cos, sin, core_len=core_len
        )
        x = x + attn_out
        conv_out, new_conv = self.conv.forward_chunk(x, conv_cache, core_len=core_len)
        x = x + conv_out
        x = x + 0.5 * self.ff2(x)
        return x, new_k, new_v, new_conv


class AriaSTT(nn.Module):
    """FastConformer + Self-Conditioned InterCTC model for Italian speech recognition."""

    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.subsampling = DepthwiseSubsampling(c.n_mels, c.d_model, stages=2 if c.dual_speed else 3)
        self.blocks = nn.ModuleList([ConformerBlock(c) for _ in range(c.n_layers)])
        self.final_norm = nn.LayerNorm(c.d_model)
        self.ctc_head = nn.Linear(c.d_model, c.vocab_size + 1)

        # Self-Conditioned InterCTC projections (optional 2-stage phoneme head on first InterCTC layer)
        self.inter_layers = tuple(l for l in c.interctc_layers if 1 <= l < c.n_layers)
        if c.phoneme_vocab_size > 0 and self.inter_layers:
            k = 1 if c.dual_speed else max(1, int(c.phoneme_upsample))
            self.phoneme_layer = self.inter_layers[0]
            self.phoneme_head = nn.Linear(c.d_model, k * (c.phoneme_vocab_size + 1))
            self.phoneme_back = nn.Linear(k * (c.phoneme_vocab_size + 1), c.d_model)
        else:
            self.phoneme_layer = -1
            self.phoneme_head = None
            self.phoneme_back = None

        if c.dual_speed:
            self.downsample_layer = (
                self.phoneme_layer
                if self.phoneme_layer > 0
                else (self.inter_layers[0] if self.inter_layers else max(1, c.n_layers // 3))
            )
            self.mid_downsample: TemporalDownsample | None = TemporalDownsample(c.d_model)
        else:
            self.downsample_layer = -1
            self.mid_downsample = None

        has_token_inter = any(l != self.phoneme_layer for l in self.inter_layers)
        self.inter_back = nn.Linear(c.vocab_size + 1, c.d_model) if has_token_inter else None

        if c.transducer:
            self.predictor: StatelessPredictor | None = StatelessPredictor(
                vocab_size=c.vocab_size,
                pred_dim=c.transducer_pred_dim,
                context_size=c.transducer_context_size,
                dropout=c.dropout,
            )
            self.joiner: TransducerJoiner | None = TransducerJoiner(
                d_model=c.d_model,
                pred_dim=c.transducer_pred_dim,
                joiner_dim=c.transducer_joiner_dim,
                vocab_size=c.vocab_size,
                dropout=c.dropout,
            )
        else:
            self.predictor = None
            self.joiner = None

    def forward(
        self,
        mel: torch.Tensor,
        mel_lengths: torch.Tensor | None = None,
        chunk_size: int | None = None,
        left_chunks: int | None = None,
        right_context: int = 0,
    ) -> dict[str, object]:
        """mel: [B, T_mel, n_mels] -> dict with `logits` [B, T_out, V+1], `lengths`, `inter_logits`, `inter_lengths`, `hidden`.

        When `chunk_size` (in 80 ms frames, e.g. 6 = 480 ms) is set, applies causal Dynamic Chunk Attention
        bounded to `left_chunks` past chunks (synchronized at `2 * chunk_size` for 40 ms Dual-Speed layers).
        When `right_context > 0` (Emformer right-context cloning, e.g. `R=2` = 160 ms), clones per-chunk
        lookahead frames into an isolated stream so every frame gets exact `R`-frame lookahead with ZERO
        multi-hop future leakage across layers.
        """
        if mel_lengths is None:
            mel_lengths = torch.full((mel.shape[0],), mel.shape[1], device=mel.device, dtype=torch.long)
        if right_context < 0:
            raise ValueError(f"right_context must be >= 0, got {right_context}")
        use_emformer = chunk_size is not None and right_context > 0
        if use_emformer and not self.c.causal_conv:
            raise ValueError("Emformer right_context > 0 requires Config(causal_conv=True).")

        x, cur_lengths = self.subsampling(mel, mel_lengths)
        _bsz, t_cur, _ = x.shape
        head_dim = self.c.d_model // self.c.n_heads
        valid_mask = torch.arange(t_cur, device=x.device).unsqueeze(0) < cur_lengths.unsqueeze(1)
        stage_chunk = (2 * chunk_size if self.c.dual_speed else chunk_size) if chunk_size is not None else None
        stage_right = (2 * right_context if self.c.dual_speed else right_context) if use_emformer else 0

        x_r: torch.Tensor | None = None
        r_valid: torch.Tensor | None = None
        if use_emformer and stage_chunk is not None:
            x_r, r_valid = _clone_right_context(x, valid_mask, stage_chunk, stage_right)
            cos, sin = _emformer_rope_cos_sin(t_cur, stage_chunk, stage_right, head_dim, x.device, x.dtype)
            attn_mask: torch.Tensor | None = _emformer_attention_mask(
                t_cur, stage_chunk, left_chunks, stage_right, x.device
            )
        else:
            cos, sin = _rope_cos_sin(t_cur, head_dim, x.device, x.dtype)
            attn_mask = (
                _chunk_attention_mask(t_cur, stage_chunk, left_chunks, x.device)
                if stage_chunk is not None
                else None
            )

        inter_logits: list[tuple[int, torch.Tensor, bool]] = []
        inter_lengths: list[torch.Tensor] = []
        for idx, block in enumerate(self.blocks, start=1):
            if x_r is not None and r_valid is not None and attn_mask is not None and stage_chunk is not None:
                x, x_r = block.forward_emformer(x, x_r, valid_mask, r_valid, cos, sin, attn_mask, stage_chunk)
            else:
                x = block(x, valid_mask, cos, sin, attn_mask=attn_mask)

            if idx in self.inter_layers:
                h_norm = self.final_norm(x)
                if idx == self.phoneme_layer and self.phoneme_head is not None and self.phoneme_back is not None:
                    k = 1 if self.c.dual_speed else max(1, int(self.c.phoneme_upsample))
                    p_logits = self.phoneme_head(h_norm).reshape(_bsz, t_cur * k, self.c.phoneme_vocab_size + 1)
                    inter_logits.append((idx, p_logits, True))
                    inter_lengths.append(cur_lengths * k)
                    x = x + self.phoneme_back(F.softmax(p_logits, dim=-1).reshape(_bsz, t_cur, -1))
                    if x_r is not None:
                        hr_norm = self.final_norm(x_r)
                        pr_logits = self.phoneme_head(hr_norm).reshape(
                            _bsz, x_r.shape[1], x_r.shape[2] * k, self.c.phoneme_vocab_size + 1
                        )
                        x_r = x_r + self.phoneme_back(
                            F.softmax(pr_logits, dim=-1).reshape(_bsz, x_r.shape[1], x_r.shape[2], -1)
                        )
                elif self.inter_back is not None:
                    i_logits = self.ctc_head(h_norm)
                    inter_logits.append((idx, i_logits, False))
                    inter_lengths.append(cur_lengths)
                    x = x + self.inter_back(F.softmax(i_logits, dim=-1))
                    if x_r is not None:
                        ir_logits = self.ctc_head(self.final_norm(x_r))
                        x_r = x_r + self.inter_back(F.softmax(ir_logits, dim=-1))

            if idx == self.downsample_layer and self.mid_downsample is not None:
                if x_r is not None and r_valid is not None and stage_chunk is not None:
                    x, x_r, cur_lengths = self.mid_downsample.forward_emformer(x, x_r, cur_lengths, stage_chunk)
                    r_valid = r_valid[:, :, ::2]
                else:
                    x, cur_lengths = self.mid_downsample(x, cur_lengths)
                t_cur = x.shape[1]
                valid_mask = torch.arange(t_cur, device=x.device).unsqueeze(0) < cur_lengths.unsqueeze(1)
                stage_chunk = chunk_size
                stage_right = right_context if use_emformer else 0
                if x_r is not None and stage_chunk is not None:
                    cos, sin = _emformer_rope_cos_sin(t_cur, stage_chunk, stage_right, head_dim, x.device, x.dtype)
                    attn_mask = _emformer_attention_mask(
                        t_cur, stage_chunk, left_chunks, stage_right, x.device
                    )
                else:
                    cos, sin = _rope_cos_sin(t_cur, head_dim, x.device, x.dtype)
                    attn_mask = (
                        _chunk_attention_mask(t_cur, chunk_size, left_chunks, x.device)
                        if chunk_size is not None
                        else None
                    )

        x = self.final_norm(x)
        logits = self.ctc_head(x)
        return {
            "logits": logits,
            "lengths": cur_lengths,
            "inter_logits": inter_logits,
            "inter_lengths": inter_lengths,
            "hidden": x,
        }

    def init_stream_cache(
        self,
        batch_size: int = 1,
        chunk_size: int = 8,
        left_chunks: int = 4,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> dict[str, torch.Tensor]:
        """Allocates fixed-shape O(1) streaming caches for `forward_chunk` (PyTorch & ONNX compatible)."""
        if not self.c.causal_conv:
            raise RuntimeError("Streaming requires Config(causal_conv=True).")
        head_dim = self.c.d_model // self.c.n_heads
        f1 = (self.c.n_mels + 1) // 2
        f2 = (f1 + 1) // 2
        cache: dict[str, torch.Tensor] = {
            "sub1": torch.zeros(batch_size, 1, 1, self.c.n_mels, device=device, dtype=dtype),
            "sub2": torch.zeros(batch_size, self.c.d_model, 1, f1, device=device, dtype=dtype),
            "conv": torch.zeros(
                self.c.n_layers, batch_size, self.c.d_model, self.c.conv_kernel - 1, device=device, dtype=dtype
            ),
            "offset": torch.zeros(1, device=device, dtype=torch.long),
        }
        if self.c.dual_speed:
            n_fast = self.downsample_layer
            n_slow = self.c.n_layers - n_fast
            cache["down"] = torch.zeros(batch_size, self.c.d_model, 1, device=device, dtype=dtype)
            cache["k_fast"] = torch.zeros(
                n_fast, batch_size, self.c.n_heads, left_chunks * 2 * chunk_size, head_dim, device=device, dtype=dtype
            )
            cache["v_fast"] = torch.zeros_like(cache["k_fast"])
            cache["k_slow"] = torch.zeros(
                n_slow, batch_size, self.c.n_heads, left_chunks * chunk_size, head_dim, device=device, dtype=dtype
            )
            cache["v_slow"] = torch.zeros_like(cache["k_slow"])
        else:
            cache["sub3"] = torch.zeros(batch_size, self.c.d_model, 1, f2, device=device, dtype=dtype)
            cache["k_slow"] = torch.zeros(
                self.c.n_layers,
                batch_size,
                self.c.n_heads,
                left_chunks * chunk_size,
                head_dim,
                device=device,
                dtype=dtype,
            )
            cache["v_slow"] = torch.zeros_like(cache["k_slow"])
        return cache

    def forward_chunk(
        self,
        mel_chunk: torch.Tensor,
        cache: dict[str, torch.Tensor],
        right_context: int = 0,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Incremental O(1) streaming forward pass on one Mel chunk `[B, 8*(C + R), n_mels]`.

        Produces bit-for-bit identical logits (within fp32 tolerance < 1e-4) to full-utterance
        `forward(mel, chunk_size=C, left_chunks=M, right_context=R)` for any chunk-aligned sequence.
        When `right_context > 0`, reads `C + R` frames but emits logits and commits cache ONLY for
        the first `C` core frames (zero multi-hop leakage, constant O(1) cache size).
        """
        if not self.c.causal_conv:
            raise RuntimeError("forward_chunk requires Config(causal_conv=True).")
        bsz = mel_chunk.shape[0]
        total_slow = mel_chunk.shape[1] // 8
        core_slow = total_slow - right_context
        if core_slow <= 0:
            raise ValueError(f"mel_chunk length {mel_chunk.shape[1]} too short for right_context={right_context}")
        core_mel = 8 * core_slow
        head_dim = self.c.d_model // self.c.n_heads
        offset = cache["offset"]  # [1] 80 ms frames processed so far

        x, new_sub1, new_sub2, new_sub3 = self.subsampling.forward_chunk(
            mel_chunk, cache["sub1"], cache["sub2"], cache.get("sub3"), core_mel=core_mel
        )
        t_cur = x.shape[1]
        cur_core = 2 * core_slow if self.c.dual_speed else core_slow
        cur_offset = offset * 2 if self.c.dual_speed else offset
        cos, sin = _rope_cos_sin(t_cur, head_dim, x.device, x.dtype, offset=cur_offset)

        new_k_fast: list[torch.Tensor] = []
        new_v_fast: list[torch.Tensor] = []
        new_k_slow: list[torch.Tensor] = []
        new_v_slow: list[torch.Tensor] = []
        new_convs: list[torch.Tensor] = []
        new_down: torch.Tensor | None = None

        fast_idx = 0
        slow_idx = 0
        in_fast_stage = self.c.dual_speed

        for idx, block in enumerate(self.blocks, start=1):
            conv_c = cache["conv"][idx - 1]
            if in_fast_stage:
                k_c = cache["k_fast"][fast_idx]
                v_c = cache["v_fast"][fast_idx]
                x, nk, nv, nc = block.forward_chunk(x, k_c, v_c, conv_c, cur_offset, cos, sin, core_len=cur_core)
                new_k_fast.append(nk)
                new_v_fast.append(nv)
                fast_idx += 1
            else:
                k_c = cache["k_slow"][slow_idx]
                v_c = cache["v_slow"][slow_idx]
                x, nk, nv, nc = block.forward_chunk(x, k_c, v_c, conv_c, cur_offset, cos, sin, core_len=cur_core)
                new_k_slow.append(nk)
                new_v_slow.append(nv)
                slow_idx += 1
            new_convs.append(nc)

            if idx in self.inter_layers:
                h_norm = self.final_norm(x)
                if idx == self.phoneme_layer and self.phoneme_head is not None and self.phoneme_back is not None:
                    k_up = 1 if self.c.dual_speed else max(1, int(self.c.phoneme_upsample))
                    p_logits = self.phoneme_head(h_norm).reshape(bsz, t_cur * k_up, self.c.phoneme_vocab_size + 1)
                    x = x + self.phoneme_back(F.softmax(p_logits, dim=-1).reshape(bsz, t_cur, -1))
                elif self.inter_back is not None:
                    i_logits = self.ctc_head(h_norm)
                    x = x + self.inter_back(F.softmax(i_logits, dim=-1))

            if idx == self.downsample_layer and self.mid_downsample is not None:
                x, new_down = self.mid_downsample.forward_chunk(x, cache["down"], core_len=cur_core)
                t_cur = x.shape[1]
                cur_core = core_slow
                cur_offset = offset
                in_fast_stage = False
                cos, sin = _rope_cos_sin(t_cur, head_dim, x.device, x.dtype, offset=cur_offset)

        x_core = self.final_norm(x[:, :core_slow, :])
        logits = self.ctc_head(x_core)

        new_cache: dict[str, torch.Tensor] = {
            "sub1": new_sub1,
            "sub2": new_sub2,
            "conv": torch.stack(new_convs, dim=0),
            "offset": offset + core_slow,
        }
        if self.c.dual_speed:
            assert new_down is not None
            new_cache["down"] = new_down
            new_cache["k_fast"] = torch.stack(new_k_fast, dim=0)
            new_cache["v_fast"] = torch.stack(new_v_fast, dim=0)
            new_cache["k_slow"] = torch.stack(new_k_slow, dim=0)
            new_cache["v_slow"] = torch.stack(new_v_slow, dim=0)
        else:
            assert new_sub3 is not None
            new_cache["sub3"] = new_sub3
            new_cache["k_slow"] = torch.stack(new_k_slow, dim=0)
            new_cache["v_slow"] = torch.stack(new_v_slow, dim=0)
        return logits, new_cache

    @staticmethod
    def _ctc_with_silence(
        logits: torch.Tensor,
        out_lengths: torch.Tensor,
        targets: torch.Tensor,
        target_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Numerically exact CTC loss supporting empty-target silence clips (`target_len == 0`).

        For speech clips (`target_len > 0`) uses standard `CTCLoss`. For pure silence/noise clips
        (`target_len == 0`), the exact CTC negative log-likelihood is `-mean(log P(blank | frame))`
        over valid frames, avoiding backend-specific `CTCLoss` edge cases with zero-length targets.
        """
        logp = F.log_softmax(logits.float(), dim=-1)  # [B, T, C]
        bsz = logits.shape[0]
        speech_mask = target_lengths > 0
        total_loss = logits.new_zeros((), dtype=torch.float32)

        if speech_mask.any():
            s_logp = logp[speech_mask].transpose(0, 1)  # [T, B_s, C]
            s_out_lens = out_lengths[speech_mask]
            s_tgt_lens = target_lengths[speech_mask]
            # Per-item length-normalized CTC loss keeps speech and silence scales balanced
            per_item = nn.CTCLoss(blank=BLANK_ID, reduction="none", zero_infinity=True)(
                s_logp, targets, s_out_lens, s_tgt_lens
            ) / s_tgt_lens.clamp_min(1).float()
            total_loss = total_loss + per_item.sum()

        if (~speech_mask).any():
            sil_indices = torch.where(~speech_mask)[0]
            for b in sil_indices:
                t_len = int(out_lengths[b].item())
                total_loss = total_loss + (-logp[b, :t_len, BLANK_ID].mean())

        return total_loss / max(bsz, 1)

    def _loss_from_out(
        self,
        out: dict[str, object],
        targets: torch.Tensor,
        target_lengths: torch.Tensor,
        phoneme_targets: torch.Tensor | None = None,
        phoneme_lengths: torch.Tensor | None = None,
        inter_weight: float = 0.3,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits: torch.Tensor = out["logits"]  # type: ignore[assignment]
        out_lengths: torch.Tensor = out["lengths"]  # type: ignore[assignment]
        inter_logits: list[tuple[int, torch.Tensor, bool]] = out["inter_logits"]  # type: ignore[assignment]
        inter_lengths: list[torch.Tensor] = out["inter_lengths"]  # type: ignore[assignment]

        main_loss = self._ctc_with_silence(logits, out_lengths, targets, target_lengths)

        aux_losses: list[torch.Tensor] = []
        for (_, i_logits, is_phoneme), i_lens in zip(inter_logits, inter_lengths):
            if is_phoneme:
                if phoneme_targets is not None and phoneme_lengths is not None:
                    aux_losses.append(self._ctc_with_silence(i_logits, i_lens, phoneme_targets, phoneme_lengths))
            else:
                aux_losses.append(self._ctc_with_silence(i_logits, i_lens, targets, target_lengths))

        if aux_losses and inter_weight > 0.0:
            aux_mean = torch.stack(aux_losses).mean()
            total = (1.0 - inter_weight) * main_loss + inter_weight * aux_mean
        else:
            aux_mean = main_loss.new_zeros(())
            total = main_loss
        return total, main_loss, aux_mean

    def compute_loss(
        self,
        mel: torch.Tensor,
        mel_lengths: torch.Tensor,
        targets: torch.Tensor,
        target_lengths: torch.Tensor,
        phoneme_targets: torch.Tensor | None = None,
        phoneme_lengths: torch.Tensor | None = None,
        inter_weight: float = 0.3,
        ctc_weight: float = 0.3,
        chunk_size: int | None = None,
        left_chunks: int | None = None,
        right_context: int = 0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Computes main CTC loss (+ InterCTC), or Hybrid Stateless Transducer + CTC/InterCTC when enabled."""
        out = self.forward(
            mel, mel_lengths, chunk_size=chunk_size, left_chunks=left_chunks, right_context=right_context
        )
        ctc_total, main_loss, aux_mean = self._loss_from_out(
            out, targets, target_lengths, phoneme_targets, phoneme_lengths, inter_weight
        )
        if self.predictor is not None and self.joiner is not None:
            hidden: torch.Tensor = out["hidden"]  # type: ignore[assignment]
            out_lengths: torch.Tensor = out["lengths"]  # type: ignore[assignment]
            rnnt_loss = compute_rnnt_with_silence(
                self.predictor, self.joiner, hidden, out_lengths, targets, target_lengths
            )
            total = (1.0 - ctc_weight) * rnnt_loss + ctc_weight * ctc_total
            rnnt_val = float(rnnt_loss.item())
        else:
            total = ctc_total
            rnnt_val = 0.0
        metrics = {
            "loss": float(total.item()),
            "rnnt": rnnt_val,
            "ctc": float(main_loss.item()),
            "inter_ctc": float(aux_mean.item()),
            "cr_ctc": 0.0,
        }
        return total, metrics

    def compute_cr_ctc_loss(
        self,
        mel_a: torch.Tensor,
        mel_b: torch.Tensor,
        mel_lengths: torch.Tensor,
        targets: torch.Tensor,
        target_lengths: torch.Tensor,
        phoneme_targets: torch.Tensor | None = None,
        phoneme_lengths: torch.Tensor | None = None,
        inter_weight: float = 0.3,
        cr_weight: float = 0.2,
        ctc_weight: float = 0.3,
        chunk_size: int | None = None,
        left_chunks: int | None = None,
        right_context: int = 0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Consistency-Regularized CTC (Yao et al., ICLR 2025) over two SpecAugment views.

        Runs a single fused [2B, T, n_mels] forward pass, averages CTC+InterCTC (and RNN-T when
        `transducer=True`) across both views, and adds symmetric stop-gradient KL divergence on
        valid frames of the final CTC logits.
        """
        bsz = mel_a.shape[0]
        mel_cat = torch.cat([mel_a, mel_b], dim=0)
        mel_lens_cat = torch.cat([mel_lengths, mel_lengths], dim=0)
        targets_cat = torch.cat([targets, targets], dim=0)
        target_lens_cat = torch.cat([target_lengths, target_lengths], dim=0)
        ph_tgts_cat = torch.cat([phoneme_targets, phoneme_targets], dim=0) if phoneme_targets is not None else None
        ph_lens_cat = torch.cat([phoneme_lengths, phoneme_lengths], dim=0) if phoneme_lengths is not None else None

        out = self.forward(
            mel_cat, mel_lens_cat, chunk_size=chunk_size, left_chunks=left_chunks, right_context=right_context
        )
        ctc_total, main_loss, aux_mean = self._loss_from_out(
            out, targets_cat, target_lens_cat, ph_tgts_cat, ph_lens_cat, inter_weight
        )

        logits: torch.Tensor = out["logits"]  # type: ignore[assignment]
        out_lengths: torch.Tensor = out["lengths"]  # type: ignore[assignment]
        logits_a, logits_b = logits[:bsz], logits[bsz:]
        lens = out_lengths[:bsz]

        logp_a = F.log_softmax(logits_a.float(), dim=-1)
        logp_b = F.log_softmax(logits_b.float(), dim=-1)
        p_a = logp_a.detach().exp()
        p_b = logp_b.detach().exp()
        kl_ab = (p_b * (logp_b.detach() - logp_a)).sum(dim=-1)
        kl_ba = (p_a * (logp_a.detach() - logp_b)).sum(dim=-1)

        valid = torch.arange(logits_a.shape[1], device=logits.device).unsqueeze(0) < lens.unsqueeze(1)
        cr_per_item = (0.5 * (kl_ab + kl_ba) * valid).sum(dim=1) / lens.clamp_min(1).float()
        cr_loss = cr_per_item.mean()

        if self.predictor is not None and self.joiner is not None:
            hidden: torch.Tensor = out["hidden"]  # type: ignore[assignment]
            # Evaluate views A & B separately to halve peak 4D joiner memory
            rnnt_a = compute_rnnt_with_silence(
                self.predictor, self.joiner, hidden[:bsz], lens, targets, target_lengths
            )
            rnnt_b = compute_rnnt_with_silence(
                self.predictor, self.joiner, hidden[bsz:], lens, targets, target_lengths
            )
            rnnt_loss = 0.5 * (rnnt_a + rnnt_b)
            total = (1.0 - ctc_weight) * rnnt_loss + ctc_weight * ctc_total + cr_weight * cr_loss
            rnnt_val = float(rnnt_loss.item())
        else:
            total = ctc_total + cr_weight * cr_loss
            rnnt_val = 0.0

        metrics = {
            "loss": float(total.item()),
            "rnnt": rnnt_val,
            "ctc": float(main_loss.item()),
            "inter_ctc": float(aux_mean.item()),
            "cr_ctc": float(cr_loss.item()),
        }
        return total, metrics

    @torch.inference_mode()
    def transcribe_greedy(
        self, mel: torch.Tensor, mel_lengths: torch.Tensor | None, tokenizer: Tokenizer
    ) -> list[str]:
        out = self.forward(mel, mel_lengths)
        logits: torch.Tensor = out["logits"]  # type: ignore[assignment]
        lengths: torch.Tensor = out["lengths"]  # type: ignore[assignment]
        pred_ids = logits.argmax(dim=-1)  # [B, T_out]
        return [tokenizer.ctc_collapse(pred_ids[b, : int(lengths[b].item())].tolist()) for b in range(pred_ids.shape[0])]

    @torch.inference_mode()
    def transcribe_transducer(
        self,
        mel: torch.Tensor,
        mel_lengths: torch.Tensor | None,
        tokenizer: Tokenizer,
        beam_size: int = 1,
        max_symbols_per_step: int = 5,
        blank_penalty: float = 0.0,
    ) -> list[str]:
        from aria_stt.decode import TransducerDecoder

        out = self.forward(mel, mel_lengths)
        hidden: torch.Tensor = out["hidden"]  # type: ignore[assignment]
        lengths: torch.Tensor = out["lengths"]  # type: ignore[assignment]
        dec = TransducerDecoder(
            tokenizer,
            beam_size=beam_size,
            max_symbols_per_step=max_symbols_per_step,
            blank_penalty=blank_penalty,
        )
        return dec.decode_hidden(self, hidden, lengths)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def save_model(model: AriaSTT, path: str | Path, dtype: torch.dtype | None = None) -> None:
    """Saves weights as .safetensors and architecture config as sibling .json."""
    from safetensors.torch import save_file

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    weights = {
        k: (v.detach().to(dtype=dtype) if dtype is not None and v.is_floating_point() else v.detach()).cpu().contiguous()
        for k, v in model.state_dict().items()
    }
    save_file(weights, str(path))
    path.with_suffix(".json").write_text(json.dumps(model.c.to_dict(), indent=1), encoding="utf-8")


def load_model(path: str | Path, map_location: str = "cpu") -> AriaSTT:
    """Loads weights (.safetensors) and sibling .json config."""
    from safetensors.torch import load_file

    path = Path(path)
    cfg = Config.from_dict(json.loads(path.with_suffix(".json").read_text(encoding="utf-8")))
    model = AriaSTT(cfg)
    model.load_state_dict(load_file(str(path), device=map_location))
    return model.eval()


def load_warm_start(
    model: AriaSTT,
    path: str | Path,
    conv_init: str = "causal_shift",
    map_location: str = "cpu",
) -> dict[str, int]:
    """Warm-starts `model` from an existing checkpoint (e.g. bidirectional v1 -> causal streaming v2).

    When migrating symmetric `ConvModule.dw` (`k=9, pad=4`) to causal (`left_pad=8`):
      - `causal_shift` (recommended): shifts learned past+present taps `w[:, :, :k//2+1]` into
        `w_new[:, :, k//2:]` and zeros the older causal taps `w_new[:, :, :k//2]`.
      - `raw`: copies weights verbatim without shifting.
      - `reset`: skips `ConvModule.dw` weights/biases, keeping fresh random initialization.
    """
    from safetensors.torch import load_file

    if conv_init not in ("causal_shift", "raw", "reset"):
        raise ValueError(f"conv_init must be 'causal_shift', 'raw', or 'reset', got {conv_init!r}")

    path = Path(path)
    src_cfg_path = path.with_suffix(".json")
    src_causal = (
        bool(json.loads(src_cfg_path.read_text(encoding="utf-8")).get("causal_conv", False))
        if src_cfg_path.exists()
        else False
    )
    migrating_to_causal = (not src_causal) and model.c.causal_conv

    src_sd = load_file(str(path), device=map_location)
    dst_sd = model.state_dict()
    loaded = shifted = skipped = 0

    with torch.no_grad():
        for name, dst_t in dst_sd.items():
            if name not in src_sd:
                skipped += 1
                continue
            src_t = src_sd[name]
            if tuple(src_t.shape) != tuple(dst_t.shape):
                skipped += 1
                continue

            is_conv_dw = name.endswith((".conv.dw.weight", ".conv.dw.bias"))
            if migrating_to_causal and is_conv_dw:
                if conv_init == "reset":
                    skipped += 1
                    continue
                if conv_init == "causal_shift" and name.endswith(".conv.dw.weight"):
                    k = src_t.shape[-1]
                    half = k // 2 + 1  # taps 0..k//2 cover t-(k//2)..t
                    new_w = torch.zeros_like(dst_t)
                    new_w[:, :, k - half :] = src_t[:, :, :half].to(dtype=dst_t.dtype, device=dst_t.device)
                    dst_t.copy_(new_w)
                    shifted += 1
                    loaded += 1
                    continue

            dst_t.copy_(src_t.to(dtype=dst_t.dtype, device=dst_t.device))
            loaded += 1

    return {"loaded": loaded, "shifted": shifted, "skipped": skipped}
