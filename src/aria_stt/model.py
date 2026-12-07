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


def _rope_cos_sin(seq_len: int, head_dim: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-real RoPE tables (ONNX-safe, no complex tensors)."""
    half = head_dim // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    angles = torch.outer(pos, inv_freq)  # [T, half]
    cos = angles.cos().to(dtype)[None, None, :, :]  # [1, 1, T, half]
    sin = angles.sin().to(dtype)[None, None, :, :]
    return cos, sin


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
        self, x: torch.Tensor, valid_mask: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        # x: [B, T, D], valid_mask: [B, T] bool (True = real frame, False = padding)
        bsz, t_len, d_model = x.shape
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=-1)
        q = q.view(bsz, t_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, t_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, t_len, self.n_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, H, T, T]
        key_pad = ~valid_mask[:, None, None, :]
        scores = scores.masked_fill(key_pad, -1e9)
        attn = self.attn_drop(F.softmax(scores, dim=-1))
        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, t_len, d_model)
        return self.out_drop(self.out(ctx))


class ConvModule(nn.Module):
    """Conformer local acoustic block: LayerNorm -> Linear -> GLU -> DepthwiseConv1d -> LayerNorm -> SiLU -> Linear."""

    def __init__(self, d_model: int, kernel_size: int, dropout: float):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("conv_kernel must be odd for symmetric padding")
        self.norm = nn.LayerNorm(d_model)
        self.pw1 = nn.Linear(d_model, 2 * d_model)
        self.dw = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, padding=kernel_size // 2, groups=d_model)
        # Per-frame LayerNorm (instead of BatchNorm/GroupNorm over T) guarantees strict padding invariance
        self.conv_norm = nn.LayerNorm(d_model)
        self.pw2 = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        h = F.glu(self.pw1(self.norm(x)), dim=-1)
        h = h * valid_mask.unsqueeze(-1)  # zero padded frames before depthwise conv
        h = self.dw(h.transpose(1, 2)).transpose(1, 2)
        h = F.silu(self.conv_norm(h))
        return self.drop(self.pw2(h))


class ConformerBlock(nn.Module):
    """Pre-Norm Macaron Conformer block: 0.5*FFN -> MHSA(RoPE) -> ConvModule -> 0.5*FFN.

    Every sublayer applies its own Pre-LayerNorm; omitting per-block post-norm preserves an
    unattenuated residual highway from the final CTC head all the way to the acoustic frontend.
    """

    def __init__(self, c: Config):
        super().__init__()
        self.ff1 = FeedForward(c.d_model, c.ff_mult, c.dropout)
        self.attn = MultiHeadAttention(c.d_model, c.n_heads, c.dropout)
        self.conv = ConvModule(c.d_model, c.conv_kernel, c.dropout)
        self.ff2 = FeedForward(c.d_model, c.ff_mult, c.dropout)

    def forward(
        self, x: torch.Tensor, valid_mask: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        x = x + 0.5 * self.ff1(x)
        x = x + self.attn(x, valid_mask, cos, sin)
        x = x + self.conv(x, valid_mask)
        x = x + 0.5 * self.ff2(x)
        return x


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
        self, mel: torch.Tensor, mel_lengths: torch.Tensor | None = None
    ) -> dict[str, object]:
        """mel: [B, T_mel, n_mels] -> dict with `logits` [B, T_out, V+1], `lengths`, `inter_logits`, `inter_lengths`, `hidden`."""
        if mel_lengths is None:
            mel_lengths = torch.full((mel.shape[0],), mel.shape[1], device=mel.device, dtype=torch.long)

        x, cur_lengths = self.subsampling(mel, mel_lengths)
        _bsz, t_cur, _ = x.shape
        valid_mask = torch.arange(t_cur, device=x.device).unsqueeze(0) < cur_lengths.unsqueeze(1)
        cos, sin = _rope_cos_sin(t_cur, self.c.d_model // self.c.n_heads, x.device, x.dtype)

        inter_logits: list[tuple[int, torch.Tensor, bool]] = []
        inter_lengths: list[torch.Tensor] = []
        for idx, block in enumerate(self.blocks, start=1):
            x = block(x, valid_mask, cos, sin)
            if idx in self.inter_layers:
                h_norm = self.final_norm(x)
                if idx == self.phoneme_layer and self.phoneme_head is not None and self.phoneme_back is not None:
                    k = 1 if self.c.dual_speed else max(1, int(self.c.phoneme_upsample))
                    p_logits = self.phoneme_head(h_norm).reshape(_bsz, t_cur * k, self.c.phoneme_vocab_size + 1)
                    inter_logits.append((idx, p_logits, True))
                    inter_lengths.append(cur_lengths * k)
                    x = x + self.phoneme_back(F.softmax(p_logits, dim=-1).reshape(_bsz, t_cur, -1))
                elif self.inter_back is not None:
                    i_logits = self.ctc_head(h_norm)
                    inter_logits.append((idx, i_logits, False))
                    inter_lengths.append(cur_lengths)
                    x = x + self.inter_back(F.softmax(i_logits, dim=-1))

            if idx == self.downsample_layer and self.mid_downsample is not None:
                x, cur_lengths = self.mid_downsample(x, cur_lengths)
                t_cur = x.shape[1]
                valid_mask = torch.arange(t_cur, device=x.device).unsqueeze(0) < cur_lengths.unsqueeze(1)
                cos, sin = _rope_cos_sin(t_cur, self.c.d_model // self.c.n_heads, x.device, x.dtype)

        x = self.final_norm(x)
        logits = self.ctc_head(x)
        return {
            "logits": logits,
            "lengths": cur_lengths,
            "inter_logits": inter_logits,
            "inter_lengths": inter_lengths,
            "hidden": x,
        }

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
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Computes main CTC loss (+ InterCTC), or Hybrid Stateless Transducer + CTC/InterCTC when enabled."""
        out = self.forward(mel, mel_lengths)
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

        out = self.forward(mel_cat, mel_lens_cat)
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
