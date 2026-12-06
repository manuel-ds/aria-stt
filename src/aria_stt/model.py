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


def subsampled_lengths(mel_lengths: torch.Tensor) -> torch.Tensor:
    """Exact output time length after three stride-2 Conv2D layers (kernel=3, padding=1)."""
    lengths = mel_lengths
    for _ in range(3):
        lengths = torch.div(lengths + 1, 2, rounding_mode="floor")
    return lengths.clamp_min(1)


class DepthwiseSubsampling(nn.Module):
    """FastConformer 8x time & frequency downsampler using depthwise-separable Conv2D."""

    def __init__(self, n_mels: int, d_model: int):
        super().__init__()
        self.conv1 = nn.Conv2d(1, d_model, kernel_size=3, stride=2, padding=1)
        self.dw2 = nn.Conv2d(d_model, d_model, kernel_size=3, stride=2, padding=1, groups=d_model)
        self.pw2 = nn.Conv2d(d_model, d_model, kernel_size=1)
        self.dw3 = nn.Conv2d(d_model, d_model, kernel_size=3, stride=2, padding=1, groups=d_model)
        self.pw3 = nn.Conv2d(d_model, d_model, kernel_size=1)

        freq_out = n_mels
        for _ in range(3):
            freq_out = (freq_out + 1) // 2
        self.proj = nn.Linear(d_model * freq_out, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, mel: torch.Tensor, mel_lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # mel: [B, T, n_mels] -> [B, 1, T, n_mels]
        def _mask_t(t: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
            m = torch.arange(t.shape[2], device=t.device).unsqueeze(0) < lens.unsqueeze(1)
            return t * m[:, None, :, None]

        x = _mask_t(mel.unsqueeze(1), mel_lengths)
        l1 = torch.div(mel_lengths + 1, 2, rounding_mode="floor").clamp_min(1)
        x = _mask_t(F.silu(self.conv1(x)), l1)
        l2 = torch.div(l1 + 1, 2, rounding_mode="floor").clamp_min(1)
        x = _mask_t(F.silu(self.pw2(self.dw2(x))), l2)
        l3 = torch.div(l2 + 1, 2, rounding_mode="floor").clamp_min(1)
        x = _mask_t(F.silu(self.pw3(self.dw3(x))), l3)

        bsz, ch, t_out, f_out = x.shape
        x = x.permute(0, 2, 1, 3).reshape(bsz, t_out, ch * f_out)
        x = self.norm(self.proj(x))
        out_lengths = l3.clamp(max=t_out)
        return x, out_lengths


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
        self.subsampling = DepthwiseSubsampling(c.n_mels, c.d_model)
        self.blocks = nn.ModuleList([ConformerBlock(c) for _ in range(c.n_layers)])
        self.final_norm = nn.LayerNorm(c.d_model)
        self.ctc_head = nn.Linear(c.d_model, c.vocab_size + 1)

        # Self-Conditioned InterCTC projections (optional 2-stage phoneme head on first InterCTC layer)
        self.inter_layers = tuple(l for l in c.interctc_layers if 1 <= l < c.n_layers)
        if c.phoneme_vocab_size > 0 and self.inter_layers:
            k = max(1, int(c.phoneme_upsample))
            self.phoneme_layer = self.inter_layers[0]
            self.phoneme_head = nn.Linear(c.d_model, k * (c.phoneme_vocab_size + 1))
            self.phoneme_back = nn.Linear(k * (c.phoneme_vocab_size + 1), c.d_model)
        else:
            self.phoneme_layer = -1
            self.phoneme_head = None
            self.phoneme_back = None

        has_token_inter = any(l != self.phoneme_layer for l in self.inter_layers)
        self.inter_back = nn.Linear(c.vocab_size + 1, c.d_model) if has_token_inter else None

    def forward(
        self, mel: torch.Tensor, mel_lengths: torch.Tensor | None = None
    ) -> dict[str, object]:
        """mel: [B, T_mel, n_mels] -> dict with `logits` [B, T_out, V+1], `lengths`, `inter_logits`, `hidden`."""
        if mel_lengths is None:
            mel_lengths = torch.full((mel.shape[0],), mel.shape[1], device=mel.device, dtype=torch.long)

        x, out_lengths = self.subsampling(mel, mel_lengths)
        _bsz, t_out, _ = x.shape
        valid_mask = torch.arange(t_out, device=x.device).unsqueeze(0) < out_lengths.unsqueeze(1)
        cos, sin = _rope_cos_sin(t_out, self.c.d_model // self.c.n_heads, x.device, x.dtype)

        inter_logits: list[tuple[int, torch.Tensor, bool]] = []
        for idx, block in enumerate(self.blocks, start=1):
            x = block(x, valid_mask, cos, sin)
            if idx in self.inter_layers:
                h_norm = self.final_norm(x)
                if idx == self.phoneme_layer and self.phoneme_head is not None and self.phoneme_back is not None:
                    k = max(1, int(self.c.phoneme_upsample))
                    p_logits = self.phoneme_head(h_norm).reshape(_bsz, t_out * k, self.c.phoneme_vocab_size + 1)
                    inter_logits.append((idx, p_logits, True))
                    x = x + self.phoneme_back(F.softmax(p_logits, dim=-1).reshape(_bsz, t_out, -1))
                elif self.inter_back is not None:
                    i_logits = self.ctc_head(h_norm)
                    inter_logits.append((idx, i_logits, False))
                    x = x + self.inter_back(F.softmax(i_logits, dim=-1))

        x = self.final_norm(x)
        logits = self.ctc_head(x)
        return {
            "logits": logits,
            "lengths": out_lengths,
            "inter_logits": inter_logits,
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

    def compute_loss(
        self,
        mel: torch.Tensor,
        mel_lengths: torch.Tensor,
        targets: torch.Tensor,
        target_lengths: torch.Tensor,
        phoneme_targets: torch.Tensor | None = None,
        phoneme_lengths: torch.Tensor | None = None,
        inter_weight: float = 0.3,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Computes main CTC loss + Self-Conditioned InterCTC auxiliary losses."""
        out = self.forward(mel, mel_lengths)
        logits: torch.Tensor = out["logits"]  # type: ignore[assignment]
        out_lengths: torch.Tensor = out["lengths"]  # type: ignore[assignment]
        inter_logits: list[tuple[int, torch.Tensor, bool]] = out["inter_logits"]  # type: ignore[assignment]

        main_loss = self._ctc_with_silence(logits, out_lengths, targets, target_lengths)

        aux_losses: list[torch.Tensor] = []
        for _, i_logits, is_phoneme in inter_logits:
            if is_phoneme:
                if phoneme_targets is not None and phoneme_lengths is not None:
                    p_lens = out_lengths * max(1, int(self.c.phoneme_upsample))
                    aux_losses.append(self._ctc_with_silence(i_logits, p_lens, phoneme_targets, phoneme_lengths))
            else:
                aux_losses.append(self._ctc_with_silence(i_logits, out_lengths, targets, target_lengths))

        if aux_losses and inter_weight > 0.0:
            aux_mean = torch.stack(aux_losses).mean()
            total = (1.0 - inter_weight) * main_loss + inter_weight * aux_mean
            metrics = {"loss": float(total.item()), "ctc": float(main_loss.item()), "inter_ctc": float(aux_mean.item())}
        else:
            total = main_loss
            metrics = {"loss": float(total.item()), "ctc": float(main_loss.item()), "inter_ctc": 0.0}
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
