"""Stateless Neural Transducer (RNN-T) predictor, joiner, and loss for Aria-STT.

Architecture (informed by Ghodsi et al. ICASSP 2020, Icefall/Zipformer, and NeMo Hybrid FastConformer):
  1. StatelessPredictor:
       Embedding(vocab_size + 1, pred_dim) -> Causal Conv1d(kernel_size=context_size) -> LayerNorm -> SiLU -> Dropout
     - Zero recurrent state: trivially parallel in training and O(1) cacheable in CPU/ONNX/browser inference.
     - Learnable BLANK_ID (0) BOS embedding distinguishes start-of-utterance and first-token transitions.
     - Full Conv1d over `context_size` (default 2) gives independent per-position projections (W_0 e_{u-1} + W_1 e_u + b)
       for only ~74k extra params (+0.07 MB int8 at pred_dim=192).
  2. TransducerJoiner:
       enc_proj(d_model -> joiner_dim) + pred_proj(pred_dim -> joiner_dim) -> Tanh -> Dropout -> out_proj(vocab_size + 1)
     - Factored projections run BEFORE the [T, U+1] broadcast in training and are cached in inference.
     - Tanh bounds joint activations strictly to [-1, 1], preventing RNN-T log-sum-exp spikes and keeping
       dynamic int8 quantization accurate.
  3. RNN-T Loss:
     - Uses `torchaudio.functional.rnnt_loss(..., blank=BLANK_ID, fused_log_softmax=True)` when available (GPU/CUDA).
     - Falls back to a vectorized, exact anti-diagonal pure-PyTorch forward-backward loss when `torchaudio` is
       absent (local CPU tests, Mac dev, `torch.autograd.gradcheck`).
     - Handles mixed speech + empty-target silence clips (`target_len == 0`) with exact blank-path NLL, and
       automatically micro-chunks the `[B, T, U+1, V+1]` joint tensor to cap peak GPU VRAM.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from aria_stt.text import BLANK_ID

try:
    from torchaudio.functional import rnnt_loss as _torchaudio_rnnt_loss
except ImportError:
    _torchaudio_rnnt_loss = None


def unpack_flat_targets(targets: torch.Tensor, target_lengths: torch.Tensor) -> torch.Tensor:
    """Converts flat 1D CTC targets `[sum(U_b)]` + `target_lengths [B]` into right-padded `[B, max(U_b)]`."""
    bsz = int(target_lengths.shape[0])
    max_u = int(target_lengths.max().item()) if bsz > 0 else 0
    padded = targets.new_full((bsz, max_u), BLANK_ID)
    offset = 0
    for b in range(bsz):
        u_len = int(target_lengths[b].item())
        if u_len > 0:
            padded[b, :u_len] = targets[offset : offset + u_len]
            offset += u_len
    return padded


class StatelessPredictor(nn.Module):
    """Fixed-context convolutional prediction network (zero recurrent state)."""

    def __init__(
        self,
        vocab_size: int,
        pred_dim: int = 192,
        context_size: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if context_size < 1:
            raise ValueError(f"context_size must be >= 1, got {context_size}")
        self.vocab_size = vocab_size
        self.pred_dim = pred_dim
        self.context_size = context_size

        # BLANK_ID (0) is intentionally learnable so [0, 0] encodes a rich BOS state and
        # [0, y_1] distinguishes utterance-initial tokens from mid-utterance tokens.
        self.embedding = nn.Embedding(vocab_size + 1, pred_dim)
        self.conv = nn.Conv1d(pred_dim, pred_dim, kernel_size=context_size, padding=0, bias=True)
        self.norm = nn.LayerNorm(pred_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, targets: torch.Tensor, add_bos: bool = True) -> torch.Tensor:
        """Maps token IDs to predictor states.

        Args:
            targets:
              - If `add_bos=True`: `[B, U]` right-padded target IDs -> returns `[B, U + 1, pred_dim]`
                corresponding to contexts `[0..0]`, `[0..0, y_1]`, ..., `[y_{U-ctx+1}..y_U]`.
              - If `add_bos=False`: `[B, L]` with `L >= context_size` (e.g. `[B, context_size]` during
                single-step inference) -> returns `[B, L - context_size + 1, pred_dim]`.
        """
        if add_bos:
            bos = targets.new_full((targets.shape[0], self.context_size), BLANK_ID)
            y = torch.cat([bos, targets], dim=1)  # [B, U + context_size]
        else:
            y = targets
        x = self.embedding(y)  # [B, L, pred_dim]
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)  # [B, L - context_size + 1, pred_dim]
        return self.drop(F.silu(self.norm(h)))

    def forward_step(self, context: torch.Tensor) -> torch.Tensor:
        """Single-step inference for `[B, context_size]` token windows -> `[B, pred_dim]`."""
        return self.forward(context, add_bos=False).squeeze(1)


class TransducerJoiner(nn.Module):
    """Factored additive Tanh joiner mapping encoder and predictor states to `[..., vocab_size + 1]` logits."""

    def __init__(
        self,
        d_model: int,
        pred_dim: int,
        joiner_dim: int,
        vocab_size: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.pred_dim = pred_dim
        self.joiner_dim = joiner_dim
        self.vocab_size = vocab_size

        self.enc_proj = nn.Linear(d_model, joiner_dim)
        self.pred_proj = nn.Linear(pred_dim, joiner_dim)
        self.drop = nn.Dropout(dropout)
        self.out_proj = nn.Linear(joiner_dim, vocab_size + 1)

    def project_encoder(self, h_enc: torch.Tensor) -> torch.Tensor:
        return self.enc_proj(h_enc)

    def project_predictor(self, h_pred: torch.Tensor) -> torch.Tensor:
        return self.pred_proj(h_pred)

    def combine(self, enc_j: torch.Tensor, pred_j: torch.Tensor) -> torch.Tensor:
        """Combines already-projected encoder and predictor tensors of broadcastable shapes."""
        return self.out_proj(self.drop(torch.tanh(enc_j + pred_j)))

    def forward(self, h_enc: torch.Tensor, h_pred: torch.Tensor) -> torch.Tensor:
        """Full lattice joiner: `[B, T, D]` and `[B, U+1, P]` -> `[B, T, U+1, V+1]`."""
        e = self.enc_proj(h_enc).unsqueeze(2)
        p = self.pred_proj(h_pred).unsqueeze(1)
        return self.combine(e, p)


def rnnt_loss_pure_pytorch(
    logits: torch.Tensor,
    targets: torch.Tensor,
    logit_lengths: torch.Tensor,
    target_lengths: torch.Tensor,
    blank: int = BLANK_ID,
) -> torch.Tensor:
    """Exact pure-PyTorch RNN-T negative log-likelihood (`reduction='none'`, shape `[B]`).

    Uses a vectorized anti-diagonal (`s = t + u`) wavefront recurrence in log-space. Every lattice cell
    `(t, u)` with `0 <= t < T` and `0 <= u <= U` is reachable from `(0, 0)`, so every `torch.logaddexp`
    receives strictly finite inputs and produces exact, NaN-free gradients (verified with `gradcheck`).
    """
    compute_dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    logp = F.log_softmax(logits.to(compute_dtype), dim=-1)  # [B, T, U+1, V+1]
    bsz, t_max, u_plus_1, _ = logp.shape
    u_max = u_plus_1 - 1

    log_blank = logp[..., blank]  # [B, T, U+1]
    tgt_idx = targets.long().clamp(0, logp.shape[-1] - 1)  # [B, U]
    if u_max > 0:
        log_emit = torch.gather(
            logp[:, :, :-1, :],
            dim=-1,
            index=tgt_idx[:, None, :, None].expand(bsz, t_max, u_max, 1),
        ).squeeze(-1)  # [B, T, U]
    else:
        log_emit = log_blank.new_empty((bsz, t_max, 0))

    # Anti-diagonal wavefront: diag[s] holds alpha(t=s-u, u) for u in [u_min(s), u_max(s)]
    n_diags = (t_max - 1) + u_max + 1
    diags: list[torch.Tensor] = [log_blank.new_zeros((bsz, 1))]
    u_mins: list[int] = [0]

    for s in range(1, n_diags):
        u_lo = max(0, s - (t_max - 1))
        u_hi = min(u_max, s)
        prev = diags[s - 1]
        prev_u_lo = u_mins[s - 1]

        u_vals = torch.arange(u_lo, u_hi + 1, device=logits.device)
        t_vals = s - u_vals

        parts: list[torch.Tensor] = []
        # Left edge: u == 0, t > 0 (blank transition only from (t-1, 0))
        if u_lo == 0:
            t0 = int(t_vals[0].item())
            parts.append(prev[:, 0:1] + log_blank[:, t0 - 1, 0:1])

        # Interior: t > 0 and u > 0 (both blank from (t-1, u) and emit from (t, u-1) exist and are finite)
        int_u_lo = max(u_lo, 1)
        int_u_hi = min(u_hi, s - 1)
        if int_u_lo <= int_u_hi:
            iu = torch.arange(int_u_lo, int_u_hi + 1, device=logits.device)
            it = s - iu
            from_blank = prev[:, iu - prev_u_lo] + log_blank[:, it - 1, iu]
            from_emit = prev[:, (iu - 1) - prev_u_lo] + log_emit[:, it, iu - 1]
            parts.append(torch.logaddexp(from_blank, from_emit))

        # Top edge: t == 0, u > 0 (emit transition only from (0, u-1))
        if u_hi == s and u_hi > 0:
            u_top = u_hi
            parts.append(prev[:, (u_top - 1) - prev_u_lo : u_top - prev_u_lo] + log_emit[:, 0, u_top - 1 : u_top])

        diags.append(parts[0] if len(parts) == 1 else torch.cat(parts, dim=1))
        u_mins.append(u_lo)

    losses: list[torch.Tensor] = []
    for b in range(bsz):
        tb = int(logit_lengths[b].item())
        ub = int(target_lengths[b].item())
        s_end = (tb - 1) + ub
        u_off = ub - u_mins[s_end]
        log_prob = diags[s_end][b, u_off] + log_blank[b, tb - 1, ub]
        losses.append(-log_prob)
    return torch.stack(losses, dim=0)


def rnnt_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    logit_lengths: torch.Tensor,
    target_lengths: torch.Tensor,
    blank: int = BLANK_ID,
    clamp: float = -1.0,
) -> torch.Tensor:
    """Computes per-item RNN-T NLL `[B]`, using `torchaudio.functional.rnnt_loss` when available."""
    if _torchaudio_rnnt_loss is not None and logits.dtype != torch.float64:
        return _torchaudio_rnnt_loss(
            logits.float().contiguous(),
            targets.to(torch.int32).contiguous(),
            logit_lengths.to(torch.int32).contiguous(),
            target_lengths.to(torch.int32).contiguous(),
            blank=blank,
            clamp=clamp,
            reduction="none",
            fused_log_softmax=True,
        )
    return rnnt_loss_pure_pytorch(logits, targets, logit_lengths, target_lengths, blank=blank)


def compute_rnnt_with_silence(
    predictor: StatelessPredictor,
    joiner: TransducerJoiner,
    hidden: torch.Tensor,
    out_lengths: torch.Tensor,
    targets: torch.Tensor,
    target_lengths: torch.Tensor,
    max_joint_elems: int = 120_000_000,
) -> torch.Tensor:
    """Length-normalized RNN-T loss supporting mixed speech (`target_len > 0`) and silence (`target_len == 0`).

    For speech clips, normalizes each item's RNN-T NLL by `target_len` (matching `_ctc_with_silence`
    so hybrid `(1 - w) * rnnt + w * ctc` stays strictly scale-balanced) and automatically micro-chunks
    the 4D `[B, T, U+1, V+1]` joint tensor to stay well below both GPU VRAM limits and CUDA's 2^31-1
    32-bit index limit.

    For pure silence clips (`target_len == 0`), computes the exact RNN-T NLL of the empty target
    sequence (`-mean(log P(blank | h_t, g_0))` over valid frames).
    """
    bsz = int(hidden.shape[0])
    speech_mask = target_lengths > 0
    total_loss = hidden.new_zeros((), dtype=torch.float32)

    if speech_mask.any():
        h_s = hidden[speech_mask]
        t_lens_s = out_lengths[speech_mask]
        u_lens_s = target_lengths[speech_mask]
        # `targets` is flat 1D containing only non-empty targets in batch order (since 0-len items add 0 elems)
        tgt_padded = unpack_flat_targets(targets, u_lens_s)

        enc_j = joiner.project_encoder(h_s)  # [B_s, T, J]
        pred_j = joiner.project_predictor(predictor(tgt_padded, add_bos=True))  # [B_s, U+1, J]

        b_s = int(h_s.shape[0])
        v_out = joiner.vocab_size + 1
        elems_per_item = int(enc_j.shape[1]) * int(pred_j.shape[1]) * v_out
        chunk_b = max(1, max_joint_elems // max(elems_per_item, 1))

        for start in range(0, b_s, chunk_b):
            end = min(b_s, start + chunk_b)
            t_c = t_lens_s[start:end]
            u_c = u_lens_s[start:end]
            t_max_c = int(t_c.max().item())
            u_max_c = int(u_c.max().item())

            joint_c = joiner.combine(
                enc_j[start:end, :t_max_c].unsqueeze(2),
                pred_j[start:end, : u_max_c + 1].unsqueeze(1),
            )  # [B_c, t_max_c, u_max_c + 1, V+1]
            raw_nll = rnnt_loss(joint_c, tgt_padded[start:end, :u_max_c], t_c, u_c, blank=BLANK_ID)
            per_item = raw_nll.float() / u_c.clamp_min(1).float()
            per_item = torch.where(torch.isfinite(per_item), per_item, torch.zeros_like(per_item))
            total_loss = total_loss + per_item.sum()

    if (~speech_mask).any():
        sil_idx = torch.where(~speech_mask)[0]
        bos_ctx = hidden.new_full((1, predictor.context_size), BLANK_ID, dtype=torch.long)
        pred_bos = joiner.project_predictor(predictor.forward_step(bos_ctx))  # [1, J]
        enc_sil = joiner.project_encoder(hidden[sil_idx])  # [B_sil, T, J]
        logits_sil = joiner.combine(enc_sil, pred_bos.unsqueeze(1))  # [B_sil, T, V+1]
        logp_sil = F.log_softmax(logits_sil.float(), dim=-1)
        for i, b in enumerate(sil_idx):
            t_len = int(out_lengths[b].item())
            total_loss = total_loss + (-logp_sil[i, :t_len, BLANK_ID].mean())

    return total_loss / max(bsz, 1)
