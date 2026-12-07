"""Decoding utilities: CTC (greedy + optional KenLM 4-gram beam) and Stateless Transducer (greedy + beam)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from aria_stt.text import BLANK_ID, Tokenizer

if TYPE_CHECKING:
    from aria_stt.model import AriaSTT


def _logaddexp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def pyctc_labels(tokenizer: Tokenizer) -> list[str]:
    """Converts Aria-STT's tokenizer into the label list expected by `pyctcdecode`.

    `pyctcdecode` expects `""` at blank index 0 and SentencePiece `▁`-prefixed subword labels
    for BPE vocabularies so word boundaries align with a word-level KenLM n-gram model.
    """
    return ["", *tokenizer.tokens[1:]]


class CTCDecoder:
    """Unified CTC decoder supporting greedy decoding (default) and optional KenLM beam search."""

    def __init__(
        self,
        tokenizer: Tokenizer,
        lm_path: str | Path | None = None,
        unigrams_path: str | Path | None = None,
        beam_width: int = 32,
        alpha: float = 0.5,
        beta: float = 1.0,
    ) -> None:
        self.tokenizer = tokenizer
        self.lm_path = Path(lm_path) if lm_path is not None else None
        self.beam_width = beam_width
        self.alpha = alpha
        self.beta = beta
        self._beam_decoder = None

        if self.lm_path is not None:
            if not self.lm_path.exists():
                raise FileNotFoundError(f"KenLM language model not found: {self.lm_path}")
            try:
                from pyctcdecode import build_ctcdecoder
            except ImportError as exc:
                raise ImportError(
                    "Beam search with --lm requires `pyctcdecode` and `kenlm`. "
                    "Install them with: uv pip install pyctcdecode kenlm"
                ) from exc
            uni_file = Path(unigrams_path) if unigrams_path is not None else self.lm_path.with_name("unigrams.txt")
            unigrams = (
                [u.strip() for u in uni_file.read_text(encoding="utf-8").splitlines() if u.strip()]
                if uni_file.exists()
                else None
            )
            self._beam_decoder = build_ctcdecoder(
                labels=pyctc_labels(tokenizer),
                kenlm_model_path=str(self.lm_path),
                unigrams=unigrams,
                alpha=alpha,
                beta=beta,
            )

    @property
    def uses_lm(self) -> bool:
        return self._beam_decoder is not None

    @torch.inference_mode()
    def decode_logits(self, logits: torch.Tensor, lengths: torch.Tensor | None = None) -> list[str]:
        """Decodes model logits `[B, T, V+1]` into normalized Italian strings."""
        bsz, t_max, _ = logits.shape
        if lengths is None:
            lengths = torch.full((bsz,), t_max, device=logits.device, dtype=torch.long)

        if self._beam_decoder is None:
            pred_ids = logits.argmax(dim=-1)
            return [self.tokenizer.ctc_collapse(pred_ids[b, : int(lengths[b].item())].tolist()) for b in range(bsz)]

        log_probs = F.log_softmax(logits.float(), dim=-1).cpu().numpy()
        out: list[str] = []
        for b in range(bsz):
            t_len = int(lengths[b].item())
            text = self._beam_decoder.decode(log_probs[b, :t_len], beam_width=self.beam_width)
            out.append(" ".join(text.split()))
        return out


class TransducerDecoder:
    """Fast Stateless Transducer (RNN-T) decoder supporting cached greedy and frame-synchronous beam search."""

    def __init__(
        self,
        tokenizer: Tokenizer,
        beam_size: int = 1,
        max_symbols_per_step: int = 5,
        blank_penalty: float = 0.0,
    ) -> None:
        if beam_size < 1:
            raise ValueError(f"beam_size must be >= 1, got {beam_size}")
        if max_symbols_per_step < 1:
            raise ValueError(f"max_symbols_per_step must be >= 1, got {max_symbols_per_step}")
        self.tokenizer = tokenizer
        self.beam_size = beam_size
        self.max_symbols_per_step = max_symbols_per_step
        self.blank_penalty = blank_penalty

    @torch.inference_mode()
    def decode_hidden(
        self,
        model: AriaSTT,
        hidden: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> list[str]:
        """Decodes encoder hidden states `[B, T, D]` into normalized Italian strings."""
        if model.predictor is None or model.joiner is None:
            raise ValueError("TransducerDecoder requires a model built with Config(transducer=True).")
        bsz, t_max, _ = hidden.shape
        if lengths is None:
            lengths = torch.full((bsz,), t_max, device=hidden.device, dtype=torch.long)

        # Pre-project encoder representations ONCE for the entire batch: [B, T, J]
        enc_proj = model.joiner.project_encoder(hidden)
        if self.beam_size == 1:
            return self._decode_greedy(model, enc_proj, lengths)
        return self._decode_beam(model, enc_proj, lengths)

    def _decode_greedy(self, model: AriaSTT, enc_proj: torch.Tensor, lengths: torch.Tensor) -> list[str]:
        assert model.predictor is not None and model.joiner is not None
        predictor = model.predictor
        joiner = model.joiner
        ctx_size = predictor.context_size
        device = enc_proj.device

        # Cache projected predictor vectors by fixed-length token context (stateless -> high hit rate)
        pred_cache: dict[tuple[int, ...], torch.Tensor] = {}

        def _get_pred_j(ctx: tuple[int, ...]) -> torch.Tensor:
            cached = pred_cache.get(ctx)
            if cached is not None:
                return cached
            ctx_t = torch.tensor([ctx], device=device, dtype=torch.long)
            vec = joiner.project_predictor(predictor.forward_step(ctx_t)).squeeze(0)  # [J]
            pred_cache[ctx] = vec
            return vec

        bos_ctx = (BLANK_ID,) * ctx_size
        bos_vec = _get_pred_j(bos_ctx)
        results: list[str] = []

        for b in range(enc_proj.shape[0]):
            t_len = int(lengths[b].item())
            emitted: list[int] = []
            ctx = bos_ctx
            pred_vec = bos_vec
            enc_b = enc_proj[b]

            for t in range(t_len):
                enc_t = enc_b[t]
                for _ in range(self.max_symbols_per_step):
                    logits = joiner.combine(enc_t, pred_vec)  # [V+1]
                    if self.blank_penalty != 0.0:
                        logits = logits.clone()
                        logits[BLANK_ID] = logits[BLANK_ID] - self.blank_penalty
                    k = int(logits.argmax(dim=-1).item())
                    if k == BLANK_ID:
                        break
                    emitted.append(k)
                    ctx = (*ctx[1:], k) if ctx_size > 1 else (k,)
                    pred_vec = _get_pred_j(ctx)

            results.append(self.tokenizer.decode(emitted))
        return results

    def _decode_beam(self, model: AriaSTT, enc_proj: torch.Tensor, lengths: torch.Tensor) -> list[str]:
        assert model.predictor is not None and model.joiner is not None
        predictor = model.predictor
        joiner = model.joiner
        ctx_size = predictor.context_size
        device = enc_proj.device
        beam_k = self.beam_size
        non_blank_k = min(beam_k, joiner.vocab_size)
        bos_pad = (BLANK_ID,) * ctx_size

        pred_cache: dict[tuple[int, ...], torch.Tensor] = {}

        def _get_pred_batch(ctxs: list[tuple[int, ...]]) -> torch.Tensor:
            missing = list(dict.fromkeys(c for c in ctxs if c not in pred_cache))
            if missing:
                ctx_t = torch.tensor(missing, device=device, dtype=torch.long)
                vecs = joiner.project_predictor(predictor.forward_step(ctx_t))  # [M, J]
                for i, c in enumerate(missing):
                    pred_cache[c] = vecs[i]
            return torch.stack([pred_cache[c] for c in ctxs], dim=0)  # [K, J]

        results: list[str] = []
        for b in range(enc_proj.shape[0]):
            t_len = int(lengths[b].item())
            if t_len == 0:
                results.append("")
                continue

            beam: dict[tuple[int, ...], float] = {(): 0.0}
            enc_b = enc_proj[b]

            for t in range(t_len):
                enc_t = enc_b[t].unsqueeze(0)  # [1, J]
                active = beam
                next_beam: dict[tuple[int, ...], float] = {}

                for sym_step in range(self.max_symbols_per_step):
                    if not active:
                        break
                    hyps = sorted(active.items(), key=lambda kv: kv[1], reverse=True)[:beam_k]
                    ctxs = [(bos_pad + seq)[-ctx_size:] for seq, _ in hyps]
                    pred_batch = _get_pred_batch(ctxs)  # [K, J]
                    logits = joiner.combine(enc_t, pred_batch).float()  # [K, V+1]
                    logp = F.log_softmax(logits, dim=-1)
                    if self.blank_penalty != 0.0:
                        logp[:, BLANK_ID] = logp[:, BLANK_ID] - self.blank_penalty

                    blank_lps = logp[:, BLANK_ID].tolist()
                    top_vals, top_idx = torch.topk(logp[:, 1:], k=non_blank_k, dim=-1)
                    top_vals_list = top_vals.tolist()
                    top_idx_list = top_idx.tolist()

                    next_active: dict[tuple[int, ...], float] = {}
                    for i, (seq, sc) in enumerate(hyps):
                        # Blank transition advances to frame t + 1
                        b_sc = sc + blank_lps[i]
                        next_beam[seq] = _logaddexp(next_beam.get(seq, -math.inf), b_sc)

                        # Non-blank transitions emit a token at frame t
                        for lp_val, nb_idx in zip(top_vals_list[i], top_idx_list[i]):
                            new_seq = seq + (nb_idx + 1,)
                            new_sc = sc + lp_val
                            if sym_step + 1 < self.max_symbols_per_step:
                                next_active[new_seq] = _logaddexp(next_active.get(new_seq, -math.inf), new_sc)
                            else:
                                next_beam[new_seq] = _logaddexp(next_beam.get(new_seq, -math.inf), new_sc)

                    if next_active:
                        best_finished = max(next_beam.values()) if next_beam else -math.inf
                        # Keep only top-K active hypotheses still competitive with finished paths
                        pruned = sorted(next_active.items(), key=lambda kv: kv[1], reverse=True)[:beam_k]
                        active = {s: v for s, v in pruned if v >= best_finished - 12.0}
                    else:
                        active = {}

                beam = dict(sorted(next_beam.items(), key=lambda kv: kv[1], reverse=True)[:beam_k])

            best_seq = max(beam.items(), key=lambda kv: kv[1])[0]
            results.append(self.tokenizer.decode(list(best_seq)))
        return results
