"""Decoding for PyTorch checkpoints (training, evaluation, benchmarks): CTC greedy or KenLM 4-gram beam search."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from aria_stt.text import Tokenizer


def pyctc_labels(tokenizer: Tokenizer) -> list[str]:
    """Converts Aria-stt's tokenizer into the label list expected by `pyctcdecode`.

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

