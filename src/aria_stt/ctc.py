"""Torch-free CTC decoders used by the command line.

Three ways to turn the model's per-frame scores into words, from cheapest to most accurate:

- `GreedyDecoder`: best token per frame, no language model.
- `LexiconDecoder`: prefix beam search with the 2-gram lexicon (`lexicon_2gram.tsv.gz`, 2.9 MB). It is a
  line-by-line port of `web/ctc_decoder.js`, so the terminal and the browser give the same words.
- `KenLMDecoder`: `pyctcdecode` beam search with a KenLM 4-gram (`light` or `max`), needs `aria-stt[lm]`.

All three share one small interface: `reset()`, `push(logits)` with `[T, V]` frames, and `text()`.
"""

from __future__ import annotations

import bisect
import gzip
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

NEG_INF = -1e30
LN10 = math.log(10.0)
WORD_START = "▁"


def log_softmax(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    m = x.max(axis=-1, keepdims=True)
    return x - (m + np.log(np.exp(x - m).sum(axis=-1, keepdims=True)))


def _clean(text: str) -> str:
    return " ".join(text.split())


def _logaddexp(a: float, b: float) -> float:
    if a <= NEG_INF * 0.5:
        return b
    if b <= NEG_INF * 0.5:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


class GreedyDecoder:
    """Best token per frame, then the two CTC rules (merge repeats, drop blanks)."""

    name = "off"

    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens
        self.reset()

    def reset(self) -> None:
        self._pieces: list[str] = []
        self._prev = 0

    def push(self, logits: np.ndarray) -> None:
        for tok in np.asarray(logits).argmax(axis=-1).tolist():
            if tok != 0 and tok != self._prev:
                self._pieces.append(self.tokens[tok])
            self._prev = tok

    def text(self, final: bool = True) -> str:
        return _clean("".join(self._pieces).replace(WORD_START, " "))

    def decode(self, logits: np.ndarray) -> str:
        self.reset()
        self.push(logits)
        return self.text()


# ---------------------------------------------------------------------------
# 2-gram lexicon beam search (port of web/ctc_decoder.js)
# ---------------------------------------------------------------------------


@dataclass
class Lexicon:
    unigrams: dict[str, float]
    backoff: dict[str, float]
    bigrams: dict[str, float]
    unk: float = -11.5
    sorted_words: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, path: str | Path) -> Lexicon:
        """Parses `lexicon_2gram.tsv(.gz)`: `[1]` word, log10 p, backoff; `[2]` "prev word", log10 p."""
        path = Path(path)
        raw = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
        unigrams: dict[str, float] = {}
        backoff: dict[str, float] = {}
        bigrams: dict[str, float] = {}
        unk = -11.5
        section = 1
        for line in raw.decode("utf-8").split("\n"):
            line = line.strip()
            if not line:
                continue
            if line.startswith("#"):
                for part in line.split():
                    if part.startswith("unk="):
                        unk = float(part[4:])
                continue
            if line in ("[1]", "[2]"):
                section = int(line[1])
                continue
            parts = line.split("\t")
            if len(parts) < 2 or not parts[0]:
                continue
            if section == 1:
                unigrams[parts[0]] = float(parts[1])
                if len(parts) > 2:
                    backoff[parts[0]] = float(parts[2])
            else:
                bigrams[parts[0]] = float(parts[1])
        return cls(unigrams, backoff, bigrams, unk, sorted(unigrams))

    def has_prefix(self, prefix: str) -> bool:
        i = bisect.bisect_left(self.sorted_words, prefix)
        return i < len(self.sorted_words) and self.sorted_words[i].startswith(prefix)


class _Beam:
    __slots__ = ("last_tok", "lm", "oov_hint", "pb", "pending", "pnb", "prev_word", "text")

    def __init__(self, text, pending, prev_word, last_tok, pb, pnb, lm, oov_hint):
        self.text = text
        self.pending = pending
        self.prev_word = prev_word
        self.last_tok = last_tok
        self.pb = pb
        self.pnb = pnb
        self.lm = lm
        self.oov_hint = oov_hint


class LexiconDecoder:
    """Incremental CTC prefix beam search scored by a 2-gram word lexicon (same as the browser demo)."""

    name = "2gram"

    def __init__(
        self,
        tokens: list[str],
        lexicon: Lexicon | None,
        beam_width: int = 28,
        top_k: int = 16,
        cutoff: float = 6.5,
        alpha: float = 0.35,
        beta: float = 1.8,
    ) -> None:
        self.tokens = tokens
        self.lexicon = lexicon
        self.beam_width = beam_width
        self.top_k = top_k
        self.cutoff = cutoff
        self.alpha = alpha
        self.beta = beta
        self._word_start = [t.startswith(WORD_START) for t in tokens]
        self._piece = [t[1:] if t.startswith(WORD_START) else t for t in tokens]
        self._prefix_cache: dict[str, bool] = {}
        self.reset()

    def reset(self) -> None:
        self.beams = [_Beam("", "", "<s>", 0, 0.0, NEG_INF, 0.0, 0.0)]

    def _partial_word_hint(self, pending: str) -> float:
        if self.lexicon is None or not pending:
            return 0.0
        known = self._prefix_cache.get(pending)
        if known is None:
            known = self.lexicon.has_prefix(pending)
            if len(self._prefix_cache) > 200_000:
                self._prefix_cache.clear()
            self._prefix_cache[pending] = known
        return 0.0 if known else self.alpha * (self.lexicon.unk + 2.0) * LN10

    def _score_word(self, word: str, prev_word: str = "<s>") -> float:
        lex = self.lexicon
        if lex is None or not word:
            return 0.0
        if lex.bigrams and prev_word:
            bg = lex.bigrams.get(f"{prev_word} {word}")
            if bg is not None:
                lp10 = bg
            else:
                ug = lex.unigrams.get(word)
                lp10 = lex.backoff.get(prev_word, 0.0) + ug if ug is not None else lex.unk
        else:
            lp10 = lex.unigrams.get(word, lex.unk)
        return self.alpha * lp10 * LN10 + self.beta

    def _step(self, logp: np.ndarray) -> None:
        """One frame of log-probabilities (float32-rounded, like the JS Float32Array)."""
        blank_lp = float(logp[0])
        if blank_lp > -0.005:  # confident blank: no new prefixes possible
            for b in self.beams:
                b.pb = _logaddexp(b.pb, b.pnb) + blank_lp
                b.pnb = NEG_INF
            return

        min_lp = float(logp.max()) - self.cutoff
        cand = np.nonzero(logp[1:] >= min_lp)[0] + 1
        if cand.size > self.top_k:
            # descending score, lower id first on ties (same order as the JS insertion sort)
            order = np.lexsort((cand, -logp[cand]))[: self.top_k]
            cand = cand[order]
        else:
            cand = cand[np.lexsort((cand, -logp[cand]))]
        top = [(int(t), float(logp[t])) for t in cand]

        nxt: dict[tuple[str, int], _Beam] = {}

        def merge(key, text, pending, prev_word, last_tok, add_pb, add_pnb, lm, oov):
            cur = nxt.get(key)
            if cur is not None:
                if add_pb > NEG_INF * 0.5:
                    cur.pb = _logaddexp(cur.pb, add_pb)
                if add_pnb > NEG_INF * 0.5:
                    cur.pnb = _logaddexp(cur.pnb, add_pnb)
                cur.lm = max(cur.lm, lm)
            else:
                nxt[key] = _Beam(text, pending, prev_word, last_tok, add_pb, add_pnb, lm, oov)

        for b in self.beams:
            total = _logaddexp(b.pb, b.pnb)
            same_key = (b.text, b.last_tok)
            merge(same_key, b.text, b.pending, b.prev_word, b.last_tok, total + blank_lp, NEG_INF, b.lm, b.oov_hint)

            for tok, lp in top:
                if tok == b.last_tok:
                    if b.pnb > NEG_INF * 0.5:
                        merge(same_key, b.text, b.pending, b.prev_word, b.last_tok, NEG_INF, b.pnb + lp, b.lm, b.oov_hint)
                    if b.pb <= NEG_INF * 0.5:
                        continue

                emit = (b.pb if tok == b.last_tok else total) + lp
                piece = self._piece[tok]
                new_prev = b.prev_word
                new_lm = b.lm
                if self._word_start[tok]:
                    if b.pending:
                        new_lm += self._score_word(b.pending, b.prev_word)
                        new_prev = b.pending
                    if not b.text:
                        new_text = piece
                    elif b.text.endswith(" "):
                        new_text = b.text + piece
                    else:
                        new_text = f"{b.text} {piece}"
                    new_pending = piece
                else:
                    new_text = b.text + piece
                    new_pending = b.pending + piece
                oov = self._partial_word_hint(new_pending)
                merge((new_text, tok), new_text, new_pending, new_prev, tok, NEG_INF, emit, new_lm, oov)

        beams = list(nxt.values())
        beams.sort(key=lambda b: -(_logaddexp(b.pb, b.pnb) + b.lm + b.oov_hint))
        self.beams = beams[: self.beam_width]

    def push(self, logits: np.ndarray) -> None:
        logp = log_softmax(np.asarray(logits, dtype=np.float32)).astype(np.float32)
        for t in range(logp.shape[0]):
            self._step(logp[t])

    def text(self, final: bool = True) -> str:
        best, best_score = "", NEG_INF
        for b in self.beams:
            score = _logaddexp(b.pb, b.pnb) + b.lm
            if final and b.pending:
                score += self._score_word(b.pending, b.prev_word)
            if score > best_score:
                best, best_score = b.text, score
        return _clean(best)

    def decode(self, logits: np.ndarray) -> str:
        self.reset()
        self.push(logits)
        return self.text(final=True)


# ---------------------------------------------------------------------------
# KenLM 4-gram (pyctcdecode)
# ---------------------------------------------------------------------------


def kenlm_available() -> bool:
    import importlib.util

    return importlib.util.find_spec("kenlm") is not None and importlib.util.find_spec("pyctcdecode") is not None


class KenLMDecoder:
    """`pyctcdecode` beam search with a KenLM model; the same settings as `bench.py` (beam 32, α 0.35, β 1.0)."""

    def __init__(
        self,
        tokens: list[str],
        lm_path: str | Path,
        unigrams_path: str | Path | None = None,
        name: str = "kenlm",
        beam_width: int = 32,
        alpha: float = 0.35,
        beta: float = 1.0,
    ) -> None:
        import contextlib
        import io

        logging.getLogger("pyctcdecode").setLevel(logging.ERROR)
        from pyctcdecode import build_ctcdecoder

        unigrams = None
        if unigrams_path is not None and Path(unigrams_path).exists():
            text = Path(unigrams_path).read_text(encoding="utf-8")
            unigrams = [u.strip() for u in text.splitlines() if u.strip()]
        with contextlib.redirect_stderr(io.StringIO()):
            self._decoder = build_ctcdecoder(
                labels=["", *tokens[1:]],
                kenlm_model_path=str(lm_path),
                unigrams=unigrams,
                alpha=alpha,
                beta=beta,
            )
        self.name = name
        self.beam_width = beam_width
        self.reset()

    def reset(self) -> None:
        self._frames: list[np.ndarray] = []

    def push(self, logits: np.ndarray) -> None:
        if len(logits):
            self._frames.append(np.asarray(logits, dtype=np.float32))

    def text(self, final: bool = True) -> str:
        if not self._frames:
            return ""
        logp = log_softmax(np.concatenate(self._frames, axis=0)).astype(np.float32)
        return _clean(self._decoder.decode(logp, beam_width=self.beam_width))

    def decode(self, logits: np.ndarray) -> str:
        self.reset()
        self.push(logits)
        return self.text()
