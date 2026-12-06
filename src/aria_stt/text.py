"""Italian ASR text normalization, WER/CER metrics, and pure-Python BPE / char tokenizer.

Index 0 is ALWAYS reserved for CTC `<blank>` (`ε`), so token IDs in targets start at 1.
Using a self-contained JSON tokenizer (with SentencePiece-style `▁` word boundaries) keeps inference
dependency-free in both Python and browser JavaScript.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

BLANK_ID = 0
BLANK_TOKEN = "<blank>"
WORD_PREFIX = "▁"

_APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "`": "'", "´": "'", "ʼ": "'"})
_SPECIAL_LATIN = str.maketrans({"ß": "ss", "æ": "ae", "œ": "oe", "ø": "o", "đ": "d", "ł": "l"})
_ITALIAN_ACCENTS = frozenset("àèéìíîòóùú")
_DIGITS_OR_SYMBOLS_RE = re.compile(r"[0-9%€$£&@+=/°#]")
_KEEP_RE = re.compile(r"[^a-zàèéìíîòóùú' ]+")
_SPACES_RE = re.compile(r"\s+")


def has_digits_or_symbols(raw_text: str) -> bool:
    """Returns True if raw_text contains digits or spoken symbols that normalize_text would silently drop."""
    return bool(_DIGITS_OR_SYMBOLS_RE.search(raw_text))


def _fold_foreign_diacritics(s: str) -> str:
    """Folds non-Italian accented letters (e.g. ü->u, ö->o, ñ->n, ã->a) while preserving Italian accents."""
    out: list[str] = []
    for ch in s:
        if ch.isascii() or ch in _ITALIAN_ACCENTS:
            out.append(ch)
        else:
            decomp = unicodedata.normalize("NFKD", ch)
            out.append("".join(c for c in decomp if not unicodedata.combining(c)))
    return "".join(out)


def normalize_text(text: str) -> str:
    """Normalizes Italian text for ASR (lowercase, Italian accents, foreign diacritic folding, clean spaces)."""
    s = unicodedata.normalize("NFC", text).lower().translate(_APOSTROPHES).translate(_SPECIAL_LATIN)
    s = _fold_foreign_diacritics(s)
    s = _KEEP_RE.sub(" ", s)
    # Remove stray leading/trailing apostrophes around spaces, keeping elisions like l'acqua, po'
    s = re.sub(r"(^|\s)'+", r"\1", s)
    s = _SPACES_RE.sub(" ", s).strip()
    return s


def edit_ops(ref: list[str], hyp: list[str]) -> tuple[int, int, int]:
    """Exact Levenshtein alignment returning (substitutions, deletions, insertions)."""
    n, m = len(ref), len(hyp)
    # dp[i][j] = (cost, S, D, I)
    dp = [[(0, 0, 0, 0)] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = (i, 0, i, 0)
    for j in range(1, m + 1):
        dp[0][j] = (j, 0, 0, j)
    for i in range(1, n + 1):
        ri = ref[i - 1]
        for j in range(1, m + 1):
            if ri == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                sc, ss, sd, si = dp[i - 1][j - 1]
                dc, ds, dd, di = dp[i - 1][j]
                ic, is_, id_, ii = dp[i][j - 1]
                best = min(
                    (sc + 1, ss + 1, sd, si),
                    (dc + 1, ds, dd + 1, di),
                    (ic + 1, is_, id_, ii + 1),
                    key=lambda x: x[0],
                )
                dp[i][j] = best
    _, s, d, ins = dp[n][m]
    return s, d, ins


def wer_counts(ref: str, hyp: str, normalize: bool = True) -> tuple[int, int]:
    """Returns (word_edits, num_ref_words) for one pair."""
    if normalize:
        ref, hyp = normalize_text(ref), normalize_text(hyp)
    r_words, h_words = ref.split(), hyp.split()
    s, d, ins = edit_ops(r_words, h_words)
    return s + d + ins, len(r_words)


def cer_counts(ref: str, hyp: str, normalize: bool = True) -> tuple[int, int]:
    """Returns (char_edits, num_ref_chars) for one pair."""
    if normalize:
        ref, hyp = normalize_text(ref), normalize_text(hyp)
    r_chars, h_chars = list(ref), list(hyp)
    s, d, ins = edit_ops(r_chars, h_chars)
    return s + d + ins, len(r_chars)


def corpus_wer(refs: Iterable[str], hyps: Iterable[str], normalize: bool = True) -> float:
    edits = total = 0
    for r, h in zip(refs, hyps):
        e, n = wer_counts(r, h, normalize=normalize)
        edits += e
        total += n
    return edits / max(total, 1)


def corpus_cer(refs: Iterable[str], hyps: Iterable[str], normalize: bool = True) -> float:
    edits = total = 0
    for r, h in zip(refs, hyps):
        e, n = cer_counts(r, h, normalize=normalize)
        edits += e
        total += n
    return edits / max(total, 1)


@dataclass
class Tokenizer:
    """Compact CTC tokenizer supporting pure-Python BPE (`▁` word prefix) or char mode.

    `tokens[0]` is always `<blank>`. Non-blank vocab size is `len(tokens) - 1`.
    """

    tokens: list[str]
    merges: list[tuple[str, str]]
    mode: str = "bpe"

    def __post_init__(self) -> None:
        if not self.tokens or self.tokens[0] != BLANK_TOKEN:
            raise ValueError("tokens[0] must be '<blank>'")
        self.token_to_id: dict[str, int] = {t: i for i, t in enumerate(self.tokens)}
        self._merge_rank: dict[tuple[str, str], int] = {pair: i for i, pair in enumerate(self.merges)}
        self._word_cache: dict[str, list[str]] = {}

    @property
    def vocab_size(self) -> int:
        """Number of non-blank tokens (total output classes = vocab_size + 1)."""
        return len(self.tokens) - 1

    @property
    def num_classes(self) -> int:
        return len(self.tokens)

    @classmethod
    def train_char(cls, texts: Iterable[str]) -> Tokenizer:
        chars = sorted({ch for t in texts for ch in normalize_text(t)})
        # Always include space and basic Italian alphabet so unseen text encodes cleanly
        base = set(" abcdefghijklmnopqrstuvwxyzàèéìòóù'")
        alphabet = sorted(base | set(chars))
        return cls(tokens=[BLANK_TOKEN, *alphabet], merges=[], mode="char")

    @classmethod
    def train_bpe(cls, texts: Iterable[str], vocab_size: int = 256) -> Tokenizer:
        """Trains a SentencePiece-style BPE vocabulary (`▁` prefix on every word) in pure Python."""
        word_counts: Counter[str] = Counter()
        for t in texts:
            norm = normalize_text(t)
            for w in norm.split():
                word_counts[WORD_PREFIX + w] += 1

        # Base character inventory (always covers full Italian alphabet + WORD_PREFIX)
        base_chars = sorted(
            {WORD_PREFIX} | set("abcdefghijklmnopqrstuvwxyzàèéìòóù'") | {c for w in word_counts for c in w}
        )
        tokens = [BLANK_TOKEN, *base_chars]
        tokens_set = set(tokens)
        merges: list[tuple[str, str]] = []

        # On large corpora (100k+ unique words), drop singleton typos during merge discovery for 5-10x speedup
        if len(word_counts) > 20_000:
            word_counts = Counter({w: c for w, c in word_counts.items() if c >= 2})

        # Represent each unique word as a tuple of symbols
        splits: dict[str, tuple[str, ...]] = {w: tuple(w) for w in word_counts}

        while len(tokens) - 1 < vocab_size:
            pair_counts: Counter[tuple[str, str]] = Counter()
            for w, count in word_counts.items():
                syms = splits[w]
                for i in range(len(syms) - 1):
                    pair_counts[(syms[i], syms[i + 1])] += count
            if not pair_counts:
                break
            best_pair, best_freq = pair_counts.most_common(1)[0]
            if best_freq < 2:
                break
            merged = best_pair[0] + best_pair[1]
            merges.append(best_pair)
            if merged not in tokens_set:
                tokens.append(merged)
                tokens_set.add(merged)
            # Apply merge only to words that actually contain `a`
            a, b = best_pair
            for w, syms in splits.items():
                if len(syms) < 2 or a not in syms:
                    continue
                new_syms = []
                i = 0
                while i < len(syms):
                    if i + 1 < len(syms) and syms[i] == a and syms[i + 1] == b:
                        new_syms.append(merged)
                        i += 2
                    else:
                        new_syms.append(syms[i])
                        i += 1
                splits[w] = tuple(new_syms)

        return cls(tokens=tokens, merges=merges, mode="bpe")

    def _bpe_word(self, word: str) -> list[str]:
        cached = self._word_cache.get(word)
        if cached is not None:
            return cached
        syms = list(WORD_PREFIX + word)
        if not self._merge_rank:
            self._word_cache[word] = syms
            return syms
        while len(syms) >= 2:
            best_rank = None
            best_idx = -1
            for i in range(len(syms) - 1):
                rank = self._merge_rank.get((syms[i], syms[i + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_idx = i
            if best_rank is None:
                break
            syms = syms[:best_idx] + [syms[best_idx] + syms[best_idx + 1]] + syms[best_idx + 2 :]
        if len(self._word_cache) < 200_000:
            self._word_cache[word] = syms
        return syms

    def encode(self, text: str, normalize: bool = True) -> list[int]:
        s = normalize_text(text) if normalize else text
        if not s:
            return []
        if self.mode == "char":
            return [self.token_to_id[ch] for ch in s if ch in self.token_to_id]
        ids: list[int] = []
        for word in s.split():
            for piece in self._bpe_word(word):
                tid = self.token_to_id.get(piece)
                if tid is not None:
                    ids.append(tid)
                else:
                    for ch in piece:
                        if ch in self.token_to_id:
                            ids.append(self.token_to_id[ch])
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        pieces = [self.tokens[i] for i in ids if 0 < i < len(self.tokens)]
        joined = "".join(pieces)
        if self.mode == "bpe":
            return joined.replace(WORD_PREFIX, " ").strip()
        return _SPACES_RE.sub(" ", joined).strip()

    def ctc_collapse(self, frame_ids: Iterable[int]) -> str:
        """Applies the two CTC rules: collapse consecutive duplicates, then drop `<blank>` (0)."""
        collapsed: list[int] = []
        prev = -1
        for idx in frame_ids:
            i = int(idx)
            if i != prev:
                if i != BLANK_ID:
                    collapsed.append(i)
                prev = i
        return self.decode(collapsed)

    def save(self, path: str | Path) -> None:
        payload = {"mode": self.mode, "tokens": self.tokens, "merges": [list(p) for p in self.merges]}
        Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Tokenizer:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            tokens=data["tokens"],
            merges=[tuple(p) for p in data.get("merges", [])],
            mode=data.get("mode", "bpe"),
        )
