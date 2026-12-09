"""Writers for transcripts: plain text, SRT and WebVTT subtitles, JSON."""

from __future__ import annotations

import json
from collections.abc import Sequence

from aria_stt.engine import Segment

LINE_CHARS = 42  # usual subtitle line length
CUE_CHARS = 2 * LINE_CHARS
MIN_CUE_SEC = 1.2  # shortest time a cue stays on screen, when the sentence is long enough


def to_txt(segments: Sequence[Segment]) -> str:
    return "".join(f"{s.text}\n" for s in segments)


def _balanced_groups(words: list[str], n: int) -> list[list[str]]:
    """Cuts `words` into `n` consecutive groups whose longest one is as short as possible."""
    pre = [0]
    for w in words:
        pre.append(pre[-1] + len(w) + 1)

    def length(i: int, j: int) -> int:  # characters of words[i:j] joined by spaces
        return pre[j] - pre[i] - 1

    m = len(words)
    inf = float("inf")
    # best[k][j]: smallest possible longest group when the first j words form k groups
    best = [[inf] * (m + 1) for _ in range(n + 1)]
    cut = [[0] * (m + 1) for _ in range(n + 1)]
    best[0][0] = 0
    for k in range(1, n + 1):
        for j in range(k, m + 1):
            for i in range(k - 1, j):
                cost = max(best[k - 1][i], length(i, j))
                if cost < best[k][j]:
                    best[k][j], cut[k][j] = cost, i
    groups, j = [], m
    for k in range(n, 0, -1):
        i = cut[k][j]
        groups.append(words[i:j])
        j = i
    return groups[::-1]


def _cue_durations(chars: list[int], total: float) -> list[float]:
    """Shares `total` seconds in proportion to text length, giving every cue at least MIN_CUE_SEC if it fits."""
    if total < MIN_CUE_SEC * len(chars):
        return [total * c / sum(chars) for c in chars]
    fixed: set[int] = set()
    while True:
        free = total - MIN_CUE_SEC * len(fixed)
        rest = sum(c for i, c in enumerate(chars) if i not in fixed)
        dur = [MIN_CUE_SEC if i in fixed else free * c / rest for i, c in enumerate(chars)]
        short = {i for i, d in enumerate(dur) if d < MIN_CUE_SEC - 1e-9}
        if not short:
            return dur
        fixed |= short


def _split_cues(segments: Sequence[Segment]) -> list[Segment]:
    """Splits long segments into cues of at most two lines, of similar length (no two-word leftover cue).

    Times are shared in proportion to text length, with at least MIN_CUE_SEC on screen per cue when the
    segment is long enough.
    """
    cues: list[Segment] = []
    for seg in segments:
        words = seg.text.split()
        if not words:
            continue
        n = -(-len(seg.text.strip()) // CUE_CHARS)
        while True:
            groups = _balanced_groups(words, min(n, len(words)))
            if n >= len(words) or max(len(" ".join(g)) for g in groups) <= CUE_CHARS:
                break
            n += 1
        texts = [" ".join(g) for g in groups]
        t = seg.start
        for text, dt in zip(texts, _cue_durations([len(x) for x in texts], seg.end - seg.start)):
            cues.append(Segment(round(t, 3), round(t + dt, 3), text))
            t += dt
    return cues


def _wrap(text: str) -> str:
    if len(text) <= LINE_CHARS:
        return text
    words = text.split()
    best = min(range(1, len(words)), key=lambda k: abs(len(" ".join(words[:k])) - len(" ".join(words[k:]))))
    return " ".join(words[:best]) + "\n" + " ".join(words[best:])


def _ts(sec: float, sep: str) -> str:
    ms = round(sec * 1000)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def to_srt(segments: Sequence[Segment]) -> str:
    blocks = [
        f"{i}\n{_ts(c.start, ',')} --> {_ts(c.end, ',')}\n{_wrap(c.text)}\n"
        for i, c in enumerate(_split_cues(segments), start=1)
    ]
    return "\n".join(blocks)


def to_vtt(segments: Sequence[Segment]) -> str:
    blocks = [f"{_ts(c.start, '.')} --> {_ts(c.end, '.')}\n{_wrap(c.text)}\n" for c in _split_cues(segments)]
    return "WEBVTT\n\n" + "\n".join(blocks)


def to_json(segments: Sequence[Segment], **meta: object) -> str:
    payload = {
        **meta,
        "text": " ".join(s.text for s in segments),
        "segments": [{"start": s.start, "end": s.end, "text": s.text} for s in segments],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


WRITERS = {"txt": to_txt, "srt": to_srt, "vtt": to_vtt}
