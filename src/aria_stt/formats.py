"""Writers for transcripts: plain text, SRT and WebVTT subtitles, JSON."""

from __future__ import annotations

import json
from collections.abc import Sequence

from aria_stt.engine import Segment

LINE_CHARS = 42  # usual subtitle line length
CUE_CHARS = 2 * LINE_CHARS


def to_txt(segments: Sequence[Segment]) -> str:
    return "".join(f"{s.text}\n" for s in segments)


def _split_cues(segments: Sequence[Segment]) -> list[Segment]:
    """Splits long segments into cues of at most two lines; times are shared in proportion to length."""
    cues: list[Segment] = []
    for seg in segments:
        words = seg.text.split()
        groups: list[list[str]] = [[]]
        for w in words:
            if groups[-1] and len(" ".join([*groups[-1], w])) > CUE_CHARS:
                groups.append([])
            groups[-1].append(w)
        total = sum(len(" ".join(g)) for g in groups) or 1
        t = seg.start
        for g in groups:
            text = " ".join(g)
            dt = (seg.end - seg.start) * len(text) / total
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
