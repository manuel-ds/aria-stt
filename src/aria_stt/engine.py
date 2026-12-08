"""Inference engine behind the command line: ONNX model, decoders, long files and live dictation.

No PyTorch here: `onnxruntime` runs the network, numpy does the rest.

- `AcousticModel` wraps the two exported networks: `model_int8.onnx` (offline, sees the whole clip) and
  `model_stream_int8.onnx` (O(1) streaming: 480 ms chunks plus 160 ms of look-ahead, fixed-size cache).
- `transcribe_audio` cuts long recordings at pauses into pieces of at most 18 s, runs the offline model
  on each piece and returns timed segments (for txt, srt, vtt and json).
- `LiveRecognizer` turns 80 ms microphone chunks into partial and committed lines.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from aria_stt.ctc import (
    GreedyDecoder,
    KenLMDecoder,
    Lexicon,
    LexiconDecoder,
    kenlm_available,
)
from aria_stt.dsp import (
    SR,
    AdaptiveVAD,
    LiveAudioConditioner,
    LogMel,
    StreamingLogMelNp,
)
from aria_stt.hub import LM_PROFILES, OFFLINE_MODEL, STREAM_MODEL, ModelStore

FRAME_SEC = 0.08  # one output frame of the network = 80 ms


class LMUnavailable(RuntimeError):
    """The chosen language model needs KenLM, which is not installed."""


def _session(path: Path, threads: int):
    os.environ.setdefault("ORT_LOG_SEVERITY_LEVEL", "3")
    import onnxruntime as ort

    ort.set_default_logger_severity(3)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


class AcousticModel:
    """Loads tokenizer, Mel statistics and (lazily) the offline and streaming ONNX networks."""

    def __init__(self, store: ModelStore, threads: int = 2) -> None:
        self.store = store
        self.threads = threads
        self.tokens: list[str] = json.loads(store.path("tokenizer.json").read_text(encoding="utf-8"))["tokens"]
        cfg = json.loads(store.path("best.json").read_text(encoding="utf-8"))
        self.mel = LogMel.from_stats_file(store.path("mel_stats.json"), pad_mode=cfg.get("mel_pad_mode", "constant"))
        self._offline = None
        self._stream = None

    @property
    def offline(self):
        if self._offline is None:
            self._offline = _session(self.store.path(OFFLINE_MODEL), self.threads)
        return self._offline

    @property
    def stream(self):
        if self._stream is None:
            self._stream = _session(self.store.path(STREAM_MODEL), self.threads)
        return self._stream

    def offline_logits(self, wav: np.ndarray) -> np.ndarray:
        """Whole-clip logits `[T, V]` from the full-context network."""
        mel = self.mel(wav)
        if mel.shape[0] == 0:
            return np.zeros((0, len(self.tokens)), dtype=np.float32)
        logits, lengths = self.offline.run(
            ["logits", "lengths"], {"mel": mel[None], "mel_lengths": np.array([mel.shape[0]], dtype=np.int64)}
        )
        return logits[0, : int(lengths[0])]

    def new_stream(self) -> StreamState:
        return StreamState(self)


class StreamState:
    """Chunk-by-chunk streaming state: memory stays the same size however long the audio is."""

    def __init__(self, model: AcousticModel) -> None:
        self.model = model
        sess = model.stream
        inputs = sess.get_inputs()
        self._in_name = inputs[0].name
        self._cache_inputs = inputs[1:]
        self._cache_keys = [inp.name for inp in self._cache_inputs]
        self.win_mel = int(inputs[0].shape[1])
        right_ctx = 2 if self.win_mel >= 64 else 0  # Emformer C=6, R=2: 64 Mel frames in, 48 new each step
        self.step_mel = max(8, self.win_mel - 8 * right_ctx)
        self._mel_stream = StreamingLogMelNp(model.mel)
        self.reset()

    def _zero_caches(self) -> dict[str, np.ndarray]:
        caches: dict[str, np.ndarray] = {}
        for inp in self._cache_inputs:
            shape = [int(d) if isinstance(d, int) and d > 0 else 1 for d in inp.shape]
            caches[inp.name] = np.zeros(shape, dtype=np.int64 if "int64" in inp.type else np.float32)
        return caches

    def reset(self) -> None:
        self._mel_stream.reset()
        self._ring = np.zeros((0, self.model.mel.n_mels), dtype=np.float32)
        self._caches = self._zero_caches()

    def warm_up(self) -> None:
        """One untimed step so the first spoken sentence doesn't pay for ONNX kernel initialization."""
        zero = np.zeros((1, self.win_mel, self.model.mel.n_mels), dtype=np.float32)
        self.model.stream.run(None, {self._in_name: zero, **self._zero_caches()})

    def _run_ready(self) -> np.ndarray:
        outs: list[np.ndarray] = []
        while self._ring.shape[0] >= self.win_mel:
            chunk = self._ring[: self.win_mel][None]
            self._ring = self._ring[self.step_mel :]
            res = self.model.stream.run(None, {self._in_name: chunk, **self._caches})
            outs.append(res[0][0])
            self._caches = dict(zip(self._cache_keys, res[1:], strict=True))
        if not outs:
            return np.zeros((0, len(self.model.tokens)), dtype=np.float32)
        return np.concatenate(outs, axis=0)

    def push(self, pcm: np.ndarray) -> np.ndarray:
        """Feeds 16 kHz mono samples; returns the new logits frames that became final."""
        mel = self._mel_stream.push(pcm)
        if mel.shape[0]:
            self._ring = np.concatenate([self._ring, mel], axis=0)
        return self._run_ready()

    def flush(self) -> np.ndarray:
        """End of the utterance: pads the tail so the last frames get their look-ahead, returns them."""
        tail = self._mel_stream.flush()
        if tail.shape[0]:
            self._ring = np.concatenate([self._ring, tail], axis=0)
        if self._ring.shape[0] == 0:
            return np.zeros((0, len(self.model.tokens)), dtype=np.float32)
        n_steps = max(1, (self._ring.shape[0] + self.step_mel - 1) // self.step_mel)
        need = (n_steps - 1) * self.step_mel + self.win_mel
        if self._ring.shape[0] < need:
            pad = np.zeros((need - self._ring.shape[0], self._ring.shape[1]), dtype=np.float32)
            self._ring = np.concatenate([self._ring, pad], axis=0)
        out = self._run_ready()
        self._ring = np.zeros((0, self.model.mel.n_mels), dtype=np.float32)
        return out


# ---------------------------------------------------------------------------
# Language model choice
# ---------------------------------------------------------------------------


def default_lm() -> str:
    """`light` when KenLM is installed (`aria-stt[lm]`), otherwise the dependency-free `2gram`."""
    return "light" if kenlm_available() else "2gram"


def make_decoder(
    lm: str, tokens: list[str], store: ModelStore, live: bool = False
) -> GreedyDecoder | LexiconDecoder | KenLMDecoder:
    """Builds the decoder for `--lm` (`off`, `2gram`, `light`, `max`, or a path to a KenLM/lexicon file)."""
    if lm == "off":
        return GreedyDecoder(tokens)
    if lm == "2gram" or lm.endswith((".tsv", ".tsv.gz")):
        path = store.path("lexicon_2gram.tsv.gz") if lm == "2gram" else Path(lm)
        dec = LexiconDecoder(tokens, Lexicon.load(path), beam_width=24 if live else 28)
        dec.name = lm if lm == "2gram" else Path(lm).name
        return dec
    if not kenlm_available():
        raise LMUnavailable(lm)
    if lm in LM_PROFILES:
        prof = LM_PROFILES[lm]
        lm_path = store.path(prof.files[0])
        uni_path = store.path("unigrams.txt")
        return KenLMDecoder(tokens, lm_path, uni_path, name=lm)
    path = Path(lm)
    return KenLMDecoder(tokens, path, path.with_name("unigrams.txt"), name=path.name)


# ---------------------------------------------------------------------------
# Long files: cut at pauses, transcribe each piece with the offline model
# ---------------------------------------------------------------------------


@dataclass
class Segment:
    start: float
    end: float
    text: str


def speech_flags(wav: np.ndarray, chunk: int = int(SR * FRAME_SEC)) -> tuple[np.ndarray, np.ndarray]:
    """Per-80 ms speech/non-speech flags and speech-band energy for a whole recording.

    Offline version of the live VAD: the noise floor comes from the quietest 10% of the file, so a
    recording that starts mid-sentence is handled as well as one that starts with silence.
    """
    n = len(wav) // chunk + (1 if len(wav) % chunk else 0)
    if n == 0:
        return np.zeros(0, dtype=bool), np.zeros(0)
    hp = LiveAudioConditioner(enable_agc=False).highpass(wav)
    vad = AdaptiveVAD()
    energy = np.array([vad.speech_band_rms(hp[i * chunk : (i + 1) * chunk]) for i in range(n)])
    floor = float(np.clip(np.percentile(energy, 10), 0.0005, 0.02))
    trig = max(vad.min_rms, floor * vad.trigger_snr)
    hold = max(vad.min_rms * 0.65, floor * vad.hold_snr)
    flags = np.zeros(n, dtype=bool)
    active = False
    for i, e in enumerate(energy):
        active = e >= (hold if active else trig)
        flags[i] = active
    return flags, energy


def split_on_pauses(
    flags: np.ndarray,
    energy: np.ndarray,
    max_sec: float = 18.0,
    min_sec: float = 2.0,
    pause_sec: float = 0.48,
) -> list[tuple[int, int]]:
    """Splits `[0, len(flags))` (80 ms units) at pauses: every piece is at most `max_sec` long.

    A pause of at least `pause_sec` ends a piece once it is `min_sec` long; when speech runs on past
    `max_sec` without such a pause, the piece is cut at its quietest moment.
    """
    n = len(flags)
    max_n = max(1, round(max_sec / FRAME_SEC))
    min_n = max(1, round(min_sec / FRAME_SEC))
    pause_n = max(1, round(pause_sec / FRAME_SEC))

    pause_mids: list[int] = []
    i = 0
    while i < n:
        if not flags[i]:
            j = i
            while j < n and not flags[j]:
                j += 1
            if j - i >= pause_n and i > 0 and j < n:
                pause_mids.append((i + j) // 2)
            i = j
        else:
            i += 1

    pieces: list[tuple[int, int]] = []
    start = 0
    cuts = iter(pause_mids + [n])
    cut = next(cuts)
    while start < n:
        while cut <= start + min_n and cut < n:
            cut = next(cuts)
        if cut - start <= max_n:
            pieces.append((start, cut))
            start = cut
            if cut < n:
                cut = next(cuts)
            continue
        lo, hi = start + min_n, start + max_n
        quiet = lo + int(np.argmin(energy[lo:hi]))
        pieces.append((start, quiet))
        start = quiet
    return pieces


def transcribe_audio(
    wav: np.ndarray,
    model: AcousticModel,
    decoder: GreedyDecoder | LexiconDecoder | KenLMDecoder,
    progress: Callable[[float], None] | None = None,
    max_sec: float = 18.0,
) -> list[Segment]:
    """Transcribes a recording of any length into timed segments (offline model, piece by piece)."""
    dur = len(wav) / SR
    if dur <= max_sec:
        pieces_s = [(0, len(wav))]
        flags, _ = speech_flags(wav)
    else:
        flags, energy = speech_flags(wav)
        chunk = int(SR * FRAME_SEC)
        pieces_s = [(a * chunk, min(len(wav), b * chunk)) for a, b in split_on_pauses(flags, energy, max_sec)]

    chunk = int(SR * FRAME_SEC)
    out: list[Segment] = []
    for a, b in pieces_s:
        fa, fb = a // chunk, max(a // chunk + 1, -(-b // chunk))
        speech = np.nonzero(flags[fa:fb])[0]
        if speech.size == 0 and len(pieces_s) > 1:
            if progress:
                progress(b / SR)
            continue
        if speech.size:
            # trim long silences at the edges (keep 0.3 s of margin so soft consonants survive)
            a2 = max(a, (fa + int(speech[0])) * chunk - int(0.3 * SR))
            b2 = min(b, (fa + int(speech[-1]) + 1) * chunk + int(0.3 * SR))
        else:
            a2, b2 = a, b
        piece = wav[a:b] if len(pieces_s) == 1 else wav[a2:b2]
        text = decoder.decode(model.offline_logits(piece))
        if text:
            t0 = a2 / SR if speech.size else a / SR
            t1 = b2 / SR if speech.size else b / SR
            out.append(Segment(round(t0, 2), round(min(t1, dur), 2), text))
        if progress:
            progress(b / SR)
    return out


# ---------------------------------------------------------------------------
# Live dictation
# ---------------------------------------------------------------------------


@dataclass
class LiveUpdate:
    level: float  # speech-band loudness of the last chunk
    speaking: bool  # inside an utterance (VAD triggered and not yet closed)
    partial: str = ""  # current best guess for the open utterance
    committed: str | None = None  # a finished line, when an utterance just closed


class LiveRecognizer:
    """Microphone chunks in, lines of text out.

    Chain per 80 ms chunk: 70 Hz high-pass → adaptive speech-band VAD → soft AGC. Before speech starts,
    the last 320 ms are kept as pre-roll so the first consonant isn't lost. An utterance closes after
    `pause_sec` of silence or `max_utt_sec` of speech.
    """

    def __init__(
        self,
        model: AcousticModel,
        decoder: GreedyDecoder | LexiconDecoder | KenLMDecoder,
        pause_sec: float = 0.85,
        max_utt_sec: float = 20.0,
        pre_roll_sec: float = 0.32,
        vad_rms: float = 0.006,
        agc: bool = True,
    ) -> None:
        self.model = model
        self.decoder = decoder
        self.pause_sec = pause_sec
        self.max_utt_sec = max_utt_sec
        self.max_pre = int(SR * pre_roll_sec)
        self.cond = LiveAudioConditioner(enable_agc=agc)
        self.vad = AdaptiveVAD(min_rms=vad_rms)
        self.stream = model.new_stream()
        self.stream.warm_up()
        self._pre: list[np.ndarray] = []
        self._pre_n = 0
        self._reset_utt()

    def _reset_utt(self) -> None:
        self.stream.reset()
        self.decoder.reset()
        self.speaking = False
        self.silence = 0.0
        self.utt_sec = 0.0
        self.partial = ""

    def _push(self, pcm: np.ndarray) -> None:
        self.utt_sec += len(pcm) / SR
        logits = self.stream.push(pcm)
        if logits.shape[0]:
            self.decoder.push(logits)
            self.partial = self.decoder.text(final=False)

    def _close(self) -> str:
        tail = self.stream.flush()
        if tail.shape[0]:
            self.decoder.push(tail)
        text = self.decoder.text(final=True)
        self._reset_utt()
        return text

    def feed(self, chunk: np.ndarray) -> LiveUpdate:
        hp = self.cond.highpass(chunk)
        is_speech, level = self.vad.update(hp)
        x = self.cond.apply_agc(hp, is_speech=is_speech)

        if not self.speaking:
            if not is_speech:
                self._pre.append(x)
                self._pre_n += len(x)
                while self._pre_n > self.max_pre and len(self._pre) > 1:
                    self._pre_n -= len(self._pre.pop(0))
                return LiveUpdate(level, False)
            self.speaking = True
            self.silence = 0.0
            if self._pre:
                self._push(np.concatenate(self._pre))
                self._pre, self._pre_n = [], 0
        else:
            self.silence = 0.0 if is_speech else self.silence + len(x) / SR

        self._push(x)
        if self.silence >= self.pause_sec or self.utt_sec >= self.max_utt_sec:
            return LiveUpdate(level, False, "", self._close())
        return LiveUpdate(level, True, self.partial)

    def finish(self) -> str:
        """Closes the open utterance (on quit or pause) and returns its text."""
        return self._close() if self.speaking else ""
