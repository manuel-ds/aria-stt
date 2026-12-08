"""Clean terminal-native CLI for Aria-STT (live microphone dictation, file transcription, browser demo).

Usage:
    aria-stt live                      # Live terminal dictation (auto-picks latest ONNX + KenLM)
    aria-stt live --no-lm              # Live terminal dictation without KenLM (pure 12 MB ONNX)
    aria-stt live --save notes.txt     # Also append finalized lines to a file
    aria-stt transcribe audio.wav      # Transcribe one or more audio files
    aria-stt web                       # Launch the 100%-browser Web Demo
"""

from __future__ import annotations

import argparse
import io
import logging
import os
import queue
import shutil
import subprocess
import sys
import time
from contextlib import redirect_stderr
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from aria_stt.audio import SR, AdaptiveVAD, LiveAudioConditioner, StreamingLogMel
from aria_stt.transcribe import _Transcriber

# ANSI palette (clean, minimal, readable on both dark and light macOS terminals)
_RESET = "\033[0m"
_BOLD = "\033[1m"
_DIM = "\033[2m"
_CYAN = "\033[36m"
_GREEN = "\033[32m"
_RED = "\033[31m"
_CLEAR_LINE = "\r\033[2K"


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def _auto_detect_model(explicit_model: Path | None) -> Path:
    if explicit_model is not None:
        return explicit_model
    root = _repo_root()
    candidates = [
        root / "runs" / "v2_emformer" / "model_stream_int8.onnx",
        root / "runs" / "v2_emformer" / "model_int8.onnx",
        root / "runs" / "v1_final" / "model_int8.onnx",
        root / "runs" / "v1_final" / "best.safetensors",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    raise FileNotFoundError(
        "Nessun modello trovato in runs/v2_emformer o runs/v1_final. Passa esplicitamente --model <path>."
    )


def _auto_detect_lm(model_path: Path, explicit_lm: Path | None, no_lm: bool) -> Path | None:
    if no_lm:
        return None
    if explicit_lm is not None:
        return explicit_lm
    for cand in (
        model_path.parent / "lm_4gram.binary",
        model_path.parent / "lm_4gram_light.binary",
        model_path.parent / "lm_4gram.arpa",
    ):
        if cand.exists():
            return cand
    return None


def _load_engine_quiet(
    model_path: Path,
    lm_path: Path | None,
    threads: int,
    beam_width: int,
    lm_alpha: float,
    lm_beta: float,
) -> _Transcriber:
    """Initializes ONNX/PyTorch + optional KenLM while silencing noisy C++/pyctcdecode stderr logs."""
    os.environ.setdefault("ORT_LOG_SEVERITY_LEVEL", "3")
    logging.getLogger("pyctcdecode").setLevel(logging.ERROR)
    try:
        import onnxruntime as ort

        ort.set_default_logger_severity(3)
    except ImportError:
        pass
    buf = io.StringIO()
    with redirect_stderr(buf):
        return _Transcriber(
            model_path=model_path,
            device="cpu",
            threads=threads,
            lm_path=lm_path,
            beam_width=beam_width,
            lm_alpha=lm_alpha,
            lm_beta=lm_beta,
        )


def _vu_bar(rms: float, width: int = 14) -> str:
    level = min(1.0, rms * 10.0)
    filled = round(level * width)
    return f"{_GREEN}{'█' * filled}{_DIM}{'░' * (width - filled)}{_RESET}"


def _truncate_for_terminal(text: str, reserve: int = 34) -> str:
    cols = shutil.get_terminal_size((100, 24)).columns
    max_len = max(20, cols - reserve)
    if len(text) <= max_len:
        return text
    return "…" + text[-(max_len - 1) :]


def _print_status_line(rms: float, partial: str, active: bool) -> None:
    dot = f"{_RED}●{_RESET}" if active else f"{_DIM}○{_RESET}"
    bar = _vu_bar(rms)
    label = _truncate_for_terminal(partial) if partial else f"{_DIM}in ascolto…{_RESET}"
    sys.stdout.write(f"{_CLEAR_LINE}  {dot} {bar}  {_CYAN}{label}{_RESET}")
    sys.stdout.flush()


def _commit_line(text: str, dur_s: float, elapsed_ms: float, save_path: Path | None) -> None:
    text = text.strip()
    if not text:
        return
    now = datetime.now().strftime("%H:%M:%S")
    rtfx = dur_s / max(elapsed_ms / 1000.0, 1e-6)
    sys.stdout.write(
        f"{_CLEAR_LINE}  {_DIM}[{now}]{_RESET}  {_BOLD}{text}{_RESET}  "
        f"{_DIM}({dur_s:.1f}s · {elapsed_ms:.0f} ms · {rtfx:.0f}× RT){_RESET}\n"
    )
    sys.stdout.flush()
    if save_path is not None:
        with save_path.open("a", encoding="utf-8") as f:
            f.write(f"[{now}] {text}\n")


def _run_live_windowed(
    engine: _Transcriber,
    audio_q: queue.Queue[np.ndarray],
    save_path: Path | None,
    vad_rms: float,
    pause_sec: float,
    update_sec: float,
    max_utt_sec: float,
    enable_agc: bool = True,
) -> None:
    """Sliding-window live loop with adaptive speech-band VAD and 320 ms pre-roll."""
    cond = LiveAudioConditioner(enable_agc=enable_agc)
    vad = AdaptiveVAD(min_rms=vad_rms)
    chunks: list[np.ndarray] = []
    total_samples = 0
    spoke = False
    silence_s = 0.0
    last_update = 0.0
    partial_text = ""

    def infer_buffer(pcm: np.ndarray) -> tuple[str, float]:
        t0 = time.perf_counter()
        if engine.is_onnx:
            assert engine.ctc_decoder is not None
            with torch.inference_mode():
                mel, ml = engine.mel_fn(torch.from_numpy(pcm).unsqueeze(0))
            ort_logits, ort_lens = engine.ort_sess.run(None, {"mel": mel.numpy(), "mel_lengths": ml.numpy()})
            text = engine.ctc_decoder.decode_logits(torch.from_numpy(ort_logits), torch.from_numpy(ort_lens))[0]
        else:
            assert engine.model is not None and engine.ctc_decoder is not None
            with torch.inference_mode():
                mel, ml = engine.mel_fn(torch.from_numpy(pcm).unsqueeze(0))
                out = engine.model(mel, ml)
                text = engine.ctc_decoder.decode_logits(out["logits"], out["lengths"])[0]  # type: ignore[arg-type]
        return text, (time.perf_counter() - t0) * 1000.0

    try:
        while True:
            raw_chunk = audio_q.get()
            hp = cond.highpass(raw_chunk)
            is_speech, speech_rms = vad.update(hp)
            chunk = cond.apply_agc(hp, is_speech=is_speech)
            frame_s = len(chunk) / SR

            if is_speech:
                spoke = True
                silence_s = 0.0
            elif spoke:
                silence_s += frame_s

            chunks.append(chunk)
            total_samples += len(chunk)

            if not spoke:
                # Keep ~320 ms pre-roll so the first consonant is never clipped
                max_pre = int(SR * 0.32)
                while total_samples > max_pre and len(chunks) > 1:
                    total_samples -= len(chunks.pop(0))
                _print_status_line(speech_rms, "", active=False)
                continue

            utt_s = total_samples / SR
            now = time.perf_counter()
            if silence_s >= pause_sec or utt_s >= max_utt_sec:
                pcm = np.concatenate(chunks)
                text, ms = infer_buffer(pcm)
                _commit_line(text, utt_s, ms, save_path)
                chunks.clear()
                total_samples = 0
                spoke = False
                silence_s = 0.0
                partial_text = ""
                _print_status_line(speech_rms, "", active=False)
            elif now - last_update >= update_sec and utt_s >= 0.35:
                last_update = now
                pcm = np.concatenate(chunks)
                partial_text, _ = infer_buffer(pcm)
                _print_status_line(speech_rms, partial_text, active=True)
            else:
                _print_status_line(speech_rms, partial_text, active=True)
    except KeyboardInterrupt:
        if spoke and total_samples >= int(SR * 0.25):
            pcm = np.concatenate(chunks)
            text, ms = infer_buffer(pcm)
            _commit_line(text, total_samples / SR, ms, save_path)
        sys.stdout.write(f"{_CLEAR_LINE}\n  {_DIM}Sessione terminata.{_RESET}\n")
        sys.stdout.flush()


def _run_live_streaming_onnx(
    engine: _Transcriber,
    audio_q: queue.Queue[np.ndarray],
    save_path: Path | None,
    vad_rms: float,
    pause_sec: float,
    max_utt_sec: float = 20.0,
    enable_agc: bool = True,
    pre_roll_sec: float = 0.32,
) -> None:
    """True O(1) Emformer chunk-by-chunk live streaming loop for v2 (`model_stream_int8.onnx`).

    Applies stateful 70 Hz HPF + speech-gated soft AGC + adaptive speech-band VAD + 320 ms pre-roll
    so opening consonants are never clipped on voice onset.
    """
    inputs = engine.ort_sess.get_inputs()
    cache_keys = [inp.name for inp in inputs[1:]]
    win_mel = int(inputs[0].shape[1])
    right_ctx = 2 if win_mel >= 64 else 0
    step_mel = max(8, win_mel - 8 * right_ctx)

    def init_caches() -> dict[str, np.ndarray]:
        c: dict[str, np.ndarray] = {}
        for inp in inputs[1:]:
            shape = [int(d) if isinstance(d, int) and d > 0 else 1 for d in inp.shape]
            dtype = np.int64 if "int64" in inp.type else np.float32
            c[inp.name] = np.zeros(shape, dtype=dtype)
        return c

    # Untimed 1-step warm-up so the very first spoken sentence avoids cold ONNX kernel init
    warm_mel = np.zeros((1, win_mel, engine.mel_fn.n_mels), dtype=np.float32)
    engine.ort_sess.run(None, {"mel_chunk": warm_mel, **init_caches()})

    cond = LiveAudioConditioner(enable_agc=enable_agc)
    vad = AdaptiveVAD(min_rms=vad_rms)
    stream_mel = StreamingLogMel(engine.mel_fn)
    mel_ring = np.zeros((0, engine.mel_fn.n_mels), dtype=np.float32)
    caches = init_caches()
    pre_roll: list[np.ndarray] = []
    pre_roll_samples = 0
    max_pre_samples = int(SR * pre_roll_sec)
    utt_logits: list[np.ndarray] = []
    utt_infer_ms = 0.0
    utt_sec = 0.0
    spoke = False
    silence_s = 0.0
    partial_text = ""

    def reset_utt() -> None:
        nonlocal mel_ring, caches, utt_logits, utt_infer_ms, utt_sec, spoke, silence_s, partial_text
        nonlocal pre_roll, pre_roll_samples
        stream_mel.reset()
        mel_ring = np.zeros((0, engine.mel_fn.n_mels), dtype=np.float32)
        caches = init_caches()
        pre_roll = []
        pre_roll_samples = 0
        utt_logits = []
        utt_infer_ms = 0.0
        utt_sec = 0.0
        spoke = False
        silence_s = 0.0
        partial_text = ""

    def step_available(flush: bool = False) -> None:
        nonlocal mel_ring, caches, utt_infer_ms, partial_text
        if flush:
            tail = stream_mel.flush()[0].numpy()
            if tail.shape[0] > 0:
                mel_ring = np.concatenate([mel_ring, tail], axis=0)
            if mel_ring.shape[0] > 0:
                n_steps = max(1, (mel_ring.shape[0] + step_mel - 1) // step_mel)
                need = (n_steps - 1) * step_mel + win_mel
                if mel_ring.shape[0] < need:
                    pad = np.zeros((need - mel_ring.shape[0], mel_ring.shape[1]), dtype=np.float32)
                    mel_ring = np.concatenate([mel_ring, pad], axis=0)

        ran = False
        while mel_ring.shape[0] >= win_mel:
            chunk_mel = mel_ring[:win_mel][None, :, :]
            mel_ring = mel_ring[step_mel:]
            t0 = time.perf_counter()
            outs = engine.ort_sess.run(None, {"mel_chunk": chunk_mel, **caches})
            utt_infer_ms += (time.perf_counter() - t0) * 1000.0
            utt_logits.append(outs[0])
            caches = dict(zip(cache_keys, outs[1:]))
            ran = True
            if flush and mel_ring.shape[0] < win_mel:
                break

        if ran and utt_logits:
            assert engine.ctc_decoder is not None
            full = torch.from_numpy(np.concatenate(utt_logits, axis=1))
            lens = torch.tensor([full.shape[1]], dtype=torch.long)
            partial_text = engine.ctc_decoder.decode_logits(full, lens)[0]

    def push_audio(pcm: np.ndarray) -> None:
        nonlocal mel_ring, utt_sec
        if pcm.size == 0:
            return
        utt_sec += len(pcm) / SR
        new_mels = stream_mel.push(pcm)[0].numpy()
        if new_mels.shape[0] > 0:
            mel_ring = np.concatenate([mel_ring, new_mels], axis=0)

    try:
        while True:
            raw_chunk = audio_q.get()
            hp = cond.highpass(raw_chunk)
            is_speech, speech_rms = vad.update(hp)
            chunk = cond.apply_agc(hp, is_speech=is_speech)
            frame_s = len(chunk) / SR

            if not spoke:
                if is_speech:
                    spoke = True
                    silence_s = 0.0
                    # Flush 320 ms pre-roll into StreamingLogMel before the onset chunk
                    if pre_roll:
                        push_audio(np.concatenate(pre_roll))
                        pre_roll.clear()
                        pre_roll_samples = 0
                else:
                    pre_roll.append(chunk)
                    pre_roll_samples += len(chunk)
                    while pre_roll_samples > max_pre_samples and len(pre_roll) > 1:
                        pre_roll_samples -= len(pre_roll.pop(0))
                    _print_status_line(speech_rms, "", active=False)
                    continue
            else:
                if is_speech:
                    silence_s = 0.0
                else:
                    silence_s += frame_s

            push_audio(chunk)
            step_available(flush=False)

            if silence_s >= pause_sec or utt_sec >= max_utt_sec:
                step_available(flush=True)
                _commit_line(partial_text, utt_sec, utt_infer_ms, save_path)
                reset_utt()
                _print_status_line(speech_rms, "", active=False)
            else:
                _print_status_line(speech_rms, partial_text, active=True)
    except KeyboardInterrupt:
        if spoke:
            step_available(flush=True)
            _commit_line(partial_text, utt_sec, utt_infer_ms, save_path)
        sys.stdout.write(f"{_CLEAR_LINE}\n  {_DIM}Sessione terminata.{_RESET}\n")
        sys.stdout.flush()


def _cmd_live(args: argparse.Namespace) -> None:
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise SystemExit(
            "Manca `sounddevice` per catturare il microfono nel terminale. Installa con:\n"
            "  uv pip install sounddevice"
        ) from exc

    model_path = _auto_detect_model(args.model)
    lm_path = _auto_detect_lm(model_path, args.lm, args.no_lm)
    engine = _load_engine_quiet(
        model_path=model_path,
        lm_path=lm_path,
        threads=args.threads,
        beam_width=args.beam_width,
        lm_alpha=args.lm_alpha,
        lm_beta=args.lm_beta,
    )

    size_mb = model_path.stat().st_size / 1e6
    lm_label = f"KenLM ({lm_path.name})" if lm_path else "Greedy (no LM)"
    mode_label = "Emformer O(1) Streaming" if engine.is_stream_onnx else "Finestra + VAD"

    print()
    print(f"  {_BOLD}Aria-STT Live{_RESET}  ·  {_CYAN}{model_path.parent.name}/{model_path.name}{_RESET} ({size_mb:.1f} MB)")
    print(f"  {_DIM}Decoder: {lm_label}  ·  Modalità: {mode_label}  ·  Ctrl+C per uscire{_RESET}")
    if args.save:
        print(f"  {_DIM}Salvataggio attivo: {args.save}{_RESET}")
    print()

    audio_q: queue.Queue[np.ndarray] = queue.Queue()

    def callback(indata: np.ndarray, frames: int, time_info, status) -> None:
        audio_q.put(indata[:, 0].copy())

    with sd.InputStream(
        samplerate=SR,
        channels=1,
        dtype="float32",
        blocksize=int(SR * 0.08),  # 80 ms chunks
        device=args.device,
        callback=callback,
    ):
        if engine.is_stream_onnx:
            _run_live_streaming_onnx(
                engine=engine,
                audio_q=audio_q,
                save_path=args.save,
                vad_rms=args.vad_rms,
                pause_sec=args.pause_sec,
                max_utt_sec=args.max_utt_sec,
                enable_agc=not args.no_agc,
            )
        else:
            _run_live_windowed(
                engine=engine,
                audio_q=audio_q,
                save_path=args.save,
                vad_rms=args.vad_rms,
                pause_sec=args.pause_sec,
                update_sec=args.update_sec,
                max_utt_sec=args.max_utt_sec,
                enable_agc=not args.no_agc,
            )


def _cmd_transcribe(args: argparse.Namespace) -> None:
    model_path = _auto_detect_model(args.model)
    lm_path = _auto_detect_lm(model_path, args.lm, args.no_lm)
    engine = _load_engine_quiet(
        model_path=model_path,
        lm_path=lm_path,
        threads=args.threads,
        beam_width=args.beam_width,
        lm_alpha=args.lm_alpha,
        lm_beta=args.lm_beta,
    )
    for f in args.files:
        text, dur, elapsed = engine.transcribe(f)
        rtfx = dur / max(elapsed, 1e-9)
        print(f"{_DIM}{f.name} ({dur:.2f}s · {elapsed * 1000:.0f} ms · {rtfx:.0f}× RT){_RESET}")
        print(f"  {_BOLD}{text}{_RESET}")


def _cmd_web(args: argparse.Namespace) -> None:
    model_path = _auto_detect_model(args.model)
    serve_script = _repo_root() / "scripts" / "serve_demo.py"
    subprocess.run(
        [sys.executable, str(serve_script), "--model-dir", str(model_path.parent), "--port", str(args.port)],
        check=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(prog="aria-stt", description="Aria-STT Italian Speech-to-Text CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_live = sub.add_parser("live", help="Live terminal dictation from your microphone (no browser)")
    p_live.add_argument("--model", type=Path, default=None, help="Path to .onnx or .safetensors (auto-detected)")
    p_live.add_argument("--lm", type=Path, default=None, help="Optional KenLM binary/ARPA (auto-detected)")
    p_live.add_argument("--no-lm", action="store_true", help="Disable KenLM (greedy decode only)")
    p_live.add_argument("--beam-width", type=int, default=32)
    p_live.add_argument("--lm-alpha", type=float, default=0.35)
    p_live.add_argument("--lm-beta", type=float, default=1.0)
    p_live.add_argument("--threads", type=int, default=2)
    p_live.add_argument("--device", type=int, default=None, help="Input audio device index")
    p_live.add_argument("--vad-rms", type=float, default=0.006, help="Minimum speech-band VAD energy floor")
    p_live.add_argument("--no-agc", action="store_true", help="Disable soft speech-gated microphone gain leveling")
    p_live.add_argument("--pause-sec", type=float, default=0.85, help="Silence seconds to commit a sentence")
    p_live.add_argument("--update-sec", type=float, default=0.35, help="Live refresh interval (windowed mode)")
    p_live.add_argument("--max-utt-sec", type=float, default=20.0, help="Max utterance length before auto-commit")
    p_live.add_argument("--save", type=Path, default=None, help="Append finalized transcript lines to this file")
    p_live.set_defaults(func=_cmd_live)

    p_tr = sub.add_parser("transcribe", help="Transcribe one or more local audio files")
    p_tr.add_argument("files", type=Path, nargs="+")
    p_tr.add_argument("--model", type=Path, default=None, help="Path to .onnx or .safetensors (auto-detected)")
    p_tr.add_argument("--lm", type=Path, default=None, help="Optional KenLM binary/ARPA (auto-detected)")
    p_tr.add_argument("--no-lm", action="store_true", help="Disable KenLM (greedy decode only)")
    p_tr.add_argument("--beam-width", type=int, default=32)
    p_tr.add_argument("--lm-alpha", type=float, default=0.35)
    p_tr.add_argument("--lm-beta", type=float, default=1.0)
    p_tr.add_argument("--threads", type=int, default=1)
    p_tr.set_defaults(func=_cmd_transcribe)

    p_web = sub.add_parser("web", help="Start the browser-only Web Demo")
    p_web.add_argument("--model", type=Path, default=None)
    p_web.add_argument("--port", type=int, default=8765)
    p_web.set_defaults(func=_cmd_web)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
