"""The `aria-stt` command: live dictation, file transcription, models, microphones and the browser demo.

    aria-stt                          interactive: menus for dictation, files, microphone, model
    aria-stt live                     dictate with your microphone
    aria-stt transcribe FILE|DIR…     transcribe audio files (txt, srt, vtt, json)
    aria-stt models [get NAME…]       see and download the language models
    aria-stt devices                  list your microphones
    aria-stt web                      open the browser demo

When the output is not a terminal (a pipe or a file), only the transcribed text goes to stdout, so
`aria-stt live | tee notes.txt` or `aria-stt transcribe call.wav > call.txt` work as expected.
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from collections import deque
from datetime import datetime
from pathlib import Path

from rich.console import Console, Group
from rich.live import Live
from rich.markup import escape
from rich.padding import Padding
from rich.progress import BarColumn, Progress, TextColumn, TimeRemainingColumn
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from aria_stt.hub import (
    CORE_FILES,
    LM_PROFILES,
    OFFLINE_MODEL,
    SPACE_URL,
    STREAM_MODEL,
    ModelStore,
)
from aria_stt.terminal import KeyReader

ACCENT = "#38bdf8"
AUDIO_EXTS = {
    ".wav", ".flac", ".mp3", ".ogg", ".opus", ".oga", ".m4a", ".aac", ".mp4",
    ".webm", ".mkv", ".mov", ".aif", ".aiff", ".wma", ".amr", ".3gp",
}  # fmt: skip
LEVEL_BARS = "▁▂▃▄▅▆▇█"
PIP_LM = "pip install 'aria-stt[lm]'"
UV_LM = "uv tool install 'aria-stt[lm]'"


class CliError(Exception):
    """A problem to report in one friendly line, without a traceback."""


def _version() -> str:
    try:
        from importlib.metadata import version

        return version("aria-stt")
    except Exception:  # noqa: BLE001
        return "dev"


def _fmt_dur(sec: float) -> str:
    sec = max(0, round(sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _fmt_ms(sec: float) -> str:
    return f"{sec * 1000:.0f} ms" if sec < 1 else f"{sec:.1f} s"


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


# ---------------------------------------------------------------------------
# Shared: model files, language model, loading
# ---------------------------------------------------------------------------


def _lm_choice(requested: str | None, ui: Console) -> str:
    from aria_stt.ctc import kenlm_available
    from aria_stt.engine import default_lm

    lm = requested or default_lm()
    prof = LM_PROFILES.get(lm)
    if prof is not None and prof.needs_kenlm and not kenlm_available():
        hint = (
            "KenLM doesn't install on Windows: for light and max, use WSL"
            if sys.platform == "win32"
            else f"Install it with: {PIP_LM}  (or: {UV_LM})"
        )
        ui.print(f"  [yellow]The {lm} language model needs KenLM[/], which isn't installed: using 2gram.\n  [dim]{escape(hint)}[/]")
        return "2gram"
    if prof is None and not Path(lm).exists():
        raise CliError(f"--lm must be one of {', '.join(LM_PROFILES)} or an existing file, got {lm!r}")
    return lm


def _ensure_files(store: ModelStore, names: list[str], ui: Console) -> None:
    missing = store.missing(names)
    if not missing:
        return
    if store.local_dir is not None:
        raise CliError(f"missing in {store.local_dir}: {', '.join(missing)}")
    ui.print(f"  [bold]First start[/]: downloading from Hugging Face ([{ACCENT}]{store.repo_id}[/])")
    for name in missing:
        try:
            store.path(name)
        except Exception as exc:
            raise CliError(f"couldn't download {name} from {store.repo_id}: {exc}") from exc
    ui.print("  [dim]Saved in the Hugging Face cache: next starts are instant, even offline.[/]\n")
    if LM_PROFILES["2gram"].files[0] in missing:
        _kenlm_tip(ui)


def _kenlm_tip(ui: Console) -> None:
    """Shown once, with the first download of 2gram: the more accurate 4-gram models need `aria-stt[lm]`."""
    from aria_stt.ctc import kenlm_available

    if sys.platform == "win32" or kenlm_available():
        return
    ui.print(
        "  [dim]Tip: for fewer mistakes, add the 4-gram language models (light, max):[/]\n"
        f"  {escape(PIP_LM)}  [dim](or: {escape(UV_LM)})[/]\n"
    )


def _needed_files(lm: str, acoustic: str) -> list[str]:
    prof = LM_PROFILES.get(lm)
    return [*CORE_FILES, acoustic, *(prof.files if prof else ())]


def _lm_label(lm: str) -> str:
    prof = LM_PROFILES.get(lm)
    if prof is None:
        return Path(lm).name
    if lm == "off":
        return "off"
    return f"{lm} ({prof.size_mb:.0f} MB)" if prof.size_mb >= 10 else f"{lm} ({prof.size_mb:.1f} MB)"


def _load(store: ModelStore, lm: str, threads: int, live: bool, ui: Console):
    from aria_stt.engine import AcousticModel, make_decoder

    with ui.status("  Loading the model…", spinner="dots"):
        model = AcousticModel(store, threads=threads)
        if live:
            _ = model.stream
        decoder = make_decoder(lm, model.tokens, store, live=live)
    return model, decoder


# ---------------------------------------------------------------------------
# Live dictation
# ---------------------------------------------------------------------------


def copy_to_clipboard(text: str) -> bool:
    """Copies text with the system tool (pbcopy, wl-copy, xclip, xsel, clip). False if none is available."""
    candidates: list[tuple[list[str], str]] = [
        (["pbcopy"], "utf-8"),
        (["wl-copy"], "utf-8"),
        (["xclip", "-selection", "clipboard"], "utf-8"),
        (["xsel", "--clipboard", "--input"], "utf-8"),
        (["clip"], "utf-16-le"),
    ]
    for cmd, enc in candidates:
        if shutil.which(cmd[0]):
            try:
                subprocess.run(cmd, input=text.encode(enc), check=True, timeout=5)
                return True
            except (OSError, subprocess.SubprocessError):
                continue
    return False


def _two_columns(left: Text, right: Text) -> Padding:
    """`left  right` where `right` wraps under itself instead of under `left`."""
    grid = Table.grid(padding=(0, 2))
    grid.add_column(no_wrap=True)
    grid.add_column()
    grid.add_row(left, right)
    return Padding(grid, (0, 0, 0, 2))


def _level_bars(levels: deque[float], speaking: bool) -> Text:
    out = Text()
    for lv in levels:
        db = 20.0 * math.log10(lv + 1e-6)
        idx = min(len(LEVEL_BARS) - 1, max(0, round((db + 62.0) / 50.0 * (len(LEVEL_BARS) - 1))))
        out.append(LEVEL_BARS[idx], style="green" if speaking else "dim")
    return out


class _LiveView:
    """What's drawn at the bottom of the terminal while dictating: the open line and a status bar."""

    def __init__(self) -> None:
        self.levels: deque[float] = deque([0.0] * 6, maxlen=6)
        self.partial = ""
        self.speaking = False
        self.paused = False
        self.lines: list[str] = []
        self.started = time.monotonic()
        self.flash: tuple[str, float] | None = None
        self.mic = ""
        self.hint = "space pause · c copy · q quit"

    def words(self) -> int:
        return sum(len(t.split()) for t in self.lines)

    def render(self) -> Group:
        if self.paused:
            top = Text("  ❚❚ paused — press space to go on", style="yellow")
        elif self.partial:
            top = _two_columns(Text("●", style="red"), Text(self.partial + "…", style="italic"))
        else:
            top = Text("  ○ listening…", style="dim")
        state = "paused" if self.paused else ("hearing you" if self.speaking else "listening")
        left = Text("  ")
        left.append_text(_level_bars(self.levels, self.speaking and not self.paused))
        left.append(f"  {state} · {_plural(len(self.lines), 'line')} · {_plural(self.words(), 'word')}", style="dim")
        left.append(f" · {_fmt_dur(time.monotonic() - self.started)}", style="dim")
        if self.mic:
            left.append(f" · {self.mic}", style="dim")
        if self.flash and time.monotonic() < self.flash[1]:
            left.append(f"   {self.flash[0]}", style=f"bold {ACCENT}")
        right = Text(self.hint + "  ", style="dim")
        bar = Table.grid(expand=True)
        bar.add_column(ratio=1, no_wrap=True, overflow="ellipsis")
        bar.add_column(justify="right", no_wrap=True)
        bar.add_row(left, right)
        return Group(top, Rule(style="dim"), bar)


def _open_microphone(spec: str | None, ui: Console):
    """`--device` (index or part of the name), else the one chosen in `aria-stt`, else the system default."""
    try:
        from aria_stt.microphone import Microphone, find_input, list_inputs
    except OSError as exc:  # PortAudio missing (Linux)
        raise CliError(f"can't use the microphone: {exc}. On Linux install PortAudio (e.g. apt install libportaudio2)")
    from aria_stt.settings import Settings

    devices = list_inputs()
    if not devices:
        raise CliError("no microphone found")
    if spec is not None:
        device = find_input(spec, devices)
        if device is None:
            raise CliError(f"no microphone matches {spec!r}: see the list with `aria-stt devices`")
    else:
        remembered = Settings.load().microphone
        device = find_input(remembered, devices) if remembered else None
        if remembered and device is None:
            ui.print(f"  [dim]{escape(remembered)} is not connected: using the system default[/]")
    try:
        return Microphone(device).start()
    except Exception as exc:
        raise CliError(f"can't open the microphone ({exc}); check the system microphone permission") from exc


def run_dictation(
    ui: Console, rec, mic, keys, save: Path | None = None, hint: str | None = None
) -> _LiveView:
    """Dictation in the terminal: committed lines scroll up, the open line and a status bar stay at the bottom.

    Keys: space pauses, c copies, q/Esc ends. Follows the microphone when it changes or disappears.
    Returns the view (its `lines` are the text); Ctrl+C ends it too.
    """
    view = _LiveView()
    view.mic = mic.name
    view.hint = hint or view.hint
    checked = time.monotonic()

    def commit(text: str, live: Live | _PrintOnly) -> None:
        text = text.strip()
        if not text:
            return
        view.lines.append(text)
        if save is not None:
            with save.open("a", encoding="utf-8") as f:
                f.write(text + "\n")
        live.console.print(_two_columns(Text(datetime.now().strftime("%H:%M:%S"), style="dim"), Text(text)))

    def follow_microphone(live: Live) -> None:
        nonlocal checked
        now = time.monotonic()
        if now - checked < 1.0:
            return
        checked = now
        if not mic.changed():
            return
        commit(rec.finish(), live)
        name = mic.reopen()
        if name != view.mic:
            view.mic = name
            view.flash = ("microphone changed", time.monotonic() + 3.0)
            note = Text(f"── microphone: {name} ──", style="dim italic")
            live.console.print(_two_columns(Text(datetime.now().strftime("%H:%M:%S"), style="dim"), note))

    try:
        with Live(view.render(), console=ui, refresh_per_second=15, transient=True) as live:
            while True:
                key = keys.read(0)
                if key in ("q", "Q", "esc"):
                    break
                if key == " ":
                    view.paused = not view.paused
                    if view.paused:
                        commit(rec.finish(), live)
                        view.partial, view.speaking = "", False
                elif key in ("c", "C"):
                    ok = copy_to_clipboard("\n".join(view.lines))
                    view.flash = ("copied" if ok else "no clipboard tool found", time.monotonic() + 1.5)
                follow_microphone(live)
                chunk = mic.read(0.05)
                if chunk is None or view.paused:
                    live.update(view.render())
                    continue
                upd = rec.feed(chunk)
                view.levels.append(upd.level)
                view.speaking, view.partial = upd.speaking, upd.partial
                if upd.committed:
                    commit(upd.committed, live)
                live.update(view.render())
            commit(rec.finish(), live)
    except KeyboardInterrupt:
        commit(rec.finish(), _PrintOnly(ui))
    return view


def dictation_summary(ui: Console, view: _LiveView, copy: bool = True) -> None:
    if not view.lines:
        ui.print("  [dim]No speech heard.[/]")
        return
    copied = copy and copy_to_clipboard("\n".join(view.lines))
    took = _fmt_dur(time.monotonic() - view.started)
    summary = f"  [green]✓[/] {_plural(len(view.lines), 'line')} · {_plural(view.words(), 'word')} · {took}"
    ui.print(summary + (" · copied to the clipboard" if copied else ""))


def cmd_live(args: argparse.Namespace) -> int:
    plain = args.plain or not sys.stdout.isatty()
    ui = Console(stderr=plain, highlight=False)
    if args.save is not None and not args.save.parent.is_dir():
        raise CliError(f"can't save to {args.save}: the folder {args.save.parent} doesn't exist")
    store = ModelStore(args.model_dir)
    lm = _lm_choice(args.lm, ui)
    _ensure_files(store, _needed_files(lm, STREAM_MODEL), ui)
    model, decoder = _load(store, lm, args.threads, live=True, ui=ui)

    from aria_stt.engine import LiveRecognizer

    rec = LiveRecognizer(model, decoder, pause_sec=args.pause_sec, max_utt_sec=args.max_utt_sec, agc=not args.no_agc)
    mic = _open_microphone(args.device, ui)
    ui.print(
        f"\n  [bold {ACCENT}]Aria-stt live[/] · {escape(mic.name)} · language model: {_lm_label(lm)}"
        + ("" if plain else "\n")
    )
    try:
        if plain:  # a pipe or a file: only the text, one line per utterance
            name = mic.name
            while True:
                chunk = mic.read(0.1)
                if chunk is not None:
                    upd = rec.feed(chunk)
                    if upd.committed and upd.committed.strip():
                        text = upd.committed.strip()
                        print(text, flush=True)
                        if args.save is not None:
                            with args.save.open("a", encoding="utf-8") as f:
                                f.write(text + "\n")
                if mic.changed():
                    name = mic.reopen()
                    ui.print(f"  [dim]microphone: {escape(name)}[/]")
        with KeyReader() as keys:
            view = run_dictation(ui, rec, mic, keys, save=args.save)
    except KeyboardInterrupt:
        if plain:
            return 0
        raise
    finally:
        mic.stop()

    dictation_summary(ui, view, copy=not args.no_copy)
    if args.save is not None and view.lines:
        ui.print(f"    [dim]saved to {escape(str(args.save))}[/]")
    ui.print()
    return 0


class _PrintOnly:
    """Stand-in for `Live` after Ctrl+C: committed lines are printed directly."""

    def __init__(self, console: Console) -> None:
        self.console = console


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------


def _expand_inputs(inputs: list[Path]) -> list[Path]:
    files: list[Path] = []
    for p in inputs:
        if p.is_dir():
            files.extend(sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in AUDIO_EXTS))
        elif p.is_file():
            files.append(p)
        else:
            raise CliError(f"no such file or folder: {p}")
    return files


def transcribe_with_progress(wav, name: str, model, decoder, ui: Console, show: bool = True):
    """Segments of `wav`; files longer than 30 s get a progress bar (removed when done)."""
    from aria_stt.engine import SR, transcribe_audio

    dur = len(wav) / SR
    if not show or dur <= 30:
        return transcribe_audio(wav, model, decoder)
    with Progress(
        TextColumn(f"  {escape(name)}"),
        TextColumn(f"[dim]{_fmt_dur(dur)}[/]"),
        BarColumn(bar_width=28, complete_style=ACCENT),
        TextColumn("{task.percentage:>3.0f}%"),
        TimeRemainingColumn(),
        console=ui,
        transient=True,
    ) as bar:
        task = bar.add_task("", total=dur)
        return transcribe_audio(wav, model, decoder, progress=lambda s: bar.update(task, completed=s))


def print_transcript(ui: Console, name: str, dur: float, took: float, text: str) -> None:
    speed = f"{dur / max(took, 1e-6):.0f}× real time"
    ui.print(f"\n  [bold]{escape(name)}[/] [dim]· {_fmt_dur(dur)} · {_fmt_ms(took)} ({speed})[/]\n")
    if text:
        for line in text.split("\n"):
            ui.print(Padding(Text(line), (0, 0, 0, 2)))
    else:
        ui.print("  [dim](no speech)[/]")


def cmd_transcribe(args: argparse.Namespace) -> int:
    from aria_stt.dsp import AudioLoadError, load_audio
    from aria_stt.engine import SR
    from aria_stt.formats import WRITERS, to_json

    plain = args.plain or not sys.stdout.isatty()
    ui = Console(stderr=plain, highlight=False)
    files = _expand_inputs(args.inputs)
    if not files:
        raise CliError("no audio files found")
    formats = [f for f in ("txt", "srt", "vtt", "json") if getattr(args, f)]
    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)

    store = ModelStore(args.model_dir)
    lm = _lm_choice(args.lm, ui)
    _ensure_files(store, _needed_files(lm, OFFLINE_MODEL), ui)
    model, decoder = _load(store, lm, args.threads, live=False, ui=ui)

    failures = 0
    for idx, path in enumerate(files):
        try:
            wav = load_audio(path)
        except AudioLoadError as exc:
            ui.print(f"  [red]✗[/] {escape(str(exc))}")
            failures += 1
            continue
        dur = len(wav) / SR
        t0 = time.perf_counter()
        segments = transcribe_with_progress(wav, path.name, model, decoder, ui, show=not plain)
        took = time.perf_counter() - t0
        speed = f"{dur / max(took, 1e-6):.0f}× real time"
        text = "\n".join(s.text for s in segments)

        if formats:
            out_base = (args.out_dir or path.parent) / path.stem
            written = []
            for fmt in formats:
                out = out_base.with_suffix(f".{fmt}")
                if fmt == "json":
                    out.write_text(to_json(segments, file=path.name, duration=round(dur, 2), language_model=lm), "utf-8")
                else:
                    out.write_text(WRITERS[fmt](segments), encoding="utf-8")
                written.append(out.name)
            ui.print(
                f"  [green]✓[/] {escape(path.name)} [dim]· {_fmt_dur(dur)} · {_fmt_ms(took)} ({speed})[/]"
                f"  → {', '.join(written)}"
            )
        elif plain:
            if len(files) > 1:
                print(f"{'' if idx == 0 else chr(10)}# {path.name}")
            print(text or "", flush=True)
        else:
            print_transcript(ui, path.name, dur, took, text)
    if not plain and not formats:
        ui.print()
    return 1 if failures else 0


# ---------------------------------------------------------------------------
# Models, devices, web
# ---------------------------------------------------------------------------


def cmd_models(args: argparse.Namespace) -> int:
    from aria_stt.ctc import kenlm_available
    from aria_stt.engine import default_lm

    ui = Console(highlight=False)
    store = ModelStore(args.model_dir)

    if args.action == "get":
        names = args.names or ["light"]
        wanted: list[str] = [*CORE_FILES, STREAM_MODEL, OFFLINE_MODEL]
        for n in names:
            if n == "all":
                wanted += [f for p in LM_PROFILES.values() for f in p.files]
            elif n in LM_PROFILES:
                wanted += list(LM_PROFILES[n].files)
            else:
                raise CliError(f"unknown model {n!r}: choose from {', '.join(LM_PROFILES)} or all")
        wanted = list(dict.fromkeys(wanted))
        if not store.missing(wanted):
            ui.print("  [green]✓[/] already downloaded")
            return 0
        _ensure_files(store, wanted, ui)
        ui.print("  [green]✓[/] done")
        return 0

    def mark(names: tuple[str, ...] | list[str]) -> Text:
        return Text("✓ ready", style="green") if not store.missing(list(names)) else Text("not downloaded", style="dim")

    ui.print(f"\n  [bold {ACCENT}]Aria-stt models[/] [dim]· from {escape(store.source)}[/]\n")
    ac = Table(box=None, padding=(0, 2), pad_edge=False, header_style="bold")
    ac.add_column("Acoustic model")
    ac.add_column("used for")
    ac.add_column("size", justify="right")
    ac.add_column("")
    ac.add_row(STREAM_MODEL, "live dictation", "12.1 MB", mark([STREAM_MODEL]))
    ac.add_row(OFFLINE_MODEL, "files", "12.3 MB", mark([OFFLINE_MODEL]))
    ui.print(Padding(ac, (0, 0, 0, 2)))
    ui.print()

    default = default_lm()
    lmt = Table(box=None, padding=(0, 2), pad_edge=False, header_style="bold")
    lmt.add_column("Language model (--lm)")
    lmt.add_column("size", justify="right")
    lmt.add_column("word errors, FLEURS")
    lmt.add_column("")
    for name, p in LM_PROFILES.items():
        label = Text(name)
        if name == default:
            label.append("  default", style=ACCENT)
        size = "–" if p.size_mb == 0 else (f"{p.size_mb:.1f} MB" if p.size_mb < 10 else f"{p.size_mb:.0f} MB")
        errs = f"{p.fleurs_files:4.1f}% files" + (f" · {p.fleurs_live:4.1f}% live" if p.fleurs_live else "")
        if name == "off":
            status = Text("built in", style="dim")
        elif p.needs_kenlm and not kenlm_available():
            status = Text("needs aria-stt[lm]", style="yellow")
        elif store.missing(list(p.files)):
            status = Text(f"get it: aria-stt models get {name}", style="dim")
        else:
            status = mark(list(p.files))
        lmt.add_row(label, size, errs, status)
    ui.print(Padding(lmt, (0, 0, 0, 2)))
    ui.print(
        "\n  [dim]Word errors: % of words wrong on FLEURS (703 read sentences), lower is better.\n"
        "  The language model only helps choose the words: the 12 MB network that listens is the same.[/]\n"
    )
    return 0


def _device_hint(devices: list) -> str:
    """A short word that picks exactly one non-default microphone (falls back to its index)."""
    names = [d.name.lower() for d in devices]
    for d in devices:
        if d.is_default:
            continue
        for word in d.name.lower().split():
            if len(word) >= 3 and sum(word in n for n in names) == 1:
                return word
        return str(d.index)
    return str(devices[0].index)


def cmd_devices(args: argparse.Namespace) -> int:
    try:
        from aria_stt.microphone import list_inputs
    except OSError as exc:
        raise CliError(f"can't use the microphone: {exc}") from exc
    from aria_stt.settings import Settings

    ui = Console(highlight=False)
    devices = list_inputs()
    if not devices:
        raise CliError("no microphones found")
    chosen = Settings.load().microphone
    ui.print(f"\n  [bold {ACCENT}]Microphones[/]\n")
    for d in devices:
        dot = "[green]●[/]" if d.is_default else " "
        notes = [n for n, on in (("system default", d.is_default), ("your choice", d.name == chosen)) if on]
        tail = f"  [dim]({', '.join(notes)})[/]" if notes else ""
        ui.print(f"  {dot} {d.index:>2}  {escape(d.name)}{tail}")
    ui.print(f"\n  [dim]Use one with: aria-stt live --device {escape(_device_hint(devices))}[/]")
    ui.print("  [dim]or choose it once: aria-stt → Microphone[/]\n")
    return 0


def cmd_web(args: argparse.Namespace) -> int:
    ui = Console(highlight=False)
    root = Path(__file__).resolve().parents[2]
    server = root / "scripts" / "serve_demo.py"
    store = ModelStore(args.model_dir)
    if not server.exists() or store.local_dir is None:
        ui.print(f"  Opening the browser demo: [link={SPACE_URL}]{SPACE_URL}[/]")
        webbrowser.open(SPACE_URL)
        return 0
    url = f"http://127.0.0.1:{args.port}"
    ui.print(f"\n  [bold {ACCENT}]Aria-stt web demo[/] · {url}  [dim](Ctrl+C to stop)[/]\n")
    threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    try:
        subprocess.run(
            [sys.executable, str(server), "--model-dir", str(store.local_dir), "--port", str(args.port)], check=False
        )
    except KeyboardInterrupt:
        pass
    return 0


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _welcome() -> None:
    ui = Console(highlight=False)
    ui.print(f"\n  [bold {ACCENT}]Aria-stt[/] · Italian speech to text, on your device  [dim]v{_version()}[/]")
    ui.print("  [dim]12 MB model · your voice never leaves your computer[/]\n")
    rows = [
        ("aria-stt", "interactive mode (in a terminal)"),
        ("aria-stt live", "dictate with your microphone"),
        ("aria-stt transcribe FILE…", "transcribe audio files (txt, srt, vtt, json)"),
        ("aria-stt models", "see and download the language models"),
        ("aria-stt devices", "list your microphones"),
        ("aria-stt web", "open the browser demo"),
    ]
    for cmd, what in rows:
        ui.print(f"  [bold]{cmd:<28}[/]{what}")
    ui.print("\n  [dim]Add --help to any command for its options.[/]\n")


def _add_model_args(p: argparse.ArgumentParser, threads: int) -> None:
    p.add_argument(
        "--lm",
        default=None,
        metavar="NAME",
        help="language model: off, 2gram, light, max, or a file (default: light with aria-stt[lm], else 2gram)",
    )
    p.add_argument("--model-dir", type=Path, default=None, help="use model files from this folder")
    p.add_argument("--threads", type=int, default=threads, help=f"CPU threads (default: {threads})")
    p.add_argument("--plain", action="store_true", help="print only the text, no colors (automatic in pipes)")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="aria-stt", description="Italian speech to text, on your device.")
    p.add_argument("--version", action="version", version=f"aria-stt {_version()}")
    sub = p.add_subparsers(dest="cmd")

    live = sub.add_parser("live", help="dictate with your microphone")
    _add_model_args(live, threads=2)
    live.add_argument(
        "--device", default=None, help="microphone: index or part of its name (default: the one chosen in `aria-stt`)"
    )
    live.add_argument("--save", type=Path, default=None, metavar="FILE", help="also append each line to FILE")
    live.add_argument("--no-copy", action="store_true", help="don't copy the text to the clipboard on exit")
    live.add_argument("--pause-sec", type=float, default=0.85, help="silence that ends a line (default: 0.85)")
    live.add_argument("--max-utt-sec", type=float, default=20.0, help=argparse.SUPPRESS)
    live.add_argument("--no-agc", action="store_true", help="don't level the microphone volume")
    live.set_defaults(func=cmd_live)

    tr = sub.add_parser("transcribe", help="transcribe audio files or folders")
    tr.add_argument("inputs", type=Path, nargs="+", metavar="FILE|DIR")
    _add_model_args(tr, threads=2)
    for fmt, what in (("txt", "plain text"), ("srt", "SRT subtitles"), ("vtt", "WebVTT subtitles"), ("json", "JSON")):
        tr.add_argument(f"--{fmt}", action="store_true", help=f"write {what} next to each file")
    tr.add_argument("--out-dir", type=Path, default=None, metavar="DIR", help="write the files here instead")
    tr.set_defaults(func=cmd_transcribe)

    mo = sub.add_parser("models", help="see and download the language models")
    mo.add_argument("action", nargs="?", choices=["list", "get"], default="list")
    mo.add_argument("names", nargs="*", help="with get: off, 2gram, light, max or all (default: light)")
    mo.add_argument("--model-dir", type=Path, default=None, help=argparse.SUPPRESS)
    mo.set_defaults(func=cmd_models)

    de = sub.add_parser("devices", help="list your microphones")
    de.set_defaults(func=cmd_devices)

    app = sub.add_parser("app", help="the interactive mode (what `aria-stt` alone opens)")
    app.add_argument("--model-dir", type=Path, default=None, help=argparse.SUPPRESS)
    app.set_defaults(func=cmd_app)

    web = sub.add_parser("web", help="open the browser demo")
    web.add_argument("--port", type=int, default=8765)
    web.add_argument("--model-dir", type=Path, default=None, help=argparse.SUPPRESS)
    web.set_defaults(func=cmd_web)
    return p


def cmd_app(args: argparse.Namespace) -> int:
    from aria_stt.interactive import run_interactive

    return run_interactive(args.model_dir)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd is None:
        if sys.stdin.isatty() and sys.stdout.isatty():
            from aria_stt.interactive import run_interactive

            return run_interactive()
        _welcome()
        return 0
    try:
        return int(args.func(args) or 0)
    except CliError as exc:
        Console(stderr=True, highlight=False).print(f"  [red]error:[/] {escape(str(exc))}")
        return 1
    except KeyboardInterrupt:
        Console(stderr=True).print("  [dim]stopped[/]")
        return 130


if __name__ == "__main__":
    sys.exit(main())
