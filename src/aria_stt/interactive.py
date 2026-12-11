"""`aria-stt` with no arguments, in a terminal: the same tool, navigable with the keyboard.

It stays in the terminal's own flow, like any command: a short menu (↑↓, Enter, Esc) is drawn at the
bottom and disappears once you choose; what you dictate or transcribe is printed above and stays in the
scrollback. Choices (microphone, language model) are remembered in settings.json.
"""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rich.console import Console, Group, RenderableType
from rich.live import Live
from rich.markup import escape
from rich.padding import Padding
from rich.table import Table
from rich.text import Text

from aria_stt.cli import (
    ACCENT,
    AUDIO_EXTS,
    CliError,
    _ensure_files,
    _level_bars,
    _lm_label,
    _needed_files,
    _plural,
    _version,
    copy_to_clipboard,
    dictation_summary,
    print_transcript,
    run_dictation,
    transcribe_with_progress,
)
from aria_stt.hub import LM_PROFILES, OFFLINE_MODEL, STREAM_MODEL, ModelStore
from aria_stt.settings import Settings
from aria_stt.terminal import KeyReader

MENU_HINT = "↑↓ choose · enter select · esc back"


# ---------------------------------------------------------------------------
# A menu
# ---------------------------------------------------------------------------


@dataclass
class Choice:
    key: str
    label: str
    detail: str = ""
    note: str = ""
    note_style: str = "dim"


def _menu(choices: list[Choice], index: int, first: int = 0, rows: int | None = None) -> RenderableType:
    grid = Table.grid(padding=(0, 3))
    grid.add_column(no_wrap=True)
    grid.add_column(no_wrap=True, overflow="ellipsis")
    grid.add_column(no_wrap=True)
    shown = choices[first : first + rows] if rows else choices
    for i, c in enumerate(shown, start=first):
        on = i == index
        label = Text.assemble(("❯ " if on else "  ", f"bold {ACCENT}"), (c.label, f"bold {ACCENT}" if on else ""))
        grid.add_row(label, Text(c.detail, style="" if on else "dim"), Text(c.note, style=c.note_style))
    return Padding(grid, (0, 0, 0, 2))


def select(
    ui: Console,
    keys,
    choices: list[Choice],
    index: int = 0,
    title: RenderableType | None = None,
    hint: str = MENU_HINT,
    below: Callable[[], RenderableType | None] | None = None,
    on_move: Callable[[Choice], None] | None = None,
    fps: float = 0,
    extra_keys: tuple[str, ...] = (),
) -> Choice | None:
    """Draws the menu until Enter (the choice), Esc (None) or one of `extra_keys` (Choice(key="key:<k>"))."""
    index = max(0, min(index, len(choices) - 1))

    def render() -> RenderableType:
        parts: list[RenderableType] = []
        if title is not None:
            parts += [title, Text("")]
        parts.append(_menu(choices, index))
        extra = below() if below else None
        if extra is not None:
            parts += [Text(""), extra]
        parts += [Text(""), Text("  " + hint, style="dim")]
        return Group(*parts)

    if on_move:
        on_move(choices[index])
    with Live(render(), console=ui, auto_refresh=False, transient=True) as live:
        while True:
            key = keys.read(1 / fps if fps else 0.25)
            if key is None:
                if fps:
                    live.update(render(), refresh=True)
                continue
            if key in ("up", "k"):
                index = (index - 1) % len(choices)
            elif key in ("down", "j", "tab"):
                index = (index + 1) % len(choices)
            elif key.isdigit() and 1 <= int(key) <= len(choices):
                index = int(key) - 1
            elif key == "enter":
                return choices[index]
            elif key in ("esc", "q"):
                return None
            elif key in extra_keys:
                return Choice(key=f"key:{key}", label="")
            else:
                continue
            if on_move:
                on_move(choices[index])
            live.update(render(), refresh=True)


# ---------------------------------------------------------------------------
# Picking a file or a folder: type a path, with suggestions
# ---------------------------------------------------------------------------


@dataclass
class _Entry:
    label: str
    path: Path
    detail: str = ""
    is_dir: bool = False
    whole: bool = False  # "this folder": all its audio files


def _clean(text: str) -> str:
    """A typed, pasted or dragged path: quotes and backslash-escaped spaces removed."""
    t = text.strip()
    if len(t) >= 2 and t[0] == t[-1] and t[0] in "'\"":
        t = t[1:-1]
    return t.replace("\\ ", " ")


def _resolve(text: str, cwd: Path) -> Path:
    p = Path(os.path.expanduser(_clean(text)))
    return p if p.is_absolute() else cwd / p


def _shown(path: Path, cwd: Path) -> str:
    """How a path is written in the input line: relative to the current folder, else from ~."""
    for base, prefix in ((cwd, ""), (Path.home(), "~/")):
        try:
            rel = path.relative_to(base)
        except ValueError:
            continue
        return prefix + ("" if str(rel) == "." else str(rel))
    return str(path)


def _duration(path: Path, cache: dict[Path, str]) -> str:
    if path not in cache:
        try:
            import soundfile as sf

            cache[path] = _fmt_short(sf.info(str(path)).duration)
        except Exception:  # noqa: BLE001 - formats soundfile can't read (m4a…) still work via ffmpeg
            cache[path] = ""
    return cache[path]


def _fmt_short(sec: float) -> str:
    sec = round(sec)
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}" if sec >= 3600 else f"{sec // 60}:{sec % 60:02d}"


def _audio_in(folder: Path) -> list[Path]:
    try:
        return sorted(
            p for p in folder.iterdir() if not p.name.startswith(".") and p.is_file() and p.suffix.lower() in AUDIO_EXTS
        )
    except OSError:
        return []


def path_entries(text: str, cwd: Path, cache: dict[Path, str] | None = None) -> list[_Entry]:
    """Suggestions for what has been typed: audio files and folders, the folder itself first."""
    cache = {} if cache is None else cache
    t = _clean(text)
    if t in ("", "~") or t.endswith(("/", os.sep)):
        folder, prefix = (_resolve(t + ("/" if t == "~" else ""), cwd) if t else cwd), ""
    else:
        p = _resolve(t, cwd)
        folder, prefix = p.parent, p.name
    try:
        items = sorted(folder.iterdir(), key=lambda p: p.name.lower())
    except OSError:
        return []
    hidden = prefix.startswith(".")
    items = [p for p in items if hidden or not p.name.startswith(".")]
    if prefix:
        starts = [p for p in items if p.name.lower().startswith(prefix.lower())]
        items = starts or [p for p in items if prefix.lower() in p.name.lower()]
    audio: list[_Entry] = []
    dirs: list[_Entry] = []
    for p in items:
        try:
            is_dir = p.is_dir()
        except OSError:
            continue
        if is_dir:
            dirs.append(_Entry(p.name + "/", p, is_dir=True))
        elif p.suffix.lower() in AUDIO_EXTS:
            audio.append(_Entry(p.name, p, _duration(p, cache)))
    whole = []
    if not prefix and audio:
        label = "this folder" if folder == cwd else f"all of {folder.name}/"
        whole = [_Entry(label, folder, _plural(len(audio), "audio file"), is_dir=True, whole=True)]
    return whole + audio + dirs


def ask_path(
    ui: Console,
    keys,
    cwd: Path,
    title: RenderableType | None = None,
    rows: int = 8,
) -> list[Path] | None:
    """Type (or drop) a file or a folder; ↑↓ pick a suggestion, Tab completes, Enter opens. Esc = None."""
    text = ""
    index = 0
    cache: dict[Path, str] = {}
    message = ""

    def render(entries: list[_Entry]) -> RenderableType:
        line = Text.assemble(("  ", ""), ("path ", "dim"), (text, "bold"), (" ", "reverse"))
        if not text:
            line.append("  type a path or pick below", style="dim")
        parts: list[RenderableType] = [title, Text(""), line, Text("")] if title is not None else [line, Text("")]
        if entries:
            first = max(0, min(index - rows // 2, len(entries) - rows))
            parts.append(_menu([Choice(e.label, e.label, e.detail) for e in entries], index, first, rows))
            more = len(entries) - first - rows
            if more > 0:
                parts.append(Text(f"    … {more} more", style="dim"))
        else:
            parts.append(Text("    no audio files or folders here", style="dim"))
        if message:
            parts += [Text(""), Text("  " + message, style="yellow")]
        parts += [Text(""), Text("  ↑↓ choose · tab complete · enter open · esc back", style="dim")]
        return Group(*parts)

    entries = path_entries(text, cwd, cache)
    with Live(render(entries), console=ui, auto_refresh=False, transient=True) as live:
        while True:
            key = keys.read(0.25)
            if key is None:
                continue
            message = ""
            chosen = entries[index] if entries else None
            if key == "esc":
                return None
            if key == "up":
                index = max(0, index - 1)
            elif key == "down":
                index = min(len(entries) - 1, index + 1) if entries else 0
            elif key in ("tab", "enter") and chosen is not None and (key == "tab" or (chosen.is_dir and not chosen.whole)):
                if not chosen.whole:
                    text = _shown(chosen.path, cwd) + ("/" if chosen.is_dir else "")
                    index = 0
            elif key == "enter":
                if chosen is not None:
                    files = _audio_in(chosen.path) if chosen.whole else [chosen.path]
                    if files:
                        return files
                target = _resolve(text, cwd) if text else None
                if target is not None and target.is_file():
                    return [target]
                message = "no audio file chosen"
            elif key == "backspace":
                text = text[:-1]
                index = 0
            elif key == "ctrl+u":
                text, index = "", 0
            elif len(key) == 1:
                text += key
                index = 0
            else:
                continue
            entries = path_entries(text, cwd, cache)
            index = min(index, max(0, len(entries) - 1))
            live.update(render(entries), refresh=True)


# ---------------------------------------------------------------------------
# Microphone level preview (for the microphone menu)
# ---------------------------------------------------------------------------


class _Meter:
    """Listens to the highlighted microphone in the background and draws its level."""

    def __init__(self, mic_factory: Callable) -> None:
        self.mic_factory = mic_factory
        self.levels: deque[float] = deque([0.0] * 24, maxlen=24)
        self.name = ""
        self.error = ""
        self._want = None
        self._changed = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def watch(self, device) -> None:
        self._want = device
        self._changed.set()

    def _run(self) -> None:
        mic = None
        while not self._stop.is_set():
            if self._changed.is_set():
                self._changed.clear()
                if mic is not None:
                    mic.stop()
                    mic = None
                time.sleep(0.15)  # moving quickly through the list: open only where it stops
                if self._changed.is_set():
                    continue
                try:
                    mic = self.mic_factory(self._want).start()
                    self.name, self.error = mic.name, ""
                    self.levels.extend([0.0] * self.levels.maxlen)
                except Exception as exc:  # noqa: BLE001
                    mic, self.error = None, str(exc)
            if mic is None:
                time.sleep(0.05)
                continue
            chunk = mic.read(0.05)
            if chunk is not None:
                self.levels.append(float(np.sqrt(np.mean(chunk * chunk))))
        if mic is not None:
            mic.stop()

    def render(self) -> RenderableType:
        if self.error:
            return Text(f"  can't open it: {self.error}", style="red")
        line = Text("  ")
        line.append_text(_level_bars(self.levels, True))
        line.append(f"  {self.name}", style="dim")
        return line

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)


# ---------------------------------------------------------------------------
# The session
# ---------------------------------------------------------------------------


def _real_mic(device):
    from aria_stt.microphone import Microphone

    return Microphone(device)


def _real_list_inputs(refresh: bool = False):
    from aria_stt.microphone import list_inputs

    return list_inputs(refresh)


def _lm_summary(name: str) -> str:
    p = LM_PROFILES[name]
    return f"{_lm_label(name).replace(' (', ' · ').rstrip(')')} · {p.fleurs_files:.1f}% errors"


class Session:
    def __init__(
        self,
        ui: Console,
        keys,
        store: ModelStore | None = None,
        settings: Settings | None = None,
        settings_file: Path | None = None,
        mic_factory: Callable | None = None,
        list_inputs: Callable | None = None,
        cwd: Path | None = None,
    ) -> None:
        self.ui = ui
        self.keys = keys
        self.store = store or ModelStore()
        self.settings_file = settings_file
        self.settings = settings or Settings.load(settings_file)
        self.mic_factory = mic_factory or _real_mic
        self.list_inputs = list_inputs or _real_list_inputs
        self.cwd = cwd or Path.cwd()
        self._model = None
        self._decoders: dict[tuple[str, bool], object] = {}

    # -- state -----------------------------------------------------------------

    @property
    def lm(self) -> str:
        from aria_stt.ctc import kenlm_available
        from aria_stt.engine import default_lm

        lm = self.settings.lm if self.settings.lm in LM_PROFILES else default_lm()
        return "2gram" if LM_PROFILES[lm].needs_kenlm and not kenlm_available() else lm

    def microphone_device(self):
        """The remembered microphone if it is connected, else None (the system default)."""
        if not self.settings.microphone:
            return None
        from aria_stt.microphone import find_input

        try:
            return find_input(self.settings.microphone, self.list_inputs(False))
        except Exception:  # noqa: BLE001
            return None

    def model_and_decoder(self, lm: str, live: bool):
        from aria_stt.engine import AcousticModel, make_decoder

        _ensure_files(self.store, _needed_files(lm, STREAM_MODEL if live else OFFLINE_MODEL), self.ui)
        key = (lm, live)
        if self._model is None or key not in self._decoders:
            with self.ui.status("  Loading the model…", spinner="dots"):
                if self._model is None:
                    self._model = AcousticModel(self.store, threads=2)
                _ = self._model.stream if live else self._model.offline
                self._decoders[key] = make_decoder(lm, self._model.tokens, self.store, live=live)
        return self._model, self._decoders[key]

    # -- home ------------------------------------------------------------------

    def run(self) -> int:
        ui = self.ui
        ui.print(f"\n  [bold {ACCENT}]Aria-stt[/] · Italian speech to text, on your device  [dim]v{_version()}[/]")
        ui.print("  [dim]12 MB model · your voice never leaves your computer[/]\n")
        actions = {
            "dictate": self.dictate,
            "transcribe": self.transcribe,
            "microphone": self.microphone,
            "lm": self.language_model,
        }
        index = 0
        while True:
            choices = [
                Choice("dictate", "Dictate", "live, from your microphone"),
                Choice("transcribe", "Transcribe", "an audio file or a folder"),
                Choice("microphone", "Microphone", self.settings.microphone or "system default"),
                Choice("lm", "Language model", _lm_summary(self.lm)),
                Choice("quit", "Quit"),
            ]
            choice = select(ui, self.keys, choices, index, hint="↑↓ choose · enter select · esc quit")
            if choice is None or choice.key == "quit":
                return 0
            index = [c.key for c in choices].index(choice.key)
            try:
                actions[choice.key]()
            except CliError as exc:
                ui.print(f"  [red]error:[/] {escape(str(exc))}\n")

    # -- actions -----------------------------------------------------------------

    def dictate(self) -> None:
        from aria_stt.engine import LiveRecognizer

        ui, lm = self.ui, self.lm
        model, decoder = self.model_and_decoder(lm, live=True)
        try:
            mic = self.mic_factory(self.microphone_device()).start()
        except Exception as exc:
            raise CliError(f"can't open the microphone ({exc}); check the system microphone permission") from exc
        ui.print(f"  [bold {ACCENT}]Dictate[/] [dim]· {escape(mic.name)} · language model: {_lm_label(lm)}[/]\n")
        try:
            view = run_dictation(ui, LiveRecognizer(model, decoder), mic, self.keys, hint="space pause · c copy · esc done")
        finally:
            mic.stop()
        dictation_summary(ui, view)
        ui.print()

    def transcribe(self) -> None:
        from aria_stt.dsp import SR, AudioLoadError, load_audio
        from aria_stt.formats import WRITERS, to_json

        ui = self.ui
        title = Text.assemble(("  Transcribe", f"bold {ACCENT}"), ("  a file or a folder", "dim"))
        files = ask_path(ui, self.keys, self.cwd, title=title)
        if not files:
            return
        lm = self.lm
        what = files[0].name if len(files) == 1 else f"{files[0].parent.name}/ · {_plural(len(files), 'file')}"
        ui.print(f"  [bold {ACCENT}]Transcribe[/] [dim]· {escape(what)} · language model: {_lm_label(lm)}[/]")
        model, decoder = self.model_and_decoder(lm, live=False)
        results = []
        for path in files:
            try:
                wav = load_audio(path)
            except AudioLoadError as exc:
                ui.print(f"  [red]✗[/] {escape(str(exc))}")
                continue
            dur = len(wav) / SR
            t0 = time.perf_counter()
            segments = transcribe_with_progress(wav, path.name, model, decoder, ui)
            print_transcript(ui, path.name, dur, time.perf_counter() - t0, "\n".join(s.text for s in segments))
            results.append((path, segments, dur))
        ui.print()
        if not results:
            return
        done: set[str] = set()
        options = [
            ("copy", "Copy the text"),
            ("txt", "Save as .txt"),
            ("srt", "Save as .srt", "subtitles"),
            ("vtt", "Save as .vtt", "subtitles, for the web"),
            ("json", "Save as .json", "text with timings"),
            ("done", "Done"),
        ]
        index = 0
        while True:
            choices = [
                Choice(k, label, rest[0] if rest else "", "✓" if k in done else "", "green")
                for k, label, *rest in options
            ]
            choice = select(ui, self.keys, choices, index, hint="↑↓ choose · enter select · esc done")
            if choice is None or choice.key == "done":
                ui.print()
                return
            index = [c.key for c in choices].index(choice.key)
            if choice.key == "copy":
                parts = [
                    (f"# {p.name}\n" if len(results) > 1 else "") + "\n".join(s.text for s in segs)
                    for p, segs, _ in results
                ]
                ok = copy_to_clipboard("\n\n".join(parts))
                ui.print("  [green]✓[/] copied to the clipboard" if ok else "  [yellow]no clipboard tool found[/]")
            else:
                for path, segs, dur in results:
                    out = path.with_suffix(f".{choice.key}")
                    try:
                        if choice.key == "json":
                            out.write_text(to_json(segs, file=path.name, duration=round(dur, 2), language_model=lm), "utf-8")
                        else:
                            out.write_text(WRITERS[choice.key](segs), encoding="utf-8")
                    except OSError as exc:
                        ui.print(f"  [red]✗[/] can't write {escape(out.name)}: {escape(str(exc))}")
                        continue
                    ui.print(f"  [green]✓[/] saved {escape(_shown(out, self.cwd))}")
            done.add(choice.key)
            index = min(index + 1, len(options) - 1)

    def microphone(self) -> None:
        ui = self.ui
        refresh = False
        while True:
            try:
                devices = self.list_inputs(refresh)
            except Exception as exc:
                raise CliError(f"can't list the microphones ({exc})") from exc
            current = self.settings.microphone
            default = next((d for d in devices if d.is_default), None)
            choices = [Choice("", "System default", default.name if default else "", "✓" if not current else "", ACCENT)]
            choices += [
                Choice(str(d.index), d.name, "", "✓" if d.name == current else "", ACCENT) for d in devices
            ]
            index = next((i + 1 for i, d in enumerate(devices) if d.name == current), 0)
            by_key = {str(d.index): d for d in devices}
            title = Text.assemble(("  Microphone", f"bold {ACCENT}"), ("  speak: the bar shows how well it hears you", "dim"))
            meter = _Meter(self.mic_factory)
            try:
                choice = select(
                    ui,
                    self.keys,
                    choices,
                    index,
                    title=title,
                    hint="↑↓ choose · enter select · r rescan · esc back",
                    below=meter.render,
                    on_move=lambda c, m=meter, k=by_key: m.watch(k.get(c.key)),
                    fps=12,
                    extra_keys=("r",),
                )
            finally:
                meter.close()
            if choice is None:
                return
            if choice.key == "key:r":
                refresh = True
                continue
            device = by_key.get(choice.key)
            self.settings.microphone = device.name if device else None
            self.settings.save(self.settings_file)
            ui.print(f"  [green]✓[/] Microphone: {escape(device.name if device else 'system default')}\n")
            return

    def language_model(self) -> None:
        from aria_stt.ctc import kenlm_available

        ui = self.ui
        current = self.lm
        choices = []
        for name, p in LM_PROFILES.items():
            size = "" if p.size_mb == 0 else (f"{p.size_mb:.1f} MB" if p.size_mb < 10 else f"{p.size_mb:.0f} MB")
            errs = f"{p.fleurs_files:4.1f}% errors"
            if name == "off":
                note, style = "built in", "dim"
            elif p.needs_kenlm and not kenlm_available():
                note, style = "needs aria-stt[lm]", "yellow"
            elif self.store.missing(list(p.files)):
                note, style = f"download {size}", "dim"
            else:
                note, style = "ready", "green"
            if name == current:
                note, style = "✓ in use", ACCENT
            choices.append(Choice(name, name, f"{size:>7}   {errs}", note, style))
        title = Group(
            Text.assemble(("  Language model", f"bold {ACCENT}"), ("  helps the 12 MB network choose the words", "dim")),
            Text("  errors: % of words wrong on FLEURS (703 read sentences), lower is better", style="dim"),
        )
        choice = select(ui, self.keys, choices, list(LM_PROFILES).index(current), title=title)
        if choice is None:
            return
        p = LM_PROFILES[choice.key]
        if p.needs_kenlm and not kenlm_available():
            ui.print(f"  [yellow]{choice.key} needs KenLM:[/] pip install 'aria-stt\\[lm]'  (or: uv tool install 'aria-stt\\[lm]')\n")
            return
        _ensure_files(self.store, list(p.files), ui)
        self.settings.lm = choice.key
        self.settings.save(self.settings_file)
        ui.print(f"  [green]✓[/] Language model: {_lm_label(choice.key)}\n")


def run_interactive(model_dir: Path | None = None) -> int:
    ui = Console(highlight=False)
    with KeyReader() as keys:
        try:
            return Session(ui, keys, ModelStore(model_dir)).run()
        except KeyboardInterrupt:
            return 0
        finally:
            ui.print()
