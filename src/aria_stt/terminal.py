"""Keys from the terminal, one at a time and without Enter: letters, arrows, Enter, Esc, Tab, Backspace.

`KeyReader` switches the terminal to cbreak mode (no echo, no line buffering; Ctrl+C still interrupts)
and returns key names: printable characters as they are ("a", " ", "è"), the others as "up", "down",
"left", "right", "home", "end", "delete", "enter", "esc", "tab", "backspace", "ctrl+u".
"""

from __future__ import annotations

import codecs
import os
import sys
import time
from collections import deque
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing_extensions import Self  # typing.Self needs Python 3.11

_CSI = {"A": "up", "B": "down", "C": "right", "D": "left", "H": "home", "F": "end", "3~": "delete"}
_CONTROL = {"\r": "enter", "\n": "enter", "\t": "tab", "\x7f": "backspace", "\x08": "backspace", "\x15": "ctrl+u"}
_WINDOWS = {"H": "up", "P": "down", "K": "left", "M": "right", "G": "home", "O": "end", "S": "delete"}


def parse_keys(text: str) -> list[str]:
    """Splits what the terminal sent (possibly several keys, or a paste) into key names."""
    keys: list[str] = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\x1b":
            if text.startswith(("\x1b[", "\x1bO"), i):
                j = i + 2
                while j < len(text) and not (text[j].isalpha() or text[j] == "~"):
                    j += 1
                seq = text[i + 2 : j + 1]  # "A", "1;5C" (with a modifier), "3~"…
                name = _CSI.get(seq.split(";")[0].rstrip("~") + "~" if seq.endswith("~") else seq[-1:])
                if name:
                    keys.append(name)
                i = j + 1
                continue
            keys.append("esc")
        elif ch in _CONTROL:
            keys.append(_CONTROL[ch])
        elif ch.isprintable():
            keys.append(ch)
        i += 1
    return keys


class KeyReader:
    """Reads single keys. Does nothing (always None) when stdin is not a terminal."""

    def __init__(self) -> None:
        self.enabled = sys.stdin.isatty()
        self._old = None
        self._pending: deque[str] = deque()
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="ignore")

    def __enter__(self) -> Self:
        if self.enabled and os.name != "nt":
            import termios
            import tty

            fd = sys.stdin.fileno()
            self._old = termios.tcgetattr(fd)
            tty.setcbreak(fd)
        return self

    def __exit__(self, *exc: object) -> None:
        if self._old is not None:
            import termios

            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self._old)
            self._old = None

    def read(self, timeout: float = 0.0) -> str | None:
        """The next key, waiting at most `timeout` seconds; None if nothing was pressed."""
        if self._pending:
            return self._pending.popleft()
        if not self.enabled:
            if timeout:
                time.sleep(timeout)
            return None
        if os.name == "nt":
            return self._read_windows(timeout)
        import select

        ready, _, _ = select.select([sys.stdin], [], [], timeout)
        if not ready:
            return None
        data = os.read(sys.stdin.fileno(), 1024)
        self._pending.extend(parse_keys(self._decoder.decode(data)))
        return self._pending.popleft() if self._pending else None

    def _read_windows(self, timeout: float) -> str | None:
        import msvcrt

        end = time.monotonic() + timeout
        while not msvcrt.kbhit():
            if time.monotonic() >= end:
                return None
            time.sleep(0.01)
        ch = msvcrt.getwch()
        if ch in ("\x00", "\xe0"):
            return _WINDOWS.get(msvcrt.getwch())
        if ch == "\x1b":
            return "esc"
        if ch == "\x03":
            raise KeyboardInterrupt
        return _CONTROL.get(ch, ch if ch.isprintable() else None)
