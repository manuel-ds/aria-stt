"""CLI messages about the KenLM extra: they must show `aria-stt[lm]` literally (not eaten as rich markup)."""

from __future__ import annotations

import io

import pytest
from rich.console import Console

from aria_stt import cli
from aria_stt.hub import CORE_FILES, LM_PROFILES


class FakeStore:
    local_dir = None
    repo_id = "someone/aria-stt"

    def __init__(self, missing: list[str]) -> None:
        self._missing = missing

    def missing(self, names: list[str]) -> list[str]:
        return [n for n in names if n in self._missing]

    def path(self, name: str) -> None:
        return None


def _console() -> tuple[Console, io.StringIO]:
    buf = io.StringIO()
    return Console(file=buf, highlight=False, width=200), buf


@pytest.fixture
def no_kenlm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("aria_stt.ctc.kenlm_available", lambda: False)
    monkeypatch.setattr(cli.sys, "platform", "darwin")


def test_lm_choice_hint_shows_the_extra(no_kenlm: None) -> None:
    ui, buf = _console()
    assert cli._lm_choice("light", ui) == "2gram"
    assert "pip install 'aria-stt[lm]'" in buf.getvalue()


def test_tip_shown_with_first_2gram_download(no_kenlm: None) -> None:
    ui, buf = _console()
    names = [*CORE_FILES, *LM_PROFILES["2gram"].files]
    cli._ensure_files(FakeStore(names), names, ui)
    assert "Tip:" in buf.getvalue() and "aria-stt[lm]" in buf.getvalue()


def test_no_tip_when_2gram_already_cached(no_kenlm: None) -> None:
    ui, buf = _console()
    names = [*CORE_FILES, *LM_PROFILES["2gram"].files]
    cli._ensure_files(FakeStore(list(CORE_FILES)), names, ui)
    assert "Tip:" not in buf.getvalue()


def test_no_tip_with_kenlm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("aria_stt.ctc.kenlm_available", lambda: True)
    ui, buf = _console()
    cli._kenlm_tip(ui)
    assert buf.getvalue() == ""
