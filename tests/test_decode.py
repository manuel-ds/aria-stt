from __future__ import annotations

from pathlib import Path

import pytest
import torch

from aria_stt.decode import CTCDecoder, pyctc_labels
from aria_stt.model import AriaSTT, Config
from aria_stt.text import Tokenizer


def test_pyctc_labels_blank_and_bpe_prefix():
    tok = Tokenizer.train_bpe(["ciao come va", "la città di milano", "ciao milano"], vocab_size=48)
    labels = pyctc_labels(tok)
    assert len(labels) == tok.num_classes
    assert labels[0] == ""
    assert any(lbl.startswith("▁") for lbl in labels[1:])


def test_ctc_decoder_greedy_matches_model_transcribe_greedy():
    torch.manual_seed(0)
    tok = Tokenizer.train_bpe(["ciao come va", "prova microfono italiano"], vocab_size=48)
    model = AriaSTT(Config(vocab_size=tok.vocab_size, d_model=64, n_layers=2, n_heads=2, interctc_layers=(1,))).eval()
    mel = torch.randn(2, 80, 80)
    lens = torch.tensor([80, 56])
    with torch.inference_mode():
        out = model(mel, lens)
        greedy_model = model.transcribe_greedy(mel, lens, tok)
        decoder = CTCDecoder(tok, lm_path=None)
        assert not decoder.uses_lm
        greedy_dec = decoder.decode_logits(out["logits"], out["lengths"])  # type: ignore[arg-type]
    assert greedy_dec == greedy_model


def test_ctc_decoder_missing_lm_raises(tmp_path: Path):
    tok = Tokenizer.train_char(["ciao"])
    with pytest.raises(FileNotFoundError):
        CTCDecoder(tok, lm_path=tmp_path / "missing.binary")
