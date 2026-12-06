"""Tests for Italian text normalization, WER/CER metrics, and BPE/char CTC tokenizer."""

from pathlib import Path

from aria_stt.text import (
    BLANK_ID,
    Tokenizer,
    cer_counts,
    corpus_cer,
    corpus_wer,
    edit_ops,
    has_digits_or_symbols,
    normalize_text,
    wer_counts,
)


def test_normalize_italian_text():
    assert normalize_text("Ci vediamo domani, all'8:00? Sì!") == "ci vediamo domani all' sì"
    assert normalize_text("  L’acqua  è  un po’ fredda... ") == "l'acqua è un po' fredda"
    assert normalize_text("Perché non vieni — subito?") == "perché non vieni subito"
    # P1-4: foreign diacritics fold cleanly instead of splitting words, while Italian accents stay intact
    assert normalize_text("Müller, Gödel e Peña a São Paulo") == "muller godel e pena a sao paulo"
    assert normalize_text("Straße, œuvre, Øresund, così è più bello") == "strasse oeuvre oresund così è più bello"
    # P0-2: digit/symbol detector flags truncated-if-normalized utterances
    assert has_digits_or_symbols("Nel 2004 al 15%")
    assert has_digits_or_symbols("Costa 20€")
    assert not has_digits_or_symbols("Ci vediamo domani alle otto, perché no?")


def test_wer_and_cer_exact():
    s, d, ins = edit_ops(["il", "gatto", "nero", "dorme", "sul", "divano"], ["il", "gato", "nero", "dorme", "sul", "grande", "divano"])
    assert (s, d, ins) == (1, 0, 1)
    assert wer_counts("oggi vado al mare", "oggi vado mare") == (1, 4)
    assert abs(corpus_wer(["oggi vado al mare"], ["oggi vado mare"]) - 0.25) < 1e-9
    edits, n_chars = cer_counts("casa", "cassa")
    assert (edits, n_chars) == (1, 4)
    assert abs(corpus_cer(["casa"], ["cassa"]) - 0.25) < 1e-9


def test_char_tokenizer_and_ctc_collapse():
    tok = Tokenizer.train_char(["casa mia", "cassa"])
    assert tok.tokens[BLANK_ID] == "<blank>"
    ids = tok.encode("cassa")
    assert tok.decode(ids) == "cassa"
    c, a, s = tok.token_to_id["c"], tok.token_to_id["a"], tok.token_to_id["s"]
    # casa vs cassa separated by blank (0)
    assert tok.ctc_collapse([0, c, c, 0, a, a, 0, s, s, a, 0]) == "casa"
    assert tok.ctc_collapse([0, c, a, s, s, 0, s, a, 0]) == "cassa"


def test_bpe_tokenizer_train_roundtrip_and_save(tmp_path: Path):
    corpus = [
        "il gatto dorme sul divano",
        "la casa sul mare è molto bella",
        "non capisco proprio perché piove ancora",
        "ci vediamo domani mattina alla stazione",
    ] * 5
    tok = Tokenizer.train_bpe(corpus, vocab_size=80)
    assert tok.tokens[BLANK_ID] == "<blank>"
    assert tok.vocab_size <= 80
    for sentence in corpus[:4]:
        ids = tok.encode(sentence)
        assert all(i > 0 for i in ids)
        assert tok.decode(ids) == normalize_text(sentence)
        # BPE must be strictly shorter than raw characters on Italian phrases
        assert len(ids) < len(normalize_text(sentence))

    # Save & reload round-trip
    out = tmp_path / "tokenizer.json"
    tok.save(out)
    tok2 = Tokenizer.load(out)
    assert tok2.encode("il gatto dorme sul divano") == tok.encode("il gatto dorme sul divano")
    assert tok2.ctc_collapse([0, *tok.encode("la casa sul mare"), 0]) == "la casa sul mare"
