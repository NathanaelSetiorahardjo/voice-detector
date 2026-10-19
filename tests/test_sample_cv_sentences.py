import csv
import importlib.util
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "sample_cv_sentences.py"
_spec = importlib.util.spec_from_file_location("sample_cv_sentences", _SCRIPT)
scs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(scs)

# Made-up Indonesian-like sentences, not from Common Voice.
VALID = [f"kalimat contoh nomor {w} ini dibuat untuk menguji skrip" for w in
         ["satu", "dua", "tiga", "empat", "lima", "enam", "tujuh", "delapan", "sembilan", "sepuluh",
          "sebelas", "duabelas", "tigabelas", "empatbelas", "limabelas", "enambelas", "tujuhbelas",
          "delapanbelas", "sembilanbelas", "duapuluh", "alfa", "beta", "gama", "delta", "epsilon",
          "zeta", "eta", "teta", "iota", "kapa", "lamda", "mu"]]  # 32 sentences, 9 words each
INVALID = [
    "terlalu pendek sekali",                                          # 3 words
    "satu dua tiga empat lima enam tujuh",                            # 7 words
    " ".join(["kata"] * 16),                                          # 16 words
    "pada tahun 2024 kami pergi ke pasar membeli sayur segar",        # digits
    VALID[0].upper(),                                                 # case-insensitive duplicate
    "  " + VALID[1].replace(" ", "   ") + "  ",                       # whitespace duplicate
]


def _write_txt(path, lines):
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_tsv(path, lines):
    rows = ["sentence_id\tsentence\tsource"] + [f"id{i}\t{s}\tmadeup" for i, s in enumerate(lines)]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_filter_bounds_digits_duplicates():
    kept = scs.filter_sentences(VALID + INVALID)
    assert kept == VALID


def test_word_count_bounds_inclusive():
    s8, s15 = " ".join(["a"] * 8), " ".join(["b"] * 15)
    assert scs.filter_sentences([s8, s15]) == [s8, s15]


def test_too_few_candidates_raises():
    with pytest.raises(ValueError):
        scs.sample_sentences(VALID[:29], seed=2026)


def test_txt_and_tsv_read_the_same(tmp_path):
    lines = VALID + INVALID
    txt = scs.read_sentences(_write_txt(tmp_path / "s.txt", lines))
    tsv = scs.read_sentences(_write_tsv(tmp_path / "s.tsv", lines))
    assert scs.filter_sentences(txt) == scs.filter_sentences(tsv) == VALID


def test_tsv_without_sentence_column(tmp_path):
    p = tmp_path / "bad.tsv"
    p.write_text("id\ttext\n1\thalo\n", encoding="utf-8")
    with pytest.raises(ValueError):
        scs.read_sentences(p)


def test_main_writes_csv_and_is_seeded(tmp_path):
    src = _write_tsv(tmp_path / "s.tsv", VALID + INVALID)
    out_a, out_b, out_c = tmp_path / "a.csv", tmp_path / "b.csv", tmp_path / "c.csv"
    assert scs.main([str(src), "--out", str(out_a)]) == 0
    assert scs.main([str(src), "--out", str(out_b), "--seed", "2026"]) == 0
    assert scs.main([str(src), "--out", str(out_c), "--seed", "1"]) == 0
    assert out_a.read_bytes() == out_b.read_bytes()  # default seed is 2026, deterministic
    assert out_a.read_bytes() != out_c.read_bytes()

    with open(out_a, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0].keys()) == ["id", "sentence", "word_count"]
    assert [r["id"] for r in rows] == [f"s{i:02d}" for i in range(1, 31)]
    assert len({r["sentence"] for r in rows}) == 30
    for r in rows:
        assert r["sentence"] in VALID
        assert int(r["word_count"]) == len(r["sentence"].split())


def test_main_missing_input(tmp_path):
    assert scs.main([str(tmp_path / "nope.tsv"), "--out", str(tmp_path / "o.csv")]) == 1
