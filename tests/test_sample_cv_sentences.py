import csv
import importlib.util
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "sample_cv_sentences.py"
_spec = importlib.util.spec_from_file_location("sample_cv_sentences", _SCRIPT)
scs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(scs)

# Made-up Indonesian-like sentences, not from Common Voice.
VALID = [f"Kalimat contoh nomor {w} ini dibuat untuk menguji skrip." for w in
         ["satu", "dua", "tiga", "empat", "lima", "enam", "tujuh", "delapan", "sembilan", "sepuluh",
          "sebelas", "duabelas", "tigabelas", "empatbelas", "limabelas", "enambelas", "tujuhbelas",
          "delapanbelas", "sembilanbelas", "duapuluh", "alfa", "beta", "gama", "delta", "epsilon",
          "zeta", "eta", "teta", "iota", "kapa", "lamda", "mu"]]  # 32 sentences, 9 words each
INVALID = [
    "terlalu pendek sekali",                                          # 3 words
    "Satu dua tiga empat lima enam tujuh.",                           # 7 words
    "Satu dua tiga empat - lima enam tujuh.",                         # 7 words + lone dash
    " ".join(["Kata"] * 16) + ".",                                    # 16 words
    "Pada tahun 2024 kami pergi ke pasar membeli sayur segar.",       # digits
    "kami pergi ke pasar membeli sayur segar pagi ini.",              # lowercase start
    "Kami pergi ke pasar membeli sayur segar pagi ini",               # no end punctuation
    'Dia berkata "kami pergi ke pasar membeli sayur" pagi ini.',      # quotation marks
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
    s8, s15 = " ".join(["A"] * 8) + ".", " ".join(["B"] * 15) + "."
    assert scs.filter_sentences([s8, s15]) == [s8, s15]


def test_word_count_ignores_punctuation_tokens():
    assert scs.count_words("Makhluk itu memerintahkan makhluk – makhluk yang keluar.") == 7
    assert scs.count_words("Lebih baik kamu jangan bicara keras-keras di sini.") == 8
    assert scs.count_words("Apa ... itu , ya ?") == 3
    ten_with_dashes = "Kami - pergi - ke pasar membeli sayur segar pagi ini - hari."
    assert scs.filter_sentences([ten_with_dashes]) == [ten_with_dashes]
    seven_plus_dash = "Kami pergi ke pasar membeli sayur - segar."
    assert scs.filter_sentences([seven_plus_dash]) == []


def test_must_start_uppercase():
    s = "kami pergi ke pasar membeli sayur segar pagi ini."
    assert scs.filter_sentences([s]) == []
    assert scs.filter_sentences([s.capitalize()]) == [s.capitalize()]


@pytest.mark.parametrize("end,kept", [(".", True), ("?", True), ("!", True),
                                      ("", False), (",", False), (";", False), ("…", False)])
def test_must_end_with_terminal_punctuation(end, kept):
    s = "Kami pergi ke pasar membeli sayur segar pagi ini" + end
    assert scs.filter_sentences([s]) == ([s] if kept else [])


@pytest.mark.parametrize("q", ['"', "“", "”", "„", "«", "»"])
def test_drops_quotation_marks(q):
    s = f"Dia berkata {q}kami pergi ke pasar membeli sayur pagi ini."
    assert scs.filter_sentences([s]) == []


def test_apostrophe_is_not_a_quotation_mark():
    s = "Setiap Jum'at dia pergi ke masjid di awal waktu."
    assert scs.filter_sentences([s]) == [s]


_WORDS = ["apel", "buku", "kucing", "meja", "pasar", "rumah", "sungai", "taman", "kereta", "lampu"]
# 100 distinct made-up 9-word sentences, enough for several backups per slot.
POOL = [f"Kalimat tentang {a} dan {b} dibuat untuk menguji skrip." for a in _WORDS for b in _WORDS]


def _diff_slots(a, b):
    return [i for i, (x, y) in enumerate(zip(a, b)) if x != y]


def test_exclude_file(tmp_path):
    ex = tmp_path / "ex.txt"
    ex.write_text(f"# reason for the next one\n{VALID[0]}\n\n#{VALID[1]}\n", encoding="utf-8")
    assert scs.read_exclude(ex) == {VALID[0]}  # commented-out line is not an exclusion


def test_exclusion_changes_only_that_slot():
    base = scs.sample_sentences(POOL, seed=2026)
    one = scs.sample_sentences(POOL, seed=2026, exclude={base[10]})
    assert _diff_slots(base, one) == [10]
    assert base[10] not in one

    # Adding a second exclusion (in an earlier slot) changes only that slot again.
    two = scs.sample_sentences(POOL, seed=2026, exclude={base[10], base[3]})
    assert _diff_slots(one, two) == [3]

    # Excluding the replacement itself also stays within its slot.
    three = scs.sample_sentences(POOL, seed=2026, exclude={base[10], base[3], one[10]})
    assert _diff_slots(two, three) == [10]
    assert len(set(three)) == 30


def test_exclusion_is_case_and_whitespace_insensitive():
    base = scs.sample_sentences(POOL, seed=2026)
    variant = "  " + base[5].upper().replace(" ", "   ")
    assert _diff_slots(base, scs.sample_sentences(POOL, seed=2026, exclude={variant})) == [5]


def test_slot_with_all_candidates_excluded_raises():
    pool = POOL[:31]  # slot 0 has two candidates, every other slot has one
    with pytest.raises(ValueError):
        scs.sample_sentences(pool, seed=2026, exclude=set(pool[:31]))


def test_main_with_exclude(tmp_path):
    src = _write_txt(tmp_path / "s.txt", POOL + INVALID)
    out_a, out_b = tmp_path / "a.csv", tmp_path / "b.csv"
    assert scs.main([str(src), "--out", str(out_a)]) == 0
    with open(out_a, encoding="utf-8", newline="") as f:
        before = [r["sentence"] for r in csv.DictReader(f)]

    ex = tmp_path / "ex.txt"
    ex.write_text(f"# bad sentence\n{before[7]}\n", encoding="utf-8")
    assert scs.main([str(src), "--out", str(out_b), "--exclude", str(ex)]) == 0
    with open(out_b, encoding="utf-8", newline="") as f:
        after = [r["sentence"] for r in csv.DictReader(f)]
    assert _diff_slots(before, after) == [7]


def test_main_exclude_sentence_not_in_input(tmp_path):
    src = _write_txt(tmp_path / "s.txt", VALID)
    ex = tmp_path / "ex.txt"
    ex.write_text("Kalimat ini tidak ada di dalam berkas sumber sama sekali.\n", encoding="utf-8")
    assert scs.main([str(src), "--out", str(tmp_path / "o.csv"), "--exclude", str(ex)]) == 1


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
        assert int(r["word_count"]) == scs.count_words(r["sentence"])


def test_main_missing_input(tmp_path):
    assert scs.main([str(tmp_path / "nope.tsv"), "--out", str(tmp_path / "o.csv")]) == 1
