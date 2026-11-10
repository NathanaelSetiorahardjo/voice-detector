import csv

import pytest

from vdetect.data import meta

# Fake protocol lines in the official format (made-up ids).
TRAIN = """LA_0079 LA_T_0000001 - - bonafide
LA_0079 LA_T_0000002 - A01 spoof
LA_0080 LA_T_0000003 - A06 spoof
"""
DEV = """LA_0069 LA_D_0000001 - - bonafide
LA_0070 LA_D_0000002 - A02 spoof
"""
EVAL = """LA_0039 LA_E_0000001 - A11 spoof

LA_0052 LA_E_0000002 - - bonafide
"""


@pytest.fixture
def la_root(tmp_path):
    root = tmp_path / "LA"
    for split, text in (("train", TRAIN), ("dev", DEV), ("eval", EVAL)):
        p = root / meta.ASVSPOOF_PROTOCOL[split]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return root


def test_asvspoof_keeps_official_splits(la_root):
    m = meta.asvspoof_meta(la_root)
    assert list(m) == ["train", "dev", "eval"]
    assert [r["path"] for r in m["train"]] == ["LA_T_0000001.flac", "LA_T_0000002.flac",
                                               "LA_T_0000003.flac"]
    assert all(r["path"].startswith("LA_D_") for r in m["dev"])
    assert all(r["path"].startswith("LA_E_") for r in m["eval"])  # blank line skipped
    assert len(m["eval"]) == 2


def test_asvspoof_labels_and_speakers(la_root):
    rows = meta.asvspoof_meta(la_root)["train"]
    assert [r["label"] for r in rows] == [0, 1, 1]           # bonafide=0, spoof=1
    assert [r["speaker_id"] for r in rows] == ["LA_0079", "LA_0079", "LA_0080"]


def test_asvspoof_members(la_root):
    rows = meta.asvspoof_meta(la_root)["dev"]
    assert meta.asvspoof_members(rows, "dev") == [
        "LA/ASVspoof2019_LA_dev/flac/LA_D_0000001.flac",
        "LA/ASVspoof2019_LA_dev/flac/LA_D_0000002.flac"]


@pytest.mark.parametrize("bad", ["LA_0079 LA_T_0000001 - - genuine\n",   # unknown key
                                 "LA_0079 LA_T_0000001 - bonafide\n",    # 4 fields
                                 TRAIN + "LA_0079 LA_T_0000001 - - bonafide\n"])  # duplicate
def test_asvspoof_rejects_bad_protocol(tmp_path, bad):
    p = tmp_path / "proto.txt"
    p.write_text(bad, encoding="utf-8")
    with pytest.raises(ValueError):
        meta.parse_asvspoof_protocol(p)


def _itw_csv(tmp_path, body, header="file,speaker,label"):
    p = tmp_path / "meta.csv"
    p.write_text(header + "\n" + body, encoding="utf-8")
    return p


def test_itw_meta(tmp_path):
    p = _itw_csv(tmp_path, "0.wav,Speaker A,spoof\n1.wav,Speaker B,bona-fide\n")
    assert meta.itw_meta(p) == [
        {"path": "0.wav", "label": 1, "speaker_id": "Speaker A"},
        {"path": "1.wav", "label": 0, "speaker_id": "Speaker B"}]


def test_itw_rejects_unknown_label_and_header(tmp_path):
    with pytest.raises(ValueError, match="unknown label"):
        meta.itw_meta(_itw_csv(tmp_path, "0.wav,Speaker A,bonafide\n"))
    with pytest.raises(ValueError, match="columns"):
        meta.itw_meta(_itw_csv(tmp_path, "0.wav,Speaker A,spoof\n", header="file,label,speaker"))


def test_write_meta_matches_preprocess_format(tmp_path, la_root):
    out = tmp_path / "out" / "train_meta.csv"
    meta.write_meta(meta.asvspoof_meta(la_root)["train"], out)
    with open(out, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == ["path", "label", "speaker_id"]
    assert rows[1] == {"path": "LA_T_0000002.flac", "label": "1", "speaker_id": "LA_0079"}
