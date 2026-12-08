import csv

import pytest

from vdetect.data.fakes import FAKE_COLS, check_fake_rows, read_fake_manifest, write_fake_manifest


def _row(i=0, **kw):
    r = {"file": f"omnivoice_f1/common_voice_id_{i}.wav", "text": "Kalimat contoh untuk tes.",
         "generator": "omnivoice", "voice": "omnivoice_f1", "label": 1,
         "source_clip_id": f"common_voice_id_{i}"}
    r.update(kw)
    return r


def test_columns_are_the_documented_ones():
    assert FAKE_COLS == ("file", "text", "generator", "voice", "label", "source_clip_id")


def test_roundtrip(tmp_path):
    rows = [_row(0), _row(1, voice="omnivoice_m1", file="omnivoice_m1/common_voice_id_1.wav")]
    p = tmp_path / "sub" / "manifest.csv"
    write_fake_manifest(rows, p)
    with open(p, newline="", encoding="utf-8") as f:
        assert next(csv.reader(f)) == list(FAKE_COLS)
    back = read_fake_manifest(p)
    assert [r["file"] for r in back] == [r["file"] for r in rows]
    assert all(r["label"] == 1 for r in back)
    assert not list(tmp_path.rglob("*.tmp"))


def test_non_ascii_text_survives(tmp_path):
    p = tmp_path / "m.csv"
    write_fake_manifest([_row(0, text='Dia bilang, "ya" — café.')], p)
    assert read_fake_manifest(p)[0]["text"] == 'Dia bilang, "ya" — café.'


@pytest.mark.parametrize("bad", [
    {"label": 0},
    {"label": "0"},
    {"text": "  "},
    {"generator": ""},
    {"voice": ""},
    {"source_clip_id": ""},
    {"file": "C:\\x\\a.wav"},
    {"file": "/abs/a.wav"},
    {"file": "../a.wav"},
])
def test_bad_rows_rejected(bad):
    with pytest.raises(ValueError):
        check_fake_rows([_row(0, **bad)])


def test_missing_column_rejected():
    r = _row(0)
    del r["source_clip_id"]
    with pytest.raises(ValueError, match="misses"):
        check_fake_rows([r])


def test_duplicate_file_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        check_fake_rows([_row(0), _row(0)])


def test_read_rejects_wrong_header(tmp_path):
    p = tmp_path / "m.csv"
    p.write_text("path,label\na.wav,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected columns"):
        read_fake_manifest(p)


def test_failed_write_leaves_no_file(tmp_path):
    p = tmp_path / "m.csv"
    with pytest.raises(ValueError):
        write_fake_manifest([_row(0, label=0)], p)
    assert not p.exists()
