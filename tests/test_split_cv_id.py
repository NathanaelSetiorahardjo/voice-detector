import csv
import importlib.util
import json
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "split_cv_id.py"
_spec = importlib.util.spec_from_file_location("split_cv_id", _SCRIPT)
sc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sc)


def _tsv(path, n_speakers=40, clips_each=3):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["client_id", "path", "sentence", "sentence_id"])
        for s in range(n_speakers):
            for c in range(clips_each):
                # made-up sentences; speakers share some of them, like Common Voice
                w.writerow([f"speaker{s:04d}" + "x" * 20, f"cv_{s}_{c}.mp3",
                            f"Kalimat   contoh nomor {(s + c) % 25}.", f"sid{(s + c) % 25}"])
    return path


def _read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_split_writes_speaker_disjoint_meta(tmp_path):
    tsv = _tsv(tmp_path / "validated.tsv")
    assert sc.main([str(tsv), "--calib", "0.5", "--out", str(tmp_path / "out")]) == 0
    calib = _read(tmp_path / "out" / "calib_meta.csv")
    test = _read(tmp_path / "out" / "test_meta.csv")
    assert list(calib[0]) == ["path", "label", "speaker_id"]
    assert len(calib) + len(test) == 120
    assert not {r["speaker_id"] for r in calib} & {r["speaker_id"] for r in test}
    assert all(r["label"] == "0" and r["path"].startswith("clips/") for r in calib + test)
    summary = json.loads((tmp_path / "out" / "split_summary.json").read_text(encoding="utf-8"))
    assert summary["fractions"] == {"calib": 0.5, "test": 0.5}
    assert summary["splits"]["test"]["clips"] == len(test)
    assert summary["splits"]["test"]["unique_sentences"] <= 25
    assert len(summary["source_sha256"]) == 64


def test_split_is_deterministic(tmp_path):
    tsv = _tsv(tmp_path / "validated.tsv")
    a, _ = sc.split(tsv, 0.5)
    b, _ = sc.split(tsv, 0.5)
    assert a == b


def test_refuses_to_overwrite(tmp_path):
    tsv = _tsv(tmp_path / "validated.tsv")
    out = tmp_path / "out"
    sc.main([str(tsv), "--calib", "0.5", "--out", str(out)])
    before = (out / "test_meta.csv").read_bytes()
    with pytest.raises(SystemExit):
        sc.main([str(tsv), "--calib", "0.3", "--out", str(out)])
    assert (out / "test_meta.csv").read_bytes() == before


def test_calib_fraction_is_required_and_bounded(tmp_path):
    tsv = _tsv(tmp_path / "validated.tsv")
    with pytest.raises(SystemExit):
        sc.main([str(tsv), "--out", str(tmp_path / "o")])
    for bad in (0.0, 1.0, 1.5):
        with pytest.raises(ValueError):
            sc.split(tsv, bad)
