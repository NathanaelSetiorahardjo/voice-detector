"""scripts/gen_vc.py without kNN-VC: a fake converter stands in for the model."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml

from vdetect.data.fakes import read_fake_manifest, write_fake_manifest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "gen_vc.py"
_spec = importlib.util.spec_from_file_location("gen_vc", _SCRIPT)
gv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gv)

VOICES = ["omnivoice_f1", "omnivoice_m1"]


def _tts_rows(n):
    # Made-up sentences, not from Common Voice.
    return [{"file": f"{v}/c{i}.wav", "text": f"Kalimat nomor {i}.", "generator": "omnivoice",
             "voice": v, "label": 1, "source_clip_id": f"c{i}"} for i in range(n) for v in VOICES]


def test_select_items_is_deterministic_and_alternates_voices():
    rows = _tts_rows(50)
    a = gv.select_items(rows, 10, "salt", VOICES)
    assert a == gv.select_items(list(reversed(rows)), 10, "salt", VOICES)  # order-independent
    assert [it["source_voice"] for it in a] == VOICES * 5
    assert len({it["source_clip_id"] for it in a}) == 10
    assert all(it["source_file"] == f"{it['source_voice']}/{it['source_clip_id']}.wav" for it in a)
    assert a != gv.select_items(rows, 10, "other", VOICES)
    assert gv.select_items(rows, 4, "salt", VOICES) == a[:4]  # a pilot is the start of the full run


def test_select_items_skips_excluded_sources():
    rows = _tts_rows(50)
    a = gv.select_items(rows, 6, "salt", VOICES)
    b = gv.select_items(rows, 6, "salt", VOICES, exclude={a[0]["source_file"]})
    assert a[0]["source_clip_id"] not in {it["source_clip_id"] for it in b}
    assert len(b) == 6
    with pytest.raises(ValueError, match="only"):
        gv.select_items(_tts_rows(3), 5, "salt", VOICES)


def _tone(path):
    t = np.arange(gv.SR // 2) / gv.SR
    return 0.3 * np.sin(2 * np.pi * 220 * t)


def test_convert_all_writes_wavs_manifest_and_resumes(tmp_path):
    items = gv.select_items(_tts_rows(10), 4, "salt", VOICES)
    calls = []

    def convert(path):
        calls.append(path)
        return _tone(path)

    out = tmp_path / "out"
    rows, sources = gv.convert_all(items, tmp_path / "tts", out, convert, generator="knn-vc",
                                   voice="knnvc_ls1", log=lambda *_: None)
    assert len(calls) == 4
    write_fake_manifest(rows, out / "manifest.csv")
    back = read_fake_manifest(out / "manifest.csv")
    assert [r["file"] for r in back] == [f"knnvc_ls1/{it['source_clip_id']}.wav" for it in items]
    assert {r["generator"] for r in back} == {"knn-vc"} and {r["label"] for r in back} == {1}
    audio, sr = sf.read(out / back[0]["file"])
    assert sr == gv.SR and audio.size == gv.SR // 2
    assert [s["source_file"] for s in sources] == [it["source_file"] for it in items]

    before = {p: p.stat().st_mtime_ns for p in out.rglob("*.wav")}
    rows2, _ = gv.convert_all(items, tmp_path / "tts", out, convert, generator="knn-vc",
                              voice="knnvc_ls1", log=lambda *_: None)
    assert len(calls) == 4 and rows2 == rows
    assert before == {p: p.stat().st_mtime_ns for p in out.rglob("*.wav")}


@pytest.mark.parametrize("bad", [np.zeros(0), np.array([np.nan, 0.1]), 0.001 * np.ones(8000)])
def test_bad_vc_output_stops_and_writes_nothing(tmp_path, bad):
    items = gv.select_items(_tts_rows(3), 1, "salt", VOICES)
    with pytest.raises(RuntimeError, match="bad VC output"):
        gv.convert_all(items, tmp_path, tmp_path / "out", lambda p: bad, generator="knn-vc",
                       voice="v", log=lambda *_: None)
    assert not list((tmp_path / "out").rglob("*.wav")) if (tmp_path / "out").exists() else True


def test_check_conv_layers():
    spec = "[(512,10,5)] + [(512,3,2)] * 4 + [(512,2,2)] * 2"
    assert gv.check_conv_layers(spec) == spec
    for bad in ("__import__('os').system('x')", "[(512,10,5)] + open('f')", None):
        with pytest.raises(ValueError):
            gv.check_conv_layers(bad)


def test_speaker_files(tmp_path):
    d = tmp_path / "LibriSpeech" / "test-clean" / "42" / "7"
    d.mkdir(parents=True)
    for n in ("42-7-0001.flac", "42-7-0000.flac"):
        (d / n).write_bytes(b"")
    assert [p.name for p in gv.speaker_files(tmp_path, 42)] == ["42-7-0000.flac", "42-7-0001.flac"]
    with pytest.raises(FileNotFoundError):
        gv.speaker_files(tmp_path, 43)


def test_config_matches_tts_voices():
    cfg = yaml.safe_load(gv.DEFAULT_CONFIG.read_text(encoding="utf-8"))
    tts = yaml.safe_load((gv.DEFAULT_CONFIG.parent / "indo_tts_omnivoice.yaml").read_text("utf-8"))
    assert cfg["generator"] == "knn-vc" and cfg["n_clips"] <= 200 and cfg["topk"] == 4
    assert set(cfg["source_voices"]) <= set(tts["voices"])
    assert cfg["target"]["corpus"] == "librispeech-test-clean"
    assert gv.target_voice(1089) == "knnvc_ls1089"


def test_loud_output_is_scaled_not_clipped(tmp_path):
    items = gv.select_items(_tts_rows(3), 1, "salt", VOICES)
    loud = 4.0 * _tone(None)  # peak 1.2: would clip
    rows, _ = gv.convert_all(items, tmp_path, tmp_path / "out", lambda p: loud,
                             generator="knn-vc", voice="v", log=lambda *_: None)
    audio, _ = sf.read(tmp_path / "out" / rows[0]["file"])
    assert np.abs(audio).max() <= gv.MAX_PEAK + 1e-4
    assert np.allclose(audio, loud * gv.MAX_PEAK / np.abs(loud).max(), atol=1e-4)  # same shape
    quiet = _tone(None)  # peak 0.3: left alone
    assert np.array_equal(gv.fit_peak(quiet), quiet)
