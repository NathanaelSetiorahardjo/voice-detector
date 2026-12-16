"""scripts/gen_tts.py without the model: a fake synth stands in for OmniVoice."""
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from vdetect.data.fakes import read_fake_manifest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "gen_tts.py"
_spec = importlib.util.spec_from_file_location("gen_tts", _SCRIPT)
gt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gt)

SR = 24000
# Made-up sentences, not from Common Voice.
S1 = "Kami pergi ke pasar membeli sayur pagi ini."
S2 = "Hujan turun   deras sejak sore tadi."


def _write_csv(path, header, rows, delimiter=","):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=delimiter)
        w.writerow(header)
        w.writerows(rows)
    return path


class FakeSynth:
    """Deterministic tone whose pitch depends on the seed; counts calls."""

    def __init__(self):
        self.calls = []

    def __call__(self, voice, text, seed):
        self.calls.append((voice, text, seed))
        t = np.arange(int(0.5 * SR)) / SR
        return 0.3 * np.sin(2 * np.pi * (100 + seed % 400) * t)


def test_clip_id_and_out_rel():
    assert gt.clip_id("clips/common_voice_id_123.mp3") == "common_voice_id_123"
    assert gt.clip_id("clips\\common_voice_id_9.mp3") == "common_voice_id_9"
    assert gt.out_rel("omnivoice_f1", "common_voice_id_123") == "omnivoice_f1/common_voice_id_123.wav"


def test_clip_seed_is_stable_and_specific():
    a = gt.clip_seed(2026, "omnivoice_f1", S1)
    assert a == gt.clip_seed(2026, "omnivoice_f1", "  " + S1.replace(" ", "  "))  # whitespace
    assert a != gt.clip_seed(2026, "omnivoice_m1", S1)
    assert a != gt.clip_seed(2027, "omnivoice_f1", S1)
    assert a != gt.clip_seed(2026, "omnivoice_f1", S2)
    assert 0 <= a < 2 ** 32


def test_load_items_with_text_column_dedupes_sentences(tmp_path):
    m = _write_csv(tmp_path / "m.csv", ["path", "label", "speaker_id", "text"], [
        ["clips/common_voice_id_3.mp3", 0, "cv_b", S1],
        ["clips/common_voice_id_1.mp3", 0, "cv_a", S1],          # same sentence, other speaker
        ["clips/common_voice_id_2.mp3", 0, "cv_a", S2],
    ])
    items = gt.load_items(m)
    assert items == [
        {"source_clip_id": "common_voice_id_1", "text": S1},     # first clip by path wins
        {"source_clip_id": "common_voice_id_2", "text": gt.norm_sentence(S2)},
    ]


def test_load_items_from_cv_tsv(tmp_path):
    m = _write_csv(tmp_path / "test_meta.csv", ["path", "label", "speaker_id"], [
        ["clips/common_voice_id_1.mp3", 0, "cv_a"],
        ["clips/common_voice_id_2.mp3", 0, "cv_b"],
    ])
    tsv = _write_csv(tmp_path / "validated.tsv", ["client_id", "path", "sentence"], [
        ["a", "common_voice_id_1.mp3", S1],
        ["b", "common_voice_id_2.mp3", S2],
        ["c", "common_voice_id_3.mp3", "Tidak ada di manifest."],
    ], delimiter="\t")
    items = gt.load_items(m, tsv)
    assert [i["source_clip_id"] for i in items] == ["common_voice_id_1", "common_voice_id_2"]
    assert items[0]["text"] == S1


def test_load_items_errors(tmp_path):
    m = _write_csv(tmp_path / "m.csv", ["path", "label"], [["clips/x.mp3", 0]])
    with pytest.raises(ValueError, match="--cv-tsv"):
        gt.load_items(m)
    tsv = _write_csv(tmp_path / "v.tsv", ["path", "sentence"], [["y.mp3", S1]], delimiter="\t")
    with pytest.raises(ValueError, match="not in"):
        gt.load_items(m, tsv)
    empty = _write_csv(tmp_path / "e.csv", ["path", "text"], [])
    with pytest.raises(ValueError, match="no rows"):
        gt.load_items(empty)
    dup = _write_csv(tmp_path / "d.csv", ["path", "text"], [["clips/a.mp3", S1], ["other/a.mp3", S2]])
    with pytest.raises(ValueError, match="duplicate clip id"):
        gt.load_items(dup)


def test_generate_all_writes_wavs_and_valid_manifest(tmp_path):
    items = [{"source_clip_id": "common_voice_id_1", "text": S1},
             {"source_clip_id": "common_voice_id_2", "text": S2}]
    synth = FakeSynth()
    rows = gt.generate_all(items, ["omnivoice_f1", "omnivoice_m1"], tmp_path, synth,
                           generator="omnivoice", base_seed=2026, sr=SR, log=lambda *_: None)
    assert len(rows) == 4 and len(synth.calls) == 4
    for r in rows:
        audio, sr = sf.read(tmp_path / r["file"])
        assert sr == SR and audio.ndim == 1 and len(audio) == SR // 2
        assert r["label"] == 1 and r["generator"] == "omnivoice"
    assert {s for _, _, s in synth.calls} == {gt.clip_seed(2026, v, it["text"])
                                              for v in ("omnivoice_f1", "omnivoice_m1")
                                              for it in items}
    gt.write_fake_manifest(rows, tmp_path / "manifest.csv")
    assert len(read_fake_manifest(tmp_path / "manifest.csv")) == 4
    assert not list(tmp_path.rglob("*.part"))


def test_generate_all_resumes_without_touching_existing(tmp_path):
    items = [{"source_clip_id": f"common_voice_id_{i}", "text": f"Kalimat nomor {i}."}
             for i in range(3)]
    first = FakeSynth()
    gt.generate_all(items[:2], ["v"], tmp_path, first, generator="g", base_seed=1, sr=SR,
                    log=lambda *_: None)
    kept = tmp_path / "v" / "common_voice_id_0.wav"
    before = (kept.stat().st_mtime_ns, kept.read_bytes())
    second = FakeSynth()
    rows = gt.generate_all(items, ["v"], tmp_path, second, generator="g", base_seed=1, sr=SR,
                           log=lambda *_: None)
    assert [c[1] for c in second.calls] == ["Kalimat nomor 2."]      # only the missing clip
    assert (kept.stat().st_mtime_ns, kept.read_bytes()) == before
    assert len(rows) == 3


def test_generate_all_same_audio_whatever_the_order(tmp_path):
    items = [{"source_clip_id": f"c{i}", "text": f"Kalimat {i}."} for i in range(3)]
    gt.generate_all(items, ["v"], tmp_path / "a", FakeSynth(), generator="g", base_seed=5,
                    sr=SR, log=lambda *_: None)
    gt.generate_all(items[::-1], ["v"], tmp_path / "b", FakeSynth(), generator="g", base_seed=5,
                    sr=SR, log=lambda *_: None)
    for i in range(3):
        assert (tmp_path / "a" / "v" / f"c{i}.wav").read_bytes() == \
               (tmp_path / "b" / "v" / f"c{i}.wav").read_bytes()


def test_bad_audio_is_not_written_and_run_goes_on(tmp_path):
    items = [{"source_clip_id": "c0", "text": "Kalimat."}, {"source_clip_id": "c1", "text": S1}]

    def synth(voice, text, seed):  # c0 never works, c1 does
        return np.array([np.nan]) if text == "Kalimat." else FakeSynth()(voice, text, seed)

    rows = gt.generate_all(items, ["v"], tmp_path, synth, generator="g", base_seed=1, sr=SR,
                           log=lambda *_: None, max_attempts=3)
    assert not (tmp_path / "v" / "c0.wav").exists()
    assert [r["source_clip_id"] for r in rows] == ["c1"]
    log = [json.loads(x) for x in (tmp_path / gt.RETRY_LOG).read_text("utf-8").splitlines()]
    assert log == [{"voice": "v", "source_clip_id": "c0", "text": "Kalimat.", "attempt": 2,
                    "seed": gt.clip_seed(1, "v", "Kalimat.", 2), "status": "failed"}]


def test_retry_seed_keeps_first_seed_and_differs():
    a = gt.clip_seed(2026, "omnivoice_f1", "tidak")
    assert a == gt.clip_seed(2026, "omnivoice_f1", "tidak", 0)
    seeds = {a, gt.clip_seed(2026, "omnivoice_f1", "tidak", 1),
             gt.clip_seed(2026, "omnivoice_f1", "tidak", 2)}
    assert len(seeds) == 3


def test_empty_draw_is_retried_with_next_seed_and_logged(tmp_path):
    items = [{"source_clip_id": "c0", "text": "tidak"}, {"source_clip_id": "c1", "text": S1}]
    first = gt.clip_seed(7, "v", "tidak")
    fake = FakeSynth()

    def synth(voice, text, seed):  # the first draw for "tidak" comes back empty
        return np.zeros(0) if seed == first else fake(voice, text, seed)

    rows = gt.generate_all(items, ["v"], tmp_path, synth, generator="g", base_seed=7, sr=SR,
                           log=lambda *_: None)
    assert [r["source_clip_id"] for r in rows] == ["c0", "c1"]
    audio, sr = sf.read(tmp_path / "v" / "c0.wav")
    assert sr == SR and audio.size > 0
    retry = gt.clip_seed(7, "v", "tidak", 1)
    assert ("v", "tidak", retry) in fake.calls
    log = [json.loads(x) for x in (tmp_path / gt.RETRY_LOG).read_text("utf-8").splitlines()]
    assert log == [{"voice": "v", "source_clip_id": "c0", "text": "tidak", "attempt": 1,
                    "seed": retry, "status": "ok"}]  # c1 worked first time: not logged


def test_config_voices_are_valid_design_attributes():
    import yaml
    cfg = yaml.safe_load(gt.DEFAULT_CONFIG.read_text(encoding="utf-8"))
    assert cfg["language"] == "id" and cfg["generator"] == "omnivoice"
    allowed = {"male", "female", "child", "teenager", "young adult", "middle-aged", "elderly",
               "very low pitch", "low pitch", "moderate pitch", "high pitch", "very high pitch"}
    assert len(cfg["voices"]) == 2
    for spec in cfg["voices"].values():
        assert set(a.strip() for a in spec["instruct"].split(",")) <= allowed
        assert isinstance(spec["design_seed"], int)


def test_near_silent_draw_is_retried(tmp_path):
    items = [{"source_clip_id": "c0", "text": "lima"}]
    first = gt.clip_seed(3, "v", "lima")
    fake = FakeSynth()

    def synth(voice, text, seed):  # first draw: faint noise that is not empty
        return 0.002 * np.ones(SR // 2) if seed == first else fake(voice, text, seed)

    rows = gt.generate_all(items, ["v"], tmp_path, synth, generator="g", base_seed=3, sr=SR,
                           log=lambda *_: None)
    assert len(rows) == 1
    audio, _ = sf.read(tmp_path / "v" / "c0.wav")
    assert np.sqrt(np.mean(audio ** 2)) >= gt.MIN_RMS
    log = [json.loads(x) for x in (tmp_path / gt.RETRY_LOG).read_text("utf-8").splitlines()]
    assert [(e["attempt"], e["status"]) for e in log] == [(1, "ok")]
