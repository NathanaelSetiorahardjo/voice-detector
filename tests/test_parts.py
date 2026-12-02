"""Parallel preprocessing and part-wise (resumable) split processing for 01_data_prep."""
import csv
import functools
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from vdetect import preprocess as pp
from vdetect.data.parts import extract_split, preprocess_split_in_parts

SR = 16000
ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("colab_dry_run", ROOT / "scripts" / "colab_dry_run.py")
dry = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dry)


def energy_detector(x):
    """Module-level (picklable for worker processes): frames above -40 dBFS RMS are speech."""
    n = 320
    segs = [(i, i + n) for i in range(0, len(x) - n + 1, n)
            if np.sqrt(np.mean(x[i:i + n] ** 2)) > 0.01]
    return segs


def make_input(root: Path, n=8):
    """n files of synthetic voiced speech (silero-vad accepts it) + one silent file."""
    root.mkdir(parents=True, exist_ok=True)
    meta = {}
    for i in range(n):
        rel = f"spk{i % 2}/u{i}.flac"
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        sf.write(root / rel, dry.voiced(1.0 + 0.5 * (i % 4), i, spoof=i % 2 == 1), SR, format="FLAC")
        meta[rel] = pp.FileMeta(i % 2, f"spk{i % 2}")
    sf.write(root / "silent.wav", np.zeros(2 * SR, np.float32), SR)
    meta["silent.wav"] = pp.FileMeta(0, "x")
    return meta


def read_csv(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def wav_bytes(d: Path):
    return {p.relative_to(d).as_posix(): p.read_bytes() for p in sorted(d.rglob("*.wav"))}


def test_parallel_output_identical_to_serial(tmp_path):
    """Real silero-vad: the worker count must not change a single byte or manifest row."""
    meta = make_input(tmp_path / "in")
    a = pp.process_folder(tmp_path / "in", tmp_path / "serial", "toy", meta.__getitem__, workers=0)
    b = pp.process_folder(tmp_path / "in", tmp_path / "par", "toy", meta.__getitem__, workers=3)
    assert a == b
    # how many synthetic clips silero keeps varies by platform; the property is serial == parallel
    assert a[0] and {"path": "silent.wav", "reason": "no speech detected"} in a[1]
    assert wav_bytes(tmp_path / "serial") == wav_bytes(tmp_path / "par")
    assert (tmp_path / "serial" / "manifest.csv").read_bytes() == \
        (tmp_path / "par" / "manifest.csv").read_bytes()


def test_resolve_workers():
    assert pp.resolve_workers(0) == 0 and pp.resolve_workers("2") == 2
    assert pp.resolve_workers("auto") >= 1


def test_parts_resume_after_crash_matches_one_pass(tmp_path):
    meta = make_input(tmp_path / "in")
    det = energy_detector
    # reference: everything in one part
    ref = tmp_path / "ref"
    preprocess_split_in_parts(tmp_path / "in", ref, "toy", meta, tmp_path / "w0", part_size=100,
                              workers=2, detector=det, log=lambda *_: None)

    dst = tmp_path / "drive"
    calls = []

    def die_on_second_upload(n):
        calls.append(n)
        if len(calls) == 2:
            raise RuntimeError("session died")

    with pytest.raises(RuntimeError, match="session died"):
        preprocess_split_in_parts(tmp_path / "in", dst, "toy", meta, tmp_path / "w1", part_size=4,
                                  workers=2, detector=det, before_upload=die_on_second_upload,
                                  log=lambda *_: None)
    assert (dst / "part_000.csv").exists() and not (dst / "part_001.csv").exists()
    assert not (dst / "manifest.csv").exists()

    logs = []
    kept, skipped = preprocess_split_in_parts(tmp_path / "in", dst, "toy", meta, tmp_path / "w2",
                                              part_size=4, workers=2, detector=det,
                                              log=logs.append)
    assert any("part 1/3 already saved" in m for m in logs)          # part 0 was not redone
    assert (kept, skipped) == (8, 1)
    assert sorted(p.name for p in dst.iterdir()) == [
        "audio_000.zip", "audio_001.zip", "audio_002.zip", "manifest.csv", "skipped.csv"]
    # same manifest, skipped list and audio as the one-pass run
    assert read_csv(dst / "manifest.csv") == read_csv(ref / "manifest.csv")
    assert read_csv(dst / "skipped.csv") == read_csv(ref / "skipped.csv")
    a, b = tmp_path / "xa", tmp_path / "xb"
    assert extract_split(dst, a, tmp_path) == 3 and extract_split(ref, b, tmp_path) == 1
    assert wav_bytes(a) == wav_bytes(b)
    assert [r["path"] for r in read_csv(dst / "manifest.csv")] == sorted(wav_bytes(a))

    # finished split: a re-run does nothing
    assert preprocess_split_in_parts(tmp_path / "in", dst, "toy", meta, tmp_path / "w3",
                                     part_size=4, detector=det, log=lambda *_: None) == (8, 1)


def test_parts_refuse_other_part_size_and_missing_meta(tmp_path):
    meta = make_input(tmp_path / "in", n=4)
    dst = tmp_path / "drive"
    kw = dict(workers=0, detector=energy_detector, log=lambda *_: None)
    with pytest.raises(RuntimeError):
        preprocess_split_in_parts(tmp_path / "in", dst, "toy", meta, tmp_path / "w", part_size=2,
                                  before_upload=functools.partial(_raise), **kw)
    with pytest.raises(RuntimeError, match="another file list or part size"):
        preprocess_split_in_parts(tmp_path / "in", dst, "toy", meta, tmp_path / "w", part_size=3, **kw)
    del meta["silent.wav"]
    with pytest.raises(ValueError, match="no meta row"):
        preprocess_split_in_parts(tmp_path / "in", tmp_path / "d2", "toy", meta, tmp_path / "w",
                                  **kw)


def _raise(_n):
    raise RuntimeError("stop")


def test_extract_split_reads_old_single_zip(tmp_path):
    """Splits made before parts existed have one audio.zip; extraction must still work."""
    import zipfile
    src = tmp_path / "split"
    src.mkdir()
    with zipfile.ZipFile(src / "audio.zip", "w") as z:
        z.writestr("a/b.wav", b"x")
    assert extract_split(src, tmp_path / "out", tmp_path) == 1
    assert (tmp_path / "out" / "a" / "b.wav").read_bytes() == b"x"
