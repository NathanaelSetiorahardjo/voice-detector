import csv
import importlib.util
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import pytest
import soundfile as sf

from vdetect import preprocess as pp

SR = pp.SR

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "preprocess.py"
_spec = importlib.util.spec_from_file_location("preprocess_cli", _SCRIPT)
cli = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cli)

needs_opus = pytest.mark.skipif(not pp.has_libopus(), reason="ffmpeg with libopus not available")


def tone(freq, sec, sr=SR, amp=0.3):
    t = np.arange(int(sec * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def silence(sec, sr=SR):
    return np.zeros(int(sec * sr), dtype=np.float32)


def band_energy(x, lo, hi, sr=SR):
    spec = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / sr)
    return spec[(f >= lo) & (f < hi)].sum()


def energy_detector(x):
    """Stand-in for silero: one segment per run of non-silent 10 ms frames."""
    hop = SR // 100
    active = [np.abs(x[i:i + hop]).max() > 1e-3 for i in range(0, len(x), hop)]
    segs, start = [], None
    for k, a in enumerate(active + [False]):
        if a and start is None:
            start = k * hop
        elif not a and start is not None:
            segs.append((start, min(k * hop, len(x))))
            start = None
    return segs


# ---------------------------------------------------------------- load / resample

def test_stereo_44k_to_mono_16k():
    x = tone(440, 1.0, sr=44100)
    stereo = np.stack([x, x], axis=1)
    y = pp.to_mono_16k(stereo, 44100)
    assert y.dtype == np.float32 and y.ndim == 1
    assert len(y) == SR
    f = np.fft.rfftfreq(len(y), 1 / SR)[np.argmax(np.abs(np.fft.rfft(y)))]
    assert abs(f - 440) <= 1


def test_load_audio_from_file(tmp_path):
    p = tmp_path / "a.flac"
    sf.write(p, np.stack([tone(300, 0.5, 22050), silence(0.5, 22050)], axis=1), 22050)
    y = pp.load_audio(p)
    assert len(y) == SR // 2
    assert np.abs(y).max() == pytest.approx(0.15, abs=0.01)  # mean of tone and silent channel


# ---------------------------------------------------------------- VAD trim

def test_trim_keeps_inner_pause():
    x = np.concatenate([silence(1), tone(200, 1), silence(0.5), tone(200, 1), silence(2)])
    y = pp.trim_silence(x, energy_detector)
    assert len(y) == int(2.5 * SR)                    # tone + inner pause + tone
    assert np.abs(y[SR + 100: int(1.5 * SR) - 100]).max() == 0   # pause still there


def test_trim_no_speech_returns_none():
    assert pp.trim_silence(silence(2), energy_detector) is None


def test_silero_finds_no_speech_in_silence():
    # Real silero model, loaded from the pip package (no download).
    assert pp.silero_speech(silence(2)) == []


# ---------------------------------------------------------------- loudness

@pytest.mark.parametrize("amp", [0.01, 0.3])
def test_loudness_normalised_to_target(amp):
    y = pp.normalize_loudness(tone(1000, 3, amp=amp))
    assert pyln.Meter(SR).integrated_loudness(y) == pytest.approx(-23.0, abs=0.1)


def test_loudness_never_clips():
    # A quiet tone with one huge spike: reaching -23 LUFS would push the spike past 1.0.
    x = tone(1000, 3, amp=0.001)
    x[100] = 0.5
    y = pp.normalize_loudness(x)
    assert np.abs(y).max() <= 0.999 + 1e-6


def test_loudness_rejects_too_short_and_silent():
    with pytest.raises(ValueError):
        pp.normalize_loudness(tone(1000, 0.2))
    with pytest.raises(ValueError):
        pp.normalize_loudness(silence(1))


# ---------------------------------------------------------------- phone copy

def test_require_libopus_missing_ffmpeg(monkeypatch):
    monkeypatch.setenv("VDETECT_FFMPEG", str(Path("does/not/exist/ffmpeg.exe")))
    with pytest.raises(RuntimeError, match="libopus"):
        pp.require_libopus()


@needs_opus
def test_phone_copy_is_narrowband_same_length():
    x = tone(500, 2) + tone(6000, 2)
    y = pp.phone_copy(x)
    assert y.dtype == np.float32 and len(y) == len(x)
    mid = slice(SR // 2, 3 * SR // 2)  # avoid codec start-up
    assert band_energy(y[mid], 400, 600) > 0.3 * band_energy(x[mid], 400, 600)
    assert band_energy(y[mid], 5000, 7000) < 1e-3 * band_energy(x[mid], 5000, 7000)


# ---------------------------------------------------------------- windows

def test_windows_reuse_make_windows():
    w = pp.windows(np.ones(10 * SR, dtype=np.float32))
    assert w.shape == (4, 4 * SR)


# ---------------------------------------------------------------- folder + manifest

def _make_input(root: Path):
    (root / "spk1").mkdir(parents=True)
    sf.write(root / "spk1" / "a.wav",
             np.concatenate([silence(1, 22050), tone(300, 2, 22050), silence(1, 22050)]), 22050)
    sf.write(root / "spk1" / "b.flac", np.concatenate([tone(300, 1), silence(0.3), tone(400, 1)]), SR)
    sf.write(root / "empty.wav", silence(2), SR)
    (root / "notes.txt").write_text("not audio")


def _read_csv(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_process_folder_manifest(tmp_path):
    src, out = tmp_path / "in", tmp_path / "out"
    _make_input(src)
    meta = {"spk1/a.wav": pp.FileMeta(1, "spk1"), "spk1/b.flac": pp.FileMeta(0, "spk1"),
            "empty.wav": pp.FileMeta(0, "")}
    rows, skipped = pp.process_folder(src, out, "toy", meta.__getitem__, energy_detector)

    man = _read_csv(out / "manifest.csv")
    assert list(man[0].keys()) == list(pp.MANIFEST_COLS)
    assert [r["path"] for r in man] == ["spk1/a.wav", "spk1/b.wav"]
    assert [r["label"] for r in man] == ["1", "0"]
    assert {r["dataset"] for r in man} == {"toy"}
    assert {r["speaker_id"] for r in man} == {"spk1"}
    assert float(man[0]["duration_s"]) == pytest.approx(2.0, abs=0.02)   # silence trimmed
    assert float(man[1]["duration_s"]) == pytest.approx(2.3, abs=0.02)   # inner pause kept
    assert _read_csv(out / "skipped.csv") == [{"path": "empty.wav", "reason": "no speech detected"}]

    y, sr = sf.read(out / "spk1" / "a.wav")
    assert sr == SR and y.ndim == 1
    assert pyln.Meter(SR).integrated_loudness(y) == pytest.approx(-23.0, abs=0.2)


@needs_opus
def test_process_folder_phone(tmp_path):
    src, out = tmp_path / "in", tmp_path / "out"
    _make_input(src)
    rows, _ = pp.process_folder(src, out, "toy", lambda _r: pp.FileMeta(0), energy_detector,
                                phone=True)
    clean, _ = pp.process_folder(src, tmp_path / "clean", "toy", lambda _r: pp.FileMeta(0),
                                 energy_detector)
    assert [r["duration_s"] for r in rows] == [r["duration_s"] for r in clean]  # same trim points


def test_cli_requires_meta_for_every_file(tmp_path, capsys):
    src = tmp_path / "in"
    _make_input(src)
    meta = tmp_path / "meta.csv"
    meta.write_text("path,label,speaker_id\nspk1/a.wav,1,spk1\n", encoding="utf-8")
    assert cli.main([str(src), str(tmp_path / "out"), "--dataset", "toy", "--meta", str(meta)]) == 1
    assert "no row" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_cli_phone_without_ffmpeg_stops(tmp_path, monkeypatch, capsys):
    src = tmp_path / "in"
    _make_input(src)
    monkeypatch.setenv("VDETECT_FFMPEG", str(tmp_path / "no-ffmpeg.exe"))
    assert cli.main([str(src), str(tmp_path / "out"), "--dataset", "toy", "--label", "0",
                     "--phone"]) == 1
    assert "libopus" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
