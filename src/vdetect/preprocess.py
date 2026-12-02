"""Audio preprocessing: mono 16 kHz -> VAD trim -> optional phone copy -> loudness norm.

Order matters:
  1. load, downmix to mono, resample to 16 kHz
  2. trim leading/trailing non-speech with silero-vad (pauses inside speech are kept)
  3. optional phone copy: 8 kHz + Opus narrowband (ffmpeg/libopus), back to 16 kHz.
     Done AFTER the VAD trim so a clean file and its phone copy share the same trim points.
  4. normalise integrated loudness to -23 LUFS (pyloudnorm, ITU-R BS.1770).
     Done LAST so phone copies are at the same loudness as clean files.

Windowing is NOT reimplemented here; `windows()` calls vdetect.data.windowing.make_windows.
"""
from __future__ import annotations

import csv
import functools
import os
import shutil
import subprocess
import warnings
from dataclasses import dataclass
from math import gcd
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from vdetect.data.windowing import make_windows

SR = 16000
TARGET_LUFS = -23.0
MIN_LOUDNESS_SEC = 0.4  # one BS.1770 gating block; pyloudnorm cannot measure shorter audio
AUDIO_EXTS = (".wav", ".flac", ".mp3", ".ogg")
MANIFEST_COLS = ("path", "label", "dataset", "speaker_id", "duration_s")

# Phone copy codec (see docs/DECISIONS.md)
PHONE_SR = 8000
OPUS_BITRATE = "12k"
OPUS_APPLICATION = "voip"

# A speech detector maps 16 kHz mono float32 audio to [(start_sample, end_sample), ...].
SpeechDetector = Callable[[np.ndarray], list[tuple[int, int]]]


# ---------------------------------------------------------------- load / resample

def resample(audio: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return np.asarray(audio, dtype=np.float32)
    g = gcd(sr_in, sr_out)
    return resample_poly(audio, sr_out // g, sr_in // g).astype(np.float32)


def to_mono_16k(audio: np.ndarray, sr: int) -> np.ndarray:
    """(n,) or (n, channels) at any rate -> (n',) float32 at 16 kHz. Channels are averaged."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    return resample(audio, sr, SR)


def load_audio(path: str | Path) -> np.ndarray:
    """Load any supported audio file as mono 16 kHz float32."""
    try:
        audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    except sf.LibsndfileError:
        import librosa  # fallback decoder (audioread/ffmpeg) for formats libsndfile lacks
        audio, sr = librosa.load(str(path), sr=None, mono=False)
        audio = audio.T if audio.ndim == 2 else audio
    return to_mono_16k(audio, sr)


# ---------------------------------------------------------------- VAD trim

@functools.lru_cache(maxsize=1)
def _silero_model():
    from silero_vad import load_silero_vad
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)  # torch.jit.load deprecation
        return load_silero_vad()


def silero_speech(audio: np.ndarray, threshold: float = 0.5,
                  speech_pad_ms: int = 30) -> list[tuple[int, int]]:
    """Speech segments (sample indices) from silero-vad. Model ships with the pip package."""
    import torch
    from silero_vad import get_speech_timestamps
    ts = get_speech_timestamps(torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)),
                               _silero_model(), threshold=threshold, sampling_rate=SR,
                               speech_pad_ms=speech_pad_ms)
    return [(t["start"], t["end"]) for t in ts]


def trim_silence(audio: np.ndarray, detector: SpeechDetector = silero_speech) -> np.ndarray | None:
    """Cut audio before the first and after the last speech segment.

    Everything between first start and last end is kept, including pauses.
    Returns None if no speech is found.
    """
    segs = detector(audio)
    if not segs:
        return None
    start, end = min(s for s, _ in segs), max(e for _, e in segs)
    return audio[start:end]


# ---------------------------------------------------------------- loudness

def normalize_loudness(audio: np.ndarray, target_lufs: float = TARGET_LUFS) -> np.ndarray:
    """Scale to target integrated loudness. If that would clip, scale peak down to 0.999 instead.

    Raises ValueError for audio shorter than MIN_LOUDNESS_SEC or digital silence.
    """
    import pyloudnorm as pyln
    if len(audio) < MIN_LOUDNESS_SEC * SR:
        raise ValueError(f"too short for loudness measurement ({len(audio) / SR:.2f} s)")
    loudness = pyln.Meter(SR).integrated_loudness(audio)
    if not np.isfinite(loudness):
        raise ValueError("silent audio, loudness undefined")
    out = audio * np.float32(10 ** ((target_lufs - loudness) / 20))
    peak = np.abs(out).max()
    if peak > 0.999:
        out = out * np.float32(0.999 / peak)
    return out.astype(np.float32)


# ---------------------------------------------------------------- phone copy

def find_ffmpeg() -> str | None:
    """ffmpeg from env var VDETECT_FFMPEG, else PATH."""
    return os.environ.get("VDETECT_FFMPEG") or shutil.which("ffmpeg")


def has_libopus(ffmpeg: str | None = None) -> bool:
    ffmpeg = ffmpeg or find_ffmpeg()
    if not ffmpeg:
        return False
    try:
        out = subprocess.run([ffmpeg, "-hide_banner", "-encoders"], capture_output=True,
                             text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return False
    return any(line.split()[1:2] == ["libopus"] for line in out.splitlines())


def require_libopus(ffmpeg: str | None = None) -> str:
    """Return the ffmpeg path, or raise with an actionable message if libopus is unavailable."""
    ffmpeg = ffmpeg or find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found. Put it on PATH or set VDETECT_FFMPEG to ffmpeg.exe.")
    if not has_libopus(ffmpeg):
        raise RuntimeError(f"{ffmpeg} has no libopus encoder; install an ffmpeg build with libopus.")
    return ffmpeg


def phone_copy(audio: np.ndarray, ffmpeg: str | None = None) -> np.ndarray:
    """16 kHz -> 8 kHz -> Opus narrowband (OPUS_BITRATE, voip) -> decode -> 16 kHz.

    Output has the same length as the input (codec delay is handled by the Ogg pre-skip;
    any remaining length difference is trimmed/zero-padded at the end).
    """
    ffmpeg = require_libopus(ffmpeg)
    nb = resample(audio, SR, PHONE_SR)
    enc = subprocess.run(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "f32le", "-ar", str(PHONE_SR),
         "-ac", "1", "-i", "pipe:0", "-c:a", "libopus", "-b:a", OPUS_BITRATE,
         "-application", OPUS_APPLICATION, "-f", "ogg", "pipe:1"],
        input=nb.astype("<f4").tobytes(), capture_output=True, check=True).stdout
    dec = subprocess.run(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "ogg", "-i", "pipe:0",
         "-f", "f32le", "-ac", "1", "-ar", str(PHONE_SR), "pipe:1"],
        input=enc, capture_output=True, check=True).stdout
    out = resample(np.frombuffer(dec, dtype="<f4"), PHONE_SR, SR)
    if len(out) >= len(audio):
        return out[: len(audio)]
    return np.pad(out, (0, len(audio) - len(out))).astype(np.float32)


# ---------------------------------------------------------------- pipeline

def preprocess(audio: np.ndarray, detector: SpeechDetector = silero_speech, phone: bool = False,
               target_lufs: float = TARGET_LUFS, ffmpeg: str | None = None) -> np.ndarray | None:
    """Mono 16 kHz audio -> trimmed, (phone-coded,) loudness-normalised. None if no speech."""
    audio = trim_silence(audio, detector)
    if audio is None:
        return None
    if phone:
        audio = phone_copy(audio, ffmpeg)
    return normalize_loudness(audio, target_lufs)


def windows(audio: np.ndarray, window_sec: float = 4.0, hop_sec: float = 2.0) -> np.ndarray:
    """Model input windows from preprocessed audio (delegates to make_windows)."""
    return make_windows(audio, sr=SR, window_sec=window_sec, hop_sec=hop_sec)


@dataclass
class FileMeta:
    label: int
    speaker_id: str = ""


def iter_audio(in_dir: Path) -> Iterable[Path]:
    return sorted(p for p in in_dir.rglob("*") if p.suffix.lower() in AUDIO_EXTS)


def resolve_workers(workers="auto") -> int:
    """Worker processes for preprocessing. "auto" = every CPU core; 0 or 1 = no pool."""
    if workers is None or workers == "auto":
        try:
            return len(os.sched_getaffinity(0))
        except AttributeError:  # Windows / macOS
            return os.cpu_count() or 1
    return int(workers)


def _init_worker() -> None:
    """One torch thread per worker: N workers x N threads would oversubscribe the cores."""
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass


def _process_one(job):
    """Worker: preprocess one file and write its WAV. -> (rel, (out_rel, duration_s) | None, reason)."""
    src, rel, out_dir, detector, phone, target_lufs, ffmpeg = job
    try:
        audio = preprocess(load_audio(src), detector, phone, target_lufs, ffmpeg)
        if audio is None:
            raise ValueError("no speech detected")
    except ValueError as e:
        return rel, None, str(e)
    out_rel = Path(rel).with_suffix(".wav").as_posix()
    dst = Path(out_dir) / out_rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), audio, SR, subtype="PCM_16")
    return rel, (out_rel, round(len(audio) / SR, 3)), None


def process_files(in_dir: str | Path, rels: list[str], out_dir: str | Path, dataset: str,
                  meta: Callable[[str], FileMeta], detector: SpeechDetector = silero_speech,
                  phone: bool = False, target_lufs: float = TARGET_LUFS,
                  ffmpeg: str | None = None, workers="auto") -> tuple[list[dict], list[dict]]:
    """Preprocess the files `rels` (POSIX paths relative to in_dir) into out_dir as .wav.

    Files are processed in parallel by `workers` processes (each file is independent, so the
    output does not depend on the worker count); rows come back in the order of `rels`.
    `meta` is only called in this process. Returns (manifest rows, skipped rows).
    """
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    in_dir, out_dir = Path(in_dir), Path(out_dir)
    if phone:
        ffmpeg = require_libopus(ffmpeg)  # fail before touching any file
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(in_dir / rel, rel, out_dir, detector, phone, target_lufs, ffmpeg) for rel in rels]
    n = min(resolve_workers(workers), len(jobs))
    rows, skipped = [], []
    # "spawn", not fork: forking a multi-threaded parent (a Jupyter kernel, torch) can deadlock.
    ex = (ProcessPoolExecutor(n, mp_context=multiprocessing.get_context("spawn"),
                              initializer=_init_worker) if n > 1 else None)
    try:
        results = ex.map(_process_one, jobs, chunksize=4) if ex else map(_process_one, jobs)
        for rel, ok, reason in results:
            if ok is None:
                skipped.append({"path": rel, "reason": reason})
                continue
            m = meta(rel)
            rows.append({"path": ok[0], "label": m.label, "dataset": dataset,
                         "speaker_id": m.speaker_id, "duration_s": ok[1]})
    finally:
        if ex:
            ex.shutdown()
    return rows, skipped


def process_folder(in_dir: str | Path, out_dir: str | Path, dataset: str,
                   meta: Callable[[str], FileMeta], detector: SpeechDetector = silero_speech,
                   phone: bool = False, target_lufs: float = TARGET_LUFS,
                   ffmpeg: str | None = None, workers=0) -> tuple[list[dict], list[dict]]:
    """Preprocess every audio file under in_dir into out_dir (same relative layout, .wav).

    `meta(rel_path)` gives label/speaker for an input path relative to in_dir (POSIX style).
    Writes out_dir/manifest.csv (MANIFEST_COLS; path relative to out_dir) and, if any file was
    dropped, out_dir/skipped.csv (path, reason). Returns (manifest rows, skipped rows).
    `workers`: processes in parallel ("auto" = all cores; 0 = in this process).
    """
    in_dir, out_dir = Path(in_dir), Path(out_dir)
    rels = [src.relative_to(in_dir).as_posix() for src in iter_audio(in_dir)]
    rows, skipped = process_files(in_dir, rels, out_dir, dataset, meta, detector, phone,
                                  target_lufs, ffmpeg, workers)
    _write_csv(out_dir / "manifest.csv", MANIFEST_COLS, rows)
    if skipped:
        _write_csv(out_dir / "skipped.csv", ("path", "reason"), skipped)
    return rows, skipped


def _write_csv(path: Path, cols: Iterable[str], rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cols))
        w.writeheader()
        w.writerows(rows)
