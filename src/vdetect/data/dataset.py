"""Torch datasets over a preprocessed split (manifest.csv + 16 kHz WAVs).

TrainCrops: one random window per file per epoch (zero-padded like make_windows when short),
            optional phone-channel augmentation (vdetect.data.channel.PhoneAugment).
EvalWindows: every window of every file (make_windows), so file scores = mean of window scores,
            exactly what the demo's verdict does.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch.utils.data import Dataset

from vdetect.data.windowing import make_windows

SR = 16000


def read_manifest(manifest: str | Path) -> pd.DataFrame:
    df = pd.read_csv(manifest)
    missing = {"path", "label"} - set(df.columns)
    if missing:
        raise ValueError(f"{manifest}: missing columns {sorted(missing)}")
    if not set(df["label"].unique()) <= {0, 1}:
        raise ValueError(f"{manifest}: labels must be 0 (bona fide) or 1 (spoof)")
    return df


def _load(path: Path) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if sr != SR or audio.ndim != 1:
        raise ValueError(f"{path}: expected preprocessed 16 kHz mono, got {sr} Hz {audio.shape}")
    return audio


class TrainCrops(Dataset):
    def __init__(self, manifest, audio_root=None, window_sec: float = 4.0, augment=None,
                 seed: int = 0):
        self.df = read_manifest(manifest)
        self.root = Path(audio_root) if audio_root else Path(manifest).parent
        self.win = int(round(window_sec * SR))
        self.augment = augment
        self.seed, self.epoch = seed, 0
        self._paths, self._labels = self.df["path"].tolist(), self.df["label"].to_numpy()

    def set_epoch(self, epoch: int) -> None:
        """Crops depend on (seed, epoch, index) only, so a resumed run sees the same crops."""
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i):
        audio = _load(self.root / self._paths[i])
        rng = np.random.default_rng([self.seed, self.epoch, i])
        if len(audio) > self.win:
            s = int(rng.integers(0, len(audio) - self.win + 1))
            audio = audio[s:s + self.win]
        else:
            audio = np.pad(audio, (0, self.win - len(audio)))
        if self.augment is not None:
            audio, _ = self.augment(audio, rng=rng)
        return torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)), int(self._labels[i])

    def labels(self) -> np.ndarray:
        return self.df["label"].to_numpy()


class EvalWindows(Dataset):
    """Item = (window, label, file index). Windows are computed lazily per file."""

    def __init__(self, manifest, audio_root=None, window_sec: float = 4.0, hop_sec: float = 2.0,
                 transform=None):
        self.df = read_manifest(manifest)
        self.root = Path(audio_root) if audio_root else Path(manifest).parent
        self.window_sec, self.hop_sec = window_sec, hop_sec
        self.transform = transform  # e.g. a fixed phone channel for phone-copy evaluation
        if "duration_s" in self.df.columns:
            n = [self._n_windows(d) for d in self.df["duration_s"]]
        else:
            n = [len(self._windows(i)) for i in range(len(self.df))]
        self.index = [(f, w) for f, k in enumerate(n) for w in range(k)]
        self._labels = self.df["label"].to_numpy()
        self._paths = self.df["path"].tolist()
        self._cache = (None, None)

    def _n_windows(self, dur: float) -> int:
        n = int(round(dur * SR))
        return len(make_windows(np.zeros(n, np.float32), SR, self.window_sec, self.hop_sec))

    def _windows(self, f: int) -> np.ndarray:
        if self._cache[0] != f:
            audio = _load(self.root / self._paths[f])
            if self.transform is not None:
                audio = self.transform(audio)
            self._cache = (f, make_windows(audio, SR, self.window_sec, self.hop_sec))
        return self._cache[1]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i):
        f, w = self.index[i]
        wins = self._windows(f)
        win = wins[min(w, len(wins) - 1)]
        return torch.from_numpy(win), int(self._labels[f]), f
