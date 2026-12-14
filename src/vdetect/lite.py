"""Last-resort detector that needs no GPU and no Colab: cheap spectral features + a small classifier.

Why it exists: the app must give real scores at the demo even if every Colab run fails. This model
trains on a laptop CPU in minutes from a subset of ASVspoof 2019 LA (scripts/train_lite.py) and
scores a 4 s window in a few milliseconds. It is a weak, classic baseline (LFCC statistics, as in
the ASVspoof 2019 LFCC-GMM baseline, plus the long-term average spectrum), NOT one of the paper's
experiments, and it generalises poorly beyond LA-style attacks. Prefer any trained E1a/E2/E3 model.

Features per 4 s window (16 kHz, already VAD-trimmed and loudness-normalised like the training data):
  - LFCC: 20 linear-frequency triangular filters 0-8 kHz -> log -> DCT, 20 coefficients + deltas +
    delta-deltas; mean and std over frames (120 values)
  - LTAS: log energy in 32 equal-width bands, mean over frames minus its own mean (gain-free),
    and std over frames (64 values)
  - spectral flatness, centroid and roll-off: mean and std over frames (6 values)
Frames more than 60 dB below the loudest frame (zero padding, silence) are left out.

Model file (.npz, no pickle, loads with numpy alone): feature mean/std + dense layers
(ReLU between them, one logit out; zero hidden layers = logistic regression) + meta JSON.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SR = 16000
N_FFT, WIN, HOP = 512, 400, 160
N_LFCC, N_BANDS = 20, 32
FEATURE_VERSION = 1


def _filterbank(n_filters: int, n_bins: int) -> np.ndarray:
    """Triangular filters equally spaced on a LINEAR frequency axis (LFCC), (n_filters, n_bins)."""
    edges = np.linspace(0, n_bins - 1, n_filters + 2)
    bins = np.arange(n_bins)
    fb = np.zeros((n_filters, n_bins), dtype=np.float64)
    for i in range(n_filters):
        lo, mid, hi = edges[i], edges[i + 1], edges[i + 2]
        up = (bins - lo) / (mid - lo)
        down = (hi - bins) / (hi - mid)
        fb[i] = np.clip(np.minimum(up, down), 0, None)
    return fb


def _dct_matrix(n_out: int, n_in: int) -> np.ndarray:
    k = np.arange(n_out)[:, None]
    n = np.arange(n_in)[None, :]
    m = np.cos(np.pi / n_in * (n + 0.5) * k) * np.sqrt(2.0 / n_in)
    m[0] /= np.sqrt(2.0)
    return m


def _delta(x: np.ndarray, width: int = 2) -> np.ndarray:
    """Regression deltas over frames (axis 0), edges repeated (HTK style)."""
    if len(x) < 2:
        return np.zeros_like(x)
    pad = np.pad(x, ((width, width), (0, 0)), mode="edge")
    num = sum(k * (pad[width + k:len(x) + width + k] - pad[width - k:len(x) + width - k])
              for k in range(1, width + 1))
    return num / (2 * sum(k * k for k in range(1, width + 1)))


_FB = _filterbank(N_LFCC, N_FFT // 2 + 1)
_DCT = _dct_matrix(N_LFCC, N_LFCC)
_WINDOW = np.hanning(WIN + 1)[:-1]
_BAND_EDGES = np.linspace(0, N_FFT // 2 + 1, N_BANDS + 1).astype(int)
_FREQS = np.linspace(0, SR / 2, N_FFT // 2 + 1)
FEATURE_DIM = 6 * N_LFCC + 2 * N_BANDS + 6


def power_spectrogram(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if len(x) < WIN:
        x = np.pad(x, (0, WIN - len(x)))
    n = 1 + (len(x) - WIN) // HOP
    idx = np.arange(WIN)[None, :] + HOP * np.arange(n)[:, None]
    frames = x[idx] * _WINDOW
    return np.abs(np.fft.rfft(frames, n=N_FFT, axis=1)) ** 2          # (frames, 257)


def features(window: np.ndarray) -> np.ndarray:
    """One window (n_samples,) -> (FEATURE_DIM,) float32. Finite for any input, silence included."""
    p = power_spectrogram(window) + 1e-10
    e = p.sum(1)
    keep = e > e.max() * 1e-6                                         # within 60 dB of the loudest
    if keep.sum() >= 3:
        p = p[keep]
    lfb = np.log(p @ _FB.T + 1e-10)
    c = lfb @ _DCT.T
    d1 = _delta(c)
    d2 = _delta(d1)
    lfcc = np.hstack([c, d1, d2])
    bands = np.log(np.add.reduceat(p, _BAND_EDGES[:-1], axis=1) + 1e-10)
    ltas = bands.mean(0)
    flat = np.exp(np.log(p).mean(1)) / p.mean(1)
    cent = (p * _FREQS).sum(1) / p.sum(1) / (SR / 2)
    cum = np.cumsum(p, 1)
    roll = (cum < 0.95 * cum[:, -1:]).sum(1) / p.shape[1]
    out = np.concatenate([lfcc.mean(0), lfcc.std(0), ltas - ltas.mean(), bands.std(0),
                          [flat.mean(), flat.std(), cent.mean(), cent.std(), roll.mean(), roll.std()]])
    return out.astype(np.float32)


class LiteModel:
    def __init__(self, mean: np.ndarray, std: np.ndarray, weights: list[np.ndarray],
                 biases: list[np.ndarray], meta: dict | None = None):
        if len(weights) != len(biases) or not weights:
            raise ValueError("need one bias per weight matrix")
        if weights[-1].shape[1] != 1:
            raise ValueError("the last layer must output one logit")
        self.mean, self.std = mean.astype(np.float32), std.astype(np.float32)
        self.weights = [w.astype(np.float32) for w in weights]
        self.biases = [b.astype(np.float32) for b in biases]
        self.meta = meta or {}

    def logits_from_features(self, f: np.ndarray) -> np.ndarray:
        h = (np.atleast_2d(f) - self.mean) / self.std
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            h = h @ w + b
            if i < len(self.weights) - 1:
                h = np.maximum(h, 0.0)
        return h[:, 0]

    def logit(self, window: np.ndarray) -> float:
        return float(self.logits_from_features(features(window))[0])

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {"mean": self.mean, "std": self.std, "n_layers": np.array(len(self.weights))}
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            arrays[f"w{i}"], arrays[f"b{i}"] = w, b
        meta = {**self.meta, "feature_version": FEATURE_VERSION, "feature_dim": FEATURE_DIM}
        arrays["meta"] = np.array(json.dumps(meta))
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez(tmp, **arrays)
        tmp.replace(path)

    @classmethod
    def load(cls, path: str | Path) -> "LiteModel":
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        if meta.get("feature_version") != FEATURE_VERSION or meta.get("feature_dim") != FEATURE_DIM:
            raise ValueError(f"{path}: made with feature version {meta.get('feature_version')}, "
                             f"this code computes version {FEATURE_VERSION}; retrain it")
        n = int(z["n_layers"])
        return cls(z["mean"], z["std"], [z[f"w{i}"] for i in range(n)],
                   [z[f"b{i}"] for i in range(n)], meta)

    def meta_summary(self) -> dict:
        keys = ("classifier", "dev_eer_file", "dev_eer_window", "n_train_files", "trained_at")
        return {k: self.meta[k] for k in keys if k in self.meta}
