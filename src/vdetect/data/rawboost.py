"""RawBoost data augmentation (Tak et al., ICASSP 2022), for E2 training.

Port of RawBoost.py / process_Rawboost_feature from github.com/TakHemlata/SSL_Anti-spoofing with
the reference's default parameters, made reproducible: every random draw comes from the `rng`
passed in (TrainCrops seeds it by (seed, epoch, file index)), never from global numpy state.

Algorithms (same numbering as the reference `--algo`):
  1 LnL: linear and non-linear convolutive noise (random notch-filter banks on x, x^2, ... x^N_f)
  2 ISD: impulsive signal-dependent additive noise
  3 SSI: stationary signal-independent additive noise (coloured, SNR 10-40 dB)
  4 = 1+2+3 in series, 5 = 1+2 in series (the reference LA setting), 6 = 1+3, 7 = 2+3,
  8 = 1 and 2 in parallel (averaged)
Applied to the 4 s training crop (the reference applies it to the whole file before cropping).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

SR = 16000


@dataclass(frozen=True)
class RawBoostParams:  # reference main_SSL_LA.py defaults
    nBands: int = 5
    minF: float = 20
    maxF: float = 8000
    minBW: float = 100
    maxBW: float = 1000
    minCoeff: int = 10
    maxCoeff: int = 100
    minG: float = 0
    maxG: float = 0
    minBiasLinNonLin: float = 5
    maxBiasLinNonLin: float = 20
    N_f: int = 5
    P: float = 10
    g_sd: float = 2
    SNRmin: float = 10
    SNRmax: float = 40


def _norm(x: np.ndarray, always: bool) -> np.ndarray:
    m = np.max(np.abs(x))
    if m > 0 and (always or m > 1):
        x = x / m
    return x


def _uniform(r: np.random.Generator, low: float, high: float) -> float:
    """low + (high - low) * U[0, 1), like the reference's legacy np.random.uniform, which also
    accepts high < low (the non-linear gain range is (-5, -20) dB). Generator.uniform refuses it."""
    return low + (high - low) * r.random()


def _notch_coeffs(r: np.random.Generator, p: RawBoostParams, minG: float, maxG: float,
                  fs: int) -> np.ndarray:
    b = np.ones(1)
    for _ in range(p.nBands):
        fc = _uniform(r, p.minF, p.maxF)
        bw = _uniform(r, p.minBW, p.maxBW)
        c = int(_uniform(r, p.minCoeff, p.maxCoeff))
        if c % 2 == 0:
            c += 1  # odd length: firwin band-pass needs a type I filter
        f1 = max(fc - bw / 2, 1e-3)
        f2 = min(fc + bw / 2, fs / 2 - 1e-3)
        b = np.convolve(signal.firwin(c, [f1, f2], window="hamming", fs=fs), b)
    g = _uniform(r, minG, maxG) if minG != maxG else minG
    _, h = signal.freqz(b, 1, fs=fs)
    return 10 ** (g / 20) * b / np.max(np.abs(h))


def _fir(x: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Filter and remove the group delay, same length as x (reference filterFIR)."""
    n = len(b) + 1
    xp = np.pad(x, (0, n))
    y = signal.oaconvolve(xp, b)[:len(xp)]  # = lfilter(b, 1, xp) for an FIR, ~4x faster
    return y[n // 2: n // 2 + len(x)]


def lnl_convolutive(x, r, p: RawBoostParams, fs=SR):
    y = np.zeros_like(x)
    minG, maxG = p.minG, p.maxG
    xp = x
    for i in range(p.N_f):
        if i == 1:  # higher-order (non-linear) terms are attenuated
            minG, maxG = p.minG - p.minBiasLinNonLin, p.maxG - p.maxBiasLinNonLin
        if i:
            xp = xp * x  # x^(i+1) by repeated product: np.power(x, k) was ~40% of RawBoost's time
        y += _fir(xp, _notch_coeffs(r, p, minG, maxG, fs))
    return _norm(y - y.mean(), always=False)


def isd_additive(x, r, p: RawBoostParams):
    beta = _uniform(r, 0, p.P)
    y = x.copy()
    n = int(len(x) * beta / 100)
    idx = r.permutation(len(x))[:n]
    f_r = (2 * r.random(n) - 1) * (2 * r.random(n) - 1)
    y[idx] = x[idx] + p.g_sd * x[idx] * f_r
    return _norm(y, always=False)


def ssi_additive(x, r, p: RawBoostParams, fs=SR):
    noise = _fir(r.normal(0, 1, len(x)), _notch_coeffs(r, p, p.minG, p.maxG, fs))
    noise = _norm(noise, always=True)
    snr = _uniform(r, p.SNRmin, p.SNRmax)
    nn_ = np.linalg.norm(noise)
    if nn_ == 0:
        return x
    return x + noise / nn_ * np.linalg.norm(x) / 10.0 ** (0.05 * snr)


ALGOS = {
    1: ("lnl",), 2: ("isd",), 3: ("ssi",), 4: ("lnl", "isd", "ssi"), 5: ("lnl", "isd"),
    6: ("lnl", "ssi"), 7: ("isd", "ssi"),
}


class RawBoost:
    """Callable augmenter with the PhoneAugment interface: aug(x, rng=rng) -> (x, info)."""

    def __init__(self, algo: int = 5, params: RawBoostParams | None = None, seed: int = 0):
        if algo not in ALGOS and algo != 8:
            raise ValueError(f"RawBoost algo must be 1-8, got {algo}")
        self.algo, self.p = algo, params or RawBoostParams()
        self.rng = np.random.default_rng(seed)

    def __call__(self, x: np.ndarray, sr: int = SR, rng: np.random.Generator | None = None):
        if sr != SR:
            raise ValueError(f"RawBoost expects {SR} Hz, got {sr}")
        r = rng if rng is not None else self.rng
        x = np.asarray(x, dtype=np.float64)
        fn = {"lnl": lambda v: lnl_convolutive(v, r, self.p), "isd": lambda v: isd_additive(v, r, self.p),
              "ssi": lambda v: ssi_additive(v, r, self.p)}
        if self.algo == 8:
            y = _norm(lnl_convolutive(x, r, self.p) + isd_additive(x, r, self.p), always=False)
        else:
            y = x
            for step in ALGOS[self.algo]:
                y = fn[step](y)
        return y.astype(np.float32), {"rawboost": self.algo}


class Chain:
    """Apply augmenters in order (e.g. RawBoost, then a random phone channel), sharing one rng."""

    def __init__(self, *augs):
        self.augs = [a for a in augs if a is not None]

    def __call__(self, x, sr: int = SR, rng: np.random.Generator | None = None):
        info = {}
        for a in self.augs:
            x, i = a(x, sr=sr, rng=rng)
            if i:
                info.update(i)
        return x, (info or None)
