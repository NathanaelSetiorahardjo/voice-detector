"""Content-free "shortcut" features: can a detector separate bona fide from spoof without looking
at the voice at all?

ASVspoof 2019 LA is known to leak the label through non-speech cues (silence length, Müller et al.
2021; bandwidth and noise floor). Our preprocessing already trims leading/trailing non-speech with
silero-vad, so this module measures what is LEFT after preprocessing:

  duration_s      length of the preprocessed file
  pause_frac      share of 20 ms frames more than 40 dB below the loudest frame (pauses inside speech)
  edge_quiet_s    quiet time still left at the start + end after the VAD trim
  noise_floor_db  10th-percentile frame energy relative to the median frame (background noise level)
  hf_ratio        share of spectral energy above 4 kHz (bandwidth / sampling chain)
  lf_ratio        share of spectral energy below 100 Hz (hum, DC, mic handling)
  rolloff95_hz    mean frequency under which 95% of each frame's energy lies

If a logistic regression on these few numbers, trained on ASVspoof train, beats chance on ASVspoof
dev/eval but flips (EER > 50%) on In-the-Wild, a model trained on ASVspoof can learn the same
shortcut, which is one explanation for a detector scoring worse than chance on In-the-Wild.
"""
from __future__ import annotations

import numpy as np

SR = 16000
FRAME = 320   # 20 ms
FEATURES = ("duration_s", "pause_frac", "edge_quiet_s", "noise_floor_db", "hf_ratio", "lf_ratio",
            "rolloff95_hz")


def _frames(audio: np.ndarray) -> np.ndarray:
    n = len(audio) // FRAME
    if n == 0:
        audio = np.pad(audio, (0, FRAME - len(audio)))
        n = 1
    return audio[: n * FRAME].reshape(n, FRAME)


def shortcut_features(audio: np.ndarray, sr: int = SR) -> dict[str, float]:
    """The FEATURES above for one 16 kHz mono file."""
    if sr != SR:
        raise ValueError(f"expected {SR} Hz, got {sr}")
    audio = np.asarray(audio, dtype=np.float64)
    fr = _frames(audio)
    e_db = 10 * np.log10(np.mean(fr ** 2, axis=1) + 1e-12)
    quiet = e_db < e_db.max() - 40.0
    loud = np.flatnonzero(~quiet)
    edge = (loud[0] + (len(quiet) - 1 - loud[-1])) if len(loud) else len(quiet)
    spec = np.abs(np.fft.rfft(fr * np.hanning(FRAME), axis=1)) ** 2
    freqs = np.fft.rfftfreq(FRAME, 1 / SR)
    total = spec.sum() + 1e-12
    cum = np.cumsum(spec, axis=1)
    k95 = np.argmax(cum >= 0.95 * cum[:, -1:], axis=1)
    voiced = ~quiet  # roll-off of near-silent frames is noise; average over the rest
    return {
        "duration_s": len(audio) / SR,
        "pause_frac": float(quiet.mean()),
        "edge_quiet_s": float(edge * FRAME / SR),
        "noise_floor_db": float(np.percentile(e_db, 10) - np.median(e_db)),
        "hf_ratio": float(spec[:, freqs >= 4000].sum() / total),
        "lf_ratio": float(spec[:, freqs < 100].sum() / total),
        "rolloff95_hz": float(freqs[k95[voiced]].mean() if voiced.any() else freqs[k95].mean()),
    }
