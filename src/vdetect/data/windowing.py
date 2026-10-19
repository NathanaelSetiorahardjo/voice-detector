"""Slice audio into overlapping windows (default 4 s window, 2 s hop at 16 kHz)."""
from __future__ import annotations

import numpy as np


def make_windows(audio: np.ndarray, sr: int = 16000, window_sec: float = 4.0,
                 hop_sec: float = 2.0, pad_last: bool = True) -> np.ndarray:
    """Return array of shape (n_windows, window_len).

    Audio shorter than one window is zero-padded to one window if pad_last.
    A trailing partial window is padded (pad_last) or dropped.
    """
    win, hop = int(round(window_sec * sr)), int(round(hop_sec * sr))
    audio = np.asarray(audio, dtype=np.float32)
    if len(audio) <= win:
        if not pad_last and len(audio) < win:
            return np.empty((0, win), dtype=np.float32)
        out = np.zeros((1, win), dtype=np.float32)
        out[0, : len(audio)] = audio
        return out
    starts = list(range(0, len(audio) - win + 1, hop))
    last_end = starts[-1] + win
    if pad_last and last_end < len(audio):
        starts.append(starts[-1] + hop)
    out = np.zeros((len(starts), win), dtype=np.float32)
    for i, s in enumerate(starts):
        chunk = audio[s : s + win]
        out[i, : len(chunk)] = chunk
    return out
