"""E1a baseline: light CNN (LCNN, max-feature-map) on log power spectrograms.

After Lavrentyeva et al. (Interspeech 2019, ASVspoof 2019 LCNN), reduced in width so it trains
in minutes per epoch on a Colab T4. Input: raw 16 kHz waveform windows (B, n_samples); the STFT
runs inside the model so training, scoring and the demo share one front end.
Output: one logit per window, higher = more likely spoof.
"""
from __future__ import annotations

import torch
from torch import nn


class MFM(nn.Module):
    """Max-feature-map: split channels in two halves and keep the element-wise max."""

    def forward(self, x):
        a, b = x.chunk(2, dim=1)
        return torch.max(a, b)


def _block(c_in, c_out, k):
    return nn.Sequential(nn.Conv2d(c_in, 2 * c_out, k, padding=k // 2), MFM(),
                         nn.BatchNorm2d(c_out))


class LogSpecLCNN(nn.Module):
    def __init__(self, n_fft: int = 512, win_length: int = 400, hop_length: int = 160,
                 width: int = 16, dropout: float = 0.5):
        super().__init__()
        self.n_fft, self.win_length, self.hop_length = n_fft, win_length, hop_length
        self.register_buffer("window", torch.hann_window(win_length), persistent=False)
        w = width
        self.net = nn.Sequential(
            _block(1, w, 5), nn.MaxPool2d(2),
            _block(w, w, 1), _block(w, 2 * w, 3), nn.MaxPool2d(2),
            _block(2 * w, 2 * w, 1), _block(2 * w, 3 * w, 3), nn.MaxPool2d(2),
            _block(3 * w, 3 * w, 1), _block(3 * w, 2 * w, 3),
            _block(2 * w, 2 * w, 1), _block(2 * w, 2 * w, 3), nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
                                  nn.Linear(2 * w, 1))

    def features(self, wav: torch.Tensor) -> torch.Tensor:
        spec = torch.stft(wav, self.n_fft, self.hop_length, self.win_length, self.window,
                          return_complex=True).abs().pow(2)
        logspec = torch.log(spec + 1e-6)
        logspec = logspec - logspec.mean(dim=-1, keepdim=True)  # per-utterance CMN per bin
        return logspec.unsqueeze(1)                             # (B, 1, freq, time)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        return self.head(self.net(self.features(wav))).squeeze(-1)
