"""Phone-channel simulation: what happens to a voice between a scammer's TTS and the victim's phone.

The app's users upload phone recordings (calls recorded on a phone, voice notes, forwarded
WhatsApp audio). A detector trained only on clean 16 kHz studio audio learns cues that the phone
channel destroys (energy above 4 kHz, fine phase detail). This module simulates the channel so we
can (a) augment training audio on the fly and (b) build fixed phone copies of every test set.

One channel = band-limit -> 8 kHz -> narrowband codec -> (packet loss) -> (noise) -> back to 16 kHz.

Codecs (see docs/DATA_PLAN.md, "Phone channel"):
  mulaw, alaw   G.711 PSTN / landline (numpy, always available)
  opus          WhatsApp / VoIP calls and voice notes (ffmpeg libopus)
  amr_nb        GSM/3G mobile calls (ffmpeg libopencore_amrnb; not in every ffmpeg build)
  gsm           GSM full rate 06.10 (ffmpeg libgsm; not in every ffmpeg build)

Training augmentation and test copies must not share every setting: by default AMR-NB is HELD OUT
of training augmentation (TRAIN_CODECS) and only used for the phone test copies, so the paper can
report robustness to an unseen codec.

All randomness goes through a numpy Generator, so a (seed, file) pair always gives the same copy.
"""
from __future__ import annotations

import functools
import os
import shutil
import subprocess
from dataclasses import asdict, dataclass
from math import gcd

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

SR = 16000
NB_SR = 8000

NUMPY_CODECS = ("mulaw", "alaw")
FFMPEG_CODECS = {"opus": "libopus", "amr_nb": "libopencore_amrnb", "gsm": "libgsm"}
ALL_CODECS = NUMPY_CODECS + tuple(FFMPEG_CODECS)

TRAIN_CODECS = ("mulaw", "alaw", "opus", "gsm")      # amr_nb held out for testing
TEST_CODECS = ("opus", "amr_nb", "mulaw")            # fixed phone test copies

# Bitrates each codec is sampled from during augmentation (bits/s). AMR-NB only has fixed modes.
OPUS_BITRATES = (6000, 8000, 12000, 16000)
AMR_NB_BITRATES = (4750, 5150, 5900, 6700, 7400, 7950, 10200, 12200)


# ---------------------------------------------------------------- helpers

def _resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return np.asarray(x, dtype=np.float32)
    g = gcd(sr_in, sr_out)
    return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)


def _match_length(x: np.ndarray, n: int) -> np.ndarray:
    if len(x) >= n:
        return x[:n].astype(np.float32)
    return np.pad(x, (0, n - len(x))).astype(np.float32)


def bandpass(x: np.ndarray, sr: int, lo: float = 300.0, hi: float = 3400.0) -> np.ndarray:
    """Telephone band (ITU-T 300-3400 Hz), 4th-order Butterworth, zero phase."""
    hi = min(hi, 0.45 * sr)
    sos = butter(4, [lo, hi], btype="bandpass", fs=sr, output="sos")
    return sosfiltfilt(sos, x).astype(np.float32)


# ---------------------------------------------------------------- G.711 (numpy)

def mulaw(x: np.ndarray, mu: int = 255) -> np.ndarray:
    """G.711-style mu-law compand, quantise to 8 bits, expand."""
    x = np.clip(x, -1.0, 1.0)
    y = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
    q = np.round((y + 1) / 2 * mu) / mu * 2 - 1
    return (np.sign(q) * ((1 + mu) ** np.abs(q) - 1) / mu).astype(np.float32)


def alaw(x: np.ndarray, a: float = 87.6) -> np.ndarray:
    """G.711-style A-law compand, quantise to 8 bits, expand."""
    x = np.clip(x, -1.0, 1.0)
    ax = np.abs(x)
    small = ax < 1 / a
    y = np.where(small, a * ax / (1 + np.log(a)),
                 (1 + np.log(np.maximum(a * ax, 1e-12))) / (1 + np.log(a)))
    y = np.sign(x) * y
    q = np.round((y + 1) / 2 * 255) / 255 * 2 - 1
    aq = np.abs(q)
    big = aq >= 1 / (1 + np.log(a))
    out = np.where(big, np.exp(aq * (1 + np.log(a)) - 1) / a, aq * (1 + np.log(a)) / a)
    return (np.sign(q) * out).astype(np.float32)


# ---------------------------------------------------------------- ffmpeg codecs

def find_ffmpeg() -> str | None:
    """ffmpeg from env var VDETECT_FFMPEG, else PATH (same rule as vdetect.preprocess)."""
    return os.environ.get("VDETECT_FFMPEG") or shutil.which("ffmpeg")


@functools.lru_cache(maxsize=4)
def _encoders(ffmpeg: str) -> frozenset[str]:
    try:
        out = subprocess.run([ffmpeg, "-hide_banner", "-encoders"], capture_output=True,
                             text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return frozenset()
    return frozenset(line.split()[1] for line in out.splitlines()
                     if len(line.split()) > 1 and line.startswith(" "))


def available_codecs(ffmpeg: str | None = None) -> tuple[str, ...]:
    """Codecs usable on this machine (numpy ones always; ffmpeg ones if the encoder exists)."""
    ffmpeg = ffmpeg or find_ffmpeg()
    have = _encoders(ffmpeg) if ffmpeg else frozenset()
    return NUMPY_CODECS + tuple(c for c, enc in FFMPEG_CODECS.items() if enc in have)


def ffmpeg_codec(x_nb: np.ndarray, codec: str, bitrate: int | None = None,
                 ffmpeg: str | None = None) -> np.ndarray:
    """Encode + decode 8 kHz float audio with an ffmpeg codec. Output length = input length."""
    ffmpeg = ffmpeg or find_ffmpeg()
    if codec not in FFMPEG_CODECS:
        raise ValueError(f"unknown ffmpeg codec {codec!r}")
    if not ffmpeg or FFMPEG_CODECS[codec] not in _encoders(ffmpeg):
        raise RuntimeError(f"ffmpeg encoder {FFMPEG_CODECS[codec]} not available "
                           f"(set VDETECT_FFMPEG to an ffmpeg build that has it)")
    enc_args = {"opus": ["-c:a", "libopus", "-application", "voip", "-f", "ogg"],
                "amr_nb": ["-c:a", "libopencore_amrnb", "-f", "amr"],
                "gsm": ["-c:a", "libgsm", "-f", "gsm"]}[codec]
    if bitrate and codec != "gsm":  # GSM 06.10 is fixed at 13 kbps
        enc_args = enc_args[:2] + ["-b:a", str(bitrate)] + enc_args[2:]
    base = [ffmpeg, "-hide_banner", "-loglevel", "error"]
    pcm = np.clip(x_nb, -1, 1).astype("<f4").tobytes()
    enc = subprocess.run(base + ["-f", "f32le", "-ar", str(NB_SR), "-ac", "1", "-i", "pipe:0",
                                 *enc_args, "pipe:1"],
                         input=pcm, capture_output=True, check=True).stdout
    in_fmt = {"opus": "ogg", "amr_nb": "amr", "gsm": "gsm"}[codec]
    dec_in = ["-f", in_fmt] + (["-ar", str(NB_SR), "-ac", "1"] if codec == "gsm" else [])
    dec = subprocess.run(base + dec_in + ["-i", "pipe:0", "-f", "f32le", "-ac", "1",
                                          "-ar", str(NB_SR), "pipe:1"],
                         input=enc, capture_output=True, check=True).stdout
    return _match_length(np.frombuffer(dec, dtype="<f4"), len(x_nb))


# ---------------------------------------------------------------- impairments

def packet_loss(x: np.ndarray, sr: int, rate: float, rng: np.random.Generator,
                frame_ms: float = 20.0) -> np.ndarray:
    """Zero out whole frames (no concealment) with probability `rate` each."""
    if rate <= 0:
        return x
    n = int(sr * frame_ms / 1000)
    out = x.copy()
    for s in range(0, len(x), n):
        if rng.random() < rate:
            out[s:s + n] = 0.0
    return out


def add_noise(x: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """White noise at the given SNR relative to the signal's mean power."""
    p = float(np.mean(x ** 2))
    if p == 0:
        return x
    noise = rng.standard_normal(len(x)).astype(np.float32)
    noise *= np.sqrt(p / (10 ** (snr_db / 10)) / np.mean(noise ** 2))
    return (x + noise).astype(np.float32)


# ---------------------------------------------------------------- channel

@dataclass(frozen=True)
class Channel:
    """One fully specified phone channel. `params()` is what gets logged per file."""
    codec: str = "opus"
    bitrate: int | None = 12000
    loss_rate: float = 0.0
    snr_db: float | None = None

    def params(self) -> dict:
        return asdict(self)


def apply_channel(x: np.ndarray, ch: Channel, sr: int = SR, rng: np.random.Generator | None = None,
                  ffmpeg: str | None = None) -> np.ndarray:
    """16 kHz audio -> band-limit -> 8 kHz codec -> loss -> noise -> 16 kHz, same length."""
    if ch.codec not in ALL_CODECS:
        raise ValueError(f"unknown codec {ch.codec!r}; choose from {ALL_CODECS}")
    rng = rng or np.random.default_rng(0)
    x = np.asarray(x, dtype=np.float32)
    nb = _resample(bandpass(x, sr), sr, NB_SR)
    if ch.codec == "mulaw":
        nb = mulaw(nb)
    elif ch.codec == "alaw":
        nb = alaw(nb)
    else:
        nb = ffmpeg_codec(nb, ch.codec, ch.bitrate, ffmpeg)
    nb = packet_loss(nb, NB_SR, ch.loss_rate, rng)
    if ch.snr_db is not None:
        nb = add_noise(nb, ch.snr_db, rng)
    return _match_length(_resample(nb, NB_SR, sr), len(x))


def test_channels() -> list[Channel]:
    """The fixed phone conditions every test set is copied into (one copy per channel)."""
    return [Channel("opus", 12000), Channel("amr_nb", 12200), Channel("mulaw", None)]


class PhoneAugment:
    """Random phone channel for training. Call with 16 kHz audio; returns (audio, params | None).

    p: probability a sample is passed through a channel at all (the rest stay clean).
    codecs: defaults to TRAIN_CODECS that are available here (AMR-NB is held out on purpose).
    """

    def __init__(self, p: float = 0.5, codecs: tuple[str, ...] | None = None,
                 loss_max: float = 0.05, snr_range: tuple[float, float] | None = (15.0, 40.0),
                 seed: int = 0, ffmpeg: str | None = None):
        self.ffmpeg = ffmpeg or find_ffmpeg()
        have = available_codecs(self.ffmpeg)
        wanted = codecs if codecs is not None else TRAIN_CODECS
        self.codecs = tuple(c for c in wanted if c in have)
        if not self.codecs:
            raise RuntimeError(f"none of {wanted} available (have {have})")
        self.p, self.loss_max, self.snr_range = p, loss_max, snr_range
        self.rng = np.random.default_rng(seed)

    def sample(self, rng: np.random.Generator | None = None) -> Channel:
        r = rng if rng is not None else self.rng
        codec = str(r.choice(self.codecs))
        bitrate = {"opus": int(r.choice(OPUS_BITRATES)),
                   "amr_nb": int(r.choice(AMR_NB_BITRATES))}.get(codec)
        loss = float(r.uniform(0, self.loss_max)) if r.random() < 0.5 else 0.0
        snr = (float(r.uniform(*self.snr_range))
               if self.snr_range is not None and r.random() < 0.5 else None)
        return Channel(codec, bitrate, round(loss, 4), None if snr is None else round(snr, 1))

    def __call__(self, x: np.ndarray, sr: int = SR,
                 rng: np.random.Generator | None = None) -> tuple[np.ndarray, dict | None]:
        """Pass `rng` (e.g. seeded by epoch and file index) to make DataLoader workers
        reproducible; without it the augmenter's own generator is used."""
        r = rng if rng is not None else self.rng
        if r.random() >= self.p:
            return np.asarray(x, dtype=np.float32), None
        ch = self.sample(r)
        return apply_channel(x, ch, sr, r, self.ffmpeg), ch.params()
