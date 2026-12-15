"""Window scoring for the app: uploaded files (analyze_audio) and live streams (StreamProcessor).

Both paths cut 4 s windows every 2 s with vdetect.data.windowing.make_windows and preprocess
with the functions in vdetect.preprocess (silero-vad, -23 LUFS), so the model sees audio
prepared like its training data:

  upload : whole file -> VAD trim (first to last speech) -> -23 LUFS -> windows, all scored.
           Score = mean of ALL window scores (same as file-level scoring in training,
           docs/DECISIONS.md 2026-11-24).
  live   : there is no whole file, so each 4 s window is checked on its own: no speech ->
           score None (warning no_speech, verdict unchanged); otherwise the window is
           normalised to -23 LUFS and scored. Verdict = mean of the last 3 scored windows.

Transcripts use non-overlapping 4 s stretches (windows starting at 0, 4, 8 s ...), so
overlapping windows do not repeat words and Whisper runs on half the windows.

Privacy: nothing here writes audio or transcripts anywhere; logs hold timings only.
"""
from __future__ import annotations

import functools
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from vdetect.data.windowing import make_windows
from vdetect.preprocess import normalize_loudness, resample, silero_speech
from vdetect.streaming.config import AppConfig
from vdetect.streaming.scorer import Scorer, TextScorer
from vdetect.streaming.transcribe import Transcriber, majority_language

log = logging.getLogger("vdetect.streaming")

WARNINGS = {
    "no_speech": "No speech detected.",
    "too_noisy": "Background noise is high; the result may be less reliable.",
    "truncated": "Only the first part of the recording was analysed.",
    "dummy_scorer": "Placeholder scores from a dummy model, not a real detector.",
    "falling_behind": "Processing is slower than real time; results are delayed.",
}
MIN_TAIL_SEC = 1.0   # live: on stop, score leftover audio only if at least this long


class AnalysisError(Exception):
    """A request that cannot be scored. `code` is stable for the frontend."""

    def __init__(self, code: str, message: str, status: int = 422):
        super().__init__(message)
        self.code, self.message, self.status = code, message, status

    def to_json(self) -> dict:
        return {"error": {"code": self.code, "message": self.message}}


def warning(code: str) -> dict:
    return {"code": code, "message": WARNINGS[code]}


# ---------------------------------------------------------------- verdict

def to_0_100(score: float | None) -> int | None:
    return None if score is None else int(round(100 * min(max(score, 0.0), 1.0)))


def band_for(score_0_100: int | None, cfg: AppConfig) -> str | None:
    if score_0_100 is None:
        return None
    if score_0_100 < cfg.bands["real_below"]:
        return "likely real"
    if score_0_100 > cfg.bands["synthetic_above"]:
        return "likely synthetic"
    return "unclear"


def verdict_fields(mean: float | None, cfg: AppConfig) -> dict:
    s = to_0_100(mean)
    return {"score_0_100": s, "band": band_for(s, cfg), "note": cfg.note,
            "above_threshold": None if mean is None else bool(mean >= cfg.threshold)}


class RunningVerdict:
    """Mean of the last n scores; None scores (no speech) are skipped."""

    def __init__(self, n: int = 3):
        self.scores: deque[float] = deque(maxlen=n)

    def add(self, score: float | None) -> None:
        if score is not None:
            self.scores.append(float(score))

    @property
    def mean(self) -> float | None:
        return float(np.mean(self.scores)) if self.scores else None


# ---------------------------------------------------------------- noise estimate

def estimate_snr_db(audio: np.ndarray, sr: int = 16000, frame_ms: float = 20.0) -> float | None:
    """Rough signal-to-noise ratio: 90th / 10th percentile of 20 ms frame power, in dB.

    Loud frames stand for speech, quiet frames for the noise floor, so it needs no clean
    speech/non-speech split (VAD segment edges hold speech energy and made a VAD-based estimate
    flag clean speech). On a TTS clip with white noise added, this read about 3 dB above the
    true SNR from 0 to 30 dB. UNCALIBRATED on real phone speech. None if under 0.5 s.
    """
    fl = int(sr * frame_ms / 1000)
    n = len(audio) // fl
    if n * fl < 0.5 * sr:
        return None
    p = (np.asarray(audio[: n * fl], dtype=np.float64).reshape(n, fl) ** 2).mean(1) + 1e-12
    return float(10 * np.log10(np.percentile(p, 90) / np.percentile(p, 10)))


# ---------------------------------------------------------------- engine

@dataclass
class WindowResult:
    index: int
    start: float
    end: float
    score: float | None
    text: str = ""
    warnings: list[str] = field(default_factory=list)
    timings_ms: dict = field(default_factory=dict)

    def window_json(self) -> dict:
        return {"start": round(self.start, 3), "end": round(self.end, 3),
                "score": None if self.score is None else round(self.score, 4)}


def _ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000


class WindowEngine:
    """Scorer + transcriber + speech detector, shared by uploads and streams.

    transcriber=None means the text comes from the scorer (Scorer.score_with_text).
    One lock serialises model calls: the models and silero-vad keep state between calls.
    """

    def __init__(self, scorer: Scorer, transcriber: Transcriber | None, cfg: AppConfig,
                 detector=None):
        if transcriber is None and not isinstance(scorer, TextScorer):
            raise ValueError('transcriber.backend "scorer" needs a scorer with score_with_text()')
        self.scorer, self.transcriber, self.cfg = scorer, transcriber, cfg
        self.detector = detector or functools.partial(
            silero_speech, threshold=cfg.preprocess["vad_threshold"],
            speech_pad_ms=cfg.preprocess["vad_speech_pad_ms"])
        self.lock = threading.Lock()

    def warmup(self) -> None:
        """Load lazy models (silero-vad, Whisper kernels) so the first real window is not slow."""
        z = np.zeros(self.cfg.window_len, dtype=np.float32)
        with self.lock:
            self.detect(z)
            self.scorer.score(z)
            if self.transcriber is not None:
                self.transcriber.transcribe(z)

    @property
    def is_dummy(self) -> bool:
        return bool(getattr(self.scorer, "is_dummy", False))

    def detect(self, audio: np.ndarray) -> list[tuple[int, int]]:
        return list(self.detector(audio))

    def is_noisy(self, audio: np.ndarray) -> bool:
        snr = estimate_snr_db(audio, self.cfg.sample_rate)
        return snr is not None and snr < self.cfg.noise["snr_db_below"]

    def score_window(self, window: np.ndarray, want_text: bool) -> tuple[float, str, dict]:
        """Score one prepared window; transcribe it if want_text. Returns (score, text, timings)."""
        t: dict = {}
        text = ""
        if self.transcriber is None:
            t0 = time.perf_counter()
            score, text = self.scorer.score_with_text(window)
            t["scorer_ms"] = _ms(t0)   # includes the scorer's own Whisper pass
            text = text if want_text else ""
        else:
            t0 = time.perf_counter()
            score = self.scorer.score(window)
            t["scorer_ms"] = _ms(t0)
            if want_text:
                t0 = time.perf_counter()
                text = self.transcriber.transcribe(window)
                t["whisper_ms"] = _ms(t0)
        score = float(np.clip(score, 0.0, 1.0))
        if not np.isfinite(score):
            raise RuntimeError("scorer returned a non-finite score")
        return score, text.strip(), t

    def transcribe(self, audio: np.ndarray) -> str:
        return "" if self.transcriber is None else self.transcriber.transcribe(audio).strip()

    @property
    def detects_language(self) -> bool:
        """True when the display transcript detects its language (transcriber.language: auto)."""
        return self.transcriber is not None and getattr(self.transcriber, "language", "") is None

    @property
    def last_language(self) -> str | None:
        """Language of the last transcribed chunk, if detected; None with a fixed language."""
        return getattr(self.transcriber, "last_language", None) if self.transcriber else None

    def live_window(self, window: np.ndarray, index: int, start: float, want_text: bool,
                    end: float | None = None) -> WindowResult:
        """Check, normalise and score one raw live window (16 kHz)."""
        cfg = self.cfg
        t_all = time.perf_counter()
        res = WindowResult(index, start, start + cfg.window_sec if end is None else end, None)
        with self.lock:
            t0 = time.perf_counter()
            segs = self.detect(window)
            prepared = None
            if segs:
                if self.is_noisy(window):
                    res.warnings.append("too_noisy")
                try:
                    prepared = normalize_loudness(window, cfg.preprocess["target_lufs"])
                except ValueError:   # digital silence
                    prepared = None
            res.timings_ms["prep_ms"] = _ms(t0)
            if prepared is None:
                res.warnings.append("no_speech")
            else:
                res.score, res.text, t = self.score_window(prepared, want_text)
                res.timings_ms.update(t)
        res.timings_ms["total_ms"] = _ms(t_all)
        log_timings(res)
        return res


def log_timings(res: WindowResult) -> None:
    """Timings only: never audio or transcripts."""
    t = res.timings_ms
    log.info("window %d prep=%.0fms whisper=%.0fms scorer=%.0fms total=%.0fms", res.index,
             t.get("prep_ms", 0), t.get("whisper_ms", 0), t.get("scorer_ms", 0),
             t.get("total_ms", 0))


# ---------------------------------------------------------------- uploads

def analyze_audio(audio: np.ndarray, engine: WindowEngine, truncated: bool = False,
                  decode_ms: float = 0.0) -> dict:
    """Score a whole decoded upload (16 kHz mono float32). Raises AnalysisError."""
    cfg = engine.cfg
    t_all = time.perf_counter()
    sr, min_len = cfg.sample_rate, int(cfg.min_speech_sec * cfg.sample_rate)
    audio = np.asarray(audio, dtype=np.float32)
    if len(audio) < min_len:
        raise AnalysisError("too_short", f"Need at least {cfg.min_speech_sec:g} s of audio.")
    warnings: list[str] = ["truncated"] if truncated else []
    with engine.lock:
        t0 = time.perf_counter()
        segs = engine.detect(audio)
        if not segs:
            raise AnalysisError("no_speech", WARNINGS["no_speech"])
        start, end = min(s for s, _ in segs), max(e for _, e in segs)
        trimmed = audio[start:end]   # = vdetect.preprocess.trim_silence with the same segments
        if len(trimmed) < min_len:
            raise AnalysisError("too_short",
                                f"Need at least {cfg.min_speech_sec:g} s of speech.")
        if engine.is_noisy(audio):     # whole upload: pauses and edges show the noise floor
            warnings.append("too_noisy")
        try:
            prepared = normalize_loudness(trimmed, cfg.preprocess["target_lufs"])
        except ValueError:
            raise AnalysisError("no_speech", WARNINGS["no_speech"]) from None
        prep_ms = _ms(t0)

        offset, dur = start / sr, len(trimmed) / sr
        wins = make_windows(prepared, sr, cfg.window_sec, cfg.hop_sec)
        use_scorer_text = engine.transcriber is None
        # non-overlapping text windows: start % window_sec == 0, plus the last one if the
        # scorer provides the text and the tail would otherwise be missing
        step = int(round(cfg.window_sec / cfg.hop_sec))
        text_idx = set(range(0, len(wins), step)) if use_scorer_text else set()
        if use_scorer_text and (len(wins) - 1) not in text_idx:
            text_idx.add(len(wins) - 1)
        results, texts = [], []
        for i, w in enumerate(wins):
            t_win = time.perf_counter()
            s0 = i * cfg.hop_sec
            res = WindowResult(i, offset + s0, offset + min(s0 + cfg.window_sec, dur), None)
            res.score, text, t = engine.score_window(w, want_text=i in text_idx)
            res.timings_ms.update(t)
            res.timings_ms["total_ms"] = _ms(t_win)
            log_timings(res)
            results.append(res)
            if text:
                texts.append(text)
        whisper_ms = 0.0
        if not use_scorer_text:
            t0 = time.perf_counter()
            chunks = make_windows(prepared, sr, cfg.window_sec, cfg.window_sec)
            texts, langs = [], []
            for c in chunks:
                x = engine.transcribe(c)
                if x:
                    texts.append(x)
                    langs.append(engine.last_language)
            whisper_ms = _ms(t0)

    if engine.is_dummy:
        warnings.append("dummy_scorer")
    text_language = (majority_language(langs, cfg.language)
                     if engine.detects_language and not use_scorer_text else cfg.language)
    total_ms = _ms(t_all) + decode_ms
    log.info("analyze windows=%d decode=%.0fms prep=%.0fms whisper=%.0fms total=%.0fms",
             len(results), decode_ms, prep_ms, whisper_ms, total_ms)
    mean = float(np.mean([r.score for r in results]))
    return {"windows": [r.window_json() for r in results],
            **verdict_fields(mean, cfg),
            "transcript": " ".join(texts),
            "language": text_language,
            "language_detected": engine.detects_language,
            "latency_ms": int(round(total_ms)),
            "warnings": [warning(c) for c in dict.fromkeys(warnings)]}


# ---------------------------------------------------------------- live stream

class StreamProcessor:
    """Buffers live audio and emits one message per 4 s window, every 2 s.

    Audio arrives at `input_sr` (e.g. 48 kHz from a browser). Windows are cut at the input
    rate and each whole window is resampled to 16 kHz, so chunk boundaries never matter.
    """

    def __init__(self, engine: WindowEngine, input_sr: int = 16000):
        cfg = engine.cfg
        if isinstance(input_sr, bool) or input_sr != int(input_sr):
            raise ValueError(f"sample rate must be a whole number of Hz, got {input_sr}")
        self.engine, self.cfg, self.input_sr = engine, cfg, int(input_sr)
        win, hop = cfg.window_sec * self.input_sr, cfg.hop_sec * self.input_sr
        if not (8000 <= self.input_sr <= 192000) or win != int(win) or hop != int(hop):
            raise ValueError(f"unsupported sample rate {input_sr}")
        self.win_in, self.hop_in = int(win), int(hop)
        self.buf = np.zeros(0, dtype=np.float32)
        self.buf_start = 0            # absolute input-rate index of buf[0]
        self.received = 0             # input-rate samples received so far
        self.next_index = 0
        self.verdict = RunningVerdict(cfg.verdict_avg_windows)
        self.transcript = ""
        self.language = cfg.language   # display transcript language (latest detected, if auto)
        self.text_step = int(round(cfg.window_sec / cfg.hop_sec))
        self.timings: list[dict] = []   # per-window stage timings (numbers only), for benchmarks

    def feed(self, samples: np.ndarray) -> list[dict]:
        """Add audio; return one message per window that became complete."""
        samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        self.buf = np.concatenate([self.buf, samples])
        self.received += len(samples)
        ready = []
        while self.received >= self.next_index * self.hop_in + self.win_in:
            ready.append(self._take(self.win_in))
        behind = len(ready) > 1
        return [self._run(w, i, behind) for w, i in ready]

    def flush(self) -> list[dict]:
        """On stop: score the leftover tail (zero-padded) if it is at least MIN_TAIL_SEC long."""
        start = self.next_index * self.hop_in
        covered = start - self.hop_in + self.win_in if self.next_index else 0
        if self.received - covered < MIN_TAIL_SEC * self.input_sr:
            return []
        w, i = self._take(self.received - start)
        tail_sec = len(w) / self.input_sr
        w = np.pad(w, (0, self.win_in - len(w)))
        return [self._run(w, i, False, force_text=True, tail_sec=tail_sec)]

    def _take(self, n: int) -> tuple[np.ndarray, int]:
        i = self.next_index
        s = i * self.hop_in - self.buf_start
        w = self.buf[s:s + n].copy()
        self.next_index += 1
        drop = self.next_index * self.hop_in - self.buf_start   # keep from the next start on
        self.buf, self.buf_start = self.buf[drop:], self.buf_start + drop
        return w, i

    def _run(self, w: np.ndarray, i: int, behind: bool, force_text: bool = False,
             tail_sec: float | None = None) -> dict:
        t0 = time.perf_counter()
        w16 = resample(w, self.input_sr, self.cfg.sample_rate)
        w16 = np.pad(w16, (0, max(0, self.cfg.window_len - len(w16))))[: self.cfg.window_len]
        decode_ms = _ms(t0)
        start = i * self.cfg.hop_sec
        res = self.engine.live_window(w16, i, start,
                                      want_text=force_text or i % self.text_step == 0,
                                      end=None if tail_sec is None else start + tail_sec)
        res.timings_ms["decode_ms"] = decode_ms
        self.timings.append({"index": i, **res.timings_ms})
        self.verdict.add(res.score)
        if res.text:
            if self.engine.detects_language and self.engine.last_language:
                self.language = self.engine.last_language
            self.transcript = (self.transcript + " " + res.text).strip()
            self.transcript = self.transcript[-self.cfg.transcript_max_chars:]
        codes = list(res.warnings)
        if behind:
            codes.append("falling_behind")
        if self.engine.is_dummy:
            codes.append("dummy_scorer")
        return {"type": "window", "index": i,
                "windows": [res.window_json()],
                **verdict_fields(self.verdict.mean, self.cfg),
                "text": res.text,
                "transcript": self.transcript,
                "language": self.language,
                "language_detected": self.engine.detects_language,
                "latency_ms": int(round(res.timings_ms["total_ms"] + decode_ms)),
                "warnings": [warning(c) for c in dict.fromkeys(codes)]}
