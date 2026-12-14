"""Window transcripts with the language FIXED (never auto-detected).

Backends (configs/app.yaml `transcriber.backend`):
  openai : vdetect.asr.whisper_features.WhisperFeaturizer, i.e. the same openai-whisper code
           and greedy decode as the E3/E4 features (docs/DECISIONS.md 2026-11-24: the demo uses
           the same Whisper backend as the features)
  scorer : the text comes from the scorer's own Whisper pass (Scorer.score_with_text);
           handled in vdetect.streaming.processor, no object here
  faster : faster-whisper (CTranslate2), the latency reference; greedy, no timestamps, no VAD
  none   : empty transcript
"""
from __future__ import annotations

from typing import Protocol

import numpy as np


class Transcriber(Protocol):
    def transcribe(self, window: np.ndarray) -> str: ...


class NullTranscriber:
    def transcribe(self, window: np.ndarray) -> str:
        return ""


class OpenAIWhisperTranscriber:
    """Reuses WhisperFeaturizer (encoder + greedy decode) and keeps only the text."""

    def __init__(self, model: str = "base", language: str = "id", device: str | None = None,
                 max_tokens: int = 96, featurizer=None, **_):
        if featurizer is None:
            from vdetect.asr.whisper_features import WhisperFeaturizer
            featurizer = WhisperFeaturizer(model_name=model, language=language, device=device,
                                           max_tokens=max_tokens)
        if featurizer.language != language:
            raise ValueError(f"featurizer language {featurizer.language!r} != {language!r}")
        self.featurizer = featurizer

    def transcribe(self, window: np.ndarray) -> str:
        return self.featurizer(np.asarray(window, dtype=np.float32)[None]).text[0]


class FasterWhisperTranscriber:
    """faster-whisper with the same settings as scripts/bench_whisper_latency.py."""

    def __init__(self, model: str = "base", language: str = "id", device: str | None = None,
                 compute_type: str | None = None, **_):
        from faster_whisper import WhisperModel
        if device is None:
            try:
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                device = "cpu"
        compute_type = compute_type or ("float16" if device == "cuda" else "int8")
        self.model = WhisperModel(model, device=device, compute_type=compute_type)
        self.language = language

    def transcribe(self, window: np.ndarray) -> str:
        segs, _ = self.model.transcribe(np.asarray(window, dtype=np.float32),
                                        language=self.language, beam_size=1,
                                        without_timestamps=True, vad_filter=False,
                                        condition_on_previous_text=False)
        return " ".join(s.text.strip() for s in segs).strip()


def make_transcriber(cfg: dict, language: str) -> Transcriber | None:
    """None means "take the text from the scorer" (backend: scorer)."""
    cfg = dict(cfg or {})
    if not language:
        raise ValueError("language must be fixed (CLAUDE.md: never auto-detect)")
    backend = cfg.pop("backend", "openai")
    if backend == "none":
        return NullTranscriber()
    if backend == "scorer":
        return None
    if backend == "openai":
        return OpenAIWhisperTranscriber(language=language, **cfg)
    if backend == "faster":
        cfg.pop("max_tokens", None)
        return FasterWhisperTranscriber(language=language, **cfg)
    raise ValueError(f"unknown transcriber.backend {backend!r} (openai | scorer | faster | none)")
