"""Window transcripts. The language is FIXED, except for the display transcript.

The score never depends on the transcript language here. Only the text shown to the user may
detect its language (configs/app.yaml `transcriber.language: auto`, faster backend only):
Whisper picks Indonesian or English per chunk, so an English clip is not forced into Indonesian.
Detection is limited to `transcriber.languages` (default id, en), because Whisper often calls
Indonesian "Malay". The scorer's language (top-level `language`) stays fixed (CLAUDE.md).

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
    last_language: str | None = None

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
        self.last_language: str | None = None   # fixed language: nothing detected

    def transcribe(self, window: np.ndarray) -> str:
        return self.featurizer(np.asarray(window, dtype=np.float32)[None]).text[0]


class FasterWhisperTranscriber:
    """faster-whisper with the same settings as scripts/bench_whisper_latency.py."""

    def __init__(self, model: str = "base", language: str | None = "id", device: str | None = None,
                 compute_type: str | None = None, languages: list[str] | tuple[str, ...] = ("id", "en"),
                 **_):
        from faster_whisper import WhisperModel
        if device is None:
            try:
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                device = "cpu"
        compute_type = compute_type or ("float16" if device == "cuda" else "int8")
        self.model = WhisperModel(model, device=device, compute_type=compute_type)
        self.language = language            # None = detect per chunk, among `languages`
        self.languages = tuple(languages)
        self.last_language: str | None = None

    def _run(self, audio: np.ndarray, language: str | None):
        return self.model.transcribe(audio, language=language, beam_size=1,
                                     without_timestamps=True, vad_filter=False,
                                     condition_on_previous_text=False)

    def transcribe(self, window: np.ndarray) -> str:
        audio = np.asarray(window, dtype=np.float32)
        segs, info = self._run(audio, self.language)
        if self.language is None:
            # Segments decode lazily, so only the language detection has run so far.
            lang = pick_language(getattr(info, "all_language_probs", None) or
                                 [(info.language, info.language_probability)], self.languages)
            if lang != info.language:
                segs, _ = self._run(audio, lang)
            self.last_language = lang
        return " ".join(s.text.strip() for s in segs).strip()


def pick_language(probs, allowed) -> str:
    """Most likely language among `allowed` (Whisper's (code, prob) list); first allowed if none."""
    allowed = list(allowed)
    best = max((p for p in probs if p[0] in allowed), key=lambda p: p[1], default=None)
    return best[0] if best else allowed[0]


def majority_language(langs, fallback: str) -> str:
    """The language most chunks were detected as (ties: the first seen); fallback if none."""
    langs = [x for x in langs if x]
    return max(dict.fromkeys(langs), key=langs.count) if langs else fallback


def make_transcriber(cfg: dict, language: str) -> Transcriber | None:
    """None means "take the text from the scorer" (backend: scorer)."""
    cfg = dict(cfg or {})
    if not language:
        raise ValueError("language must be fixed (CLAUDE.md: never auto-detect)")
    backend = cfg.pop("backend", "openai")
    text_lang = cfg.pop("language", None)          # "auto" = detect the display transcript only
    languages = cfg.pop("languages", None) or ["id", "en"]
    if text_lang not in (None, "auto", language):
        raise ValueError(f"transcriber.language must be 'auto' or unset, got {text_lang!r}")
    if text_lang == "auto" and backend != "faster":
        raise ValueError('transcriber.language "auto" needs transcriber.backend "faster"')
    if backend == "none":
        return NullTranscriber()
    if backend == "scorer":
        return None
    if backend == "openai":
        return OpenAIWhisperTranscriber(language=language, **cfg)
    if backend == "faster":
        cfg.pop("max_tokens", None)
        return FasterWhisperTranscriber(language=None if text_lang == "auto" else language,
                                        languages=languages, **cfg)
    raise ValueError(f"unknown transcriber.backend {backend!r} (openai | scorer | faster | none)")
