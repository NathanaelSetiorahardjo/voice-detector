"""Real-time scoring for the app backend: windows, scorer, transcript, verdict.

Entry points: load_config, build_engine, analyze_audio (uploads), StreamProcessor (live).
"""
from vdetect.streaming.config import AppConfig, load_config
from vdetect.streaming.processor import (AnalysisError, RunningVerdict, StreamProcessor,
                                         WindowEngine, analyze_audio, band_for)
from vdetect.streaming.scorer import DummyScorer, Scorer, TextScorer, load_scorer
from vdetect.streaming.transcribe import make_transcriber


def build_engine(cfg: AppConfig) -> WindowEngine:
    """Load the scorer and transcriber named in the config (may download Whisper weights)."""
    scorer = load_scorer(cfg.scorer, cfg.language)
    return WindowEngine(scorer, make_transcriber(cfg.transcriber, cfg.language), cfg)


__all__ = ["AppConfig", "load_config", "AnalysisError", "RunningVerdict", "StreamProcessor",
           "WindowEngine", "analyze_audio", "band_for", "DummyScorer", "Scorer", "TextScorer",
           "load_scorer", "make_transcriber", "build_engine"]
