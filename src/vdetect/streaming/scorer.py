"""The spoof scorer the app calls once per window.

Contract (for whoever plugs in the trained model):

    class MyScorer:
        def score(self, window: np.ndarray) -> float: ...

  - `window`: one 4 s window, float32, 16 kHz mono, shape (64000,), already silence-checked and
    loudness-normalised to -23 LUFS like the training data (vdetect.preprocess). A window at
    the end of an upload may be zero-padded (vdetect.data.windowing.make_windows).
  - returns the spoof probability in [0, 1]; higher = more likely synthetic (label 1 = spoof).
    The app clips to [0, 1] but does not apply a sigmoid for you.
  - language is fixed when the scorer is built (passed to the factory), never per window.

Optional, if the scorer already runs Whisper (E3/E4 features):

        def score_with_text(self, window) -> tuple[float, str]: ...

  returns the score plus the transcript of that Whisper pass, so the app does not run Whisper
  a second time (configs/app.yaml: transcriber.backend = "scorer").

Trained checkpoints of this repo (E1a, E2, E2-frozen, E3/E4 fusion, lite) load with
scorer.kind "model" (vdetect.streaming.model_scorer); see docs/APP_MODEL.md.

To plug in any other model, write a factory `build_scorer(checkpoint, device, language) -> Scorer`
anywhere in the package and point configs/app.yaml at it:

    scorer: {kind: factory, factory: "vdetect.fusion.app_scorer:build_scorer",
             checkpoint: /path/outside/git/best.pt}
"""
from __future__ import annotations

import importlib
import logging
import os
from typing import Protocol, runtime_checkable

import numpy as np

log = logging.getLogger("vdetect.scorer")


@runtime_checkable
class Scorer(Protocol):
    def score(self, window: np.ndarray) -> float: ...


@runtime_checkable
class TextScorer(Scorer, Protocol):
    def score_with_text(self, window: np.ndarray) -> tuple[float, str]: ...


class DummyScorer:
    """Placeholder scores so the app and frontend can run before a model exists. NOT a detector.

    With `value` set, always returns it (tests). Otherwise returns a deterministic number in
    [0.05, 0.95] derived from the window's level: it varies between windows but means nothing.
    """

    is_dummy = True

    def __init__(self, value: float | None = None):
        if value is not None and not 0.0 <= value <= 1.0:
            raise ValueError("value must be in [0, 1]")
        self.value = value

    def score(self, window: np.ndarray) -> float:
        if self.value is not None:
            return float(self.value)
        level = float(np.mean(np.abs(window))) if len(window) else 0.0
        return 0.05 + 0.9 * ((level * 1000.0) % 1.0)


def load_scorer(cfg: dict, language: str) -> Scorer:
    """Build the scorer described by configs/app.yaml `scorer:`.

    kind "model": vdetect.streaming.model_scorer.build_scorer. `checkpoint` may be a list (the
    first file that exists and loads wins); with `if_missing: dummy` the app still starts, on
    placeholder scores, when none of them is there (every response then says "dummy_scorer").
    """
    cfg = cfg or {}
    kind = cfg.get("kind", "dummy")
    if kind == "dummy":
        return DummyScorer(cfg.get("value"))
    if kind == "model":
        from vdetect.streaming.model_scorer import build_scorer
        # env var wins over the yaml list: one-off runs without editing the config
        checkpoint = os.environ.get("VDETECT_SCORER_CKPT") or cfg.get("checkpoint")
        if_missing = cfg.get("if_missing", "error")
        if if_missing not in ("error", "dummy"):
            raise ValueError('scorer.if_missing must be "error" or "dummy"')
        try:
            return build_scorer(checkpoint=checkpoint, device=cfg.get("device"), language=language,
                                acoustic_checkpoint=cfg.get("acoustic_checkpoint"),
                                whisper_cache=cfg.get("whisper_cache"),
                                int8=bool(cfg.get("int8", False)),
                                calibrate=bool(cfg.get("calibrate", True)))
        except FileNotFoundError as e:
            if if_missing != "dummy":
                raise
            log.warning("no trained model loaded, using placeholder scores: %s", e)
            return DummyScorer()
    if kind == "factory":
        target = cfg.get("factory")
        if not target or ":" not in target:
            raise ValueError('scorer.factory must look like "package.module:function"')
        checkpoint = cfg.get("checkpoint") or os.environ.get("VDETECT_SCORER_CKPT")
        if not checkpoint:
            raise ValueError("scorer.checkpoint (or env var VDETECT_SCORER_CKPT) is not set")
        module, func = target.split(":", 1)
        scorer = getattr(importlib.import_module(module), func)(
            checkpoint=checkpoint, device=cfg.get("device"), language=language)
        if not isinstance(scorer, Scorer):
            raise TypeError(f"{target} returned {type(scorer).__name__}, which has no score(window)")
        return scorer
    raise ValueError(f"unknown scorer.kind {kind!r} (use dummy, model or factory)")
