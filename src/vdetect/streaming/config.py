"""App backend settings (configs/app.yaml) as a plain dataclass."""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parents[3] / "configs" / "app.yaml"


@dataclass
class AppConfig:
    sample_rate: int = 16000
    window_sec: float = 4.0
    hop_sec: float = 2.0
    verdict_avg_windows: int = 3
    language: str = "id"
    threshold: float = 0.5
    bands: dict = field(default_factory=lambda: {"real_below": 30, "synthetic_above": 70})
    note: str = "estimate, not proof"
    min_speech_sec: float = 3.0
    max_upload_mb: float = 25
    max_duration_sec: float = 300
    transcript_max_chars: int = 2000
    noise: dict = field(default_factory=lambda: {"snr_db_below": 10.0})
    preprocess: dict = field(default_factory=lambda: {"target_lufs": -23.0, "vad_threshold": 0.5,
                                                      "vad_speech_pad_ms": 30})
    scorer: dict = field(default_factory=lambda: {"kind": "dummy"})
    transcriber: dict = field(default_factory=lambda: {"backend": "openai", "model": "base",
                                                       "device": None, "max_tokens": 96})

    def __post_init__(self):
        if not self.language:
            raise ValueError("language must be fixed (CLAUDE.md: never auto-detect)")
        if self.sample_rate != 16000:
            raise ValueError("the models expect 16 kHz audio")
        lo, hi = self.bands["real_below"], self.bands["synthetic_above"]
        if not 0 <= lo <= hi <= 100:
            raise ValueError(f"bands must satisfy 0 <= real_below <= synthetic_above <= 100: {self.bands}")
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("threshold is on the 0-1 score scale")

    @property
    def window_len(self) -> int:
        return int(round(self.window_sec * self.sample_rate))

    @property
    def hop_len(self) -> int:
        return int(round(self.hop_sec * self.sample_rate))


def load_config(path: str | Path | None = None, **overrides) -> AppConfig:
    """Read configs/app.yaml (or `path`); keyword overrides win. Unknown keys are an error."""
    import yaml
    path = Path(path) if path else DEFAULT_PATH
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    raw.update(overrides)
    known = {f.name for f in fields(AppConfig)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
    return AppConfig(**raw)
