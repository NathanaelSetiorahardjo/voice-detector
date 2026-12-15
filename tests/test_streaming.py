"""vdetect.streaming: window timing, verdict averaging, live processing (no model downloads)."""
import logging
import sys
import types

import numpy as np
import pytest

from vdetect.data.windowing import make_windows
from vdetect.streaming import (AnalysisError, DummyScorer, RunningVerdict, StreamProcessor,
                               WindowEngine, analyze_audio, band_for, load_scorer)
from vdetect.streaming.config import AppConfig, load_config
from vdetect.streaming.processor import estimate_snr_db, to_0_100
from vdetect.streaming.transcribe import NullTranscriber, make_transcriber

SR = 16000


def energy_detector(audio):
    """Stand-in for silero-vad on synthetic audio: one segment from first to last loud sample."""
    idx = np.flatnonzero(np.abs(audio) > 0.02)
    return [] if len(idx) == 0 else [(int(idx[0]), int(idx[-1]) + 1)]


class LevelScorer:
    """Records every window it is given."""

    def __init__(self):
        self.calls = []

    def score(self, window):
        self.calls.append(window.copy())
        return 0.5


class RecordingTranscriber:
    def __init__(self):
        self.n = 0

    def transcribe(self, window):
        self.n += 1
        return f"w{self.n}"


class FixedScores:
    def __init__(self, scores):
        self.scores = list(scores)

    def score(self, window):
        return self.scores.pop(0)


def tone(sec, amp=0.3, f=220.0, sr=SR):
    t = np.arange(int(sec * sr)) / sr
    return (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)


def engine(scorer=None, transcriber=None, **cfg):
    return WindowEngine(scorer or DummyScorer(0.4), transcriber or NullTranscriber(),
                        AppConfig(**cfg), detector=energy_detector)


def feed_in_chunks(proc, audio, seed=0):
    rng, out, i = np.random.default_rng(seed), [], 0
    while i < len(audio):
        n = int(rng.integers(100, 9000))
        out += proc.feed(audio[i:i + n])
        i += n
    return out


# ---------------------------------------------------------------- config / verdict

def test_app_yaml_loads_and_matches_locked_design():
    cfg = load_config()
    assert (cfg.window_sec, cfg.hop_sec, cfg.verdict_avg_windows) == (4.0, 2.0, 3)
    assert cfg.language and cfg.sample_rate == 16000


def test_config_rejects_auto_language_and_unknown_keys(tmp_path):
    with pytest.raises(ValueError):
        AppConfig(language="")
    p = tmp_path / "x.yaml"
    p.write_text("typo_key: 1\n")
    with pytest.raises(ValueError):
        load_config(p)


def test_running_verdict_mean_of_last_three_skips_none():
    v = RunningVerdict(3)
    assert v.mean is None
    for s in [0.1, 0.2, None, 0.9, 0.4]:
        v.add(s)
    assert v.mean == pytest.approx((0.2 + 0.9 + 0.4) / 3)


def test_bands_edges():
    cfg = AppConfig()
    assert [band_for(s, cfg) for s in (0, 29, 30, 50, 70, 71, 100)] == [
        "likely real", "likely real", "unclear", "unclear", "unclear",
        "likely synthetic", "likely synthetic"]
    assert band_for(None, cfg) is None
    assert to_0_100(0.123) == 12 and to_0_100(1.7) == 100


# ---------------------------------------------------------------- live windows

@pytest.mark.parametrize("input_sr", [16000, 48000, 44100])
def test_live_windows_start_every_2s(input_sr):
    proc = StreamProcessor(engine(), input_sr=input_sr)
    msgs = feed_in_chunks(proc, tone(10.0, sr=input_sr))
    assert [m["index"] for m in msgs] == [0, 1, 2, 3]
    assert [m["windows"][0]["start"] for m in msgs] == [0.0, 2.0, 4.0, 6.0]
    assert [m["windows"][0]["end"] for m in msgs] == [4.0, 6.0, 8.0, 10.0]
    assert proc.flush() == []          # 10 s is fully covered


def test_live_windows_equal_make_windows_whatever_the_chunking():
    audio = (0.1 * np.random.default_rng(1).standard_normal(SR * 9)).astype(np.float32)
    seen = []
    for seed in (0, 1):
        sc = LevelScorer()
        proc = StreamProcessor(engine(sc), input_sr=SR)
        feed_in_chunks(proc, audio, seed)
        seen.append(sc.calls)
    ref = make_windows(audio, SR, 4.0, 2.0, pad_last=False)
    assert len(seen[0]) == len(seen[1]) == len(ref) == 3
    for a, b, r in zip(seen[0], seen[1], ref):
        np.testing.assert_array_equal(a, b)
        # live windows are loudness-normalised on their own: same shape as the raw window
        assert np.corrcoef(a, r)[0, 1] > 0.9999


def test_live_tail_flushed_on_stop():
    proc = StreamProcessor(engine(), input_sr=SR)
    msgs = proc.feed(tone(7.5))
    assert [m["windows"][0]["start"] for m in msgs] == [0.0, 2.0]
    tail = proc.flush()
    assert len(tail) == 1 and tail[0]["windows"][0] == {"start": 4.0, "end": 7.5, "score": 0.4}


def test_live_verdict_is_mean_of_last_three_scores():
    scores = [0.1, 0.2, 0.9, 0.4, 0.95]
    proc = StreamProcessor(engine(FixedScores(scores)), input_sr=SR)
    msgs = proc.feed(tone(12.0))
    got = [m["score_0_100"] for m in msgs]
    want = [round(100 * np.mean(scores[max(0, i - 2):i + 1])) for i in range(5)]
    assert got == want
    last = msgs[-1]
    assert last["band"] == "likely synthetic" and last["above_threshold"] is True
    assert last["note"] == "estimate, not proof"


def test_live_silent_window_has_no_score_and_keeps_verdict():
    audio = np.concatenate([tone(4.0), np.zeros(SR * 4, np.float32)])
    proc = StreamProcessor(engine(FixedScores([0.9, 0.9])), input_sr=SR)
    msgs = proc.feed(audio)
    assert msgs[-1]["windows"][0]["score"] is None
    assert msgs[-1]["score_0_100"] == 90
    assert "no_speech" in [w["code"] for w in msgs[-1]["warnings"]]


def test_live_transcript_uses_non_overlapping_windows():
    tr = RecordingTranscriber()
    proc = StreamProcessor(engine(transcriber=tr), input_sr=SR)
    msgs = proc.feed(tone(12.0))       # windows at 0, 2, 4, 6, 8
    assert [m["text"] for m in msgs] == ["w1", "", "w2", "", "w3"]
    assert msgs[-1]["transcript"] == "w1 w2 w3"


def test_live_falling_behind_flag():
    proc = StreamProcessor(engine(), input_sr=SR)
    msgs = proc.feed(tone(8.0))        # two windows become ready in one go
    assert all("falling_behind" in [w["code"] for w in m["warnings"]] for m in msgs)


def test_dummy_scorer_is_always_flagged():
    proc = StreamProcessor(engine(DummyScorer()), input_sr=SR)
    m = proc.feed(tone(4.0))[0]
    assert "dummy_scorer" in [w["code"] for w in m["warnings"]]
    assert 0.0 <= m["windows"][0]["score"] <= 1.0


def test_bad_sample_rate_rejected():
    with pytest.raises(ValueError):
        StreamProcessor(engine(), input_sr=22050.5)
    with pytest.raises(ValueError):
        StreamProcessor(engine(), input_sr=1000)


# ---------------------------------------------------------------- uploads

def padded(speech_sec, lead=0.5, tail=0.5):
    z = lambda s: np.zeros(int(s * SR), np.float32)  # noqa: E731
    return np.concatenate([z(lead), tone(speech_sec), z(tail)])


def test_analyze_windows_and_shape():
    tr = RecordingTranscriber()
    out = analyze_audio(padded(7.0), engine(FixedScores([0.1, 0.3, 0.5]), tr))
    assert [w["start"] for w in out["windows"]] == [0.5, 2.5, 4.5]   # offset = trimmed lead
    assert out["windows"][-1]["end"] == pytest.approx(7.5, abs=1e-3)
    assert out["score_0_100"] == 30 and out["band"] == "unclear"      # mean of ALL windows
    assert out["transcript"] == "w1 w2"                                 # chunks at 0 and 4 s
    assert out["language"] == "id" and isinstance(out["latency_ms"], int)
    assert set(out) == {"windows", "score_0_100", "band", "note", "above_threshold",
                        "transcript", "language", "language_detected", "latency_ms", "warnings"}


def test_analyze_errors():
    with pytest.raises(AnalysisError) as e:
        analyze_audio(tone(2.0), engine())
    assert e.value.code == "too_short"
    with pytest.raises(AnalysisError) as e:
        analyze_audio(np.zeros(SR * 5, np.float32), engine())
    assert e.value.code == "no_speech"
    with pytest.raises(AnalysisError) as e:      # 5 s of audio but only 2 s of speech
        analyze_audio(padded(2.0, lead=1.5, tail=1.5), engine())
    assert e.value.code == "too_short"


def test_analyze_three_to_four_seconds_is_padded_to_one_window():
    out = analyze_audio(padded(3.5, 0, 0), engine())
    assert len(out["windows"]) == 1 and out["windows"][0]["end"] == pytest.approx(3.5, abs=1e-3)


def test_snr_estimate_and_noisy_flag():
    rng = np.random.default_rng(0)
    speech = padded(4.0)

    def with_noise(snr_db):
        ps = np.mean(tone(4.0) ** 2)
        return speech + np.sqrt(ps / 10 ** (snr_db / 10)) * rng.standard_normal(len(speech)).astype(np.float32)
    assert estimate_snr_db(speech) > 60                     # digital silence around a tone
    assert estimate_snr_db(with_noise(30)) > 20
    assert estimate_snr_db(with_noise(0)) < 10
    assert estimate_snr_db(tone(0.3)) is None               # too short to judge
    seg = [(int(0.5 * SR), int(4.5 * SR))]
    e = WindowEngine(DummyScorer(0.2), NullTranscriber(), AppConfig(), detector=lambda a: seg)
    assert "too_noisy" in [w["code"] for w in analyze_audio(with_noise(0), e)["warnings"]]
    assert "too_noisy" not in [w["code"] for w in analyze_audio(with_noise(30), e)["warnings"]]


def test_logs_hold_timings_not_transcripts(caplog):
    class Secret:
        def transcribe(self, w):
            return "rahasia sekali"
    with caplog.at_level(logging.DEBUG):
        out = analyze_audio(padded(6.0), engine(transcriber=Secret()))
        StreamProcessor(engine(transcriber=Secret())).feed(tone(4.0))
    assert "rahasia" in out["transcript"]
    assert "rahasia" not in caplog.text and "total=" in caplog.text


# ---------------------------------------------------------------- scorer plug-in

def test_scorer_factory_loading(monkeypatch):
    mod = types.ModuleType("fake_scorer_mod")

    class S:
        def __init__(self, checkpoint, device, language):
            self.args = (checkpoint, device, language)

        def score(self, w):
            return 0.7
    mod.build = lambda checkpoint, device, language: S(checkpoint, device, language)
    mod.bad = lambda **kw: object()
    monkeypatch.setitem(sys.modules, "fake_scorer_mod", mod)
    s = load_scorer({"kind": "factory", "factory": "fake_scorer_mod:build",
                     "checkpoint": "/x/best.pt"}, "id")
    assert s.args == ("/x/best.pt", None, "id") and s.score(np.zeros(4)) == 0.7
    with pytest.raises(TypeError):
        load_scorer({"kind": "factory", "factory": "fake_scorer_mod:bad", "checkpoint": "c"}, "id")
    with pytest.raises(ValueError):
        load_scorer({"kind": "factory", "factory": "fake_scorer_mod:build"}, "id")
    with pytest.raises(ValueError):
        load_scorer({"kind": "nope"}, "id")


def test_text_from_scorer_mode():
    class WhisperScorer:
        def __init__(self):
            self.n = 0

        def score(self, w):
            return 0.5

        def score_with_text(self, w):
            self.n += 1
            return 0.5, f"t{self.n}"
    assert make_transcriber({"backend": "scorer"}, "id") is None
    with pytest.raises(ValueError):
        WindowEngine(DummyScorer(), None, AppConfig(), detector=energy_detector)
    e = WindowEngine(WhisperScorer(), None, AppConfig(), detector=energy_detector)
    msgs = StreamProcessor(e).feed(tone(8.0))          # windows at 0, 2, 4 s
    assert [m["text"] for m in msgs] == ["t1", "", "t3"]   # Whisper ran on all, text every 4 s
    out = analyze_audio(padded(9.0, 0, 0), WindowEngine(WhisperScorer(), None, AppConfig(),
                                                        detector=energy_detector))
    # windows 0,2,4,6 s: text from 0 and 4 s, plus the last (6 s) so the tail is not lost
    assert out["transcript"] == "t1 t3 t4"


def test_openai_transcriber_with_tiny_random_whisper():
    torch = pytest.importorskip("torch")
    pytest.importorskip("whisper")
    from whisper.model import ModelDimensions, Whisper

    from vdetect.asr.whisper_features import WhisperFeaturizer
    from vdetect.streaming.transcribe import OpenAIWhisperTranscriber
    torch.manual_seed(0)
    dims = ModelDimensions(n_mels=80, n_audio_ctx=1500, n_audio_state=32, n_audio_head=2,
                           n_audio_layer=1, n_vocab=51865, n_text_ctx=448, n_text_state=32,
                           n_text_head=2, n_text_layer=1)
    m = Whisper(dims)
    with torch.no_grad():
        m.decoder.positional_embedding.normal_(0, 0.02)
    feat = WhisperFeaturizer("tiny-random", "id", device="cpu", model=m, max_tokens=4)
    tr = OpenAIWhisperTranscriber(language="id", featurizer=feat)
    assert isinstance(tr.transcribe(tone(4.0)), str)
    with pytest.raises(ValueError):
        OpenAIWhisperTranscriber(language="en", featurizer=feat)


# ---------------------------------------------------------------- display transcript language

class DetectingTranscriber:
    """Like FasterWhisperTranscriber with transcriber.language: auto (language None)."""
    language = None

    def __init__(self, langs):
        self.langs, self.last_language = list(langs), None

    def transcribe(self, window):
        self.last_language = self.langs.pop(0)
        return f"t-{self.last_language}"


def test_pick_language_keeps_to_allowed_languages():
    from vdetect.streaming.transcribe import pick_language
    probs = [("ms", 0.6), ("id", 0.3), ("en", 0.1)]   # Whisper often hears Indonesian as Malay
    assert pick_language(probs, ["id", "en"]) == "id"
    assert pick_language([("en", 0.9), ("id", 0.1)], ["id", "en"]) == "en"
    assert pick_language([("fr", 1.0)], ["id", "en"]) == "id"


def test_majority_language():
    from vdetect.streaming.transcribe import majority_language
    assert majority_language(["en", "id", "en"], "id") == "en"
    assert majority_language([None, None], "id") == "id"
    assert majority_language([], "en") == "en"


def test_upload_reports_detected_language_and_score_is_unchanged():
    audio = padded(10.0)
    fixed = analyze_audio(audio, engine(FixedScores([0.8] * 5), RecordingTranscriber()))
    auto = analyze_audio(audio, engine(FixedScores([0.8] * 5), DetectingTranscriber(["en"] * 3)))
    assert fixed["language"] == "id" and fixed["language_detected"] is False
    assert auto["language"] == "en" and auto["language_detected"] is True
    assert auto["score_0_100"] == fixed["score_0_100"]


def test_live_reports_latest_detected_language():
    proc = StreamProcessor(engine(transcriber=DetectingTranscriber(["id", "en", "en"])), input_sr=SR)
    msgs = proc.feed(tone(12.0))
    assert msgs[0]["language"] == "id" and msgs[-1]["language"] == "en"
    assert all(m["language_detected"] for m in msgs)


def test_auto_language_needs_faster_backend():
    with pytest.raises(ValueError):
        make_transcriber({"backend": "openai", "language": "auto"}, "id")
    with pytest.raises(ValueError):
        make_transcriber({"backend": "faster", "language": "fr"}, "id")


def test_faster_auto_redecodes_when_whisper_picks_another_language():
    from types import SimpleNamespace
    from vdetect.streaming.transcribe import FasterWhisperTranscriber
    calls = []

    class FakeModel:
        def transcribe(self, audio, language=None, **kw):
            calls.append(language)
            info = SimpleNamespace(language="ms", language_probability=0.5,
                                   all_language_probs=[("ms", 0.5), ("id", 0.4), ("en", 0.1)])
            return iter([SimpleNamespace(text=f" halo ({language}) ")]), info

    tr = object.__new__(FasterWhisperTranscriber)
    tr.model, tr.language, tr.languages, tr.last_language = FakeModel(), None, ("id", "en"), None
    assert tr.transcribe(np.zeros(SR, np.float32)) == "halo (id)"
    assert calls == [None, "id"] and tr.last_language == "id"
