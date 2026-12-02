"""Whisper feature extractor on a tiny RANDOM Whisper (no downloads)."""
import json

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

torch = pytest.importorskip("torch")
whisper = pytest.importorskip("whisper")
from whisper.model import ModelDimensions, Whisper  # noqa: E402

from vdetect.asr import whisper_features as wf  # noqa: E402

SR = 16000


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    dims = ModelDimensions(n_mels=80, n_audio_ctx=1500, n_audio_state=32, n_audio_head=2,
                           n_audio_layer=1, n_vocab=51865, n_text_ctx=448, n_text_state=32,
                           n_text_head=2, n_text_layer=1)
    m = Whisper(dims)
    # openai-whisper allocates the decoder's positional embedding with torch.empty (real
    # checkpoints overwrite it); a random test model must initialise it or it holds garbage/NaN.
    with torch.no_grad():
        m.decoder.positional_embedding.normal_(0, 0.02)
    assert all(torch.isfinite(p).all() for p in m.parameters())
    return m


@pytest.fixture(scope="module")
def feat(tiny):
    return wf.WhisperFeaturizer("tiny-random", "id", device="cpu", model=tiny, max_tokens=8)


def noise(n, seed=0):
    return (0.05 * np.random.default_rng(seed).standard_normal((n, 4 * SR))).astype(np.float32)


def test_shapes_and_ranges(feat):
    r = feat(noise(3))
    assert r.enc.shape == (3, 64) and r.dec.shape == (3, len(wf.DEC_COLS))
    assert len(r.text) == 3
    d = dict(zip(wf.DEC_COLS, r.dec.T))
    assert np.all(d["mean_logprob"] <= 1e-6) and np.all(d["min_logprob"] <= d["mean_logprob"] + 1e-6)
    assert np.all(d["mean_entropy"] >= 0) and np.all(d["max_entropy"] >= d["mean_entropy"] - 1e-6)
    assert np.all((d["no_speech_prob"] >= 0) & (d["no_speech_prob"] <= 1))
    assert np.all((d["n_tokens"] >= 0) & (d["n_tokens"] <= 8))   # max_tokens respected


def test_deterministic_and_batch_independent(feat):
    x = noise(2, seed=3)
    a, b = feat(x), feat(x[:1])
    np.testing.assert_allclose(a.enc[:1], b.enc, atol=1e-4)
    np.testing.assert_allclose(a.dec[:1], b.dec, atol=1e-4)


def test_language_is_fixed(feat):
    assert feat.tok.to_language_token("id") in feat.sot_seq
    assert feat.sot_seq[-1] == feat.tok.no_timestamps
    with pytest.raises(ValueError):
        wf.WhisperFeaturizer("x", "", device="cpu", model=feat.model)


def test_encoder_pooling_uses_window_frames(feat):
    assert feat.enc_frames == 200


def _split(tmp_path, n_files):
    rows = []
    for i in range(n_files):
        sec = [3.0, 6.0, 9.0][i % 3]
        sf.write(tmp_path / f"f{i}.wav", noise(1, seed=i)[0].repeat(3)[: int(sec * SR)], SR)
        rows.append({"path": f"f{i}.wav", "label": i % 2, "dataset": "toy", "speaker_id": "s",
                     "duration_s": sec})
    pd.DataFrame(rows).to_csv(tmp_path / "manifest.csv", index=False)
    return tmp_path / "manifest.csv"


class Counting:
    def __init__(self, inner):
        self.inner, self.calls = inner, 0
        self.dim = inner.dim

    def info(self):
        return self.inner.info()

    def __call__(self, w):
        self.calls += 1
        return self.inner(w)


def test_extract_resume_and_load(tmp_path, feat):
    man = _split(tmp_path, 5)
    out = tmp_path / "feat"
    c = Counting(feat)
    paths = wf.extract_manifest(man, out, c, batch_size=4, shard_size=2, progress=False)
    assert len(paths) == 3 and all(p.exists() for p in paths)
    first_calls = c.calls
    paths[1].unlink()                                   # simulate a dead session mid-way
    wf.extract_manifest(man, out, c, batch_size=4, shard_size=2, progress=False)
    assert 0 < c.calls - first_calls < first_calls      # only the missing shard was redone
    f = wf.load_features(out)
    # 3 s -> 1 window, 6 s -> 3 windows (0-4, 2-6 exact... + padded), 9 s -> 4
    per_file = np.bincount(f["file_idx"])
    assert len(per_file) == 5 and np.all(per_file >= 1)
    assert f["enc"].shape == (len(f["file_idx"]), feat.dim)
    assert list(f["label"]) == [i % 2 for i in f["file_idx"]]
    assert json.loads((out / "meta.json").read_text())["language"] == "id"


def test_extract_refuses_mixed_settings(tmp_path, feat):
    man = _split(tmp_path, 2)
    out = tmp_path / "feat"
    wf.extract_manifest(man, out, feat, shard_size=5, progress=False)
    with pytest.raises(RuntimeError):
        wf.extract_manifest(man, out, feat, hop_sec=1.0, shard_size=5, progress=False)


def test_load_features_detects_missing_shard(tmp_path, feat):
    man = _split(tmp_path, 3)
    out = tmp_path / "feat"
    paths = wf.extract_manifest(man, out, feat, shard_size=1, progress=False)
    paths[2].unlink()
    with pytest.raises(FileNotFoundError):
        wf.load_features(out)


def test_fp16_activations_keep_float32_weights(tiny):
    """Colab A100 crash: model.half() made Whisper's float32 LayerNorm see half weights.
    fp16 must only change the activations, like whisper.decode(fp16=True)."""
    f16 = wf.WhisperFeaturizer("tiny-random", "en", device="cpu", model=tiny, max_tokens=4,
                               fp16=True)
    assert all(p.dtype == torch.float32 for p in f16.model.parameters())
    try:
        r16 = f16(noise(2, seed=3))
    except RuntimeError as e:  # some CPU builds lack half kernels; the dtype check above holds
        if "not implemented for 'Half'" in str(e):
            pytest.skip(str(e))
        raise
    r32 = wf.WhisperFeaturizer("tiny-random", "en", device="cpu", model=tiny, max_tokens=4,
                               fp16=False)(noise(2, seed=3))
    assert r16.enc.shape == r32.enc.shape and np.isfinite(r16.enc).all()
    assert np.allclose(r16.enc, r32.enc, atol=0.05)
