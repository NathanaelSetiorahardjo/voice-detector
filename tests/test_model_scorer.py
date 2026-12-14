"""App scorer adapter (vdetect.streaming.model_scorer) and the laptop "lite" fallback model.

Tiny RANDOM models only (no downloads): the point is that every checkpoint type of this repo
loads by config, scores a 4 s window in [0, 1] the same way training/scoring does, and that the
preference list falls through to the next file when one is missing or wrong.
"""
import json
import zipfile

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from test_fusion import TINY, FakeWhisper, make_split, save_ckpt  # noqa: E402

from vdetect import lite  # noqa: E402
from vdetect.streaming import DummyScorer, Scorer, TextScorer, load_scorer  # noqa: E402
from vdetect.streaming import model_scorer as ms  # noqa: E402

SR = 16000


def window(seed=0, tone=False):
    rng = np.random.default_rng(seed)
    x = 0.05 * rng.standard_normal(4 * SR)
    if tone:
        x += 0.05 * np.sin(2 * np.pi * 3000 * np.arange(4 * SR) / SR)
    return x.astype(np.float32)


# ---------------------------------------------------------------- lite features / model

def test_lite_features_shape_finite_and_gain_free_ltas():
    for w in (window(), np.zeros(4 * SR, np.float32), window()[:1000]):
        f = lite.features(w)
        assert f.shape == (lite.FEATURE_DIM,) and f.dtype == np.float32
        assert np.isfinite(f).all()
    a, b = lite.features(window()), lite.features(window() * 0.1)
    ltas = slice(6 * lite.N_LFCC, 6 * lite.N_LFCC + lite.N_BANDS)
    np.testing.assert_allclose(a[ltas], b[ltas], atol=1e-3)  # LTAS has its mean removed


def test_lite_zero_padding_does_not_change_features():
    w = window()[:3 * SR]
    padded = np.concatenate([w, np.zeros(SR, np.float32)])
    # the one frame that straddles the padding edge moves the delta means a little; the padding
    # itself (silent frames) is dropped, so nothing else changes
    np.testing.assert_allclose(lite.features(w), lite.features(padded), rtol=0.05, atol=0.2)


def test_lite_model_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    d = lite.FEATURE_DIM
    m = lite.LiteModel(rng.standard_normal(d), rng.random(d) + 0.5,
                       [rng.standard_normal((d, 4)), rng.standard_normal((4, 1))],
                       [rng.standard_normal(4), rng.standard_normal(1)], {"classifier": "x"})
    m.save(tmp_path / "m.npz")
    m2 = lite.LiteModel.load(tmp_path / "m.npz")
    w = window()
    assert m2.logit(w) == pytest.approx(m.logit(w), rel=1e-5)
    assert m2.meta["classifier"] == "x" and m2.meta["feature_version"] == lite.FEATURE_VERSION
    z = dict(np.load(tmp_path / "m.npz"))
    z["meta"] = np.array(json.dumps({"feature_version": 0, "feature_dim": d}))
    np.savez(tmp_path / "old.npz", **z)
    with pytest.raises(ValueError, match="retrain"):
        lite.LiteModel.load(tmp_path / "old.npz")


def zip_split(tmp_path, name, n, seed):
    """make_split, then packed like Drive's processed/<ds>/<split>/audio.zip + manifest.csv."""
    src = tmp_path / f"{name}_files"
    make_split(src, n=n, seed=seed)
    out = tmp_path / name
    out.mkdir()
    with zipfile.ZipFile(out / "audio.zip", "w") as z:
        for f in src.glob("*.wav"):
            z.write(f, f.name)
    (out / "manifest.csv").write_bytes((src / "manifest.csv").read_bytes())
    return out / "audio.zip"


def test_train_lite_end_to_end_from_zip(tmp_path):
    from scripts import train_lite as tl
    tr, dv = zip_split(tmp_path, "train", 60, 0), zip_split(tmp_path, "dev", 30, 1)
    out = tmp_path / "ck" / "lite.npz"
    assert tl.main(["--train", str(tr), "--dev", str(dv), "--out", str(out), "--workers", "1",
                    "--max-files", "40"]) == 0
    rep = json.loads(out.with_suffix(".json").read_text())
    assert rep["n_train_files"] == 40 and rep["dev"] == "LA dev"
    assert rep["dev_eer_file"] < 0.2          # tone vs no tone: easy
    s = ms.build_scorer(str(out))
    assert isinstance(s, ms.LiteScorer)
    assert s.score(window(tone=True)) > s.score(window())


def test_train_lite_without_dev_holds_out_train_files(tmp_path):
    from scripts import train_lite as tl
    tr = zip_split(tmp_path, "train", 50, 0)
    out = tmp_path / "lite.npz"
    assert tl.main(["--train", str(tr), "--out", str(out), "--workers", "1"]) == 0
    rep = json.loads(out.with_suffix(".json").read_text())
    assert rep["dev"].startswith("held-out") and rep["n_train_files"] + rep["n_dev_files"] == 50


# ---------------------------------------------------------------- acoustic checkpoints

def save_lcnn(path):
    from vdetect.models.logspec_cnn import LogSpecLCNN
    torch.manual_seed(0)
    m = LogSpecLCNN(width=4)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": m.state_dict(), "epoch": 3, "dev": {"eer_file": 0.1},
                "config": {"experiment": "E1a-phone", "seed": 0,
                           "model": {"name": "logspec_lcnn", "width": 4}, "train": {}}}, path)
    return m.eval()


def test_e1a_checkpoint_scores_like_the_model(tmp_path):
    m = save_lcnn(tmp_path / "E1a-phone" / "best.pt")
    s = ms.build_scorer(str(tmp_path / "E1a-phone" / "best.pt"), device="cpu")
    assert isinstance(s, ms.AcousticScorer) and isinstance(s, Scorer)
    assert not isinstance(s, TextScorer)
    w = window()
    with torch.no_grad():
        want = torch.sigmoid(m(torch.from_numpy(w)[None]))[0].item()
    assert s.score(w) == pytest.approx(want, abs=1e-5)
    info = s.info()
    assert info["experiment"] == "E1a-phone" and info["best_epoch"] == 3


@pytest.mark.parametrize("model_kw", [{}, {"freeze_ssl": True, "ssl_layers": 1}])
def test_e2_and_e2_frozen_checkpoints(tmp_path, model_kw):
    p = save_ckpt(tmp_path / "best.pt", experiment="E2-frozen" if model_kw else "E2", **model_kw)
    if model_kw:  # E2-frozen: the checkpoint holds AASIST only
        assert not any(k.startswith("ssl.") for k in torch.load(p, weights_only=False)["model"])
    s = ms.build_scorer(str(p), device="cpu")
    assert isinstance(s, ms.AcousticScorer)
    v = s.score(window())
    assert 0.0 <= v <= 1.0
    assert s.score(window()) == v  # eval mode: deterministic


def test_preference_list_skips_missing_and_broken(tmp_path, caplog):
    save_lcnn(tmp_path / "E1a-phone" / "best.pt")
    (tmp_path / "E2").mkdir()
    (tmp_path / "E2" / "best.pt").write_bytes(b"not a checkpoint")
    torch.save({"finished": True, "config": {}}, tmp_path / "last.pt")
    s = ms.build_scorer([str(tmp_path / "E3" / "best.pt"), str(tmp_path / "E2" / "best.pt"),
                         str(tmp_path / "last.pt"), str(tmp_path / "E1a-phone" / "best.pt")],
                        device="cpu")
    assert s.experiment == "E1a-phone"
    with pytest.raises(FileNotFoundError, match="missing"):
        ms.build_scorer([str(tmp_path / "nope.pt")])


def test_glob_entries_take_seed0_first(tmp_path):
    for seed in (1, 0):
        save_lcnn(tmp_path / "E1a-phone" / f"seed{seed}" / "best.pt")
    s = ms.build_scorer([str(tmp_path / "E2" / "seed*" / "best.pt"),
                         str(tmp_path / "E1a-phone" / "seed*" / "best.pt")], device="cpu")
    assert s.path.parent.name == "seed0"


def test_relative_paths_are_from_repo_root():
    assert ms.resolve_path("checkpoints/x.pt") == ms.REPO_ROOT / "checkpoints" / "x.pt"


# ---------------------------------------------------------------- fusion checkpoints

def save_fusion(path, acoustic_ckpt, blocks, dims):
    from vdetect.fusion.mlp import FusionMLP
    torch.manual_seed(1)
    in_dim = sum(dims[b] for b in blocks)
    head = FusionMLP(in_dim, hidden=16)
    rng = np.random.default_rng(0)
    norm = {b: {"mean": rng.standard_normal(dims[b]).tolist(),
                "std": (rng.random(dims[b]) + 0.5).tolist()} for b in blocks}
    fusion = {"blocks": blocks, "dims": {b: dims[b] for b in blocks}, "in_dim": in_dim,
              "norm": norm, "acoustic": "E2-frozen",
              "acoustic_ckpt_sha256": ms.sha256(acoustic_ckpt), "whisper": "fake"}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": head.state_dict(), "epoch": 5, "dev": {"eer_file": 0.05},
                "config": {"experiment": "E3-frozen", "seed": 0, "mlp": {"hidden": 16},
                           "fusion": fusion}}, path)
    return head.eval(), norm


@pytest.mark.parametrize("blocks", [["e2", "enc"], ["e2", "enc", "dec"]])
def test_fusion_scorer_matches_manual_pipeline(tmp_path, blocks):
    from vdetect.fusion.embeddings import AcousticEmbedder
    from vdetect.fusion.mlp import apply_normaliser
    # full (not frozen) tiny E2: a frozen tiny model's random XLS-R is re-drawn at every load,
    # while the real E2-frozen gets the same pretrained XLS-R from Hugging Face every time
    other = save_ckpt(tmp_path / "other" / "best.pt", torch_seed=5)
    ac = save_ckpt(tmp_path / "E2" / "best.pt")
    emb = AcousticEmbedder(ac, device="cpu", amp="none")
    fw = FakeWhisper(decode="dec" in blocks)
    dims = {"e2": emb.dim, "enc": fw.dim, "dec": 6}
    head, norm = save_fusion(tmp_path / "E3" / "best.pt", ac, blocks, dims)
    # the wrong acoustic checkpoint first: it must be skipped by its hash
    s = ms.FusionScorer(tmp_path / "E3" / "best.pt", "cpu", "id",
                        acoustic_checkpoint=[str(other), str(ac)], featurizer=fw)
    w = window(3)
    x = {"e2": emb(w[None])[0], **{b: getattr(fw(w[None]), b) for b in blocks if b != "e2"}}
    with torch.no_grad():
        want = torch.sigmoid(head(torch.from_numpy(apply_normaliser(x, norm, blocks))))[0].item()
    assert s.score(w) == pytest.approx(want, abs=1e-5)
    assert s.info()["blocks"] == blocks


def test_fusion_without_its_acoustic_checkpoint_falls_through(tmp_path):
    ac = save_ckpt(tmp_path / "E2-frozen" / "best.pt", freeze_ssl=True, ssl_layers=1)
    other = save_ckpt(tmp_path / "other.pt", torch_seed=5, freeze_ssl=True, ssl_layers=1)
    save_fusion(tmp_path / "E3.pt", ac, ["e2"], {"e2": 160})
    with pytest.raises(FileNotFoundError, match="acoustic_checkpoint"):
        ms.FusionScorer(tmp_path / "E3.pt", "cpu", "id", acoustic_checkpoint=[str(other)])
    s = ms.build_scorer([str(tmp_path / "E3.pt"), str(ac)], device="cpu",
                        acoustic_checkpoint=[str(other)])
    assert s.experiment == "E2"  # save_ckpt's experiment name; the fusion was skipped
    s = ms.build_scorer([str(tmp_path / "E3.pt")], device="cpu", acoustic_checkpoint=[str(ac)])
    assert s.kind == "fusion" and 0 <= s.score(window()) <= 1


def test_e4_scorer_returns_text():
    assert issubclass(ms.FusionTextScorer, ms.FusionScorer)
    assert hasattr(ms.FusionTextScorer, "score_with_text")
    assert not hasattr(ms.FusionScorer, "score_with_text")


# ---------------------------------------------------------------- app config

def test_load_scorer_model_kind(tmp_path, monkeypatch):
    monkeypatch.delenv("VDETECT_SCORER_CKPT", raising=False)
    missing = {"kind": "model", "checkpoint": [str(tmp_path / "a.pt")]}
    assert isinstance(load_scorer({**missing, "if_missing": "dummy"}, "id"), DummyScorer)
    with pytest.raises(FileNotFoundError):
        load_scorer(missing, "id")
    with pytest.raises(ValueError):
        load_scorer({**missing, "if_missing": "maybe"}, "id")
    save_lcnn(tmp_path / "b.pt")
    monkeypatch.setenv("VDETECT_SCORER_CKPT", str(tmp_path / "b.pt"))
    s = load_scorer({**missing, "device": "cpu"}, "id")
    assert s.experiment == "E1a-phone"


def test_app_yaml_uses_the_model_list_with_a_safe_fallback():
    from vdetect.streaming import load_config
    sc = load_config().scorer
    assert sc["kind"] == "model" and sc["if_missing"] == "dummy"
    assert sc["checkpoint"][-1].endswith(".npz")  # the laptop model is the last resort


# ---------------------------------------------------------------- calibration / int8

def write_calibration(ckpt, **kw):
    cal = {"checkpoint_sha256": ms.sha256(ckpt), "logit_offset": 2.0, "temperature": 1.0, **kw}
    (ckpt.parent / ms.CALIBRATION_FILE).write_text(json.dumps(cal))


def test_calibration_json_shifts_scores_only_for_its_checkpoint(tmp_path):
    p = tmp_path / "E1a-phone" / "seed0" / "best.pt"
    save_lcnn(p)
    w = window()
    raw = ms.build_scorer(str(p), device="cpu")
    assert raw.info()["calibrated"] is False
    write_calibration(p)
    cal = ms.build_scorer(str(p), device="cpu")
    lg = cal.logit(w)
    assert cal.score(w) == pytest.approx(1 / (1 + np.exp(-(lg - 2.0))), abs=1e-6)
    assert cal.score(w) < raw.score(w)
    assert cal.info()["calibrated"] is True and cal.info()["logit_offset"] == 2.0
    assert ms.build_scorer(str(p), device="cpu", calibrate=False).score(w) == raw.score(w)
    save_lcnn(p)  # same weights -> same file -> still applies; now change the file:
    torch.save({**torch.load(p, weights_only=False), "epoch": 99}, p)
    assert ms.build_scorer(str(p), device="cpu").info()["calibrated"] is False


def test_lite_and_fusion_scorers_take_calibration(tmp_path):
    rng = np.random.default_rng(0)
    d = lite.FEATURE_DIM
    m = lite.LiteModel(np.zeros(d), np.ones(d), [rng.standard_normal((d, 1)) * 0.01], [np.zeros(1)])
    m.save(tmp_path / "lite" / "lite.npz")
    write_calibration(tmp_path / "lite" / "lite.npz", logit_offset=-1.0, temperature=2.0)
    s = ms.build_scorer(str(tmp_path / "lite" / "lite.npz"))
    w = window()
    assert s.score(w) == pytest.approx(1 / (1 + np.exp(-(s.logit(w) + 1.0) / 2.0)), abs=1e-6)
    assert issubclass(ms.FusionScorer, ms._Calibrated)


def test_int8_scorer_runs_close_to_fp32(tmp_path):
    p = save_ckpt(tmp_path / "best.pt")
    w = window()
    a = ms.build_scorer(str(p), device="cpu")
    b = ms.build_scorer(str(p), device="cpu", int8=True)
    assert b.info()["int8"] is True and a.info()["int8"] is False
    assert abs(a.logit(w) - b.logit(w)) < 0.5


def test_find_offset_hits_the_target_false_alarm_rate():
    from scripts import calibrate_app as ca
    rng = np.random.default_rng(0)
    real = [rng.normal(2.0, 1.0, rng.integers(1, 5)) for _ in range(200)]  # scored "too fake"
    assert ca.far_at(real, 0.0) > 0.8
    off = ca.find_offset(real, 0.05)
    assert ca.far_at(real, off) <= 0.05
    assert ca.far_at(real, off - 0.05) > 0.05 - 1e-9  # the smallest such offset
    # few false alarms already: the threshold moves DOWN to the target rate (more fakes caught)
    assert ca.find_offset([np.array([-30.0])] * 30, 0.05) == pytest.approx(-30.0, abs=1e-6)


def test_calibrate_app_end_to_end(tmp_path, monkeypatch):
    """Real = noise, fake = noise + 3 kHz tone, through the app's own upload path (ffmpeg decode,
    trimming, loudness, windows). The lite model is biased so every real file starts 'fake'."""
    from scripts import calibrate_app as ca
    from vdetect.preprocess import find_ffmpeg
    from vdetect.streaming import processor
    if not find_ffmpeg():
        pytest.skip("ffmpeg not installed")
    monkeypatch.setattr(processor, "silero_speech", lambda a, **k: [(0, len(a))])
    real_dir, fake_dir = tmp_path / "real", tmp_path / "fake"
    make_split(real_dir, n=30, seed=0)
    for d, keep in ((real_dir, 0), (fake_dir, 1)):
        d.mkdir(exist_ok=True)
    rng = np.random.default_rng(1)
    t = np.arange(5 * SR) / SR
    for i in range(30):
        x = 0.05 * rng.standard_normal(len(t))
        sf.write(str(real_dir / f"r{i}.wav"), x.astype(np.float32), SR)
        sf.write(str(fake_dir / f"f{i}.wav"),
                 (x + 0.05 * np.sin(2 * np.pi * 3000 * t)).astype(np.float32), SR)
    for f in list(real_dir.glob("f*.wav")):
        f.unlink()  # keep only the pure-noise r*.wav as "real"
    # a lite model that separates tone from noise, then biased by +5 logits (real looks fake)
    tr = zip_split(tmp_path, "train", 60, 0)
    ck = tmp_path / "ck" / "lite.npz"
    from scripts import train_lite as tl
    assert tl.main(["--train", str(tr), "--out", str(ck), "--workers", "1"]) == 0
    m = lite.LiteModel.load(ck)
    m.biases[-1] = m.biases[-1] + 5.0
    m.save(ck)
    cfg = tmp_path / "app.yaml"
    cfg.write_text((ms.REPO_ROOT / "configs" / "app.yaml").read_text(encoding="utf-8"))
    assert ca.main(["--real", str(real_dir), "--fake", str(fake_dir), "--checkpoint", str(ck),
                    "--config", str(cfg), "--target-far", "0.1"]) == 0
    res = json.loads((ck.parent / ms.CALIBRATION_FILE).read_text())
    assert res["n_real_files"] == 30 and res["real_far_after"] <= 0.1
    assert res["real_far_before"] > res["real_far_after"]
    assert (ck.parent / "calibration_files.csv").exists()
    s = ms.build_scorer(str(ck))
    assert s.info()["calibrated"] is True
