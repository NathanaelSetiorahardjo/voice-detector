"""E3/E4 fusion: acoustic embeddings, feature alignment, normalisation, MLP train/score scripts.

Everything runs on CPU with a tiny RANDOM XLS-R + AASIST and a fake or tiny random Whisper. The
half-precision paths (fp16/bf16 autocast of the acoustic model, fp16-stored Whisper features) are
run on CPU on purpose: the Whisper fp16 crash only showed up on a Colab GPU.
"""
import json

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from vdetect.asr import whisper_features as wf  # noqa: E402
from vdetect.fusion import mlp as fm  # noqa: E402
from vdetect.fusion.embeddings import AcousticEmbedder, extract_embeddings, load_embeddings  # noqa: E402
from vdetect.models.aasist import XLSRAASIST  # noqa: E402

SR = 16000
TINY = dict(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
            conv_dim=[32] * 7, do_stable_layer_norm=True, feat_extract_norm="layer", conv_bias=True)


def save_ckpt(path, experiment="E2", seed=0, torch_seed=0, **model_kw):
    torch.manual_seed(torch_seed)
    cfg_model = {"name": "xlsr_aasist", "ssl_config": TINY, **model_kw}
    m = XLSRAASIST(ssl_config=TINY, **model_kw)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": m.state_dict(), "epoch": 1, "dev": {},
                "config": {"experiment": experiment, "seed": seed, "model": cfg_model,
                           "window_sec": 4.0, "hop_sec": 2.0, "train": {"amp": "fp16"}}}, path)
    return path


def make_split(root, n=36, seed=0):
    """Spoof (label 1) = a 3 kHz tone on top of noise: separable by simple window features."""
    rng = np.random.default_rng(seed)
    rows = []
    root.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        lab = int(i % 3 != 0)
        dur = 1.5 + (i % 5) * 1.7
        t = np.arange(int(dur * SR)) / SR
        x = 0.05 * rng.standard_normal(len(t))
        if lab:
            x += 0.05 * np.sin(2 * np.pi * 3000 * t)
        sf.write(str(root / f"f{i}.wav"), x.astype(np.float32), SR, subtype="PCM_16")
        rows.append({"path": f"f{i}.wav", "label": lab, "speaker_id": f"s{i % 4}",
                     "duration_s": dur})
    pd.DataFrame(rows).to_csv(root / "manifest.csv", index=False)
    return root / "manifest.csv"


class FakeWhisper:
    """Stands in for WhisperFeaturizer in extract_manifest: deterministic, informative features."""
    model_name, language = "fake", "en"

    def __init__(self, decode=True):
        self.decode = decode

    dim = 8

    def __call__(self, w):
        spec = np.abs(np.fft.rfft(w, axis=1))
        bands = np.stack([spec[:, k * 4000:(k + 1) * 4000].mean(1) for k in range(4)], 1)
        enc = np.hstack([np.log(bands + 1e-6), np.log(bands + 1e-6) ** 2]).astype(np.float32)
        if self.decode:
            dec = np.stack([-bands[:, 0], -bands[:, 1], bands[:, 2], bands[:, 3],
                            np.zeros(len(w)), np.full(len(w), 0.5)], 1).astype(np.float32)
        else:
            dec = np.full((len(w), len(wf.DEC_COLS)), np.nan, np.float32)
        return wf.WindowFeatures(enc, dec, [""] * len(w))

    def info(self):
        out = {"model": self.model_name, "language": "en", "enc_frames": 200, "max_tokens": 8,
               "fp16": False, "device": "cpu", "dim": self.dim, "dec_cols": list(wf.DEC_COLS),
               "whisper_version": "fake"}
        if not self.decode:
            out["decode"] = False
        return out


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    d = tmp_path_factory.mktemp("fusion")
    man = make_split(d / "data" / "dev")
    ck = save_ckpt(d / "ckpt" / "E2-frozen" / "seed0" / "best.pt", experiment="E2-frozen")
    emb_dir, wh_dir = d / "feat" / "emb" / "dev", d / "feat" / "whisper" / "dev"
    extract_embeddings(man, emb_dir, AcousticEmbedder(ck, device="cpu"), batch_size=8,
                       shard_size=10, progress=False)
    wf.extract_manifest(man, wh_dir, FakeWhisper(), batch_size=8, shard_size=10, progress=False)
    return {"dir": d, "manifest": man, "ckpt": ck, "emb": emb_dir, "whisper": wh_dir}


# ------------------------------------------------------------------ acoustic embeddings

def test_embedding_is_the_input_of_the_output_layer(tmp_path):
    ck = save_ckpt(tmp_path / "best.pt")
    e = AcousticEmbedder(ck, device="cpu", amp="none")
    x = (0.05 * np.random.default_rng(0).standard_normal((3, 4 * SR))).astype(np.float32)
    emb, logit = e(x)
    assert emb.shape == (3, e.dim) == (3, 160) and logit.shape == (3,)
    with torch.no_grad():
        direct = e.model(torch.from_numpy(x)).numpy()
        via = e.model.backend.out_layer(torch.from_numpy(emb)).squeeze(-1).numpy()
    np.testing.assert_allclose(logit, direct, atol=1e-5)
    np.testing.assert_allclose(logit, via, atol=1e-5)  # eval mode: dropout is identity


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("frozen", [False, True])
def test_half_precision_embedding_on_cpu_matches_fp32(tmp_path, dtype, frozen):
    """The GPU path (autocast fp16 / bf16, fp32 weights) on CPU, for E2 and E2-frozen checkpoints."""
    kw = {"freeze_ssl": True} if frozen else {}
    ck = save_ckpt(tmp_path / "best.pt", **kw)
    x = (0.05 * np.random.default_rng(1).standard_normal((2, 4 * SR))).astype(np.float32)
    ref_e, ref_l = AcousticEmbedder(ck, device="cpu", amp="none")(x)
    half = AcousticEmbedder(ck, device="cpu", autocast=("cpu", dtype))
    if frozen:  # frozen checkpoints hold only AASIST; give both the same (random) front-end
        half.model.ssl.load_state_dict(AcousticEmbedder(ck, device="cpu", amp="none").model.ssl.state_dict())
        ref = AcousticEmbedder(ck, device="cpu", amp="none")
        ref.model.ssl.load_state_dict(half.model.ssl.state_dict())
        ref_e, ref_l = ref(x)
    e, lg = half(x)
    assert e.dtype == np.float32 and lg.dtype == np.float32
    assert np.isfinite(e).all() and np.isfinite(lg).all()
    assert all(p.dtype == torch.float32 for p in half.model.parameters())  # never model.half()
    tol = 0.05 if dtype == torch.float16 else 0.15
    np.testing.assert_allclose(e, ref_e, atol=tol * (np.abs(ref_e).max() + 1))
    np.testing.assert_allclose(lg, ref_l, atol=tol * (np.abs(ref_l).max() + 1))


def test_embeddings_align_with_whisper_and_resume(setup):
    e, w = load_embeddings(setup["emb"]), wf.load_features(setup["whisper"])
    assert np.array_equal(e["file_idx"], w["file_idx"]) and np.array_equal(e["win_idx"], w["win_idx"])
    assert e["meta"]["experiment"] == "E2-frozen" and e["meta"]["ckpt_sha256"]
    assert e["meta"]["manifest_sha256"] == w["meta"]["manifest_sha256"]
    # resume: an existing shard is not recomputed
    shard = setup["emb"] / "shard_00000.npz"
    mtime = shard.stat().st_mtime_ns
    extract_embeddings(setup["manifest"], setup["emb"], AcousticEmbedder(setup["ckpt"], device="cpu"),
                       batch_size=8, shard_size=10, progress=False)
    assert shard.stat().st_mtime_ns == mtime


def test_embeddings_refuse_another_checkpoint(setup, tmp_path):
    other = save_ckpt(tmp_path / "other.pt", torch_seed=5)
    with pytest.raises(RuntimeError, match="another checkpoint"):
        extract_embeddings(setup["manifest"], setup["emb"], AcousticEmbedder(other, device="cpu"),
                           batch_size=8, shard_size=10, progress=False)


# ------------------------------------------------------------------ Whisper encoder-only mode

def test_whisper_encoder_only_mode(tmp_path):
    whisper = pytest.importorskip("whisper")
    from whisper.model import ModelDimensions, Whisper
    torch.manual_seed(0)
    m = Whisper(ModelDimensions(n_mels=80, n_audio_ctx=1500, n_audio_state=32, n_audio_head=2,
                                n_audio_layer=1, n_vocab=51865, n_text_ctx=448, n_text_state=32,
                                n_text_head=2, n_text_layer=1))
    with torch.no_grad():
        m.decoder.positional_embedding.normal_(0, 0.02)
    full = wf.WhisperFeaturizer("tiny-random", "en", device="cpu", model=m, max_tokens=4)
    enc_only = wf.WhisperFeaturizer("tiny-random", "en", device="cpu", model=m, decode=False)
    x = (0.05 * np.random.default_rng(0).standard_normal((2, 4 * SR))).astype(np.float32)
    a, b = full(x), enc_only(x)
    np.testing.assert_allclose(a.enc, b.enc, atol=1e-5)
    assert np.isnan(b.dec).all() and b.text == ["", ""]
    assert "decode" not in full.info() and enc_only.info()["decode"] is False
    # fp16 mel path on CPU (what Colab GPUs run): finite and close to fp32
    h = wf.WhisperFeaturizer("tiny-random", "en", device="cpu", model=m, decode=False, fp16=True)
    try:
        r = h(x)
    except RuntimeError as err:  # some CPU builds have no fp16 conv kernels
        pytest.skip(f"no fp16 conv on this CPU build: {err}")
    assert np.isfinite(r.enc).all()


def test_whisper_dirs_refuse_mixing_decode_modes(tmp_path):
    man = make_split(tmp_path / "split", n=6)
    full, enc = tmp_path / "full", tmp_path / "enc"
    wf.extract_manifest(man, full, FakeWhisper(True), shard_size=3, progress=False)
    wf.extract_manifest(man, enc, FakeWhisper(False), shard_size=3, progress=False)
    with pytest.raises(RuntimeError, match="other settings"):
        wf.extract_manifest(man, full, FakeWhisper(False), shard_size=3, progress=False)
    with pytest.raises(RuntimeError, match="other settings"):
        wf.extract_manifest(man, enc, FakeWhisper(True), shard_size=3, progress=False)


def test_e4_refuses_encoder_only_features(setup, tmp_path):
    enc = tmp_path / "enc"
    wf.extract_manifest(setup["manifest"], enc, FakeWhisper(False), shard_size=10, progress=False)
    d = fm.load_fusion_inputs(["e2", "enc"], enc, setup["emb"])  # E3 is fine
    assert d["x"]["enc"].dtype == np.float32  # stored float16, used float32
    with pytest.raises(ValueError, match="no-decode"):
        fm.load_fusion_inputs(["e2", "enc", "dec"], enc, setup["emb"])


def test_misaligned_features_are_refused(setup, tmp_path):
    man2 = make_split(tmp_path / "other", n=12, seed=3)
    w2 = tmp_path / "w2"
    wf.extract_manifest(man2, w2, FakeWhisper(), shard_size=10, progress=False)
    with pytest.raises(ValueError, match="do not match"):
        fm.load_fusion_inputs(["e2", "enc"], w2, setup["emb"])


# ------------------------------------------------------------------ pieces of the fusion

def test_split_files_is_fixed_stratified_and_disjoint():
    lab = np.array([0] * 30 + [1] * 70)
    a_fit, a_val = fm.split_files(lab, 0.2, seed=0)
    b_fit, b_val = fm.split_files(lab, 0.2, seed=0)
    assert np.array_equal(a_val, b_val) and not set(a_fit) & set(a_val)
    assert len(a_fit) + len(a_val) == 100
    assert (lab[a_val] == 0).sum() == 6 and (lab[a_val] == 1).sum() == 14


def test_normaliser_uses_bona_fide_only_and_handles_constant_columns():
    x = {"dec": np.array([[1.0, 5.0], [3.0, 5.0], [100.0, 5.0]], np.float32)}
    y = np.array([0, 0, 1])
    n = fm.fit_normaliser(x, y)
    assert n["dec"]["mean"] == [2.0, 5.0] and n["dec"]["std"][1] == 1.0
    z = fm.apply_normaliser(x, n, ["dec"])
    assert np.isfinite(z).all() and z[0, 0] == -1.0 and z[1, 0] == 1.0


def test_select_windows_renumbers_files():
    d = {"x": {"e2": np.arange(10, dtype=np.float32)[:, None]}, "label": np.array([0] * 5 + [1] * 5),
         "file_idx": np.array([0, 0, 1, 2, 2, 3, 4, 4, 4, 5])}
    s = fm.select_windows(d, np.array([2, 4]))
    assert s["file_idx"].tolist() == [0, 0, 1, 1, 1]
    assert s["x"]["e2"][:, 0].tolist() == [3, 4, 6, 7, 8]


def test_fused_name():
    assert fm.fused_name("E3", "E2") == "E3"
    assert fm.fused_name("E3", "E2-frozen") == "E3-frozen"
    assert fm.fused_name("E4", "E2-phone") == "E4-phone"
    assert fm.fused_name("{acoustic}-mlp", "E2-frozen") == "E2-frozen-mlp"


# ------------------------------------------------------------------ scripts end to end

def _train(cfg, setup, out, epochs=4, resume=False, whisper=None):
    from scripts import train_fusion
    args = [f"configs/{cfg}", "--seed", "0", "--out", str(out), "--emb", str(setup["emb"]),
            "--whisper", str(whisper or setup["whisper"]), "--epochs", str(epochs)]
    return train_fusion.main(args + (["--resume"] if resume else []))


@pytest.mark.parametrize("cfg,name,blocks", [("e3_fusion.yaml", "E3-frozen", ["e2", "enc"]),
                                             ("e4_fusion.yaml", "E4-frozen", ["e2", "enc", "dec"]),
                                             ("fusion_control.yaml", "E2-frozen-mlp", ["e2"])])
def test_train_resume_and_score(setup, tmp_path, capsys, cfg, name, blocks):
    from scripts import score_fusion
    out = tmp_path / "ck"
    assert _train(cfg, setup, out) == 0
    assert f"experiment: {name}" in capsys.readouterr().out
    lines = (out / "metrics.jsonl").read_text().splitlines()
    assert [json.loads(x)["epoch"] for x in lines] == [0, 1, 2, 3]
    ck = torch.load(out / "best.pt", weights_only=False)
    f = ck["config"]["fusion"]
    assert ck["config"]["experiment"] == name and f["blocks"] == blocks
    assert f["acoustic"] == "E2-frozen" and f["fit_files"] + f["val_files"] == 36
    # resume: a finished run continues to more epochs without redoing the first ones
    assert _train(cfg, setup, out, epochs=5, resume=True) == 0
    lines = (out / "metrics.jsonl").read_text().splitlines()
    assert [json.loads(x)["epoch"] for x in lines][:4] == [0, 1, 2, 3]
    # score (the DEV split stands in for a test set here)
    csv = tmp_path / "res" / f"{name}_s0_itw_clean_abc.csv"
    assert score_fusion.main([str(out / "best.pt"), str(csv), "--emb", str(setup["emb"]),
                              "--whisper", str(setup["whisper"]),
                              "--manifest", str(setup["manifest"])]) == 0
    res = json.loads(csv.with_suffix(".json").read_text())
    assert res["experiment"] == name and res["n_files"] == 36 and 0 <= res["eer_file"] <= 1
    assert "acoustic_eer_file" in res
    df = pd.read_csv(csv)
    assert list(df.columns) == ["path", "file_idx", "label", "score"] and len(df) == 36


def test_existing_run_without_resume_is_refused(setup, tmp_path):
    out = tmp_path / "ck"
    _train("e3_fusion.yaml", setup, out, epochs=1)
    with pytest.raises(FileExistsError):
        _train("e3_fusion.yaml", setup, out, epochs=1)


def test_fusion_learns_an_easy_signal(setup, tmp_path):
    """Whisper-side features carry the (synthetic) cue; E3 must beat chance clearly on them."""
    from scripts import score_fusion
    out = tmp_path / "ck"
    _train("e3_fusion.yaml", setup, out, epochs=40)
    csv = tmp_path / "s.csv"
    score_fusion.main([str(out / "best.pt"), str(csv), "--emb", str(setup["emb"]),
                       "--whisper", str(setup["whisper"])])
    assert json.loads(csv.with_suffix(".json").read_text())["eer_file"] < 0.2


def test_score_refuses_embeddings_of_another_checkpoint(setup, tmp_path):
    from scripts import score_fusion
    out = tmp_path / "ck"
    _train("e3_fusion.yaml", setup, out, epochs=1)
    other = save_ckpt(tmp_path / "o" / "best.pt", experiment="E2-frozen", torch_seed=7)
    emb2 = tmp_path / "emb2"
    extract_embeddings(setup["manifest"], emb2, AcousticEmbedder(other, device="cpu"),
                       batch_size=8, shard_size=10, progress=False)
    with pytest.raises(ValueError, match="another acoustic checkpoint"):
        score_fusion.main([str(out / "best.pt"), str(tmp_path / "x.csv"), "--emb", str(emb2),
                           "--whisper", str(setup["whisper"])])


def test_extract_script_several_splits_one_load(setup, tmp_path):
    from scripts import extract_acoustic_embeddings as ex
    m2 = make_split(tmp_path / "eval", n=7, seed=9)
    a, b = tmp_path / "a", tmp_path / "b"
    assert ex.main([str(setup["ckpt"]), str(setup["manifest"]), str(a), str(m2), str(b),
                    "--batch-size", "4", "--shard-size", "10"]) == 0
    assert load_embeddings(a)["meta"]["n_files"] == 36 and load_embeddings(b)["meta"]["n_files"] == 7
    assert load_embeddings(a)["meta"]["ckpt_sha256"] == load_embeddings(setup["emb"])["meta"]["ckpt_sha256"]
    with pytest.raises(SystemExit):
        ex.main([str(setup["ckpt"]), str(setup["manifest"])])
