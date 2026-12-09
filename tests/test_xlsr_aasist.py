"""E2 model (XLS-R + AASIST) on a tiny RANDOM front-end: shapes, mixed precision on CPU, training,
checkpoints and scoring. The real 300M model is only exercised by scripts/bench_acoustic_latency.py
and on Colab (no weights download in tests)."""
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from vdetect.data.dataset import EvalWindows, TrainCrops  # noqa: E402
from vdetect.data.rawboost import RawBoost  # noqa: E402
from vdetect.models.aasist import AASISTBackend, XLSRAASIST  # noqa: E402
from vdetect.train import amp_dtype, build_model, evaluate, fit  # noqa: E402

from test_baselines import make_split  # noqa: E402

SR = 16000
TINY = dict(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
            conv_dim=[32] * 7, do_stable_layer_norm=True, feat_extract_norm="layer", conv_bias=True)
REPO = Path(__file__).resolve().parents[1]


def tiny(**kw):
    torch.manual_seed(0)
    return XLSRAASIST(ssl_config=TINY, **kw)


@pytest.mark.parametrize("sec", [1.0, 4.0, 6.0])
def test_forward_any_window_length(sec):
    m = tiny().eval()
    assert m(torch.randn(2, int(sec * SR))).shape == (2,)


def test_backend_shapes_for_real_xlsr_width():
    """4 s through XLS-R 300M = 199 frames x 1024; AASIST sees 42 spectral and 66 temporal nodes."""
    b = AASISTBackend(1024).eval()
    assert b.pos_S.shape == (1, 42, 64)
    assert b(torch.randn(2, 199, 1024)).shape == (2,)


def test_input_normalisation_makes_score_gain_invariant():
    m = tiny().eval()
    x = torch.randn(2, 2 * SR) * 0.1
    with torch.no_grad():
        assert torch.allclose(m(x), m(x * 7.0), atol=1e-4)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_autocast_on_cpu_keeps_fp32_weights_and_matches_fp32(dtype):
    """The Whisper GPU crash (model.half() + LayerNorm) was invisible to the CPU dry run. This runs
    the same autocast path the GPU uses, on CPU, in both half types."""
    m = tiny().eval()
    x = torch.randn(3, 4 * SR) * 0.1
    with torch.no_grad():
        ref = m(x)
        with torch.autocast("cpu", dtype=dtype):
            out = m(x)
    assert all(p.dtype == torch.float32 for p in m.parameters())
    assert torch.isfinite(out).all()
    assert torch.allclose(out.float(), ref, atol=0.15, rtol=0.1)


def test_autocast_training_step_on_cpu():
    m = tiny().train()
    opt = torch.optim.Adam(m.parameters(), lr=1e-4)
    x, y = torch.randn(4, 2 * SR) * 0.1, torch.tensor([0.0, 1.0, 0.0, 1.0])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(m(x).float(), y)
    loss.backward()
    assert torch.isfinite(loss)
    assert m.ssl.encoder.layers[0].attention.q_proj.weight.grad is not None  # end-to-end fine-tune
    assert m.backend.out_layer.weight.grad is not None
    opt.step()


def test_freeze_feature_encoder():
    m = tiny(freeze_feature_encoder=True)
    assert not any(p.requires_grad for p in m.ssl.feature_extractor.parameters())
    assert all(p.requires_grad for p in m.backend.parameters())


def test_amp_dtype():
    assert amp_dtype("auto", "cpu") is None and amp_dtype("fp16", "cpu") is None
    assert amp_dtype("none", "cuda") is None
    assert amp_dtype("fp16", "cuda") == torch.float16 and amp_dtype("bf16", "cuda") == torch.bfloat16


def test_build_model_for_checkpoint_skips_pretrained_download(monkeypatch):
    import transformers
    monkeypatch.setattr(transformers.Wav2Vec2Model, "from_pretrained",
                        classmethod(lambda *a, **k: pytest.fail("downloaded weights")))
    m = build_model({"name": "xlsr_aasist", "ssl_config": TINY}, for_checkpoint=True)
    assert isinstance(m, XLSRAASIST)


def test_fit_slim_finished_resume_and_extend(tmp_path):
    man = make_split(tmp_path / "train", n=8)
    dev = make_split(tmp_path / "dev", n=6, seed=1)
    out = tmp_path / "ckpt"
    kw = dict(batch_size=4, lr=1e-4, patience=10, num_workers=0, seed=0, device="cpu",
              optimizer="adam", scheduler="constant", amp="auto", log=lambda *_: None)
    # 1 epoch, killed (not slim) -> resume to 2 with slim: the mid-run resume path
    fit(tiny(), TrainCrops(man, augment=RawBoost(5)), EvalWindows(dev), out, epochs=1, **kw)
    assert "model" in torch.load(out / "last.pt", weights_only=False)
    logs = []
    fit(tiny(), TrainCrops(man, augment=RawBoost(5)), EvalWindows(dev), out, epochs=2,
        resume=True, slim_finished=True, **{**kw, "log": logs.append})
    assert logs[0].startswith("resumed from") and "already finished" not in logs[0]
    last = torch.load(out / "last.pt", weights_only=False)
    assert last["finished"] and "model" not in last and "opt" not in last
    lines = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
    assert [x["epoch"] for x in lines] == [0, 1]
    # Run all again: a no-op
    logs = []
    st = fit(tiny(), TrainCrops(man), EvalWindows(dev), out, epochs=2, resume=True,
             slim_finished=True, **{**kw, "log": logs.append})
    assert st["epoch"] == 2 and "already finished" in logs[0]
    # extending a slimmed run must fail loudly, not silently restart from random weights
    with pytest.raises(ValueError, match="cannot be extended"):
        fit(tiny(), TrainCrops(man), EvalWindows(dev), out, epochs=3, resume=True,
            slim_finished=True, **kw)
    # best.pt reloads into a model built for a checkpoint and reproduces the logged dev EER
    best = torch.load(out / "best.pt", weights_only=False)
    m = XLSRAASIST(ssl_config=TINY)
    m.load_state_dict(best["model"])
    assert evaluate(m, EvalWindows(dev))["eer_file"] == pytest.approx(best["dev"]["eer_file"])


def _run_script(name, argv):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.main(argv)


def test_train_and_score_scripts_with_e2_config(tmp_path):
    """configs/e2_xlsr_aasist.yaml end to end through scripts/train.py and scripts/score.py,
    only the front-end swapped for the tiny random one."""
    cfg = yaml.safe_load((REPO / "configs" / "e2_xlsr_aasist.yaml").read_text())
    assert cfg["model"]["name"] == "xlsr_aasist" and cfg["augment"]["rawboost_algo"] == 5
    cfg["model"]["ssl_config"] = TINY
    cfg["train"].update(batch_size=4, eval_batch_size=8, num_workers=0)
    p = tmp_path / "e2_tiny.yaml"
    p.write_text(yaml.safe_dump(cfg))
    root = tmp_path / "data"
    make_split(root / "asvspoof2019_la" / "train", n=8)
    make_split(root / "asvspoof2019_la" / "dev", n=6, seed=1)
    test = make_split(root / "itw" / "test", n=6, seed=2)
    out = tmp_path / "ckpt"
    assert _run_script("train", [str(p), "--seed", "0", "--out", str(out), "--data-root", str(root),
                                 "--epochs", "1"]) == 0
    assert torch.load(out / "last.pt", weights_only=False)["finished"]  # slim_finished from config
    csv = tmp_path / "res" / "E2_itw.csv"
    assert _run_script("score", [str(out / "best.pt"), str(test), str(csv), "--num-workers", "0"]) == 0
    res = json.loads(csv.with_suffix(".json").read_text())
    assert res["experiment"] == "E2" and res["n_files"] == 6 and 0 <= res["eer_file"] <= 1
    assert np.isfinite(__import__("pandas").read_csv(csv)["score"]).all()
