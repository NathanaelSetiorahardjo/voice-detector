import json

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

torch = pytest.importorskip("torch")

from vdetect.data.channel import PhoneAugment  # noqa: E402
from vdetect.data.dataset import EvalWindows, TrainCrops  # noqa: E402
from vdetect.models.logspec_cnn import LogSpecLCNN  # noqa: E402
from vdetect.train import evaluate, file_scores, fit, resolve_num_workers  # noqa: E402

SR = 16000


def make_split(d, n=12, seed=0):
    """Toy task: bona fide = low tone + noise, spoof = high tone + noise. Durations vary."""
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        lab = i % 2
        sec = [2.5, 4.0, 7.0][i % 3]
        t = np.arange(int(sec * SR)) / SR
        x = 0.2 * np.sin(2 * np.pi * (300 if lab == 0 else 3000) * t) + 0.02 * rng.standard_normal(len(t))
        sf.write(d / f"u{i}.wav", x.astype(np.float32), SR)
        rows.append({"path": f"u{i}.wav", "label": lab, "dataset": "toy", "speaker_id": f"s{i % 3}",
                     "duration_s": sec})
    pd.DataFrame(rows).to_csv(d / "manifest.csv", index=False)
    return d / "manifest.csv"


def test_train_crops_deterministic_per_epoch(tmp_path):
    ds = TrainCrops(make_split(tmp_path), seed=1)
    a, la = ds[2]
    b, _ = ds[2]
    assert a.shape == (4 * SR,) and torch.equal(a, b)
    ds.set_epoch(1)
    c, _ = ds[2]
    assert not torch.equal(a, c)          # 7 s file: new crop next epoch
    assert la == 0


def test_train_crops_phone_augment_reproducible(tmp_path):
    man = make_split(tmp_path)
    x1, _ = TrainCrops(man, augment=PhoneAugment(p=1.0, codecs=("mulaw",)), seed=3)[1]
    x2, _ = TrainCrops(man, augment=PhoneAugment(p=1.0, codecs=("mulaw",)), seed=3)[1]
    assert torch.equal(x1, x2)


def test_eval_windows_cover_every_file(tmp_path):
    ds = EvalWindows(make_split(tmp_path))
    files = {f for _, _, f in (ds[i] for i in range(len(ds)))}
    assert files == set(range(12))
    # 2.5 s -> 1 window, 4 s -> 1, 7 s -> 3 (0-4, 2-6, padded 4-8)
    assert len(ds) == 4 * (1 + 1 + 3)


def test_file_scores_mean():
    s, y = file_scores(np.array([1.0, 3.0, 5.0]), np.array([1, 1, 0]), np.array([0, 0, 1]))
    assert list(s) == [2.0, 5.0] and list(y) == [1, 0]


def test_lcnn_forward_shape():
    m = LogSpecLCNN(width=4)
    assert m(torch.randn(3, 4 * SR)).shape == (3,)


def test_fit_learns_toy_task_and_resumes(tmp_path):
    man = make_split(tmp_path / "train", n=16)
    dev = make_split(tmp_path / "dev", n=8, seed=1)
    out = tmp_path / "ckpt"
    kw = dict(batch_size=8, lr=3e-3, patience=10, num_workers=0, seed=0, device="cpu",
              log=lambda *_: None)
    state = fit(LogSpecLCNN(width=4), TrainCrops(man), EvalWindows(dev), out, epochs=2, **kw)
    assert state["epoch"] == 2 and (out / "last.pt").exists() and (out / "best.pt").exists()
    with pytest.raises(FileExistsError):
        fit(LogSpecLCNN(width=4), TrainCrops(man), EvalWindows(dev), out, epochs=4, **kw)
    state = fit(LogSpecLCNN(width=4), TrainCrops(man), EvalWindows(dev), out, epochs=6,
                resume=True, **kw)
    lines = [json.loads(l) for l in (out / "metrics.jsonl").read_text().splitlines()]
    assert [l["epoch"] for l in lines] == list(range(6))     # resumed at 2, no epoch repeated
    assert "gpu" in lines[0] and lines[0]["seed"] == 0
    best = torch.load(out / "best.pt", weights_only=False)
    m = LogSpecLCNN(width=4)
    m.load_state_dict(best["model"])
    # best.pt really is the best dev epoch, and re-scoring it reproduces the logged EER
    assert best["dev"]["eer_file"] == min(l["dev_eer_file"] for l in lines)
    assert evaluate(m, EvalWindows(dev))["eer_file"] == pytest.approx(best["dev"]["eer_file"])


def test_resume_loads_checkpoint_on_cpu_and_finished_run_is_a_no_op(tmp_path, monkeypatch):
    """Colab bug: torch.load(map_location="cuda") moved the saved RNG state to the GPU and
    torch.set_rng_state() then refused it, so every GPU resume crashed. The checkpoint must be
    loaded on the CPU (load_state_dict moves weights/optimizer state to the model's device)."""
    man = make_split(tmp_path / "train", n=8)
    dev = make_split(tmp_path / "dev", n=6, seed=1)
    out = tmp_path / "ckpt"
    kw = dict(batch_size=8, lr=3e-3, patience=10, num_workers=0, seed=0, device="cpu",
              log=lambda *_: None)
    fit(LogSpecLCNN(width=4), TrainCrops(man), EvalWindows(dev), out, epochs=2, **kw)
    assert not list(out.glob("*.tmp"))  # atomic saves leave no temp files behind
    seen = []
    real_load = torch.load

    def spy(*a, **k):
        seen.append(k.get("map_location"))
        return real_load(*a, **k)

    monkeypatch.setattr(torch, "load", spy)
    logs = []
    state = fit(LogSpecLCNN(width=4), TrainCrops(man), EvalWindows(dev), out, epochs=2,
                resume=True, **{**kw, "log": logs.append})
    assert seen == ["cpu"]
    assert state["epoch"] == 2 and "already finished" in logs[0]
    lines = (out / "metrics.jsonl").read_text().splitlines()
    assert len(lines) == 2  # a finished run re-run by "Run all" trains nothing more


def test_resolve_num_workers():
    assert resolve_num_workers(0) == 0 and resolve_num_workers("3") == 3
    n = resolve_num_workers("auto")
    assert 0 <= n <= 10 and resolve_num_workers(None) == n


def test_lcnn_learns_separable_task():
    torch.manual_seed(0)
    t = torch.arange(4 * SR) / SR
    x = torch.stack([0.2 * torch.sin(2 * torch.pi * f * t) for f in [300, 3000] * 8])
    x = x + 0.02 * torch.randn_like(x)
    y = torch.tensor([0.0, 1.0] * 8)
    m = LogSpecLCNN(width=4, dropout=0.0)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    for _ in range(40):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(m(x), y)
        loss.backward()
        opt.step()
    m.eval()
    with torch.no_grad():
        s = m(x)
    assert s[y == 1].min() > s[y == 0].max()


def test_probe_on_synthetic_features(tmp_path):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "probe", Path(__file__).resolve().parents[1] / "scripts" / "probe_whisper.py")
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    rng = np.random.default_rng(0)

    def feats(n):
        y = rng.integers(0, 2, n)
        enc = rng.standard_normal((n, 8)) + y[:, None] * 1.5
        return {"enc": enc.astype(np.float16), "dec": rng.standard_normal((n, 6)),
                "label": y, "file_idx": np.arange(n)}

    res = probe.probe(feats(400), {"dev": feats(200)}, "enc")
    assert res["dev"]["eer_file"] < 0.2
    res = probe.probe(feats(400), {"dev": feats(200)}, "dec")   # dec is pure noise here
    assert res["dev"]["eer_file"] > 0.3
