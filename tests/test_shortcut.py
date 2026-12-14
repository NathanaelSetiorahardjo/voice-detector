import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from vdetect.eval.shortcut import FEATURES, SR, shortcut_features

ROOT = Path(__file__).resolve().parents[1]


def tone(sec, f=200.0, amp=0.3):
    t = np.arange(int(sec * SR)) / SR
    return (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)


def test_features_basic():
    a = np.concatenate([tone(1.0), np.zeros(SR // 2, np.float32), tone(1.0)])
    f = shortcut_features(a)
    assert set(f) == set(FEATURES)
    assert abs(f["duration_s"] - 2.5) < 1e-6
    assert abs(f["pause_frac"] - 0.2) < 0.02       # 0.5 s of 2.5 s is silent
    assert f["edge_quiet_s"] < 0.05                # speech-like at both ends
    assert f["hf_ratio"] < 0.01 and 150 < f["rolloff95_hz"] < 400


def test_edge_quiet_and_bandwidth():
    a = np.concatenate([np.zeros(SR // 4, np.float32), tone(1.0, f=6000.0)])
    f = shortcut_features(a)
    assert abs(f["edge_quiet_s"] - 0.25) < 0.03
    assert f["hf_ratio"] > 0.9


def test_short_and_silent_inputs_do_not_crash():
    for a in (np.zeros(100, np.float32), tone(0.01), np.zeros(SR, np.float32)):
        f = shortcut_features(a)
        assert all(np.isfinite(v) for v in f.values())


def _split(d: Path, n: int, seed: int, flip: bool = False):
    """Spoof files are longer (or shorter when flip): the duration cue reverses."""
    d.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        lab = i % 2
        longer = lab ^ flip
        a = tone(1.0 + (1.5 if longer else 0.0) + rng.uniform(0, 0.3), f=rng.uniform(150, 300))
        sf.write(str(d / f"{i}.wav"), a, SR)
        rows.append({"path": f"{i}.wav", "label": lab, "duration_s": len(a) / SR})  # as real manifests
    pd.DataFrame(rows).to_csv(d / "manifest.csv", index=False)
    return d / "manifest.csv"


def test_script_detects_flipped_cue(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import shortcut_check
    tr = _split(tmp_path / "train", 20, 0)
    same = _split(tmp_path / "same", 12, 1)
    flip = _split(tmp_path / "flip", 12, 2, flip=True)
    scores = tmp_path / "model.csv"
    pd.DataFrame({"path": [f"{i}.wav" for i in range(12)],
                  "score": [float(i % 2) for i in range(12)]}).to_csv(scores, index=False)
    out = tmp_path / "res.json"
    rc = shortcut_check.main(["--train", f"tr={tr}", "--eval", f"same={same}", f"flip={flip}",
                              "--cache", str(tmp_path / "cache"), "--workers", "1",
                              "--scores", f"m={scores}", "--out", str(out)])
    assert rc == 0
    r = json.loads(out.read_text())
    assert r["sets"]["same"]["eer_single"]["duration_s"] < 0.1
    assert r["sets"]["flip"]["eer_single"]["duration_s"] > 0.9
    assert (tmp_path / "cache" / "flip.csv").exists()
    assert "m" in r["model_score_correlation"]
    # second run uses the cache
    assert shortcut_check.main(["--train", f"tr={tr}", "--eval", f"same={same}",
                                "--cache", str(tmp_path / "cache"), "--workers", "1",
                                "--out", str(out)]) == 0
