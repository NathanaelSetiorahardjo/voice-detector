"""Quick E3/E4 probe: logistic regression on precomputed Whisper features. Minutes on a CPU.

  python scripts/probe_whisper.py --train FEAT/asvspoof2019_la/train \
      --eval dev=FEAT/asvspoof2019_la/dev itw=FEAT/itw/test --features enc dec both \
      --out results/probe_whisper-small.json

Answers "is there signal in frozen Whisper features at all?" before any fusion training.
The scaler and classifier are fit on --train only (hard rule 1). Window scores = decision
function (higher = spoof); file score = mean window score. Class weights are balanced.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from vdetect.asr.whisper_features import load_features
from vdetect.eval.metrics import compute_eer


def select(f: dict, which: str) -> np.ndarray:
    enc, dec = f["enc"].astype(np.float32), f["dec"].astype(np.float32)
    return {"enc": enc, "dec": dec, "both": np.hstack([enc, dec])}[which]


def file_level(scores, labels, file_idx):
    n = int(file_idx.max()) + 1
    s = np.bincount(file_idx, weights=scores, minlength=n) / np.maximum(np.bincount(file_idx, minlength=n), 1)
    y = np.zeros(n, dtype=int)
    y[file_idx] = labels
    return s, y


def probe(train: dict, evals: dict[str, dict], which: str, C: float = 1.0) -> dict:
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000,
                                                             class_weight="balanced"))
    clf.fit(select(train, which), train["label"])
    out = {}
    for name, f in evals.items():
        s = clf.decision_function(select(f, which))
        fs, fy = file_level(s, f["label"].astype(int), f["file_idx"])
        out[name] = {"eer_file": compute_eer(fs, fy)[0], "eer_window": compute_eer(s, f["label"])[0],
                     "n_files": int(len(fs))}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--eval", nargs="+", required=True, help="name=feature_dir")
    ap.add_argument("--features", nargs="+", default=["enc", "dec", "both"],
                    choices=["enc", "dec", "both"])
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    train = load_features(args.train)
    evals = {}
    for item in args.eval:
        name, path = item.split("=", 1)
        evals[name] = load_features(path)
        if evals[name]["meta"]["model"] != train["meta"]["model"]:
            raise ValueError(f"{name}: Whisper model differs from --train")
    res = {"train": str(args.train), "whisper": train["meta"]["model"], "C": args.C,
           "results": {w: probe(train, evals, w, args.C) for w in args.features}}
    for w, r in res["results"].items():
        print(w, "  ".join(f"{k}: EER {100 * v['eer_file']:.2f}%" for k, v in r.items()))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
