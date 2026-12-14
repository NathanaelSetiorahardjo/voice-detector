"""Shortcut check: how far do content-free features (vdetect.eval.shortcut) get, and do they flip on ITW?

  python scripts/shortcut_check.py --train la_train=$D/asvspoof2019_la/train/manifest.csv \
      --eval la_dev=$D/asvspoof2019_la/dev/manifest.csv la_eval=$D/asvspoof2019_la/eval/manifest.csv \
             itw=$D/itw/test/manifest.csv \
      --cache DRIVE/features/shortcut --scores E1a=results/E1a_s0_itw_clean_x.csv --out results/shortcut.json

CPU only. Per-file features are cached as <cache>/<name>.csv, so a re-run only redoes the report.
Reports, for every eval set, the file-level EER of
  - each single feature (its direction fixed on the TRAIN set, never on the eval set),
  - a logistic regression on all features, trained on the train set only.
With --scores NAME=CSV (a score.py output on one of the eval sets) it also reports the Spearman
correlation between that model's scores and each feature, to see which cue a model follows.
EER above 0.5 means the cue points the other way on that set than on ASVspoof train.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from vdetect.data.dataset import read_manifest
from vdetect.eval.metrics import compute_eer
from vdetect.eval.shortcut import FEATURES, shortcut_features
from vdetect.preprocess import resolve_workers


def _one(path: str) -> dict:
    audio, sr = sf.read(path, dtype="float32", always_2d=False)
    return shortcut_features(audio, sr)


def features_for(name: str, manifest: Path, cache: Path | None, workers: int) -> pd.DataFrame:
    """manifest rows + FEATURES columns; cached as <cache>/<name>.csv."""
    out = cache / f"{name}.csv" if cache else None
    if out is not None and out.exists():
        df = pd.read_csv(out)
        print(f"{name}: cached features ({len(df)} files)", flush=True)
        return df
    df = read_manifest(manifest)
    paths = [str(manifest.parent / p) for p in df["path"]]
    print(f"{name}: computing features for {len(paths)} files on {workers} CPU(s) ...", flush=True)
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            rows = list(ex.map(_one, paths, chunksize=64))
    else:
        rows = [_one(p) for p in paths]
    df = df.drop(columns=[c for c in FEATURES if c in df.columns])  # manifest has duration_s too
    df = pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        df.to_csv(tmp, index=False)
        tmp.replace(out)  # atomic: a dead session never leaves a half CSV that looks finished
    return df


def _pairs(items: list[str], flag: str) -> dict[str, Path]:
    out = {}
    for it in items:
        if "=" not in it:
            raise SystemExit(f"{flag} expects NAME=PATH, got {it!r}")
        k, v = it.split("=", 1)
        out[k] = Path(v)
    return out


def report(train: pd.DataFrame, evals: dict[str, pd.DataFrame]) -> dict:
    y = train["label"].to_numpy()
    # direction of each single feature, fixed on train: +1 if larger = more spoof-like
    sign = {f: (1.0 if roc_auc_score(y, train[f]) >= 0.5 else -1.0) for f in FEATURES}
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
    clf.fit(train[list(FEATURES)].to_numpy(), y)
    res = {"train_n": int(len(train)), "direction_on_train": sign, "sets": {}}
    for name, df in {"train": train, **evals}.items():
        yl = df["label"].to_numpy()
        if len(set(yl)) < 2:
            continue
        single = {f: compute_eer(sign[f] * df[f].to_numpy(), yl)[0] for f in FEATURES}
        lr = compute_eer(clf.decision_function(df[list(FEATURES)].to_numpy()), yl)[0]
        res["sets"][name] = {"n_files": int(len(df)), "eer_all_features_lr": lr, "eer_single": single}
    return res


def _rho(a, b) -> float | None:
    """Spearman rho; None when either side is constant (undefined)."""
    if a.nunique() < 2 or b.nunique() < 2:
        return None
    return float(spearmanr(a, b).statistic)


def correlate(scores: dict[str, Path], evals: dict[str, pd.DataFrame]) -> dict:
    out = {}
    for model, csv in scores.items():
        s = pd.read_csv(csv)[["path", "score"]]
        best = max(evals, key=lambda n: s["path"].isin(evals[n]["path"]).mean())
        m = evals[best].merge(s, on="path")
        out[model] = {"set": best, "n_files": int(len(m)),
                      "spearman": {f: _rho(m["score"], m[f]) for f in FEATURES}}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--train", required=True, help="NAME=manifest.csv (ASVspoof train)")
    ap.add_argument("--eval", nargs="+", required=True, help="NAME=manifest.csv ...")
    ap.add_argument("--cache", type=Path, help="folder for per-split feature CSVs (resumable)")
    ap.add_argument("--scores", nargs="*", default=[], help="MODEL=score.py CSV ...")
    ap.add_argument("--workers", default="auto")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    workers = resolve_workers(args.workers)
    (tn, tm), = _pairs([args.train], "--train").items()
    train = features_for(tn, tm, args.cache, workers)
    evals = {n: features_for(n, m, args.cache, workers) for n, m in _pairs(args.eval, "--eval").items()}
    res = report(train, evals)
    res["train"] = tn
    if args.scores:
        res["model_score_correlation"] = correlate(_pairs(args.scores, "--scores"), evals)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    for name, r in res["sets"].items():
        top = sorted(r["eer_single"].items(), key=lambda kv: abs(kv[1] - 0.5), reverse=True)[:3]
        print(f"{name}: all-feature LR EER {100 * r['eer_all_features_lr']:.1f}%; strongest single: "
              + ", ".join(f"{f} {100 * e:.1f}%" for f, e in top), flush=True)
    for model, c in res.get("model_score_correlation", {}).items():
        top = sorted(((f, v) for f, v in c["spearman"].items() if v is not None),
                     key=lambda kv: abs(kv[1]), reverse=True)[:3]
        print(f"{model} scores on {c['set']}: " + ", ".join(f"{f} rho={v:+.2f}" for f, v in top))
    return 0


if __name__ == "__main__":
    sys.exit(main())
