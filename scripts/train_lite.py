"""Train the last-resort "lite" detector on a laptop CPU (no GPU, no Colab): vdetect.lite.

  py -3.10 scripts/train_lite.py --train D:/vd-data/la_train/audio.zip --train-manifest D:/vd-data/la_train/manifest.csv
         --dev D:/vd-data/la_dev/audio.zip --dev-manifest D:/vd-data/la_dev/manifest.csv
         [--max-files 0] [--dev-max-files 3000] [--out checkpoints/lite/lite.npz]

--train / --dev: the preprocessed split from Drive (processed/asvspoof2019_la/<split>/), either the
audio.zip itself (read in place, nothing is extracted) or a folder it was extracted to. The
manifest is the split's manifest.csv (default: next to the zip / inside the folder).

Files: all of the split by default (LA train: 25,380 files, ~1:9 bona fide:spoof, handled by class
weights / oversampling); --max-files N takes a fixed random subset of N files, half bona fide where
possible (quick runs). Every 4 s window of each file (make_windows, as in the app) is one example.
Two classifiers are fitted, logistic regression and a 1-hidden-layer MLP; the one with the lower
file-level EER on DEV is saved (DEV only: test sets never choose anything, CLAUDE.md rule 1).
Without --dev, 20% of the training files are held out instead (and the EER says so).
--test / --test-manifest (optional, e.g. In-the-Wild): reported only, after the choice is made.

Writes the model (.npz, numpy only) and a .json report next to it. Feature extraction runs at
~75 files/s on 3 workers (cloud CPU), so all of LA train + 3,000 DEV files take ~5-10 min.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import zipfile
from datetime import datetime, timezone
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from vdetect.data.windowing import make_windows
from vdetect.eval.metrics import compute_eer
from vdetect.lite import LiteModel, features

_ZIP = None
_ROOT = None


def _init(source: str):
    global _ZIP, _ROOT
    p = Path(source)
    if p.suffix == ".zip":
        _ZIP = zipfile.ZipFile(p)
    _ROOT = p


def _read(rel: str) -> np.ndarray:
    import soundfile as sf
    if _ZIP is not None:
        data = _ZIP.read(rel)
        audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
    else:
        audio, sr = sf.read(str(_ROOT / rel), dtype="float32", always_2d=False)
    if sr != 16000 or audio.ndim != 1:
        raise ValueError(f"{rel}: expected preprocessed 16 kHz mono, got {sr} Hz {audio.shape}")
    return audio


def _file_features(rel: str) -> np.ndarray:
    audio = _read(rel)
    return np.stack([features(w) for w in make_windows(audio, 16000, 4.0, 2.0)])


def resolve_members(source: Path, paths: list[str]) -> list[str]:
    """Manifest paths -> names inside the zip (they may sit under a folder prefix)."""
    if source.suffix != ".zip":
        return paths
    with zipfile.ZipFile(source) as z:
        names = set(z.namelist())
    if all(p in names for p in paths):
        return paths
    by_tail = {}
    for n in names:
        by_tail.setdefault(n.replace("\\", "/").split("/", 1)[-1], n)
    out = []
    for p in paths:
        m = p if p in names else by_tail.get(p) or next((n for n in names if n.endswith("/" + p)), None)
        if m is None:
            raise FileNotFoundError(f"{p} (from the manifest) is not in {source}")
        out.append(m)
    return out


def load_split(source: Path, manifest: Path | None, max_files: int | None, seed: int, workers: int,
               name: str):
    manifest = manifest or (source.parent / "manifest.csv" if source.suffix == ".zip"
                            else source / "manifest.csv")
    df = pd.read_csv(manifest)
    if max_files and len(df) > max_files:
        rng = np.random.default_rng(seed)
        parts = []
        for lab in (0, 1):
            idx = np.flatnonzero(df["label"].to_numpy() == lab)
            take = min(len(idx), max_files // 2)
            parts.append(rng.choice(idx, take, replace=False))
        short = max_files - sum(len(p) for p in parts)  # fewer bona fide than half: fill with spoof
        if short > 0:
            rest = np.setdiff1d(np.arange(len(df)), np.concatenate(parts))
            parts.append(rng.choice(rest, min(short, len(rest)), replace=False))
        df = df.iloc[np.sort(np.concatenate(parts))].reset_index(drop=True)
    members = resolve_members(source, df["path"].tolist())
    t0 = time.time()
    feats = []
    with Pool(workers, initializer=_init, initargs=(str(source),)) as pool:
        for i, f in enumerate(pool.imap(_file_features, members, chunksize=16)):
            feats.append(f)
            if (i + 1) % 500 == 0 or i + 1 == len(members):
                print(f"  {name}: {i + 1}/{len(members)} files, {time.time() - t0:.0f} s", flush=True)
    x = np.concatenate(feats)
    fidx = np.concatenate([np.full(len(f), i) for i, f in enumerate(feats)])
    labels = df["label"].to_numpy()
    return x, labels[fidx], fidx, labels


def file_eer(window_logits, fidx, file_labels) -> float:
    s = np.bincount(fidx, weights=window_logits, minlength=len(file_labels))
    s /= np.maximum(np.bincount(fidx, minlength=len(file_labels)), 1)
    return float(compute_eer(s, file_labels)[0])


def to_lite(clf, mean, std, meta) -> LiteModel:
    from sklearn.linear_model import LogisticRegression
    if isinstance(clf, LogisticRegression):
        return LiteModel(mean, std, [clf.coef_.T.copy()], [clf.intercept_.copy()], meta)
    return LiteModel(mean, std, [w.copy() for w in clf.coefs_],
                     [b.copy() for b in clf.intercepts_], meta)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--train-manifest", type=Path)
    ap.add_argument("--dev", type=Path)
    ap.add_argument("--dev-manifest", type=Path)
    ap.add_argument("--test", type=Path, help="optional, reported only (e.g. In-the-Wild)")
    ap.add_argument("--test-manifest", type=Path)
    ap.add_argument("--max-files", type=int, default=0, help="0 = all files")
    ap.add_argument("--dev-max-files", type=int, default=3000)
    ap.add_argument("--test-max-files", type=int, default=3000)
    ap.add_argument("--out", type=Path, default=Path("checkpoints/lite/lite.npz"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args(argv)
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier

    t_start = time.time()
    print(f"features: train ({args.train})", flush=True)
    x, y, fidx, flab = load_split(args.train, args.train_manifest, args.max_files, args.seed,
                                  args.workers, "train")
    if args.dev:
        print(f"features: dev ({args.dev})", flush=True)
        xd, yd, fd, fld = load_split(args.dev, args.dev_manifest, args.dev_max_files, args.seed,
                                     args.workers, "dev")
        dev_name = "LA dev"
    else:  # hold out 20% of the training FILES (never windows of one file on both sides)
        rng = np.random.default_rng(args.seed)
        val = np.zeros(len(flab), bool)
        val[rng.choice(len(flab), len(flab) // 5, replace=False)] = True
        vw = val[fidx]
        remap = np.cumsum(val) - 1
        xd, yd, fd, fld = x[vw], y[vw], remap[fidx[vw]], flab[val]
        keep = ~val
        remap_t = np.cumsum(keep) - 1
        x, y, fidx, flab = x[~vw], y[~vw], remap_t[fidx[~vw]], flab[keep]
        dev_name = "held-out 20% of LA train"
    mean, std = x.mean(0), x.std(0)
    std = np.where(std < 1e-6, 1.0, std)
    z, zd = (x - mean) / std, (xd - mean) / std

    cands = {}
    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning)  # sklearn >= 1.10 renames C to alpha
    for C in (0.1, 1.0):
        lr = LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
        lr.fit(z, y)
        cands[f"logreg C={C}"] = lr
    # MLP: sklearn's has no class weights, so oversample the smaller class to balance
    rng = np.random.default_rng(args.seed)
    small = int(np.argmin(np.bincount(y, minlength=2)))
    extra = rng.choice(np.flatnonzero(y == small), abs(int((y == 1).sum() - (y == 0).sum())))
    zb, yb = np.vstack([z, z[extra]]), np.concatenate([y, y[extra]])
    mlp = MLPClassifier(hidden_layer_sizes=(128,), alpha=1e-3, max_iter=200, early_stopping=True,
                        validation_fraction=0.1, n_iter_no_change=10, random_state=args.seed)
    mlp.fit(zb, yb)
    cands["mlp 128"] = mlp

    report = {}
    for name, clf in cands.items():
        m = to_lite(clf, mean, std, {})
        lg = m.logits_from_features(xd)
        report[name] = {"dev_eer_file": file_eer(lg, fd, fld),
                        "dev_eer_window": float(compute_eer(lg, yd)[0])}
        print(f"  {name}: dev EER file {report[name]['dev_eer_file']:.4f}, "
              f"window {report[name]['dev_eer_window']:.4f}", flush=True)
    best = min(report, key=lambda k: report[k]["dev_eer_file"])
    meta = {"classifier": best, "dev": dev_name, **report[best], "candidates": report,
            "n_train_files": int(len(flab)), "n_train_windows": int(len(y)),
            "n_dev_files": int(len(fld)), "max_files": args.max_files, "seed": args.seed,
            "train_source": args.train.name, "trained_at": datetime.now(timezone.utc).isoformat(
                timespec="seconds"), "train_minutes": round((time.time() - t_start) / 60, 1),
            "python": sys.version.split()[0]}
    model = to_lite(cands[best], mean, std, meta)

    if args.test:
        print(f"features: test ({args.test}), reported only", flush=True)
        xt, yt, ft, flt = load_split(args.test, args.test_manifest, args.test_max_files,
                                     args.seed, args.workers, "test")
        lg = model.logits_from_features(xt)
        meta["test"] = {"source": args.test.name, "n_files": int(len(flt)),
                        "eer_file": file_eer(lg, ft, flt) if len(set(flt)) == 2 else None}
        print(f"  test EER file: {meta['test']['eer_file']}", flush=True)
        model.meta = meta

    model.save(args.out)
    LiteModel.load(args.out)  # round-trip check
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({"saved": str(args.out), "classifier": best,
                      "dev_eer_file": meta["dev_eer_file"], "dev": dev_name,
                      "minutes": meta["train_minutes"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
