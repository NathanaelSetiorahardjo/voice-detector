"""Train an acoustic model from a config; checkpoints every epoch, resumable.

  python scripts/train.py configs/e1_logspec_cnn.yaml --seed 0 \
      --out /content/drive/MyDrive/voice-detector-data/checkpoints/E1a/seed0 [--resume]

Data paths in the config are relative to VDETECT_DATA (colab_setup.ipynb sets it to /content/data
and extracts the splits listed in SPLITS there). Picks the best epoch by DEV file-level EER.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml

from vdetect.data.channel import PhoneAugment
from vdetect.data.dataset import EvalWindows, TrainCrops
from vdetect.data.rawboost import Chain, RawBoost
from vdetect.train import build_model, fit, gpu_type

OPTIONAL_TRAIN_KEYS = ("optimizer", "scheduler", "amp", "eval_batch_size", "slim_finished")
BASE = Path(__file__).resolve().parents[1] / "configs" / "base.yaml"


def load_config(path: Path) -> dict:
    base = yaml.safe_load(BASE.read_text(encoding="utf-8"))
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return {**base, **cfg}


def dev_subset(manifest: Path, n: int, out_dir: Path) -> Path:
    """Stratified random subset of the DEV manifest (same files for every seed and every resume:
    fixed sampling seed 0). DEV only, so hard rule 1 holds. Written next to the checkpoints."""
    import pandas as pd
    df = pd.read_csv(manifest)
    if len(df) <= n:
        return manifest
    frac = n / len(df)
    keep = [g.sample(n=max(1, round(len(g) * frac)), random_state=0).index
            for _, g in df.groupby("label")]
    sub = df.loc[sorted(i for idx in keep for i in idx)]
    out = Path(out_dir) / "dev_subset.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out, index=False)
    print(f"DEV subset: {len(sub)} of {len(df)} files ({int(sub['label'].eq(0).sum())} bona fide)")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True, help="checkpoint folder (put it on Drive)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--data-root", default=os.environ.get("VDETECT_DATA"))
    ap.add_argument("--epochs", type=int, help="override (smoke tests)")
    args = ap.parse_args(argv)
    if not args.data_root:
        print("set VDETECT_DATA or pass --data-root", file=sys.stderr)
        return 1
    cfg = load_config(args.config)
    root, d, t = Path(args.data_root), cfg["data"], cfg["train"]
    a = cfg.get("augment", {})
    rawboost = phone = None
    if a.get("rawboost_algo"):  # RawBoost first (it models the recording), then the phone line
        rawboost = RawBoost(algo=int(a["rawboost_algo"]), seed=args.seed)
        print("RawBoost algo", rawboost.algo)
    if a.get("phone_p", 0) > 0:
        phone = PhoneAugment(p=a["phone_p"], seed=args.seed)
        print("phone augmentation codecs:", phone.codecs)
    aug = Chain(rawboost, phone) if rawboost and phone else (rawboost or phone)
    train_ds = TrainCrops(root / d["train"] / "manifest.csv", window_sec=cfg["window_sec"],
                          augment=aug, seed=args.seed)
    dev_manifest = root / d["dev"] / "manifest.csv"
    if d.get("dev_max_files"):  # fixed stratified DEV subset for per-epoch early stopping (T4 speed)
        dev_manifest = dev_subset(dev_manifest, int(d["dev_max_files"]), args.out)
    dev_ds = EvalWindows(dev_manifest, audio_root=root / d["dev"], window_sec=cfg["window_sec"],
                         hop_sec=cfg["hop_sec"])
    print(f"{cfg['experiment']} seed {args.seed} on {gpu_type()}: train {len(train_ds)} files, "
          f"dev {len(dev_ds.df)} files / {len(dev_ds)} windows")
    state = fit(build_model(cfg["model"]), train_ds, dev_ds, args.out,
                epochs=args.epochs or t["epochs"], batch_size=t["batch_size"], lr=t["lr"],
                weight_decay=t["weight_decay"], patience=t["patience"],
                num_workers=t["num_workers"], class_weight=t["class_weight"], seed=args.seed,
                resume=args.resume, config={**cfg, "seed": args.seed},
                **{k: t[k] for k in OPTIONAL_TRAIN_KEYS if k in t})
    print(f"done: best dev EER {100 * state['best_eer']:.2f}% at epoch {state['best_epoch']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
