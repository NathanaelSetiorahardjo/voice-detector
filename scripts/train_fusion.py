"""Train the E3 / E4 fusion MLP (or the acoustic-only control) on precomputed frozen features.

  python scripts/train_fusion.py configs/e3_fusion.yaml --seed 0 \
      --emb FEAT/acoustic-emb/E2/seed0/asvspoof2019_la/dev \
      --whisper FEAT/whisper-small/asvspoof2019_la/dev \
      --out CKPT/E3/seed0 [--resume]

--emb: embeddings of the frozen acoustic model (scripts/extract_acoustic_embeddings.py) for the
LA DEV split; --whisper: Whisper features (scripts/extract_whisper_features.py) for the same split.
The fusion is fitted on LA DEV (see vdetect.fusion.mlp for why), with a fixed 80/20 file split for
early stopping. The experiment name follows the acoustic model (E3 on E2-frozen = "E3-frozen") and
is printed as `experiment: NAME`. Checkpoints every epoch, `--resume` continues (vdetect.train.fit).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from vdetect.fusion.mlp import (FeatureEvalSet, FeatureTrainSet, FusionMLP, apply_normaliser,
                                file_labels, fit_normaliser, fused_name, load_fusion_inputs,
                                select_windows, split_files)
from vdetect.train import fit, gpu_type

BASE = Path(__file__).resolve().parents[1] / "configs" / "base.yaml"


def load_config(path: Path) -> dict:
    base = yaml.safe_load(BASE.read_text(encoding="utf-8"))
    return {**base, **yaml.safe_load(Path(path).read_text(encoding="utf-8"))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True, help="checkpoint folder (put it on Drive)")
    ap.add_argument("--emb", type=Path, help="acoustic embeddings of the fit split (LA dev)")
    ap.add_argument("--whisper", type=Path, help="Whisper features of the fit split (LA dev)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--epochs", type=int, help="override (smoke tests)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    f, t = cfg["fusion"], cfg["train"]
    blocks = list(f["blocks"])
    data = load_fusion_inputs(blocks, args.whisper, args.emb)
    emb_meta = data["meta"].get("e2")
    acoustic = (emb_meta or {}).get("experiment") or "none"
    name = fused_name(cfg["experiment"], acoustic)
    if emb_meta and emb_meta.get("seed") is not None and emb_meta["seed"] != args.seed:
        print(f"NOTE: acoustic model seed {emb_meta['seed']} != fusion seed {args.seed}")

    fl = file_labels(data)
    fit_files, val_files = split_files(fl, f.get("val_frac", 0.2), seed=f.get("split_seed", 0))
    fit_d, val_d = select_windows(data, fit_files), select_windows(data, val_files)
    norm = fit_normaliser(fit_d["x"], fit_d["label"])
    x_fit = apply_normaliser(fit_d["x"], norm, blocks)
    x_val = apply_normaliser(val_d["x"], norm, blocks)
    dims = {b: int(a.shape[1]) for b, a in data["x"].items()}
    print(f"experiment: {name}")
    print(f"{name} seed {args.seed} on {gpu_type()}: blocks {dims}, fit {len(fit_files)} files / "
          f"{len(x_fit)} windows, val {len(val_files)} files / {len(x_val)} windows")
    fusion = {"blocks": blocks, "dims": dims, "in_dim": int(x_fit.shape[1]), "norm": norm,
              "acoustic": acoustic,
              "acoustic_ckpt_sha256": (emb_meta or {}).get("ckpt_sha256"),
              "acoustic_seed": (emb_meta or {}).get("seed"),
              "whisper": (data["meta"].get("whisper") or {}).get("model"),
              "fit_manifest_sha256": next(iter(data["meta"].values()))["manifest_sha256"],
              "fit_files": int(len(fit_files)), "val_files": int(len(val_files)),
              "val_frac": f.get("val_frac", 0.2), "split_seed": f.get("split_seed", 0)}
    config = {**cfg, "experiment": name, "seed": args.seed, "fusion": {**f, **fusion}}
    model = FusionMLP(fusion["in_dim"], **cfg.get("mlp", {}))
    state = fit(model, FeatureTrainSet(x_fit, fit_d["label"]),
                FeatureEvalSet(x_val, val_d["label"], val_d["file_idx"]), args.out,
                epochs=args.epochs or t["epochs"], batch_size=t["batch_size"], lr=t["lr"],
                weight_decay=t["weight_decay"], patience=t["patience"], num_workers=0,
                class_weight=t.get("class_weight", "balanced"), seed=args.seed,
                resume=args.resume, config=config, optimizer=t.get("optimizer", "adamw"),
                scheduler=t.get("scheduler", "cosine"), amp=t.get("amp", "none"),
                eval_batch_size=t.get("eval_batch_size"))
    print(json.dumps({"experiment": name, "seed": args.seed, "best_val_eer": state["best_eer"],
                      "best_epoch": state["best_epoch"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
