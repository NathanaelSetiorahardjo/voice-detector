"""Score a split with a trained fusion checkpoint: per-file scores CSV + EER (JSON next to it).

  python scripts/score_fusion.py CKPT/E3/seed0/best.pt results/E3_s0_itw_clean_COMMIT.csv \
      --emb FEAT/acoustic-emb/E2/seed0/itw/test --whisper FEAT/whisper-small/itw/test \
      [--manifest DATA/itw/test/manifest.csv]

The embeddings must come from the same acoustic checkpoint the fusion was trained with (checked by
hash), and the Whisper features from the same Whisper model. Normalisation statistics come from the
checkpoint (fitted on LA DEV bona fide windows), never from the scored set (hard rule 1).
Score = mean window logit per file, higher = spoof. The JSON also gives the acoustic model's own
file EER on the same windows (mean of its logits), for a like-for-like comparison.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from vdetect.eval.metrics import compute_eer
from vdetect.fusion.mlp import FeatureEvalSet, apply_normaliser, build_fusion, load_fusion_inputs
from vdetect.train import file_scores, gpu_type, score_windows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("out_csv", type=Path)
    ap.add_argument("--emb", type=Path)
    ap.add_argument("--whisper", type=Path)
    ap.add_argument("--manifest", type=Path, help="adds the file paths to the CSV (checked)")
    ap.add_argument("--batch-size", type=int, default=1024)
    args = ap.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model, fcfg = build_fusion(ck)
    blocks = fcfg["blocks"]
    data = load_fusion_inputs(blocks, args.whisper, args.emb)
    if "e2" in blocks:
        got = data["meta"]["e2"].get("ckpt_sha256")
        if got != fcfg["acoustic_ckpt_sha256"]:
            raise ValueError(f"{args.emb} was made with another acoustic checkpoint than this "
                             f"fusion was trained on ({got} vs {fcfg['acoustic_ckpt_sha256']})")
    if {"enc", "dec"} & set(blocks) and data["meta"]["whisper"]["model"] != fcfg["whisper"]:
        raise ValueError(f"Whisper {data['meta']['whisper']['model']} features, fusion trained "
                         f"on Whisper {fcfg['whisper']}")
    x = apply_normaliser(data["x"], fcfg["norm"], blocks)
    ds = FeatureEvalSet(x, data["label"], data["file_idx"])
    ws, wl, fi = score_windows(model.to(device), ds, args.batch_size, 0, device, amp="none")
    fs, fl = file_scores(ws, wl, fi)
    df = pd.DataFrame({"file_idx": np.arange(len(fs)), "label": fl, "score": fs})
    if args.manifest:
        man = pd.read_csv(args.manifest)
        if len(man) != len(df) or not np.array_equal(man["label"].to_numpy(), fl):
            raise ValueError(f"{args.manifest} does not match the features (files or labels)")
        df.insert(0, "path", man["path"])
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    cfg = ck["config"]
    res = {"ckpt": str(args.ckpt), "experiment": cfg.get("experiment"), "seed": cfg.get("seed"),
           "acoustic": fcfg.get("acoustic"), "blocks": blocks, "gpu": gpu_type(),
           "n_files": int(len(df)), "n_windows": int(len(ws)), "best_epoch": ck.get("epoch")}
    if len(set(fl)) == 2:
        res["eer_file"] = compute_eer(fs, fl)[0]
        if "e2" in data["meta"]:
            from vdetect.fusion.embeddings import load_embeddings
            lg = load_embeddings(args.emb)["logit"]
            afs, _ = file_scores(lg, wl, fi)
            res["acoustic_eer_file"] = compute_eer(afs, fl)[0]
    print(json.dumps(res))
    args.out_csv.with_suffix(".json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
