"""Score a split with a trained checkpoint: per-file scores CSV + EER (clean or phone channel).

  python scripts/score.py CKPT/best.pt $VDETECT_DATA/itw/test/manifest.csv results/E1a_s0_itw.csv
  python scripts/score.py CKPT/best.pt .../itw/test/manifest.csv results/E1a_s0_itw_amr.csv --phone amr_nb

--phone applies one FIXED test channel (vdetect.data.channel.test_channels) to every file before
windowing, i.e. the phone copy of the test set. Score = mean window logit, higher = spoof.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from vdetect.data.channel import apply_channel, available_codecs, test_channels
from vdetect.data.dataset import EvalWindows
from vdetect.train import build_model, file_scores, gpu_type, score_windows
from vdetect.eval.metrics import compute_eer


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("out_csv", type=Path)
    ap.add_argument("--phone", choices=[c.codec for c in test_channels()])
    ap.add_argument("--batch-size", type=int, help="default: the config's eval batch size, else 64")
    ap.add_argument("--num-workers", default="auto", help='"auto" (CPUs - 1, max 10) or a number')
    args = ap.parse_args(argv)
    if args.phone and args.phone not in available_codecs():
        print(f"this ffmpeg cannot encode {args.phone} (have {available_codecs()}); "
              "set VDETECT_FFMPEG to a build that can", flush=True)
        return 1
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = build_model(cfg["model"], for_checkpoint=True).to(device)
    model.load_state_dict(ck["model"])
    transform = None
    if args.phone:
        ch = next(c for c in test_channels() if c.codec == args.phone)
        transform = lambda a: apply_channel(a, ch)  # noqa: E731
    ds = EvalWindows(args.manifest, window_sec=cfg["window_sec"], hop_sec=cfg["hop_sec"],
                     transform=transform)
    t = cfg.get("train", {})
    bs = args.batch_size or t.get("eval_batch_size") or 64
    ws, wl, fi = score_windows(model, ds, bs, args.num_workers, device, amp=t.get("amp", "fp16"))
    fs, fl = file_scores(ws, wl, fi)
    df = ds.df.assign(score=fs)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    res = {"ckpt": str(args.ckpt), "manifest": str(args.manifest), "phone": args.phone,
           "seed": cfg.get("seed"), "experiment": cfg.get("experiment"), "gpu": gpu_type(),
           "n_files": len(df)}
    if len(set(fl)) == 2:
        res["eer_file"] = compute_eer(fs, fl)[0]
    print(json.dumps(res))
    args.out_csv.with_suffix(".json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
