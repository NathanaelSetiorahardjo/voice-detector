"""Precompute per-window embeddings of a trained, frozen acoustic model (E2 / E2-phone / E2-frozen).

  python scripts/extract_acoustic_embeddings.py CKPT/E2/seed0/best.pt \
      /content/data/itw/test/manifest.csv FEAT/acoustic-emb/E2/seed0/itw/test \
      [MANIFEST2 OUT_DIR2 ...]

Several MANIFEST OUT_DIR pairs share one checkpoint load (XLS-R is 1.2 GB).

Windows match the Whisper features (same window/hop, file and window numbering, shard size), so
the E3/E4 fusion can join them row by row. Resumable: finished shards are skipped, a different
checkpoint or manifest in the same OUT_DIR is refused. Needs a GPU for real data (XLS-R 300M).
--amp: autocast on CUDA (weights stay fp32); default = the checkpoint config's train.amp.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from vdetect.fusion.embeddings import AcousticEmbedder, extract_embeddings


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("pairs", nargs="+", type=Path, metavar="MANIFEST OUT_DIR")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--shard-size", type=int, default=500, help="files per shard (= Whisper's)")
    ap.add_argument("--amp", help="fp16 | bf16 | auto | none; default: the checkpoint's train.amp")
    args = ap.parse_args(argv)
    if len(args.pairs) % 2:
        ap.error("give MANIFEST OUT_DIR pairs")
    pairs = list(zip(args.pairs[::2], args.pairs[1::2]))
    emb = AcousticEmbedder(args.ckpt, amp=args.amp)
    cfg = emb.config
    print(f"{cfg.get('experiment')} seed {cfg.get('seed')} (best epoch {emb.best_epoch}) on "
          f"{emb.device}, amp={emb.amp}, embedding dim {emb.dim}")
    for manifest, out_dir in pairs:
        t0 = time.time()
        paths = extract_embeddings(manifest, out_dir, emb, None,
                                   cfg.get("window_sec", 4.0), cfg.get("hop_sec", 2.0),
                                   args.batch_size, args.shard_size)
        print(f"{len(paths)} shards in {out_dir} ({(time.time() - t0) / 60:.1f} min this run)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
