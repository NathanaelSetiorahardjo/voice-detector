"""EDA of every processed set: class balance, durations, duration shortcut, attack systems, speakers,
files dropped by preprocessing, content-free audio stats and raw-audio stats (see vdetect.eda).

  python scripts/eda.py --processed DRIVE/processed [GAVINN/processed ...] --raw DRIVE/raw \
      --shortcut-cache DRIVE/features/shortcut --out DRIVE/results/eda [--sample 300 --seed 0]

CPU only. Reads manifests, skipped.csv and the small metadata members of the raw zips; decodes audio
only for a fixed random sample (--sample per set and class; 0 = metadata only). Every
<root>/<dataset>/<split>/manifest.csv under each --processed root is included.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from vdetect.eda import run
from vdetect.preprocess import resolve_workers


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--processed", nargs="+", type=Path, required=True,
                    help="folders holding <dataset>/<split>/manifest.csv (first one wins on duplicates)")
    ap.add_argument("--raw", type=Path, help="folder with LA.zip / release_in_the_wild.zip (optional)")
    ap.add_argument("--shortcut-cache", type=Path, help="scripts/shortcut_check.py --cache folder (optional)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sample", type=int, default=300, help="files decoded per set and class (0 = none)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", default="auto")
    args = ap.parse_args(argv)
    roots = [p for p in args.processed if p.is_dir()]
    for p in set(args.processed) - set(roots):
        print(f"not found, skipped: {p}")
    run(roots, args.out, raw_dir=args.raw, shortcut_cache=args.shortcut_cache, sample=args.sample,
        seed=args.seed, workers=resolve_workers(args.workers), log=lambda m: print(m, flush=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
