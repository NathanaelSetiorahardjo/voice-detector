"""Preprocess a folder of audio into a folder of 16 kHz mono, VAD-trimmed, -23 LUFS WAVs.

Writes OUT_DIR/manifest.csv (path, label, dataset, speaker_id, duration_s) and, when files are
dropped (no speech, too short), OUT_DIR/skipped.csv. Output keeps the input's folder layout.

Labels: 1 = spoof, 0 = bona fide. Give either
  --label 0|1            one label for every file, or
  --meta FILE.csv        columns path,label[,speaker_id]; path relative to IN_DIR, POSIX style.
Every input file must get a label; the run stops before processing if one is missing.

--phone writes the phone copy instead (8 kHz Opus narrowband round trip, see docs/DECISIONS.md).
Run it into a separate OUT_DIR. Needs ffmpeg with libopus on PATH or in env var VDETECT_FFMPEG.

Usage:
  python scripts/preprocess.py $VDETECT_DATA/raw/team_id $VDETECT_DATA/proc/team_id \
      --dataset team_id --meta team_id_meta.csv
  python scripts/preprocess.py ... $VDETECT_DATA/proc/team_id_phone --dataset team_id --phone ...
"""
from __future__ import annotations

import argparse
import csv
import functools
import sys
from pathlib import Path

import yaml

from vdetect.preprocess import (FileMeta, iter_audio, process_folder, require_libopus,
                                silero_speech)

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "base.yaml"


def read_meta(path: Path) -> dict[str, FileMeta]:
    with open(path, newline="", encoding="utf-8") as f:
        meta = {}
        for row in csv.DictReader(f):
            label = int(row["label"])
            if label not in (0, 1):
                raise ValueError(f"{path}: label must be 0 or 1, got {label} for {row['path']}")
            meta[row["path"]] = FileMeta(label, (row.get("speaker_id") or "").strip())
        return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("in_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--dataset", required=True, help="value for the manifest's dataset column")
    lab = ap.add_mutually_exclusive_group(required=True)
    lab.add_argument("--label", type=int, choices=(0, 1))
    lab.add_argument("--meta", type=Path)
    ap.add_argument("--phone", action="store_true", help="write the Opus narrowband phone copy")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--workers", default="auto",
                    help='parallel processes: "auto" = all CPU cores (default), 0 = one process')
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))["preprocess"]
    detector = functools.partial(silero_speech, threshold=cfg["vad_threshold"],
                                 speech_pad_ms=cfg["vad_speech_pad_ms"])

    files = [p.relative_to(args.in_dir).as_posix() for p in iter_audio(args.in_dir)]
    if not files:
        print(f"no audio files under {args.in_dir}", file=sys.stderr)
        return 1
    if args.meta:
        meta = read_meta(args.meta)
        missing = [f for f in files if f not in meta]
        if missing:
            print(f"{len(missing)} files have no row in {args.meta}, e.g. {missing[:3]}",
                  file=sys.stderr)
            return 1
        get_meta = meta.__getitem__
    else:
        get_meta = lambda _rel: FileMeta(args.label)  # noqa: E731

    ffmpeg = None
    if args.phone:
        try:
            ffmpeg = require_libopus()
        except RuntimeError as e:
            print(e, file=sys.stderr)
            return 1

    rows, skipped = process_folder(args.in_dir, args.out_dir, args.dataset, get_meta, detector,
                                   phone=args.phone, target_lufs=cfg["target_lufs"], ffmpeg=ffmpeg,
                                   workers=args.workers)
    print(f"wrote {len(rows)} files to {args.out_dir} (manifest.csv); skipped {len(skipped)}"
          + (" (see skipped.csv)" if skipped else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
