"""Split Common Voice ID BY SPEAKER into calib / test meta CSVs (hard rule 3), once.

Reads Common Voice's validated.tsv, builds rows with vdetect.data.meta.commonvoice_meta
(path = clips/<file>, label 0, speaker_id = cv_<client_id[:16]>) and splits them with
split_by_speaker (sha256 of salt + speaker id, so a speaker's split never depends on row order
or on newer releases). Writes OUT/calib_meta.csv, OUT/test_meta.csv (path,label,speaker_id, the
--meta format of scripts/preprocess.py) and OUT/split_summary.json (fractions, salt, counts,
sha256 of the input).

The calib fraction has no default on purpose: it is a team decision (docs/DECISIONS.md, Open).
Existing outputs are never overwritten: splits are defined once (hard rule 2).

Usage:
  python scripts/split_cv_id.py .../cv-corpus-27.0-2026-09-11/id/validated.tsv \
      --calib 0.5 --out .../manifests/cv_id
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

from vdetect.data.meta import commonvoice_meta, split_by_speaker, write_meta

SPLITS = ("calib", "test")
DEFAULT_SALT = "vdetect-2026"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sentences_by_clip(tsv: Path) -> dict[str, str]:
    with open(tsv, newline="", encoding="utf-8") as f:
        return {f"clips/{r['path']}": " ".join(r["sentence"].split())
                for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)}


def split(tsv: Path, calib: float, salt: str = DEFAULT_SALT) -> tuple[dict, dict]:
    """-> ({split: rows}, summary). Raises ValueError for a fraction outside (0, 1)."""
    if not 0 < calib < 1:
        raise ValueError(f"--calib must be between 0 and 1, got {calib}")
    rows = commonvoice_meta(tsv)
    parts = split_by_speaker(rows, {"calib": calib, "test": 1 - calib}, salt=salt)
    text = sentences_by_clip(tsv)
    summary = {
        "source": tsv.name, "source_sha256": file_sha256(tsv), "salt": salt,
        "fractions": {"calib": calib, "test": round(1 - calib, 10)},
        "splits": {name: {"clips": len(rs),
                          "speakers": len({r["speaker_id"] for r in rs}),
                          "unique_sentences": len({text[r["path"]] for r in rs})}
                   for name, rs in parts.items()},
    }
    spk = {name: {r["speaker_id"] for r in rs} for name, rs in parts.items()}
    if spk["calib"] & spk["test"]:
        raise AssertionError("a speaker landed in both splits")
    return parts, summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("validated_tsv", type=Path)
    ap.add_argument("--calib", type=float, required=True, help="fraction of speakers in calib")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--salt", default=DEFAULT_SALT)
    args = ap.parse_args(argv)

    outs = [args.out / f"{s}_meta.csv" for s in SPLITS] + [args.out / "split_summary.json"]
    existing = [str(p) for p in outs if p.exists()]
    if existing:
        ap.error(f"refusing to overwrite an existing split: {existing}")
    parts, summary = split(args.validated_tsv, args.calib, args.salt)
    for s in SPLITS:
        write_meta(parts[s], args.out / f"{s}_meta.csv")
    (args.out / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for s, c in summary["splits"].items():
        print(f"{s}: {c['clips']} clips, {c['speakers']} speakers, "
              f"{c['unique_sentences']} unique sentences")
    return 0


if __name__ == "__main__":
    sys.exit(main())
