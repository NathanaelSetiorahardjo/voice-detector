"""Generator manifest for our own fakes (E6 Indonesian set): one row per generated WAV.

Columns (docs/DATA_PLAN.md, E6):
    file            path of the WAV relative to the generator's output folder, POSIX style
    text            the sentence the clip reads (text-matched to the real Common Voice clip)
    generator       e.g. "omnivoice" (TTS) or "knn-vc" (VC)
    voice           the voice name from the generator's config, e.g. "omnivoice_f1"
    label           always 1 (spoof); 0 = bona fide is never valid here
    source_clip_id  the real Common Voice clip whose sentence this reads (file stem, no .mp3)

Used by scripts/gen_tts.py and scripts/gen_vc.py. Audio is never committed; this CSV may be.
"""
from __future__ import annotations

import csv
import os
from pathlib import Path

FAKE_COLS = ("file", "text", "generator", "voice", "label", "source_clip_id")


def check_fake_rows(rows: list[dict], source="rows") -> None:
    """Raise ValueError unless every row is a valid, unique generator manifest row."""
    seen = set()
    for n, r in enumerate(rows, 1):
        missing = [c for c in FAKE_COLS if c not in r]
        if missing:
            raise ValueError(f"{source}: row {n} misses columns {missing}")
        if str(r["label"]).strip() != "1":
            raise ValueError(f"{source}: row {n} label must be 1 (spoof), got {r['label']!r}")
        for c in ("file", "text", "generator", "voice", "source_clip_id"):
            if not str(r[c]).strip():
                raise ValueError(f"{source}: row {n} has an empty {c}")
        f = str(r["file"])
        if "\\" in f or f.startswith("/") or ".." in Path(f).parts:
            raise ValueError(f"{source}: row {n} file must be a relative POSIX path, got {f!r}")
        if f in seen:
            raise ValueError(f"{source}: duplicate file {f}")
        seen.add(f)


def write_fake_manifest(rows: list[dict], path: str | Path) -> None:
    """Validate, then write atomically (tmp file + rename) so a crash never leaves half a CSV."""
    check_fake_rows(rows, path)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(FAKE_COLS), extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def read_fake_manifest(path: str | Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != FAKE_COLS:
            raise ValueError(f"{path}: expected columns {','.join(FAKE_COLS)}, "
                             f"got {reader.fieldnames}")
        rows = list(reader)
    check_fake_rows(rows, path)
    for r in rows:
        r["label"] = int(r["label"])
    return rows
