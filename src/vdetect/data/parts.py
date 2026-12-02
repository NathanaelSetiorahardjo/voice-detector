"""Preprocess a big split in parts that are saved as they finish, so a dead Colab session resumes
mid-split instead of starting the split over.

Layout written to `dst` (a Drive folder, DRIVE_ROOT/processed/<dataset>/<split>/):
  audio_000.zip, audio_001.zip, ...   preprocessed WAVs of part k (paths relative to the split)
  parts.json                           the file list's hash and part size (while in progress)
  part_000.csv, ...                    rows of part k; written AFTER its zip, so it marks k as done
  manifest.csv (+ skipped.csv)         written LAST from all parts: marks the split as done
Part CSVs and parts.json are removed once manifest.csv exists. Readers extract every
`audio*.zip` in the split folder (older splits have a single audio.zip).

Parts are fixed by the sorted file list and `part_size`, so a re-run redoes only unfinished parts;
a different file list or part size refuses to mix with existing parts.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import time
import zipfile
from pathlib import Path
from typing import Callable

from vdetect.preprocess import (MANIFEST_COLS, TARGET_LUFS, FileMeta, iter_audio, process_files,
                                silero_speech)

PART_COLS = MANIFEST_COLS + ("skip_reason",)


def _files_hash(rels: list[str]) -> str:
    return hashlib.sha256("\n".join(rels).encode("utf-8")).hexdigest()


def _write_csv_atomic(path: Path, cols, rows) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cols))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def _copy_atomic(src: Path, dst: Path) -> None:
    tmp = dst.with_name(dst.name + ".part")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def preprocess_split_in_parts(in_dir: str | Path, dst: str | Path, dataset: str,
                              meta: dict[str, FileMeta], work_dir: str | Path, *,
                              part_size: int = 2000, workers="auto", detector=silero_speech,
                              target_lufs: float = TARGET_LUFS,
                              before_upload: Callable[[int], None] | None = None,
                              log=print) -> tuple[int, int]:
    """Preprocess every audio file under in_dir (each must have a `meta` row) into parts on `dst`.

    work_dir: local scratch (one part at a time). before_upload(n_bytes) is called before each
    zip is copied to dst (e.g. to check Drive space; raise to stop). Returns (kept, skipped).
    """
    in_dir, dst, work_dir = Path(in_dir), Path(dst), Path(work_dir)
    rels = [p.relative_to(in_dir).as_posix() for p in iter_audio(in_dir)]
    if not rels:
        raise FileNotFoundError(f"no audio files under {in_dir}")
    missing = [r for r in rels if r not in meta]
    if missing:
        raise ValueError(f"{len(missing)} files have no meta row, e.g. {missing[:3]}")
    dst.mkdir(parents=True, exist_ok=True)
    if (dst / "manifest.csv").exists():
        log(f"{dst}: already done")
        return _count(dst)

    info = {"n_files": len(rels), "part_size": part_size, "files_sha256": _files_hash(rels)}
    info_path = dst / "parts.json"
    if info_path.exists():
        old = json.loads(info_path.read_text(encoding="utf-8"))
        if old != info:
            raise RuntimeError(f"{dst} holds parts made from another file list or part size "
                               f"({old} vs {info}). Delete its audio_*.zip, part_*.csv and "
                               "parts.json, then re-run.")
    else:
        info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")

    n_parts = (len(rels) + part_size - 1) // part_size
    for k in range(n_parts):
        marker = dst / f"part_{k:03d}.csv"
        if marker.exists():
            log(f"{dataset}: part {k + 1}/{n_parts} already saved")
            continue
        t0 = time.time()
        part = rels[k * part_size:(k + 1) * part_size]
        out = work_dir / f"part_{k:03d}"
        if out.exists():
            shutil.rmtree(out)  # leftovers from a dead session
        rows, skipped = process_files(in_dir, part, out, dataset, meta.__getitem__, detector,
                                      target_lufs=target_lufs, workers=workers)
        archive = work_dir / f"audio_{k:03d}.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as z:  # WAV barely compresses
            for r in rows:
                z.write(out / r["path"], r["path"])
        if before_upload is not None:
            before_upload(archive.stat().st_size)
        _copy_atomic(archive, dst / archive.name)
        part_rows = [{**r, "skip_reason": ""} for r in rows]
        for s in skipped:
            m = meta[s["path"]]
            part_rows.append({"path": s["path"], "label": m.label, "dataset": dataset,
                              "speaker_id": m.speaker_id, "duration_s": "",
                              "skip_reason": s["reason"]})
        _write_csv_atomic(marker, PART_COLS, part_rows)  # after the zip: marks part k done
        archive.unlink()
        shutil.rmtree(out)
        log(f"{dataset}: part {k + 1}/{n_parts} saved ({len(part)} files, "
            f"{(time.time() - t0) / 60:.1f} min)")

    return _finish(dst, n_parts)


def _finish(dst: Path, n_parts: int) -> tuple[int, int]:
    """Merge part CSVs into skipped.csv and (last) manifest.csv, then remove the part bookkeeping."""
    keep, skip = [], []
    for k in range(n_parts):
        with open(dst / f"part_{k:03d}.csv", newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["skip_reason"]:
                    skip.append({"path": r["path"], "reason": r["skip_reason"]})
                else:
                    keep.append({c: r[c] for c in MANIFEST_COLS})
    if skip:
        _write_csv_atomic(dst / "skipped.csv", ("path", "reason"), skip)
    _write_csv_atomic(dst / "manifest.csv", MANIFEST_COLS, keep)  # last: marks the split done
    for k in range(n_parts):
        (dst / f"part_{k:03d}.csv").unlink(missing_ok=True)
    (dst / "parts.json").unlink(missing_ok=True)
    return len(keep), len(skip)


def _count(dst: Path) -> tuple[int, int]:
    def n(p):
        if not p.exists():
            return 0
        with open(p, newline="", encoding="utf-8") as f:
            return sum(1 for _ in csv.DictReader(f))
    return n(dst / "manifest.csv"), n(dst / "skipped.csv")


def extract_split(src: str | Path, dest: str | Path, scratch: str | Path) -> int:
    """Extract every audio*.zip of a processed split (copied to local scratch first: reading a zip
    off the Drive mount is slow) into dest. Returns the number of zips."""
    src, dest, scratch = Path(src), Path(dest), Path(scratch)
    zips = sorted(src.glob("audio*.zip"))
    if not zips:
        raise FileNotFoundError(f"{src}: no audio*.zip")
    dest.mkdir(parents=True, exist_ok=True)
    for zp in zips:
        tmp = scratch / f"_extract_{zp.name}"
        shutil.copyfile(zp, tmp)
        with zipfile.ZipFile(tmp) as z:
            z.extractall(dest)
        tmp.unlink()
    return len(zips)
