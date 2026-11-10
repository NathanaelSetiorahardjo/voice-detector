"""Build the --meta CSV (path, label, speaker_id) for scripts/preprocess.py from official metadata.

Label convention: 1 = spoof, 0 = bona fide. `path` is relative to the folder passed to
preprocess.py as IN_DIR, POSIX style.

ASVspoof 2019 LA (CM protocols, one per official split; never re-split):
    LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.{train.trn,dev.trl,eval.trl}.txt
    line: SPEAKER_ID UTTERANCE_ID - SYSTEM_ID KEY   e.g. "LA_0079 LA_T_1271820 - A01 spoof"
    audio: LA/ASVspoof2019_LA_{split}/flac/UTTERANCE_ID.flac
  The dev and eval flac folders also hold ASV enrolment utterances that are not in the CM
  protocol (dev 24,986 files vs 24,844 lines; eval 71,933 vs 71,237). Only protocol-listed
  files belong to the CM task, so extract/preprocess only those (see `asvspoof_members`).

In-the-Wild (test only, hard rule 1):
    release_in_the_wild/meta.csv with columns file,speaker,label; label is spoof | bona-fide
"""
from __future__ import annotations

import csv
from pathlib import Path

META_COLS = ("path", "label", "speaker_id")

ASVSPOOF_SPLITS = ("train", "dev", "eval")
ASVSPOOF_PROTOCOL = {
    "train": "ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt",
    "dev": "ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt",
    "eval": "ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt",
}
ASVSPOOF_AUDIO_DIR = {s: f"ASVspoof2019_LA_{s}/flac" for s in ASVSPOOF_SPLITS}
ASVSPOOF_KEYS = {"bonafide": 0, "spoof": 1}

ITW_KEYS = {"bona-fide": 0, "spoof": 1}


def parse_asvspoof_protocol(path: str | Path) -> list[dict]:
    """One CM protocol file -> rows with path (UTT.flac), label, speaker_id."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != 5 or fields[4] not in ASVSPOOF_KEYS:
                raise ValueError(f"{path}:{n}: unexpected protocol line {line.strip()!r}")
            speaker, utt, _, _system, key = fields
            rows.append({"path": f"{utt}.flac", "label": ASVSPOOF_KEYS[key], "speaker_id": speaker})
    _check_unique(rows, path)
    return rows


def asvspoof_meta(la_root: str | Path) -> dict[str, list[dict]]:
    """{split: rows} for the official train/dev/eval CM splits. la_root is the extracted LA/."""
    return {s: parse_asvspoof_protocol(Path(la_root) / ASVSPOOF_PROTOCOL[s])
            for s in ASVSPOOF_SPLITS}


def asvspoof_members(rows: list[dict], split: str, prefix: str = "LA/") -> list[str]:
    """Zip member names of the audio a split's rows refer to (e.g. to extract only CM files)."""
    return [f"{prefix}{ASVSPOOF_AUDIO_DIR[split]}/{r['path']}" for r in rows]


def itw_meta(meta_csv: str | Path) -> list[dict]:
    """In-the-Wild meta.csv -> rows with path (file), label, speaker_id (speaker name)."""
    rows = []
    with open(meta_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["file", "speaker", "label"]:
            raise ValueError(f"{meta_csv}: expected columns file,speaker,label, "
                             f"got {reader.fieldnames}")
        for n, r in enumerate(reader, 2):
            if r["label"] not in ITW_KEYS:
                raise ValueError(f"{meta_csv}:{n}: unknown label {r['label']!r}")
            rows.append({"path": r["file"], "label": ITW_KEYS[r["label"]],
                         "speaker_id": r["speaker"]})
    _check_unique(rows, meta_csv)
    return rows


def write_meta(rows: list[dict], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(META_COLS))
        w.writeheader()
        w.writerows(rows)


def _check_unique(rows: list[dict], source) -> None:
    seen = set()
    for r in rows:
        if r["path"] in seen:
            raise ValueError(f"{source}: duplicate entry {r['path']}")
        seen.add(r["path"])
