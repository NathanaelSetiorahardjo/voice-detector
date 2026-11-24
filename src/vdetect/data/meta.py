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

Open bona fide corpora (docs/DATA_PLAN.md; all rows label 0):
    LibriSpeech   <subset>/<spk>/<chapter>/<spk>-<chapter>-<utt>.flac      (CC BY 4.0)
    VCTK 0.92     wav48_silence_trimmed/<spk>/<spk>_<utt>_mic1.flac          (CC BY 4.0)
    Common Voice  <lang>/validated.tsv + clips/*.mp3                         (CC0)
                  split BY SPEAKER into calib / test (hard rule 3), never cloned
    Podcasts      sources.csv: file,show,episode_url,speaker,licence_note   (test only, never cloned)
Speaker ids are prefixed with the corpus (ls_, vctk_, cv_) so they never collide across corpora.
"""
from __future__ import annotations

import csv
import hashlib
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


def librispeech_meta(subset_dir: str | Path) -> list[dict]:
    """LibriSpeech subset folder (e.g. LibriSpeech/test-clean) -> bona fide rows."""
    root = Path(subset_dir)
    rows = [{"path": p.relative_to(root).as_posix(), "label": 0,
             "speaker_id": f"ls_{p.name.split('-')[0]}"}
            for p in sorted(root.glob("*/*/*.flac"))]
    if not rows:
        raise ValueError(f"{root}: no <spk>/<chapter>/*.flac files found")
    return rows


def vctk_meta(vctk_root: str | Path, mic: str = "mic1") -> list[dict]:
    """VCTK 0.92 root (holding wav48_silence_trimmed/) -> bona fide rows, one mic only.

    Note: ASVspoof 2019 LA is built from VCTK speakers, so VCTK must never be a TEST set for
    models trained on ASVspoof (speaker and recording overlap). Train-side only.
    """
    root = Path(vctk_root) / "wav48_silence_trimmed"
    rows = [{"path": p.relative_to(root.parent).as_posix(), "label": 0,
             "speaker_id": f"vctk_{p.parent.name}"}
            for p in sorted(root.glob(f"*/*_{mic}.flac"))]
    if not rows:
        raise ValueError(f"{root}: no */*_{mic}.flac files found")
    return rows


def commonvoice_meta(tsv: str | Path) -> list[dict]:
    """Common Voice validated.tsv -> bona fide rows (path = clips/<file>, speaker = client_id)."""
    rows = []
    with open(tsv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        need = {"client_id", "path", "sentence"}
        if not need <= set(reader.fieldnames or ()):
            raise ValueError(f"{tsv}: expected columns {sorted(need)}, got {reader.fieldnames}")
        for r in reader:
            rows.append({"path": f"clips/{r['path']}", "label": 0,
                         "speaker_id": f"cv_{r['client_id'][:16]}"})
    _check_unique(rows, tsv)
    return rows


def split_by_speaker(rows: list[dict], fractions: dict[str, float],
                     salt: str = "vdetect-2026") -> dict[str, list[dict]]:
    """Deterministic speaker-disjoint split. A speaker's split depends only on its id and salt,
    so adding rows (a newer Common Voice release) never moves an existing speaker.

    fractions e.g. {"calib": 0.5, "test": 0.5}; they must sum to 1.
    """
    if abs(sum(fractions.values()) - 1) > 1e-9:
        raise ValueError(f"fractions must sum to 1, got {fractions}")
    edges, acc = [], 0.0
    for name, frac in fractions.items():
        acc += frac
        edges.append((acc, name))
    out = {name: [] for name in fractions}
    for r in rows:
        h = hashlib.sha256(f"{salt}:{r['speaker_id']}".encode()).digest()
        u = int.from_bytes(h[:8], "big") / 2 ** 64
        name = next((n for e, n in edges if u < e), edges[-1][1])
        out[name].append(r)
    return out


PODCAST_COLS = ("file", "show", "episode_url", "speaker", "licence_note")


def podcast_meta(sources_csv: str | Path) -> list[dict]:
    """Podcast real-speech TEST set. sources_csv lists every clip with its public source.

    Clips are never cloned, never used for training/normalisation/thresholds, never
    redistributed; only sources.csv (no audio) may be shared. All rows are bona fide (0).
    """
    rows = []
    with open(sources_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = set(PODCAST_COLS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{sources_csv}: missing columns {sorted(missing)}")
        for n, r in enumerate(reader, 2):
            if not r["episode_url"].strip():
                raise ValueError(f"{sources_csv}:{n}: every clip needs its episode_url (citation)")
            rows.append({"path": r["file"], "label": 0,
                         "speaker_id": f"pod_{r['show'].strip()}_{r['speaker'].strip()}"})
    _check_unique(rows, sources_csv)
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
