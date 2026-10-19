"""Sample 30 Common Voice Indonesian sentences for the team recording/cloning script.

Keeps sentences of 8-15 words (whitespace-split), drops sentences containing digits and
duplicates (case-insensitive, whitespace-collapsed; first occurrence kept), then samples
30 with a fixed seed and writes docs/indo_sentences.csv (columns: id, sentence, word_count).

Input is either a .txt with one sentence per line, or a .tsv with a `sentence` column
(e.g. Common Voice validated_sentences.tsv or validated.tsv).

Usage:
  python scripts/sample_cv_sentences.py path/to/validated_sentences.tsv --seed 2026
"""
from __future__ import annotations

import argparse
import csv
import random
import re
import sys
from pathlib import Path

N_SENTENCES = 30
MIN_WORDS = 8
MAX_WORDS = 15
DEFAULT_SEED = 2026
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "docs" / "indo_sentences.csv"

_DIGIT = re.compile(r"\d")


def read_sentences(path: Path) -> list[str]:
    suffix = path.suffix.lower()
    with open(path, encoding="utf-8", newline="") as f:
        if suffix == ".txt":
            return [line.strip() for line in f]
        if suffix == ".tsv":
            # Common Voice TSVs are unquoted; quotes inside sentences are literal.
            reader = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
            if reader.fieldnames is None or "sentence" not in reader.fieldnames:
                raise ValueError(f"{path} has no 'sentence' column (found: {reader.fieldnames})")
            return [(row["sentence"] or "").strip() for row in reader]
    raise ValueError(f"unsupported file type {suffix!r}; expected .txt or .tsv")


def filter_sentences(sentences: list[str]) -> list[str]:
    kept, seen = [], set()
    for s in sentences:
        s = " ".join(s.split())
        if not MIN_WORDS <= len(s.split()) <= MAX_WORDS:
            continue
        if _DIGIT.search(s):
            continue
        key = s.casefold()
        if key in seen:
            continue
        seen.add(key)
        kept.append(s)
    return kept


def sample_sentences(candidates: list[str], seed: int, n: int = N_SENTENCES) -> list[str]:
    if len(candidates) < n:
        raise ValueError(f"only {len(candidates)} sentences pass the filters; need {n}")
    return random.Random(seed).sample(candidates, n)


def write_csv(sentences: list[str], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "sentence", "word_count"])
        for i, s in enumerate(sentences, start=1):
            w.writerow([f"s{i:02d}", s, len(s.split())])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path, help="Common Voice ID sentence file (.txt or .tsv)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    if not args.input.is_file():
        print(f"error: input file not found: {args.input}", file=sys.stderr)
        return 1
    try:
        candidates = filter_sentences(read_sentences(args.input))
        chosen = sample_sentences(candidates, args.seed)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    write_csv(chosen, args.out)
    print(f"{len(candidates)} candidates -> wrote {len(chosen)} sentences to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
