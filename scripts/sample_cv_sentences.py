"""Sample 30 Common Voice Indonesian sentences for the team recording/cloning script.

Keeps sentences that:
  - have 8-15 words (whitespace-split, ignoring tokens made only of punctuation such as "-")
  - start with an uppercase letter and end with . ? or !
  - contain no digits and no double quotation marks
and drops duplicates (case-insensitive, whitespace-collapsed; first occurrence kept).

Sampling is stable under exclusions: the filtered pool is shuffled once with the seed, BEFORE
exclusions are applied. Slot k (id s{k+1:02d}) takes the first non-excluded sentence among
shuffled[k], shuffled[k+30], shuffled[k+60], ... So excluding a sentence only changes the slot
that held it; every other id keeps its sentence, whatever order exclusions are added in.
Writes docs/indo_sentences.csv (columns: id, sentence, word_count).

The --exclude file holds one exact sentence per line; lines starting with # are comments.
Case/whitespace variants of an excluded sentence are excluded too.

Input is either a .txt with one sentence per line, or a .tsv with a `sentence` column
(e.g. Common Voice validated_sentences.tsv or validated.tsv).

Usage:
  python scripts/sample_cv_sentences.py path/to/validated_sentences.tsv --seed 2026 \
      --exclude docs/indo_sentences_excluded.txt
"""
from __future__ import annotations

import argparse
import csv
import random
import re
import sys
import unicodedata
from pathlib import Path

N_SENTENCES = 30
MIN_WORDS = 8
MAX_WORDS = 15
DEFAULT_SEED = 2026
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "docs" / "indo_sentences.csv"

_DIGIT = re.compile(r"\d")
_QUOTES = re.compile('["“”„«»]')  # double quotation marks; apostrophes (Jum'at) are allowed
_END_PUNCT = (".", "?", "!")


def count_words(sentence: str) -> int:
    """Whitespace-split tokens, ignoring tokens made only of punctuation (e.g. a lone dash)."""
    return sum(
        1 for tok in sentence.split()
        if not all(unicodedata.category(c).startswith("P") for c in tok)
    )


def read_exclude(path: Path) -> set[str]:
    with open(path, encoding="utf-8") as f:
        return {" ".join(line.split()) for line in f
                if line.strip() and not line.lstrip().startswith("#")}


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
        if not MIN_WORDS <= count_words(s) <= MAX_WORDS:
            continue
        if not (s[0].isupper() and s.endswith(_END_PUNCT)):
            continue
        if _DIGIT.search(s) or _QUOTES.search(s):
            continue
        key = s.casefold()
        if key in seen:
            continue
        seen.add(key)
        kept.append(s)
    return kept


def sample_sentences(candidates: list[str], seed: int, n: int = N_SENTENCES,
                     exclude: set[str] = frozenset()) -> list[str]:
    if len(candidates) < n:
        raise ValueError(f"only {len(candidates)} sentences pass the filters; need {n}")
    pool = list(candidates)
    random.Random(seed).shuffle(pool)  # once, before exclusions, so slots stay stable
    skip = {" ".join(s.split()).casefold() for s in exclude}
    chosen = []
    for slot in range(n):
        for s in pool[slot::n]:
            if s.casefold() not in skip:
                chosen.append(s)
                break
        else:
            raise ValueError(f"slot s{slot + 1:02d}: every candidate for this slot is excluded")
    return chosen


def write_csv(sentences: list[str], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "sentence", "word_count"])
        for i, s in enumerate(sentences, start=1):
            w.writerow([f"s{i:02d}", s, count_words(s)])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path, help="Common Voice ID sentence file (.txt or .tsv)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--exclude", type=Path, help="text file of exact sentences to skip (# = comment)")
    args = ap.parse_args(argv)

    for path in (args.input, args.exclude):
        if path is not None and not path.is_file():
            print(f"error: file not found: {path}", file=sys.stderr)
            return 1
    try:
        sentences = read_sentences(args.input)
        exclude = read_exclude(args.exclude) if args.exclude else set()
        present = {" ".join(s.split()) for s in sentences}
        missing = sorted(exclude - present)
        if missing:
            raise ValueError(f"--exclude sentences not found in input: {missing}")
        candidates = filter_sentences(sentences)
        chosen = sample_sentences(candidates, args.seed, exclude=exclude)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    write_csv(chosen, args.out)
    n_excluded = len({s.casefold() for s in exclude} & {s.casefold() for s in candidates})
    print(f"{len(candidates)} candidates pass the filters ({n_excluded} of them excluded) "
          f"-> wrote {len(chosen)} sentences to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
