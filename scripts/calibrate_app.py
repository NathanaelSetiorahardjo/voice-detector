"""Calibrate the app's score on REAL speech of the demo language, so real voices stop reading as fake.

  py -3.10 scripts/calibrate_app.py --real D:/vd-data/cv_id_calib [--fake D:/vd-data/indo_fake_calib]
         [--target-far 0.05] [--checkpoint checkpoints/E2-frozen/seed0/best.pt] [--max-files 300]

Why: the models are trained on English ASVspoof audio. On other speech (Indonesian, phone or laptop
mics, mp3) their raw scores drift up, so real voices can land in "likely synthetic". The locked design
(CLAUDE.md) sets the verdict threshold on the Common Voice ID CALIBRATION split at a target
false-alarm rate; this script does that for the app.

What it does: every file goes through exactly the app's upload path (ffmpeg decode, silence trim,
-23 LUFS, 4 s / 2 s windows, the same scorer), and the window logits are recorded. Then it finds the
logit offset at which at most --target-far of the REAL files would come out "likely synthetic or
above threshold" (file score = mean of window scores >= 0.5, as in the app). With --fake it also
reports how many fake files are still caught at that offset, and the file-level EER.

Output: calibration.json next to the checkpoint (the app applies it automatically, only to that
exact file, checked by SHA-256) and calibration_files.csv with every file's scores.

Rules: --real/--fake must be CALIBRATION data (Common Voice ID calibration split, or clips recorded
for calibration), never a test set (hard rule 1); a threshold tuned on test data makes test numbers
meaningless. Real speech only from consenting speakers / open corpora (CLAUDE.md rule 7).
--real/--fake: a folder (searched recursively for audio files) or a manifest.csv (column `path`,
relative to the manifest's folder).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the repo root, for app.backend

AUDIO_EXT = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".webm", ".aac", ".amr", ".3gp"}


def list_audio(src: Path, max_files: int | None, seed: int = 0) -> list[Path]:
    if src.suffix == ".csv":
        import pandas as pd
        files = [src.parent / p for p in pd.read_csv(src)["path"]]
    else:
        files = sorted(p for p in src.rglob("*") if p.suffix.lower() in AUDIO_EXT)
    if not files:
        raise FileNotFoundError(f"no audio files in {src}")
    if max_files and len(files) > max_files:
        rng = np.random.default_rng(seed)
        files = sorted(rng.choice(np.array(files, dtype=object), max_files, replace=False))
    return list(files)


class LogitRecorder:
    """Wraps the app's scorer: scores as usual (uncalibrated) and keeps every window's logit."""

    is_dummy = False

    def __init__(self, inner):
        self.inner, self.logits = inner, []

    def score(self, window):
        lg = self.inner.logit(window)
        self.logits.append(lg)
        return float(1.0 / (1.0 + np.exp(-np.clip(lg, -60, 60))))


def file_logits(files: list[Path], engine, recorder, name: str) -> tuple[list, list]:
    from app.backend.audio_io import decode_file
    from vdetect.streaming import AnalysisError, analyze_audio
    out, skipped = [], []
    t0 = time.time()
    for i, f in enumerate(files):
        recorder.logits = []
        try:
            audio, truncated = decode_file(str(f), engine.cfg.sample_rate, engine.cfg.max_duration_sec)
            analyze_audio(audio, engine, truncated)
        except AnalysisError as e:  # too short, no speech: the app would refuse it too
            skipped.append((f, e.code))
            continue
        out.append((f, np.asarray(recorder.logits, dtype=np.float64)))
        if (i + 1) % 25 == 0 or i + 1 == len(files):
            print(f"  {name}: {i + 1}/{len(files)} files, {time.time() - t0:.0f} s", flush=True)
    return out, skipped


def file_score(logits: np.ndarray, offset: float, temp: float = 1.0) -> float:
    """The app's file score: mean of the window probabilities."""
    return float(np.mean(1.0 / (1.0 + np.exp(-np.clip((logits - offset) / temp, -60, 60)))))


def far_at(real: list[np.ndarray], offset: float, temp: float = 1.0) -> float:
    return float(np.mean([file_score(lg, offset, temp) >= 0.5 for lg in real]))


def find_offset(real: list[np.ndarray], target_far: float, temp: float = 1.0) -> float:
    """Smallest offset (in logits) with false-alarm rate <= target_far on the real files.
    The FAR falls as the offset grows, so bisection between the extreme window logits."""
    allv = np.concatenate(real)
    lo, hi = float(allv.min()) - 50 * temp, float(allv.max()) + 50 * temp
    if far_at(real, lo, temp) <= target_far:
        return lo
    for _ in range(100):
        mid = (lo + hi) / 2
        if far_at(real, mid, temp) <= target_far:
            hi = mid
        else:
            lo = mid
    return hi


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--real", type=Path, required=True, help="real speech: folder or manifest.csv")
    ap.add_argument("--fake", type=Path, help="optional synthetic speech, to report detection")
    ap.add_argument("--target-far", type=float, default=0.05,
                    help="share of real files allowed above the threshold (default 0.05)")
    ap.add_argument("--checkpoint", help="default: the first one configs/app.yaml would load")
    ap.add_argument("--config", help="app config (default configs/app.yaml)")
    ap.add_argument("--max-files", type=int, default=300, help="per set; 0 = all")
    ap.add_argument("--out", type=Path, help="default: calibration.json next to the checkpoint")
    ap.add_argument("--dry-run", action="store_true", help="report only, write nothing")
    args = ap.parse_args(argv)
    if not 0.0 < args.target_far < 0.5:
        raise SystemExit("--target-far must be between 0 and 0.5")

    from vdetect.eval.metrics import compute_eer
    from vdetect.streaming import WindowEngine, load_config
    from vdetect.streaming.model_scorer import CALIBRATION_FILE, build_scorer, sha256
    from vdetect.streaming.transcribe import NullTranscriber

    cfg = load_config(args.config)
    sc = cfg.scorer
    scorer = build_scorer(args.checkpoint or sc.get("checkpoint"), sc.get("device"), cfg.language,
                          acoustic_checkpoint=sc.get("acoustic_checkpoint"),
                          whisper_cache=sc.get("whisper_cache"), int8=bool(sc.get("int8", False)),
                          calibrate=False)  # always calibrate from the raw logits
    info = scorer.info()
    print(f"scorer: {info['experiment']} ({info['checkpoint']}), int8={info.get('int8', False)}")
    rec = LogitRecorder(scorer)
    engine = WindowEngine(rec, NullTranscriber(), cfg)

    real_files = list_audio(args.real, args.max_files or None)
    real, real_skip = file_logits(real_files, engine, rec, "real")
    if len(real) < 20:
        raise SystemExit(f"only {len(real)} usable real files: need at least 20 (more is better)")
    fake, fake_skip = [], []
    if args.fake:
        fake, fake_skip = file_logits(list_audio(args.fake, args.max_files or None), engine, rec,
                                      "fake")

    offset = find_offset([lg for _, lg in real], args.target_far)
    raw = [file_score(lg, 0.0) for _, lg in real]
    res = {
        "experiment": info["experiment"], "checkpoint": info["checkpoint"],
        "checkpoint_sha256": sha256(Path(info["checkpoint"])), "int8": info.get("int8", False),
        "logit_offset": round(offset, 6), "temperature": 1.0, "target_far": args.target_far,
        "language": cfg.language, "real_source": str(args.real), "n_real_files": len(real),
        "n_real_skipped": len(real_skip),
        "real_far_before": float(np.mean([s >= 0.5 for s in raw])),
        "real_far_after": far_at([lg for _, lg in real], offset),
        "real_median_score_before": float(np.median(raw)),
        "made_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if fake:
        res.update({"fake_source": str(args.fake), "n_fake_files": len(fake),
                    "fake_detect_before": float(np.mean([file_score(lg, 0.0) >= 0.5 for _, lg in fake])),
                    "fake_detect_after": float(np.mean([file_score(lg, offset) >= 0.5 for _, lg in fake]))})
        scores = np.array([np.mean(lg) for _, lg in real] + [np.mean(lg) for _, lg in fake])
        labels = np.array([0] * len(real) + [1] * len(fake))
        res["file_eer"] = float(compute_eer(scores, labels)[0])
    print(json.dumps(res, indent=2))
    if res["real_far_before"] <= args.target_far:
        print(f"NOTE: already at most {args.target_far:.0%} false alarms on this real set; the offset "
              "only moves the threshold down (more fakes caught).")

    out = args.out or Path(info["checkpoint"]).parent / CALIBRATION_FILE
    rows = [("real", str(f), len(lg), float(np.mean(lg)), file_score(lg, 0.0), file_score(lg, offset))
            for f, lg in real] + \
           [("fake", str(f), len(lg), float(np.mean(lg)), file_score(lg, 0.0), file_score(lg, offset))
            for f, lg in fake]
    if args.dry_run:
        print("dry run: nothing written")
        return 0
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    with open(out.with_name("calibration_files.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["set", "path", "n_windows", "mean_logit", "score_before", "score_after"])
        w.writerows(rows)
        for f, code in real_skip + fake_skip:
            w.writerow(["skipped:" + code, str(f), 0, "", "", ""])
    print(f"wrote {out} (the app applies it on its next start)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
