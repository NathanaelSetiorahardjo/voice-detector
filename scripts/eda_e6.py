"""EDA of the E6 Indonesian sets: real Common Voice ID vs our TTS and VC fakes.

Reads the PROCESSED sets (what the models see: 16 kHz, VAD-trimmed, -23 LUFS), laid out as on
the team Drive:
  PROCESSED/cv_id/{calib,test}/       manifest.csv + audio_*.zip   (real, label 0)
  PROCESSED/indo_fake/test/           + generator_manifest.csv     (OmniVoice TTS, label 1)
  PROCESSED/indo_fake_vc/test/        + generator_manifest.csv     (kNN-VC, label 1)
plus Common Voice's validated.tsv for the sentence text and self-reported age/gender
(aggregated only; no speaker is identified).

Writes OUT/fig01..fig11 *.png, OUT/stats.json and OUT/tables.md. Text and duration stats use
every clip; acoustic stats (pitch, spectrum, noise floor, trimming) use a fixed random sample of
--sample clips per group (--seed), so a rerun gives the same figures.

Usage:
  python scripts/eda_e6.py --processed $VDETECT_DATA/upload/processed \
      --cv-tsv $VDETECT_DATA/raw/cv-id/.../validated.tsv --out $VDETECT_DATA/eda_e6 \
      [--cv-clips .../id/clips --tts-raw $VDETECT_DATA/gen/omnivoice --vc-raw $VDETECT_DATA/gen/knnvc]
The three raw folders are optional; with them, fig11 shows how much silence preprocessing cut.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import sys
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 16000
# Group -> colour: the validated reference palette (dataviz), fixed order, never cycled.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
REAL, TTS_F, TTS_M, VC = "Real (CV test)", "TTS female", "TTS male", "VC (kNN-VC)"
TTS = "TTS (both voices)"
COLOR = {REAL: BLUE, TTS: ORANGE, VC: AQUA, TTS_F: ORANGE, TTS_M: AQUA}
COLOR4 = {REAL: BLUE, TTS_F: ORANGE, TTS_M: AQUA, VC: YELLOW}


# ---------------------------------------------------------------- pure helpers (tested)

def letters(text: str) -> int:
    return sum(ch.isalpha() for ch in text)


def chars_per_sec(text: str, duration_s: float) -> float:
    return letters(text) / duration_s if duration_s > 0 else float("nan")


def group_of(dataset: str, speaker_id: str) -> str:
    if dataset == "cv_id":
        return REAL
    if dataset == "indo_fake_vc":
        return VC
    return {"omnivoice_f1": TTS_F, "omnivoice_m1": TTS_M}[speaker_id]


def sample_rows(rows: list[dict], n: int, seed: int) -> list[dict]:
    """Deterministic sample: same rows for the same input, n and seed, whatever the order."""
    rows = sorted(rows, key=lambda r: r["path"])
    return rows if len(rows) <= n else random.Random(seed).sample(rows, n)


def age_bucket(age: str) -> str:
    return {"teens": "teens", "twenties": "20s", "thirties": "30s", "fourties": "40s",
            "fifties": "50s+", "sixties": "50s+", "seventies": "50s+"}.get(age, "not given")


def gender_bucket(g: str) -> str:
    if g.startswith("male"):
        return "male"
    if g.startswith("female"):
        return "female"
    return "not given" if not g else "other"


def merge_demo(prev: tuple[str, str] | None, new: tuple[str, str]) -> tuple[str, str]:
    """(gender, age) of one speaker over several clips: each field keeps its first given value."""
    if prev is None:
        return new
    return tuple(n if p == "not given" else p for p, n in zip(prev, new))


# ---------------------------------------------------------------- loading

def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class SplitAudio:
    """Reads WAVs straight out of a processed split's audio_*.zip files."""

    def __init__(self, split_dir: Path):
        self.where = {}
        for z in sorted(split_dir.glob("audio*.zip")):
            with zipfile.ZipFile(z) as zf:
                for n in zf.namelist():
                    self.where[n] = z

    def read(self, rel: str) -> bytes:
        with zipfile.ZipFile(self.where[rel]) as zf:
            return zf.read(rel)


def decode(data: bytes) -> np.ndarray:
    audio, sr = sf.read(io.BytesIO(data), dtype="float32")
    assert sr == SR, sr
    return audio


# ---------------------------------------------------------------- acoustic features (worker)

def acoustic(job):
    """(key, wav bytes) -> per-clip features. Runs in a worker process."""
    import librosa
    from scipy.signal import welch
    key, data = job
    x = decode(data)
    f, pxx = welch(x, fs=SR, nperseg=512)
    f0, voiced, _ = librosa.pyin(x, fmin=60, fmax=400, sr=SR, frame_length=1024)
    f0v = f0[voiced & np.isfinite(f0)]
    frame = librosa.feature.rms(y=x, frame_length=400, hop_length=160)[0]
    floor_db = 20 * np.log10(np.percentile(frame, 10) + 1e-9)
    return key, {"psd": pxx, "freqs": f, "f0_median": float(np.median(f0v)) if f0v.size else None,
                 "voiced_frac": float(voiced.mean()), "noise_floor_db": float(floor_db)}


# ---------------------------------------------------------------- plotting helpers

def style(ax, title, subtitle=None, xlabel=None, ylabel=None):
    ax.set_title(title, loc="left", fontsize=13, color=INK, pad=22 if subtitle else 8)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9.5, color=INK2, va="bottom")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2, fontsize=10)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=10)


def legend(ax, **kw):
    # White backing so dashed median lines never run through the legend text.
    return ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.92,
                     fontsize=9, labelcolor=INK, **kw)


def save(fig, out: Path, name: str):
    fig.savefig(out / name, dpi=200, bbox_inches="tight", facecolor="white")
    import matplotlib.pyplot as plt
    plt.close(fig)


def dist_lines(ax, groups: dict[str, np.ndarray], bins, colors, unit, fmt="{:.1f}"):
    """Overlaid step histograms (share of clips per bin); each median is a dashed line and is
    named in the legend (labels next to the lines collide when medians are close)."""
    for name, v in groups.items():
        v = v[np.isfinite(v)]
        h, edges = np.histogram(np.clip(v, bins[0], bins[-1]), bins=bins)
        h = h / max(h.sum(), 1) * 100
        med = np.median(v)
        ax.stairs(h, edges, color=colors[name], linewidth=2,
                  label=f"{name}: median {fmt.format(med)} {unit} (n={v.size:,})")
        ax.axvline(med, color=colors[name], linewidth=1, linestyle=(0, (3, 3)))
    ax.set_ylim(bottom=0)


def end_labels(ax, xs: float, ys: dict[str, float], min_gap: float):
    """Direct labels at the right end of lines, pushed apart so they never overlap."""
    order = sorted(ys, key=ys.get, reverse=True)
    placed = []
    for name in order:
        y = ys[name] if not placed else min(ys[name], placed[-1] - min_gap)
        placed.append(y)
        ax.annotate(name, (xs, y), xytext=(6, 0), textcoords="offset points", fontsize=8.5,
                    color=INK, va="center", annotation_clip=False)


# ---------------------------------------------------------------- main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--processed", type=Path, required=True)
    ap.add_argument("--cv-tsv", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cv-clips", type=Path, help="raw Common Voice clips/ (for fig11)")
    ap.add_argument("--tts-raw", type=Path, help="gen_tts.py output folder (for fig11)")
    ap.add_argument("--vc-raw", type=Path, help="gen_vc.py output folder (for fig11)")
    ap.add_argument("--sample", type=int, default=300, help="clips per group for acoustic stats")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.dpi": 100})
    args.out.mkdir(parents=True, exist_ok=True)
    P = args.processed
    stats: dict = {"sample_per_group": args.sample, "seed": args.seed}

    # ---- metadata for every clip
    with open(args.cv_tsv, newline="", encoding="utf-8") as f:
        tsv = {r["path"]: r for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)}
    splits = {"calib": P / "cv_id" / "calib", "test": P / "cv_id" / "test",
              "tts": P / "indo_fake" / "test", "vc": P / "indo_fake_vc" / "test"}
    man = {k: read_csv(d / "manifest.csv") for k, d in splits.items()}
    skipped = {k: len(read_csv(d / "skipped.csv")) if (d / "skipped.csv").exists() else 0
               for k, d in splits.items()}
    gen_text = {}
    for k in ("tts", "vc"):
        for r in read_csv(splits[k] / "generator_manifest.csv"):
            gen_text[(k, r["file"])] = r["text"]

    clips = []  # one dict per clip of the E6 comparison (real test + fakes)
    for k in ("test", "tts", "vc"):
        for r in man[k]:
            if k == "test":
                text = tsv[Path(r["path"]).stem + ".mp3"]["sentence"]
            else:
                text = gen_text[(k, r["path"])]
            d = float(r["duration_s"])
            clips.append({"split": k, "path": r["path"], "group": group_of(r["dataset"], r["speaker_id"]),
                          "speaker": r["speaker_id"], "text": " ".join(text.split()), "dur": d,
                          "cps": chars_per_sec(text, d), "words": len(text.split())})
    by_group = defaultdict(list)
    for c in clips:
        by_group[c["group"]].append(c)
    tts_all = by_group[TTS_F] + by_group[TTS_M]

    # ---- overview table
    over = []
    for name, rows, k in (("Real: CV calib", man["calib"], "calib"), ("Real: CV test", man["test"], "test"),
                          ("TTS female", by_group[TTS_F], "tts"), ("TTS male", by_group[TTS_M], "tts"),
                          ("VC (kNN-VC)", man["vc"], "vc")):
        durs = np.array([float(r["duration_s"]) if "duration_s" in r else r["dur"] for r in rows])
        spk = {r.get("speaker_id", r.get("speaker")) for r in rows}
        over.append({"set": name, "label": 0 if name.startswith("Real") else 1, "clips": len(rows),
                     "speakers_or_voices": len(spk), "hours": round(durs.sum() / 3600, 2),
                     "median_s": round(float(np.median(durs)), 2)})
    stats["overview"] = over
    stats["skipped_by_preprocessing"] = skipped
    sentences_test = {c["text"] for c in by_group[REAL]}
    stats["unique_sentences_test"] = len(sentences_test)

    fig, ax = plt.subplots(figsize=(8, 3.6))
    names = [o["set"] for o in over][::-1]
    hrs = [o["hours"] for o in over][::-1]
    bars = ax.barh(names, hrs, color=BLUE, height=0.6)
    for b, o in zip(bars, over[::-1]):
        ax.text(b.get_width() + 0.15, b.get_y() + b.get_height() / 2,
                f"{o['hours']:.1f} h · {o['clips']:,} clips", va="center", fontsize=9, color=INK)
    style(ax, "E6 data after preprocessing", "Hours of speech per set (16 kHz, silence trimmed)",
          xlabel="hours")
    ax.set_xlim(0, max(hrs) * 1.35)
    ax.grid(axis="y", visible=False)
    save(fig, args.out, "fig01_overview.png")

    # ---- duration
    dur = {REAL: np.array([c["dur"] for c in by_group[REAL]]),
           TTS: np.array([c["dur"] for c in tts_all]), VC: np.array([c["dur"] for c in by_group[VC]])}
    fig, ax = plt.subplots(figsize=(8, 4))
    dist_lines(ax, dur, np.arange(0, 10.25, 0.25), COLOR, "s")
    style(ax, "Clip duration: real vs fake", "Share of clips per 0.25 s bin, after silence trimming",
          xlabel="duration (s)", ylabel="% of clips")
    legend(ax)
    save(fig, args.out, "fig02_duration.png")
    stats["duration_s"] = {g: {"median": float(np.median(v)), "mean": float(v.mean()),
                               "p95": float(np.percentile(v, 95))} for g, v in dur.items()}

    # ---- speaking rate
    cps = {REAL: np.array([c["cps"] for c in by_group[REAL]]),
           TTS_F: np.array([c["cps"] for c in by_group[TTS_F]]),
           TTS_M: np.array([c["cps"] for c in by_group[TTS_M]])}
    fig, ax = plt.subplots(figsize=(8, 4))
    dist_lines(ax, cps, np.arange(0, 30.5, 0.5), COLOR4, "letters/s")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)  # headroom so the legend clears the peaks
    style(ax, "Speaking rate: same sentences, different speed",
          "Letters per second of trimmed audio (VC keeps its TTS source's timing)",
          xlabel="letters per second", ylabel="% of clips")
    legend(ax, loc="upper left")
    save(fig, args.out, "fig03_speaking_rate.png")
    stats["letters_per_s"] = {g: {"median": float(np.nanmedian(v)), "mean": float(np.nanmean(v))}
                              for g, v in cps.items()}

    # ---- sentences
    per_sentence = Counter(c["text"] for c in by_group[REAL])
    words = np.array([len(s.split()) for s in per_sentence])
    reads = np.array(list(per_sentence.values()))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axes[0]
    h = np.bincount(np.clip(words, 0, 20))
    ax.bar(np.arange(h.size), h, color=BLUE, width=0.8)
    style(ax, "Words per test sentence", f"{len(per_sentence):,} unique sentences; median "
          f"{np.median(words):.0f} words", xlabel="words (20 = 20 or more)", ylabel="sentences")
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    rc = Counter(np.clip(reads, 1, 6))
    xs = list(range(1, 7))
    ys = [rc.get(x, 0) for x in xs]
    b = ax.bar([str(x) if x < 6 else "6+" for x in xs], ys, color=BLUE, width=0.6)
    for bb, y in zip(b, ys):
        ax.text(bb.get_x() + bb.get_width() / 2, y, f"{y:,}", ha="center", va="bottom", fontsize=8.5, color=INK)
    style(ax, "Real recordings per test sentence", "Almost every sentence also has one fake per TTS voice",
          xlabel="volunteers who read the sentence", ylabel="sentences")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, args.out, "fig04_sentences.png")
    stats["words_per_sentence"] = {"median": float(np.median(words)), "max": int(words.max())}
    stats["reads_per_sentence"] = {str(k): int(v) for k, v in sorted(Counter(reads.tolist()).items())[:10]}

    # ---- speakers
    fig, ax = plt.subplots(figsize=(8, 4))
    spk_stats = {}
    for k, col, name in (("calib", ORANGE, "CV calib"), ("test", BLUE, "CV test")):
        n = np.array(sorted(Counter(r["speaker_id"] for r in man[k]).values(), reverse=True))
        top10 = n[: max(1, len(n) // 10)].sum() / n.sum()
        spk_stats[k] = {"speakers": int(len(n)), "max_clips": int(n.max()), "median_clips": float(np.median(n)),
                        "share_top10pct": float(top10)}
        ax.plot(np.arange(1, len(n) + 1), n, color=col, linewidth=2,
                label=f"{name}: {len(n)} speakers, top 10% read {top10:.0%} of clips")
    ax.set_yscale("log")
    style(ax, "Clips per speaker (long tail)", "Speakers ranked by clip count; log scale",
          xlabel="speaker rank", ylabel="clips (log)")
    legend(ax)
    save(fig, args.out, "fig05_speakers.png")
    stats["speakers"] = spk_stats

    # ---- demographics (per speaker, self-reported)
    demo = {}
    for k in ("calib", "test"):
        first = {}
        for r in man[k]:
            row = tsv[Path(r["path"]).stem + ".mp3"]
            first[r["speaker_id"]] = merge_demo(first.get(r["speaker_id"]),
                                                (gender_bucket(row["gender"]), age_bucket(row["age"])))
        demo[k] = {"gender": Counter(v[0] for v in first.values()), "age": Counter(v[1] for v in first.values())}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [3, 6]})
    for ax, field, cats in ((axes[0], "gender", ["female", "male", "not given"]),
                            (axes[1], "age", ["teens", "20s", "30s", "40s", "50s+", "not given"])):
        x = np.arange(len(cats))
        for i, (k, col, name) in enumerate((("calib", ORANGE, "CV calib"), ("test", BLUE, "CV test"))):
            tot = sum(demo[k][field].values())
            pct = [demo[k][field].get(c, 0) / tot * 100 for c in cats]
            bb = ax.bar(x + (i - 0.5) * 0.38, pct, width=0.36, color=col, label=name)
            for b_, p in zip(bb, pct):
                ax.text(b_.get_x() + b_.get_width() / 2, p, f"{p:.0f}", ha="center", va="bottom", fontsize=7.5, color=INK)
        ax.set_xticks(x, cats)
        style(ax, f"Speakers by {field}", "Self-reported; % of speakers in each split", ylabel="% of speakers")
        ax.grid(axis="x", visible=False)
    legend(axes[1])
    fig.tight_layout()
    save(fig, args.out, "fig06_demographics.png")
    stats["demographics_speakers"] = {k: {f: dict(v[f]) for f in ("gender", "age")} for k, v in demo.items()}

    # ---- acoustic sample
    audio = {k: SplitAudio(d) for k, d in splits.items() if k != "calib"}
    picks = {g: sample_rows([{"path": c["path"], "split": c["split"]} for c in by_group[g]], args.sample, args.seed)
             for g in (REAL, TTS_F, TTS_M, VC)}
    jobs = [((g, r["split"], r["path"]), audio[r["split"]].read(r["path"])) for g, rs in picks.items() for r in rs]
    print(f"acoustic features for {len(jobs)} clips with {args.workers} workers...", flush=True)
    feats = defaultdict(list)
    with ProcessPoolExecutor(args.workers) as ex:
        for key, ft in ex.map(acoustic, jobs, chunksize=8):
            feats[key[0]].append({**ft, "split": key[1], "path": key[2]})

    # LTAS
    fig, ax = plt.subplots(figsize=(8, 4))
    ltas = {}
    for g in (REAL, TTS_F, TTS_M, VC):
        fr = feats[g][0]["freqs"]
        db = 10 * np.log10(np.mean([f["psd"] for f in feats[g]], axis=0) + 1e-12)
        db -= db.max()
        ltas[g] = db
        ax.plot(fr / 1000, db, color=COLOR4[g], linewidth=2, label=g)
    end_labels(ax, 8.0, {g: float(np.mean(v[-8:])) for g, v in ltas.items()}, min_gap=4.5)
    style(ax, "Average spectrum (LTAS)", f"Mean power per frequency, {args.sample} clips per group, "
          "0 dB = each group's peak", xlabel="frequency (kHz)", ylabel="relative level (dB)")
    ax.set_xlim(0, 8.9)
    ax.set_ylim(bottom=-90)
    legend(ax, loc="lower left")
    save(fig, args.out, "fig07_spectrum.png")
    stats["ltas_db_at_khz"] = {g: {str(k): round(float(np.interp(k * 1000, feats[g][0]["freqs"], v)), 1)
                                   for k in (1, 2, 4, 6, 7, 7.5)} for g, v in ltas.items()}

    # F0
    f0 = {g: np.array([f["f0_median"] for f in feats[g] if f["f0_median"]]) for g in (REAL, TTS_F, TTS_M, VC)}
    fig, ax = plt.subplots(figsize=(8, 4))
    dist_lines(ax, f0, np.arange(60, 405, 10), COLOR4, "Hz", fmt="{:.0f}")
    style(ax, "Pitch: median F0 per clip", f"pYIN, {args.sample} clips per group; real speech mixes "
          "male and female volunteers", xlabel="median F0 (Hz)", ylabel="% of clips")
    legend(ax)
    save(fig, args.out, "fig08_pitch.png")
    stats["f0_median_hz"] = {g: {"median": float(np.median(v)), "p10": float(np.percentile(v, 10)),
                                 "p90": float(np.percentile(v, 90))} for g, v in f0.items()}

    # noise floor, per voice: the two TTS voices lie on opposite sides of real speech
    nf = {g: np.array([f["noise_floor_db"] for f in feats[g]]) for g in (REAL, TTS_F, TTS_M, VC)}
    fig, ax = plt.subplots(figsize=(8, 4))
    dist_lines(ax, nf, np.arange(-100, -9, 2.5), COLOR4, "dBFS", fmt="{:.0f}")
    style(ax, "Background level inside the clip", "10th-percentile frame energy (25 ms frames) after "
          "-23 LUFS normalisation", xlabel="dBFS", ylabel="% of clips")
    legend(ax, loc="upper left")
    save(fig, args.out, "fig09_noise_floor.png")
    stats["noise_floor_dbfs"] = {g: {"median": float(np.median(v))} for g, v in nf.items()}

    # ---- spectrograms of one sentence, all four versions
    import librosa
    vc_rows = read_csv(splits["vc"] / "generator_manifest.csv")
    real_paths = {Path(r["path"]).stem: r["path"] for r in man["test"]}
    tts_paths = {r["path"] for r in man["tts"]}
    pick = next(r for r in sorted(vc_rows, key=lambda r: r["source_clip_id"])
                if r["source_clip_id"] in real_paths and 6 <= len(r["text"].split()) <= 9
                and all(f"{v}/{r['source_clip_id']}.wav" in tts_paths for v in ("omnivoice_f1", "omnivoice_m1")))
    cid = pick["source_clip_id"]
    versions = [(REAL, "test", real_paths[cid]), (TTS_F, "tts", f"omnivoice_f1/{cid}.wav"),
                (TTS_M, "tts", f"omnivoice_m1/{cid}.wav"), (VC, "vc", pick["file"])]
    mels = []
    for g, k, rel in versions:
        x = decode(audio[k].read(rel))
        m = librosa.power_to_db(librosa.feature.melspectrogram(y=x, sr=SR, n_fft=512, hop_length=160,
                                                               n_mels=80, fmax=8000), ref=1.0)
        mels.append((g, m, x.size / SR))
    vmax = max(m.max() for _, m, _ in mels)
    tmax = max(d for _, _, d in mels)
    fig, axes = plt.subplots(4, 1, figsize=(9, 8.4), sharex=True)
    for ax, (g, m, d) in zip(axes, mels):
        ax.imshow(m, origin="lower", aspect="auto", cmap="Blues", vmin=vmax - 80, vmax=vmax,
                  extent=[0, d, 0, 80])
        ax.set_xlim(0, tmax)
        ax.text(0.005, 0.95, f"{g}  ·  {d:.2f} s", transform=ax.transAxes, va="top", fontsize=9.5,
                color=INK, bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 2})
        ax.set_yticks([0, 40, 80], ["0", "mel 40", "8 kHz"])
        ax.tick_params(colors=INK2, labelsize=8)
        for s in ax.spines.values():
            s.set_color("#bbbbbb")
    axes[0].set_title(f"One sentence, four versions: “{pick['text']}”", loc="left",
                      fontsize=12, color=INK)
    axes[-1].set_xlabel("time (s)", color=INK2)
    fig.tight_layout()
    save(fig, args.out, "fig10_spectrograms.png")
    stats["spectrogram_sentence"] = {"source_clip_id": cid, "text": pick["text"]}

    # ---- preprocessing: silence cut
    raw_dirs = {"test": args.cv_clips, "tts": args.tts_raw, "vc": args.vc_raw}
    if all(raw_dirs.values()):
        dur_of = {(c["split"], c["path"]): c["dur"] for c in clips}
        cut = {}
        for g in (REAL, TTS_F, TTS_M, VC):
            v = []
            for f in feats[g]:
                if f["split"] == "test":
                    raw = raw_dirs["test"] / (Path(f["path"]).stem + ".mp3")
                else:
                    raw = raw_dirs[f["split"]] / f["path"]
                v.append(sf.info(str(raw)).duration - dur_of[(f["split"], f["path"])])
            cut[g] = np.array(v)
        fig, ax = plt.subplots(figsize=(8, 4))
        dist_lines(ax, cut, np.arange(0, 5.1, 0.1), COLOR4, "s", fmt="{:.2f}")
        style(ax, "Silence removed by preprocessing", f"Raw minus trimmed duration, {args.sample} clips "
              "per group", xlabel="seconds cut (start + end)", ylabel="% of clips")
        ax.set_xlim(0, 5)
        legend(ax)
        save(fig, args.out, "fig11_silence_cut.png")
        stats["silence_cut_s"] = {g: {"median": float(np.median(v)), "p90": float(np.percentile(v, 90))}
                                  for g, v in cut.items()}

    # ---- outputs
    (args.out / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = ["| Set | Label | Clips | Speakers/voices | Hours | Median s |", "| --- | --- | --- | --- | --- | --- |"]
    lines += [f"| {o['set']} | {o['label']} | {o['clips']:,} | {o['speakers_or_voices']} | {o['hours']} | "
              f"{o['median_s']} |" for o in over]
    (args.out / "tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote figures, stats.json and tables.md to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
