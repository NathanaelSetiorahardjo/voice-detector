"""Exploratory data analysis of every processed set: what the models are trained and tested on.

Reads only what is already on Drive and is cheap to read:
  PROCESSED/<dataset>/<split>/manifest.csv   path, label, dataset, speaker_id, duration_s (post-VAD)
  PROCESSED/<dataset>/<split>/skipped.csv    files dropped by preprocessing (path, reason)
  RAW/LA.zip                                 only the 3 CM protocol files (attack system per file)
  RAW/release_in_the_wild.zip                only meta.csv (label + speaker of the dropped files)
Audio is decoded for a fixed random SAMPLE of files only (--sample per set and class, --seed):
  processed audio_*.zip -> content-free stats of what the model sees (pauses, noise floor, bandwidth)
  raw zips              -> sample rate, channels, loudness BEFORE normalisation, seconds cut by VAD
If scripts/shortcut_check.py already cached per-file features (FEATURES/shortcut/<name>.csv), every
file of that set is used instead of the sample.

Outputs (OUT/): fig01..fig08 *.png (presentation-ready, 200 dpi), summary.csv / summary.md (one row
per set), eda.json (every number behind the figures) and the per-file sample stats as CSV.

Convention as everywhere in the repo: label 1 = spoof, 0 = bona fide; higher score = more spoof.
Duration as a "detector": its direction is fixed on ASVspoof train, never on the set it is scored on.
"""
from __future__ import annotations

import csv
import io
import json
import random
import re
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from vdetect.eval.metrics import compute_auc, compute_eer

SR = 16000
WINDOW_SEC, HOP_SEC = 4.0, 2.0   # locked design (CLAUDE.md)

# Known sets: display name, order in every figure/table, shortcut_check cache name.
KNOWN = {
    "asvspoof2019_la/train": ("LA train", "la_train"),
    "asvspoof2019_la/dev": ("LA dev", "la_dev"),
    "asvspoof2019_la/eval": ("LA eval", "la_eval"),
    "itw/test": ("In-the-Wild", "itw"),
    "cv_id/calib": ("CV-ID calib", None),
    "cv_id/test": ("CV-ID test", None),
    "indo_fake/test": ("Indo TTS", None),
    "indo_fake_vc/test": ("Indo VC", None),
}
REF_SET = "asvspoof2019_la/train"
SPOOF_KIND = {"indo_fake": "TTS (OmniVoice)", "indo_fake_vc": "VC (kNN-VC)"}

# Colours: the validated reference palette, same as scripts/eda_e6.py. Fixed per class, never cycled.
BONA, SPOOF, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
CLS_COLOR = {0: BONA, 1: SPOOF}
CLS_NAME = {0: "Bona fide", 1: "Spoof"}


# ---------------------------------------------------------------- pure helpers (tested)

def display_name(set_name: str) -> str:
    return KNOWN.get(set_name, (set_name, None))[0]


def set_order(names) -> list[str]:
    known = [k for k in KNOWN if k in set(names)]
    return known + sorted(set(names) - set(KNOWN))


def n_windows(duration_s: float, window_sec: float = WINDOW_SEC, hop_sec: float = HOP_SEC) -> int:
    """Windows vdetect.data.windowing.make_windows makes from a file (pad_last=True), in closed form."""
    n, win, hop = int(round(duration_s * SR)), int(round(window_sec * SR)), int(round(hop_sec * SR))
    if n <= win:
        return 1
    k = (n - win) // hop + 1
    return k + (1 if (k - 1) * hop + win < n else 0)


def reason_kind(reason: str) -> str:
    """'too short for loudness measurement (0.38 s)' -> 'too short for loudness measurement'."""
    return re.sub(r"\s*\(.*\)\s*$", "", str(reason)).strip()


def stem(path: str) -> str:
    return Path(str(path)).stem


def sample_rows(df: pd.DataFrame, n: int, seed: int, by=("set", "label")) -> pd.DataFrame:
    """Up to n rows per group, the same rows for the same input/n/seed whatever the row order."""
    out = []
    for _, g in df.sort_values("path").groupby(list(by), sort=True):
        rows = g if len(g) <= n else g.iloc[sorted(random.Random(seed).sample(range(len(g)), n))]
        out.append(rows)
    return pd.concat(out, ignore_index=True) if out else df.iloc[:0]


def duration_shortcut(files: pd.DataFrame, ref_set: str = REF_SET) -> dict:
    """File-level EER/AUC of duration alone as the spoof score, direction fixed on ref_set.

    sign +1: longer = more spoof-like on the reference set. An EER above 0.5 on another set means
    the cue points the other way there.
    """
    ref = files[files["set"] == ref_set]
    if ref["label"].nunique() < 2:  # no ASVspoof train: fall back to the first set with both classes
        both = [s for s in set_order(files["set"].unique())
                if files.loc[files["set"] == s, "label"].nunique() == 2]
        if not both:
            return {"reference": None, "sign": None, "sets": {}}
        ref_set, ref = both[0], files[files["set"] == both[0]]
    sign = 1.0 if compute_auc(ref["duration_s"], ref["label"]) >= 0.5 else -1.0
    res = {"reference": ref_set, "sign": sign, "sets": {}}
    for s in set_order(files["set"].unique()):
        d = files[files["set"] == s]
        if d["label"].nunique() < 2:
            continue
        x, y = sign * d["duration_s"].to_numpy(), d["label"].to_numpy()
        res["sets"][s] = {"eer": compute_eer(x, y)[0], "auc": compute_auc(x, y), "n": int(len(d))}
    return res


def summary_table(files: pd.DataFrame, skipped: pd.DataFrame, dur: dict) -> pd.DataFrame:
    rows = []
    for s in set_order(files["set"].unique()):
        d = files[files["set"] == s]
        b, sp = d[d["label"] == 0], d[d["label"] == 1]
        sk = skipped[skipped["set"] == s] if len(skipped) else skipped
        w = d["duration_s"].map(n_windows)
        rows.append({
            "set": display_name(s), "folder": s, "files": len(d),
            "bona_fide": len(b), "spoof": len(sp), "spoof_%": round(100 * len(sp) / max(len(d), 1), 1),
            "speakers": d["speaker_id"].nunique(),
            "speakers_bona": b["speaker_id"].nunique(), "speakers_spoof": sp["speaker_id"].nunique(),
            "hours": round(d["duration_s"].sum() / 3600, 2),
            "median_s_bona": round(b["duration_s"].median(), 2) if len(b) else None,
            "median_s_spoof": round(sp["duration_s"].median(), 2) if len(sp) else None,
            "windows": int(w.sum()),
            "spoof_%_windows": round(100 * w[d["label"] == 1].sum() / max(w.sum(), 1), 1),
            "attack_types": int(d.loc[d["label"] == 1, "attack"].nunique()) if "attack" in d else None,
            "dropped": len(sk),
            "dropped_%": round(100 * len(sk) / max(len(sk) + len(d), 1), 2),
            "duration_only_eer_%": (round(100 * dur["sets"][s]["eer"], 1) if s in dur["sets"] else None),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- loading

def load_manifests(roots) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Path]]:
    """Every <root>/<dataset>/<split>/manifest.csv -> (files, skipped, {set: split folder}).

    The first root that has a set wins (so a set is never counted twice)."""
    files, skipped, dirs = [], [], {}
    for root in roots:
        root = Path(root)
        for m in sorted(root.glob("*/*/manifest.csv")):
            s = m.parent.relative_to(root).as_posix()
            if s in dirs:
                continue
            dirs[s] = m.parent
            df = pd.read_csv(m, dtype={"speaker_id": str})
            df["set"] = s
            df["speaker_id"] = df.get("speaker_id", pd.Series("", index=df.index)).fillna("")
            files.append(df)
            sk = m.with_name("skipped.csv")
            if sk.exists():
                k = pd.read_csv(sk, dtype=str, skipinitialspace=True)
                k.columns = [c.strip() for c in k.columns]
                k["set"] = s
                skipped.append(k)
    if not files:
        raise FileNotFoundError(f"no <dataset>/<split>/manifest.csv under {[str(r) for r in roots]}")
    f = pd.concat(files, ignore_index=True)
    f["label"] = f["label"].astype(int)
    f["stem"] = f["path"].map(stem)
    k = (pd.concat(skipped, ignore_index=True) if skipped
         else pd.DataFrame(columns=["path", "reason", "set"]))
    k["path"] = k["path"].astype(str).str.strip()
    k["reason"] = k["reason"].astype(str).str.strip()
    k["kind"] = k["reason"].map(reason_kind)
    k["stem"] = k["path"].map(stem)
    return f, k, dirs


def la_protocols(la_zip: Path) -> pd.DataFrame:
    """stem, label, speaker_id, attack (A01..A19 or 'bona fide'), split from LA.zip's CM protocols.
    Reads only the 3 small protocol members (the 7.6 GB zip is never extracted)."""
    from vdetect.data.meta import ASVSPOOF_KEYS, ASVSPOOF_PROTOCOL
    rows = []
    with zipfile.ZipFile(la_zip) as z:
        for split, member in ASVSPOOF_PROTOCOL.items():
            for line in z.read(f"LA/{member}").decode("utf-8").splitlines():
                f = line.split()
                if len(f) == 5:
                    rows.append({"stem": f[1], "label": ASVSPOOF_KEYS[f[4]], "speaker_id": f[0],
                                 "attack": "bona fide" if f[4] == "bonafide" else f[3],
                                 "split": split})
    return pd.DataFrame(rows)


def itw_raw_meta(itw_zip: Path) -> pd.DataFrame:
    """stem, label, speaker_id from release_in_the_wild.zip's meta.csv (only that member is read)."""
    from vdetect.data.meta import ITW_KEYS
    with zipfile.ZipFile(itw_zip) as z:
        name = next(n for n in z.namelist() if n.endswith("meta.csv"))
        r = csv.DictReader(io.StringIO(z.read(name).decode("utf-8")))
        return pd.DataFrame([{"stem": stem(x["file"]), "label": ITW_KEYS[x["label"]],
                              "speaker_id": x["speaker"]} for x in r])


def attach_raw_meta(files, skipped, la: pd.DataFrame | None, itw: pd.DataFrame | None):
    """Adds 'attack' to files, and label/speaker_id (from the raw metadata) to the dropped files."""
    files = files.copy()
    attack = np.where(files["label"] == 1, "spoof", "bona fide").astype(object)
    for ds, kind in SPOOF_KIND.items():
        attack = np.where((files["dataset"] == ds) & (files["label"] == 1), kind, attack)
    if la is not None:
        is_la = files["set"].str.startswith("asvspoof2019_la/").to_numpy()
        sys_of = files["stem"].map(la.drop_duplicates("stem").set_index("stem")["attack"]).fillna("unknown")
        attack = np.where(is_la, sys_of.astype(str).to_numpy(), attack)
    files["attack"] = pd.Series(attack, index=files.index, dtype=object)
    skipped = skipped.copy()
    # Whole-column assignment only: a masked .loc write of an empty selection into a float column
    # raises TypeError on pandas >= 3.1 (Colab), so build both columns as lists and assign once.
    label, speaker = [np.nan] * len(skipped), [""] * len(skipped)
    for prefix, meta in (("asvspoof2019_la/", la), ("itw/", itw)):
        if meta is None:
            continue
        idx = meta.drop_duplicates("stem").set_index("stem")
        lab, spk = idx["label"].to_dict(), idx["speaker_id"].to_dict()
        for i, (s, st) in enumerate(zip(skipped["set"], skipped["stem"])):
            if str(s).startswith(prefix) and st in lab:
                label[i], speaker[i] = float(lab[st]), str(spk[st])
    skipped["label"] = pd.Series(label, index=skipped.index, dtype="float64")
    skipped["speaker_id"] = pd.Series(speaker, index=skipped.index, dtype=object)
    return files, skipped


# ---------------------------------------------------------------- audio sample (workers)

def _zip_index(split_dir: Path) -> dict[str, Path]:
    where = {}
    for z in sorted(split_dir.glob("audio*.zip")):
        with zipfile.ZipFile(z) as zf:
            for n in zf.namelist():
                where[n] = z
    return where


def _processed_stats(job) -> dict:
    """(key, wav bytes) -> content-free features of one preprocessed file."""
    import soundfile as sf
    from vdetect.eval.shortcut import shortcut_features
    key, data = job
    x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
    feats = shortcut_features(x, sr)
    feats["rms_dbfs"] = float(20 * np.log10(np.sqrt(np.mean(np.square(x, dtype=np.float64))) + 1e-9))
    feats["peak_dbfs"] = float(20 * np.log10(np.abs(x).max() + 1e-9))
    return {"key": key, **feats}


def _raw_stats(job) -> dict:
    """(key, raw file bytes) -> native sample rate, channels, duration, loudness BEFORE normalisation."""
    import soundfile as sf
    key, data = job
    x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    ch = x.shape[1]
    mono = x.mean(axis=1)
    out = {"key": key, "raw_sr": int(sr), "raw_channels": int(ch), "raw_duration_s": len(mono) / sr,
           "raw_peak_dbfs": float(20 * np.log10(np.abs(mono).max() + 1e-9)), "raw_lufs": np.nan}
    try:
        import pyloudnorm as pyln
        if len(mono) >= 0.4 * sr:
            v = pyln.Meter(sr).integrated_loudness(mono.astype(np.float64))
            out["raw_lufs"] = float(v) if np.isfinite(v) else np.nan
    except ImportError:
        pass
    return out


def _map(fn, jobs, workers: int):
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(workers) as ex:
            return list(ex.map(fn, jobs, chunksize=8))
    return [fn(j) for j in jobs]


def processed_sample_stats(sample: pd.DataFrame, dirs: dict[str, Path], workers: int) -> pd.DataFrame:
    rows = []
    for s, g in sample.groupby("set"):
        where = _zip_index(dirs[s])
        by_zip: dict[Path, list[str]] = {}
        for p in g["path"]:
            if p in where:
                by_zip.setdefault(where[p], []).append(p)
        jobs = []
        for z, members in by_zip.items():  # open each part once (Drive reads are slow)
            with zipfile.ZipFile(z) as zf:
                jobs += [((s, p), zf.read(p)) for p in members]
        rows += _map(_processed_stats, jobs, workers)
    df = pd.DataFrame(rows)
    if not len(df):
        return df
    df[["set", "path"]] = pd.DataFrame(df.pop("key").tolist(), index=df.index)
    return df


def raw_sample_stats(sample: pd.DataFrame, raw_dir: Path, workers: int) -> pd.DataFrame:
    """Raw counterparts of sampled LA / ITW files, read straight out of the raw zips."""
    from vdetect.data.meta import ASVSPOOF_AUDIO_DIR
    rows = []
    for zname, prefix in (("LA.zip", "asvspoof2019_la/"), ("release_in_the_wild.zip", "itw/")):
        zp = raw_dir / zname
        g = sample[sample["set"].str.startswith(prefix)]
        if not zp.exists() or not len(g):
            continue
        with zipfile.ZipFile(zp) as z:
            names = set(z.namelist())
            jobs = []
            for s, st in zip(g["set"], g["stem"]):
                if prefix == "itw/":
                    member = f"release_in_the_wild/{st}.wav"
                else:
                    member = f"LA/{ASVSPOOF_AUDIO_DIR[s.split('/')[1]]}/{st}.flac"
                if member in names:
                    jobs.append(((s, st), z.read(member)))
        rows += _map(_raw_stats, jobs, workers)
    df = pd.DataFrame(rows)
    if len(df):
        df[["set", "stem"]] = pd.DataFrame(df.pop("key").tolist(), index=df.index)
    return df


# ---------------------------------------------------------------- figures

def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.labelsize": 11,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
        "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight", "font.family": "DejaVu Sans",
    })
    return plt


def _class_handles():
    from matplotlib.patches import Patch
    return [Patch(color=CLS_COLOR[c], label=CLS_NAME[c]) for c in (0, 1)]


def _legend_top(ax):
    """Class legend above the top-right corner of one axes, on the line of its left-aligned title."""
    ax.legend(handles=_class_handles(), loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2,
              fontsize=9.5, borderaxespad=0.2, handlelength=1.2)


def _fig_legend(fig):
    """Class legend in the top-right corner of the figure, on the line of the suptitle."""
    fig.legend(handles=_class_handles(), loc="upper right", bbox_to_anchor=(1.0, 1.0), ncol=2,
               fontsize=10, handlelength=1.2)


def _plain(ax):
    """No '1e-8' / '+9.999e-1' offset notation on the value axis."""
    from matplotlib.ticker import ScalarFormatter
    f = ScalarFormatter(useOffset=False)
    f.set_scientific(False)
    ax.yaxis.set_major_formatter(f)


def _save(fig, out: Path, name: str, caption: str, saved: list):
    fig.text(0.0, -0.02, caption, ha="left", va="top", fontsize=9, color=INK2, wrap=True)
    p = out / name
    fig.savefig(p)
    saved.append(p.name)
    import matplotlib.pyplot as plt
    plt.close(fig)


def fig_class_balance(plt, files, out, saved):
    order = set_order(files["set"].unique())[::-1]
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(order) + 1.4))
    for i, s in enumerate(order):
        d = files[files["set"] == s]
        n0, n1 = int((d["label"] == 0).sum()), int((d["label"] == 1).sum())
        tot = max(n0 + n1, 1)
        ax.barh(i, 100 * n0 / tot, color=BONA, height=0.62, edgecolor="white", linewidth=2)
        ax.barh(i, 100 * n1 / tot, left=100 * n0 / tot, color=SPOOF, height=0.62,
                edgecolor="white", linewidth=2)
        for x, n, ha in ((1.5, n0, "left"), (98.5, n1, "right")):
            if n and (n / tot > 0.08):
                ax.text(x, i, f"{n:,} ({100 * n / tot:.0f}%)", va="center", ha=ha, color="white",
                        fontsize=9.5, fontweight="bold")
        ax.text(101.5, i, f"{tot:,} files", va="center", ha="left", color=INK2, fontsize=9.5)
    ax.set_yticks(range(len(order)), [display_name(s) for s in order])
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of files (%)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Class balance per set (files after preprocessing)", loc="left")
    _legend_top(ax)
    share = files.groupby("set")["label"].mean()
    hi, lo = share.idxmax(), share.idxmin()
    _save(fig, out, "fig01_class_balance.png",
          f"Spoof share ranges from {100 * share[lo]:.0f}% ({display_name(lo)}) to {100 * share[hi]:.0f}% "
          f"({display_name(hi)}). EER is threshold-free, so class imbalance does not bias it.", saved)


def fig_durations(plt, files, out, saved):
    order = set_order(files["set"].unique())
    cols = min(4, len(order))
    rows = int(np.ceil(len(order) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.6 * rows + 0.6), squeeze=False)
    cap = float(np.nanpercentile(files["duration_s"], 99))
    bins = np.linspace(0, cap, 41)
    for ax, s in zip(axes.flat, order):
        d = files[files["set"] == s]
        for c in (0, 1):
            x = d.loc[d["label"] == c, "duration_s"].clip(upper=cap)
            if len(x):
                ax.hist(x, bins=bins, density=True, histtype="step", linewidth=2, color=CLS_COLOR[c])
                ax.axvline(x.median(), color=CLS_COLOR[c], linewidth=1.2, linestyle="--")
        ax.axvline(WINDOW_SEC, color=INK2, linewidth=0.8, linestyle=":")
        ax.set_title(display_name(s), loc="left", fontsize=11)
        ax.set_yticks([])
        ax.set_xlabel("seconds")
    for ax in list(axes.flat)[len(order):]:
        ax.axis("off")
    fig.suptitle("Duration after VAD trim, bona fide vs spoof (dashed = median)", x=0.0, ha="left",
                 fontweight="bold", fontsize=12)
    fig.tight_layout()
    _fig_legend(fig)
    _save(fig, out, "fig02_durations.png",
          f"Densities, clipped at the 99th percentile ({cap:.1f} s). Dotted line: one 4 s model window; "
          "shorter files are zero-padded to one window.", saved)


def fig_duration_shortcut(plt, dur, out, saved):
    sets = list(dur["sets"])
    if not sets:
        return
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(sets) + 1.6))
    y = np.arange(len(sets))[::-1]
    v = [100 * dur["sets"][s]["eer"] for s in sets]
    ax.barh(y, v, color=[AQUA if s == dur["reference"] else INK2 for s in sets], height=0.6)
    for yi, vi in zip(y, v):
        ax.text(vi + 0.8, yi, f"{vi:.1f}%", va="center", fontsize=10, color=INK)
    ax.axvline(50, color=SPOOF, linewidth=1.2, linestyle="--")
    ax.text(50.6, y.min() - 0.45, "chance (50%)", color=INK2, fontsize=9, va="bottom")
    ax.set_yticks(y, [display_name(s) for s in sets])
    ax.set_xlim(0, max(60, max(v) + 8))
    ax.set_xlabel("EER of duration alone (%), lower = duration leaks the label")
    ax.grid(axis="y", visible=False)
    longer = "longer" if dur["sign"] > 0 else "shorter"
    ax.set_title("Duration as a shortcut: EER of a 'detector' that only looks at clip length", loc="left")
    _save(fig, out, "fig03_duration_shortcut.png",
          f"Rule fixed on {display_name(dur['reference'])} (green): {longer} clip = more spoof-like. "
          "Far below 50% = length alone separates the classes; above 50% = the cue flips.", saved)


def fig_attacks(plt, files, out, saved):
    la = files[files["set"].str.startswith("asvspoof2019_la/") & (files["label"] == 1)]
    if not len(la) or set(la["attack"].unique()) <= {"spoof", "unknown"}:
        return
    order = [s for s in set_order(la["set"].unique())]
    fig, axes = plt.subplots(1, len(order), figsize=(4.2 * len(order), 3.4), squeeze=False,
                             gridspec_kw={"width_ratios": [max(la.loc[la["set"] == s, "attack"].nunique(), 3)
                                                           for s in order]})
    for ax, s in zip(axes.flat, order):
        c = la.loc[la["set"] == s, "attack"].value_counts().sort_index()
        ax.bar(range(len(c)), c.to_numpy(), color=SPOOF, width=0.72)
        ax.set_xticks(range(len(c)), c.index, rotation=90 if len(c) > 8 else 0, fontsize=9)
        ax.set_title(f"{display_name(s)}: {len(c)} system{'s' if len(c) != 1 else ''}", loc="left", fontsize=11)
        ax.grid(axis="x", visible=False)
    axes.flat[0].set_ylabel("spoof files")
    fig.suptitle("ASVspoof 2019 LA attack systems per split", x=0.0, ha="left", fontweight="bold")
    fig.tight_layout()
    seen = set(la.loc[la["set"] == REF_SET, "attack"])
    cap = []
    for s in order:
        if s != REF_SET and seen:
            sys_s = set(la.loc[la["set"] == s, "attack"])
            cap.append(f"{display_name(s)}: {len(sys_s - seen)} of {len(sys_s)} systems not in LA train")
    cap.append("In-the-Wild spoofs carry no system labels")
    if {"A16", "A19"} <= set(la["attack"]):
        cap.append("A16 and A19 reuse the A04 and A06 algorithms")
    _save(fig, out, "fig04_attack_systems.png", ". ".join(cap) + ".", saved)


def fig_speakers(plt, files, out, saved):
    order = set_order(files["set"].unique())
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 0.45 * len(order) + 2.2),
                                 gridspec_kw={"width_ratios": [1, 1.3]})
    y = np.arange(len(order))[::-1]
    for c, off in ((0, 0.2), (1, -0.2)):
        n = [files[(files["set"] == s) & (files["label"] == c)]["speaker_id"].nunique() for s in order]
        a1.barh(y + off, n, height=0.38, color=CLS_COLOR[c])
        for yi, ni in zip(y, n):
            if ni:
                a1.text(ni, yi + off, f" {ni}", va="center", fontsize=8.5, color=INK)
    a1.set_yticks(y, [display_name(s) for s in order])
    a1.set_xlabel("speakers")
    a1.grid(axis="y", visible=False)
    a1.set_title("Speakers per set and class", loc="left")
    # ITW (or the first set with both classes): spoof share per speaker, largest speakers first
    cand = [s for s in order if s.startswith("itw/")] or \
           [s for s in order if files.loc[files["set"] == s, "label"].nunique() == 2]
    if cand:
        s = cand[0]
        d = files[files["set"] == s]
        t = d.groupby("speaker_id")["label"].agg(["size", "sum"]).sort_values("size", ascending=False).head(25)
        x = np.arange(len(t))
        a2.bar(x, t["size"] - t["sum"], color=BONA, width=0.75, edgecolor="white", linewidth=1)
        a2.bar(x, t["sum"], bottom=t["size"] - t["sum"], color=SPOOF, width=0.75, edgecolor="white", linewidth=1)
        a2.set_xticks(x, [str(i)[:14] for i in t.index], rotation=70, ha="right", fontsize=8)
        a2.set_ylabel("files")
        a2.grid(axis="x", visible=False)
        a2.set_title(f"{display_name(s)}: 25 largest speakers, bona fide vs spoof files", loc="left")
    else:
        a2.axis("off")
    fig.tight_layout()
    _fig_legend(fig)
    cap = "Speaker ids per set (ASVspoof train/dev/eval use disjoint speakers)."
    if cand:
        d = files[files["set"] == cand[0]]
        per = d.groupby("speaker_id")["label"].mean()
        mixed = ((per > 0) & (per < 1)).sum()
        cap += (f" {display_name(cand[0])}: {len(per)} speakers, {mixed} with both real and fake files; "
                f"spoof share per speaker {100 * per.min():.0f}-{100 * per.max():.0f}%. Unequal shares "
                "let speaker identity leak the label.")
    _save(fig, out, "fig05_speakers.png", cap, saved)


def fig_vad_drops(plt, files, skipped, out, saved):
    if not len(skipped):
        return
    order = set_order(skipped["set"].unique())
    kinds = sorted(skipped["kind"].unique())
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 0.5 * len(order) + 2.2))
    y = np.arange(len(order))[::-1]
    left = np.zeros(len(order))
    shades = [INK, INK2, "#a6a6a6", GRID]
    for k, col in zip(kinds, shades):
        n = np.array([((skipped["set"] == s) & (skipped["kind"] == k)).sum() for s in order])
        a1.barh(y, n, left=left, color=col, height=0.6, edgecolor="white", linewidth=2, label=k)
        left += n
    for yi, s, n in zip(y, order, left):
        kept = int((files["set"] == s).sum())
        a1.text(n, yi, f" {int(n):,} of {int(n) + kept:,} ({100 * n / max(n + kept, 1):.1f}%)",
                va="center", fontsize=9, color=INK)
    a1.set_yticks(y, [display_name(s) for s in order])
    a1.set_xlim(0, left.max() * 1.6 + 1)
    a1.set_xlabel("files dropped")
    a1.grid(axis="y", visible=False)
    a1.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, fontsize=8.5, borderaxespad=0.2)
    a1.set_title("Files dropped by preprocessing, by reason", loc="left", pad=24)
    # drop rate per class (needs labels from the raw metadata)
    lab = skipped.dropna(subset=["label"])
    if len(lab):
        so = set_order(lab["set"].unique())
        yy = np.arange(len(so))[::-1]
        for c, off in ((0, 0.2), (1, -0.2)):
            r = []
            for s in so:
                dropped = ((lab["set"] == s) & (lab["label"] == c)).sum()
                kept = ((files["set"] == s) & (files["label"] == c)).sum()
                r.append(100 * dropped / max(dropped + kept, 1))
            a2.barh(yy + off, r, height=0.38, color=CLS_COLOR[c])
            for yi, ri in zip(yy, r):
                a2.text(ri, yi + off, f" {ri:.2f}%", va="center", fontsize=8.5, color=INK)
        a2.set_yticks(yy, [display_name(s) for s in so])
        a2.set_xlabel("% of the class dropped")
        a2.grid(axis="y", visible=False)
        a2.set_title("Drop rate per class", loc="left", pad=24)
        a2.set_xlim(0, a2.get_xlim()[1] * 1.15)
        _legend_top(a2)
    else:
        a2.axis("off")
    fig.tight_layout()
    _save(fig, out, "fig06_vad_drops.png",
          "silero-vad found no speech, or under 0.4 s remained (too short to measure loudness). Dropped "
          "files are not scored; a class-skewed drop rate changes what the test set measures.", saved)


AUDIO_PANELS = [("pause_frac", "pause share inside speech"), ("edge_quiet_s", "quiet left at edges (s)"),
                ("noise_floor_db", "noise floor vs median frame (dB)"), ("hf_ratio", "energy above 4 kHz (share)"),
                ("rolloff95_hz", "95% roll-off (Hz)"), ("rms_dbfs", "RMS level (dBFS)")]


def _box(ax, data_by_set, order, key, label):
    pos, vals, cols = [], [], []
    for i, s in enumerate(order):
        for c, off in ((0, -0.2), (1, 0.2)):
            v = data_by_set.get((s, c))
            if v is not None and len(v) and key in v:
                x = v[key].dropna().to_numpy()
                if len(x):
                    pos.append(i + off)
                    vals.append(x)
                    cols.append(CLS_COLOR[c])
    if not vals:
        ax.axis("off")
        return
    bp = ax.boxplot(vals, positions=pos, widths=0.34, patch_artist=True, showfliers=False,
                    medianprops={"color": "white", "linewidth": 1.6}, whiskerprops={"color": INK2},
                    capprops={"color": INK2})
    for b, c in zip(bp["boxes"], cols):
        b.set(facecolor=c, edgecolor=c)
    ax.set_xticks(range(len(order)), [display_name(s) for s in order], rotation=30, ha="right", fontsize=9)
    ax.set_title(label, loc="left", fontsize=10.5)
    ax.grid(axis="x", visible=False)
    _plain(ax)


def fig_audio_stats(plt, stats, out, saved, note):
    if stats is None or not len(stats):
        return
    order = set_order(stats["set"].unique())
    by = {(s, c): g for (s, c), g in stats.groupby(["set", "label"])}
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2))
    for ax, (k, lab) in zip(axes.flat, AUDIO_PANELS):
        _box(ax, by, order, k, lab)
    fig.suptitle("What the model sees: content-free statistics of the preprocessed audio",
                 x=0.0, ha="left", fontweight="bold")
    fig.tight_layout()
    _fig_legend(fig)
    _save(fig, out, "fig07_audio_stats.png",
          f"{note} Boxes: quartiles, whiskers 1.5 IQR, no outliers. All audio is 16 kHz mono and "
          "normalised to -23 LUFS, so RMS level differs only through pauses and crest factor.", saved)


def fig_raw(plt, raw, out, saved, n_note):
    if raw is None or not len(raw):
        return
    order = set_order(raw["set"].unique())
    by = {(s, c): g for (s, c), g in raw.groupby(["set", "label"])}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    _box(axes[0], by, order, "raw_lufs", "loudness before normalisation (LUFS)")
    _box(axes[1], by, order, "trimmed_s", "seconds cut by VAD trim")
    _box(axes[2], by, order, "trimmed_frac", "share of the raw file cut")
    srs = ", ".join(f"{display_name(s)}: " + "/".join(f"{int(v)} Hz" for v in sorted(raw.loc[raw.set == s, "raw_sr"].unique()))
                    for s in order)
    fig.suptitle("Raw audio before preprocessing (sample)", x=0.0, ha="left", fontweight="bold")
    fig.tight_layout()
    _fig_legend(fig)
    _save(fig, out, "fig08_raw_audio.png",
          f"{n_note} Native sample rates: {srs}. Preprocessing removes both cues shown here: "
          "edge silence (VAD trim) and level (-23 LUFS).", saved)


# ---------------------------------------------------------------- report

def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else (f"{v:,}" if isinstance(v, (int, np.integer))
                                                               else str(v)) for v in r) + " |")
    return "\n".join(lines)


def run(processed_roots, out: Path, raw_dir: Path | None = None, shortcut_cache: Path | None = None,
        sample: int = 300, seed: int = 0, workers: int = 1, log=print) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    files, skipped, dirs = load_manifests(processed_roots)
    log(f"sets: {', '.join(f'{s} ({(files.set == s).sum():,})' for s in set_order(files['set'].unique()))}")
    la = itw = None
    if raw_dir and (Path(raw_dir) / "LA.zip").exists():
        la = la_protocols(Path(raw_dir) / "LA.zip")
        log(f"LA protocols: {len(la):,} rows")
    if raw_dir and (Path(raw_dir) / "release_in_the_wild.zip").exists():
        itw = itw_raw_meta(Path(raw_dir) / "release_in_the_wild.zip")
        log(f"ITW meta.csv: {len(itw):,} rows")
    files, skipped = attach_raw_meta(files, skipped, la, itw)
    dur = duration_shortcut(files)
    summary = summary_table(files, skipped, dur)

    # audio statistics: full shortcut_check cache where it exists, else a fixed sample
    full, need = [], []
    for s in set_order(files["set"].unique()):
        cname = KNOWN.get(s, (None, None))[1]
        p = Path(shortcut_cache) / f"{cname}.csv" if (shortcut_cache and cname) else None
        if p is not None and p.exists():
            c = pd.read_csv(p)
            c["set"] = s
            full.append(c)
            log(f"{s}: using cached shortcut features for all {len(c):,} files")
        else:
            need.append(s)
    smp = sample_rows(files[files["set"].isin(need)], sample, seed) if sample > 0 else files.iloc[:0]
    log(f"decoding a sample of {len(smp):,} processed files ({sample} per set and class) ...")
    ps = processed_sample_stats(smp, dirs, workers) if len(smp) else pd.DataFrame()
    if len(ps):
        ps = ps.merge(smp[["set", "path", "label"]], on=["set", "path"])
    stats = pd.concat([*full, ps], ignore_index=True) if (full or len(ps)) else pd.DataFrame()
    if len(stats):
        stats.to_csv(out / "audio_stats.csv", index=False)

    raw = pd.DataFrame()
    if raw_dir and sample > 0:
        rs = sample_rows(files[files["set"].str.match(r"(asvspoof2019_la|itw)/")], sample, seed + 1)
        if len(rs):
            log(f"reading {len(rs):,} raw files out of the raw zips ...")
            raw = raw_sample_stats(rs, Path(raw_dir), workers)
            if len(raw):
                raw = raw.merge(rs[["set", "stem", "label", "duration_s"]], on=["set", "stem"])
                raw["trimmed_s"] = (raw["raw_duration_s"] - raw["duration_s"]).clip(lower=0)
                raw["trimmed_frac"] = raw["trimmed_s"] / raw["raw_duration_s"]
                raw.to_csv(out / "raw_audio_stats.csv", index=False)

    plt = _style()
    saved: list[str] = []
    fig_class_balance(plt, files, out, saved)
    fig_durations(plt, files, out, saved)
    fig_duration_shortcut(plt, dur, out, saved)
    fig_attacks(plt, files, out, saved)
    fig_speakers(plt, files, out, saved)
    fig_vad_drops(plt, files, skipped, out, saved)
    note = (f"All files of {len(full)} set(s) (shortcut_check cache); elsewhere: " if full else "") + \
           (f"A fixed random sample of up to {sample} files per set and class (seed {seed})." if len(ps)
            else "")
    fig_audio_stats(plt, stats, out, saved, note.strip())
    fig_raw(plt, raw, out, saved, f"Fixed random sample of up to {sample} files per set and class "
                                  f"(seed {seed + 1}).")

    summary.to_csv(out / "summary.csv", index=False)
    drops = (skipped.groupby(["set", "kind"]).size().rename("files").reset_index()
             if len(skipped) else pd.DataFrame(columns=["set", "kind", "files"]))
    attacks = (files[files["label"] == 1].groupby(["set", "attack"]).size().rename("files").reset_index())
    med = lambda c: {s: float(g[c].median()) for s, g in stats.groupby("set")} if len(stats) and c in stats else {}
    res = {
        "sets": summary.to_dict(orient="records"),
        "duration_shortcut": dur,
        "dropped_by_reason": drops.to_dict(orient="records"),
        "dropped_by_class": (skipped.dropna(subset=["label"]).groupby(["set", "label"]).size()
                             .rename("files").reset_index().to_dict(orient="records")) if len(skipped) else [],
        "attacks": attacks.to_dict(orient="records"),
        "audio_stats_n": {s: int(n) for s, n in stats.groupby("set").size().items()} if len(stats) else {},
        "audio_stats_median_by_class": (stats.groupby(["set", "label"])
                                        [[k for k, _ in AUDIO_PANELS if k in stats]].median()
                                        .reset_index().to_dict(orient="records")) if len(stats) else [],
        "raw_by_class": (raw.groupby(["set", "label"])[["raw_lufs", "trimmed_s", "raw_duration_s"]].median()
                         .reset_index().to_dict(orient="records")) if len(raw) else [],
        "raw_sample_rates": ({s: sorted(int(v) for v in g["raw_sr"].unique()) for s, g in raw.groupby("set")}
                             if len(raw) else {}),
        "sample": sample, "seed": seed, "figures": saved,
    }
    (out / "eda.json").write_text(json.dumps(res, indent=2, default=_json_default), encoding="utf-8")
    show = summary.drop(columns=["folder"])
    md = ["# EDA summary", "", _md_table(show), "",
          f"Duration-only EER: direction fixed on {display_name(dur['reference']) if dur['reference'] else '-'} "
          f"({'longer' if (dur['sign'] or 0) > 0 else 'shorter'} = more spoof-like). "
          "Windows: 4 s, hop 2 s, as the models see them.", ""]
    if len(drops):
        md += ["## Dropped by preprocessing", "", _md_table(drops.assign(set=drops["set"].map(display_name))), ""]
    md += ["## Figures", ""] + [f"- {f}" for f in saved]
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    log(f"wrote {len(saved)} figures, summary.csv/.md and eda.json to {out}")
    return res


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, float) and np.isnan(o):
        return None
    return str(o)
