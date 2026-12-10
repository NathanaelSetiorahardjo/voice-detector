"""E3 / E4 fusion: a small MLP on precomputed, frozen features (two-stage fusion, CLAUDE.md).

Inputs per 4 s window (blocks, concatenated in this order):
  e2   acoustic embedding of the frozen E2 / E2-frozen model (vdetect.fusion.embeddings), 160 values
  enc  frozen Whisper encoder output, mean + std pooled over the window's frames (2 x d_model)
  dec  Whisper greedy-decode statistics (DEC_COLS: log-prob, entropy, n_tokens, no_speech_prob)
Experiments: E3 = e2 + enc, E4 = e2 + enc + dec, control "<acoustic>-mlp" = e2 alone (same head,
same data, same training: separates the effect of Whisper features from re-training a head).

Training data: ASVspoof 2019 LA DEV, not train. The acoustic model was fitted on LA train, so its
embeddings there are over-confident and a head trained on them learns to ignore Whisper (standard
stacking practice: fit the second stage on data the first stage did not train on). DEV is split
once, file-stratified by label with a fixed seed, into a fit part and a validation part (early
stopping). The same split for every seed and experiment. Test sets are never touched (hard rule 1).

Normalisation (CLAUDE.md: "z-normalised per language using bona fide training speech"): every block
is z-normalised with mean/std over the BONA FIDE windows of the fit part (all English here). The
statistics are stored in the checkpoint, so scoring a new set needs nothing else.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from vdetect.asr.whisper_features import load_features
from vdetect.fusion.embeddings import load_embeddings

BLOCKS = ("e2", "enc", "dec")


class FusionMLP(nn.Module):
    """(B, in_dim) normalised features -> (B,) logits, higher = spoof."""

    def __init__(self, in_dim: int, hidden: int = 256, dropout: float = 0.3,
                 in_dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(in_dropout), nn.Linear(in_dim, hidden), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, hidden // 2), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(hidden // 2, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def load_fusion_inputs(blocks, whisper_dir=None, emb_dir=None) -> dict:
    """Load and align the precomputed features of one split.

    -> {"x": {block: float32 array (n_windows, d)}, "label", "file_idx", "win_idx", "meta"}.
    Raises if the two feature sets were made from different manifests or windowing, or if `dec`
    is asked for but the Whisper features were extracted without decoding (--no-decode).
    """
    blocks = list(blocks)
    unknown = set(blocks) - set(BLOCKS)
    if unknown or not blocks:
        raise ValueError(f"blocks must be a non-empty subset of {BLOCKS}, got {blocks}")
    src, x = {}, {}
    if "e2" in blocks:
        if emb_dir is None:
            raise ValueError("block e2 needs emb_dir")
        src["e2"] = load_embeddings(emb_dir)
        x["e2"] = src["e2"]["emb"].astype(np.float32)
    if {"enc", "dec"} & set(blocks):
        if whisper_dir is None:
            raise ValueError("blocks enc/dec need whisper_dir")
        w = src["whisper"] = load_features(whisper_dir)
        if "dec" in blocks and w["meta"].get("decode") is False:
            raise ValueError(f"{whisper_dir} was extracted with --no-decode (encoder only): E4 "
                             "needs full Whisper features")
        if "enc" in blocks:
            x["enc"] = w["enc"].astype(np.float32)  # stored as float16 on Drive
        if "dec" in blocks:
            x["dec"] = w["dec"].astype(np.float32)
    first = next(iter(src.values()))
    for name, s in src.items():
        for key in ("manifest_sha256", "window_sec", "hop_sec", "n_files"):
            if s["meta"].get(key) != first["meta"].get(key):
                raise ValueError(f"features do not match ({key}): {name} has "
                                 f"{s['meta'].get(key)}, other has {first['meta'].get(key)}")
        for key in ("file_idx", "win_idx", "label"):
            if not np.array_equal(s[key], first[key]):
                raise ValueError(f"features are not aligned window by window ({key} differs)")
    for b, a in x.items():
        if not np.isfinite(a).all():
            raise ValueError(f"block {b} has non-finite values")
    return {"x": {b: x[b] for b in blocks}, "label": first["label"].astype(np.int64),
            "file_idx": first["file_idx"].astype(np.int64),
            "win_idx": first["win_idx"].astype(np.int64),
            "meta": {k: s["meta"] for k, s in src.items()}}


def split_files(file_labels: np.ndarray, val_frac: float = 0.2, seed: int = 0):
    """Fixed label-stratified file split -> (fit_files, val_files), sorted file indices."""
    rng = np.random.default_rng(seed)
    fit, val = [], []
    for lab in np.unique(file_labels):
        idx = np.flatnonzero(file_labels == lab)
        rng.shuffle(idx)
        n_val = max(1, int(round(len(idx) * val_frac)))
        val.append(idx[:n_val]), fit.append(idx[n_val:])
    return np.sort(np.concatenate(fit)), np.sort(np.concatenate(val))


def file_labels(data: dict) -> np.ndarray:
    n = int(data["file_idx"].max()) + 1
    lab = np.full(n, -1, dtype=np.int64)
    lab[data["file_idx"]] = data["label"]
    return lab


def fit_normaliser(x: dict, label: np.ndarray) -> dict:
    """Per-block mean/std over the bona fide windows (label 0) of the fit data."""
    bona = label == 0
    if not bona.any():
        raise ValueError("no bona fide windows to normalise with")
    out = {}
    for b, a in x.items():
        mu = a[bona].mean(0)
        sd = a[bona].std(0)
        sd = np.where(sd < 1e-6, 1.0, sd)  # constant columns (e.g. n_tokens all 0) stay finite
        out[b] = {"mean": mu.astype(np.float32).tolist(), "std": sd.astype(np.float32).tolist()}
    return out


def apply_normaliser(x: dict, norm: dict, blocks) -> np.ndarray:
    parts = []
    for b in blocks:
        mu = np.asarray(norm[b]["mean"], dtype=np.float32)
        sd = np.asarray(norm[b]["std"], dtype=np.float32)
        if x[b].shape[1] != len(mu):
            raise ValueError(f"block {b}: {x[b].shape[1]} values, normaliser has {len(mu)}")
        parts.append((x[b] - mu) / sd)
    return np.ascontiguousarray(np.hstack(parts), dtype=np.float32)


def select_windows(data: dict, files: np.ndarray) -> dict:
    """Windows of the given files, file_idx renumbered 0..len(files)-1 (file_scores needs it)."""
    keep = np.isin(data["file_idx"], files)
    remap = np.full(int(data["file_idx"].max()) + 1, -1, dtype=np.int64)
    remap[files] = np.arange(len(files))
    return {"x": {b: a[keep] for b, a in data["x"].items()}, "label": data["label"][keep],
            "file_idx": remap[data["file_idx"][keep]], "orig_file_idx": data["file_idx"][keep]}


class FeatureTrainSet(Dataset):
    """(features, label) per window; the API vdetect.train.fit expects from a train set."""

    def __init__(self, x: np.ndarray, label: np.ndarray):
        self.x, self.y = torch.from_numpy(x), torch.from_numpy(np.asarray(label, dtype=np.int64))

    def set_epoch(self, epoch: int) -> None:  # no random crops: nothing depends on the epoch
        pass

    def labels(self) -> np.ndarray:
        return self.y.numpy()

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], int(self.y[i])


class FeatureEvalSet(Dataset):
    """(features, label, file index) per window; what vdetect.train.score_windows expects."""

    def __init__(self, x: np.ndarray, label: np.ndarray, file_idx: np.ndarray):
        self.x = torch.from_numpy(x)
        self.y = np.asarray(label, dtype=np.int64)
        self.f = np.asarray(file_idx, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], int(self.y[i]), int(self.f[i])


def build_fusion(ck: dict) -> tuple[FusionMLP, dict]:
    """Model + fusion settings from a checkpoint written by scripts/train_fusion.py."""
    fcfg = ck["config"]["fusion"]
    m = FusionMLP(fcfg["in_dim"], **ck["config"].get("mlp", {}))
    m.load_state_dict(ck["model"])
    return m.eval(), fcfg


def fused_name(template: str, acoustic: str) -> str:
    """Experiment name of a fusion run on a given acoustic model, so runs on different acoustic
    models are never reported under one name: "E3" on E2 -> "E3", on E2-frozen -> "E3-frozen",
    on E2-phone -> "E3-phone"; "{acoustic}-mlp" (control) on E2-frozen -> "E2-frozen-mlp"."""
    if "{acoustic}" in template:
        return template.format(acoustic=acoustic)
    if acoustic.startswith("E2"):
        return template + acoustic[2:]
    return f"{template}-{acoustic}"
