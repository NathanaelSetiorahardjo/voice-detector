"""Evaluation metrics. Convention: label 1 = spoof, higher score = more likely spoof."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def compute_eer(scores, labels) -> tuple[float, float]:
    """Return (eer, threshold). EER is a fraction in [0, 1].

    Uses the ROC curve and linearly interpolates the point where the false
    acceptance rate (bona fide scored as spoof, FPR) equals the false
    rejection rate (spoof scored as bona fide, 1 - TPR).
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("labels must contain both 0 (bona fide) and 1 (spoof)")
    fpr, tpr, thr = roc_curve(labels, scores, pos_label=1)
    fnr = 1.0 - tpr
    diff = fpr - fnr
    i = int(np.argmax(diff >= 0))  # first index where FPR >= FNR
    if i == 0:
        return float((fpr[0] + fnr[0]) / 2), float(thr[0])
    # linear interpolation between i-1 and i
    d0, d1 = diff[i - 1], diff[i]
    w = d0 / (d0 - d1) if d0 != d1 else 0.0
    eer = fpr[i - 1] + w * (fpr[i] - fpr[i - 1])
    t = thr[i - 1] + w * (thr[i] - thr[i - 1]) if np.isfinite(thr[i - 1]) else thr[i]
    return float(eer), float(t)


def compute_auc(scores, labels) -> float:
    return float(roc_auc_score(np.asarray(labels), np.asarray(scores)))


def threshold_at_far(bona_fide_scores, target_far: float) -> float:
    """Threshold giving at most `target_far` false alarms on bona fide scores.

    Use ONLY on the Common Voice ID calibration split (see CLAUDE.md rule 1).
    """
    s = np.sort(np.asarray(bona_fide_scores, dtype=float))
    k = int(np.ceil((1.0 - target_far) * len(s))) - 1
    k = min(max(k, 0), len(s) - 1)
    return float(s[k])


def bootstrap_eer_ci(scores, labels, n_boot: int = 1000, alpha: float = 0.05, seed: int = 0):
    """Percentile bootstrap CI for EER, resampling within each class."""
    rng = np.random.default_rng(seed)
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    pos, neg = scores[labels == 1], scores[labels == 0]
    eers = []
    for _ in range(n_boot):
        p = rng.choice(pos, len(pos), replace=True)
        n = rng.choice(neg, len(neg), replace=True)
        e, _ = compute_eer(np.r_[p, n], np.r_[np.ones(len(p)), np.zeros(len(n))])
        eers.append(e)
    lo, hi = np.quantile(eers, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)
