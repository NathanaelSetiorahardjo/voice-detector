import numpy as np
import pytest

from vdetect.eval.metrics import bootstrap_eer_ci, compute_eer, threshold_at_far


def test_perfect_separation():
    eer, _ = compute_eer([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1])
    assert eer == pytest.approx(0.0, abs=1e-9)


def test_fully_inverted():
    eer, _ = compute_eer([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1])
    assert eer == pytest.approx(1.0, abs=1e-9)


def test_random_scores_near_half():
    rng = np.random.default_rng(0)
    s = rng.random(20000)
    y = rng.integers(0, 2, 20000)
    eer, _ = compute_eer(s, y)
    assert abs(eer - 0.5) < 0.02


def test_gaussian_known_eer():
    # two unit-variance Gaussians 2 apart: EER = Phi(-1) ~= 0.1587
    rng = np.random.default_rng(1)
    neg = rng.normal(0, 1, 50000)
    pos = rng.normal(2, 1, 50000)
    eer, _ = compute_eer(np.r_[neg, pos], np.r_[np.zeros(50000), np.ones(50000)])
    assert eer == pytest.approx(0.1587, abs=0.005)


def test_threshold_at_far():
    s = np.arange(100) / 100.0
    t = threshold_at_far(s, 0.05)
    assert np.mean(s > t) <= 0.05


def test_bootstrap_ci_contains_point():
    rng = np.random.default_rng(2)
    neg, pos = rng.normal(0, 1, 300), rng.normal(1.5, 1, 300)
    s, y = np.r_[neg, pos], np.r_[np.zeros(300), np.ones(300)]
    eer, _ = compute_eer(s, y)
    lo, hi = bootstrap_eer_ci(s, y, n_boot=200)
    assert lo <= eer <= hi
