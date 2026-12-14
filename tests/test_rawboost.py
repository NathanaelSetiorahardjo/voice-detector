import numpy as np
import pytest

from vdetect.data.rawboost import ALGOS, Chain, RawBoost, RawBoostParams, _notch_coeffs

SR = 16000


def speechy(sec=4.0, seed=0):
    r = np.random.default_rng(seed)
    t = np.arange(int(sec * SR)) / SR
    x = 0.3 * np.sin(2 * np.pi * 140 * t) * (1 + np.sin(2 * np.pi * 4 * t)) / 2
    return (x + 0.01 * r.standard_normal(len(t))).astype(np.float32)


@pytest.mark.parametrize("algo", sorted(ALGOS) + [8])
def test_every_algo_keeps_length_and_is_finite(algo):
    x = speechy()
    y, info = RawBoost(algo)(x, rng=np.random.default_rng(1))
    assert y.shape == x.shape and y.dtype == np.float32 and np.isfinite(y).all()
    assert info == {"rawboost": algo}
    assert not np.allclose(y, x)
    if algo in (1, 2, 5, 8):  # LnL/ISD end with the reference's normWav: peak never above 1
        assert np.abs(y).max() <= 1.0 + 1e-6


def test_reproducible_with_rng_and_varies_without():
    x = speechy()
    a, _ = RawBoost(5)(x, rng=np.random.default_rng([0, 3, 7]))
    b, _ = RawBoost(5)(x, rng=np.random.default_rng([0, 3, 7]))
    c, _ = RawBoost(5)(x, rng=np.random.default_rng([0, 4, 7]))
    assert np.array_equal(a, b) and not np.allclose(a, c)


def test_ssi_snr_in_range():
    x = speechy().astype(np.float64)
    y, _ = RawBoost(3)(x, rng=np.random.default_rng(2))
    noise = y - x
    snr = 20 * np.log10(np.linalg.norm(x) / np.linalg.norm(noise))
    p = RawBoostParams()
    assert p.SNRmin - 0.5 <= snr <= p.SNRmax + 0.5


def test_notch_filter_is_normalised_to_unit_peak_gain():
    from scipy import signal
    b = _notch_coeffs(np.random.default_rng(0), RawBoostParams(), 0.0, 0.0, SR)
    _, h = signal.freqz(b, 1, fs=SR)
    assert np.abs(h).max() == pytest.approx(1.0, rel=1e-6)


def test_silence_does_not_crash():
    y, _ = RawBoost(4)(np.zeros(SR, np.float32), rng=np.random.default_rng(0))
    assert np.isfinite(y).all()


def test_bad_algo():
    with pytest.raises(ValueError):
        RawBoost(9)


def test_chain_applies_in_order_and_merges_info():
    calls = []

    def a(x, sr=SR, rng=None):
        calls.append("a")
        return x + 1, {"a": 1}

    def b(x, sr=SR, rng=None):
        calls.append("b")
        return x * 2, None

    y, info = Chain(a, None, b)(np.zeros(3, np.float32), rng=np.random.default_rng(0))
    assert calls == ["a", "b"] and list(y) == [2, 2, 2] and info == {"a": 1}


def test_lnl_repeated_product_matches_np_power():
    """LnL builds x^k by repeated products (2x faster); the output must equal the np.power form."""
    import numpy as np
    from vdetect.data import rawboost as rb

    def lnl_power(x, r, p, fs=rb.SR):
        y = np.zeros_like(x)
        minG, maxG = p.minG, p.maxG
        for i in range(p.N_f):
            if i == 1:
                minG, maxG = p.minG - p.minBiasLinNonLin, p.maxG - p.maxBiasLinNonLin
            y = y + rb._fir(np.power(x, i + 1), rb._notch_coeffs(r, p, minG, maxG, fs))
        return rb._norm(y - y.mean(), always=False)

    p = rb.RawBoostParams()
    for seed in range(5):
        x = np.random.default_rng(100 + seed).standard_normal(32000) * 0.1
        a = rb.lnl_convolutive(x, np.random.default_rng(seed), p)
        b = lnl_power(x, np.random.default_rng(seed), p)
        assert np.allclose(a, b, rtol=0, atol=1e-12)
