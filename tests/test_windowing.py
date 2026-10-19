import numpy as np

from vdetect.data.windowing import make_windows


def test_counts_10s():
    w = make_windows(np.ones(16000 * 10))
    # starts at 0,2,4,6 s -> 4 full windows ending at 10 s
    assert w.shape == (4, 64000)


def test_partial_tail_padded():
    w = make_windows(np.ones(16000 * 9))
    # starts 0,2,4 full (ends 8 s), then 6 s start padded
    assert w.shape == (4, 64000)
    assert w[-1, -16000:].sum() == 0


def test_short_audio_padded():
    w = make_windows(np.ones(16000))
    assert w.shape == (1, 64000)
    assert w[0, :16000].sum() == 16000
