import numpy as np
import pytest

from vdetect.data import channel as ch

SR = ch.SR


def tone(freq, sec=1.0, amp=0.3):
    t = np.arange(int(sec * SR)) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def band_energy(x, lo, hi):
    spec = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / SR)
    return spec[(f >= lo) & (f < hi)].sum()


@pytest.mark.parametrize("fn", [ch.mulaw, ch.alaw])
def test_g711_roundtrip_close_and_quantised(fn):
    x = np.linspace(-0.9, 0.9, 4001).astype(np.float32)
    y = fn(x)
    assert y.dtype == np.float32 and y.shape == x.shape
    assert np.max(np.abs(y - x)) < 0.05                 # 8-bit companding error is small
    assert len(np.unique(y)) <= 256                      # really quantised to 8 bits
    assert np.all(np.sign(y[np.abs(x) > 0.01]) == np.sign(x[np.abs(x) > 0.01]))


@pytest.mark.parametrize("codec", ch.NUMPY_CODECS)
def test_channel_removes_high_band_and_keeps_length(codec):
    x = tone(1000) + tone(6000)
    y = ch.apply_channel(x, ch.Channel(codec, None))
    assert len(y) == len(x) and y.dtype == np.float32
    assert band_energy(y, 5000, 8000) < 1e-3 * band_energy(x, 5000, 8000)
    assert band_energy(y, 800, 1200) > 0.5 * band_energy(x, 800, 1200)


def test_packet_loss_zeroes_whole_frames():
    x = np.ones(SR, dtype=np.float32)
    y = ch.packet_loss(x, SR, 0.5, np.random.default_rng(0))
    frames = y.reshape(-1, SR // 50)                     # 20 ms frames
    assert set(np.unique(frames.max(axis=1))) == {0.0, 1.0}
    assert 0.3 < (frames.max(axis=1) == 0).mean() < 0.7
    assert ch.packet_loss(x, SR, 0.0, np.random.default_rng(0)) is x


def test_add_noise_snr():
    x = tone(500, 2.0)
    y = ch.add_noise(x, 20.0, np.random.default_rng(1))
    snr = 10 * np.log10(np.mean(x ** 2) / np.mean((y - x) ** 2))
    assert abs(snr - 20.0) < 0.1


def test_augment_deterministic_and_holds_out_amr():
    a = ch.PhoneAugment(p=1.0, seed=7)
    assert "amr_nb" not in a.codecs
    x = tone(700)
    y1, p1 = a(x)
    y2, p2 = ch.PhoneAugment(p=1.0, seed=7)(x)
    assert p1 == p2 and np.array_equal(y1, y2)
    clean, params = ch.PhoneAugment(p=0.0)(x)
    assert params is None and np.array_equal(clean, x)


def test_unknown_codec_rejected():
    with pytest.raises(ValueError):
        ch.apply_channel(tone(500), ch.Channel("mp3", None))


@pytest.mark.parametrize("codec", list(ch.FFMPEG_CODECS))
def test_ffmpeg_codecs_when_available(codec):
    if codec not in ch.available_codecs():
        pytest.skip(f"ffmpeg here has no {ch.FFMPEG_CODECS[codec]}")
    x = tone(1000) + tone(6000)
    bitrate = {"opus": 12000, "amr_nb": 12200}.get(codec)
    y = ch.apply_channel(x, ch.Channel(codec, bitrate))
    assert len(y) == len(x)
    assert band_energy(y, 5000, 8000) < 1e-2 * band_energy(x, 5000, 8000)
    assert band_energy(y, 800, 1200) > 0.1 * band_energy(x, 800, 1200)
