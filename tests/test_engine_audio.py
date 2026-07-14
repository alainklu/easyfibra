import numpy as np
import pytest

from avatar_module.engine import _resample_linear


def test_resample_identity():
    pcm = np.random.default_rng(0).normal(0, 0.3, 1600).astype(np.float32)
    out = _resample_linear(pcm, 16000, 16000)
    assert out is pcm


def test_resample_ratio():
    pcm = np.zeros(22050, dtype=np.float32)  # 1 secondo a 22050 Hz
    out = _resample_linear(pcm, 22050, 16000)
    assert out.size == 16000
    assert out.dtype == np.float32


def test_resample_preserves_tone():
    rate_in, rate_out = 22050, 16000
    t_in = np.arange(rate_in) / rate_in
    tone = np.sin(2 * np.pi * 440 * t_in).astype(np.float32)
    out = _resample_linear(tone, rate_in, rate_out)
    spectrum = np.abs(np.fft.rfft(out))
    freqs = np.fft.rfftfreq(out.size, d=1.0 / rate_out)
    peak = freqs[np.argmax(spectrum)]
    assert peak == pytest.approx(440, abs=2)


def test_resample_empty():
    out = _resample_linear(np.zeros(0, dtype=np.float32), 22050, 16000)
    assert out.size == 0
