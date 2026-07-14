import numpy as np
import pytest

from avatar_engine.config import LipsyncConfig
from avatar_engine.lipsync.viseme_lipsync import RealtimeVisemeLipsync


def _sine_chunk(amplitude: float, n_samples: int = 320, freq: float = 200.0, sample_rate: int = 16000) -> np.ndarray:
    t = np.arange(n_samples) / sample_rate
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_silence_produces_zero_mouth_open():
    lip = RealtimeVisemeLipsync(LipsyncConfig(gain=4.0))
    silence = np.zeros(320, dtype=np.float32)
    mouth = lip.process_chunk(silence, timestamp=0.0)
    assert mouth == pytest.approx(0.0, abs=1e-6)


def test_loud_audio_opens_mouth_more_than_quiet_audio():
    lip_quiet = RealtimeVisemeLipsync(LipsyncConfig(gain=4.0))
    lip_loud = RealtimeVisemeLipsync(LipsyncConfig(gain=4.0))

    quiet_chunk = _sine_chunk(amplitude=0.05)
    loud_chunk = _sine_chunk(amplitude=0.5)

    t = 0.0
    mouth_quiet = mouth_loud = 0.0
    for _ in range(10):
        mouth_quiet = lip_quiet.process_chunk(quiet_chunk, timestamp=t)
        mouth_loud = lip_loud.process_chunk(loud_chunk, timestamp=t)
        t += 0.02

    assert mouth_loud > mouth_quiet


def test_mouth_open_is_always_within_unit_range():
    lip = RealtimeVisemeLipsync(LipsyncConfig(gain=50.0))  # guadagno esagerato per stressare il clamping
    loud_chunk = _sine_chunk(amplitude=1.0)
    t = 0.0
    for _ in range(20):
        mouth = lip.process_chunk(loud_chunk, timestamp=t)
        assert 0.0 <= mouth <= 1.0
        t += 0.02


def test_empty_chunk_returns_zero():
    lip = RealtimeVisemeLipsync()
    mouth = lip.process_chunk(np.array([], dtype=np.float32), timestamp=0.0)
    assert mouth == pytest.approx(0.0, abs=1e-6)


def test_int16_like_samples_are_normalized():
    lip = RealtimeVisemeLipsync(LipsyncConfig(gain=4.0))
    int16_like_chunk = _sine_chunk(amplitude=1.0) * 32767.0  # ampiezza tipica PCM int16
    t = 0.0
    mouth = 0.0
    for _ in range(10):
        mouth = lip.process_chunk(int16_like_chunk, timestamp=t)
        t += 0.02
    assert 0.0 < mouth <= 1.0


def test_reset_clears_smoothing_state():
    lip = RealtimeVisemeLipsync()
    lip.process_chunk(_sine_chunk(amplitude=0.8), timestamp=0.0)
    lip.reset()
    mouth = lip.process_chunk(np.zeros(320, dtype=np.float32), timestamp=0.0)
    assert mouth == pytest.approx(0.0, abs=1e-6)
