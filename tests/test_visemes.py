import numpy as np

from avatar_module.lipsync import VisemeMapper


def make_tone(freq: float, sample_rate: int = 16000, ms: int = 40, amp: float = 0.5):
    n = int(sample_rate * ms / 1000)
    t = np.arange(n) / sample_rate
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_silence_produces_no_shapes():
    mapper = VisemeMapper()
    shapes = mapper.process(np.zeros(640, dtype=np.float32))
    assert shapes == {} or shapes.get("jawOpen", 0.0) < 0.05
    assert not mapper.is_speech({})


def test_loud_tone_opens_jaw():
    mapper = VisemeMapper()
    shapes = {}
    for _ in range(5):  # lascia adattare il peak tracker
        shapes = mapper.process(make_tone(220))
    assert shapes.get("jawOpen", 0.0) > 0.1
    assert mapper.is_speech(shapes)


def test_low_frequency_maps_to_rounded_vowel():
    mapper = VisemeMapper()
    shapes = {}
    for _ in range(5):
        shapes = mapper.process(make_tone(200))
    assert "mouthFunnel" in shapes


def test_high_frequency_maps_to_stretched():
    mapper = VisemeMapper()
    shapes = {}
    for _ in range(5):
        shapes = mapper.process(make_tone(2500))
    assert "mouthStretchLeft" in shapes


def test_int16_input_accepted():
    mapper = VisemeMapper()
    pcm = (make_tone(300) * 32767).astype(np.int16)
    shapes = mapper.process(pcm)
    assert isinstance(shapes, dict)


def test_release_decays_after_speech():
    mapper = VisemeMapper()
    for _ in range(5):
        mapper.process(make_tone(220))
    for _ in range(30):
        shapes = mapper.silence()
    assert shapes == {}
