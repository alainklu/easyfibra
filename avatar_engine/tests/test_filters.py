import math

from avatar_engine.animation.filters import OneEuroFilter, OneEuroFilter2D, clamp


def test_clamp_bounds():
    assert clamp(5, 0, 10) == 5
    assert clamp(-5, 0, 10) == 0
    assert clamp(15, 0, 10) == 10


def test_one_euro_filter_reduces_high_frequency_noise():
    filt = OneEuroFilter(min_cutoff=1.0, beta=0.0, d_cutoff=1.0)
    dt = 1.0 / 60.0
    t = 0.0
    outputs = []
    for i in range(200):
        noisy = 5.0 + (1.0 if i % 2 == 0 else -1.0)  # rumore ad alta frequenza attorno a 5.0
        outputs.append(filt.filter(noisy, t))
        t += dt

    # Il filtro deve convergere vicino al valore medio del segnale (5.0),
    # attenuando significativamente l'oscillazione +-1.0 del rumore.
    tail = outputs[-20:]
    mean_tail = sum(tail) / len(tail)
    assert math.isclose(mean_tail, 5.0, abs_tol=0.5)
    spread = max(tail) - min(tail)
    assert spread < 1.0  # molto meno dell'ampiezza di rumore originale (2.0)


def test_one_euro_filter_tracks_step_change_eventually():
    filt = OneEuroFilter(min_cutoff=1.0, beta=0.5, d_cutoff=1.0)
    t = 0.0
    dt = 1.0 / 60.0
    for _ in range(120):
        value = filt.filter(0.0, t)
        t += dt
    assert math.isclose(value, 0.0, abs_tol=0.05)

    for _ in range(120):
        value = filt.filter(10.0, t)
        t += dt
    assert math.isclose(value, 10.0, abs_tol=0.5)


def test_one_euro_filter_reset_clears_state():
    filt = OneEuroFilter()
    filt.filter(10.0, 0.0)
    filt.filter(10.0, 1.0 / 60.0)
    filt.reset()
    # dopo il reset il primo valore osservato deve passare quasi invariato
    result = filt.filter(3.0, 0.0)
    assert math.isclose(result, 3.0, abs_tol=1e-6)


def test_one_euro_filter_2d_filters_both_axes_independently():
    filt = OneEuroFilter2D(min_cutoff=1.0, beta=0.0)
    x, y = filt.filter(1.0, -1.0, 0.0)
    assert math.isclose(x, 1.0, abs_tol=1e-6)
    assert math.isclose(y, -1.0, abs_tol=1e-6)
