import numpy as np
import pytest

from chicken_talk.calltype import call_shape, measure, note_spans

SR = 44_100


def harmonic(dur, f0=450.0, n_harm=6, noise=0.0, seed=0):
    t = np.arange(int(dur * SR)) / SR
    x = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, n_harm + 1))
    if noise:
        x = (1 - noise) * x + noise * np.random.default_rng(seed).normal(0, 1, len(t))
    env = np.minimum(1, np.minimum(t, dur - t) / 0.005)  # 5 ms ramps
    return 0.1 * x * env


def pulses(rate, n, note_s, lead=0.1, tail=0.1, **kw):
    """n notes of note_s seconds, one every 1/rate s, in faint noise."""
    total = lead + (n - 1) / rate + note_s + tail
    x = np.random.default_rng(9).normal(0, 1e-4, int(total * SR))
    for k in range(n):
        i = int((lead + k / rate) * SR)
        note = harmonic(note_s, **kw)
        x[i:i + len(note)] += note
    return x.astype("float32")


def test_note_spans_counts_pulses():
    spans = note_spans(pulses(8.0, 6, 0.05), SR)
    assert len(spans) == 6
    assert all(40 <= e - s <= 65 for s, e in spans)


def test_food_call():  # ~8 pulses/s for ~0.9 s
    s = call_shape(pulses(8.0, 8, 0.05), SR, "cluck")
    assert 7.0 < s.rate < 9.0
    assert s.kind == "food_call"


def test_single_cluck():
    assert call_shape(pulses(8.0, 1, 0.12), SR, "cluck").kind == "cluck"


def test_slow_clucks_are_plain_clucks():
    assert call_shape(pulses(2.0, 3, 0.1), SR, "cluck").kind == "cluck"


def test_gakel():  # a few long harsh syllables over ~3.6 s
    s = call_shape(pulses(1.2, 4, 0.6, noise=0.4), SR, "cluck")
    assert s.duration_s > 2.5
    assert s.kind == "gakel"


def test_contentment_trill():  # fast soft purr, ~25 pulses/s
    s = call_shape(pulses(25.0, 20, 0.015, f0=300.0), SR, "cluck")
    assert s.pulse_rate > 15
    assert s.kind == "contentment_trill"


def test_aerial_alarm():  # one noisy ~1 s scream around 1 kHz
    s = call_shape(pulses(1.0, 1, 1.0, f0=1000.0, noise=0.5), SR, "alarm")
    assert s.notes == 1
    assert s.kind == "aerial_alarm"


def test_ground_alarm():  # series of loud pulses
    s = call_shape(pulses(6.0, 6, 0.06, noise=0.5), SR, "alarm")
    assert s.kind == "ground_alarm"


def test_short_alarm_is_unclear():
    assert call_shape(pulses(1.0, 1, 0.15, noise=0.5), SR, "alarm").kind == "alarm"


def test_silence():
    s = measure(np.zeros(SR // 2, dtype="float32"), SR)
    assert s.kind == "unclear" and s.notes == 0


@pytest.mark.parametrize("noise", [0.0, 0.8])
def test_noisiness_orders_tone_and_noise(noise):
    s = measure(pulses(1.0, 1, 0.5, noise=noise), SR)
    assert (s.noisiness > 0.1) == (noise > 0.5)


def test_fused_purr_by_envelope():  # amplitude-modulated purr with no silent gaps between pulses
    t = np.arange(int(0.8 * SR)) / SR
    x = harmonic(0.8, f0=300.0) * (0.6 + 0.4 * np.sin(2 * np.pi * 25 * t))
    x = np.concatenate([np.zeros(4410), x, np.zeros(4410)]).astype("float32")
    s = call_shape(x, SR, "cluck")
    assert s.kind == "contentment_trill", s
