import numpy as np
import pytest

from chicken_talk.features import (
    N_FFT, bandwidth_hz, event_features, feature_names, repetition_rate,
)

from chicken_talk.config import BAND_HIGH_HZ, BAND_LOW_HZ

SR = 44_100


def pulse_train(rate, dur=1.0, freq=4000.0, duty=0.3, noise=0.001, seed=0):
    t = np.arange(int(dur * SR)) / SR
    gate = ((t * rate) % 1.0) < duty
    x = 0.1 * np.sin(2 * np.pi * freq * t) * gate
    x += np.random.default_rng(seed).normal(0, noise, len(t))
    return x.astype("float32")


def tone(freq=4000.0, dur=1.0, amp=0.1):
    t = np.arange(int(dur * SR)) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype("float32")


def white(dur=1.0, seed=0):
    return np.random.default_rng(seed).normal(0, 0.1, int(dur * SR)).astype("float32")


@pytest.mark.parametrize("n", [10, 300, N_FFT - 1, N_FFT, 5000, SR // 2])
def test_event_features_shape_and_finite(n):
    x = np.random.default_rng(n).normal(0, 0.1, n).astype("float32")
    f = event_features(x, SR)
    assert f.shape == (len(feature_names()),)
    assert np.isfinite(f).all()


def test_event_features_silence_finite():
    f = event_features(np.zeros(2000, dtype="float32"), SR)
    assert f.shape == (len(feature_names()),)
    assert np.isfinite(f).all()


def test_feature_names_unique():
    names = feature_names()
    assert len(names) == len(set(names))


@pytest.mark.parametrize("rate", [5.0, 15.0, 30.0])
def test_repetition_rate_recovers_pulse_rate(rate):
    assert repetition_rate(pulse_train(rate), SR) == pytest.approx(rate, rel=0.05)


def test_repetition_rate_zero_for_aperiodic():
    assert repetition_rate(white(), SR) == 0.0
    assert repetition_rate(tone(), SR) == 0.0


def test_repetition_rate_too_short():
    assert repetition_rate(np.zeros(100, dtype="float32"), SR) == 0.0


def test_bandwidth_tone_vs_noise():
    assert bandwidth_hz(tone(), SR) < 50.0
    assert bandwidth_hz(white(), SR) > 0.85 * (BAND_HIGH_HZ - BAND_LOW_HZ)  # 90% of a flat band


def test_bandwidth_silence():
    assert bandwidth_hz(np.zeros(4096), SR) == 0.0


def test_features_gain_invariant():
    x = pulse_train(15.0)
    a, b = event_features(x, SR), event_features(0.1 * x, SR)
    names = feature_names()
    mel = [i for i, n in enumerate(names) if n.startswith("mel_")]
    assert np.max(np.abs(a[mel] - b[mel])) < 1e-3
    # Every feature is effectively gain-invariant (all spectral shape / timing).
    np.testing.assert_allclose(a, b, rtol=1e-3, atol=1e-3)


def test_duration_feature_is_unpadded_length():
    names = feature_names()
    for n in (100, 500, 5000):
        f = event_features(np.random.default_rng(0).normal(0, 0.1, n).astype("float32"), SR)
        assert np.isclose(f[names.index("duration")], n / SR, rtol=1e-4)


def chirp_peeps(slope_hz_s, rate=4.0, note_s=0.2, f0=3500.0, dur=2.0, seed=0):
    """Peeps gliding at slope_hz_s, repeated `rate` times a second, in faint noise."""
    t = np.arange(int(dur * SR)) / SR
    x = np.random.default_rng(seed).normal(0, 0.0005, len(t))
    for start in np.arange(0.1, dur - note_s, 1 / rate):
        m = (t >= start) & (t < start + note_s)
        tt = t[m] - start
        x[m] += 0.1 * np.sin(2 * np.pi * (f0 * tt + 0.5 * slope_hz_s * tt ** 2))
    return x.astype("float32")


def test_note_features_rising_vs_falling():
    from chicken_talk.features import note_features

    rate, dur, slope, rising, peak = note_features(chirp_peeps(+4000), SR)
    assert slope > 2000 and rising > 0.8
    assert 3000 < peak < 4500
    assert 0.15 < dur < 0.25
    assert 3.0 < rate < 4.5
    _, _, slope, rising, _ = note_features(chirp_peeps(-4000), SR)
    assert slope < -2000 and rising < 0.2


def test_note_features_silence_and_short_input():
    from chicken_talk.features import note_features

    assert note_features(np.zeros(SR, dtype="float32"), SR)[3] in (0.0, 0.5, 1.0)  # finite, no crash
    assert len(note_features(np.zeros(100, dtype="float32"), SR)) == 5
