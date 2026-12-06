import numpy as np
import pandas as pd
import pytest

from chicken_talk import classify
from chicken_talk.classify import (
    Classifier, Prediction, augment, colored_noise, fold_of, label_adult_event, label_chick_event,
    usable_classes,
)
from chicken_talk.features import FEATURE_VERSION, event_features, feature_names

SR = 44_100


@pytest.fixture
def ann():
    return pd.DataFrame([
        (1.00, 1.30, "chick_distress"),
        (1.45, 1.75, "chick_distress"),
        (2.00, 2.12, "chick_pleasure"),
        (2.30, 2.42, "chick_pleasure"),
        (2.60, 2.72, "chick_pleasure"),
        (3.00, 3.15, "chick_uncertain"),
    ], columns=["start", "end", "label"])


@pytest.mark.parametrize("start,end,expected", [
    (0.9, 1.9, "chick_distress"),    # a bout of two distress peeps
    (1.9, 2.8, "chick_pleasure"),    # three pleasure peeps
    (1.2, 2.5, "chick_distress"),    # distress 0.4 s beats pleasure 0.24 s
    (0.0, 0.9, "other"),             # no call
    (0.0, 1.03, "other"),            # 0.03 s of call at the edge: below MIN_VOCAL_OVERLAP_S
    (2.95, 3.3, None),               # mostly uncertain: dropped
    (3.5, 5.0, "other"),
])
def test_label_chick_event(ann, start, end, expected):
    assert label_chick_event(start, end, ann) == expected


def test_label_adult_event_duration_and_level():
    assert label_adult_event("crow", 2.0, 30.0) == "crow"
    assert label_adult_event("crow", 0.3, 30.0) is None  # too short to be a crow
    assert label_adult_event("cluck", 0.2, 30.0) == "cluck"
    assert label_adult_event("cluck", 0.2, 8.0) is None  # faint background bird


def test_usable_classes_needs_events_and_recordings():
    rows = ([{"wave": f"chick:{i % 4}", "source": "chick", "variant": 0, "label": "chick_distress"} for i in range(40)]
            + [{"wave": "adult:one.wav", "source": "adult", "variant": 0, "label": "crow"} for _ in range(40)]
            + [{"wave": f"adult:{i}.wav", "source": "adult", "variant": 0, "label": "cackle"} for i in range(5)]
            + [{"wave": f"negative:{i}", "source": "negative", "variant": v, "label": "other"}
               for i in range(30) for v in range(2)])
    assert usable_classes(pd.DataFrame(rows)) == ["chick_distress", "other"]  # crow: 1 recording, cackle: 5 events


def test_fold_of_holds_out_each_chick_recording():
    groups = np.array(["chick:a", "chick:b", "chick:c", "chick:d", "negative:x", "chick:a", "adult:y"])
    f = fold_of(groups, 4)
    assert len({f[0], f[1], f[2], f[3]}) == 4
    assert f[0] == f[5]
    assert f.max() < 4


@pytest.mark.parametrize("kind", ["white", "pink", "brown", "hum"])
def test_colored_noise_unit_rms(kind):
    x = colored_noise(SR // 2, SR, kind, np.random.default_rng(1))
    assert x.dtype == np.float32
    assert len(x) == SR // 2
    assert np.sqrt(np.mean(x.astype(float) ** 2)) == pytest.approx(1.0, rel=1e-3)


def test_colored_noise_spectral_tilt():
    rng = np.random.default_rng(0)
    n = SR

    def low_frac(x):
        p = np.abs(np.fft.rfft(x)) ** 2
        f = np.fft.rfftfreq(len(x), 1 / SR)
        return p[f < 500].sum() / p.sum()

    w, p, b = (low_frac(colored_noise(n, SR, k, rng)) for k in ("white", "pink", "brown"))
    assert w < p < b


def _full_scale():
    t = np.arange(SR) / SR
    return np.sin(2 * np.pi * 4000 * t).astype("float32")


@pytest.mark.parametrize("seed", range(10))
def test_augment_never_clips(seed):
    out = augment(_full_scale(), SR, np.random.default_rng(seed))
    assert np.abs(out).max() <= np.float32(0.99)
    assert out.dtype == np.float32


def test_augment_reproducible_and_changes_signal():
    x = _full_scale() * 0.3
    a = augment(x, SR, np.random.default_rng(42))
    b = augment(x, SR, np.random.default_rng(42))
    c = augment(x, SR, np.random.default_rng(43))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    assert a.shape == x.shape
    assert not np.allclose(a, x)


# -- Classifier against a tiny model in tmp_path (never touches data/) ---------------


def _tiny_model_path(tmp_path, feature_version=FEATURE_VERSION):
    import joblib
    from sklearn.linear_model import LogisticRegression

    t = np.arange(int(0.3 * SR)) / SR
    rng = np.random.default_rng(0)
    X, y = [], []
    for i in range(6):
        X.append(event_features((0.1 * np.sin(2 * np.pi * (3000 + 200 * i) * t)).astype("float32"), SR))
        y.append("chick_distress")
        X.append(event_features(rng.normal(0, 0.1, len(t)).astype("float32"), SR))
        y.append("other")
    model = LogisticRegression(max_iter=2000).fit(np.array(X), y)
    path = tmp_path / "model.joblib"
    joblib.dump({"model": model, "meta": {"feature_version": feature_version,
                                          "feature_names": feature_names(),
                                          "classes": list(model.classes_)}}, path)
    return path


def test_classifier_predict(tmp_path):
    clf = Classifier(_tiny_model_path(tmp_path))
    t = np.arange(int(0.3 * SR)) / SR
    pred = clf.predict((0.1 * np.sin(2 * np.pi * 3500 * t)).astype("float32"), SR)
    assert isinstance(pred, Prediction)
    assert pred.label in classify.CLASSES
    assert set(pred.probabilities) == {"chick_distress", "other"}
    assert sum(pred.probabilities.values()) == pytest.approx(1.0)
    assert pred.confidence == max(pred.probabilities.values())
    assert pred.label == "chick_distress"


def test_classifier_missing_model(tmp_path):
    with pytest.raises(FileNotFoundError):
        Classifier(tmp_path / "nope.joblib")


def test_classifier_rejects_old_features(tmp_path):
    with pytest.raises(RuntimeError):
        Classifier(_tiny_model_path(tmp_path, feature_version=FEATURE_VERSION - 1))


@pytest.mark.parametrize("rt60", [0.2, 0.5, 0.8])
def test_room_impulse_response_decay(rt60):
    from chicken_talk.classify import room_impulse_response

    sr = 44_100
    h = room_impulse_response(sr, rt60, np.random.default_rng(0)).astype(float)
    assert np.isclose(np.sum(h ** 2), 1.0, atol=1e-4)
    assert abs(h[0]) == np.abs(h).max()  # direct sound is the strongest tap
    # Schroeder backward integration: energy decay curve; fit -5..-25 dB, extrapolate to -60.
    edc = 10 * np.log10(np.cumsum((h[1:] ** 2)[::-1])[::-1] / np.sum(h[1:] ** 2))
    t = np.arange(len(edc)) / sr
    sel = (edc <= -5) & (edc >= -25)
    slope = np.polyfit(t[sel], edc[sel], 1)[0]
    assert abs(-60 / slope - rt60) / rt60 < 0.25
