import importlib.util
from pathlib import Path

import numpy as np
import pytest

from chicken_talk.portable import PHONE_NFFT, hann, phone_feature_names, phone_features

SR = 44_100
ROOT = Path(__file__).resolve().parent.parent


def _build_phone():
    spec = importlib.util.spec_from_file_location("build_phone", ROOT / "scripts" / "build_phone.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_phone_features_shape_and_finite():
    rng = np.random.default_rng(0)
    for n in (10, 300, PHONE_NFFT, SR // 2, 3 * SR):
        f = phone_features(rng.normal(0, 0.05, n).astype("float32"), SR)
        assert len(f) == len(phone_feature_names()) == 79
        assert np.isfinite(f).all()
        assert f[0] == pytest.approx(n / SR)


def test_phone_features_gain_invariant_except_nothing():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 0.05, SR).astype("float32")
    a, b = phone_features(x, SR), phone_features(x * 0.1, SR)
    np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6)


def test_periodic_hann():
    w = hann(8)
    assert w[0] == 0 and w[4] == pytest.approx(1.0) and len(w) == 8


def test_model_export_matches_sklearn():
    from sklearn.ensemble import HistGradientBoostingClassifier

    bp = _build_phone()
    rng = np.random.default_rng(2)
    X = rng.normal(size=(300, 79))
    y = np.where(X[:, 0] + X[:, 5] > 0.5, "crow", np.where(X[:, 3] > 0, "cluck", "other"))
    m = HistGradientBoostingClassifier(max_iter=20, random_state=0).fit(X, y)
    mj = bp.export_model(m)
    assert mj["classes"] == ["cluck", "crow", "other"]
    for x in X[:25]:
        np.testing.assert_allclose(bp.js_predict(mj, x), m.predict_proba(x[None, :])[0], atol=1e-9)
