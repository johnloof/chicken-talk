import pytest

from chicken_talk.config import CHICK_DIR
from chicken_talk.vocabulary import load_phrases


def test_phrases_load():
    phrases = load_phrases()
    assert {"cluck", "crow", "chick_distress", "chick_pleasure"} <= set(phrases)
    # Sounds that frighten or provoke the flock (hens, rooster, chicks) need confirmation.
    for pid in ("crow", "aerial_alarm", "ground_alarm", "distress_squawk", "chick_distress"):
        assert phrases[pid].playback_caution and phrases[pid].warning, pid
    assert not phrases["cluck"].playback_caution
    assert all(p.evidence in {"strong", "moderate", "anecdotal"} for p in phrases.values())


@pytest.mark.skipif(not CHICK_DIR.exists(), reason="run scripts/fetch_zenodo.py first")
def test_chick_dataset_loads():
    from chicken_talk.dataset import chick_annotations

    df = chick_annotations()
    assert df["wave"].nunique() == 4
    assert df["label"].value_counts().to_dict() == {"chick_distress": 1944, "chick_pleasure": 819,
                                                    "chick_uncertain": 250}
    assert (df["duration"] > 0).all()
