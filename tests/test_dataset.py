import pandas as pd
import pytest

from chicken_talk.dataset import CLASSIFIER_LABEL, adult_recordings, categorize, chick_annotations
from chicken_talk.vocabulary import load_phrases


@pytest.mark.parametrize("title,tags,expected", [
    ("Rooster crowing", "", "crow"),
    ("Hen laying egg cackle", "", "cackle"),
    ("chickens clucking in coop", "", "cluck"),
    ("baby chicks peeping", "", "chick_peep"),
    ("hen purring dust bath", "", "contentment_trill"),
    ("Rooster tidbitting", "food-call", "food_call"),
    ("Chickens", "alarm hawk", "alarm"),
    ("Rooster in the yard", "", "crow"),
    ("Hens and rooster", "", "cluck"),
    ("Kitchen ambience", "", None),
])
def test_categorize(title, tags, expected):
    assert categorize(title, tags) == expected


def test_title_beats_description():
    assert categorize("Rooster crowing at dawn", "", "hens clucking nearby") == "crow"
    assert categorize("Farm 03", "", "a hen cackling after laying") == "cackle"


def test_classifier_labels_cover_playable_adult_categories():
    vocs = {p.vocalization for p in load_phrases().values()}
    assert set(CLASSIFIER_LABEL) <= vocs | {"alarm"}
    assert set(CLASSIFIER_LABEL.values()) == {"chick_distress", "chick_pleasure", "crow", "cackle", "alarm",
                                             "cluck"}


def test_chick_annotation_pairs(tmp_path):
    pd.DataFrame({"time": [0.0, 0.1, 0.3, 0.6], "anno": ["p", "p", "d", "d"]}).to_csv(tmp_path / "a.csv",
                                                                                     index=False)
    df = chick_annotations(tmp_path)
    assert df[["start", "end", "label"]].values.tolist() == [[0.0, 0.1, "chick_pleasure"],
                                                             [0.3, 0.6, "chick_distress"]]
    assert df["wave"].tolist() == ["a.wav", "a.wav"]


def test_chick_annotation_mismatch_raises(tmp_path):
    pd.DataFrame({"time": [0.0, 0.1], "anno": ["p", "d"]}).to_csv(tmp_path / "a.csv", index=False)
    with pytest.raises(ValueError):
        chick_annotations(tmp_path)


def test_adult_recordings_reads_metadata(tmp_path):
    d = tmp_path / "fs"
    d.mkdir()
    pd.DataFrame([{"file": "a.wav", "category": "crow"}, {"file": "b.wav", "category": ""}]).to_csv(
        d / "metadata.csv", index=False)
    df = adult_recordings({"freesound": d, "wikimedia": tmp_path / "missing"})
    assert df["file"].tolist() == ["a.wav"]
    assert df["path"].tolist() == [str(d / "a.wav")]
    assert adult_recordings({"x": tmp_path / "missing"}).empty
