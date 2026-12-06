import pandas as pd
import pytest

from chicken_talk.dataset import CLASSIFIER_LABEL, adult_recordings, categorize, chick_annotations, not_chicken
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


@pytest.mark.parametrize("title,tags,description", [
    ("Chicken Scream - Roar", "chicken creature dinosaur hen roar", ""),   # monster sound effect
    ("animals-pig-hens", "hen pig rooster", ""),                           # other animals
    ("Rubber Chicken 1.wav", "chicken rubber squeak toy", ""),
    ("Chicken imitation", "chicken cluck imitation male", ""),
    ("Pan Frying Chicken", "chicken cooking kitchen sizzle", ""),
    ("Fowl - Turkey; Hen Clucks", "hen poultry turkey", ""),
    ("Chickens_And_Ducks_01", "chicken duck", ""),
    ("rooster slown 10 times", "rooster", ""),
    ("Hen", "hen field-recording", "single hen, with blackbirds and pigeons in background"),
    ("Chicken.aif", "chicken", "Imitation of a chicken sound"),
])
def test_not_chicken_rejects_fakes_and_other_animals(title, tags, description):
    assert not_chicken(title, tags, description)
    assert categorize(title, tags, description) is None


@pytest.mark.parametrize("title,tags,description", [
    ("Rooster crowing", "rooster farm", ""),
    ("Two Chickens \"Talking\"", "chicken", ""),
    ("Voice of Poland chicken", "", ""),
    ("Chicken Single Alarm Call", "chicken alarm", "one of our chickens after she spotted a cat in our garden"),
    ("Cocorico", "cock", 'Sound Engineer: X <a href="https://freesound.org/people/x/">link</a>'),
    ("Chicken Cackling", "cackle egg", "This is a sound effect of one of the chickens on my farm."),
    ("Chicken.wav", "chicken farm", "High pitched aggravated chicken."),
    ("Hens", "hen", "Cornish hens, crossbred with broilers as a meat bird today."),
])
def test_not_chicken_keeps_real_chickens(title, tags, description):
    assert not not_chicken(title, tags, description)
    assert categorize(title, tags, description) is not None


def test_adult_recordings_drops_stale_non_chicken_rows(tmp_path):
    """Metadata written before a filter change can't put a pig into training or playback."""
    pd.DataFrame([{"file": "a.wav", "title": "Rooster", "tags": "rooster", "category": "crow"},
                  {"file": "b.wav", "title": "pig and hens", "tags": "hen pig", "category": "cluck"}]).to_csv(
        tmp_path / "metadata.csv", index=False)
    assert adult_recordings({"freesound": tmp_path})["file"].tolist() == ["a.wav"]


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
