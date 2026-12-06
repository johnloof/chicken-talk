import pytest

from chicken_talk.calltype import CallShape
from chicken_talk.classify import Prediction
from chicken_talk.interpret import (
    DISTRESS_MIN_EVENTS, LABEL_TO_PHRASE, MIN_CONFIDENCE, WELFARE, Context, interpret,
)
from chicken_talk.vocabulary import load_phrases


@pytest.fixture(scope="module")
def phrases():
    return load_phrases()


def pred(label, conf=0.9):
    return Prediction(label, conf, {label: conf, "other": 1 - conf})


def shape(kind):
    return CallShape(kind, 3, 50.0, 50.0, 70.0, 8.0, 0.0, 0.9, 0.1)


def test_every_mapped_phrase_exists(phrases):
    from chicken_talk.interpret import KIND_TO_PHRASE

    for pid in list(LABEL_TO_PHRASE.values()) + list(KIND_TO_PHRASE.values()):
        assert pid in phrases, pid


@pytest.mark.parametrize("label,pid", [
    ("chick_distress", "chick_distress"), ("chick_pleasure", "chick_pleasure"),
    ("crow", "crow"), ("cackle", "egg_song"), ("cluck", "cluck"),
])
def test_direct_labels(phrases, label, pid):
    r = interpret(pred(label), phrases)
    assert r.phrase.id == pid
    assert not r.tentative
    assert r.phrase.english in r.text


def test_low_confidence_is_unsure(phrases):
    r = interpret(pred("crow", MIN_CONFIDENCE - 0.01), phrases)
    assert r.phrase is None
    assert r.text.startswith("(unsure")


def test_other_is_not_chicken(phrases):
    r = interpret(pred("other"), phrases)
    assert r.phrase is None and r.text == "(no recognised chicken call)"


@pytest.mark.parametrize("kind,pid,welfare", [
    ("food_call", "food_call", ""),
    ("contentment_trill", "contentment_trill", ""),
    ("gakel", "gakel", WELFARE["gakel"]),
    ("cluck", "cluck", ""),
])
def test_cluck_kinds(phrases, kind, pid, welfare):
    r = interpret(pred("cluck"), phrases, shape(kind))
    assert r.phrase.id == pid
    assert r.tentative == (pid != "cluck")
    assert r.welfare == welfare


@pytest.mark.parametrize("kind,pid", [
    ("aerial_alarm", "aerial_alarm"), ("ground_alarm", "ground_alarm"), ("alarm", "ground_alarm"),
])
def test_alarm_kinds_always_have_welfare(phrases, kind, pid):
    r = interpret(pred("alarm"), phrases, shape(kind))
    assert r.phrase.id == pid and r.tentative
    assert r.welfare


def test_alarm_without_shape(phrases):
    r = interpret(pred("alarm"), phrases)
    assert r.phrase.id == "ground_alarm" and r.tentative and r.welfare
    assert "unclear" in r.note


def test_shape_ignored_for_other_labels(phrases):
    assert interpret(pred("crow"), phrases, shape("food_call")).phrase.id == "crow"


def test_answering_the_app(phrases):
    ctx = Context()
    ctx.said("cluck", start=10.0, duration=1.0)
    assert "answering" in interpret(pred("cluck"), phrases, shape("cluck"), context=ctx, start=13.0).note
    assert interpret(pred("cluck"), phrases, shape("cluck"), context=ctx, start=30.0).note == ""
    ctx.said("crow", start=40.0, duration=2.5)
    assert "crow" in interpret(pred("crow"), phrases, context=ctx, start=44.0).note


def test_repeated_chick_distress_notice(phrases):
    ctx = Context()
    notices = [interpret(pred("chick_distress"), phrases, context=ctx, start=float(t)).welfare
               for t in range(0, 40, 2)]
    first = next(i for i, w in enumerate(notices) if w)
    assert first == DISTRESS_MIN_EVENTS - 1
    assert sum(bool(w) for w in notices) == 1  # not repeated every bout
    # isolated distress calls don't trigger it
    ctx2 = Context()
    assert not any(interpret(pred("chick_distress"), phrases, context=ctx2, start=float(t)).welfare
                   for t in range(0, 600, 30))
