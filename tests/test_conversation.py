"""Conversation policy: settings validation and the pure reply-decision logic.

No audio, threads or files: ConversationPolicy is driven with explicit `now` values.
"""

import random

import pytest

from chicken_talk.conversation import (CACKLE_REPLIES, CHICK_PLEASURE_REPLIES, CROW_REPLIES, OPEN_AFTER_S,
                                       ConversationPolicy, ConversationSettings, Reply)

T0 = 1_700_000_000.0

# label -> phrase_id as interpret.py produces them
PHRASE_OF = {"cluck": "cluck", "chick_distress": "chick_distress", "chick_pleasure": "chick_pleasure",
             "crow": "crow", "cackle": "egg_song", "alarm": "ground_alarm", "other": None}


def heard(id="h1", label="cluck", **kw):
    ev = {"type": "heard", "id": id, "label": label, "phrase_id": PHRASE_OF.get(label),
          "confidence": 0.95, "unsure": False, "own_playback": False, "welfare": None}
    ev.update(kw)
    return ev


def policy(playable=None, **settings):
    min_gap = settings.pop("min_gap_s", 15.0)
    kw = {} if playable is None else {"playable": lambda pid: pid in playable}
    return ConversationPolicy(ConversationSettings(**settings), started_at=T0, min_gap_s=min_gap,
                              rng=random.Random(0), **kw)


# -- settings ---------------------------------------------------------------------------


def test_default_settings_are_valid_and_safe():
    s = ConversationSettings()
    s.validate()
    assert s.crow_reply == "none" and s.cackle_reply == "none" and s.chick_pleasure_reply == "none"
    assert s.open_with == "cluck"
    assert not s.needs_confirmation


@pytest.mark.parametrize("bad", [
    {"crow_reply": "loud"},
    {"cackle_reply": "crow"},
    {"chick_pleasure_reply": "chick_distress"},
    {"volume": 0.0},
    {"volume": -0.1},
    {"volume": 0.81},
    {"min_delay_s": -0.1},
    {"min_delay_s": 3.0, "max_delay_s": 2.0},
    {"max_delay_s": 10.5},
    {"max_replies": 0},
    {"max_replies": 201},
    {"max_minutes": 0.4},
    {"max_minutes": 121},
    {"open_with": "song"},
    {"open_with": "crow"},
])
def test_validate_rejects_bad_fields(bad):
    with pytest.raises(ValueError):
        ConversationSettings(**bad).validate()


def test_validate_respects_max_volume_argument():
    ConversationSettings(volume=0.5).validate(max_volume=0.5)
    with pytest.raises(ValueError):
        ConversationSettings(volume=0.5).validate(max_volume=0.4)


@pytest.mark.parametrize("ok", [
    {"volume": 0.8}, {"min_delay_s": 0.0, "max_delay_s": 0.0}, {"max_delay_s": 10.0},
    {"max_replies": 1}, {"max_replies": 200}, {"max_minutes": 0.5}, {"max_minutes": 120},
    {"open_with": "none"},
] + [{"crow_reply": c} for c in CROW_REPLIES] + [{"cackle_reply": c} for c in CACKLE_REPLIES]
  + [{"chick_pleasure_reply": c} for c in CHICK_PLEASURE_REPLIES])
def test_validate_accepts_boundaries(ok):
    ConversationSettings(**ok).validate()


def test_needs_confirmation_only_for_crowing_back():
    assert ConversationSettings(crow_reply="crow").needs_confirmation
    assert not ConversationSettings(crow_reply="none").needs_confirmation
    assert not ConversationSettings(cackle_reply="egg_song", chick_pleasure_reply="brooding_cluck").needs_confirmation


def test_to_dict_round_trips():
    s = ConversationSettings(volume=0.3, max_replies=5, crow_reply="crow")
    assert ConversationSettings(**s.to_dict()) == s


# -- decide -----------------------------------------------------------------------------


def test_cluck_gets_a_cluck_back():
    p = policy(min_delay_s=0.8, max_delay_s=2.0)
    r = p.decide(heard("h7", "cluck"), T0 + 1)
    assert isinstance(r, Reply)
    assert r.phrase_id == "cluck"
    assert r.in_reply_to == "h7"
    assert r.seconds is None
    assert 0.8 <= r.delay_s <= 2.0
    assert p.pending is r


def test_contentment_trill_gets_a_cluck():
    r = policy().decide(heard("h1", "cluck", phrase_id="contentment_trill"), T0 + 1)
    assert r.phrase_id == "cluck"


def test_chick_distress_gets_brooding_cluck_when_playable():
    p = policy(playable={"cluck", "brooding_cluck"})
    assert p.decide(heard("h1", "chick_distress"), T0 + 1).phrase_id == "brooding_cluck"


def test_chick_distress_falls_back_to_cluck():
    p = policy(playable={"cluck"})
    assert p.decide(heard("h1", "chick_distress"), T0 + 1).phrase_id == "cluck"


def test_nothing_playable_means_no_reply():
    p = policy(playable=set())
    assert p.decide(heard("h1", "chick_distress"), T0 + 1) is None
    assert p.decide(heard("h2", "cluck"), T0 + 1) is None
    assert p.pending is None


@pytest.mark.parametrize("choice, expected", [("none", None), ("brooding_cluck", "brooding_cluck")])
def test_chick_pleasure_reply_option(choice, expected):
    r = policy(chick_pleasure_reply=choice).decide(heard("h1", "chick_pleasure"), T0 + 1)
    assert (r.phrase_id if r else None) == expected


@pytest.mark.parametrize("choice, expected", [("none", None), ("egg_song", "egg_song")])
def test_cackle_reply_option(choice, expected):
    r = policy(cackle_reply=choice).decide(heard("h1", "cackle"), T0 + 1)
    assert (r.phrase_id if r else None) == expected


@pytest.mark.parametrize("choice, expected", [("none", None), ("crow", "crow")])
def test_crow_reply_option(choice, expected):
    r = policy(crow_reply=choice).decide(heard("h1", "crow"), T0 + 1)
    assert (r.phrase_id if r else None) == expected


def test_crow_back_needs_crow_clips():
    assert policy(crow_reply="crow", playable={"cluck"}).decide(heard("h1", "crow"), T0 + 1) is None


@pytest.mark.parametrize("phrase", ["aerial_alarm", "ground_alarm", "distress_squawk", "gakel",
                                    "food_call", "whine"])
def test_alarms_frustration_and_food_calls_are_never_answered(phrase):
    label = "alarm" if "alarm" in phrase or phrase == "distress_squawk" else "cluck"
    p = policy(crow_reply="crow", cackle_reply="egg_song", chick_pleasure_reply="brooding_cluck")
    assert p.decide(heard("h1", label, phrase_id=phrase), T0 + 1) is None
    assert p.pending is None


def test_reply_to_clucks_false():
    p = policy(reply_to_clucks=False)
    assert p.decide(heard("h1", "cluck"), T0 + 1) is None
    assert p.decide(heard("h2", "chick_distress"), T0 + 1).phrase_id == "brooding_cluck"


def test_reply_to_chicks_false():
    p = policy(reply_to_chicks=False)
    assert p.decide(heard("h1", "chick_distress"), T0 + 1) is None
    assert p.decide(heard("h2", "cluck"), T0 + 1).phrase_id == "cluck"


@pytest.mark.parametrize("ev", [
    heard(label="cluck", own_playback=True),
    heard(label="chick_distress", own_playback=True),
    heard(label="cluck", unsure=True, phrase_id=None),
    heard(label="chick_distress", unsure=True),
    heard(label="other"),
    heard(label=None),
])
def test_never_answers_own_playback_unsure_or_other(ev):
    p = policy()
    assert p.decide(ev, T0 + 1) is None
    assert p.pending is None


def test_one_pending_reply_at_a_time():
    p = policy()
    first = p.decide(heard("h1"), T0 + 1)
    assert first is not None
    assert p.decide(heard("h2"), T0 + 2) is None
    assert p.pending is first


def test_min_gap_enforced():
    p = policy(min_gap_s=15.0)
    p.decide(heard("h1"), T0 + 1)
    p.replied(T0 + 2)
    assert p.decide(heard("h2"), T0 + 2 + 14.9) is None
    assert p.pending is None
    r = p.decide(heard("h3"), T0 + 2 + 15.0)
    assert r is not None and r.in_reply_to == "h3"


def test_dropped_does_not_start_gap():
    p = policy()
    p.decide(heard("h1"), T0 + 1)
    p.dropped()
    assert p.pending is None
    assert p.replies == 0
    assert p.last_reply_at is None
    assert p.decide(heard("h2"), T0 + 1.5) is not None


def test_replied_bookkeeping():
    p = policy()
    p.decide(heard("h1"), T0 + 1)
    p.replied(T0 + 3)
    assert p.replies == 1
    assert p.last_reply_at == T0 + 3
    assert p.pending is None


def test_finished_after_max_replies():
    p = policy(max_replies=2, min_gap_s=0.0)
    for i in range(2):
        assert p.finished(T0 + i) is None
        assert p.decide(heard(f"h{i}"), T0 + i) is not None
        p.replied(T0 + i)
    assert "2 replies" in p.finished(T0 + 5)
    assert p.decide(heard("h9"), T0 + 5) is None


def test_finished_after_max_minutes():
    p = policy(max_minutes=1.0)
    assert p.ends_at == T0 + 60
    assert p.finished(T0 + 59.9) is None
    assert "1-minute" in p.finished(T0 + 60)
    assert p.decide(heard("h1"), T0 + 61) is None


def test_delay_within_bounds_and_seeded():
    a = [policy(min_delay_s=0.5, max_delay_s=1.5).decide(heard(), T0).delay_s for _ in range(3)]
    assert all(0.5 <= d <= 1.5 for d in a)
    assert len(set(a)) == 1  # same seed -> same delay


def test_status_shape():
    p = policy(max_replies=7, max_minutes=2.0)
    p.decide(heard(), T0 + 1)
    p.replied(T0 + 2)
    st = p.status()
    assert set(st) == {"replies", "max_replies", "started_at", "ends_at", "settings"}
    assert st["replies"] == 1
    assert st["max_replies"] == 7
    assert st["started_at"] == T0
    assert st["ends_at"] == T0 + 120
    assert st["settings"] == ConversationSettings(max_replies=7, max_minutes=2.0).to_dict()


# -- the app's own turn (opening and clucking again after silence) ----------------------


def _policy(playable=None, **kw):
    extra = {} if playable is None else {"playable": lambda pid: pid in playable}
    return ConversationPolicy(ConversationSettings(**kw), started_at=1000.0, min_gap_s=15.0, **extra)


def test_app_opens_with_cluck_after_warmup():
    p = _policy()
    assert p.initiative(1000.0 + OPEN_AFTER_S / 2) is None  # detector still learning the room
    r = p.initiative(1000.0 + OPEN_AFTER_S)
    assert r.phrase_id == "cluck" and r.in_reply_to is None and r.delay_s == 0.0
    assert p.initiative(1002.0) is None  # one pending at a time


def test_no_opener_without_cluck_clips():
    assert _policy(playable=set()).initiative(1001.0) is None


def test_wait_for_birds_never_takes_initiative():
    p = _policy(open_with="none")
    assert p.initiative(1001.0) is None
    assert p.initiative(5000.0) is None


def test_clucks_again_only_after_silence():
    p = _policy(prompt_after_s=60.0)
    p.initiative(1001.0)
    p.replied(1003.0)
    assert p.initiative(1050.0) is None  # 47 s since our cluck
    p.heard({"label": "cluck", "time": 1040.0, "duration": 0.5, "own_playback": False})
    assert p.initiative(1090.0) is None  # a bird spoke 49.5 s ago
    r = p.initiative(1101.0)
    assert r is not None and r.phrase_id == "cluck"


def test_any_chicken_sound_counts_as_the_flock_speaking():
    p = _policy(prompt_after_s=60.0)
    p.initiative(1001.0)
    p.replied(1001.0)
    p.heard({"label": "chick_pleasure", "time": 1050.0, "duration": 0.5})
    assert p.initiative(1062.0) is None


def test_own_playback_and_other_sounds_do_not_count_as_the_flock():
    p = _policy(prompt_after_s=60.0)
    p.initiative(1001.0)
    p.replied(1001.0)
    p.heard({"label": "cluck", "time": 1050.0, "duration": 0.5, "own_playback": True})
    p.heard({"label": "other", "time": 1055.0, "duration": 0.5, "own_playback": False})
    p.heard({"label": "crow", "time": 1056.0, "duration": 1.0, "unsure": True})
    assert p.initiative(1062.0) is not None


def test_prompt_after_zero_means_open_only():
    p = _policy(prompt_after_s=0.0)
    assert p.initiative(1001.0) is not None
    p.replied(1001.0)
    assert p.initiative(9999.0) is None


def test_initiative_respects_limits():
    p = _policy(max_replies=1)
    p.initiative(1001.0)
    p.replied(1001.0)
    assert p.finished(1001.0) and p.initiative(2000.0) is None


def test_opener_settings_validation():
    with pytest.raises(ValueError):
        ConversationSettings(open_with="shout").validate()
    for bad in (5.0, 10.0, 601.0, -1.0):
        with pytest.raises(ValueError):
            ConversationSettings(prompt_after_s=bad).validate()
    ConversationSettings(prompt_after_s=0.0).validate()
    ConversationSettings(prompt_after_s=20.0).validate()
