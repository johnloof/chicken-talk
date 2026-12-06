"""Teach mode: recording, notes, labels, the labelling loop, and training integration.

Every test works under tmp_path (all teach functions take root=); nothing reads or
writes the real data/teach/ directory, and no trained model is needed (record()
gets a fake classifier).
"""

import functools
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from chicken_talk import app, classify, teach
from chicken_talk.capture import WARMUP_S
from chicken_talk.classify import META_COLUMNS, USER_WEIGHT, Prediction
from chicken_talk.features import feature_names

SR = 44_100
T0 = 1_700_000_000.0  # frozen clock
BURSTS = [1.0, 1.8, 2.6, 3.4]  # 0.2 s tone bursts, 0.6 s gaps (well above the merge gap)


def _snapshot(path):
    if not path.exists():
        return None
    return sorted((str(p), p.stat().st_mtime_ns) for p in path.rglob("*"))


@pytest.fixture(autouse=True)
def real_teach_dir_untouched():
    """Safety net: fail if a test touched the real data/teach directory."""
    before = _snapshot(teach.TEACH_DIR)
    yield
    assert _snapshot(teach.TEACH_DIR) == before


def make_audio(total_s=4.0, starts=BURSTS, dur=0.2, freqs=(3000.0, 4000.0, 5000.0), seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 0.001, int(total_s * SR)).astype("float32")
    for k, s in enumerate(starts):
        assert s >= WARMUP_S
        i, n = int(s * SR), int(dur * SR)
        t = np.arange(n) / SR
        x[i:i + n] += (0.1 * np.sin(2 * np.pi * freqs[k % len(freqs)] * t)).astype("float32")
    return x


def blocks_of(audio, size=4096):
    for i in range(0, len(audio), size):
        yield audio[i:i + size]


def pred(label, conf):
    rest = (1 - conf) / 2
    probs = {k: (conf if k == label else rest) for k in teach.LABELS}
    return Prediction(label, conf, probs)


class FakeClassifier:
    """Returns scripted predictions in order (cycling); remembers what it was given."""

    def __init__(self, preds):
        self.preds = list(preds)
        self.calls = []

    def predict(self, audio, sr):
        self.calls.append((audio, sr))
        return self.preds[(len(self.calls) - 1) % len(self.preds)]


def clock(t=T0):
    return lambda: t


def do_record(root, preds, *, starts=BURSTS, t=T0, **kw):
    clf = FakeClassifier(preds)
    total = max(starts) + 0.8
    summary = teach.record(blocks_of(make_audio(total, starts)), SR, root=root, classifier=clf,
                           now=clock(t), **kw)
    return summary, clf


def events_csv(summary):
    return pd.read_csv(summary.session / "events.csv", keep_default_na=False)


# -- record ---------------------------------------------------------------------------


def test_record_saves_one_clip_per_event(tmp_path):
    preds = [pred("cluck", 0.9), pred("crow", 0.7), pred("cluck", 0.6), pred("crow", 0.95)]
    summary, clf = do_record(tmp_path, preds)
    assert summary.detected == summary.saved == 4
    assert summary.discarded_other == 0
    assert summary.session.parent == tmp_path / "sessions"
    assert summary.session.name == datetime.fromtimestamp(T0).strftime("%Y%m%d-%H%M%S")

    clips = sorted((summary.session / "clips").glob("*.wav"))
    assert [c.name for c in clips] == [f"{i:05d}.wav" for i in range(4)]
    for c, (ev_audio, sr) in zip(clips, clf.calls):
        audio, file_sr = sf.read(c, dtype="float32")
        assert file_sr == SR == sr
        assert audio.ndim == 1
        assert len(audio) == len(ev_audio)
        assert np.allclose(audio, ev_audio, atol=1e-4)  # PCM_16

    df = events_csv(summary)
    assert list(df.columns) == teach.EVENT_FIELDS
    assert len(df) == 4
    assert list(df["clip"]) == [f"{summary.session.name}/clips/{i:05d}.wav" for i in range(4)]
    assert list(df["pred_label"]) == ["cluck", "crow", "cluck", "crow"]
    assert list(df["confidence"]) == [0.9, 0.7, 0.6, 0.95]
    rest = round(0.3 / 2, 3)
    assert df.loc[1, "p_crow"] == 0.7 and df.loc[1, "p_cluck"] == rest
    # starts are the burst times minus a little padding; wall time = clock + offset
    assert np.allclose(df["start_s"], BURSTS, atol=0.1)
    assert np.allclose(df["wall_time"], T0 + df["start_s"], atol=0.011)
    assert (df["duration_s"] > 0.15).all() and (df["duration_s"] < 0.5).all()


def test_record_discards_confident_other(tmp_path):
    preds = [pred("other", teach.DISCARD_OTHER_ABOVE), pred("cluck", 0.9),
             pred("other", 0.99), pred("other", teach.DISCARD_OTHER_ABOVE - 0.01)]
    summary, _ = do_record(tmp_path, preds)
    assert (summary.detected, summary.saved, summary.discarded_other) == (4, 2, 2)
    df = events_csv(summary)
    assert list(df["pred_label"]) == ["cluck", "other"]
    assert df.loc[1, "confidence"] == pytest.approx(teach.DISCARD_OTHER_ABOVE - 0.01)
    # clip numbering stays contiguous over discarded events
    assert sorted(p.name for p in (summary.session / "clips").glob("*.wav")) == ["00000.wav", "00001.wav"]
    assert np.allclose(df["start_s"], [BURSTS[1], BURSTS[3]], atol=0.1)


def test_record_keep_other(tmp_path):
    summary, _ = do_record(tmp_path, [pred("other", 0.99)], keep_other=True)
    assert (summary.detected, summary.saved, summary.discarded_other) == (4, 4, 0)
    assert list(events_csv(summary)["pred_label"]) == ["other"] * 4


def test_record_wall_time_uses_clock(tmp_path):
    t = 1_650_000_123.0
    summary, _ = do_record(tmp_path, [pred("crow", 0.9)], starts=[2.0], t=t)
    df = events_csv(summary)
    assert df.loc[0, "wall_time"] == pytest.approx(t + df.loc[0, "start_s"], abs=0.011)
    assert df.loc[0, "start_s"] == pytest.approx(2.0, abs=0.1)


def test_sessions_in_same_second_are_distinct(tmp_path):
    a, _ = do_record(tmp_path, [pred("cluck", 0.9)], starts=[1.0])
    b, _ = do_record(tmp_path, [pred("crow", 0.9)], starts=[1.0])
    c = teach.new_session(tmp_path, clock())
    assert len({a.session, b.session, c}) == 3
    assert b.session.name == a.session.name + "-1"
    assert c.name == a.session.name + "-2"
    assert len(teach.all_events(tmp_path)) == 2


def test_record_on_event_called_per_saved_clip(tmp_path):
    seen = []
    summary, _ = do_record(tmp_path, [pred("cluck", 0.9), pred("other", 0.95)], on_event=seen.append)
    assert summary.saved == 2 and len(seen) == 2
    assert [r["clip"] for r in seen] == list(events_csv(summary)["clip"])
    assert set(seen[0]) == set(teach.EVENT_FIELDS)


def test_record_keyboard_interrupt_keeps_clips(tmp_path):
    audio = make_audio(4.2)
    stop_at = int(2.95 * SR)  # after the third burst has ended (and its merge gap)

    def interrupted():
        for i in range(0, stop_at, 4096):
            yield audio[i:min(i + 4096, stop_at)]
        raise KeyboardInterrupt

    summary = teach.record(interrupted(), SR, root=tmp_path, classifier=FakeClassifier([pred("cluck", 0.9)]),
                           now=clock())
    # the third sound was still open (inside its merge gap) at Ctrl-C; it's flushed, not lost
    assert summary.saved == summary.detected == 3
    assert len(list((summary.session / "clips").glob("*.wav"))) == summary.saved
    assert len(events_csv(summary)) == summary.saved


# -- notes ----------------------------------------------------------------------------


def test_add_note_and_notes_near(tmp_path):
    row = teach.add_note("  cat at window \n", root=tmp_path, now=clock(T0))
    assert row == {"wall_time": T0, "note": "cat at window"}
    teach.add_note("doorbell", root=tmp_path, now=clock(T0 + 90))
    teach.add_note("dinner", root=tmp_path, now=clock(T0 - 30.4))
    teach.add_note("far away", root=tmp_path, now=clock(T0 + 500))
    notes = teach._read(tmp_path / "notes.csv", teach.NOTE_FIELDS)
    assert list(notes.columns) == teach.NOTE_FIELDS and len(notes) == 4

    assert teach.notes_near(T0, notes) == ["-30s: dinner", "+0s: cat at window", "+90s: doorbell"]
    assert teach.notes_near(T0, notes, window_s=60) == ["-30s: dinner", "+0s: cat at window"]
    assert teach.notes_near(T0 + 120, notes) == ["-120s: cat at window", "-30s: doorbell"]  # inclusive edge
    assert teach.notes_near(T0, pd.DataFrame(columns=teach.NOTE_FIELDS)) == []


# -- labels ---------------------------------------------------------------------------


@pytest.fixture
def session(tmp_path):
    """Four clips; confidences scrambled relative to time."""
    preds = [pred("cluck", 0.9), pred("alarm", 0.4), pred("other", 0.5), pred("cluck", 0.7)]
    summary, _ = do_record(tmp_path, preds)
    return tmp_path, list(events_csv(summary)["clip"])


def test_save_label_validation(session):
    root, clips = session
    with pytest.raises(ValueError):
        teach.save_label(clips[0], "chirp", root=root)
    with pytest.raises(ValueError):
        teach.save_label(clips[0], "alarm", call_type="hello", root=root)
    with pytest.raises(ValueError):
        teach.save_label(clips[0], "cluck", call_type="aerial_alarm", root=root)  # not a cluck type
    assert not (root / "labels.csv").exists()

    teach.save_label(clips[0], "crow", call_type="", context=" fox seen ", root=root)
    teach.save_label(clips[1], "alarm", call_type="aerial_alarm", root=root)
    teach.save_label(clips[2], "cluck", call_type="gakel", root=root)
    teach.save_label(clips[3], "chick_distress", call_type="unknown", root=root)
    lab = teach.load_labels(root).set_index("clip")
    assert list(teach.load_labels(root).columns) == teach.LABEL_FIELDS
    assert lab.loc[clips[0], "call_type"] == ""
    assert lab.loc[clips[0], "context"] == "fox seen"
    assert lab.loc[clips[1], "call_type"] == "aerial_alarm"
    assert lab.loc[clips[2], "call_type"] == "gakel"
    assert lab.loc[clips[3], "call_type"] == ""  # chick labels have no finer call types


def test_relabel_keeps_latest_and_deleted_clips_ignored(session):
    root, clips = session
    teach.save_label(clips[0], "cluck", root=root)
    teach.save_label(clips[1], "other", root=root)
    teach.save_label(clips[0], "alarm", call_type="ground_alarm", root=root)
    lab = teach.load_labels(root).set_index("clip")
    assert len(lab) == 2
    assert lab.loc[clips[0], "label"] == "alarm"

    teach.delete_clip(clips[1], root)
    assert not (root / "sessions" / clips[1]).exists()
    teach.delete_clip(clips[1], root)  # idempotent
    assert list(teach.load_labels(root)["clip"]) == [clips[0]]
    assert clips[1] not in set(teach.all_events(root)["clip"])
    assert len(teach.all_events(root)) == 3
    assert [p.name for p, _ in teach.labelled_clips(root)] == ["00000.wav"]


def test_empty_root(tmp_path):
    assert teach.all_events(tmp_path).empty
    assert teach.load_labels(tmp_path).empty
    assert teach.review_queue(root=tmp_path).empty
    assert teach.stats(tmp_path) == {"sessions": 0, "clips": 0, "labelled": 0, "labels": {}, "call_types": {}}


def test_review_queue(session):
    root, clips = session
    q = teach.review_queue("uncertain", root)
    assert list(q["confidence"]) == [0.4, 0.5, 0.7, 0.9]
    assert list(q["clip"]) == [clips[1], clips[2], clips[3], clips[0]]
    q = teach.review_queue("time", root)
    assert list(q["clip"]) == clips
    assert q["wall_time"].is_monotonic_increasing

    teach.save_label(clips[1], "alarm", root=root)
    assert clips[1] not in set(teach.review_queue("uncertain", root)["clip"])
    assert list(teach.review_queue("time", root)["clip"]) == [clips[0], clips[2], clips[3]]
    with pytest.raises(ValueError):
        teach.review_queue("random", root)


def test_stats(session):
    root, clips = session  # model said: cluck, alarm, other, cluck
    teach.save_label(clips[0], "cluck", root=root)
    teach.save_label(clips[1], "alarm", call_type="aerial_alarm", root=root)
    teach.save_label(clips[2], "alarm", root=root)  # no call type -> "unknown"
    teach.save_label(clips[3], "other", root=root)
    st = teach.stats(root)
    assert st["sessions"] == 1 and st["clips"] == 4 and st["labelled"] == 4
    assert st["labels"] == {"alarm": 2, "cluck": 1, "other": 1}
    assert st["call_types"] == {"aerial_alarm": 1, "unknown": 2}  # the cluck had no call type either
    assert st["model_agreement"] == pytest.approx(0.5)  # clips 0 and 1 agree


# -- label_loop -----------------------------------------------------------------------


class Script:
    def __init__(self, answers):
        self.answers = list(answers)
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        return self.answers.pop(0)


def run_loop(root, answers, order="time", **kw):
    ask, played, said = Script(answers), [], []
    done = teach.label_loop(teach.review_queue(order, root), root=root, ask=ask,
                            play=played.append, say=said.append, **kw)
    return done, ask, played, said


def test_label_loop_label_keys(tmp_path):
    do_record(tmp_path, [pred("cluck", 0.9)], starts=[1.0, 1.8, 2.6])
    done, ask, played, _ = run_loop(tmp_path, ["w", "rooster at dawn", "P", "", "e", ""])
    assert done == {"labelled": 3, "skipped": 0, "deleted": 0}
    assert ask.answers == []
    lab = teach.load_labels(tmp_path)
    assert list(lab["label"]) == ["crow", "chick_pleasure", "cackle"]
    assert list(lab["context"]) == ["rooster at dawn", "", ""]
    assert len(played) == 3


def test_every_label_has_a_key():
    assert set(teach.KEYS.values()) == set(teach.LABELS)
    assert not set(teach.KEYS) & {"r", "k", "x", "q"}  # don't clash with the actions


def test_label_loop_call_types(tmp_path):
    do_record(tmp_path, [pred("cluck", 0.9)], starts=[1.0, 1.8, 2.6])
    done, ask, _, _ = run_loop(tmp_path, ["c", "2", "scattered corn", "a", "1", "hawk", "c", "99", ""])
    assert done["labelled"] == 3
    for i, t in enumerate(teach.CALL_TYPES_BY_LABEL["cluck"], 1):
        assert f"[{i}] {t}" in ask.prompts[1]
    for i, t in enumerate(teach.CALL_TYPES_BY_LABEL["alarm"], 1):
        assert f"[{i}] {t}" in ask.prompts[4]
    lab = teach.load_labels(tmp_path)
    assert list(lab["label"]) == ["cluck", "alarm", "cluck"]
    assert list(lab["call_type"]) == ["food_call", "aerial_alarm", "unknown"]
    assert list(lab["context"]) == ["scattered corn", "hawk", ""]


def test_label_loop_other_replay_skip_delete_unknown(tmp_path):
    summary, _ = do_record(tmp_path, [pred("cluck", 0.9)], starts=[1.0, 1.8, 2.6])
    clips = list(events_csv(summary)["clip"])
    answers = ["z", "r", "r", "o", "",  # unknown key, two replays, other
               "k",                     # skip
               "x"]                     # delete
    done, ask, played, said = run_loop(tmp_path, answers)
    assert done == {"labelled": 1, "skipped": 1, "deleted": 1}
    assert ask.answers == []
    assert sum(s.startswith("?? ") for s in said) == 1
    p0, p1, p2 = (tmp_path / "sessions" / c for c in clips)
    assert played == [p0, p0, p0, p1, p2]
    assert not p2.exists() and p0.exists() and p1.exists()
    lab = teach.load_labels(tmp_path)
    assert list(lab["clip"]) == [clips[0]] and list(lab["label"]) == ["other"]
    assert list(teach.review_queue("time", tmp_path)["clip"]) == [clips[1]]  # skipped stays queued


def test_label_loop_quit_and_limit(tmp_path):
    do_record(tmp_path, [pred("cluck", 0.9)], starts=[1.0, 1.8, 2.6])
    done, ask, played, _ = run_loop(tmp_path, ["k", "q"])
    assert done == {"labelled": 0, "skipped": 1, "deleted": 0}
    assert len(played) == 2

    done, ask, played, _ = run_loop(tmp_path, ["k", "k"], limit=2)
    assert done == {"labelled": 0, "skipped": 2, "deleted": 0}
    assert ask.answers == [] and len(played) == 2


def test_label_loop_without_play_ignores_replay(tmp_path):
    do_record(tmp_path, [pred("cluck", 0.9)], starts=[1.0])
    ask, said = Script(["r", "k"]), []
    done = teach.label_loop(teach.review_queue("time", tmp_path), root=tmp_path, ask=ask, play=None,
                            say=said.append)
    assert done["skipped"] == 1
    assert any(s.startswith("?? ") for s in said)


def test_label_loop_shows_context_and_notes(tmp_path):
    summary, _ = do_record(tmp_path, [pred("crow", 0.42)], starts=[1.0])
    row = events_csv(summary).iloc[0]
    teach.add_note("hawk overhead", root=tmp_path, now=clock(row["wall_time"] - 10))
    teach.add_note("too early", root=tmp_path, now=clock(row["wall_time"] - 1000))
    _, _, _, said = run_loop(tmp_path, ["k"])
    when = datetime.fromtimestamp(float(row["wall_time"])).strftime("%Y-%m-%d %H:%M:%S")
    header = said[0]
    assert "(1/1)" in header and when in header
    assert f"{row['duration_s']:.1f}s" in header
    assert "model: crow 42%" in header
    assert "    note -10s: hawk overhead" in said
    assert not any("too early" in s for s in said)


def test_call_types_are_clip_categories():
    import json

    from chicken_talk.config import PHRASES_FILE

    categories = {p["vocalization"] for p in json.loads(PHRASES_FILE.read_text())["phrases"]}
    assert set(teach.CALL_TYPES) - {"unknown"} <= categories
    assert set(teach.LABELS) == set(classify.CLASSES)


# -- training integration -------------------------------------------------------------


def test_user_training_rows(tmp_path):
    a, _ = do_record(tmp_path, [pred("cluck", 0.9)], starts=[1.0, 1.8])
    b, _ = do_record(tmp_path, [pred("crow", 0.9)], starts=[1.0, 1.8])
    ca, cb = list(events_csv(a)["clip"]), list(events_csv(b)["clip"])
    teach.save_label(ca[0], "cluck", root=tmp_path)
    teach.save_label(ca[1], "other", root=tmp_path)
    teach.save_label(cb[0], "crow", root=tmp_path)  # cb[1] unlabelled

    df = classify.user_training_rows(tmp_path)
    assert list(df.columns) == META_COLUMNS + feature_names()
    assert len(df) == 3
    assert list(df["label"]) == ["cluck", "other", "crow"]
    assert list(df["wave"]) == [f"user:{a.session.name}"] * 2 + [f"user:{b.session.name}"]
    assert set(df["source"]) == {"user"} and set(df["variant"]) == {0}
    assert np.isfinite(df[feature_names()].to_numpy(float)).all()
    durations = events_csv(a)["duration_s"]
    assert np.allclose(df["end"].iloc[:2], durations, atol=0.02)


def test_user_training_rows_empty(tmp_path):
    df = classify.user_training_rows(tmp_path)
    assert df.empty
    assert list(df.columns) == META_COLUMNS + feature_names()
    do_record(tmp_path, [pred("cluck", 0.9)], starts=[1.0])  # clips but no labels
    assert classify.user_training_rows(tmp_path).empty


def test_weights():
    df = pd.DataFrame({"source": ["zenodo", "user", "negative", "user"]})
    assert list(classify._weights(df)) == [1.0, USER_WEIGHT, 1.0, USER_WEIGHT]


def synthetic_training_set(user_sessions, per_label=4, seed=0):
    rng = np.random.default_rng(seed)
    names = feature_names()
    centers = {lab: rng.normal(0, 1, len(names)) * 5 for lab in classify.CLASSES}
    rows = []

    def add(wave, source, variant):
        for lab in classify.CLASSES:
            for _ in range(per_label):
                feats = centers[lab] + rng.normal(0, 0.3, len(names))
                rows.append({"wave": wave, "source": source, "variant": variant, "start": 0.0, "end": 0.3,
                             "label": lab, **dict(zip(names, feats))})

    for g in range(5):
        add(f"chick:lab{g}.wav", "chick", 0)  # chick recordings: one CV fold each
        add(f"chick:lab{g}.wav", "chick", 1)
    for s in range(user_sessions):
        add(f"user:2026010{s}-120000", "user", 0)
    return pd.DataFrame(rows, columns=META_COLUMNS + names)


def test_cross_validate_with_user_sessions():
    df = synthetic_training_set(user_sessions=2)
    cv = classify.cross_validate(df)
    text = cv["report_text"]
    assert "Original audio (no added noise/echo):" in text and "Noisy / echoey copies:" in text
    n_user = 2 * 4 * len(classify.CLASSES)
    assert f"Your flock ({n_user} labelled clips, 2 session(s), held out by session):" in text
    assert "With one session" not in text
    assert cv["user_report"] is not None
    assert cv["confusion"]["labels"] == list(classify.CLASSES)
    assert np.sum(cv["confusion"]["matrix"]) == len(df)


@pytest.fixture
def small_model(monkeypatch):
    """Fewer boosting rounds: these tests check the report, not model quality."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    monkeypatch.setattr(classify, "_new_model", lambda: HistGradientBoostingClassifier(max_iter=10, random_state=0))


def test_cross_validate_single_user_session_caveat(small_model):
    cv = classify.cross_validate(synthetic_training_set(user_sessions=1))
    assert f"Your flock ({4 * len(classify.CLASSES)} labelled clips, 1 session(s)" in cv["report_text"]
    assert "With one session" in cv["report_text"]


def test_cross_validate_without_user_rows(small_model):
    cv = classify.cross_validate(synthetic_training_set(user_sessions=0))
    assert "Your flock" not in cv["report_text"]
    assert cv["user_report"] is None


# -- CLI ------------------------------------------------------------------------------


@pytest.fixture
def cli_root(tmp_path, monkeypatch):
    """Point the CLI at tmp_path.

    The teach functions bind root=TEACH_DIR as a default at definition time, so
    patching teach.TEACH_DIR alone doesn't redirect them. app._cmd_teach looks the
    functions up on the module at call time, so wrap them with root=tmp_path.
    """
    monkeypatch.setattr(teach, "TEACH_DIR", tmp_path)
    for name in ("add_note", "stats", "review_queue", "label_loop", "record"):
        monkeypatch.setattr(teach, name, functools.partial(getattr(teach, name), root=tmp_path))
    real_append = teach._append_row

    def guarded_append(path, fields, row):
        assert tmp_path in path.parents
        real_append(path, fields, row)

    monkeypatch.setattr(teach, "_append_row", guarded_append)
    return tmp_path


def run_cli(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["chicken-talk", *argv])
    app.main()


def test_cli_teach_note_and_stats(cli_root, monkeypatch, capsys):
    run_cli(monkeypatch, "teach", "note", "fox", "by", "the", "coop")
    out = capsys.readouterr().out
    assert "Noted at" in out and "fox by the coop" in out
    notes = pd.read_csv(cli_root / "notes.csv")
    assert list(notes["note"]) == ["fox by the coop"]

    do_record(cli_root, [pred("cluck", 0.9), pred("crow", 0.6)], starts=[1.0, 1.8])
    clips = list(teach.all_events(cli_root)["clip"])
    teach.save_label(clips[0], "cluck", root=cli_root)
    teach.save_label(clips[1], "cluck", root=cli_root)
    run_cli(monkeypatch, "teach", "stats")
    out = capsys.readouterr().out
    assert "Sessions: 1   clips: 2   labelled: 2" in out
    assert "Labels: cluck 2" in out
    assert "matched your label 50% of the time" in out


def test_cli_teach_label_nothing_to_do(cli_root, monkeypatch, capsys):
    run_cli(monkeypatch, "teach", "label", "--no-play")
    assert "Nothing to label" in capsys.readouterr().out


def test_cli_teach_requires_subcommand(monkeypatch):
    with pytest.raises(SystemExit):
        run_cli(monkeypatch, "teach")


def test_record_interrupt_mid_sound_saves_it(tmp_path):
    audio = make_audio(4.2)
    stop_at = int(2.7 * SR)  # in the middle of the third burst (2.6-2.8 s)

    def interrupted():
        for i in range(0, stop_at, 4096):
            yield audio[i:min(i + 4096, stop_at)]
        raise KeyboardInterrupt

    summary = teach.record(interrupted(), SR, root=tmp_path, classifier=FakeClassifier([pred("cluck", 0.9)]),
                           now=clock())
    assert summary.saved == 3
    rows = events_csv(summary)
    assert float(rows.iloc[-1]["start_s"]) == pytest.approx(2.6 - 0.05, abs=0.05)


def test_teach_dir_resolved_at_call_time(tmp_path, monkeypatch):
    monkeypatch.setattr(teach, "TEACH_DIR", tmp_path / "redirected")
    teach.add_note("hello", now=clock())
    assert (tmp_path / "redirected" / "notes.csv").exists()
    assert teach.stats()["sessions"] == 0
