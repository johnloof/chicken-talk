"""Live engine: speaking safety, own-playback suppression, listening, recording and conversation.

Nothing here touches real audio devices or real data: every engine gets a fake
source, a fake classifier, a fake synthesizer, a fake (or silent) player, and
tmp_path folders for Teach clips, web audio and the playback log.
"""

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from chicken_talk import live, synthesize, teach
from chicken_talk.capture import WARMUP_S
from chicken_talk.classify import Prediction
from chicken_talk.conversation import ConversationPolicy, ConversationSettings
from chicken_talk.live import Busy, EngineError, LiveEngine
from chicken_talk.synthesize import MAX_PLAYS_PER_MINUTE, MAX_VOLUME, ConfirmationRequired, PlaybackLimiter, RateLimited
from chicken_talk.vocabulary import load_phrases

SR = 44_100
T0 = 1_700_000_000.0
BURSTS = [1.0, 1.8, 2.6]  # 0.3 s tone bursts, 0.5 s gaps (well above the merge gap)
HEARD_KEYS = {"type", "id", "time", "duration", "label", "confidence", "text", "phrase_id", "english",
              "tentative", "unsure", "welfare", "clip_url", "own_playback", "call_type"}
SAID_KEYS = {"type", "id", "time", "phrase_id", "english", "duration", "reason", "in_reply_to", "audio_url"}


# -- fakes ------------------------------------------------------------------------------


def make_audio(total_s=3.5, starts=BURSTS, dur=0.3, freqs=(3000.0, 4000.0, 5000.0), seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 0.001, int(total_s * SR)).astype("float32")
    for k, s in enumerate(starts):
        assert s >= WARMUP_S
        i, n = int(s * SR), int(dur * SR)
        t = np.arange(n) / SR
        x[i:i + n] += (0.1 * np.sin(2 * np.pi * freqs[k % len(freqs)] * t)).astype("float32")
    return x


class FakeSource:
    """Feeds synthetic audio as fast as it is read, then either finishes (like a demo
    file) or, with hold=True, keeps delivering quiet noise like an idle microphone."""

    def __init__(self, audio=None, hold=False):
        self.audio = make_audio() if audio is None else audio
        self.hold = hold
        self.pos = 0
        self.closed = False
        self.name = "fake source"
        self._rng = np.random.default_rng(1)

    def read(self, timeout=0.2):
        if self.pos < len(self.audio):
            block = self.audio[self.pos:self.pos + live.BLOCK]
            self.pos += live.BLOCK
            return block
        if self.hold:
            time.sleep(0.02)
            return self._rng.normal(0, 0.001, live.BLOCK).astype("float32")
        time.sleep(min(timeout, 0.01))
        return None

    def finished(self):
        return not self.hold and self.pos >= len(self.audio)

    def close(self):
        self.closed = True


class FakeClassifier:
    def __init__(self, label="cluck", confidence=0.95):
        self.label, self.confidence = label, confidence
        self.calls = 0

    def predict(self, audio, sr):
        self.calls += 1
        return Prediction(self.label, self.confidence, {self.label: self.confidence})


class FakeSynth:
    def __init__(self, seconds=0.1, unsupported=()):
        self.seconds, self.unsupported = seconds, set(unsupported)
        self.rendered = []

    def render(self, phrase, seconds=6.0):
        self.rendered.append((phrase.id, seconds))
        t = np.arange(int(self.seconds * SR)) / SR
        return (0.5 * np.sin(2 * np.pi * 3000 * t)).astype("float32")

    def is_supported(self, phrase):
        return phrase.vocalization not in self.unsupported


class FakePlayer:
    """Returns immediately, or (blocking=True) waits until release()."""

    def __init__(self, blocking=False):
        self.played = []
        self._go = threading.Event()
        if not blocking:
            self._go.set()

    def __call__(self, audio, sr, device):
        self.played.append((audio.copy(), sr, device))
        assert self._go.wait(5)

    def release(self):
        self._go.set()


class Clock:
    def __init__(self, t=T0):
        self.t = t

    def __call__(self):
        return self.t


def wait_for(cond, timeout=5.0, interval=0.01):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(interval)
    return cond()


def of_type(msgs, kind):
    return [m for m in list(msgs) if m["type"] == kind]


def join_play(engine):
    t = engine._play_thread
    if t is not None:
        t.join(5)
        assert not t.is_alive()


# -- fixtures ---------------------------------------------------------------------------


def _snapshot(path):
    if not path.exists():
        return None
    return sorted((str(p), p.stat().st_mtime_ns) for p in path.rglob("*"))


@pytest.fixture(autouse=True)
def real_data_untouched():
    """Safety net: fail if a test touched the real teach/web folders or playback log."""
    paths = [teach.TEACH_DIR, live.WEB_DIR, synthesize.PLAYBACK_LOG]
    before = [_snapshot(p) if p.is_dir() else (p.exists() and p.stat().st_mtime_ns) for p in paths]
    yield
    after = [_snapshot(p) if p.is_dir() else (p.exists() and p.stat().st_mtime_ns) for p in paths]
    assert after == before


@pytest.fixture
def make_engine(tmp_path):
    engines = []

    def factory(*, source=None, classifier=None, synth=None, player=None, **kw):
        sources = []

        def source_factory(sr, dev):
            src = source if source is not None else FakeSource()
            sources.append(src)
            return src

        kw.setdefault("audio_out", player is not None)
        eng = LiveEngine(classifier=classifier or FakeClassifier(), synthesizer=synth or FakeSynth(),
                         phrases=load_phrases(), source_factory=source_factory,
                         player=player or FakePlayer(), limiter=PlaybackLimiter(tmp_path / "log.json"),
                         teach_root=tmp_path / "teach", web_dir=tmp_path / "web", **kw)
        eng.msgs = []
        eng.sources = sources
        eng.subscribe(eng.msgs.append)
        engines.append(eng)
        return eng

    yield factory
    for eng in engines:
        if eng._play_thread is not None:
            eng._play_thread.join(5)
        eng.stop_all()


# -- speaking ---------------------------------------------------------------------------


def test_speak_unknown_phrase(make_engine):
    eng = make_engine(player=FakePlayer())
    with pytest.raises(EngineError):
        eng.speak("not_a_phrase")
    assert eng.limiter.remaining() == MAX_PLAYS_PER_MINUTE


def test_speak_caution_phrase_needs_confirmation(make_engine):
    player = FakePlayer()
    eng = make_engine(player=player)
    with pytest.raises(ConfirmationRequired):
        eng.speak("ground_alarm")
    assert player.played == []
    assert eng.limiter.remaining() == MAX_PLAYS_PER_MINUTE
    eng.speak("ground_alarm", confirmed=True)
    join_play(eng)
    assert len(player.played) == 1


@pytest.mark.parametrize("volume", [MAX_VOLUME + 0.01, 1.0, 0.0, -0.2])
def test_speak_bad_volume(make_engine, volume):
    player = FakePlayer()
    eng = make_engine(player=player)
    with pytest.raises(EngineError):
        eng.speak("cluck", volume=volume)
    assert player.played == []


@pytest.mark.parametrize("seconds", [0.5, 25.0])
def test_speak_bad_seconds(make_engine, seconds):
    eng = make_engine(player=FakePlayer())
    with pytest.raises(EngineError):
        eng.speak("cluck", seconds=seconds)
    assert eng.limiter.remaining() == MAX_PLAYS_PER_MINUTE


def test_speak_rate_limited(make_engine):
    player = FakePlayer()
    eng = make_engine(player=player)
    for _ in range(MAX_PLAYS_PER_MINUTE):
        eng.speak("cluck")
        join_play(eng)
    assert eng.limiter.remaining() == 0
    with pytest.raises(RateLimited):
        eng.speak("cluck")
    assert len(player.played) == MAX_PLAYS_PER_MINUTE
    assert eng.limiter.retry_after() > 0


def test_speak_busy_while_playing(make_engine):
    player = FakePlayer(blocking=True)
    eng = make_engine(player=player)
    eng.speak("cluck")
    assert wait_for(lambda: len(player.played) == 1)
    assert eng.playing
    assert eng.status()["playing"]
    with pytest.raises(Busy):
        eng.speak("chick_pleasure")
    player.release()
    join_play(eng)
    assert not eng.playing
    assert eng.limiter.remaining() == MAX_PLAYS_PER_MINUTE - 1  # the Busy attempt didn't count


def test_speak_emits_said_and_writes_wav(make_engine, tmp_path):
    player = FakePlayer()
    eng = make_engine(player=player, synth=FakeSynth(seconds=0.25), clock=Clock())
    said = eng.speak("cluck", volume=0.3, seconds=4.0)
    join_play(eng)
    assert set(said) == SAID_KEYS
    assert said["type"] == "said"
    assert said["phrase_id"] == "cluck"
    assert said["english"] == load_phrases()["cluck"].english
    assert said["reason"] == "manual" and said["in_reply_to"] is None
    assert said["time"] == T0
    assert said["duration"] == 0.25
    assert said["audio_url"] == f"/audio/said/{said['id']}.wav"
    assert of_type(eng.msgs, "said") == [said]
    assert list(eng.history) == [said]
    wav = tmp_path / "web" / "said" / f"{said['id']}.wav"
    audio, sr = sf.read(wav)
    assert sr == SR and len(audio) == int(0.25 * SR)
    assert eng._synth.rendered == [("cluck", 4.0)]
    played, psr, _ = player.played[0]
    assert psr == SR
    assert np.max(np.abs(played)) == pytest.approx(0.5 * 0.3, rel=1e-3)  # volume applied


def test_speak_records_play_window(make_engine):
    eng = make_engine(player=FakePlayer(), synth=FakeSynth(seconds=0.5), clock=Clock())
    eng.speak("cluck")
    assert eng._play_windows[-1] == pytest.approx((T0, T0 + 0.5 + live.ECHO_TAIL_S))


def test_preview_writes_wav_without_playing(make_engine, tmp_path):
    player = FakePlayer()
    eng = make_engine(player=player, synth=FakeSynth(seconds=0.2))
    out = eng.preview("ground_alarm")  # caution phrases may be previewed without confirmation
    assert out["ok"] is True and out["duration"] == 0.2
    name = out["audio_url"].removeprefix("/audio/preview/")
    assert (tmp_path / "web" / "preview" / name).is_file()
    assert player.played == []
    assert eng.limiter.remaining() == MAX_PLAYS_PER_MINUTE
    assert of_type(eng.msgs, "said") == []
    with pytest.raises(EngineError):
        eng.preview("nope")
    with pytest.raises(EngineError):
        eng.preview("cluck", seconds=0.5)


def test_preview_keeps_at_most_previews_kept(make_engine, tmp_path):
    eng = make_engine(synth=FakeSynth(seconds=0.01))
    urls = [eng.preview("cluck")["audio_url"] for _ in range(live.PREVIEWS_KEPT + 3)]
    files = list((tmp_path / "web" / "preview").glob("*.wav"))
    assert len(files) == live.PREVIEWS_KEPT
    assert len(set(urls)) == len(urls)
    assert (tmp_path / "web" / "preview" / urls[-1].removeprefix("/audio/preview/")).is_file()


# -- own playback -----------------------------------------------------------------------


def test_is_own_playback_overlap(make_engine):
    eng = make_engine()
    eng._play_windows = [(10.0, 12.0)]
    assert eng._is_own_playback(11.0, 11.5)
    assert eng._is_own_playback(9.0, 10.1)
    assert eng._is_own_playback(11.9, 13.0)
    assert eng._is_own_playback(9.0, 13.0)
    assert not eng._is_own_playback(9.0, 10.0)  # touching isn't overlapping
    assert not eng._is_own_playback(12.0, 13.0)
    assert not eng._is_own_playback(20.0, 21.0)


def test_own_playback_not_recorded_or_answered(make_engine, tmp_path):
    # Fixed clock: our 2 s playback (+ echo tail) at T0 covers the bursts at 1.0 and 1.8 s
    # of a stream that also starts at T0; the burst at 3.4 s is the bird.
    audio = make_audio(total_s=4.2, starts=[1.0, 1.8, 3.4])
    eng = make_engine(source=FakeSource(audio, hold=True), player=FakePlayer(), synth=FakeSynth(seconds=2.0),
                      clock=Clock())
    eng.speak("cluck")
    join_play(eng)
    eng.start_conversation(ConversationSettings(min_delay_s=0.05, max_delay_s=0.05, record=True))
    assert wait_for(lambda: any(m["reason"] == "conversation" for m in of_type(eng.msgs, "said")))
    heard = of_type(eng.msgs, "heard")
    assert [h["own_playback"] for h in heard] == [True, True, False]
    assert [h["clip_url"] is None for h in heard] == [True, True, False]
    reply = [m for m in of_type(eng.msgs, "said") if m["reason"] == "conversation"][0]
    assert reply["in_reply_to"] == heard[2]["id"]
    clips = list((tmp_path / "teach" / "sessions").glob("*/clips/*.wav"))
    assert len(clips) == 1


# -- listening --------------------------------------------------------------------------


def test_listening_emits_heard_events_until_demo_finishes(make_engine):
    eng = make_engine(classifier=FakeClassifier("crow", 0.95))
    eng.start_listening(record=False)
    assert eng.status()["mode"] in ("listening", "idle")  # may already have finished
    assert wait_for(lambda: eng._listen_thread is None and not eng.listening)
    heard = of_type(eng.msgs, "heard")
    assert len(heard) == len(BURSTS)
    for h, start in zip(heard, BURSTS):
        assert set(h) == HEARD_KEYS
        assert h["label"] == "crow" and h["confidence"] == 0.95
        assert h["phrase_id"] == "crow"
        assert h["english"] == load_phrases()["crow"].english
        assert h["tentative"] is False and h["unsure"] is False
        assert h["own_playback"] is False and h["clip_url"] is None
        assert h["welfare"] is None and h["call_type"] is None
        assert h["duration"] > 0.2
        assert h["time"] - eng._stream_start == pytest.approx(start, abs=0.1)
    assert len({h["id"] for h in heard}) == len(heard)
    notices = [m["message"] for m in of_type(eng.msgs, "notice")]
    assert any("Listening" in n for n in notices)
    assert any("Demo recording finished" in n for n in notices)
    assert eng.sources[0].closed
    assert eng.status()["mode"] == "idle"
    assert of_type(eng.msgs, "status")[-1]["mode"] == "idle"


def test_unsure_event(make_engine):
    eng = make_engine(classifier=FakeClassifier("cluck", 0.4))
    eng.start_listening(record=False)
    assert wait_for(lambda: eng._listen_thread is None)
    heard = of_type(eng.msgs, "heard")
    assert heard and all(h["unsure"] and h["phrase_id"] is None for h in heard)
    assert all(h["text"].startswith("(unsure") for h in heard)


def test_record_saves_clips_under_teach_root(make_engine, tmp_path):
    eng = make_engine(classifier=FakeClassifier("crow", 0.9))
    eng.start_listening(record=True)
    assert eng.status()["recording"] or eng._listen_thread is None
    assert wait_for(lambda: eng._listen_thread is None)
    heard = of_type(eng.msgs, "heard")
    assert len(heard) == len(BURSTS)
    for h in heard:
        url = h["clip_url"]
        assert url and url.startswith("/audio/clips/")
        session, sub, name = url.removeprefix("/audio/clips/").split("/")
        assert sub == "clips"
        assert (tmp_path / "teach" / "sessions" / session / "clips" / name).is_file()
    assert any("Saved 3 sounds" in m["message"] for m in of_type(eng.msgs, "notice"))


def test_confident_other_not_saved(make_engine, tmp_path):
    eng = make_engine(classifier=FakeClassifier("other", 0.95))
    eng.start_listening(record=True)
    assert wait_for(lambda: eng._listen_thread is None)
    heard = of_type(eng.msgs, "heard")
    assert len(heard) == len(BURSTS)
    assert all(h["clip_url"] is None and h["label"] == "other" and not h["unsure"] for h in heard)
    assert list((tmp_path / "teach").rglob("*.wav")) == []
    assert any("3 non-chicken sounds not saved" in m["message"] for m in of_type(eng.msgs, "notice"))


def test_busy_on_double_start_and_stop_listening(make_engine):
    eng = make_engine(source=FakeSource(hold=True))
    eng.start_listening(record=True)
    st = eng.status()
    assert st["mode"] == "listening" and st["listening"] and st["recording"]
    assert st["session"] and st["source"] == "fake source"
    with pytest.raises(Busy):
        eng.start_listening()
    with pytest.raises(Busy):
        eng.set_devices(1, 2)
    eng.msgs.clear()
    eng.stop_listening()
    assert any(m["message"].startswith("Stopped listening") for m in of_type(eng.msgs, "notice"))
    st = eng.status()
    assert st["mode"] == "idle" and not st["listening"] and not st["recording"] and st["session"] is None
    assert eng.sources[0].closed
    eng.set_devices(1, 2)  # allowed again once idle
    assert eng.status()["input_device"] == 1 and eng.status()["output_device"] == 2


# -- conversation -----------------------------------------------------------------------


def fast_settings(**kw):
    kw.setdefault("min_delay_s", 0.05)
    kw.setdefault("max_delay_s", 0.05)
    kw.setdefault("record", False)
    return ConversationSettings(**kw)


def test_conversation_replies_to_cluck(make_engine):
    eng = make_engine(source=FakeSource(hold=True), classifier=FakeClassifier("crow", 0.95), player=FakePlayer())
    # crowing back (confirmed) so the reply doesn't depend on the call-shape rules for clucks
    eng.start_conversation(fast_settings(max_replies=1, volume=0.3, open_with="none", crow_reply="crow"),
                           confirmed=True)
    assert eng.status()["mode"] == "conversation"
    assert eng.status()["conversation"]["max_replies"] == 1
    assert wait_for(lambda: of_type(eng.msgs, "said"))
    said = of_type(eng.msgs, "said")
    assert len(said) == 1
    heard = of_type(eng.msgs, "heard")
    assert said[0]["reason"] == "conversation"
    assert said[0]["phrase_id"] == "crow"
    assert said[0]["in_reply_to"] == heard[0]["id"]
    # max_replies=1: the conversation ends by itself but listening continues
    assert wait_for(lambda: eng.status()["mode"] == "listening")
    assert any("limit of 1 replies" in m["message"] for m in of_type(eng.msgs, "notice"))
    assert eng.listening


@pytest.mark.parametrize("unsupported, expected", [((), "brooding_cluck"), (("brooding_cluck",), "cluck")])
def test_conversation_answers_chick_distress_with_a_playable_cluck(make_engine, unsupported, expected):
    synth = FakeSynth(unsupported=unsupported)
    eng = make_engine(source=FakeSource(hold=True), classifier=FakeClassifier("chick_distress", 0.95),
                      player=FakePlayer(), synth=synth)
    eng.start_conversation(fast_settings(open_with="none"))
    assert wait_for(lambda: of_type(eng.msgs, "said"))
    assert of_type(eng.msgs, "said")[0]["phrase_id"] == expected
    assert (expected, None) in synth.rendered  # natural length for the call type


def test_conversation_never_answers_alarms_and_shows_welfare_notice(make_engine):
    eng = make_engine(source=FakeSource(), classifier=FakeClassifier("alarm", 0.95), player=FakePlayer())
    eng.start_conversation(fast_settings(open_with="none", crow_reply="crow"), confirmed=True)
    assert wait_for(lambda: eng._listen_thread is None)
    heard = of_type(eng.msgs, "heard")
    assert heard and all(h["welfare"] and h["phrase_id"].endswith("alarm") for h in heard)
    welfare = [m for m in of_type(eng.msgs, "notice") if m["level"] == "welfare"]
    assert len(welfare) == len(heard)
    assert of_type(eng.msgs, "said") == []


def test_no_cluck_clips_means_the_app_waits_for_the_birds(make_engine):
    eng = make_engine(source=FakeSource(hold=True), classifier=FakeClassifier("other", 0.95),
                      player=FakePlayer(), synth=FakeSynth(unsupported=("cluck",)))
    eng.start_conversation(fast_settings())
    assert any("no cluck clips" in m["message"] for m in of_type(eng.msgs, "notice"))
    time.sleep(1.3)
    assert of_type(eng.msgs, "said") == []


def test_conversation_crow_back_needs_confirmation(make_engine):
    eng = make_engine(source=FakeSource(hold=True))
    with pytest.raises(ConfirmationRequired, match="rooster"):
        eng.start_conversation(fast_settings(crow_reply="crow"))
    assert not eng.listening and eng.status()["mode"] == "idle"
    eng.start_conversation(fast_settings(crow_reply="crow"), confirmed=True)
    assert eng.status()["mode"] == "conversation"
    with pytest.raises(Busy):
        eng.start_conversation(fast_settings())


def test_conversation_invalid_settings(make_engine):
    eng = make_engine(source=FakeSource(hold=True))
    with pytest.raises(ValueError):
        eng.start_conversation(fast_settings(volume=0.95))
    assert not eng.listening


def test_conversation_ends_after_max_minutes(make_engine):
    clock = Clock(time.time())
    eng = make_engine(source=FakeSource(hold=True), classifier=FakeClassifier("other", 0.95), clock=clock)
    eng.start_conversation(fast_settings(max_minutes=0.5))
    assert eng.status()["mode"] == "conversation"
    clock.t += 31
    assert wait_for(lambda: eng.status()["mode"] == "listening")
    assert any("0.5-minute limit" in m["message"] for m in of_type(eng.msgs, "notice"))


def _manual_policy(eng, **kw):
    eng._policy = ConversationPolicy(fast_settings(**kw), started_at=time.time(), min_gap_s=15.0)
    return eng._policy


HEARD_CALL = {"type": "heard", "id": "h42", "label": "cluck", "phrase_id": "cluck", "unsure": False,
              "own_playback": False, "welfare": None}


def test_turn_taking_drops_reply_while_bird_keeps_going(make_engine, monkeypatch):
    monkeypatch.setattr(live, "TURN_WAIT_S", 0.01)
    player = FakePlayer()
    eng = make_engine(player=player)
    policy = _manual_policy(eng)
    eng._detector = SimpleNamespace(active=True)
    eng._maybe_reply(HEARD_CALL)
    assert policy.pending is not None
    assert wait_for(lambda: policy.pending is None, timeout=3)
    assert player.played == [] and of_type(eng.msgs, "said") == []
    assert policy.replies == 0
    assert eng.limiter.remaining() == MAX_PLAYS_PER_MINUTE


def test_turn_taking_waits_then_replies(make_engine, monkeypatch):
    monkeypatch.setattr(live, "TURN_WAIT_S", 0.02)
    player = FakePlayer()
    eng = make_engine(player=player)
    policy = _manual_policy(eng)
    det = SimpleNamespace(active=True)
    eng._detector = det
    eng._maybe_reply(HEARD_CALL)
    time.sleep(0.08)
    assert of_type(eng.msgs, "said") == []  # still waiting for the bird
    det.active = False
    assert wait_for(lambda: of_type(eng.msgs, "said"), timeout=3)
    said = of_type(eng.msgs, "said")[0]
    assert said["in_reply_to"] == "h42" and said["reason"] == "conversation"
    # `said` is emitted from inside speak(), just before the policy records the reply
    assert wait_for(lambda: policy.replies == 1 and policy.pending is None, timeout=3)


def test_send_reply_ignores_stale_reply(make_engine):
    player = FakePlayer()
    eng = make_engine(player=player)
    policy = _manual_policy(eng)
    reply = policy.decide(HEARD_CALL, time.time())
    eng._reply_timer = None
    policy.dropped()  # e.g. stopped/replaced meanwhile
    eng._send_reply(reply, 0)
    assert player.played == []


def test_send_reply_rate_limited_is_dropped_with_notice(make_engine):
    player = FakePlayer()
    eng = make_engine(player=player)
    for _ in range(MAX_PLAYS_PER_MINUTE):
        eng.speak("cluck")
        join_play(eng)
    policy = _manual_policy(eng)
    reply = policy.decide(HEARD_CALL, time.time())
    eng._send_reply(reply, 0)
    assert policy.pending is None and policy.replies == 0
    assert any(m["level"] == "warning" and "Skipped a reply" in m["message"]
               for m in of_type(eng.msgs, "notice"))


def test_stop_conversation_cancels_pending_reply(make_engine):
    player = FakePlayer()
    eng = make_engine(player=player)
    _manual_policy(eng, min_delay_s=0.2, max_delay_s=0.2)
    eng._maybe_reply(HEARD_CALL)
    eng.stop_conversation()
    time.sleep(0.3)
    assert player.played == []
    assert eng.status()["conversation"] is None


def test_stop_all_stops_everything(make_engine):
    eng = make_engine(source=FakeSource(hold=True), synth=FakeSynth(seconds=0.3))  # audio_out=False: silent
    eng.start_conversation(fast_settings(record=True))
    eng.speak("cluck")
    assert eng.status()["mode"] == "conversation"
    eng.stop_all()
    st = eng.status()
    assert st["mode"] == "idle" and not st["listening"] and st["conversation"] is None and not st["recording"]
    assert eng.sources[0].closed
    assert of_type(eng.msgs, "status")[-1]["mode"] == "idle"


def test_demo_auto_stop_does_not_kill_a_new_session(make_engine):
    eng = make_engine()
    sources = iter([FakeSource(), FakeSource(hold=True)])
    eng.source_factory = lambda sr, dev: next(sources)
    gate = threading.Event()
    real_stop = eng._stop_session

    def slow_stop(gen):  # widen the window between the listen thread ending and the auto-stop running
        if gen is not None:
            gate.wait(5)
        real_stop(gen)

    eng._stop_session = slow_stop
    eng.start_listening(record=False)
    assert wait_for(lambda: not eng.listening)  # demo finished; auto-stop pending
    eng.start_listening(record=False)  # user starts the microphone again
    assert eng.listening
    gate.set()
    time.sleep(0.3)
    assert eng.listening  # regression: the stale auto-stop used to stop the new session
