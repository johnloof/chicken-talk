"""Web app server (chicken_talk/web/server.py) against the API contract in docs/web_api.md.

The engine behind the app uses fakes for the microphone, classifier, synthesizer and
player, and tmp_path for all files, so no device is opened and no real data touched.
"""

import threading
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from chicken_talk import live, synthesize, teach
from chicken_talk.classify import Prediction
from chicken_talk.conversation import ConversationSettings
from chicken_talk.live import LiveEngine
from chicken_talk.synthesize import MAX_PLAYS_PER_MINUTE, MAX_VOLUME, PlaybackLimiter
from chicken_talk.vocabulary import load_phrases
from chicken_talk.web import server
from chicken_talk.web.server import create_app

SR = 44_100
STATUS_KEYS = {"mode", "listening", "recording", "session", "source", "audio_out", "plays_left",
               "plays_per_minute", "max_volume", "default_volume", "input_device", "output_device",
               "conversation", "host_warning"}
PHRASE_KEYS = {"id", "english", "vocalization", "evidence", "notes", "playable", "unavailable_reason",
               "caution", "warning", "has_length", "recognition", "sources"}


def make_audio(total_s=3.0, starts=(1.0, 1.8), dur=0.3, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 0.001, int(total_s * SR)).astype("float32")
    for k, s in enumerate(starts):
        i, n = int(s * SR), int(dur * SR)
        t = np.arange(n) / SR
        x[i:i + n] += (0.1 * np.sin(2 * np.pi * (3000.0 + 1000 * k) * t)).astype("float32")
    return x


class FakeSource:
    """Synthetic bursts, then quiet noise forever (hold=True) or finished()."""

    def __init__(self, hold=True):
        self.audio, self.hold, self.pos, self.name = make_audio(), hold, 0, "fake source"

    def read(self, timeout=0.2):
        if self.pos < len(self.audio):
            self.pos += live.BLOCK
            return self.audio[self.pos - live.BLOCK:self.pos]
        time.sleep(0.02)
        return np.zeros(live.BLOCK, dtype="float32") + 1e-4 if self.hold else None

    def finished(self):
        return not self.hold and self.pos >= len(self.audio)

    def close(self):
        pass


class FakeClassifier:
    def predict(self, audio, sr):
        return Prediction("crow", 0.95, {"crow": 0.95})


class FakeSynth:
    def render(self, phrase, seconds=6.0):
        t = np.arange(int(0.1 * SR)) / SR
        return (0.5 * np.sin(2 * np.pi * 3000 * t)).astype("float32")

    def is_supported(self, phrase):
        return phrase.vocalization in ("cluck", "chick_pleasure")


def wait_for(cond, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return cond()


def _snapshot(path):
    if not path.exists():
        return None
    return sorted((str(p), p.stat().st_mtime_ns) for p in path.rglob("*")) if path.is_dir() else path.stat().st_mtime_ns


@pytest.fixture(autouse=True)
def real_data_untouched():
    paths = [teach.TEACH_DIR, live.WEB_DIR, synthesize.PLAYBACK_LOG]
    before = [_snapshot(p) for p in paths]
    yield
    assert [_snapshot(p) for p in paths] == before


@pytest.fixture
def engine(tmp_path):
    # audio_out=False -> silent_player (sleeps for the 0.1 s clip; never touches sounddevice)
    eng = LiveEngine(classifier=FakeClassifier(), synthesizer=FakeSynth(), phrases=load_phrases(),
                     source_factory=lambda sr, dev: FakeSource(), audio_out=False,
                     limiter=PlaybackLimiter(tmp_path / "log.json"), teach_root=tmp_path / "teach",
                     web_dir=tmp_path / "web", source_name="fake source")
    yield eng
    eng.stop_all()


@pytest.fixture
def client(engine):
    with TestClient(create_app(engine)) as c:
        yield c


def join_play(engine):
    if engine._play_thread is not None:
        engine._play_thread.join(5)


def recv_until(ws, kind, limit=200):
    for _ in range(limit):
        msg = ws.receive_json()
        if msg["type"] == kind:
            return msg
    raise AssertionError(f"no {kind!r} message")


# -- read-only endpoints ----------------------------------------------------------------


def test_status(client):
    r = client.get("/api/status")
    assert r.status_code == 200
    st = r.json()
    assert STATUS_KEYS <= set(st)
    assert st["mode"] == "idle" and st["listening"] is False and st["conversation"] is None
    assert st["plays_left"] == MAX_PLAYS_PER_MINUTE and st["max_volume"] == MAX_VOLUME
    assert st["audio_out"] is False and st["source"] == "fake source"


def test_phrases(client):
    r = client.get("/api/phrases")
    assert r.status_code == 200
    data = r.json()
    assert [p["id"] for p in data] == list(load_phrases())  # phrases.json order
    by_id = {p["id"]: p for p in data}
    for p in data:
        assert set(p) == PHRASE_KEYS
        assert p["playable"] == (p["unavailable_reason"] is None)
        assert p["has_length"] is False
        if p["caution"]:
            assert p["warning"]
    assert by_id["cluck"]["playable"] and not by_id["cluck"]["caution"]
    assert by_id["chick_pleasure"]["playable"]
    for pid in ("crow", "aerial_alarm", "ground_alarm", "distress_squawk", "chick_distress"):
        assert by_id[pid]["caution"], pid
    assert not by_id["aerial_alarm"]["playable"]
    assert by_id["gakel"]["unavailable_reason"].startswith("No recordings of this sound yet")


def test_conversation_defaults(client):
    r = client.get("/api/conversation/defaults")
    assert r.status_code == 200
    assert r.json() == ConversationSettings().to_dict()


def test_index_page(client):
    if not (server.STATIC_DIR / "index.html").exists():
        pytest.skip("front end not built yet")
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]


# -- speak ------------------------------------------------------------------------------


def test_speak_preview_audio_fetchable(client, engine):
    r = client.post("/api/speak", json={"phrase_id": "cluck", "seconds": 4, "target": "preview"})
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True and body["duration"] == 0.1
    assert body["audio_url"].startswith("/audio/preview/")
    a = client.get(body["audio_url"])
    assert a.status_code == 200
    assert a.headers["content-type"] == "audio/wav"
    assert a.content[:4] == b"RIFF"
    assert engine.limiter.remaining() == MAX_PLAYS_PER_MINUTE  # previews aren't rate limited


def test_speak_bird_returns_said(client, engine):
    r = client.post("/api/speak", json={"phrase_id": "cluck", "volume": 0.4})
    assert r.status_code == 200
    said = r.json()["said"]
    assert said["type"] == "said" and said["phrase_id"] == "cluck" and said["reason"] == "manual"
    a = client.get(said["audio_url"])
    assert a.status_code == 200 and a.headers["content-type"] == "audio/wav"
    join_play(engine)
    assert client.get("/api/status").json()["plays_left"] == MAX_PLAYS_PER_MINUTE - 1


@pytest.mark.parametrize("payload", [
    {"phrase_id": "nope"},
    {"phrase_id": "cluck", "volume": MAX_VOLUME + 0.1},
    {"phrase_id": "cluck", "volume": 0},
    {"phrase_id": "cluck", "seconds": 0.5},
    {"phrase_id": "cluck", "seconds": 30.0, "target": "preview"},
    {"phrase_id": "nope", "target": "preview"},
])
def test_speak_bad_request(client, payload):
    r = client.post("/api/speak", json=payload)
    assert r.status_code == 400
    assert r.json()["detail"]


def test_speak_bad_target_is_rejected(client):
    assert client.post("/api/speak", json={"phrase_id": "cluck", "target": "neighbours"}).status_code == 422


def test_speak_needs_confirmation(client, engine):
    r = client.post("/api/speak", json={"phrase_id": "ground_alarm"})
    assert r.status_code == 409
    assert r.json()["needs_confirmation"] is True and r.json()["detail"]
    assert engine.limiter.remaining() == MAX_PLAYS_PER_MINUTE


def test_speak_rate_limited(client, engine):
    for _ in range(MAX_PLAYS_PER_MINUTE):
        assert client.post("/api/speak", json={"phrase_id": "cluck"}).status_code == 200
        join_play(engine)
    r = client.post("/api/speak", json={"phrase_id": "cluck"})
    assert r.status_code == 429
    assert 0 < r.json()["retry_after"] <= 60
    assert r.json()["detail"]


def test_speak_busy(client, engine):
    gate = threading.Event()
    engine.player = lambda audio, sr, dev: gate.wait(5)
    try:
        assert client.post("/api/speak", json={"phrase_id": "cluck"}).status_code == 200
        r = client.post("/api/speak", json={"phrase_id": "cluck"})
        assert r.status_code == 409
        assert "needs_confirmation" not in r.json()
    finally:
        gate.set()
        join_play(engine)


# -- listening, devices, conversation ---------------------------------------------------


def test_listen_start_stop(client):
    r = client.post("/api/listen/start", json={"record": False})
    assert r.status_code == 200
    assert r.json()["mode"] == "listening" and r.json()["listening"] and not r.json()["recording"]
    assert client.post("/api/listen/start", json={"record": False}).status_code == 409
    r = client.post("/api/listen/stop")
    assert r.status_code == 200
    assert r.json()["mode"] == "idle" and not r.json()["listening"]


def test_listen_start_no_microphone(client, engine):
    def broken(sr, dev):
        raise OSError("no input device")

    engine.source_factory = broken
    r = client.post("/api/listen/start", json={"record": False})
    assert r.status_code == 400
    assert "no input device" in r.json()["detail"]
    assert client.get("/api/status").json()["mode"] == "idle"


def test_devices_only_while_idle(client):
    r = client.post("/api/devices", json={"input_device": 3, "output_device": None})
    assert r.status_code == 200 and r.json()["input_device"] == 3
    client.post("/api/listen/start", json={"record": False})
    r = client.post("/api/devices", json={"input_device": 1, "output_device": 2})
    assert r.status_code == 409
    assert client.get("/api/status").json()["input_device"] == 3


def test_get_devices_shape(client, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "sounddevice", None)  # import fails -> error branch, no device query
    r = client.get("/api/devices")
    assert r.status_code == 200
    assert r.json()["inputs"] == [] and r.json()["outputs"] == [] and r.json()["error"]


@pytest.mark.parametrize("bad", [{"volume": 0.95}, {"crow_reply": "loud"}, {"max_replies": 0},
                                 {"min_delay_s": 3, "max_delay_s": 1}, {"open_with": "song"}])
def test_conversation_invalid_settings(client, bad):
    r = client.post("/api/conversation/start", json=bad)
    assert r.status_code == 400
    assert r.json()["detail"]
    assert client.get("/api/status").json()["mode"] == "idle"


def test_conversation_crow_back_needs_confirmation(client):
    r = client.post("/api/conversation/start", json={"crow_reply": "crow"})
    assert r.status_code == 409 and r.json()["needs_confirmation"] is True
    assert client.get("/api/status").json()["mode"] == "idle"
    r = client.post("/api/conversation/start", json={"crow_reply": "crow", "confirmed": True})
    assert r.status_code == 200 and r.json()["mode"] == "conversation"


def test_conversation_start_stop(client):
    r = client.post("/api/conversation/start", json={"record": False, "max_replies": 3})
    assert r.status_code == 200
    st = r.json()
    assert st["mode"] == "conversation" and st["listening"]
    assert st["conversation"]["max_replies"] == 3 and st["conversation"]["settings"]["record"] is False
    assert client.post("/api/conversation/start", json={}).status_code == 409
    r = client.post("/api/conversation/stop")
    assert r.json()["mode"] == "listening" and r.json()["conversation"] is None
    r = client.post("/api/listen/stop")
    assert r.json()["mode"] == "idle"


def test_listen_stop_also_ends_conversation(client):
    client.post("/api/conversation/start", json={"record": False})
    r = client.post("/api/listen/stop")
    assert r.json()["mode"] == "idle" and r.json()["conversation"] is None


def test_stop_everything(client):
    client.post("/api/conversation/start", json={"record": True})
    client.post("/api/speak", json={"phrase_id": "cluck"})
    r = client.post("/api/stop")
    assert r.status_code == 200
    st = r.json()
    assert st["mode"] == "idle" and not st["listening"] and st["conversation"] is None and not st["recording"]


# -- audio file path safety -------------------------------------------------------------


@pytest.mark.parametrize("url", [
    "/audio/said/..%2F..%2Fx.wav",
    "/audio/said/..%2Flog.json",
    "/audio/said/nothing_here.wav",
    "/audio/said/x.mp3",
    "/audio/preview/bad name.wav",
    "/audio/preview/..%2F..%2Flog.json",
    "/audio/preview/p123.wav",
    "/audio/clips/not-a-session/clips/x.wav",
    "/audio/clips/..%2F..%2F/clips/x.wav",
    "/audio/clips/20240101-120000/clips/..%2F..%2Fx.wav",
    "/audio/clips/20240101-120000/clips/00000.wav",
])
def test_audio_path_safety(client, tmp_path, url):
    (tmp_path / "x.wav").write_bytes(b"RIFF secret")  # a file outside the served folders
    r = client.get(url)
    assert r.status_code == 404
    assert b"secret" not in r.content


def test_recorded_clip_is_served(client, engine, tmp_path):
    client.post("/api/listen/start", json={"record": True})
    assert wait_for(lambda: any(m["type"] == "heard" and m["clip_url"] for m in list(engine.history)))
    url = next(m["clip_url"] for m in engine.history if m["type"] == "heard" and m["clip_url"])
    r = client.get(url)
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav"


# -- websocket --------------------------------------------------------------------------


def test_ws_status_then_history(client, engine):
    said = client.post("/api/speak", json={"phrase_id": "cluck"}).json()["said"]
    join_play(engine)
    with client.websocket_connect("/ws") as ws:
        first = ws.receive_json()
        assert first["type"] == "status" and STATUS_KEYS <= set(first)
        assert ws.receive_json() == said  # backlog replayed after the status


def test_ws_live_messages(client, engine):
    with client.websocket_connect("/ws") as ws:
        assert ws.receive_json()["type"] == "status"
        client.post("/api/listen/start", json={"record": False})
        heard = recv_until(ws, "heard")
        assert heard["label"] == "crow" and heard["own_playback"] is False
        r = client.post("/api/speak", json={"phrase_id": "cluck"})
        said = recv_until(ws, "said")
        assert said == r.json()["said"]
        client.post("/api/stop")
        status = recv_until(ws, "status")
        while status["mode"] != "idle":
            status = recv_until(ws, "status")
        join_play(engine)
