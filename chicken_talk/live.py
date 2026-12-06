"""Live engine behind the web app: listen, caption, record, speak and converse.

One background thread reads audio (microphone, or a demo file paced in real
time), runs the event detector, classifier, call-type rules and interpreter,
optionally saves the flock's sounds as Teach-mode clips, and - in
conversation mode - schedules replies. Playback runs on its own thread.

Welfare notices (alarm calls, the frustration call, chicks in distress for a
long time) are sent as `notice` messages with level "welfare", as well as in
the `heard` message's `welfare` field.

Own-voice suppression: the microphone hears the app's own playback, so any
sound overlapping a playback window (plus ECHO_TAIL_S) is marked
`own_playback` and never answered.

Everything is reported to subscribers as plain dicts (see docs/web_api.md).
"""

from __future__ import annotations

import itertools
import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path

import numpy as np
import soundfile as sf

from .config import DATA_DIR, SAMPLE_RATE
from .conversation import ConversationPolicy, ConversationSettings, Reply
from .synthesize import (DEFAULT_VOLUME, MAX_PLAYS_PER_MINUTE, MAX_VOLUME, ConfirmationRequired,
                         PlaybackLimiter, RateLimited, UnsupportedPhrase, find_phrase)

WEB_DIR = DATA_DIR / "web"
ECHO_TAIL_S = 0.7  # room echo + detector merge gap + padding after our playback ends
HISTORY = 50
PREVIEWS_KEPT = 20
BLOCK = 2048
TURN_WAIT_S = 0.5  # if the bird is mid-sound when a reply is due, wait this long and re-check
TURN_MAX_WAITS = 8


class Busy(Exception):
    """Something is already playing, or the engine is in the wrong state."""


class EngineError(Exception):
    pass


# -- audio sources ------------------------------------------------------------------------


class MicSource:
    def __init__(self, sr: int, device: int | None = None):
        import sounddevice as sd

        self.q: queue.Queue[np.ndarray] = queue.Queue()
        self.stream = sd.InputStream(device=device, channels=1, samplerate=sr, blocksize=BLOCK,
                                     dtype="float32", callback=lambda d, f, t, s: self.q.put(d[:, 0].copy()))
        self.stream.start()
        self.name = "microphone"

    def read(self, timeout: float = 0.2) -> np.ndarray | None:
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return None

    def finished(self) -> bool:
        return False

    def close(self) -> None:
        self.stream.stop()
        self.stream.close()


class DemoFileSource:
    """Plays a recording into the pipeline in real time, as if it were the microphone."""

    def __init__(self, path: Path, sr: int, realtime: bool = True):
        audio, file_sr = sf.read(path, dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
        if file_sr != sr:
            import librosa

            audio = librosa.resample(audio, orig_sr=file_sr, target_sr=sr)
        self.audio, self.sr, self.realtime = audio, sr, realtime
        self.pos, self.t0 = 0, time.monotonic()
        self.name = f"demo: {Path(path).name}"

    def read(self, timeout: float = 0.2) -> np.ndarray | None:
        if self.pos >= len(self.audio):
            return None
        if self.realtime:
            due = self.t0 + self.pos / self.sr
            delay = due - time.monotonic()
            if delay > 0:
                time.sleep(min(delay, timeout))
                if time.monotonic() < due:
                    return None
        block = self.audio[self.pos:self.pos + BLOCK]
        self.pos += BLOCK
        return block

    def finished(self) -> bool:
        return self.pos >= len(self.audio)

    def close(self) -> None:
        pass


def speaker_player(audio: np.ndarray, sr: int, device: int | None) -> None:
    import sounddevice as sd

    sd.play(audio, sr, device=device)
    sd.wait()


def silent_player(audio: np.ndarray, sr: int, device: int | None) -> None:
    """--no-audio-out: take as long as the audio would, but make no sound."""
    time.sleep(len(audio) / sr)


# -- engine -------------------------------------------------------------------------------


class LiveEngine:
    def __init__(self, *, classifier=None, synthesizer=None, phrases=None,
                 source_factory: Callable[[int, int | None], object] | None = None,
                 player: Callable[[np.ndarray, int, int | None], None] = speaker_player,
                 audio_out: bool = True, limiter: PlaybackLimiter | None = None,
                 teach_root: Path | None = None, web_dir: Path = WEB_DIR,
                 clock: Callable[[], float] = time.time, sample_rate: int = SAMPLE_RATE,
                 source_name: str = "microphone"):
        from .vocabulary import load_phrases

        self.sr = sample_rate
        self.clock = clock
        self._classifier = classifier
        self._synth = synthesizer
        self.phrases = phrases or load_phrases()
        self.source_factory = source_factory or (lambda sr, dev: MicSource(sr, dev))
        self.source_name = source_name
        self.player = player if audio_out else silent_player
        self.audio_out = audio_out
        self.limiter = limiter or PlaybackLimiter()
        self.teach_root = teach_root
        self.web_dir = Path(web_dir)
        (self.web_dir / "said").mkdir(parents=True, exist_ok=True)
        (self.web_dir / "preview").mkdir(parents=True, exist_ok=True)

        self.input_device: int | None = None
        self.output_device: int | None = None
        self.host_warning: str | None = None

        self._lock = threading.RLock()
        self._subscribers: list[Callable[[dict], None]] = []
        self.history: deque[dict] = deque(maxlen=HISTORY)
        self._ids = itertools.count(1)

        self._listen_thread: threading.Thread | None = None
        self._stop_listen = threading.Event()
        self._detector = None
        self._recorder = None
        self._stream_start = 0.0
        self._listen_gen = 0  # increments per listening session (guards the demo auto-stop)

        self._play_thread: threading.Thread | None = None
        self._play_windows: list[tuple[float, float]] = []

        self._policy: ConversationPolicy | None = None
        from .interpret import Context

        self._context = Context()  # recent sounds, for situation-dependent call captions
        self._reply_timer: threading.Timer | None = None

    # -- lazy heavy objects ---------------------------------------------------------

    @property
    def classifier(self):
        if self._classifier is None:
            from .classify import Classifier

            self._classifier = Classifier()
        return self._classifier

    @property
    def synth(self):
        if self._synth is None:
            from .synthesize import Synthesizer

            self._synth = Synthesizer(phrases=self.phrases)
        return self._synth

    # -- pub/sub --------------------------------------------------------------------

    def subscribe(self, callback: Callable[[dict], None]) -> Callable[[], None]:
        with self._lock:
            self._subscribers.append(callback)
        return lambda: self._unsubscribe(callback)

    def _unsubscribe(self, callback) -> None:
        with self._lock:
            if callback in self._subscribers:
                self._subscribers.remove(callback)

    def _emit(self, msg: dict) -> None:
        if msg["type"] in ("heard", "said"):
            self.history.append(msg)
        for cb in list(self._subscribers):
            try:
                cb(msg)
            except Exception:  # a broken client must not stop the engine
                pass

    def notice(self, message: str, level: str = "info") -> None:
        self._emit({"type": "notice", "level": level, "message": message})

    def _emit_status(self) -> None:
        self._emit({"type": "status", **self.status()})

    # -- status ---------------------------------------------------------------------

    @property
    def listening(self) -> bool:
        return self._listen_thread is not None and self._listen_thread.is_alive()

    @property
    def playing(self) -> bool:
        return self._play_thread is not None and self._play_thread.is_alive()

    def status(self) -> dict:
        with self._lock:
            mode = "conversation" if self._policy else ("listening" if self.listening else "idle")
            return {
                "mode": mode, "listening": self.listening, "recording": self._recorder is not None,
                "session": self._recorder.session.name if self._recorder else None,
                "source": self.source_name, "audio_out": self.audio_out, "playing": self.playing,
                "plays_left": self.limiter.remaining(), "plays_per_minute": MAX_PLAYS_PER_MINUTE,
                "max_volume": MAX_VOLUME, "default_volume": DEFAULT_VOLUME,
                "input_device": self.input_device, "output_device": self.output_device,
                "conversation": self._policy.status() if self._policy else None,
                "host_warning": self.host_warning,
            }

    def phrase_list(self) -> list[dict]:
        out = []
        for p in self.phrases.values():
            try:
                playable = self.synth.is_supported(p)
                reason = None if playable else (
                    "No recordings of this sound yet (add Freesound clips or label your own in Teach mode)")
            except FileNotFoundError:
                playable, reason = False, "No clip bank yet: run `chicken-talk build-bank`"
            out.append({"id": p.id, "english": p.english, "vocalization": p.vocalization,
                        "evidence": p.evidence, "notes": p.notes, "playable": playable,
                        "unavailable_reason": reason, "caution": p.playback_caution,
                        "warning": p.warning or None, "has_length": False,
                        "recognition": p.recognition or None, "sources": list(p.sources)})
        return out

    def set_devices(self, input_device: int | None, output_device: int | None) -> None:
        with self._lock:
            if self.listening or self.playing:
                raise Busy("Stop listening and playback before changing devices.")
            self.input_device, self.output_device = input_device, output_device
        self._emit_status()

    # -- speaking -------------------------------------------------------------------

    def _render(self, phrase_id: str, seconds: float | None) -> tuple[object, np.ndarray]:
        try:
            phrase = find_phrase(phrase_id, self.phrases)
        except KeyError as e:
            raise EngineError(str(e).strip("'\"")) from None
        if seconds is not None and not 1.0 <= seconds <= 20.0:
            raise EngineError("seconds must be 1-20")
        try:
            audio = self.synth.render(phrase, seconds=seconds)
        except UnsupportedPhrase as e:
            raise EngineError(str(e)) from None
        return phrase, audio

    def preview(self, phrase_id: str, seconds: float | None = None) -> dict:
        _, audio = self._render(phrase_id, seconds)
        token = f"p{int(self.clock() * 1000)}{next(self._ids)}"
        sf.write(self.web_dir / "preview" / f"{token}.wav", audio, self.sr, subtype="PCM_16")
        old = sorted((self.web_dir / "preview").glob("*.wav"), key=lambda p: p.stat().st_mtime)
        for p in old[:-PREVIEWS_KEPT]:
            p.unlink(missing_ok=True)
        return {"ok": True, "audio_url": f"/audio/preview/{token}.wav", "duration": round(len(audio) / self.sr, 2)}

    def speak(self, phrase_id: str, *, volume: float = DEFAULT_VOLUME, seconds: float | None = None,
              confirmed: bool = False, reason: str = "manual", in_reply_to: str | None = None,
              on_done: Callable[[], None] | None = None) -> dict:
        """Play a phrase to the bird (non-blocking). Raises on any safety check."""
        if not 0.0 < volume <= MAX_VOLUME:
            raise EngineError(f"volume must be in (0, {MAX_VOLUME}]")
        phrase = find_phrase(phrase_id, self.phrases) if phrase_id in self.phrases else None
        if phrase is None:
            raise EngineError(f"Unknown phrase {phrase_id!r}")
        if phrase.playback_caution and not confirmed:
            raise ConfirmationRequired(phrase.warning or f"'{phrase.id}' needs confirmation.")
        if self.playing:
            raise Busy("Already playing; wait for it to finish.")
        phrase, audio = self._render(phrase_id, seconds)  # done outside the lock
        with self._lock:
            if self.playing:  # re-check: another speak may have started meanwhile
                raise Busy("Already playing; wait for it to finish.")
            self.limiter.check_and_record()  # raises RateLimited
            sid = f"s{int(self.clock() * 1000)}{next(self._ids)}"
            sf.write(self.web_dir / "said" / f"{sid}.wav", audio, self.sr, subtype="PCM_16")
            start = self.clock()
            duration = len(audio) / self.sr
            self._context.said(phrase.vocalization, start, duration)
            self._play_windows.append((start, start + duration + ECHO_TAIL_S))
            self._play_windows = [w for w in self._play_windows if w[1] > start - 60]
            said = {"type": "said", "id": sid, "time": start, "phrase_id": phrase.id, "english": phrase.english,
                    "duration": round(duration, 2), "reason": reason, "in_reply_to": in_reply_to,
                    "audio_url": f"/audio/said/{sid}.wav"}

            def run():
                try:
                    self.player(audio * volume, self.sr, self.output_device)
                except Exception as e:  # noqa: BLE001
                    self.notice(f"Playback failed: {e}", "error")
                finally:
                    if on_done:
                        on_done()
                    self._emit_status()

            self._play_thread = threading.Thread(target=run, name="chicken-play", daemon=True)
            self._play_thread.start()
        self._emit(said)
        self._emit_status()
        return said

    def _is_playable(self, phrase_id: str) -> bool:
        phrase = self.phrases.get(phrase_id)
        if phrase is None:
            return False
        try:
            return bool(self.synth.is_supported(phrase))
        except FileNotFoundError:
            return False

    def _is_own_playback(self, start: float, end: float) -> bool:
        return any(start < w_end and end > w_start for w_start, w_end in self._play_windows)

    # -- listening ------------------------------------------------------------------

    def start_listening(self, record: bool = True) -> None:
        from .capture import EventDetector

        with self._lock:
            if self.listening:
                raise Busy("Already listening.")
            source = self.source_factory(self.sr, self.input_device)  # may raise (no mic, ...)
            self.source_name = getattr(source, "name", self.source_name)
            self._detector = EventDetector(self.sr)
            from .interpret import Context

            self._context = Context()
            self._stream_start = self.clock()
            self._recorder = None
            if record:
                from .teach import Recorder, new_session

                self._recorder = Recorder(new_session(self.teach_root, self.clock, started=self._stream_start),
                                          self._stream_start)
            self._stop_listen.clear()
            self._listen_gen += 1
            self._listen_thread = threading.Thread(target=self._listen_loop, args=(source, self._listen_gen),
                                                   name="chicken-listen", daemon=True)
            self._listen_thread.start()
        self.notice(f"Listening ({self.source_name})" + (", saving the flock's sounds" if record else ""))
        self._emit_status()

    def stop_listening(self) -> None:
        self._stop_session(None)

    def _stop_session(self, gen: int | None) -> None:
        """Stop listening. With gen set (demo auto-stop), only if that session is still
        the current one: the check and the stop signal happen under one lock, so a
        session started in the meantime is never stopped by a stale request."""
        with self._lock:
            if gen is not None and gen != self._listen_gen:
                return
            self.stop_conversation(reason=None)
            self._stop_listen.set()
            t = self._listen_thread
            my_gen = self._listen_gen
        if t and t is not threading.current_thread():
            t.join(timeout=5)
        with self._lock:
            if my_gen != self._listen_gen:  # a new session started while we waited
                return
            self._listen_thread = None
            if self._recorder:
                c = self._recorder.counts
                self.notice(f"Stopped listening. Saved {c['saved']} sounds to Teach session "
                            f"{self._recorder.session.name} ({c['discarded']} non-chicken sounds not saved).")
            self._recorder = None
        self._emit_status()

    def _auto_stop(self, gen: int) -> None:
        """Stop listening after a demo file ends - unless a new session has started since."""
        self._stop_session(gen)

    def _listen_loop(self, source, gen: int = 0) -> None:
        try:
            while not self._stop_listen.is_set():
                block = source.read(timeout=0.2)
                if block is None:
                    if source.finished():
                        break
                    self._check_conversation_end()  # time limit applies even when input is quiet
                    continue
                for ev in self._detector.process(block):
                    self._handle_event(ev)
                self._check_conversation_end()
            for ev in self._detector.flush():
                self._handle_event(ev)
        except Exception as e:  # noqa: BLE001
            self.notice(f"Listening stopped: {e}", "error")
        finally:
            source.close()
            if source.finished() and not self._stop_listen.is_set():
                self.notice("Demo recording finished.")
                threading.Thread(target=self._auto_stop, args=(gen,), daemon=True).start()

    def _handle_event(self, ev) -> None:
        from .calltype import SHAPED_LABELS, call_shape
        from .interpret import interpret

        pred = self.classifier.predict(ev.audio, self.sr)
        shape = call_shape(ev.audio, self.sr, pred.label) if pred.label in SHAPED_LABELS else None
        start = self._stream_start + ev.start
        own = self._is_own_playback(start, start + ev.duration)
        result = interpret(pred, self.phrases, shape, context=None if own else self._context, start=start)
        self._context.heard(pred.label, start, ev.duration, own_playback=own)
        clip_url = None
        if self._recorder is not None and not own:
            row = self._recorder.save(ev, self.sr, pred)
            if row:
                clip_url = f"/audio/clips/{row['clip']}"
        welfare = None if own else (result.welfare or None)
        heard = {
            "type": "heard", "id": f"h{int(start * 1000)}{next(self._ids)}", "time": round(start, 3),
            "duration": round(ev.duration, 2), "label": pred.label, "confidence": round(pred.confidence, 3),
            "text": result.text, "phrase_id": result.phrase.id if result.phrase else None,
            "english": result.phrase.english if result.phrase else None,
            "tentative": result.tentative, "unsure": result.phrase is None and pred.label != "other",
            "welfare": welfare, "clip_url": clip_url, "own_playback": own,
            "call_type": None if shape is None else {
                "kind": shape.kind, "notes": shape.notes, "note_ms": round(shape.note_ms),
                "gap_ms": None if shape.gap_ms is None else round(shape.gap_ms),
                "rate": round(shape.rate, 1), "pulse_rate": round(shape.pulse_rate, 1),
                "duration_s": round(shape.duration_s, 2), "noisiness": round(shape.noisiness, 2)},
        }
        self._emit(heard)
        if welfare:
            self.notice(welfare, "welfare")
        self._maybe_reply(heard)

    # -- conversation ---------------------------------------------------------------

    def start_conversation(self, settings: ConversationSettings, confirmed: bool = False) -> None:
        settings.validate(MAX_VOLUME)
        if settings.needs_confirmation and not confirmed:
            crow = self.phrases.get("crow")
            raise ConfirmationRequired((crow.warning if crow and crow.warning else
                                        "Crowing back can provoke your rooster.") + " Confirm to continue.")
        with self._lock:
            if self._policy:
                raise Busy("A conversation is already running.")
            if not self.listening:
                self.start_listening(record=settings.record)
            self._policy = ConversationPolicy(settings, started_at=self.clock(),
                                              min_gap_s=60.0 / MAX_PLAYS_PER_MINUTE,
                                              playable=self._is_playable)
        opener = {"cluck": "with a cluck", "none": "when your birds make a sound"}[settings.open_with]
        if settings.open_with == "cluck" and not self._is_playable("cluck"):
            opener = "when your birds make a sound (there are no cluck clips to open with)"
        again = (f" If the flock is quiet for {settings.prompt_after_s:g} s, the app clucks again."
                 if settings.open_with != "none" and settings.prompt_after_s > 0 else "")
        self.notice(f"Conversation started: the app begins {opener}, then answers after the bird finishes "
                    f"(up to {settings.max_replies} sounds or {settings.max_minutes:g} minutes). "
                    f"Alarm and frustration calls are never answered.{again}")
        self._emit_status()

    def stop_conversation(self, reason: str | None = "stopped") -> None:
        with self._lock:
            had = self._policy is not None
            if self._reply_timer:
                self._reply_timer.cancel()
                self._reply_timer = None
            replies = self._policy.replies if self._policy else 0
            self._policy = None
        if had and reason:
            self.notice(f"Conversation {reason} after {replies} replies.")
        if had:
            self._emit_status()

    def _check_conversation_end(self) -> None:
        p = self._policy
        if p and not p.pending:
            why = p.finished(self.clock())
            if why:
                self.stop_conversation(reason=f"ended ({why})")
                return
            with self._lock:  # the app's own turn: opening call, or calling again after a silence
                if self._policy is p:
                    reply = p.initiative(self.clock())
                    if reply:
                        self._schedule(reply, 0.0, waits=0)

    def _maybe_reply(self, heard: dict) -> None:
        with self._lock:
            if not self._policy:
                return
            self._policy.heard(heard)
            reply = self._policy.decide(heard, self.clock())
            if reply:
                self._schedule(reply, reply.delay_s, waits=0)

    def _schedule(self, reply: Reply, delay: float, waits: int) -> None:
        self._reply_timer = threading.Timer(delay, self._send_reply, args=(reply, waits))
        self._reply_timer.daemon = True
        self._reply_timer.start()

    def _send_reply(self, reply: Reply, waits: int) -> None:
        with self._lock:
            policy = self._policy
            if policy is None or policy.pending is not reply:
                return
            # Turn-taking: never talk over the bird. If it's still going after a few
            # seconds, drop this reply; the end of its current sound triggers a new one.
            if self._detector is not None and self._detector.active:
                if waits < TURN_MAX_WAITS:
                    self._schedule(reply, TURN_WAIT_S, waits + 1)
                else:
                    policy.dropped()
                    self.notice("Didn't reply: the bird kept going. Its next pause will get an answer.")
                return
            try:
                self.speak(reply.phrase_id, volume=policy.settings.volume, seconds=reply.seconds,
                           confirmed=reply.phrase_id == "crow" and policy.settings.crow_reply == "crow",
                           reason="conversation", in_reply_to=reply.in_reply_to)
                policy.replied(self.clock())
                self._emit_status()  # reply count changed
            except RateLimited as e:
                policy.dropped()
                self.notice(f"Skipped a reply: {e}", "warning")
            except (Busy, EngineError, ConfirmationRequired) as e:
                policy.dropped()
                self.notice(f"Skipped a reply: {e}", "warning")
        self._check_conversation_end()

    # -- everything -------------------------------------------------------------------

    def stop_all(self) -> None:
        self.stop_conversation()
        if self.playing and self.audio_out:
            try:
                import sounddevice as sd

                sd.stop()
            except Exception:  # noqa: BLE001
                pass
        if self.listening:
            self.stop_listening()
        self._emit_status()
