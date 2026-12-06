"""Conversation policy: decide whether and how to answer what the flock just said.

Pure logic (no audio, no threads) so it can be tested directly. The live
engine (live.py) feeds it every `heard` event and plays whatever it returns.

Rules (docs/design.md):
- cluck, contentment trill -> a cluck back ("I'm here. All's well.")
- chick distress           -> a brooding cluck ("Stay close, chicks."), or a
                              plain cluck when there are no brooding-cluck clips:
                              a hen answers a calling chick with clucks
- chick pleasure           -> nothing by default; option: brooding cluck
- food call                -> nothing (a false food call teaches the birds that
                              the call means nothing)
- egg song (cackle)        -> nothing by default; option: cackle back
- crow                     -> nothing by default; crowing back only if the user
                              chose it and confirmed (it can make a rooster
                              crow back over and over or turn aggressive)
- alarms, distress squawk, gakel -> never answered: the app shows a welfare
                              notice instead
- never answer: our own playback picked up by the mic, non-chicken sounds, or
  sounds the classifier was unsure about
- only phrases that can actually be played (enough clips) are used; a reply
  that can't be played falls back as listed above, or is skipped
- the app opens the conversation with a cluck (or waits for the birds), and
  clucks again if the flock has been quiet for `prompt_after_s` seconds (0 = never)
- one reply at a time; at least `min_gap_s` between replies (so conversation
  never trips the 4-plays-per-minute welfare limit); stops after `max_replies`
  or `max_minutes`.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

CROW_REPLIES = ("none", "crow")
CACKLE_REPLIES = ("none", "egg_song")
CHICK_PLEASURE_REPLIES = ("none", "brooding_cluck")
OPENERS = ("cluck", "none")
OPEN_AFTER_S = 1.0  # let the detector learn the room before the first call

# Heard phrase -> what to say back (the first playable one). Phrases not listed
# (alarms, distress squawk, gakel, food call, ...) are never answered.
ANSWERS = {
    "cluck": ("cluck",),
    "contentment_trill": ("cluck",),
    "chick_distress": ("brooding_cluck", "cluck"),
}
NEVER_ANSWER = ("aerial_alarm", "ground_alarm", "distress_squawk", "gakel", "food_call", "whine")
# Labels that count as the flock "saying something" (for the quiet-time re-prompt).
CHICKEN_LABELS = ("chick_distress", "chick_pleasure", "cluck", "crow", "cackle", "alarm")


@dataclass
class ConversationSettings:
    reply_to_clucks: bool = True
    reply_to_chicks: bool = True  # answer chick distress with a (brooding) cluck
    chick_pleasure_reply: str = "none"
    cackle_reply: str = "none"
    crow_reply: str = "none"
    volume: float = 0.4
    min_delay_s: float = 0.8
    max_delay_s: float = 2.0
    max_replies: int = 20
    max_minutes: float = 10.0
    record: bool = True
    open_with: str = "cluck"
    prompt_after_s: float = 60.0

    def validate(self, max_volume: float = 0.8) -> None:
        if self.crow_reply not in CROW_REPLIES:
            raise ValueError(f"crow_reply must be one of {CROW_REPLIES}")
        if self.cackle_reply not in CACKLE_REPLIES:
            raise ValueError(f"cackle_reply must be one of {CACKLE_REPLIES}")
        if self.chick_pleasure_reply not in CHICK_PLEASURE_REPLIES:
            raise ValueError(f"chick_pleasure_reply must be one of {CHICK_PLEASURE_REPLIES}")
        if not 0.0 < self.volume <= max_volume:
            raise ValueError(f"volume must be in (0, {max_volume}]")
        if not 0.0 <= self.min_delay_s <= self.max_delay_s <= 10.0:
            raise ValueError("need 0 <= min_delay_s <= max_delay_s <= 10")
        if not 1 <= self.max_replies <= 200:
            raise ValueError("max_replies must be 1-200")
        if not 0.5 <= self.max_minutes <= 120:
            raise ValueError("max_minutes must be 0.5-120")
        if self.open_with not in OPENERS:
            raise ValueError(f"open_with must be one of {OPENERS}")
        if not (self.prompt_after_s == 0 or 20 <= self.prompt_after_s <= 600):
            raise ValueError("prompt_after_s must be 0 (never) or 20-600")

    @property
    def needs_confirmation(self) -> bool:
        """Crowing back can provoke a rooster: the user must confirm it."""
        return self.crow_reply == "crow"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Reply:
    phrase_id: str
    delay_s: float
    in_reply_to: str | None  # None: the app is starting or re-starting the conversation
    seconds: float | None = None  # None: the call type's natural length


def _always(_phrase_id: str) -> bool:
    return True


@dataclass
class ConversationPolicy:
    settings: ConversationSettings
    started_at: float
    min_gap_s: float = 15.0  # 60 s / 4 plays per minute
    rng: random.Random = field(default_factory=random.Random)
    playable: Callable[[str], bool] = _always  # phrase id -> has enough clips to play
    replies: int = 0
    last_reply_at: float | None = None
    pending: Reply | None = None
    opened: bool = False
    last_bird_at: float | None = None  # last chicken sound heard (not our own playback)

    @property
    def ends_at(self) -> float:
        return self.started_at + self.settings.max_minutes * 60.0

    def finished(self, now: float) -> str | None:
        """Why the conversation is over, or None if it should continue."""
        if self.replies >= self.settings.max_replies:
            return f"reached the limit of {self.settings.max_replies} replies"
        if now >= self.ends_at:
            return f"reached the {self.settings.max_minutes:g}-minute limit"
        return None

    def _first_playable(self, options: tuple[str, ...]) -> str | None:
        return next((p for p in options if self.playable(p)), None)

    def choose_phrase(self, heard: dict) -> str | None:
        if heard.get("own_playback") or heard.get("unsure"):
            return None
        heard_phrase, label, s = heard.get("phrase_id"), heard.get("label"), self.settings
        if heard_phrase is None or heard_phrase in NEVER_ANSWER or label in ("alarm", "other"):
            return None
        if heard_phrase in ("cluck", "contentment_trill"):
            return self._first_playable(ANSWERS[heard_phrase]) if s.reply_to_clucks else None
        if heard_phrase == "chick_distress":
            return self._first_playable(ANSWERS["chick_distress"]) if s.reply_to_chicks else None
        if heard_phrase == "chick_pleasure" and s.chick_pleasure_reply != "none":
            return self._first_playable((s.chick_pleasure_reply,))
        if heard_phrase == "egg_song" and s.cackle_reply != "none":
            return self._first_playable((s.cackle_reply,))
        if heard_phrase == "crow" and s.crow_reply == "crow":
            return self._first_playable(("crow",))
        return None

    def decide(self, heard: dict, now: float) -> Reply | None:
        """A reply to schedule for this heard event, or None."""
        if self.pending is not None or self.finished(now):
            return None
        phrase = self.choose_phrase(heard)
        if phrase is None:
            return None
        if self.last_reply_at is not None and now - self.last_reply_at < self.min_gap_s:
            return None
        s = self.settings
        reply = Reply(phrase, self.rng.uniform(s.min_delay_s, s.max_delay_s), heard["id"])
        self.pending = reply
        return reply

    def heard(self, heard: dict) -> None:
        """Track when the flock last made a (chicken) sound."""
        if (not heard.get("own_playback") and not heard.get("unsure")
                and heard.get("label") in CHICKEN_LABELS):
            self.last_bird_at = float(heard.get("time", 0.0)) + float(heard.get("duration", 0.0))

    def initiative(self, now: float) -> Reply | None:
        """The app's own turn: open the conversation, or cluck again after a silence."""
        s = self.settings
        if self.pending is not None or self.finished(now) or s.open_with == "none":
            return None
        if not self.playable(s.open_with):
            return None
        if self.last_reply_at is not None and now - self.last_reply_at < self.min_gap_s:
            return None
        if not self.opened:
            if now - self.started_at < OPEN_AFTER_S:
                return None
            self.opened = True
        else:
            if s.prompt_after_s <= 0:
                return None
            last = max(t for t in (self.started_at, self.last_reply_at, self.last_bird_at) if t is not None)
            if now - last < s.prompt_after_s:
                return None
        reply = Reply(s.open_with, 0.0, None)
        self.pending = reply
        return reply

    def replied(self, now: float) -> None:
        """The pending reply was played."""
        self.replies += 1
        self.last_reply_at = now
        self.pending = None

    def dropped(self) -> None:
        """The pending reply was not played (busy, rate-limited, stopped...)."""
        self.pending = None

    def status(self) -> dict:
        return {"replies": self.replies, "max_replies": self.settings.max_replies,
                "started_at": self.started_at, "ends_at": self.ends_at,
                "settings": self.settings.to_dict()}
