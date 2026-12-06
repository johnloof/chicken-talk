"""Map a classifier prediction (plus call shape and situation) to an English phrase.

Labels map to phrases directly (chick_distress, chick_pleasure, crow, cackle ->
egg_song). Two labels are refined by their pulse structure (calltype.py), and
those captions are tentative guesses:

  cluck -> food_call, contentment_trill, gakel, or plain cluck
  alarm -> aerial_alarm or ground_alarm (unclear alarms are shown as
           ground_alarm with a note saying the type is unclear)

Situation (Context):
- a cluck or crow within a few seconds after the app's own cluck or crow is
  noted as an answer
- welfare notices (Interpretation.welfare) flag sounds worth checking on:
  alarms, the frustration call (gakel), and a chick calling in distress for a
  long time
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from .calltype import CallShape
from .classify import Prediction
from .vocabulary import Phrase

MIN_CONFIDENCE = 0.6

# Classifier label -> phrase id when there's no better information.
LABEL_TO_PHRASE = {
    "chick_distress": "chick_distress",
    "chick_pleasure": "chick_pleasure",
    "crow": "crow",
    "cackle": "egg_song",
    "cluck": "cluck",
    "alarm": "ground_alarm",
}
# calltype kinds -> phrase ids
KIND_TO_PHRASE = {
    "food_call": "food_call",
    "contentment_trill": "contentment_trill",
    "gakel": "gakel",
    "cluck": "cluck",
    "aerial_alarm": "aerial_alarm",
    "ground_alarm": "ground_alarm",
    "alarm": "ground_alarm",
}
TENTATIVE_PHRASES = {"food_call", "contentment_trill", "gakel", "aerial_alarm", "ground_alarm"}
KIND_NOTES = {
    "food_call": "fast clucking: a guess from its rhythm",
    "contentment_trill": "a fast soft purr: a guess from its rhythm",
    "gakel": "long, slow, harsh calling: a guess from its rhythm",
    "aerial_alarm": "one long scream: a guess from its shape",
    "ground_alarm": "a series of loud pulses: a guess from its shape",
    "alarm": "an alarm, but its type (hawk or ground predator) is unclear",
}

ANSWER_WINDOW_S = 5.0  # a sound this soon after the app's same kind of sound is an answer
DISTRESS_WINDOW_S = 60.0
DISTRESS_MIN_EVENTS = 8  # distress bouts within DISTRESS_WINDOW_S before a welfare notice (G)
DISTRESS_NOTICE_EVERY_S = 120.0

WELFARE = {
    "gakel": "Frustration call: check feed, water and access to the nest boxes.",
    "aerial_alarm": "Alarm call: look for a hawk or other bird of prey overhead.",
    "ground_alarm": "Alarm call: look for a fox, dog, cat or other predator nearby.",
    "alarm": "Alarm call: check on the flock for predators.",
    "chick_distress": ("A chick has been calling in distress for a while: check it is warm, has food "
                       "and water, and isn't separated from the others or its hen."),
}


class Context:
    """Recent sounds (the flock's and the app's), for situation-dependent captions."""

    def __init__(self):
        self.app_said: dict[str, float] = {}  # vocalization -> end time of the app's last one
        self.app_said_at: float | None = None
        self.distress: deque[float] = deque(maxlen=200)
        self.last_distress_notice: float | None = None

    def said(self, vocalization: str, start: float, duration: float) -> None:
        self.app_said_at = start
        self.app_said[vocalization] = start + duration

    def heard(self, label: str, start: float, duration: float, own_playback: bool = False) -> None:
        """Kept for API compatibility (live.py calls it after every event)."""

    def answered(self, vocalizations: tuple[str, ...], start: float) -> bool:
        return any(0 <= start - self.app_said[v] <= ANSWER_WINDOW_S
                   for v in vocalizations if v in self.app_said)

    def distress_notice(self, start: float) -> bool:
        """Record a distress bout; True when it's time for a welfare notice."""
        self.distress.append(start)
        recent = [t for t in self.distress if start - t <= DISTRESS_WINDOW_S]
        due = (self.last_distress_notice is None
               or start - self.last_distress_notice >= DISTRESS_NOTICE_EVERY_S)
        if len(recent) >= DISTRESS_MIN_EVENTS and due:
            self.last_distress_notice = start
            return True
        return False


@dataclass
class Interpretation:
    prediction: Prediction
    phrase: Phrase | None  # None: unsure, or not a sound the model recognises as a chicken call
    tentative: bool = False
    call_shape: CallShape | None = None
    note: str = ""
    welfare: str = ""  # a notice worth showing prominently ("check for predators"), or ""

    @property
    def text(self) -> str:
        p = self.prediction
        if p.confidence < MIN_CONFIDENCE:
            top = sorted(p.probabilities.items(), key=lambda kv: -kv[1])[:2]
            return "(unsure: " + ", ".join(f"{k} {v:.0%}" for k, v in top) + ")"
        if self.phrase is None:
            return "(no recognised chicken call)"
        suffix = f" ({self.note})" if self.note else ""
        return f'"{self.phrase.english}"{suffix}'


def interpret(pred: Prediction, phrases: dict[str, Phrase], call_shape: CallShape | None = None,
              *, context: Context | None = None, start: float = 0.0) -> Interpretation:
    """call_shape: calltype.call_shape(audio, sr, label) for cluck / alarm events (optional).
    context/start: situation tracking (optional)."""
    if pred.confidence < MIN_CONFIDENCE:
        return Interpretation(pred, None)
    label = pred.label
    phrase_id = LABEL_TO_PHRASE.get(label)
    if phrase_id is None:
        return Interpretation(pred, None)

    kind = call_shape.kind if call_shape is not None and label in ("cluck", "alarm") else None
    note, welfare = "", ""
    if kind in KIND_TO_PHRASE:
        phrase_id = KIND_TO_PHRASE[kind]
        note = KIND_NOTES.get(kind, "")
    elif label == "alarm":
        kind = "alarm"
        note = KIND_NOTES["alarm"]
    tentative = phrase_id in TENTATIVE_PHRASES

    if label == "alarm":
        welfare = WELFARE.get(kind or "alarm", WELFARE["alarm"])
    elif phrase_id == "gakel":
        welfare = WELFARE["gakel"]

    if context is not None:
        if label == "chick_distress" and context.distress_notice(start):
            welfare = WELFARE["chick_distress"]
        elif phrase_id == "cluck" and context.answered(("cluck", "brooding_cluck", "food_call"), start):
            note = "answering the app's cluck"
        elif label == "crow" and context.answered(("crow",), start):
            note = "answering the app's crow"

    phrase = phrases.get(phrase_id)
    return Interpretation(pred, phrase, tentative=tentative, call_shape=call_shape, note=note, welfare=welfare)
