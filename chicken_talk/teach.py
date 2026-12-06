"""Teach mode: record your own flock and label what the birds say.

Everything lives under data/teach/ (git-ignored):

    sessions/<YYYYmmdd-HHMMSS>/clips/<n>.wav   detected sounds from one recording session
    sessions/<YYYYmmdd-HHMMSS>/events.csv      one row per clip: time, model prediction, ...
    notes.csv                                  timestamped context notes ("hawk overhead")
    labels.csv                                 your labels: clip, label, call type, context

Privacy: sounds the classifier confidently calls "other" (most often people
talking) are not saved unless keep_other=True, and any clip can be deleted
while labelling.

Labels are the classifier's labels (chick distress / chick pleasure / cluck /
crow / cackle / alarm, or other). `chicken-talk train` uses them, weighted above
the public recordings, so your own birds, microphone and coop count most.
A label with enough clips (classify.MIN_CLASS_EVENTS from 2+ sessions) becomes a
class the model recognises, even if the public data had too few examples (crow,
cluck and cackle today). The optional "call type" is the finer clip category
(food_call, gakel, brooding_cluck, whine, ...): it is kept with the context for
recognising those meanings later, which today are guesses from rhythm or not
recognised at all.
"""

from __future__ import annotations

import csv
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from .config import DATA_DIR
from .dataset import CLASSIFIER_LABEL

TEACH_DIR = DATA_DIR / "teach"
LABELS = tuple(dict.fromkeys(CLASSIFIER_LABEL.values())) + ("other",)
# Finer call types (the clip categories of phrases.json), offered per label.
CALL_TYPES_BY_LABEL = {
    "cluck": ("cluck", "food_call", "fast_cluck", "contentment_trill", "brooding_cluck", "gakel", "whine"),
    "alarm": ("aerial_alarm", "ground_alarm", "distress_squawk"),
}
CALL_TYPES = tuple(dict.fromkeys(t for ts in CALL_TYPES_BY_LABEL.values() for t in ts)) + ("unknown",)
DISCARD_OTHER_ABOVE = 0.8  # don't keep confident "other" events (privacy) unless asked
NOTE_WINDOW_S = 120.0  # notes within this many seconds of a clip are shown while labelling

EVENT_FIELDS = ["clip", "wall_time", "start_s", "duration_s", "pred_label", "confidence",
                *(f"p_{k}" for k in LABELS)]
LABEL_FIELDS = ["clip", "label", "call_type", "context", "labeled_at"]
NOTE_FIELDS = ["wall_time", "note"]


def _root(root: Path | None) -> Path:
    """Teach-mode data folder; resolved at call time so TEACH_DIR can be redirected."""
    return TEACH_DIR if root is None else Path(root)


def _append_row(path: Path, fields: list[str], row: dict) -> None:
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in fields})


def _read(path: Path, fields: list[str]) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=fields)
    return pd.read_csv(path, keep_default_na=False)


# -- recording ------------------------------------------------------------------------


@dataclass
class RecordSummary:
    session: Path
    detected: int
    saved: int
    discarded_other: int


def new_session(root: Path | None = None, now: Callable[[], float] = time.time,
                started: float | None = None) -> Path:
    name = datetime.fromtimestamp(now() if started is None else started).strftime("%Y%m%d-%H%M%S")
    path = _root(root) / "sessions" / name
    suffix = 1
    while path.exists():
        path = _root(root) / "sessions" / f"{name}-{suffix}"
        suffix += 1
    (path / "clips").mkdir(parents=True)
    return path


class Recorder:
    """Saves classified events into one Teach-mode session (used by `teach record`
    and by the web app's listening/conversation modes)."""

    def __init__(self, session: Path, started: float, *, keep_other: bool = False):
        self.session, self.started, self.keep_other = session, started, keep_other
        self.counts = {"detected": 0, "saved": 0, "discarded": 0}

    def save(self, ev, sr: int, pred) -> dict | None:
        """Save one event; returns its events.csv row, or None if discarded for privacy."""
        self.counts["detected"] += 1
        if pred.label == "other" and pred.confidence >= DISCARD_OTHER_ABOVE and not self.keep_other:
            self.counts["discarded"] += 1
            return None
        rel = Path("clips") / f"{self.counts['saved']:05d}.wav"
        sf.write(self.session / rel, ev.audio, sr, subtype="PCM_16")
        row = {"clip": f"{self.session.name}/{rel.as_posix()}", "wall_time": round(self.started + ev.start, 2),
               "start_s": round(ev.start, 2), "duration_s": round(ev.duration, 2),
               "pred_label": pred.label, "confidence": round(pred.confidence, 3),
               **{f"p_{k}": round(pred.probabilities.get(k, 0.0), 3) for k in LABELS}}
        _append_row(self.session / "events.csv", EVENT_FIELDS, row)
        self.counts["saved"] += 1
        return row


def record(blocks: Iterable[np.ndarray], sr: int, *, root: Path | None = None, keep_other: bool = False,
           classifier=None, now: Callable[[], float] = time.time,
           on_event: Callable[[dict], None] | None = None) -> RecordSummary:
    """Detect sounds in an audio stream and save them as clips for labelling.

    Wall times are the session start time plus each event's offset in the stream
    (so files and live microphones are handled the same way).
    """
    from .capture import EventDetector
    from .classify import Classifier

    classifier = classifier or Classifier()
    started = now()
    rec = Recorder(new_session(root, now, started=started), started, keep_other=keep_other)

    def handle(ev) -> None:
        pred = classifier.predict(ev.audio, sr)
        row = rec.save(ev, sr, pred)
        if row and on_event:
            on_event(row)

    detector = EventDetector(sr)
    try:
        for block in blocks:
            for ev in detector.process(block):
                handle(ev)
    except KeyboardInterrupt:
        pass  # Ctrl-C ends recording; the sound in progress is still saved below
    for ev in detector.flush():
        handle(ev)
    counts = rec.counts
    return RecordSummary(rec.session, counts["detected"], counts["saved"], counts["discarded"])


# -- notes ----------------------------------------------------------------------------


def add_note(text: str, *, root: Path | None = None, now: Callable[[], float] = time.time) -> dict:
    row = {"wall_time": round(now(), 2), "note": text.strip()}
    _append_row(_root(root) / "notes.csv", NOTE_FIELDS, row)
    return row


def notes_near(wall_time: float, notes: pd.DataFrame, window_s: float = NOTE_WINDOW_S) -> list[str]:
    if notes.empty:
        return []
    near = notes[(notes["wall_time"].astype(float) - wall_time).abs() <= window_s]
    out = []
    for r in near.sort_values("wall_time").itertuples():
        dt = float(r.wall_time) - wall_time
        out.append(f"{'+' if dt >= 0 else '-'}{abs(dt):.0f}s: {r.note}")
    return out


# -- clips and labels -----------------------------------------------------------------


def all_events(root: Path | None = None) -> pd.DataFrame:
    frames = [_read(p, EVENT_FIELDS) for p in sorted((_root(root) / "sessions").glob("*/events.csv"))]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame(columns=EVENT_FIELDS)
    df = pd.concat(frames, ignore_index=True)
    return df[[(_root(root) / "sessions" / c).exists() for c in df["clip"]]]  # skip deleted clips


def load_labels(root: Path | None = None) -> pd.DataFrame:
    """Latest label per clip (re-labelling a clip overrides the earlier label)."""
    df = _read(_root(root) / "labels.csv", LABEL_FIELDS)
    if df.empty:
        return df
    df = df.drop_duplicates("clip", keep="last")
    return df[[(_root(root) / "sessions" / c).exists() for c in df["clip"]]]


def save_label(clip: str, label: str, *, call_type: str = "", context: str = "",
               root: Path | None = None) -> None:
    if label not in LABELS:
        raise ValueError(f"label must be one of {LABELS}")
    allowed = CALL_TYPES_BY_LABEL.get(label, ())
    if call_type and call_type != "unknown" and call_type not in allowed:
        raise ValueError(f"call_type for {label!r} must be one of {allowed or '(none)'}")
    _append_row(_root(root) / "labels.csv", LABEL_FIELDS, {
        "clip": clip, "label": label, "call_type": call_type if label in CALL_TYPES_BY_LABEL else "",
        "context": context.strip(), "labeled_at": datetime.now().isoformat(timespec="seconds")})


def delete_clip(clip: str, root: Path | None = None) -> None:
    """Delete a clip's audio (e.g. it contains people talking). Rows pointing to it are ignored."""
    (_root(root) / "sessions" / clip).unlink(missing_ok=True)


def review_queue(order: str = "uncertain", root: Path | None = None) -> pd.DataFrame:
    """Unlabelled clips. "uncertain" puts the model's least confident guesses first,
    which is where a label teaches the model most; "time" is chronological."""
    events = all_events(root)
    labelled = set(load_labels(root)["clip"])
    q = events[~events["clip"].isin(labelled)].copy()
    if order == "uncertain":
        return q.sort_values(["confidence", "wall_time"], key=lambda s: s.astype(float))
    if order == "time":
        return q.sort_values("wall_time", key=lambda s: s.astype(float))
    raise ValueError("order must be 'uncertain' or 'time'")


def stats(root: Path | None = None) -> dict:
    events, labels = all_events(root), load_labels(root)
    out = {"sessions": len(list((_root(root) / "sessions").glob("*"))) if (_root(root) / "sessions").exists() else 0,
           "clips": len(events), "labelled": len(labels),
           "labels": labels["label"].value_counts().to_dict() if not labels.empty else {},
           "call_types": (labels.loc[labels["label"].isin(list(CALL_TYPES_BY_LABEL)), "call_type"]
                          .replace("", "unknown").value_counts().to_dict() if not labels.empty else {})}
    if not labels.empty:  # how often the model already agreed with you
        m = labels.merge(events[["clip", "pred_label"]], on="clip")
        out["model_agreement"] = float((m["label"] == m["pred_label"]).mean()) if len(m) else None
    return out


def labelled_clips(root: Path | None = None) -> Iterator[tuple[Path, str]]:
    for r in load_labels(root).itertuples():
        yield _root(root) / "sessions" / r.clip, r.label


# -- interactive labelling ------------------------------------------------------------

KEYS = {"d": "chick_distress", "p": "chick_pleasure", "c": "cluck", "w": "crow", "e": "cackle",
        "a": "alarm", "o": "other"}
HELP = ("chick [d]istress  chick [p]leasure  [c]luck  cro[w]  [e]gg cackle  [a]larm  [o]ther  "
        "[r]eplay  [k] skip  [x] delete clip  [q]uit")


def label_loop(queue: pd.DataFrame, *, root: Path | None = None,
               ask: Callable[[str], str] = input, play: Callable[[Path], None] | None = None,
               say: Callable[[str], None] = print, limit: int | None = None) -> dict:
    """Walk through queued clips, play each, and save the answers.

    ask/play/say are injectable so the loop can be scripted in tests.
    Returns counts of what happened.
    """
    notes = _read(_root(root) / "notes.csv", NOTE_FIELDS)
    done = {"labelled": 0, "skipped": 0, "deleted": 0}
    for i, r in enumerate(queue.itertuples()):
        if limit is not None and i >= limit:
            break
        path = _root(root) / "sessions" / r.clip
        when = datetime.fromtimestamp(float(r.wall_time)).strftime("%Y-%m-%d %H:%M:%S")
        say(f"\n({i + 1}/{len(queue)}) {when}  {float(r.duration_s):.1f}s  "
            f"model: {r.pred_label} {float(r.confidence):.0%}")
        for n in notes_near(float(r.wall_time), notes):
            say(f"    note {n}")
        if play:
            play(path)
        while True:
            key = ask(HELP + " > ").strip().lower()[:1]
            if key == "r" and play:
                play(path)
                continue
            if key == "q":
                return done
            if key == "k":
                done["skipped"] += 1
                break
            if key == "x":
                delete_clip(r.clip, root)
                done["deleted"] += 1
                break
            if key in KEYS:
                label = KEYS[key]
                call_type = ""
                if label in CALL_TYPES_BY_LABEL:
                    keys = {str(n + 1): t for n, t in enumerate(CALL_TYPES_BY_LABEL[label])}
                    menu = "  ".join(f"[{k}] {t}" for k, t in keys.items())
                    call_type = keys.get(ask(f"call type: {menu}  [enter] don't know > ").strip(), "unknown")
                context = ask("context (optional, e.g. 'hawk overhead', 'feeder empty') > ")
                save_label(r.clip, label, call_type=call_type, context=context, root=root)
                done["labelled"] += 1
                break
            say("?? " + HELP)
    return done


def play_clip(path: Path) -> None:
    import sounddevice as sd

    audio, sr = sf.read(path, dtype="float32")
    sd.play(audio * 0.5, sr)
    sd.wait()
