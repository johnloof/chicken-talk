"""Finer call types inside "cluck" and "alarm" events, from their pulse structure.

The classifier only knows broad labels (cluck, alarm, ...). Several meanings in
phrases.json share those labels and differ mainly in rhythm and length, so this
module measures an event's notes (pulses) and applies simple rules.

Where the numbers come from (L = published measurement, G = our guess):

  food_call         bouts of about 0.9 s (L: McGrath et al. 2024, mean 0.89 s);
                    pulses "tuk-tuk-tuk" at about 5-12 /s (G: from descriptions;
                    Marler et al. 1986 report faster calling for better food but
                    the exact rate range is not from a measurement we checked)
  contentment_trill soft rolling purr at more than ~15 pulses/s
                    (G: described as 20-30 /s; threshold lowered for margin)
  gakel             long bouts, mean 3.77 s (L: McGrath et al. 2024) of a few
                    long harsh syllables (G: "few long syllables" -> < 4 notes/s
                    and > 2.5 s)
  aerial_alarm      one long noisy note, 0.4-2.2 s (L: Wilson & Evans 2012,
                    citing Evans et al. 1993)
  ground_alarm      a series of broadband pulses (L: Evans et al. 1993); rate
                    about 3-15 /s (G)

Everything here is tentative: interpret.py marks these captions as guesses, and
Teach-mode labels of your own flock are the way to replace them with real
examples.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .config import BAND_HIGH_HZ, BAND_LOW_HZ
from .features import repetition_rate

DROP_DB = 15.0  # a note is where the 1 ms envelope is within this of the event's peak (G)
SMOOTH_MS = 5
MIN_NOTE_MS = 10
BRIDGE_MS = 10  # gaps shorter than this don't split a note
MIN_CONTRAST_DB = 6.0  # the loudest moment must stand this far above the quiet ones

# Labels whose events get a call-type analysis (callers can skip the rest).
SHAPED_LABELS = ("cluck", "alarm")

# cluck rules
FOOD_RATE = (5.0, 12.0)  # notes per second (G)
FOOD_MAX_S = 2.0  # bouts ~0.9 s (L) with margin (G)
FOOD_MIN_NOTES = 3
TRILL_MIN_RATE = 15.0  # pulses per second (G, from the 20-30 /s description)
# A purr whose pulses don't separate into notes is caught by envelope periodicity, but
# only up to 40 /s: steady harmonic tones give a spurious ~45-50 /s envelope rate.
TRILL_ENVELOPE_RATE = (15.0, 40.0)
GAKEL_MIN_S = 2.5  # mean 3.77 s (L), lower bound (G)
GAKEL_MAX_RATE = 4.0  # notes per second (G)
GAKEL_MIN_NOTE_MS = 150.0  # "long syllables" (G)
# alarm rules
AERIAL_NOTE_S = (0.4, 2.2)  # (L)
GROUND_RATE = (3.0, 15.0)  # (G)
GROUND_MIN_NOTES = 3


@dataclass
class CallShape:
    kind: str  # food_call, contentment_trill, gakel, cluck, aerial_alarm, ground_alarm, alarm, unclear
    notes: int
    note_ms: float  # median note duration
    longest_note_ms: float
    gap_ms: float | None  # median gap between notes
    rate: float  # notes per second over the calling span (0 if < 2 notes)
    pulse_rate: float  # envelope periodicity (features.repetition_rate), catches fast trills
    duration_s: float  # first note start to last note end
    noisiness: float  # median spectral flatness of loud frames (0 tonal .. 1 noise)


def note_spans(audio: np.ndarray, sr: int) -> list[tuple[int, int]]:
    """(start_ms, end_ms) of the notes in an event."""
    audio = np.asarray(audio, dtype="float64")
    if len(audio) < 64:
        return []
    high = min(BAND_HIGH_HZ, 0.45 * sr)
    band = sosfiltfilt(butter(4, [BAND_LOW_HZ, high], btype="bandpass", fs=sr, output="sos"), audio)
    hop = max(1, int(0.001 * sr))
    n = len(band) // hop
    power = np.mean(band[: n * hop].reshape(n, hop) ** 2, axis=1)
    env = 10 * np.log10(np.convolve(power, np.ones(SMOOTH_MS) / SMOOTH_MS, mode="same") + 1e-20)
    if env.max() - np.percentile(env, 10) < MIN_CONTRAST_DB:
        return []  # nothing stands out (silence or steady noise)
    on = env > env.max() - DROP_DB
    spans: list[list[int]] = []
    i = 0
    while i < n:
        if on[i]:
            j = i
            while j < n and on[j]:
                j += 1
            if spans and i - spans[-1][1] <= BRIDGE_MS:
                spans[-1][1] = j
            else:
                spans.append([i, j])
            i = j
        else:
            i += 1
    return [(s, e) for s, e in spans if e - s >= MIN_NOTE_MS]


def noisiness(audio: np.ndarray, sr: int, n_fft: int = 1024, hop: int = 512) -> float:
    """Median spectral flatness (in the chicken band) over frames within 15 dB of the loudest."""
    x = np.asarray(audio, dtype="float64")
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    n = 1 + (len(x) - n_fft) // hop
    idx = np.arange(n)[:, None] * hop + np.arange(n_fft)[None, :]
    P = np.abs(np.fft.rfft(x[idx] * np.hanning(n_fft), axis=1)) ** 2
    f = np.fft.rfftfreq(n_fft, 1 / sr)
    P = P[:, (f >= BAND_LOW_HZ) & (f <= BAND_HIGH_HZ)] + 1e-20
    level = 10 * np.log10(P.sum(axis=1))
    loud = level >= level.max() - 15.0
    flat = np.exp(np.log(P[loud]).mean(axis=1)) / P[loud].mean(axis=1)
    return float(np.median(flat))


def measure(audio: np.ndarray, sr: int) -> CallShape:
    spans = note_spans(audio, sr)
    if not spans:
        return CallShape("unclear", 0, 0.0, 0.0, None, 0.0, 0.0, 0.0, 0.0)
    durs = [e - s for s, e in spans]
    gaps = [spans[k + 1][0] - spans[k][1] for k in range(len(spans) - 1)]
    span_s = (spans[-1][1] - spans[0][0]) / 1000
    onsets_s = (spans[-1][0] - spans[0][0]) / 1000
    rate = (len(spans) - 1) / onsets_s if len(spans) > 1 and onsets_s > 0 else 0.0
    return CallShape(
        kind="unclear", notes=len(spans), note_ms=float(np.median(durs)), longest_note_ms=float(max(durs)),
        gap_ms=float(np.median(gaps)) if gaps else None, rate=float(rate),
        pulse_rate=repetition_rate(np.asarray(audio, dtype="float32"), sr), duration_s=float(span_s),
        noisiness=noisiness(audio, sr),
    )


def cluck_kind(s: CallShape) -> str:
    if s.duration_s >= GAKEL_MIN_S and s.rate <= GAKEL_MAX_RATE and s.longest_note_ms >= GAKEL_MIN_NOTE_MS:
        return "gakel"
    fast_notes = s.notes >= 4 and s.rate >= TRILL_MIN_RATE
    fused_purr = s.notes <= 2 and TRILL_ENVELOPE_RATE[0] <= s.pulse_rate <= TRILL_ENVELOPE_RATE[1]
    if (fast_notes or fused_purr) and s.duration_s >= 0.3:
        return "contentment_trill"
    if s.notes >= FOOD_MIN_NOTES and FOOD_RATE[0] <= s.rate <= FOOD_RATE[1] and s.duration_s <= FOOD_MAX_S:
        return "food_call"
    return "cluck"


def alarm_kind(s: CallShape) -> str:
    if s.notes >= GROUND_MIN_NOTES and GROUND_RATE[0] <= s.rate <= GROUND_RATE[1]:
        return "ground_alarm"
    if s.notes <= 2 and AERIAL_NOTE_S[0] * 1000 <= s.longest_note_ms <= AERIAL_NOTE_S[1] * 1000:
        return "aerial_alarm"
    return "alarm"


def call_shape(audio: np.ndarray, sr: int, label: str = "cluck") -> CallShape:
    """Measure an event and classify it within its classifier label ("cluck" or "alarm")."""
    s = measure(audio, sr)
    if s.notes:
        s.kind = alarm_kind(s) if label == "alarm" else cluck_kind(s)
    return s
