"""English phrase -> chicken audio, assembled from real recorded clips.

Every phrase in phrases.json names a clip category (its `vocalization`). A
phrase is playable when the clip bank has at least MIN_PLAYABLE_CLIPS usable
clips of that category. Nothing is synthesized from scratch: the output is
real clips with real spacing.

How a category is rendered (BOUTS):
- "bout" categories (chick peeps, clucks, cackles, ground alarms): clips are
  strung together until the target length is reached, separated by gaps drawn
  from the real gaps between consecutive sounds of that category in the source
  recordings (soundbank's gap_after). Chick peeps use the annotated gaps of
  the Chick Call Dataset (median ~0.1 s for distress, ~0.18 s for pleasure).
- "single" categories (crow, aerial alarm, gakel, whine, distress squawk):
  one whole clip, since one crow or alarm is the natural unit.

Safety: only clean clips are used (no clipping, decent SNR), every clip is
loudness-normalized, the output is high-passed below the category's sound
(chick recordings carry brooder noise below 2 kHz), peaks are limited,
phrases marked playback_caution need explicit confirmation, and playback is
rate-limited across runs via a small log file.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

from .config import CLIPS_DIR, DATA_DIR, SAMPLE_RATE
from .soundbank import load_index
from .vocabulary import Phrase, load_phrases


@dataclass(frozen=True)
class BoutSpec:
    single: bool = False  # one clip, ignoring the requested length
    default_s: float = 2.0  # target length when none is given
    max_s: float = 5.0  # requested lengths are capped here
    default_gap_s: float = 0.4  # used when the bank has no real gaps for the category
    highpass_hz: float = 200.0


BOUTS: dict[str, BoutSpec] = {
    "chick_distress": BoutSpec(default_s=3.0, max_s=8.0, default_gap_s=0.11, highpass_hz=1_500.0),
    "chick_pleasure": BoutSpec(default_s=3.0, max_s=8.0, default_gap_s=0.18, highpass_hz=1_500.0),
    "chick_peep": BoutSpec(default_s=3.0, max_s=8.0, default_gap_s=0.15, highpass_hz=1_500.0),
    "cluck": BoutSpec(default_s=2.0, max_s=5.0),
    "brooding_cluck": BoutSpec(default_s=3.0, max_s=6.0, default_gap_s=0.5),
    "food_call": BoutSpec(default_s=1.5, max_s=4.0, default_gap_s=0.5),
    "fast_cluck": BoutSpec(default_s=1.5, max_s=4.0),
    "contentment_trill": BoutSpec(default_s=2.0, max_s=5.0),
    "cackle": BoutSpec(default_s=4.0, max_s=10.0, default_gap_s=0.3),
    "ground_alarm": BoutSpec(default_s=2.0, max_s=4.0, default_gap_s=0.3),
    "alarm": BoutSpec(default_s=2.0, max_s=4.0, default_gap_s=0.3),
    "crow": BoutSpec(single=True),
    "aerial_alarm": BoutSpec(single=True),
    "gakel": BoutSpec(single=True),
    "whine": BoutSpec(single=True),
    "distress_squawk": BoutSpec(single=True),
}
DEFAULT_BOUT = BoutSpec()

# Clip quality
MIN_SNR_DB = 20.0
MAX_PEAK_DBFS = -0.1  # at or above this, the clip is treated as clipped
MIN_CLEAN_CLIPS = 5  # below this, fall back to the best non-clipped clips
MIN_PLAYABLE_CLIPS = 3  # a category with fewer usable clips can't be played

# Level and timing
TARGET_RMS_DBFS = -24.0
OUTPUT_PEAK_DBFS = -3.0
LEAD_SILENCE_S = 0.2
ROOM_TONE_DBFS = -70.0  # faint pink noise under everything: no digital silence in the gaps
MAX_REAL_GAP_S = 1.5
DEFAULT_SONG_SECONDS = 6.0  # kept for callers written for canary_talk; categories cap it (BOUTS)

# Playback limits
MAX_PLAYS_PER_MINUTE = 4
MAX_VOLUME = 0.8
DEFAULT_VOLUME = 0.5
PLAYBACK_LOG = DATA_DIR / "playback_log.json"


class UnsupportedPhrase(Exception):
    """The phrase's vocalization category has no (or too few) clips in the bank."""


class ConfirmationRequired(Exception):
    """The phrase is marked playback_caution and was not confirmed."""


class RateLimited(Exception):
    """Too many playbacks in the last minute."""


def _db_to_amp(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def find_phrase(query: str, phrases: dict[str, Phrase]) -> Phrase:
    """Look up a phrase by id or by its English text (case/punctuation-insensitive)."""
    if query in phrases:
        return phrases[query]

    def norm(s: str) -> str:
        return " ".join(re.sub(r"[^a-z0-9 ]", " ", s.lower()).split())

    q = norm(query)
    for p in phrases.values():
        if norm(p.english) == q or norm(p.id) == q:
            return p
    raise KeyError(f"Unknown phrase {query!r}. Run `chicken-talk phrases` to list them.")


def _category_col(index: pd.DataFrame) -> str:
    return "category" if "category" in index else "label"


def select_clean(index: pd.DataFrame) -> pd.DataFrame:
    """Keep clips that are not clipped and have SNR >= MIN_SNR_DB.

    For categories with fewer than MIN_CLEAN_CLIPS passing clips, keep the
    highest-SNR non-clipped clips instead (unknown SNR ranks last), so a
    category with only a few recordings doesn't disappear.
    """
    unclipped = index[index["peak_dbfs"] < MAX_PEAK_DBFS]
    parts = []
    for _, group in unclipped.groupby(_category_col(index)):
        clean = group[group["snr_db"] >= MIN_SNR_DB]
        if len(clean) < MIN_CLEAN_CLIPS:
            order = group["snr_db"].fillna(-np.inf).sort_values(ascending=False).index
            clean = group.loc[order[:MIN_CLEAN_CLIPS]]
        parts.append(clean)
    return pd.concat(parts) if parts else unclipped.iloc[0:0]


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """Unit-RMS pink (1/f power) noise."""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.arange(spec.size, dtype=float)
    f[0] = 1.0
    x = np.fft.irfft(spec / np.sqrt(f), n)
    rms = float(np.sqrt(np.mean(x ** 2))) or 1.0
    return (x / rms).astype("float32")


class Synthesizer:
    def __init__(
        self,
        index: pd.DataFrame | None = None,
        clips_dir: Path = CLIPS_DIR,
        phrases: dict[str, Phrase] | None = None,
        seed: int | None = None,
    ):
        self.clips_dir = clips_dir
        full = load_index(clips_dir) if index is None else index
        self.full_index = full  # timing is learned from all clips
        self.index = select_clean(full)  # only clean clips are played
        self.phrases = load_phrases() if phrases is None else phrases
        self.rng = np.random.default_rng(seed)
        col = _category_col(full)
        self._col = col
        self.gaps: dict[str, np.ndarray] = {}
        if "gap_after" in full:
            for cat, g in full.groupby(col)["gap_after"]:
                g = g.dropna().to_numpy(dtype=float)
                g = g[(g >= 0) & (g <= MAX_REAL_GAP_S)]
                if g.size:
                    self.gaps[str(cat)] = g

    def clips_for(self, category: str) -> pd.DataFrame:
        return self.index[self.index[self._col] == category]

    def is_supported(self, phrase: Phrase) -> bool:
        return len(self.clips_for(phrase.vocalization)) >= MIN_PLAYABLE_CLIPS

    def _load_clip(self, row) -> np.ndarray:
        audio, sr = sf.read(self.clips_dir / row.clip_path, dtype="float32", always_2d=False)
        if sr != SAMPLE_RATE:
            raise ValueError(f"{row.clip_path}: sample rate {sr}, expected {SAMPLE_RATE}")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        rms = float(np.sqrt(np.mean(np.square(audio)))) or 1e-12
        return audio * (_db_to_amp(TARGET_RMS_DBFS) / rms)

    def _gap(self, category: str) -> float:
        real = self.gaps.get(category)
        if real is not None:
            return float(self.rng.choice(real))
        return BOUTS.get(category, DEFAULT_BOUT).default_gap_s * float(self.rng.uniform(0.7, 1.3))

    def plan(self, category: str, seconds: float | None = None) -> list[tuple[object, float]]:
        """The clips to play and the silence after each: [(index row, gap_s), ...]."""
        spec = BOUTS.get(category, DEFAULT_BOUT)
        clips = self.clips_for(category)
        if clips.empty:
            return []
        pick = lambda: clips.iloc[int(self.rng.integers(len(clips)))]  # noqa: E731
        if spec.single:
            return [(pick(), 0.0)]
        target = min(spec.max_s, seconds if seconds and seconds > 0 else spec.default_s)
        plan, total = [], 0.0
        while total < target:
            row, gap = pick(), self._gap(category)
            plan.append((row, gap))
            total += float(row.duration) + gap
        plan[-1] = (plan[-1][0], 0.0)
        return plan

    def _silence(self, seconds: float) -> np.ndarray:
        return np.zeros(int(round(seconds * SAMPLE_RATE)), dtype="float32")

    def render(self, phrase: Phrase | str, seconds: float | None = None) -> np.ndarray:
        """Return mono float32 audio at SAMPLE_RATE, peak-limited to OUTPUT_PEAK_DBFS.

        seconds: target bout length; each category caps it (BOUTS), and single-sound
        categories (crow, alarms) ignore it.
        """
        if isinstance(phrase, str):
            phrase = find_phrase(phrase, self.phrases)
        if not self.is_supported(phrase):
            have = len(self.clips_for(phrase.vocalization))
            raise UnsupportedPhrase(
                f"Not enough clips for '{phrase.vocalization}' ({phrase.english!r}): {have} usable, "
                f"{MIN_PLAYABLE_CLIPS} needed. Adult sounds come from scripts/fetch_freesound.py and "
                "scripts/fetch_wikimedia.py (then `chicken-talk build-bank --force`), or label your own "
                "flock's sounds in Teach mode."
            )
        parts = []
        for row, gap in self.plan(phrase.vocalization, seconds):
            parts.append(self._load_clip(row))
            if gap > 0:
                parts.append(self._silence(gap))
        lead = self._silence(LEAD_SILENCE_S)
        audio = np.concatenate([lead, *parts, lead]).astype("float64")
        # Real recordings never contain exact zeros; room tone keeps the background continuous.
        audio += pink_noise(len(audio), self.rng) * _db_to_amp(ROOM_TONE_DBFS)
        hp = BOUTS.get(phrase.vocalization, DEFAULT_BOUT).highpass_hz
        sos = butter(4, hp, btype="highpass", fs=SAMPLE_RATE, output="sos")
        audio = sosfiltfilt(sos, audio).astype("float32")
        peak = float(np.max(np.abs(audio)))
        limit = _db_to_amp(OUTPUT_PEAK_DBFS)
        if peak > limit:
            audio *= limit / peak
        return audio


class PlaybackLimiter:
    """Allows at most MAX_PLAYS_PER_MINUTE plays, tracked in a JSON file across runs."""

    def __init__(self, path: Path = PLAYBACK_LOG, max_per_minute: int = MAX_PLAYS_PER_MINUTE, clock=time.time):
        self.path, self.max, self.clock = path, max_per_minute, clock

    def _recent(self) -> list[float]:
        try:
            stamps = json.loads(self.path.read_text())
        except (FileNotFoundError, ValueError):
            stamps = []
        now = self.clock()
        return [t for t in stamps if now - t < 60]

    def remaining(self) -> int:
        return max(0, self.max - len(self._recent()))

    def retry_after(self) -> float:
        recent = self._recent()
        return 0.0 if len(recent) < self.max else max(0.0, 60 - (self.clock() - min(recent)))

    def check_and_record(self) -> None:
        recent = self._recent()
        if len(recent) >= self.max:
            wait = 60 - (self.clock() - min(recent))
            raise RateLimited(f"Played {len(recent)} times in the last minute; wait {wait:.0f}s.")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(recent + [self.clock()]))


def _play_audio(audio: np.ndarray, sr: int) -> None:
    import sounddevice as sd  # imported lazily: needs an audio device

    sd.play(audio, sr)
    sd.wait()


def play(
    audio: np.ndarray,
    phrase: Phrase,
    *,
    confirmed: bool = False,
    volume: float = DEFAULT_VOLUME,
    limiter: PlaybackLimiter | None = None,
) -> None:
    """Play rendered audio to the speakers, enforcing caution, volume and rate limits.

    volume is a digital gain capped at MAX_VOLUME. Actual loudness also depends
    on the system volume and speakers, which this can't control.
    """
    if phrase.playback_caution and not confirmed:
        why = phrase.warning or "It can frighten or provoke your birds."
        raise ConfirmationRequired(f"'{phrase.id}' needs confirmation before playing. {why}")
    if not 0.0 < volume <= MAX_VOLUME:
        raise ValueError(f"volume must be in (0, {MAX_VOLUME}]")
    (limiter or PlaybackLimiter()).check_and_record()
    _play_audio(audio * volume, SAMPLE_RATE)


def save(audio: np.ndarray, path: Path) -> None:
    sf.write(path, audio, SAMPLE_RATE, subtype="PCM_16")
