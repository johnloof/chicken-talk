"""Sound-event detection for live microphone input and audio files.

EventDetector is a streaming detector: feed it audio blocks of any size and it
returns finished events. Every 10 ms it measures energy in N_BANDS equal-width
frequency bands across the chicken band (250 Hz - 8 kHz, config.py) from a
1024-point FFT window ending at the frame, smoothed over 2 frames:

- Score: the largest amount any band sits above its own noise floor. Chick
  peeps (2-5 kHz) and clucks (0.3-1.5 kHz) are tonal, so their energy sits in a
  few bands; per-band scoring finds them under broadband noise (fans, wind)
  where whole-band energy can't. (Inherited from canary_talk, where per-band
  scoring raised call coverage at 10 dB SNR from 15% to 59%.)
- Noise floor: per-band median over a short warm-up, then an exponential
  average (time constant FLOOR_TAU_S) of quiet frames. Frozen while an event
  is active, except when a sound runs the full MAX_EVENT_S without a pause:
  then the floor is re-learned from that stretch's quietest frames, so a yard
  that got louder (wind, rain, a generator) can't lock the detector "on".
- Hysteresis: an event starts when the score reaches ON_MARGIN_DB and stays
  active while it is at least OFF_MARGIN_DB.
- Merging: quiet gaps shorter than merge_gap_s don't end an event, so events
  are bouts of calls, which is the unit the classifier labels and the app
  captions. Measured on the Chick Call Dataset (4 recordings, 44 min, 3,013
  annotated calls; peeps 0.13 s pleasure / 0.30 s distress, gaps between peeps
  median 0.09-0.27 s):
      merge gap 0.25 s: 1,077 events, 99.8% of annotated call time inside an
                        event, median event 0.85 s, 4% of events mix pleasure
                        and distress peeps (< 80% one label)
      merge gap 0.10 s: 2,159 events, 99.8% coverage, median 0.37 s, 2% mixed
  0.25 s is kept: bouts give the classifier rhythm to work with, and it keeps a
  crow's syllables and a food-call bout (~0.9 s, McGrath et al. 2024) together.
  Events with no annotated call were 10/min at 0.25 s; they are quiet
  (median 17-21 dB above the floor vs 34-48 dB for calls) and low (peak
  ~430 Hz): movement and handling noise in the recording box. They train the
  "other" class.
- MAX_EVENT_S = 5 s: continuous peeping (p90 event 4.6 s) and long cackles are
  reported in 5 s chunks so captions stay responsive; a gakel (mean 3.8 s)
  fits in one event.

The same detector is used for training data (classify.py) and live listening,
so the classifier sees the same kind of events in both.
"""

from __future__ import annotations

import queue
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from .config import BAND_HIGH_HZ, BAND_LOW_HZ, SAMPLE_RATE

FRAME_S = 0.01
WARMUP_S = 0.5
ON_MARGIN_DB = 10.0
OFF_MARGIN_DB = 6.0
N_BANDS = 12
N_FFT = 1024
SMOOTH_FRAMES = 2
FLOOR_TAU_S = 3.0
FLOOR_RELEARN_PERCENTILE = 10.0  # see EventDetector._step: re-learning the floor after a max-length event
MERGE_GAP_S = 0.25
MIN_EVENT_S = 0.02
MAX_EVENT_S = 5.0  # long bouts are reported in chunks so captions stay responsive
PAD_S = 0.05
BLOCK_SIZE = 4096


@dataclass
class Event:
    start: float  # seconds since the stream started (includes padding)
    end: float
    audio: np.ndarray  # mono float32, unfiltered, with PAD_S padding each side
    sample_rate: int
    peak_db_above_floor: float

    @property
    def duration(self) -> float:
        return self.end - self.start


class EventDetector:
    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        merge_gap_s: float = MERGE_GAP_S,
        min_event_s: float = MIN_EVENT_S,
        max_event_s: float = MAX_EVENT_S,
    ):
        self.sr = sample_rate
        self.hop = int(round(FRAME_S * sample_rate))
        self.merge_frames = int(round(merge_gap_s / FRAME_S))
        # The FFT window and smoothing keep a loud sound "loud" for a few frames after
        # it ends, so short clicks would pass a plain frame count; discount that smear.
        self.smear_frames = int(np.ceil((N_FFT - self.hop) / self.hop)) + SMOOTH_FRAMES - 1
        self.min_frames = max(1, int(round(min_event_s / FRAME_S))) + self.smear_frames
        self.max_frames = int(round(max_event_s / FRAME_S))
        self.pad_frames = int(round(PAD_S / FRAME_S))
        self.warmup_frames = int(round(WARMUP_S / FRAME_S))
        self.floor_alpha = FRAME_S / FLOOR_TAU_S

        # Band-averaging matrix: rfft bins -> N_BANDS equal-width bands in the chicken range.
        high = min(BAND_HIGH_HZ, 0.45 * sample_rate)
        freqs = np.fft.rfftfreq(N_FFT, 1 / sample_rate)
        edges = np.linspace(BAND_LOW_HZ, high, N_BANDS + 1)
        m = np.stack([(freqs >= lo) & (freqs < hi) for lo, hi in zip(edges[:-1], edges[1:])], axis=1)
        self._band_matrix = m / m.sum(axis=0, keepdims=True)
        self._window = np.hanning(N_FFT).astype("float32")
        self._history = np.zeros(N_FFT - self.hop, dtype="float32")  # samples before the pending tail
        self._raw_tail = np.zeros(0, dtype="float32")
        self._prev_power: deque[np.ndarray] = deque(maxlen=SMOOTH_FRAMES - 1)

        self.frame_index = 0
        self.floor_db: np.ndarray | None = None  # per band
        self._warmup_levels: list[np.ndarray] = []
        self._preroll: deque[np.ndarray] = deque(maxlen=self.pad_frames)

        self._active = False
        self._event_frames: list[np.ndarray] = []
        self._event_start_frame = 0
        self._last_loud_frame = 0  # index into _event_frames of the last above-threshold frame
        self._loud_count = 0
        self._peak_db = -np.inf
        self._event_levels: list[np.ndarray] = []

    # -- public API -----------------------------------------------------------------

    def process(self, block: np.ndarray) -> list[Event]:
        """Feed a block of mono audio; return any events that finished."""
        block = np.asarray(block, dtype="float32").reshape(-1)
        raw = np.concatenate([self._raw_tail, block])
        n = len(raw) // self.hop
        events = []
        if n:
            # FFT windows of N_FFT samples ending at each frame's end, computed in one batch.
            ext = np.concatenate([self._history, raw[: n * self.hop]])
            starts = np.arange(n) * self.hop
            windows = ext[starts[:, None] + np.arange(N_FFT)[None, :]] * self._window
            power = (np.abs(np.fft.rfft(windows, axis=1)) ** 2) @ self._band_matrix
            for i in range(n):
                smoothed = (power[i] + sum(self._prev_power)) / (1 + len(self._prev_power))
                self._prev_power.append(power[i])  # deque keeps the last SMOOTH_FRAMES - 1
                levels = 10.0 * np.log10(smoothed + 1e-20)
                ev = self._step(raw[i * self.hop:(i + 1) * self.hop], levels)
                if ev is not None:
                    events.append(ev)
            self._history = ext[-(N_FFT - self.hop):]
        self._raw_tail = raw[n * self.hop:]
        return events

    @property
    def active(self) -> bool:
        """True while a sound is in progress (not yet reported as an event)."""
        return self._active

    def flush(self) -> list[Event]:
        """End of stream: return the event in progress, if any."""
        ev = self._finish() if self._active else None
        return [ev] if ev is not None else []

    # -- internals ------------------------------------------------------------------

    def _step(self, frame: np.ndarray, levels: np.ndarray) -> Event | None:
        idx = self.frame_index
        self.frame_index += 1

        if idx < self.warmup_frames:
            self._warmup_levels.append(levels)
            self._preroll.append(frame)
            if idx == self.warmup_frames - 1:
                self.floor_db = np.median(np.stack(self._warmup_levels), axis=0)
            return None

        assert self.floor_db is not None
        above = float(np.max(levels - self.floor_db))

        if not self._active:
            if above >= ON_MARGIN_DB:
                self._active = True
                self._event_frames = list(self._preroll) + [frame]
                self._event_levels = [levels]
                self._event_start_frame = idx - len(self._preroll)
                self._last_loud_frame = len(self._event_frames) - 1
                self._loud_count = 1
                self._peak_db = above
                self._preroll.clear()
            else:
                self.floor_db = self.floor_db + self.floor_alpha * (levels - self.floor_db)
                self._preroll.append(frame)
            return None

        self._event_frames.append(frame)
        self._event_levels.append(levels)
        if above >= OFF_MARGIN_DB:
            self._last_loud_frame = len(self._event_frames) - 1
            self._loud_count += 1
            self._peak_db = max(self._peak_db, above)

        quiet_for = len(self._event_frames) - 1 - self._last_loud_frame
        if quiet_for >= self.merge_frames:
            return self._finish()
        if len(self._event_frames) >= self.max_frames:
            # A sound that never pauses for MAX_EVENT_S is usually the room getting louder
            # (wind, voices, a fan), not a bird: re-learn the floor from the quietest
            # moments of this stretch, or the detector would stay "on" forever. Real call
            # bouts have gaps between notes, so their quietest 10% is still close to the floor.
            if FLOOR_RELEARN_PERCENTILE is not None:
                quiet = np.percentile(np.stack(self._event_levels), FLOOR_RELEARN_PERCENTILE, axis=0)
                self.floor_db = np.maximum(self.floor_db, quiet)
            return self._finish()
        return None

    def _finish(self) -> Event | None:
        keep = min(len(self._event_frames), self._last_loud_frame + 1 + self.pad_frames)
        frames = self._event_frames[:keep]
        trailing = self._event_frames[keep:]
        loud = self._loud_count
        start_frame = self._event_start_frame
        peak = self._peak_db

        self._active = False
        self._event_frames = []
        self._loud_count = 0
        self._peak_db = -np.inf
        self._preroll.clear()
        self._preroll.extend(trailing[-self.pad_frames:] if self.pad_frames else [])

        if loud < self.min_frames:
            return None
        audio = np.concatenate(frames)
        start = start_frame * FRAME_S
        return Event(start, start + len(frames) * FRAME_S, audio, self.sr, float(peak))


# -- audio sources ------------------------------------------------------------------


def file_blocks(path: Path, block_size: int = BLOCK_SIZE) -> tuple[Iterator[np.ndarray], int]:
    """Blocks of mono float32 audio from a file, plus its sample rate."""
    info = sf.info(path)

    def gen() -> Iterator[np.ndarray]:
        for block in sf.blocks(path, blocksize=block_size, dtype="float32", always_2d=True):
            yield block.mean(axis=1)

    return gen(), info.samplerate


def mic_blocks(device: int | str | None = None, sample_rate: int = SAMPLE_RATE,
               block_size: int = BLOCK_SIZE) -> Iterator[np.ndarray]:
    """Blocks of mono float32 audio from a microphone, until interrupted."""
    import sounddevice as sd  # imported lazily: needs PortAudio and a device

    q: queue.Queue[np.ndarray] = queue.Queue()

    def callback(indata, frames, time_info, status):
        q.put(indata[:, 0].copy())

    with sd.InputStream(device=device, channels=1, samplerate=sample_rate,
                        blocksize=block_size, dtype="float32", callback=callback):
        while True:
            yield q.get()


def detect_events(blocks: Iterator[np.ndarray], sample_rate: int, **kwargs) -> Iterator[Event]:
    detector = EventDetector(sample_rate, **kwargs)
    for block in blocks:
        yield from detector.process(block)
    yield from detector.flush()


def list_input_devices() -> list[str]:
    import sounddevice as sd

    default = sd.default.device[0]
    return [
        f"{'*' if i == default else ' '} {i}: {d['name']} ({int(d['default_samplerate'])} Hz)"
        for i, d in enumerate(sd.query_devices())
        if d["max_input_channels"] > 0
    ]
