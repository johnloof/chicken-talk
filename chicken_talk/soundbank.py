"""Cut labelled chicken clips out of the source recordings into a clip bank.

Layout produced:
    data/clips/<category>/<source>__<recording-stem>__<start_ms>.wav
    data/clips/index.csv

Sources (see dataset.py):
- Chick Call Dataset: every pleasure (p) and distress (d) call is cut at its
  annotated onset/offset plus up to PAD_S on each side (never past the midpoint
  to a neighbouring call). Uncertain (q) calls are skipped. The SNR compares
  the call's band energy with the median energy of 50 ms windows in the
  recording's unannotated stretches (at least NOISE_MARGIN_S from any call).
- Adult recordings (Freesound, Wikimedia), one weak label per recording: the
  live event detector (capture.detect_events) finds the sounds, and only
  events with a plausible duration for the recording's category
  (CATEGORY_DURATION_S) are kept. A bout of clucks or a whole crow is one
  clip. The SNR compares the event with the recording's audio outside all
  detected events.

Each index row describes one clip: category (the phrases.json vocalization;
`label` repeats it for older code), classifier label, source and position, gap
to the next clip of the same category in the same recording (used for natural
spacing when speaking), duration, loudness, SNR, and licence/author/URL for
attribution. Clips are the original audio, mono, unfiltered, with 5 ms fades
to avoid clicks.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

from .config import BAND_HIGH_HZ, BAND_LOW_HZ, CHICK_DIR, CLIPS_DIR, SAMPLE_RATE
from .dataset import CLASSIFIER_LABEL, adult_recordings, chick_annotations

CHICK_SOURCE = "zenodo_chickcall"
CHICK_LICENSE = "CC-BY-4.0"
CHICK_AUTHOR = "Chick Call Dataset authors (Zenodo 6655837)"
CHICK_URL = "https://zenodo.org/records/6655837"
CHICK_CATEGORIES = {"chick_pleasure", "chick_distress"}  # chick_uncertain is not used
# Chick peeps sit at ~2-6 kHz while the brooder recordings' background noise is
# mostly below 2 kHz, so chick SNR is measured in this band (in 250 Hz-8 kHz the
# quiet pleasure peeps would score a median ~3 dB; here ~15 dB).
CHICK_SNR_BAND_HZ = (2_000, 8_000)

# Plausible event length per adult category (seconds). Events outside these are
# probably a different sound in the same recording (or several merged sounds).
# The detector reports long sounds in 5 s chunks (capture.MAX_EVENT_S), so
# single-sound categories stop below 5 s: a 5 s chunk would cut a crow in half.
# Bout categories (cackling, clucking, peeping) may use whole 5 s chunks.
CATEGORY_DURATION_S = {
    "crow": (0.8, 4.5),
    "cackle": (0.15, 5.0),
    "cluck": (0.05, 3.0),
    "food_call": (0.2, 3.0),
    "fast_cluck": (0.2, 3.0),
    "contentment_trill": (0.2, 5.0),
    "brooding_cluck": (0.05, 2.0),
    "gakel": (1.0, 4.9),
    "whine": (0.5, 4.0),
    "aerial_alarm": (0.3, 3.0),
    "ground_alarm": (0.2, 5.0),
    "distress_squawk": (0.2, 4.9),
    "alarm": (0.1, 5.0),
    "chick_peep": (0.05, 5.0),
}
DEFAULT_DURATION_S = (0.05, 5.0)

PAD_S = 0.02
NOISE_MARGIN_S = 0.05
NOISE_WINDOW_S = 0.05
MIN_CLIP_S = 0.02
MAX_GAP_S = 1.5  # a longer pause ends a bout; gap_after is left empty
FADE_S = 0.005
INDEX_NAME = "index.csv"
_EPS = 1e-12

INDEX_COLUMNS = ["clip_path", "category", "label", "classifier_label", "source", "source_file", "source_id",
                 "start", "end", "duration", "gap_after", "sample_rate", "rms_dbfs", "peak_dbfs", "snr_db",
                 "license", "author", "url"]


def _db(x: float) -> float:
    return 20.0 * np.log10(max(x, _EPS))


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)))) if x.size else 0.0


def _fade(clip: np.ndarray, sr: int) -> np.ndarray:
    n = min(int(FADE_S * sr), clip.size // 2)
    if n == 0:
        return clip
    out = clip.copy()
    ramp = np.linspace(0.0, 1.0, n, dtype=out.dtype)
    out[:n] *= ramp
    out[-n:] *= ramp[::-1]
    return out


def _bandpass(audio: np.ndarray, sr: int, band: tuple[float, float] = (BAND_LOW_HZ, BAND_HIGH_HZ)) -> np.ndarray:
    high = min(band[1], 0.45 * sr)
    sos = butter(4, [band[0], high], btype="bandpass", fs=sr, output="sos")
    return sosfiltfilt(sos, audio)


def _read_mono(path: Path) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    return audio.mean(axis=1), sr


def _noise_rms(band: np.ndarray, sr: int, busy: list[tuple[float, float]]) -> float:
    """Median RMS of NOISE_WINDOW_S windows lying outside every busy (start, end) span."""
    mask = np.ones(band.size, dtype=bool)
    for s, e in busy:
        mask[max(0, int((s - NOISE_MARGIN_S) * sr)):min(band.size, int((e + NOISE_MARGIN_S) * sr))] = False
    win = max(1, int(NOISE_WINDOW_S * sr))
    n = band.size // win
    if n == 0:
        return float("nan")
    frames = band[: n * win].reshape(n, win)
    quiet = mask[: n * win].reshape(n, win).all(axis=1)
    if not quiet.any():
        return float("nan")
    return float(np.median(np.sqrt(np.mean(frames[quiet] ** 2, axis=1))))


def _write_clip(clip: np.ndarray, sr: int, out_dir: Path, rel: Path) -> None:
    target = out_dir / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    sf.write(target, _fade(clip, sr), sr, subtype="PCM_16")


def _row(rel: Path, category: str, source: str, source_file: str, source_id: str, start: float, end: float,
         clip: np.ndarray, sr: int, band_clip: np.ndarray, noise: float, license_: str, author: str,
         url: str) -> dict:
    return {
        "clip_path": rel.as_posix(),
        "category": category,
        "label": category,
        "classifier_label": CLASSIFIER_LABEL.get(category, ""),
        "source": source,
        "source_file": source_file,
        "source_id": source_id,
        "start": round(float(start), 4),
        "end": round(float(end), 4),
        "duration": clip.size / sr,
        "gap_after": None,
        "sample_rate": sr,
        "rms_dbfs": round(_db(_rms(clip)), 2),
        "peak_dbfs": round(_db(float(np.max(np.abs(clip)))), 2),
        "snr_db": round(_db(_rms(band_clip)) - _db(noise), 2) if noise == noise else None,
        "license": license_,
        "author": author,
        "url": url,
    }


def _gap(starts: np.ndarray, ends: np.ndarray, cats: list[str], i: int) -> float | None:
    """Gap to the next sound if it has the same category and starts within MAX_GAP_S."""
    if i + 1 >= len(starts) or cats[i + 1] != cats[i]:
        return None
    g = float(starts[i + 1] - ends[i])
    return round(g, 4) if 0 <= g <= MAX_GAP_S else None


def chick_clip_rows(wave: str, calls: pd.DataFrame, chick_dir: Path, out_dir: Path) -> list[dict]:
    """Cut every pleasure/distress call of one chick recording."""
    audio, sr = _read_mono(chick_dir / wave)
    band = _bandpass(audio, sr, CHICK_SNR_BAND_HZ)
    calls = calls.sort_values("start").reset_index(drop=True)
    starts, ends, labels = calls["start"].to_numpy(), calls["end"].to_numpy(), calls["label"].tolist()
    noise = _noise_rms(band, sr, list(zip(starts, ends)))
    stem = Path(wave).stem
    rows = []
    for i, label in enumerate(labels):
        if label not in CHICK_CATEGORIES:
            continue
        lo = max(starts[i] - PAD_S, (ends[i - 1] + starts[i]) / 2 if i else 0.0, 0.0)
        hi = min(ends[i] + PAD_S, (ends[i] + starts[i + 1]) / 2 if i + 1 < len(labels) else np.inf)
        a, b = int(round(lo * sr)), min(int(round(hi * sr)), audio.size)
        if b - a < MIN_CLIP_S * sr:
            continue
        rel = Path(label) / f"{CHICK_SOURCE}__{stem}__{int(round(starts[i] * 1000)):07d}.wav"
        _write_clip(audio[a:b], sr, out_dir, rel)
        row = _row(rel, label, CHICK_SOURCE, wave, stem, starts[i], ends[i], audio[a:b], sr,
                   band[int(round(starts[i] * sr)):int(round(ends[i] * sr))], noise,
                   CHICK_LICENSE, CHICK_AUTHOR, CHICK_URL)
        row["gap_after"] = _gap(starts, ends, labels, i)
        rows.append(row)
    return rows


def adult_clip_rows(rec: pd.Series, out_dir: Path, detect=None) -> list[dict]:
    """Detected events of one weakly labelled adult recording, filtered by plausible duration."""
    if detect is None:
        from .capture import detect_events as detect
    path = Path(rec["path"])
    audio, sr = _read_mono(path)
    if sr != SAMPLE_RATE:
        raise ValueError(f"{path}: sample rate {sr}, expected {SAMPLE_RATE} (re-run the fetch script)")
    blocks = (audio[i:i + 4096] for i in range(0, audio.size, 4096))
    events = list(detect(blocks, sr))
    if not events:
        return []
    band = _bandpass(audio, sr)
    noise = _noise_rms(band, sr, [(e.start, e.end) for e in events])
    category = rec["category"]
    lo_s, hi_s = CATEGORY_DURATION_S.get(category, DEFAULT_DURATION_S)
    source = rec.get("source", "") or path.parent.name
    rows = []
    for ev in events:
        a, b = max(0, int(round(ev.start * sr))), min(audio.size, int(round(ev.end * sr)))
        if not lo_s <= (b - a) / sr <= hi_s:
            continue
        rel = Path(category) / f"{source}__{path.stem}__{int(round(ev.start * 1000)):07d}.wav"
        _write_clip(audio[a:b], sr, out_dir, rel)
        rows.append(_row(rel, category, source, path.name, str(rec.get("id", "")), a / sr, b / sr, audio[a:b], sr,
                         band[a:b], noise, rec.get("license", ""), rec.get("author", ""), rec.get("url", "")))
    starts = np.array([r["start"] for r in rows])
    ends = np.array([r["end"] for r in rows])
    cats = [r["category"] for r in rows]
    for i, r in enumerate(rows):
        r["gap_after"] = _gap(starts, ends, cats, i)
    return rows


def build_clip_bank(
    chick_dir: Path = CHICK_DIR,
    adult: pd.DataFrame | None = None,
    out_dir: Path = CLIPS_DIR,
    *,
    force: bool = False,
    progress: bool = True,
    detect=None,
) -> pd.DataFrame:
    """Build the clip bank and return its index.

    adult: adult recording metadata (default: dataset.adult_recordings()).
    Works with only the chick data, or only adult data, present. If an index
    already exists it is returned unless force=True, in which case the folders
    the previous build generated are deleted first.
    """
    index_path = out_dir / INDEX_NAME
    if index_path.exists() and not force:
        return load_index(out_dir)
    if adult is None:
        adult = adult_recordings()
    has_chicks = chick_dir.exists() and any(chick_dir.glob("*.csv"))
    if not has_chicks and adult.empty:
        raise FileNotFoundError("No source audio. Run scripts/fetch_zenodo.py (chick calls) and/or "
                                "scripts/fetch_wikimedia.py / scripts/fetch_freesound.py (adult calls) first.")

    if index_path.exists():
        # Remove only folders this module generated (listed in the old index).
        old = pd.read_csv(index_path)
        for cat in old["category" if "category" in old else "label"].dropna().unique():
            shutil.rmtree(out_dir / str(cat), ignore_errors=True)
        index_path.unlink()

    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    if has_chicks:
        for wave, calls in chick_annotations(chick_dir).groupby("wave", sort=True):
            rows.extend(chick_clip_rows(wave, calls, chick_dir, out_dir))
            if progress:
                print(f"  chick recording {wave}: {len(rows)} clips so far", flush=True)
    for i, (_, rec) in enumerate(adult.iterrows(), 1):
        try:
            rows.extend(adult_clip_rows(rec, out_dir, detect))
        except Exception as e:  # one undecodable download shouldn't stop the build
            print(f"  skipped {rec.get('path')}: {e}")
        if progress and (i % 25 == 0 or i == len(adult)):
            print(f"  {i}/{len(adult)} adult recordings, {len(rows)} clips", flush=True)

    pd.DataFrame(rows, columns=INDEX_COLUMNS).to_csv(index_path, index=False)
    return load_index(out_dir)


def load_index(out_dir: Path = CLIPS_DIR) -> pd.DataFrame:
    path = out_dir / INDEX_NAME
    if not path.exists():
        raise FileNotFoundError(f"No clip bank at {out_dir}. Run `chicken-talk build-bank` first.")
    text = {c: str for c in ("source_id", "license", "author", "url", "classifier_label")}
    return pd.read_csv(path, dtype=text)


def summarize(index: pd.DataFrame) -> pd.DataFrame:
    """Per-category clip counts, source recordings, total duration and median SNR."""
    return (
        index.groupby("category")
        .agg(clips=("clip_path", "size"), recordings=("source_file", "nunique"), total_s=("duration", "sum"),
             median_s=("duration", "median"), median_snr_db=("snr_db", "median"))
        .round(2)
        .sort_values("clips", ascending=False)
    )


def attribution(index: pd.DataFrame) -> pd.DataFrame:
    """One row per source recording used, with the credit fields (author, licence, URL)."""
    cols = ["source", "source_file", "author", "license", "url"]
    return index[cols].drop_duplicates().sort_values(cols[:2]).reset_index(drop=True)
