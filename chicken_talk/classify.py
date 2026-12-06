"""Chicken call classifier for detected events.

Classes (dataset.CLASSIFIER_LABEL, plus "other"):

  chick_distress, chick_pleasure  - Chick Call Dataset (Zenodo 6655837): every call
                                    is annotated, so each detected event (a bout of
                                    peeps, see capture.py) takes the label holding
                                    most of its annotated call time. Events that are
                                    mostly "uncertain" calls are dropped.
  crow, cackle, alarm, cluck      - adult recordings from Freesound / Wikimedia with
                                    one weak label per recording (dataset.categorize).
                                    Only events of a plausible length for the label
                                    (ADULT_DURATION_S) and clearly above the noise
                                    floor (ADULT_MIN_PEAK_DB) are used; the rest are
                                    dropped, never relabelled "other".
  other                           - stretches of the chick recordings with no
                                    annotated call (movement and handling noise), and
                                    every event in data/negatives/train (speech,
                                    household and yard sounds, scripts/make_negatives.py).

The training set is made by running the live EventDetector over the recordings,
so the classifier is trained on exactly the kind of events it sees live. Each
file is also processed in AUGMENTED_COPIES degraded versions (background noise,
and room reverb in about half).

A class with fewer than MIN_CLASS_EVENTS original events, or from fewer than
MIN_CLASS_RECORDINGS recordings, is left out of the model rather than learned
from a handful of examples; the model file records which classes it has
(meta["classes"]), and the app treats the missing ones as "not recognised yet".

Limitations: the chick data is 4 chicks under 12 hours old in one recording
box; adult data is whatever free recordings were found, labelled per
recording. Expect lower accuracy on your flock until Teach mode adds your own
recordings (weighted USER_WEIGHT times).
"""

from __future__ import annotations

import json
import os
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from .capture import detect_events
from .config import CHICK_DIR, DATA_DIR
from .dataset import CLASSIFIER_LABEL, adult_recordings, chick_annotations
from .features import FEATURE_VERSION, event_features, feature_names

MODELS_DIR = DATA_DIR / "models"
MODEL_PATH = MODELS_DIR / "calls.joblib"
MODEL_INFO_PATH = MODELS_DIR / "calls.json"
TRAINING_SET_PATH = MODELS_DIR / "training_events.csv"
# Every label the classifier can know; a trained model has a subset (meta["classes"]).
CLASSES = ("chick_distress", "chick_pleasure", "cluck", "crow", "cackle", "alarm", "other")
CHICK_CLASSES = ("chick_distress", "chick_pleasure")
MIN_VOCAL_OVERLAP_S = 0.05  # an event holding this much annotated call time is a call event
MIN_CLASS_EVENTS = 20
MIN_CLASS_RECORDINGS = 2
# Plausible event lengths (s) for weakly labelled adult recordings. Events are bouts
# (capture.MERGE_GAP_S) chunked at 5 s. Crow: 4-5 syllables over ~1.5-3 s; a cluck
# bout can be one short cluck; alarm calls 0.4-2.2 s (aerial, Wilson & Evans 2012)
# or a longer pulse series (ground).
ADULT_DURATION_S = {
    "crow": (0.8, 5.1),
    "cackle": (0.3, 5.1),
    "cluck": (0.08, 5.1),
    "alarm": (0.3, 5.1),
}
ADULT_MIN_PEAK_DB = 15.0  # background birds far from the microphone are not used


@dataclass
class Prediction:
    label: str  # one of the model's classes
    confidence: float
    probabilities: dict[str, float] = field(default_factory=dict)


# -- training data ------------------------------------------------------------------


def label_chick_event(start: float, end: float, ann: pd.DataFrame) -> str | None:
    """Label an event from a chick recording by its overlap with the annotated calls.

    "other" if it holds less than MIN_VOCAL_OVERLAP_S of annotated call time; else
    the label with the most overlap; None (drop) if that is chick_uncertain.
    """
    ov = (np.minimum(ann["end"], end) - np.maximum(ann["start"], start)).clip(lower=0)
    if ov.sum() < MIN_VOCAL_OVERLAP_S:
        return "other"
    best = ov.groupby(ann["label"].to_numpy()).sum().idxmax()
    return best if best in CHICK_CLASSES else None


def label_adult_event(label: str, duration: float, peak_db: float) -> str | None:
    lo, hi = ADULT_DURATION_S.get(label, (0.08, 5.1))
    return label if lo <= duration <= hi and peak_db >= ADULT_MIN_PEAK_DB else None


# Augmentation: the chick recordings are a quiet box with a steady fan (peeps at
# about -26 dBFS (pleasure) and -14 dBFS (distress)); yards and coops are noisier
# and barns echo, so each recording is also processed in degraded copies. Gain alone
# makes no difference (detector and features are level-relative), so the copies spend
# their variety on SNR and reverb.
AUGMENTED_COPIES = 3
AUG_GAIN_DB = (-25.0, 0.0)
AUG_SNR_DB = (0.0, 35.0)  # relative to a typical call level
AUG_REVERB_PROB = 0.5
AUG_RT60_S = (0.2, 0.8)
TYPICAL_CALL_DBFS = -20.0
NEGATIVE_PAD_S = 1.0
NEGATIVES_DIR = DATA_DIR / "negatives" / "train"


def colored_noise(n: int, sr: int, kind: str, rng: np.random.Generator) -> np.ndarray:
    """Unit-RMS noise: white, pink (1/f), brown (1/f^2), or mains hum (50/60 Hz harmonics)."""
    if kind == "hum":
        t = np.arange(n) / sr
        f0 = rng.choice([50.0, 60.0])
        x = sum(rng.uniform(0.2, 1.0) / k * np.sin(2 * np.pi * f0 * k * t + rng.uniform(0, 6.3))
                for k in range(1, 30))
        x = x + 0.1 * rng.normal(size=n)
    else:
        spec = np.fft.rfft(rng.normal(size=n))
        f = np.fft.rfftfreq(n, 1 / sr)
        f[0] = f[1] if n > 1 else 1.0
        exponent = {"white": 0.0, "pink": 0.5, "brown": 1.0}[kind]
        x = np.fft.irfft(spec / f ** exponent, n)
    return (x / (np.sqrt(np.mean(x ** 2)) + 1e-12)).astype("float32")


def room_impulse_response(sr: int, rt60: float, rng: np.random.Generator) -> np.ndarray:
    """Synthetic room response: direct sound, a few early reflections (2-20 ms),
    and an exponentially decaying diffuse tail whose high frequencies die
    faster (air and furnishing absorption). Unit energy."""
    n = max(2, int(1.2 * rt60 * sr))
    t = np.arange(n) / sr
    tail = rng.normal(size=n) * np.exp(-6.908 * t / rt60)  # -60 dB at rt60
    # High-frequency damping: blend in a low-passed tail that takes over over time.
    smooth = np.convolve(tail, np.ones(4) / 4, mode="same")
    w = np.clip(t / rt60, 0, 1) * rng.uniform(0.3, 1.0)
    h = (1 - w) * tail + w * smooth
    h *= rng.uniform(0.2, 0.6) / (np.sqrt(np.sum(h ** 2)) + 1e-12)  # direct-to-reverb ratio
    h[0] += 1.0
    for _ in range(int(rng.integers(2, 6))):
        h[min(n - 1, int(rng.uniform(0.002, 0.02) * sr))] += rng.uniform(0.2, 0.6) * rng.choice([-1, 1])
    return (h / np.sqrt(np.sum(h ** 2))).astype("float32")


def augment(audio: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Optional room reverb, random gain, and background noise at a random SNR; never clips."""
    from scipy.signal import fftconvolve

    if rng.random() < AUG_REVERB_PROB:
        wet = fftconvolve(audio, room_impulse_response(sr, rng.uniform(*AUG_RT60_S), rng))[: len(audio)]
        audio = wet * (np.abs(audio).max() / (np.abs(wet).max() + 1e-12))
    gain_db = rng.uniform(*AUG_GAIN_DB)
    snr_db = rng.uniform(*AUG_SNR_DB)
    kind = str(rng.choice(["white", "pink", "brown", "hum"]))
    noise_dbfs = TYPICAL_CALL_DBFS + gain_db - snr_db
    out = audio * 10 ** (gain_db / 20) + colored_noise(len(audio), sr, kind, rng) * 10 ** (noise_dbfs / 20)
    peak = np.abs(out).max()
    return (out / peak * 0.99 if peak > 0.99 else out).astype("float32")


def _array_blocks(audio: np.ndarray, size: int = 4096):
    for i in range(0, len(audio), size):
        yield audio[i:i + size]


def _featurizer(feature_set: str):
    if feature_set == "phone":
        from .portable import phone_feature_names, phone_features

        return phone_features, phone_feature_names()
    return event_features, feature_names()


def _events_for_file(args: tuple) -> list[dict]:
    """Detect and featurize events in one file and its augmented copies.

    args = (path, kind, payload, seed[, feature_set]):
      kind "chick":    payload = this recording's annotations (records of start/end/label)
      kind "adult":    payload = the recording's classifier label
      kind "negative": payload = None, every event is "other"
    feature_set "desktop" (default) or "phone".
    """
    path, kind, payload, seed = args[:4]
    path = Path(path)
    featurize, names = _featurizer(args[4] if len(args) > 4 else "desktop")
    rng = np.random.default_rng(seed)
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    ann = pd.DataFrame(payload) if kind == "chick" else None
    offset = 0.0
    if kind != "chick":
        # Clips often start instantly: pad so the detector can learn a floor, and add a
        # faint floor so digital silence doesn't make the threshold ~-200 dB.
        pad = np.zeros(int(NEGATIVE_PAD_S * sr), dtype="float32")
        audio = np.concatenate([pad, audio, pad])
        audio += colored_noise(len(audio), sr, "white", rng) * 10 ** (-80 / 20)
        offset = NEGATIVE_PAD_S

    rows = []
    for variant in range(1 + AUGMENTED_COPIES):
        x = audio if variant == 0 else augment(audio, sr, rng)
        for ev in detect_events(_array_blocks(x), sr):
            if kind == "chick":
                label = label_chick_event(ev.start - offset, ev.end - offset, ann)
            elif kind == "adult":
                label = label_adult_event(payload, ev.duration, ev.peak_db_above_floor)
            else:
                label = "other"
            if label is None:
                continue
            rows.append({"wave": f"{kind}:{path.name}", "source": kind, "variant": variant,
                         "start": round(ev.start - offset, 3), "end": round(ev.end - offset, 3),
                         "label": label, **dict(zip(names, featurize(ev.audio, sr)))})
    return rows


META_COLUMNS = ["wave", "source", "variant", "start", "end", "label"]


def training_jobs(chick_dir: Path = CHICK_DIR, negatives_dir: Path = NEGATIVES_DIR,
                  adult: pd.DataFrame | None = None, feature_set: str = "desktop") -> list[tuple]:
    jobs: list[tuple] = []
    try:
        ann = chick_annotations(chick_dir)
    except FileNotFoundError:
        ann = None
    if ann is not None:
        for wave, a in ann.groupby("wave", sort=True):
            if (chick_dir / wave).exists():
                recs = a[["start", "end", "label"]].to_dict("records")
                jobs.append((chick_dir / wave, "chick", recs, len(jobs), feature_set))
    adult = adult_recordings() if adult is None else adult
    for r in adult.itertuples():
        label = CLASSIFIER_LABEL.get(r.category)
        if label and Path(r.path).exists():
            jobs.append((Path(r.path), "adult", label, len(jobs), feature_set))
    negatives = sorted(negatives_dir.glob("*.wav")) if negatives_dir.exists() else []
    jobs += [(wav, "negative", None, len(jobs) + i, feature_set) for i, wav in enumerate(negatives)]
    return jobs


def build_training_set(chick_dir: Path = CHICK_DIR, negatives_dir: Path = NEGATIVES_DIR,
                       adult: pd.DataFrame | None = None, workers: int | None = None,
                       progress: bool = True, feature_set: str = "desktop") -> pd.DataFrame:
    jobs = training_jobs(chick_dir, negatives_dir, adult, feature_set)
    kinds = [j[1] for j in jobs]
    if "chick" not in kinds and "adult" not in kinds:
        raise FileNotFoundError(f"No chicken recordings found ({chick_dir}). Run scripts/fetch_zenodo.py.")
    if progress:
        print(f"  {kinds.count('chick')} chick recordings, {kinds.count('adult')} adult recordings, "
              f"{kinds.count('negative')} negative files")
        if "negative" not in kinds:
            print("  warning: no negative examples (run scripts/make_negatives.py); "
                  "speech and household sounds may be mistaken for chickens")
    # Long chick recordings first, so they don't end up last on one worker.
    jobs.sort(key=lambda j: j[1] != "chick")
    rows: list[dict] = []
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, file_rows in enumerate(pool.map(_events_for_file, jobs, chunksize=1), 1):
            rows.extend(file_rows)
            if progress and (i % 100 == 0 or i == len(jobs)):
                print(f"  {i}/{len(jobs)} files, {len(rows)} events", flush=True)
    return pd.DataFrame(rows, columns=META_COLUMNS + _featurizer(feature_set)[1])


def usable_classes(df: pd.DataFrame) -> list[str]:
    """Classes with enough original (un-augmented) events from enough recordings.
    Teach-mode clips count fully."""
    orig = df[(df["variant"] == 0) | (df["source"] == "user")]
    counts = orig.groupby("label").agg(events=("wave", "size"), recordings=("wave", "nunique"))
    ok = counts[(counts["events"] >= MIN_CLASS_EVENTS) & (counts["recordings"] >= MIN_CLASS_RECORDINGS)]
    return [c for c in CLASSES if c in ok.index]


# -- training -----------------------------------------------------------------------


def _new_model():
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                          class_weight="balanced", random_state=0)


# Your own flock's labelled clips (Teach mode) count this many times a dataset event:
# they come from the birds, microphone and place the app will actually be used in.
USER_WEIGHT = 5.0


def user_training_rows(root: Path | None = None) -> pd.DataFrame:
    """Feature rows for clips labelled in Teach mode. Grouped by recording session
    ("wave" = user:<session>) so cross-validation holds out whole sessions."""
    from .teach import TEACH_DIR, labelled_clips

    rows = []
    for path, label in labelled_clips(root or TEACH_DIR):
        audio, sr = sf.read(path, dtype="float32", always_2d=True)
        rows.append({"wave": f"user:{path.parent.parent.name}", "source": "user", "variant": 0,
                     "start": 0.0, "end": round(len(audio) / sr, 3), "label": label,
                     **dict(zip(feature_names(), event_features(audio.mean(axis=1), sr)))})
    return pd.DataFrame(rows, columns=META_COLUMNS + feature_names())


def _weights(df: pd.DataFrame) -> np.ndarray:
    return np.where(df["source"].to_numpy() == "user", USER_WEIGHT, 1.0)


def fold_of(groups: np.ndarray, folds: int) -> np.ndarray:
    """Fold per row. Each chick recording is its own fold (leave-one-recording-out);
    every other recording / file / Teach session goes to a fold by a stable hash."""
    chick = sorted({g for g in groups if str(g).startswith("chick:")})
    folds = max(folds, len(chick))
    fixed = {g: i for i, g in enumerate(chick)}
    return np.array([fixed.get(g, zlib.crc32(str(g).encode()) % folds) for g in groups])


def cross_validate(df: pd.DataFrame, folds: int = 4) -> dict:
    """Grouped CV: whole recordings are held out (with their augmented copies), so
    events from one recording never appear in both train and test."""
    from sklearn.metrics import classification_report, confusion_matrix

    X, y = df[feature_names()].to_numpy(), df["label"].to_numpy()
    w = _weights(df)
    fold = fold_of(df["wave"].to_numpy(), folds)
    pred = np.empty_like(y)
    for k in np.unique(fold):
        test = fold == k
        pred[test] = _new_model().fit(X[~test], y[~test], sample_weight=w[~test]).predict(X[test])
    labels = [c for c in CLASSES if c in set(y)]

    def report(mask):
        return classification_report(y[mask], pred[mask], labels=labels, digits=3, zero_division=0)

    src = df["source"].to_numpy()
    orig = (df["variant"] == 0).to_numpy()
    data = src != "user"
    text = ("All events:\n" + report(np.ones(len(y), bool))
            + "\nOriginal audio (no added noise/echo):\n" + report(orig & data)
            + "\nNoisy / echoey copies:\n" + report(~orig & data))
    if (src == "chick").any():
        text += "\nChick recordings only, original audio:\n" + report(orig & (src == "chick"))
    user = src == "user"
    if user.any():
        n_sessions = df.loc[user, "wave"].nunique()
        text += f"\nYour flock ({user.sum()} labelled clips, {n_sessions} session(s), held out by session):\n"
        text += report(user)
        if n_sessions < 2:
            text += ("(With one session, these clips were only ever tested by a model that hadn't seen\n"
                     " any of your labels. Record a second session to measure how much they help.)\n")
    return {
        "report": classification_report(y, pred, labels=labels, output_dict=True, zero_division=0),
        "original_report": classification_report(y[orig & data], pred[orig & data], labels=labels,
                                                 output_dict=True, zero_division=0),
        "user_report": (classification_report(y[user], pred[user], labels=labels, output_dict=True,
                                               zero_division=0) if user.any() else None),
        "report_text": text,
        "confusion": {"labels": labels, "matrix": confusion_matrix(y, pred, labels=labels).tolist()},
    }


def load_training_set(rebuild: bool = False, progress: bool = True) -> pd.DataFrame:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = None
    if TRAINING_SET_PATH.exists() and not rebuild:
        df = pd.read_csv(TRAINING_SET_PATH)
        if list(df.columns) != META_COLUMNS + feature_names():
            df = None  # features changed since the cache was made
    if df is None:
        df = build_training_set(progress=progress)
        df.to_csv(TRAINING_SET_PATH, index=False)
    return df


def train(rebuild_data: bool = False, progress: bool = True) -> dict:
    """Build (or reuse) the training set, cross-validate, fit on all data, save."""
    import joblib

    df = load_training_set(rebuild_data, progress)
    user = user_training_rows()
    if not user.empty:
        df = pd.concat([df, user], ignore_index=True)
    classes = usable_classes(df)
    dropped = sorted(set(df["label"]) - set(classes))
    df = df[df["label"].isin(classes)].reset_index(drop=True)
    if len(classes) < 2:
        raise RuntimeError(f"Not enough training data: usable classes {classes}")
    cv = cross_validate(df)
    model = _new_model().fit(df[feature_names()].to_numpy(), df["label"].to_numpy(), sample_weight=_weights(df))
    sources = sorted(set(df["source"]))
    meta = {
        "feature_version": FEATURE_VERSION,
        "feature_names": feature_names(),
        "classes": list(model.classes_),
        "dropped_classes": dropped,
        "class_counts": df["label"].value_counts().to_dict(),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "training_data": ", ".join(sources) + (f" + {len(user)} Teach-mode clips" if not user.empty else ""),
        "recordings": {s: int(df.loc[df["source"] == s, "wave"].nunique()) for s in sources},
        "user_clips": int(len(user)),
        "cv_macro_f1": cv["report"]["macro avg"]["f1-score"],
    }
    joblib.dump({"model": model, "meta": meta}, MODEL_PATH)
    MODEL_INFO_PATH.write_text(json.dumps({**meta, "cv": cv["report"], "cv_original": cv["original_report"],
                                           "confusion": cv["confusion"]}, indent=2))
    return {"meta": meta, "cv": cv, "n_events": len(df)}


# -- inference ----------------------------------------------------------------------


class Classifier:
    def __init__(self, path: Path = MODEL_PATH):
        import joblib

        if not path.exists():
            raise FileNotFoundError(f"No trained model at {path}. Run `chicken-talk train` first.")
        bundle = joblib.load(path)  # only load model files this project created (pickle format)
        meta = bundle["meta"]
        if meta["feature_version"] != FEATURE_VERSION:
            raise RuntimeError("Model was trained with older features. Run `chicken-talk train --rebuild`.")
        self.model, self.meta = bundle["model"], meta
        self.classes: list[str] = [str(c) for c in self.model.classes_]

    def predict(self, audio: np.ndarray, sr: int) -> Prediction:
        proba = self.model.predict_proba(event_features(audio, sr)[None, :])[0]
        probs = {str(c): float(p) for c, p in zip(self.model.classes_, proba)}
        best = max(probs, key=probs.get)
        return Prediction(best, probs[best], probs)
