"""Out-of-distribution evaluation of the chicken call classifier.

Cross-validation in classify.py holds out whole recordings, but only within the
training augmentation range. This script measures what happens on data the
model has never seen, in conditions harsher than training:

  a. one chick recording held out (--holdout-chick, default: each in turn),
     original audio and degraded beyond the training augmentation range
     (gain -30 dB with SNR 0 / 5 / 10 dB per noise kind, and reverb RT60
     0.3 / 0.6 s), labelled from its annotations like the training data;
  b. data/negatives/test (held-out TTS voices = speech_*, macOS alert sounds =
     system_*, synthetic household / yard sounds from a separate seed =
     tonal_test_*), clean and noisy: every event should be "other".

The evaluation model is trained in memory on the cached training set
(data/models/training_events.csv, run `chicken-talk train` first) minus the
held-out recording, with classify._new_model() and the same class selection as
production. Nothing under data/models is written.

Usage:
    .venv/bin/python scripts/evaluate_ood.py [--holdout-chick 87SM] [--workers 8]
"""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import fftconvolve

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from chicken_talk.capture import detect_events  # noqa: E402
from chicken_talk.classify import (  # noqa: E402
    NEGATIVE_PAD_S, TRAINING_SET_PATH, TYPICAL_CALL_DBFS, _array_blocks, _new_model, colored_noise,
    label_chick_event, room_impulse_response, usable_classes,
)
from chicken_talk.config import CHICK_DIR, DATA_DIR  # noqa: E402
from chicken_talk.dataset import chick_annotations  # noqa: E402
from chicken_talk.features import event_features, feature_names  # noqa: E402

NEG_TEST_DIR = DATA_DIR / "negatives" / "test"
NOISE_KINDS = ("white", "pink", "brown", "hum")
# (name, gain_db, snr_db or None, noise kind or None, rt60_s or None). SNR is relative to
# TYPICAL_CALL_DBFS like classify.augment(). Training range: gain -25..0 dB, SNR 0..35 dB.
CONDITIONS = [("original", 0.0, None, None, None)]
CONDITIONS += [(f"gain-30 snr{snr} {k}", -30.0, float(snr), k, None) for snr in (0, 5, 10) for k in NOISE_KINDS]
CONDITIONS += [("reverb 0.3s", 0.0, None, None, 0.3), ("reverb 0.6s snr10 pink", 0.0, 10.0, "pink", 0.6)]
NEG_CONDITIONS = [CONDITIONS[0], ("snr10 pink", 0.0, 10.0, "pink", None), ("reverb 0.6s", 0.0, None, None, 0.6)]


def degrade(x: np.ndarray, sr: int, cond: tuple, rng: np.random.Generator) -> np.ndarray:
    _, gain_db, snr_db, kind, rt60 = cond
    if rt60:
        wet = fftconvolve(x, room_impulse_response(sr, rt60, rng))[: len(x)]
        x = wet * (np.abs(x).max() / (np.abs(wet).max() + 1e-12))
    x = x * 10 ** (gain_db / 20)
    if snr_db is not None:
        x = x + colored_noise(len(x), sr, kind, rng) * 10 ** ((TYPICAL_CALL_DBFS + gain_db - snr_db) / 20)
    peak = np.abs(x).max()
    return (x / peak * 0.99 if peak > 0.99 else x).astype("float32")


def _events(args) -> list[dict]:
    path, ann, conditions, pad = args
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if pad:
        z = np.zeros(int(NEGATIVE_PAD_S * sr), dtype="float32")
        audio = np.concatenate([z, audio, z]) + colored_noise(len(audio) + 2 * len(z), sr, "white",
                                                               np.random.default_rng(0)) * 1e-4
    rows = []
    for ci, cond in enumerate(conditions):
        x = degrade(audio, sr, cond, np.random.default_rng(ci))
        for ev in detect_events(_array_blocks(x), sr):
            off = NEGATIVE_PAD_S if pad else 0.0
            label = "other" if ann is None else label_chick_event(ev.start - off, ev.end - off, ann)
            if label is None:
                continue
            rows.append({"file": path.name, "condition": cond[0], "label": label,
                         **dict(zip(feature_names(), event_features(ev.audio, sr)))})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--holdout-chick", help="prefix of the chick recording to hold out (default: each in turn)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    if not TRAINING_SET_PATH.exists():
        print("No cached training set. Run `chicken-talk train` first.")
        return 1
    train_df = pd.read_csv(TRAINING_SET_PATH)
    ann = chick_annotations()
    waves = sorted(ann["wave"].unique())
    if args.holdout_chick:
        waves = [w for w in waves if w.startswith(args.holdout_chick)]
    negatives = sorted(NEG_TEST_DIR.glob("*.wav")) if NEG_TEST_DIR.exists() else []

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        chick_rows = list(pool.map(_events, [(CHICK_DIR / w, ann[ann.wave == w], CONDITIONS, False) for w in waves]))
        neg_rows = [r for rows in pool.map(_events, [(p, None, NEG_CONDITIONS, True) for p in negatives],
                                           chunksize=4) for r in rows]
    neg = pd.DataFrame(neg_rows)

    for w, rows in zip(waves, chick_rows):
        df = train_df[train_df["wave"] != f"chick:{w}"]
        classes = usable_classes(df)
        df = df[df["label"].isin(classes)]
        model = _new_model().fit(df[feature_names()].to_numpy(), df["label"].to_numpy())
        ev = pd.DataFrame(rows)
        ev = ev[ev["label"].isin(classes)]
        ev["pred"] = model.predict(ev[feature_names()].to_numpy())
        print(f"\n=== Held-out chick recording {w} (model classes: {', '.join(classes)}) ===")
        print(f"{'condition':26s} {'n':>5s} {'acc':>5s} " + " ".join(f"r:{c[:12]:>12s}" for c in classes))
        for cond in CONDITIONS:
            d = ev[ev.condition == cond[0]]
            recalls = [((d.pred == c) & (d.label == c)).sum() / max((d.label == c).sum(), 1) for c in classes]
            print(f"{cond[0]:26s} {len(d):5d} {100 * (d.pred == d.label).mean():5.1f} "
                  + " ".join(f"{100 * r:14.1f}" for r in recalls))
        if len(neg):
            neg["pred"] = model.predict(neg[feature_names()].to_numpy())
            print("Unseen non-chicken sounds (negatives/test), fraction predicted as each class (%):")
            neg["group"] = neg["file"].str.split("_").str[0]
            for (g, c), d in neg.groupby(["group", "condition"]):
                fr = d.pred.value_counts(normalize=True)
                print(f"  {g:8s} {c:14s} n={len(d):4d}  " + "  ".join(f"{k} {100 * v:.0f}" for k, v in fr.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
