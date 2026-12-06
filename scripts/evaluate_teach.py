"""How much do Teach-mode labels help on a chick the model has never heard?

There is no second labelled chicken dataset, so each of the four chick recordings
(Zenodo 6655837) takes a turn as "your flock":

1. Baseline: classify._new_model() is fit in memory on
   data/models/training_events.csv without that recording (all other chicks,
   the adult clips, negatives, and their noisy/echoey copies). Nothing under
   data/models is loaded as a model or written.
2. The held-out recording is split in time: events from its first half are the
   Teach pool, events from its second half are the test set (original audio
   only, as the microphone heard them).
3. Teach curve: k labelled pool events are added with weight USER_WEIGHT, the
   model is refit and tested on the second half. Like teach.record(), the pool
   excludes events the baseline calls "other" with confidence >=
   DISCARD_OTHER_ABOVE (Teach mode doesn't save those). Events are picked at
   random (3 seeds), or least confident first, as in teach.review_queue("uncertain").

Run `chicken-talk train` first (it builds training_events.csv).

Usage:
    .venv/bin/python -I scripts/evaluate_teach.py [--workers 8] [--ks 0,10,25,50,100]

Prints a table and writes the per-run results to /tmp/chicken_teach/results.csv.
"""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chicken_talk.classify import (  # noqa: E402
    TRAINING_SET_PATH,
    USER_WEIGHT,
    _new_model,
    usable_classes,
)
from chicken_talk.features import feature_names  # noqa: E402
from chicken_talk.teach import DISCARD_OTHER_ABOVE  # noqa: E402

OUT_DIR = Path("/tmp/chicken_teach")
SEEDS = (0, 1, 2)
_DF: pd.DataFrame | None = None  # set in each worker by _init


def _init(path: str) -> None:
    global _DF
    _DF = pd.read_csv(path)


def split(df: pd.DataFrame, wave: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(training rows without `wave`, Teach pool = its first half, test = its second half)."""
    rec = df[(df["wave"] == wave) & (df["variant"] == 0)]
    mid = (rec["start"].min() + rec["end"].max()) / 2
    return df[df["wave"] != wave], rec[rec["end"] <= mid], rec[rec["start"] >= mid]


def scores(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> dict:
    from sklearn.metrics import f1_score, recall_score

    out = {"macro_f1": f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0),
           "accuracy": float((y_true == y_pred).mean())}
    rec = recall_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
    out.update({f"recall_{c}": r for c, r in zip(classes, rec)})
    return out


def run(job: tuple) -> dict:
    wave, k, order, seed = job
    df = _DF
    names = feature_names()
    train, pool, test = split(df, wave)
    classes = usable_classes(train)
    train = train[train["label"].isin(classes)]
    weights = np.ones(len(train))
    base = _new_model().fit(train[names].to_numpy(), train["label"].to_numpy())
    # What Teach mode would have saved: not confidently "other".
    proba = base.predict_proba(pool[names].to_numpy())
    pclass = list(base.classes_)
    conf = proba.max(axis=1)
    pred = np.array(pclass)[proba.argmax(axis=1)]
    kept = pool[~((pred == "other") & (conf >= DISCARD_OTHER_ABOVE))].copy()
    kept["conf"] = conf[~((pred == "other") & (conf >= DISCARD_OTHER_ABOVE))]
    kept = kept[kept["label"].isin(classes)]
    if k == 0:
        model = base
    else:
        if order == "uncertain":
            picked = kept.sort_values("conf").head(k)
        else:
            picked = kept.sample(n=min(k, len(kept)), random_state=seed)
        X = np.vstack([train[names].to_numpy(), picked[names].to_numpy()])
        y = np.concatenate([train["label"].to_numpy(), picked["label"].to_numpy()])
        w = np.concatenate([weights, np.full(len(picked), USER_WEIGHT)])
        model = _new_model().fit(X, y, sample_weight=w)
    y_pred = model.predict(test[names].to_numpy())
    return {"wave": wave.removeprefix("chick:").split("_")[0], "k": k, "order": order, "seed": seed,
            "pool": len(kept), "test": len(test), **scores(test["label"].to_numpy(), y_pred, classes)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--ks", default="0,10,25,50,100")
    args = ap.parse_args()
    if not TRAINING_SET_PATH.exists():
        raise SystemExit(f"No {TRAINING_SET_PATH}. Run `chicken-talk train` first.")
    df = pd.read_csv(TRAINING_SET_PATH, usecols=["wave"])
    waves = sorted(w for w in df["wave"].unique() if str(w).startswith("chick:"))
    ks = [int(k) for k in args.ks.split(",")]
    jobs = [(w, 0, "-", 0) for w in waves]
    jobs += [(w, k, "random", s) for w in waves for k in ks if k for s in SEEDS]
    jobs += [(w, k, "uncertain", 0) for w in waves for k in ks if k]
    print(f"{len(jobs)} model fits on {len(waves)} held-out chick recordings ...", flush=True)
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(str(TRAINING_SET_PATH),)) as ex:
        res = pd.DataFrame(list(ex.map(run, jobs)))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT_DIR / "results.csv", index=False)

    metric_cols = [c for c in res.columns if c in ("macro_f1", "accuracy") or c.startswith("recall_")]
    print("\nPer held-out chick (baseline = no Teach labels):")
    print(res[res["k"] == 0].set_index("wave")[["pool", "test"] + metric_cols].round(2).to_string())
    print("\nMean over the four chicks, by number of Teach labels (random = mean of 3 seeds):")
    base = res[res["k"] == 0].assign(order="baseline")
    curve = pd.concat([base, res[res["k"] > 0]])
    table = curve.groupby(["order", "k"])[metric_cols].mean().round(3)
    print(table.to_string())


if __name__ == "__main__":
    main()
