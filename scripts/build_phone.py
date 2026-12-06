"""Build the assets and test vectors for the iPhone web app (phone/), see docs/phone_app.md.

    python scripts/build_phone.py                # train the phone model, export everything
    python scripts/build_phone.py --no-train     # reuse data/models/phone_model.joblib
    python scripts/build_phone.py --rebuild-data # recompute the phone training set first

Writes:
    phone/assets/params.json, model.json, phrases.json, clips.json, clips/*.m4a, ATTRIBUTION.txt
    phone_tests/vectors.json   (Python reference outputs for the JavaScript port)

Licences: the phone app is published (GitHub Pages), so only clips whose source
recording is CC0, plain CC BY (no SA/NC/ND) or public domain are bundled
(`publishable`). Everything else (e.g. the CC BY-SA Wikimedia crows) stays desktop-only.
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from chicken_talk import calltype, capture, features, interpret  # noqa: E402
from chicken_talk.classify import (META_COLUMNS, MODELS_DIR, _new_model, build_training_set,  # noqa: E402
                                   fold_of, usable_classes)
from chicken_talk.config import CHICK_DIR, CLIPS_DIR  # noqa: E402
from chicken_talk.portable import (PHONE_FEATURE_VERSION, PHONE_HOP, PHONE_NFFT, PHONE_NMELS,  # noqa: E402
                                  mel_matrix, phone_feature_names, phone_features)

PHONE_DIR = ROOT / "phone"
ASSETS = PHONE_DIR / "assets"
TESTS_DIR = ROOT / "phone_tests"
TRAIN_SET = MODELS_DIR / "phone_training_events.csv"
MODEL_PATH = MODELS_DIR / "phone_model.joblib"
RATES = (44100, 48000)
SR = 44100
CHICK_CATEGORIES = ("chick_distress", "chick_pleasure")
CLIPS_PER_CHICK_CATEGORY = 24
CLIPS_PER_ADULT_CATEGORY = 12
MAX_ADULT_CLIP_S = 6.0


def publishable(license_text: str) -> bool:
    """CC0, public domain, or plain CC BY (no ShareAlike / NonCommercial / NoDerivatives)."""
    t = str(license_text).upper().replace("_", " ").replace("-", " ")
    if re.search(r"\b(SA|NC|ND)\b", t):
        return False
    if t.strip() in ("ATTRIBUTION", "CREATIVE COMMONS 0"):  # Freesound licence names
        return True
    return "CC0" in t or "PUBLIC DOMAIN" in t or "PUBLICDOMAIN" in t or bool(re.search(r"\bCC ?BY\b", t))


# -- model ------------------------------------------------------------------------------


def load_phone_training_set(rebuild: bool = False) -> pd.DataFrame:
    names = phone_feature_names()
    if TRAIN_SET.exists() and not rebuild:
        df = pd.read_csv(TRAIN_SET)
        if list(df.columns) == META_COLUMNS + names:
            return df
        print("Phone training set is stale (features changed); rebuilding.")
    print("Building the phone training set (detector events + phone features)...")
    df = build_training_set(feature_set="phone")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(TRAIN_SET, index=False)
    return df


def train_model(rebuild_data: bool = False) -> object:
    import joblib
    from sklearn.metrics import classification_report

    df = load_phone_training_set(rebuild_data)
    classes = usable_classes(df)
    dropped = sorted(set(df["label"]) - set(classes))
    df = df[df["label"].isin(classes)].reset_index(drop=True)
    names = phone_feature_names()
    X, y = df[names].to_numpy(), df["label"].to_numpy()
    fold = fold_of(df["wave"].to_numpy(), 4)
    pred = np.empty_like(y)
    for k in np.unique(fold):
        test = fold == k
        pred[test] = _new_model().fit(X[~test], y[~test]).predict(X[test])
    orig = (df["variant"] == 0).to_numpy()
    print(f"Phone model classes: {classes}" + (f" (dropped, too little data: {dropped})" if dropped else ""))
    print("Grouped CV (held-out recordings), original audio:")
    print(classification_report(y[orig], pred[orig], digits=3, zero_division=0))
    model = _new_model().fit(X, y)
    joblib.dump({"model": model, "feature_version": PHONE_FEATURE_VERSION, "feature_names": names}, MODEL_PATH)
    return model


def export_model(model) -> dict:
    trees = []
    for it in model._predictors:
        triple = []
        for pred in it:
            n = pred.nodes
            triple.append({"f": n["feature_idx"].astype(int).tolist(),
                           "t": [float(v) for v in n["num_threshold"]],
                           "l": n["left"].astype(int).tolist(), "r": n["right"].astype(int).tolist(),
                           "leaf": n["is_leaf"].astype(int).tolist(), "v": [float(v) for v in n["value"]]})
        trees.append(triple)
    return {"classes": [str(c) for c in model.classes_],
            "baseline": [float(v) for v in np.asarray(model._baseline_prediction).ravel()],
            "n_features": len(phone_feature_names()), "feature_names": phone_feature_names(),
            "feature_version": PHONE_FEATURE_VERSION, "trees": trees}


def js_predict(mj: dict, x: np.ndarray) -> np.ndarray:
    """Re-implementation of the JS predictor, to check the export against sklearn."""
    raw = np.array(mj["baseline"], dtype=float)
    for triple in mj["trees"]:
        for k, t in enumerate(triple):
            i = 0
            while not t["leaf"][i]:
                i = t["l"][i] if x[t["f"][i]] <= t["t"][i] else t["r"][i]
            raw[k] += t["v"][i]
    if len(raw) == 1:  # two classes: sklearn keeps one log-odds score
        p = 1 / (1 + np.exp(-raw[0]))
        return np.array([1 - p, p])
    e = np.exp(raw - raw.max())
    return e / e.sum()


# -- params -----------------------------------------------------------------------------


def rate_params(sr: int) -> dict:
    from scipy.signal import butter, sosfilt_zi

    hop = int(round(capture.FRAME_S * sr))
    freqs = np.fft.rfftfreq(capture.N_FFT, 1 / sr)
    high = min(capture.BAND_HIGH_HZ, 0.45 * sr)
    edges = np.linspace(capture.BAND_LOW_HZ, high, capture.N_BANDS + 1)
    bands = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        idx = np.nonzero((freqs >= lo) & (freqs < hi))[0]
        bands.append([int(idx[0]), int(idx[-1]) + 1])
    sos = butter(4, [capture.BAND_LOW_HZ, high], btype="bandpass", fs=sr, output="sos")
    ntaps = 2 * len(sos) + 1 - min((sos[:, 2] == 0).sum(), (sos[:, 5] == 0).sum())
    return {"hop": hop, "detector_bands": bands, "mel": mel_matrix(sr).tolist(),
            "bandpass": {"sos": sos.tolist(), "zi": sosfilt_zi(sos).tolist(), "padlen": int(3 * ntaps)}}


def export_params() -> dict:
    from chicken_talk import conversation, synthesize

    c = calltype
    return {
        "version": 2,
        "rates": {str(sr): rate_params(sr) for sr in RATES},
        "detector": {"frame_s": capture.FRAME_S, "warmup_s": capture.WARMUP_S, "on_margin_db": capture.ON_MARGIN_DB,
                     "off_margin_db": capture.OFF_MARGIN_DB, "n_fft": capture.N_FFT,
                     "smooth_frames": capture.SMOOTH_FRAMES, "floor_tau_s": capture.FLOOR_TAU_S,
                     "floor_relearn_percentile": capture.FLOOR_RELEARN_PERCENTILE,
                     "merge_gap_s": capture.MERGE_GAP_S, "min_event_s": capture.MIN_EVENT_S,
                     "max_event_s": capture.MAX_EVENT_S, "pad_s": capture.PAD_S},
        "features": {"n_fft": PHONE_NFFT, "hop": PHONE_HOP, "n_mels": PHONE_NMELS, "eps": 1e-10,
                     "band_low_hz": capture.BAND_LOW_HZ, "band_high_hz": capture.BAND_HIGH_HZ,
                     "feature_version": PHONE_FEATURE_VERSION},
        "notes": {"n_fft": features.NOTE_NFFT, "hop": features.NOTE_HOP, "low_hz": features.NOTE_LOW_HZ,
                  "drop_db": features.NOTE_DROP_DB, "min_frames": features.NOTE_MIN_FRAMES,
                  "slope_limit": features.NOTE_SLOPE_LIMIT},
        "repetition": {"env_hop": features.ENV_HOP, "fmin": 2.0, "fmax": 50.0},
        "calltype": {"drop_db": c.DROP_DB, "smooth_ms": c.SMOOTH_MS, "min_note_ms": c.MIN_NOTE_MS,
                     "bridge_ms": c.BRIDGE_MS, "min_contrast_db": c.MIN_CONTRAST_DB,
                     "shaped_labels": list(c.SHAPED_LABELS),
                     "food_rate": list(c.FOOD_RATE), "food_max_s": c.FOOD_MAX_S, "food_min_notes": c.FOOD_MIN_NOTES,
                     "trill_min_rate": c.TRILL_MIN_RATE, "trill_envelope_rate": list(c.TRILL_ENVELOPE_RATE),
                     "gakel_min_s": c.GAKEL_MIN_S, "gakel_max_rate": c.GAKEL_MAX_RATE,
                     "gakel_min_note_ms": c.GAKEL_MIN_NOTE_MS, "aerial_note_s": list(c.AERIAL_NOTE_S),
                     "ground_rate": list(c.GROUND_RATE), "ground_min_notes": c.GROUND_MIN_NOTES,
                     "noisiness_n_fft": 1024, "noisiness_hop": 512, "noisiness_loud_db": 15.0},
        "interpret": {"min_confidence": interpret.MIN_CONFIDENCE, "label_to_phrase": interpret.LABEL_TO_PHRASE,
                      "kind_to_phrase": interpret.KIND_TO_PHRASE,
                      "tentative_phrases": sorted(interpret.TENTATIVE_PHRASES), "kind_notes": interpret.KIND_NOTES,
                      "answer_window_s": interpret.ANSWER_WINDOW_S,
                      "distress_window_s": interpret.DISTRESS_WINDOW_S,
                      "distress_min_events": interpret.DISTRESS_MIN_EVENTS,
                      "distress_notice_every_s": interpret.DISTRESS_NOTICE_EVERY_S, "welfare": interpret.WELFARE},
        "conversation": {"open_after_s": conversation.OPEN_AFTER_S,
                         "min_gap_s": 60.0 / synthesize.MAX_PLAYS_PER_MINUTE,
                         "defaults": conversation.ConversationSettings().to_dict(),
                         "answers": {k: list(v) for k, v in conversation.ANSWERS.items()},
                         "never_answer": list(conversation.NEVER_ANSWER),
                         "chicken_labels": list(conversation.CHICKEN_LABELS),
                         "crow_replies": list(conversation.CROW_REPLIES),
                         "cackle_replies": list(conversation.CACKLE_REPLIES),
                         "chick_pleasure_replies": list(conversation.CHICK_PLEASURE_REPLIES),
                         "openers": list(conversation.OPENERS)},
        "playback": {"max_plays_per_minute": synthesize.MAX_PLAYS_PER_MINUTE, "max_volume": synthesize.MAX_VOLUME,
                     "default_volume": synthesize.DEFAULT_VOLUME, "echo_tail_s": 0.7},
    }


# -- clips ------------------------------------------------------------------------------


def _bout_dict(b, gaps) -> dict:
    return {"single": b.single, "default_s": b.default_s, "max_s": b.max_s,
            "default_gap_s": b.default_gap_s, "highpass_hz": b.highpass_hz, "gaps": gaps}


def export_clips() -> tuple[dict, pd.DataFrame]:
    """Bundle a few clean, publishable clips per category. Returns (clips.json, bundled index rows)."""
    from chicken_talk.soundbank import load_index
    from chicken_talk.synthesize import (BOUTS, DEFAULT_BOUT, LEAD_SILENCE_S, MIN_PLAYABLE_CLIPS,
                                        OUTPUT_PEAK_DBFS, ROOM_TONE_DBFS, TARGET_RMS_DBFS, Synthesizer)

    full = load_index()
    synth = Synthesizer(index=full, clips_dir=CLIPS_DIR, seed=0)
    clean = synth.index
    ok = clean["license"].map(publishable)
    excluded = clean.loc[~ok].groupby(["category", "license"]).size()
    if len(excluded):
        print("Not bundled (licence not CC0 / CC BY / public domain):")
        print(excluded.to_string())
    clean = clean[ok]

    picks = []
    for cat, g in clean.groupby("category"):
        if cat in CHICK_CATEGORIES:
            g = g.nlargest(80, "snr_db")
            g = g.sample(min(CLIPS_PER_CHICK_CATEGORY, len(g)), random_state=0)
        else:
            g = g[g["duration"] <= MAX_ADULT_CLIP_S].sort_values("snr_db", ascending=False, na_position="last")
            g = g.head(CLIPS_PER_ADULT_CATEGORY)
        picks.extend(g.itertuples())

    rng = np.random.default_rng(0)
    out_dir = ASSETS / "clips"
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    clips, counters = [], {}
    with tempfile.TemporaryDirectory() as tmp:
        for r in picks:
            audio = synth._load_clip(r)  # loudness-normalised to TARGET_RMS_DBFS
            peak = np.abs(audio).max()
            if peak > 0.99:
                audio = audio * (0.99 / peak)
            n = counters.get(r.category, 0)
            counters[r.category] = n + 1
            cid = f"{r.category}_{n:02d}"
            wav = Path(tmp) / f"{cid}.wav"
            sf.write(wav, audio, SR, subtype="PCM_16")
            subprocess.run(["afconvert", "-f", "m4af", "-d", "aac", "-b", "64000", str(wav),
                            str(out_dir / f"{cid}.m4a")], check=True, capture_output=True)
            clips.append({"id": cid, "file": f"clips/{cid}.m4a", "category": str(r.category),
                          "duration": round(len(audio) / SR, 3), "license": str(r.license),
                          "source_file": str(r.source_file)})

    bouts = {}
    for cat in sorted(set(BOUTS) | set(counters)):
        real = synth.gaps.get(cat)
        gaps = [] if real is None else [round(float(x), 4) for x in rng.choice(real, 150)]
        bouts[cat] = _bout_dict(BOUTS.get(cat, DEFAULT_BOUT), gaps)
    cfg = {"sample_rate": SR, "target_rms_dbfs": TARGET_RMS_DBFS, "room_tone_dbfs": ROOM_TONE_DBFS,
           "output_peak_dbfs": OUTPUT_PEAK_DBFS, "lead_silence_s": LEAD_SILENCE_S,
           "min_playable_clips": MIN_PLAYABLE_CLIPS, "default_bout": _bout_dict(DEFAULT_BOUT, []),
           "bouts": bouts, "clips": clips}
    return cfg, pd.DataFrame([r._asdict() for r in picks])


ZENODO_CREDIT = """Chick calls: "Chick Call Dataset", Zenodo record 6655837
(https://zenodo.org/records/6655837, doi:10.5281/zenodo.6655837).
License: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
"""


def attribution(bundled: pd.DataFrame) -> str:
    lines = ["Chicken Talk bundles short clips cut from the recordings below. The clips were cut,",
             "loudness-normalised and compressed for this app.", ""]
    if (bundled["source"] == "zenodo_chickcall").any():
        lines.append(ZENODO_CREDIT)
    other = bundled[bundled["source"] != "zenodo_chickcall"]
    if len(other):
        lines.append("Adult chicken recordings:")
        cols = ["source", "source_file", "author", "license", "url"]
        for r in other[cols].fillna("").drop_duplicates().sort_values(cols[:2]).itertuples():
            lines.append(f"- {r.source_file} by {r.author or 'unknown author'} ({r.source}), {r.license}: {r.url}")
    return "\n".join(lines).rstrip() + "\n"


# -- test vectors -----------------------------------------------------------------------


def b64(x: np.ndarray) -> str:
    return base64.b64encode(np.asarray(x, dtype="<f4").tobytes()).decode()


def _shape_dict(s) -> dict:
    return {k: (v if v is None or isinstance(v, str) else float(v)) for k, v in vars(s).items()}


def _pulse_train(rate: float, seconds: float, freq: float, pulse_s: float, amp: float = 0.1) -> np.ndarray:
    n = int(seconds * SR)
    x = np.zeros(n, np.float32)
    m = int(pulse_s * SR)
    t = np.arange(m) / SR
    p = (amp * np.sin(2 * np.pi * freq * t) * np.hanning(m)).astype(np.float32)
    k = 0
    while (s := int(k * SR / rate)) + m <= n:
        x[s:s + m] += p
        k += 1
    return x


def test_vectors(model, mj: dict) -> dict:
    from scipy.signal import sosfiltfilt

    from chicken_talk.features import note_features, repetition_rate

    rng = np.random.default_rng(42)
    ix = pd.read_csv(CLIPS_DIR / "index.csv")

    def clip(category: str, k: int = 2):
        g = ix[ix["category"] == category].sort_values("snr_db", ascending=False, na_position="last")
        if g.empty:
            return None
        a, _ = sf.read(CLIPS_DIR / g["clip_path"].iloc[min(k, len(g) - 1)], dtype="float32", always_2d=True)
        return np.ascontiguousarray(a.mean(axis=1), dtype=np.float32)

    t = np.arange(int(0.3 * SR)) / SR
    snippets = {
        "food_call_8hz": _pulse_train(8.0, 1.0, 900.0, 0.04),
        "trill_25hz": _pulse_train(25.0, 1.0, 700.0, 0.02),
        "ground_alarm_6hz": _pulse_train(6.0, 1.5, 1500.0, 0.06, 0.2),
        "rising_peep": (0.05 * np.sin(2 * np.pi * (3000 + 1500 * t) * t) * np.hanning(len(t))).astype(np.float32),
        "noise": rng.normal(0, 0.01, SR // 2).astype(np.float32),
        "tiny": rng.normal(0, 0.01, 300).astype(np.float32),
    }
    for cat in ("chick_distress", "chick_pleasure", "crow", "cackle", "cluck"):
        a = clip(cat)
        if a is not None:
            snippets[cat] = a[: 3 * SR]

    out = {"sample_rate": SR, "items": []}
    sos = np.array(rate_params(SR)["bandpass"]["sos"])
    for name, x in snippets.items():
        f = phone_features(x, SR)
        item = {"name": name, "audio": b64(x), "n": len(x), "features": f.tolist(),
                "note_features": [float(v) for v in note_features(x.astype(np.float64), SR)],
                "repetition_rate": float(repetition_rate(x, SR)),
                "noisiness": float(calltype.noisiness(x, SR)),
                "note_spans": [[int(s), int(e)] for s, e in calltype.note_spans(x, SR)],
                "proba_sklearn": model.predict_proba(f[None, :])[0].tolist(),
                "proba_export": js_predict(mj, f).tolist(),
                "call_shape_cluck": _shape_dict(calltype.call_shape(x, SR, "cluck")),
                "call_shape_alarm": _shape_dict(calltype.call_shape(x, SR, "alarm"))}
        if len(x) > 27:
            y = sosfiltfilt(sos, x.astype(np.float64))
            item["filtfilt_head"] = y[:50].tolist()
            item["filtfilt_tail"] = y[-50:].tolist()
            item["filtfilt_mean_abs"] = float(np.abs(y).mean())
        out["items"].append(item)
        assert np.allclose(item["proba_sklearn"], item["proba_export"], atol=1e-9), name

    # Detector on 12 s of a real chick recording (stereo -> mono as live.py / soundbank do).
    wav = sorted(CHICK_DIR.glob("*.wav"))[0]
    a, _ = sf.read(wav, dtype="float32", frames=12 * SR, always_2d=True)
    a = np.ascontiguousarray(a.mean(axis=1), dtype=np.float32)
    out["detector"] = _detector_vector(a, peak=True)
    # Detector: louder room (floor re-learning).
    n = 20 * SR
    x = rng.normal(0, 0.0003, n).astype(np.float32)
    x[5 * SR:] *= 10
    tt = np.arange(int(0.3 * SR)) / SR
    call = (0.05 * np.sin(2 * np.pi * (3000 + 3000 * tt) * tt) * np.hanning(len(tt))).astype(np.float32)
    for c in (2.0, 12.0, 16.0):
        x[int(c * SR):int(c * SR) + len(call)] += call
    out["detector_louder_room"] = _detector_vector(x, peak=False)
    out["interpret"] = interpret_cases()
    return out


def _detector_vector(audio: np.ndarray, peak: bool) -> dict:
    det = capture.EventDetector(SR)
    evs = []
    for i in range(0, len(audio), 4096):
        evs += det.process(audio[i:i + 4096])
    evs += det.flush()
    events = []
    for e in evs:
        d = {"start": e.start, "end": e.end, "n_samples": len(e.audio)}
        if peak:
            d["peak_db_above_floor"] = e.peak_db_above_floor
        events.append(d)
    return {"audio": b64(audio), "n": len(audio), "block": 4096, "events": events}


def interpret_cases() -> dict:
    """Reference captions for interpret.js (pure logic): one Context, the app clucks at
    said_at, then every case is interpreted in order."""
    from chicken_talk.calltype import CallShape
    from chicken_talk.classify import Prediction
    from chicken_talk.vocabulary import load_phrases

    phrases = load_phrases()
    said = ["cluck", 40.0, 1.0]
    ctx = interpret.Context()
    ctx.said(*said)
    seq = [("cluck", 0.9, None, 1.0), ("cluck", 0.9, "food_call", 3.0), ("cluck", 0.9, "gakel", 5.0),
           ("cluck", 0.9, "contentment_trill", 6.0), ("alarm", 0.95, "aerial_alarm", 7.0),
           ("alarm", 0.95, "alarm", 9.0), ("alarm", 0.95, None, 9.5), ("crow", 0.8, None, 11.0),
           ("cackle", 0.7, None, 13.0), ("other", 0.99, None, 15.0), ("crow", 0.4, None, 17.0),
           ("chick_pleasure", 0.85, None, 18.0)]
    seq += [("chick_distress", 0.9, None, 20.0 + 2 * i) for i in range(10)]
    seq += [("cluck", 0.9, "cluck", 43.0), ("cluck", 0.9, "cluck", 49.0), ("crow", 0.9, None, 44.0)]
    cases = []
    for label, conf, kind, start in seq:
        others = {c: round((1 - conf) / 2, 6) for c in ("other", "cluck", "crow") if c != label}
        probs = {label: conf, **others}
        pred = Prediction(label, conf, probs)
        shape = CallShape(kind, 4, 40.0, 60.0, 80.0, 8.0, 0.0, 1.0, 0.2) if kind else None
        r = interpret.interpret(pred, phrases, shape, context=ctx, start=start)
        cases.append({"pred": {"label": label, "confidence": conf, "probabilities": probs},
                      "kind": kind, "start": start, "text": r.text,
                      "phrase_id": r.phrase.id if r.phrase else None,
                      "tentative": r.tentative, "note": r.note, "welfare": r.welfare})
    return {"said": said, "cases": cases}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-train", action="store_true")
    ap.add_argument("--rebuild-data", action="store_true")
    args = ap.parse_args()
    import joblib

    ASSETS.mkdir(parents=True, exist_ok=True)
    TESTS_DIR.mkdir(exist_ok=True)
    model = joblib.load(MODEL_PATH)["model"] if args.no_train else train_model(args.rebuild_data)
    mj = export_model(model)
    (ASSETS / "model.json").write_text(json.dumps(mj, separators=(",", ":")))
    (ASSETS / "params.json").write_text(json.dumps(export_params(), separators=(",", ":")))
    shutil.copy(ROOT / "chicken_talk" / "phrases.json", ASSETS / "phrases.json")
    clips_cfg, bundled = export_clips()
    (ASSETS / "clips.json").write_text(json.dumps(clips_cfg, indent=1))
    (ASSETS / "ATTRIBUTION.txt").write_text(attribution(bundled))
    (TESTS_DIR / "vectors.json").write_text(json.dumps(test_vectors(model, mj)))
    for p in sorted(ASSETS.rglob("*")):
        if p.is_file() and p.parent.name != "clips":
            print(f"{p.relative_to(ROOT)}: {p.stat().st_size / 1e3:.0f} kB")
    clips = list((ASSETS / "clips").glob("*.m4a"))
    print(f"phone/assets/clips: {len(clips)} files, {sum(p.stat().st_size for p in clips) / 1e6:.2f} MB")
    counts = bundled["category"].value_counts().sort_index()
    print("Bundled clips per category: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    print(f"phone_tests/vectors.json: {(TESTS_DIR / 'vectors.json').stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
