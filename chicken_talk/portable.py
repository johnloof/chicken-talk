"""Phone feature set: a NumPy-only reference that the iPhone web app reproduces in JavaScript.

The desktop classifier uses librosa features, which are hard to reproduce exactly
in a browser. These features carry the same information but use only an FFT,
fixed tables exported to JSON (mel filter bank, filter coefficients) and simple
statistics, so phone/js/features.js can match them to ~1e-9 (checked by
scripts/build_phone.py test vectors).

Everything that isn't simple arithmetic is pinned down explicitly:
- window: periodic Hann, 0.5 - 0.5*cos(2*pi*k/N)
- STFT: frames start at sample 0, hop PHONE_HOP, no centring; input shorter than
  PHONE_NFFT is zero-padded
- "bandwidth_90": spectrum of the whole event zero-padded to the next power of 2
- note features: features.note_features (its docstring gives the exact recipe)
- std: population (ddof=0); log: natural; dB: 10*log10(x + 1e-10)
"""

from __future__ import annotations

import numpy as np

from .config import BAND_HIGH_HZ, BAND_LOW_HZ
from .features import NOTE_FEATURES, note_features, repetition_rate

PHONE_FEATURE_VERSION = 2
PHONE_NFFT = 1024
PHONE_HOP = 256
PHONE_NMELS = 32
EPS = 1e-10

_mel_cache: dict[int, np.ndarray] = {}


def mel_matrix(sr: int) -> np.ndarray:
    """(PHONE_NFFT//2+1, PHONE_NMELS) mel filter bank over the chicken band (exported to JSON)."""
    if sr not in _mel_cache:
        import librosa  # only used to build the table, never at run time on the phone

        m = librosa.filters.mel(sr=sr, n_fft=PHONE_NFFT, n_mels=PHONE_NMELS, fmin=BAND_LOW_HZ,
                                fmax=min(BAND_HIGH_HZ, sr / 2))
        _mel_cache[sr] = np.ascontiguousarray(m.T, dtype=np.float64)
    return _mel_cache[sr]


def hann(n: int) -> np.ndarray:
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)


def power_frames(audio: np.ndarray) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float64)
    if len(x) < PHONE_NFFT:
        x = np.pad(x, (0, PHONE_NFFT - len(x)))
    n = 1 + (len(x) - PHONE_NFFT) // PHONE_HOP
    idx = np.arange(n)[:, None] * PHONE_HOP + np.arange(PHONE_NFFT)[None, :]
    return np.abs(np.fft.rfft(x[idx] * hann(PHONE_NFFT), axis=1)) ** 2


def bandwidth_90(audio: np.ndarray, sr: int) -> float:
    x = np.asarray(audio, dtype=np.float64)
    n = 1 << max(1, int(np.ceil(np.log2(max(len(x), 2)))))
    spec = np.abs(np.fft.rfft(x, n)) ** 2
    freqs = np.arange(len(spec)) * sr / n
    band = (freqs >= BAND_LOW_HZ) & (freqs <= BAND_HIGH_HZ)
    spec, freqs = spec[band], freqs[band]
    total = spec.sum()
    if total <= 0:
        return 0.0
    cdf = np.cumsum(spec) / total
    return float(freqs[np.searchsorted(cdf, 0.95)] - freqs[np.searchsorted(cdf, 0.05)])


def phone_feature_names() -> list[str]:
    return (["duration", "log_duration"]
            + [f"mel_mean_{i}" for i in range(PHONE_NMELS)]
            + [f"mel_std_{i}" for i in range(PHONE_NMELS)]
            + ["mel_flux_mean", "level_range_db", "centroid_mean", "centroid_std",
               "bandwidth_mean", "flatness_mean", "bandwidth_90", "repetition_rate"]
            + NOTE_FEATURES)


def phone_features(audio: np.ndarray, sr: int) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float64)
    duration = max(len(audio), 1) / sr
    P = power_frames(audio)  # (frames, bins)
    mel_db = 10 * np.log10(P @ mel_matrix(sr) + EPS)
    mel_rel = mel_db - mel_db.max()
    frame_level = mel_db.max(axis=1)
    flux = np.abs(np.diff(mel_rel, axis=0)).mean() if len(mel_rel) > 1 else 0.0

    S = np.sqrt(P)
    f = np.arange(P.shape[1]) * sr / PHONE_NFFT
    s_sum = S.sum(axis=1)
    safe = np.where(s_sum > 0, s_sum, 1.0)
    centroid = np.where(s_sum > 0, (S * f).sum(axis=1) / safe, 0.0)
    spread = np.where(s_sum > 0, (S * (f[None, :] - centroid[:, None]) ** 2).sum(axis=1) / safe, 0.0)
    bandwidth = np.sqrt(spread)
    Pc = np.maximum(P, EPS)
    flatness = np.exp(np.log(Pc).mean(axis=1)) / Pc.mean(axis=1)

    feats = np.concatenate([
        [duration, np.log(duration)],
        mel_rel.mean(axis=0), mel_rel.std(axis=0),
        [flux, np.ptp(frame_level), centroid.mean(), centroid.std(), bandwidth.mean(), flatness.mean(),
         bandwidth_90(audio, sr), repetition_rate(audio.astype(np.float32), sr)],
        note_features(audio, sr),
    ])
    return np.nan_to_num(feats)
