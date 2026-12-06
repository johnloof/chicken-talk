"""Acoustic features for detected events.

event_features() turns a variable-length event into a fixed-length vector:
duration, the mean and spread of a log-mel spectrum over the chicken band
(250 Hz - 8 kHz, config.py), spectral shape (centroid, bandwidth, flatness), and
note repetition rate (peeps, clucks and alarm pulses repeat at 2-30 /s).

Plus note-level features (note_features) measured above 1.5 kHz: notes per
second, median note length, median pitch slope within notes, fraction of
rising notes and median peak frequency. Pleasure peeps are short (~0.13 s)
and often rise; distress peeps are longer (~0.3 s) and usually fall. Measured
over the whole band the dominant frequency tracked the recording box's
0.5-1 kHz fan instead of the soft pleasure peeps, hence the 1.5 kHz floor.
On the chick recordings (held out one chick at a time, original audio,
pleasure vs distress only) these features raised pleasure-peep F1 from 0.44
to 0.69 and distress F1 from 0.75 to 0.85. They are NumPy-only (plain FFT,
periodic Hann) so the phone app can reproduce them exactly (portable.py).
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

from .config import BAND_HIGH_HZ, BAND_LOW_HZ

N_FFT = 1024
HOP = 256
N_MELS = 32
ENV_HOP = 64  # ~1.5 ms envelope resolution for repetition rate
FEATURE_VERSION = 3  # bump when the feature vector changes; stored with trained models


def _librosa():
    import librosa  # slow to import, so only loaded when needed

    return librosa


def mel_spectrogram(audio: np.ndarray, sr: int) -> np.ndarray:
    """Log-mel spectrogram (dB), shape (N_MELS, frames), limited to the chicken band."""
    lr = _librosa()
    mel = lr.feature.melspectrogram(
        y=audio, sr=sr, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS,
        fmin=BAND_LOW_HZ, fmax=min(BAND_HIGH_HZ, sr / 2),
    )
    return lr.power_to_db(mel, ref=1.0, top_db=None)


def syllable_rate(audio: np.ndarray, sr: int, mel: np.ndarray | None = None) -> float:
    """Syllables per second, estimated from onsets in the band-limited spectrum."""
    lr = _librosa()
    duration = len(audio) / sr
    if duration <= 0:
        return 0.0
    if mel is None:
        mel = mel_spectrogram(audio, sr)
    env = lr.onset.onset_strength(S=mel, sr=sr, hop_length=HOP)
    onsets = lr.onset.onset_detect(onset_envelope=env, sr=sr, hop_length=HOP, units="frames")
    return len(onsets) / duration


def repetition_rate(audio: np.ndarray, sr: int, fmin: float = 2.0, fmax: float = 50.0) -> float:
    """Syllable repetition rate (Hz) of a periodic phrase, from envelope autocorrelation.

    More reliable than onset counting for fast trills (accurate 4-40 /s on
    synthetic pulse trains). Returns 0.0 when there is no clear periodicity.
    For multi-phrase events it reflects the dominant phrase.
    """
    high = min(BAND_HIGH_HZ, 0.45 * sr)
    if len(audio) < 4 * ENV_HOP or len(audio) <= 27:  # filtfilt needs a minimum length
        return 0.0
    band = sosfiltfilt(butter(4, [BAND_LOW_HZ, high], btype="bandpass", fs=sr, output="sos"), audio)
    n = len(band) // ENV_HOP
    env = np.sqrt(np.mean(band[: n * ENV_HOP].reshape(n, ENV_HOP) ** 2, axis=1))
    if env.mean() <= 0 or env.std() / env.mean() < 0.1:  # steady sound: no repetition
        return 0.0
    env = env - env.mean()
    ac = np.correlate(env, env, "full")[n - 1:]
    ac /= ac[0]
    frame_rate = sr / ENV_HOP
    lo, hi = int(frame_rate / fmax), min(int(frame_rate / fmin), n - 2)
    peaks, _ = find_peaks(ac[: hi + 1])
    peaks = peaks[peaks >= lo]
    if not len(peaks) or ac[peaks].max() < 0.2:
        return 0.0
    p = int(peaks[np.argmax(ac[peaks] >= 0.8 * ac[peaks].max())])  # first strong peak = period
    a, b, c = ac[p - 1], ac[p], ac[p + 1]
    denom = a - 2 * b + c
    offset = 0.5 * (a - c) / denom if denom else 0.0  # parabolic interpolation
    return float(frame_rate / (p + offset))


def bandwidth_hz(audio: np.ndarray, sr: int) -> float:
    """Frequency span holding the central 90% of spectral energy within the chicken band."""
    spec = np.abs(np.fft.rfft(audio)) ** 2
    freqs = np.fft.rfftfreq(len(audio), 1 / sr)
    band = (freqs >= BAND_LOW_HZ) & (freqs <= BAND_HIGH_HZ)
    spec, freqs = spec[band], freqs[band]
    if spec.sum() <= 0:
        return 0.0
    cdf = np.cumsum(spec) / spec.sum()
    return float(freqs[np.searchsorted(cdf, 0.95)] - freqs[np.searchsorted(cdf, 0.05)])


NOTE_NFFT = 1024
NOTE_HOP = 128
NOTE_LOW_HZ = 1_500.0
NOTE_DROP_DB = 15.0  # a frame belongs to a note when within this of the event's loudest frame
NOTE_MIN_FRAMES = 3
NOTE_SLOPE_LIMIT = 50_000.0  # Hz/s; clips harmonic jumps
NOTE_FEATURES = ["note_rate", "note_dur_median", "note_slope_median", "note_rising_frac", "note_peak_hz"]


def note_features(audio: np.ndarray, sr: int) -> list[float]:
    """Notes above NOTE_LOW_HZ: [notes/s, median note s, median pitch slope Hz/s, fraction rising, median peak Hz].

    Exact recipe (reproduced by phone/js): STFT with a periodic Hann window, NOTE_NFFT
    samples, hop NOTE_HOP, frames from sample 0, input zero-padded to NOTE_NFFT if short.
    Keep bins NOTE_LOW_HZ <= f <= min(BAND_HIGH_HZ, sr/2). Frame level = 10*log10(sum
    power + 1e-10); loud = level >= max level - NOTE_DROP_DB. Peak = frequency of the
    strongest kept bin (first one on ties). A note is a run of >= NOTE_MIN_FRAMES loud
    frames; its slope = (median peak of its last k frames - median peak of its first k
    frames) / (hop/sr * (run - k)), k = max(1, run // 3), where an even-length median is
    the mean of the middle two. No notes -> [0, 0, 0, 0.5, 0].
    """
    x = np.asarray(audio, dtype=np.float64)
    duration = max(len(x), 1) / sr
    if len(x) < NOTE_NFFT:
        x = np.pad(x, (0, NOTE_NFFT - len(x)))
    n = 1 + (len(x) - NOTE_NFFT) // NOTE_HOP
    idx = np.arange(n)[:, None] * NOTE_HOP + np.arange(NOTE_NFFT)[None, :]
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(NOTE_NFFT) / NOTE_NFFT)
    P = np.abs(np.fft.rfft(x[idx] * win, axis=1)) ** 2
    f = np.arange(P.shape[1]) * sr / NOTE_NFFT
    keep = (f >= NOTE_LOW_HZ) & (f <= min(BAND_HIGH_HZ, sr / 2))
    P, f = P[:, keep], f[keep]
    level = 10 * np.log10(P.sum(axis=1) + 1e-10)
    loud = level >= level.max() - NOTE_DROP_DB
    peak = f[np.argmax(P, axis=1)]
    slopes, durs = [], []
    i = 0
    while i < n:
        if not loud[i]:
            i += 1
            continue
        j = i
        while j < n and loud[j]:
            j += 1
        run = j - i
        if run >= NOTE_MIN_FRAMES:
            k = max(1, run // 3)
            dt = (run - k) * NOTE_HOP / sr
            slopes.append((np.median(peak[j - k:j]) - np.median(peak[i:i + k])) / dt)
            durs.append(run * NOTE_HOP / sr)
        i = j
    if not slopes:
        return [0.0, 0.0, 0.0, 0.5, 0.0]
    s = np.array(slopes)
    return [len(s) / duration, float(np.median(durs)),
            float(np.clip(np.median(s), -NOTE_SLOPE_LIMIT, NOTE_SLOPE_LIMIT)),
            float((s > 0).mean()), float(np.median(peak[loud]))]


def feature_names() -> list[str]:
    return (
        ["duration", "log_duration"]
        + [f"mel_mean_{i}" for i in range(N_MELS)]
        + [f"mel_std_{i}" for i in range(N_MELS)]
        + ["mel_flux_mean", "level_range_db"]
        + ["centroid_mean", "centroid_std", "bandwidth_mean", "flatness_mean"]
        + ["bandwidth_90", "onset_rate", "repetition_rate"]
        + NOTE_FEATURES
    )


def event_features(audio: np.ndarray, sr: int) -> np.ndarray:
    lr = _librosa()
    audio = np.asarray(audio, dtype="float32")
    duration = max(len(audio), 1) / sr  # measured before padding short inputs
    if len(audio) < N_FFT:
        audio = np.pad(audio, (0, N_FFT - len(audio)))

    mel = mel_spectrogram(audio, sr)
    # Normalize out absolute loudness: a closer or louder bird shouldn't change the class.
    mel_rel = mel - mel.max()
    frame_level = mel.max(axis=0)
    flux = np.diff(mel_rel, axis=1)

    S = np.abs(lr.stft(audio, n_fft=N_FFT, hop_length=HOP))
    centroid = lr.feature.spectral_centroid(S=S, sr=sr)[0]
    bandwidth = lr.feature.spectral_bandwidth(S=S, sr=sr)[0]
    flatness = lr.feature.spectral_flatness(S=S)[0]

    feats = np.concatenate([
        [duration, np.log(duration)],
        mel_rel.mean(axis=1),
        mel_rel.std(axis=1),
        [np.abs(flux).mean() if flux.size else 0.0, np.ptp(frame_level)],
        [centroid.mean(), centroid.std(), bandwidth.mean(), flatness.mean()],
        [bandwidth_hz(audio, sr), syllable_rate(audio, sr, mel), repetition_rate(audio, sr)],
        note_features(audio[: max(int(round(duration * sr)), 1)], sr),
    ])
    return np.nan_to_num(feats.astype("float32"))
