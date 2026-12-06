"""Generate non-chicken "negative" audio for the classifier's "other" class (macOS only).

Uses the `say` text-to-speech voices installed on this Mac (household speech in
many voices and languages, plus novelty voices that sing or ring) and the
system alert sounds, plus synthetic household tonal / pulsed sounds (bells,
chimes, glass clinks, appliance beeps, alarms, ringtones, DTMF, doorbells, gated
buzzers, clock ticks, squeaks, kettle whistle, frog croaks, cricket chirps) and
outdoor / yard sounds (wind gusts, rain, footsteps on gravel, a creaking coop
door) so regularly pulsing non-bird tones and bursts of noise are not mistaken
for clucks or peeps.

Output (44.1 kHz mono WAV):
    data/negatives/train/   speech from 4 of every 5 voices + tonal_*.wav
    data/negatives/test/    speech from the remaining voices + all system alert
                            sounds + tonal_*.wav synthesized with a different
                            seed; never used for training, only to measure
                            how the classifier handles sounds it hasn't seen

Usage:
    python scripts/make_negatives.py
    python scripts/make_negatives.py --tonal-only   # only regenerate tonal_*.wav
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT = PROJECT_ROOT / "data" / "negatives"
SR = 44_100
HOLDOUT_EVERY = 5

SENTENCES = [
    "Good morning, girls! Who's hungry?",
    "Come on, chook chook chook, here's your breakfast.",
    "I'm going to change your water now.",
    "Can you pass me the egg basket?",
    "Three eggs today, that's a good day.",
    "Hello? Yes, I'll be there in about ten minutes.",
    "Dinner is ready, come and eat before it gets cold.",
    "I can't find my keys anywhere, have you seen them?",
    "Time for some corn and a little bit of lettuce.",
    "Shh, it's late, everyone is roosting.",
    "Turn the music down a little, please.",
    "What a beautiful day, let's let them out to free range.",
    "One, two, three, four, five, six, seven, eight.",
    "Don't you dare peck my boots, mister rooster!",
    "Don't forget we have the appointment on Tuesday.",
    "The weather forecast says it will rain all weekend.",
]


def voices() -> list[str]:
    out = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, check=True).stdout
    names = []
    for line in out.splitlines():
        m = re.match(r"^(.*?)\s+[a-z]{2,3}_[A-Z0-9]{2,3}\s+#", line)
        if m:
            names.append(m.group(1).strip())
    return sorted(set(names))


def to_wav(src: Path, dst: Path) -> None:
    import librosa

    audio, _ = librosa.load(src, sr=SR, mono=True)
    if audio.size and np.abs(audio).max() > 0:
        audio = 0.5 * audio / np.abs(audio).max()
    sf.write(dst, audio.astype("float32"), SR, subtype="PCM_16")


def synth(i: int, voice: str, tmp: Path) -> None:
    split = "test" if i % HOLDOUT_EVERY == 0 else "train"
    text = " ".join(SENTENCES[(i + k) % len(SENTENCES)] for k in range(2))
    aiff = tmp / f"{i}.aiff"
    r = subprocess.run(["say", "-v", voice, "-o", str(aiff), text], capture_output=True)
    if r.returncode != 0 or not aiff.exists():
        print(f"  skipped voice {voice!r}: {r.stderr.decode().strip()}")
        return
    safe = re.sub(r"[^A-Za-z0-9]+", "_", voice).strip("_")
    to_wav(aiff, OUT / split / f"speech_{i:03d}_{safe}.wav")


# ---------------------------------------------------------------------------
# Synthetic household tonal / pulsed sounds (numpy/scipy only, seeded).
#
# Teach the "other" class that steady-pitch tones, inharmonic bells, buzzy
# gated tones and noisy squeaks are not chicken calls even when they pulse at
# 3-30 /s. Deliberately avoided: harmonic stacks with a few-hundred-Hz fundamental
# pulsed at 2-12 /s (clucks) and short 3-5 kHz pitch sweeps (chick peeps).
# Nothing here is derived from the macOS system sounds (held-out test set).
# ---------------------------------------------------------------------------

TONAL_TRAIN = 300
TONAL_TEST = 60
TONAL_SEED = {"train": 20_241, "test": 90_517}
MAX_SECS = 4.0
MIN_SECS = 0.3


def _t(secs: float) -> np.ndarray:
    return np.arange(int(round(secs * SR))) / SR


def _place(out: np.ndarray, x: np.ndarray, start_s: float, gain: float = 1.0) -> None:
    i = max(0, int(start_s * SR))
    if i >= len(out):
        return
    n = min(len(x), len(out) - i)
    out[i:i + n] += gain * x[:n]


def _gate(t: np.ndarray, rate: float, duty: float, ramp_s: float = 0.002) -> np.ndarray:
    """Rectangular on/off gate at `rate` Hz with soft edges (avoid clicks)."""
    phase = (t * rate) % 1.0
    on_s = duty / rate
    pos = phase / rate  # seconds into the current cycle
    g = np.clip(np.minimum(pos, on_s - pos) / max(ramp_s, 1e-4), 0.0, 1.0)
    return np.where(pos < on_s, g, 0.0)


def _tone(t: np.ndarray, f: float, kind: str, rng: np.random.Generator) -> np.ndarray:
    ph = 2 * np.pi * f * t + rng.uniform(0, 2 * np.pi)
    if kind == "sine":
        return np.sin(ph)
    if kind == "square":  # band-limited-ish square: odd harmonics below Nyquist
        x = np.zeros_like(t)
        for k in range(1, 40, 2):
            if k * f > 0.45 * SR:
                break
            x += np.sin(k * ph) / k
        return x
    if kind == "piezo":  # piezo buzzer: fundamental + a few strong harmonics
        return np.sin(ph) + 0.5 * np.sin(2 * ph + 0.3) + 0.35 * np.sin(3 * ph + 1.1)
    raise ValueError(kind)


def _strike(rng: np.random.Generator, f0: float, ratios: list[float], tau: float,
            secs: float, bright: float = 1.0) -> np.ndarray:
    """One struck inharmonic resonator: exponentially decaying partials + click."""
    t = _t(secs)
    x = np.zeros_like(t)
    for k, r in enumerate(ratios):
        f = f0 * r * rng.uniform(0.995, 1.005)
        if f > 0.45 * SR:
            continue
        amp = rng.uniform(0.3, 1.0) * (bright ** k) / (1 + 0.3 * k)
        tk = tau / (1 + 0.6 * k * rng.uniform(0.5, 1.5))  # higher partials die faster
        beat = 1 + 0.15 * np.sin(2 * np.pi * rng.uniform(0.5, 4) * t) if rng.random() < 0.3 else 1
        x += amp * beat * np.exp(-t / tk) * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
    x *= np.clip(t / rng.uniform(0.0005, 0.003), 0, 1)
    n = min(len(t), int(0.004 * SR))
    x[:n] += rng.uniform(0.02, 0.15) * rng.standard_normal(n) * np.exp(-np.arange(n) / (0.001 * SR))
    return x


BELL_RATIOS = {
    "church": [0.5, 1.0, 1.183, 1.506, 2.0, 2.514, 2.662, 3.011, 4.166],
    "glass": [1.0, 2.32, 4.25, 6.63, 9.38],  # wineglass / tumbler modes
    "bar": [1.0, 2.756, 5.404, 8.933],  # free-free bar (tubular chime, glockenspiel)
    "bowl": [1.0, 2.71, 5.15, 8.27],  # singing bowl
    "tine": [1.0, 6.27, 17.55],  # clamped bar (music box tine)
}


def _bell_params(rng: np.random.Generator) -> tuple[str, float, float, float]:
    kind = str(rng.choice(list(BELL_RATIOS)))
    f0 = {"church": (250, 1200), "glass": (900, 4000), "bar": (500, 3500),
          "bowl": (200, 900), "tine": (600, 3000)}[kind]
    tau = {"church": (0.4, 1.5), "glass": (0.08, 0.6), "bar": (0.2, 1.2),
           "bowl": (0.8, 2.5), "tine": (0.1, 0.6)}[kind]
    return kind, float(np.exp(rng.uniform(*np.log(f0)))), float(rng.uniform(*tau)), float(rng.uniform(0.6, 1.0))


def gen_bell_single(rng):
    kind, f0, tau, bright = _bell_params(rng)
    return _strike(rng, f0, BELL_RATIOS[kind], tau, min(MAX_SECS, max(0.4, 4 * tau)), bright)


def gen_bell_repeated(rng):
    """Same object struck repeatedly (glass clinks, bell rung fast, spoon on glass)."""
    kind, f0, tau, bright = _bell_params(rng)
    rate = float(np.exp(rng.uniform(np.log(3), np.log(30))))
    n = int(rng.integers(3, max(4, int(rate * rng.uniform(0.4, 2.5)))))
    tau = min(tau, rng.uniform(1.0, 4.0) / rate)  # struck again before ringing out
    total = min(MAX_SECS, n / rate + 3 * tau)
    out = np.zeros(int(total * SR))
    for i in range(n):
        start = i / rate + rng.normal(0, 0.03 / rate)
        _place(out, _strike(rng, f0 * rng.uniform(0.998, 1.002), BELL_RATIOS[kind], tau, 4 * tau, bright),
               max(0.0, start), rng.uniform(0.6, 1.0))
    return out


def gen_wind_chimes(rng):
    """Several tuned tubes struck at random (irregular) times."""
    ntubes = int(rng.integers(3, 7))
    base = rng.uniform(500, 2000)
    tubes = base * 2 ** (np.sort(rng.choice(np.arange(0, 15), ntubes, replace=False)) / 12)
    total = rng.uniform(1.5, MAX_SECS)
    out = np.zeros(int(total * SR))
    t0 = 0.0
    while t0 < total - 0.1:
        f0 = float(rng.choice(tubes))
        _place(out, _strike(rng, f0, BELL_RATIOS["bar"], rng.uniform(0.3, 1.2), 2.0, 0.8), t0,
               rng.uniform(0.3, 1.0))
        t0 += rng.exponential(0.18) + 0.03
    return out


def _beep_seq(rng, f: float | list[float], kind: str, on: float, off: float, n: int,
              decay: float | None = None) -> np.ndarray:
    fs = f if isinstance(f, list) else [f]
    t = _t(on)
    env = np.clip(np.minimum(t, on - t) / 0.003, 0, 1)
    if decay:
        env *= np.exp(-t / decay)
    period = on + off
    out = np.zeros(int((n * period + 0.05) * SR))
    for i in range(n):
        b = sum(_tone(t, fk, kind, rng) for fk in fs) / len(fs)
        _place(out, env * b, i * period)
    return out


def gen_appliance_beep(rng):
    """Microwave / oven / dishwasher / washing-machine beeps."""
    f = rng.choice([rng.uniform(1800, 4200), rng.uniform(800, 2000)])
    on = rng.uniform(0.08, 0.6)
    off = rng.uniform(0.05, 0.4)
    n = int(rng.integers(1, 6))
    return _beep_seq(rng, float(f), str(rng.choice(["sine", "square", "piezo"])), on, off, n)


def gen_alarm_clock(rng):
    """Beep-beep-beep-beep groups (fast inner rate 4-16 /s), or continuous fast beeping."""
    f = rng.uniform(1500, 4000)
    kind = str(rng.choice(["square", "piezo", "sine"]))
    inner = rng.uniform(4, 16)
    duty = rng.uniform(0.3, 0.6)
    per_group = int(rng.integers(2, 6))
    group = _beep_seq(rng, f, kind, duty / inner, (1 - duty) / inner, per_group)
    gap = rng.uniform(0.15, 0.6)
    out = np.zeros(int(MAX_SECS * SR))
    t0, ngroups = 0.0, int(rng.integers(1, 4))
    for _ in range(ngroups):
        _place(out, group, t0)
        t0 += len(group) / SR + gap
    return out[: int(min(MAX_SECS, t0) * SR)]


def gen_smoke_chirp(rng):
    """Low-battery chirp or T3 alarm pattern of a piezo smoke detector."""
    f = rng.uniform(2900, 3500)
    if rng.random() < 0.5:
        return _beep_seq(rng, f, "piezo", rng.uniform(0.03, 0.12), 0.1, 1)
    return _beep_seq(rng, f, "piezo", 0.5, 0.5, 3)[: int(MAX_SECS * SR)]


def gen_reversing(rng):
    f = rng.uniform(900, 1300)
    on = rng.uniform(0.3, 0.6)
    return _beep_seq(rng, f, str(rng.choice(["square", "piezo"])), on, on * rng.uniform(0.8, 1.2),
                     int(rng.integers(2, 4)))[: int(MAX_SECS * SR)]


def gen_ringtone(rng):
    """Telephone ring (dual tones with cadence) incl. trilled ringers (tone gated at 15-25 Hz)."""
    pair = [[440, 480], [400, 450], [425, 425], [350, 440], [480, 620]][int(rng.integers(5))]
    f = [p * rng.uniform(0.98, 1.02) for p in pair]
    style = rng.integers(3)
    if style == 0:  # US: 2 s on
        x = _beep_seq(rng, f, "sine", rng.uniform(1.0, 2.0), 0.5, 1)
    elif style == 1:  # UK double ring
        x = _beep_seq(rng, f, "sine", 0.4, 0.2, 2)
    else:  # electronic trill-ringer: steady tone pair gated at a fast rate
        t = _t(rng.uniform(0.8, 2.0))
        x = (_tone(t, f[0], "square", rng) + _tone(t, f[1] * 1.5, "square", rng)) * _gate(t, rng.uniform(12, 25), 0.5)
    return x


DTMF_LOW = [697, 770, 852, 941]
DTMF_HIGH = [1209, 1336, 1477]


def gen_dtmf(rng):
    n = int(rng.integers(1, 9))
    on = rng.uniform(0.06, 0.2)
    gap = rng.uniform(0.05, 0.25)
    out = np.zeros(int(n * (on + gap) * SR) + SR // 20)
    for i in range(n):
        x = _beep_seq(rng, [float(rng.choice(DTMF_LOW)), float(rng.choice(DTMF_HIGH))], "sine", on, 0, 1)
        _place(out, x, i * (on + gap))
    return out


def gen_notification(rng):
    """Soft 'ding' or two-note notification / doorbell ding-dong (steady pitches, decaying)."""
    f1 = float(np.exp(rng.uniform(np.log(500), np.log(2500))))
    tau = rng.uniform(0.15, 1.0)
    ratios = [1.0, 2.0, 3.0] if rng.random() < 0.5 else [1.0, 2.756, 5.404]
    a = _strike(rng, f1, ratios, tau, min(MAX_SECS, 4 * tau), rng.uniform(0.2, 0.6))
    if rng.random() < 0.35:
        return a
    interval = 2 ** (float(rng.choice([-4, -3, -5, -7, 4, 7, 12])) / 12)
    b = _strike(rng, f1 * interval, ratios, tau, min(MAX_SECS, 4 * tau), rng.uniform(0.2, 0.6))
    gap = rng.uniform(0.12, 0.6)
    out = np.zeros(min(int(MAX_SECS * SR), int((gap + 4 * tau) * SR)))
    _place(out, a, 0)
    _place(out, b, gap)
    return out


def gen_gated_tone(rng):
    """Buzzers / pulsed tones: steady tone gated at 3-40 Hz."""
    secs = rng.uniform(0.3, 3.0)
    t = _t(secs)
    kind = str(rng.choice(["sine", "square", "piezo"]))
    f = float(np.exp(rng.uniform(np.log(150), np.log(5000))))
    rate = float(np.exp(rng.uniform(np.log(3), np.log(40))))
    return _tone(t, f, kind, rng) * _gate(t, rate, rng.uniform(0.2, 0.7), rng.uniform(0.001, 0.01))


def gen_buzzer(rng):
    """Door buzzer / mains hum buzz: low square/sawtooth-ish tone, optionally pulsed."""
    t = _t(rng.uniform(0.3, 2.5))
    f = float(rng.choice([50, 60, 100, 120])) * rng.integers(1, 4) * rng.uniform(0.99, 1.01)
    x = _tone(t, f, "square", rng) + 0.2 * rng.standard_normal(len(t)) * (rng.random() < 0.5)
    if rng.random() < 0.6:
        x *= _gate(t, rng.uniform(3, 30), rng.uniform(0.3, 0.7), 0.004)
    return x


def gen_tremolo(rng):
    """Sinusoidal amplitude modulation of a steady tone (fan whine, organ tremolo, flicker hum)."""
    t = _t(rng.uniform(0.5, MAX_SECS))
    f = float(np.exp(rng.uniform(np.log(200), np.log(4000))))
    kind = str(rng.choice(["sine", "square", "piezo"]))
    depth = rng.uniform(0.5, 1.0)
    am = 1 - depth * 0.5 * (1 + np.sin(2 * np.pi * rng.uniform(3, 20) * t))
    return _tone(t, f, kind, rng) * am


def _resonant_click(rng, freqs: list[float], tau: float, secs: float = 0.08) -> np.ndarray:
    t = _t(secs)
    x = sum(rng.uniform(0.3, 1) * np.exp(-t / (tau * rng.uniform(0.5, 1.5)))
            * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.3)) for f in freqs)
    n = int(0.002 * SR)
    x[:n] += rng.uniform(0.2, 0.8) * rng.standard_normal(n)
    return x


def gen_ticking(rng):
    """Clock / timer / indicator ticks: resonant clicks at 1-30 /s (tick-tock alternation)."""
    rate = float(np.exp(rng.uniform(np.log(1.5), np.log(30))))
    total = rng.uniform(0.6, MAX_SECS)
    freqs = list(rng.uniform(1500, 7000, size=int(rng.integers(1, 4))))
    tau = rng.uniform(0.002, 0.015)
    tock = [f * rng.uniform(0.8, 0.95) for f in freqs]
    out = np.zeros(int(total * SR))
    for i in range(int(total * rate)):
        _place(out, _resonant_click(rng, freqs if i % 2 == 0 else tock, tau), i / rate + rng.normal(0, 0.002))
    return out


def gen_squeak(rng):
    """Squeaky hinge / wheel / chair: rough, jittery near-steady harmonic tone + noise bursts."""
    n = int(rng.integers(1, 5))
    out = np.zeros(int(MAX_SECS * SR))
    t0 = 0.0
    f0 = float(np.exp(rng.uniform(np.log(300), np.log(1800))))
    for _ in range(n):
        secs = rng.uniform(0.1, 0.8)
        t = _t(secs)
        # fast irregular jitter (few %), no smooth glide: a rising/falling harmonic
        # stack would look like a bird call
        knots = rng.standard_normal(max(4, int(secs * rng.uniform(30, 120))))
        jit = np.interp(t, np.linspace(0, secs, len(knots)), knots) * rng.uniform(0.005, 0.02)
        f = f0 * rng.uniform(0.9, 1.1) * np.exp(jit)
        ph = 2 * np.pi * np.cumsum(f) / SR
        # stick-slip roughness: random amplitude flutter
        rough = 1 + 0.6 * np.interp(t, np.linspace(0, secs, 40), rng.standard_normal(40))
        x = sum((0.8 ** k) * np.sin((k + 1) * ph) for k in range(int(rng.integers(3, 8)) )
                if (k + 1) * f0 < 0.4 * SR)
        x = x * np.clip(rough, 0, None) + rng.uniform(0.1, 0.5) * rng.standard_normal(len(t))
        env = np.clip(np.minimum(t, secs - t) / 0.02, 0, 1)
        _place(out, x * env, t0)
        t0 += secs + rng.uniform(0.15, 0.8)
    return out[: int(min(MAX_SECS, t0) * SR)]


def gen_kettle(rng):
    """Whistling kettle / steam: noisy steady whistle with slow pitch drift."""
    from scipy.signal import butter, sosfilt

    secs = rng.uniform(1.0, MAX_SECS)
    t = _t(secs)
    f = rng.uniform(1000, 3200) * (1 + rng.uniform(-0.03, 0.03) * t / secs
                                   + 0.01 * np.sin(2 * np.pi * rng.uniform(0.2, 1.0) * t))
    tone = np.sin(2 * np.pi * np.cumsum(f) / SR) * (1 + 0.2 * rng.standard_normal(len(t)).cumsum() / np.sqrt(SR))
    lo = rng.uniform(800, 3000)
    noise = sosfilt(butter(2, [lo, min(lo * 4, 18000)], btype="bandpass", fs=SR, output="sos"),
                    rng.standard_normal(len(t)))
    x = rng.uniform(0.5, 1.0) * tone + rng.uniform(0.3, 1.5) * noise
    return x * np.clip(t / rng.uniform(0.1, 0.8), 0, 1)


def gen_frog(rng):
    """Frog croaks: low (300-1500 Hz) pulsed buzz, pulse rate 10-60 Hz, 1-4 croaks."""
    out = np.zeros(int(MAX_SECS * SR))
    t0 = 0.0
    f = rng.uniform(300, 1500)
    pulse_rate = rng.uniform(10, 60)
    tau = rng.uniform(0.15, 0.6) / pulse_rate
    ratios = [1.0, 2.0, 3.0] if rng.random() < 0.5 else [1.0, 1.6, 2.3]
    for _ in range(int(rng.integers(1, 5))):
        dur = rng.uniform(0.15, 0.8)
        croak = np.zeros(int(dur * SR) + SR // 20)
        for i in range(int(dur * pulse_rate)):
            p = _strike(rng, f * rng.uniform(0.97, 1.03), ratios, tau, 5 * tau, 0.6)
            _place(croak, p, i / pulse_rate)
        croak *= np.sin(np.pi * np.linspace(0, 1, len(croak))) ** 0.5
        _place(out, croak, t0)
        t0 += dur + rng.uniform(0.1, 0.7)
    return out[: int(min(MAX_SECS, t0) * SR)]


def gen_cricket(rng):
    """Cricket / katydid: steady 3-5 kHz carrier, pulsed 30-60 Hz in short chirps, or a continuous trill."""
    f = rng.uniform(3000, 5000)
    pulse_rate = rng.uniform(30, 60)
    total = rng.uniform(0.8, MAX_SECS)
    t = _t(total)
    carrier = np.sin(2 * np.pi * f * t) + 0.2 * np.sin(4 * np.pi * f * t)
    pulses = _gate(t, pulse_rate, rng.uniform(0.3, 0.6), 0.002)
    if rng.random() < 0.75:  # chirps of 3-8 whole pulses repeated 1-4 /s
        per_chirp = int(rng.integers(3, 9))
        cycle = max(per_chirp + 2, int(round(pulse_rate / rng.uniform(1, 4))))
        pulses *= (np.floor(t * pulse_rate) % cycle) < per_chirp
    return carrier * pulses


def _noise(n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.standard_normal(n)


def gen_wind(rng):
    """Wind gusts: low-passed noise swelling and fading over 1-4 s (microphone rumble)."""
    from scipy.signal import butter, sosfilt

    secs = rng.uniform(1.0, MAX_SECS)
    t = _t(secs)
    x = sosfilt(butter(2, rng.uniform(300, 1500), fs=SR, output="sos"), _noise(len(t), rng))
    swell = np.sin(np.pi * t / secs) ** rng.uniform(0.5, 2.0)
    swell *= 1 + 0.5 * np.sin(2 * np.pi * rng.uniform(0.3, 2.0) * t + rng.uniform(0, 6.3))
    return x * swell


def gen_rain(rng):
    """Rain on a roof: dense random clicks over a hiss."""
    secs = rng.uniform(1.0, MAX_SECS)
    n = int(secs * SR)
    x = 0.2 * _noise(n, rng)
    for i in rng.integers(0, n, int(secs * rng.uniform(50, 400))):
        k = int(rng.integers(20, 200))
        x[i:i + k] += rng.uniform(0.3, 2.0) * _noise(min(k, n - i), rng) * np.exp(-np.arange(min(k, n - i)) / (k / 4))
    return x


def gen_footsteps(rng):
    """Footsteps on gravel or straw: 1-2 crunchy noise bursts per second."""
    from scipy.signal import butter, sosfilt

    secs = rng.uniform(1.5, MAX_SECS)
    out = np.zeros(int(secs * SR))
    t0, rate = rng.uniform(0, 0.3), rng.uniform(1.0, 2.2)
    while t0 < secs - 0.2:
        d = rng.uniform(0.08, 0.25)
        n = int(d * SR)
        burst = _noise(n, rng) * np.exp(-np.arange(n) / (n / 3)) * (rng.random(n) < rng.uniform(0.05, 0.5))
        _place(out, burst, t0, rng.uniform(0.5, 1.0))
        t0 += 1 / rate * rng.uniform(0.85, 1.15)
    return sosfilt(butter(2, [rng.uniform(200, 800), rng.uniform(3000, 9000)], btype="bandpass", fs=SR, output="sos"), out)


def gen_creak(rng):
    """Creaking door or gate hinge: a rough tone of 200-900 Hz with jittered stick-slip pulses."""
    secs = rng.uniform(0.5, 2.5)
    t = _t(secs)
    rate = rng.uniform(80, 400) * (1 + 0.3 * np.sin(2 * np.pi * rng.uniform(0.3, 1.5) * t))
    phase = np.cumsum(rate) / SR
    x = (np.mod(phase, 1.0) < 0.15).astype(float) + 0.1 * _noise(len(t), rng)
    return x * np.sin(np.pi * t / secs)


FAMILIES = [  # (name, generator, weight)
    ("bell", gen_bell_single, 3),
    ("bellrep", gen_bell_repeated, 4),
    ("windchime", gen_wind_chimes, 2),
    ("appliance", gen_appliance_beep, 2),
    ("alarmclock", gen_alarm_clock, 2),
    ("smoke", gen_smoke_chirp, 1),
    ("reversing", gen_reversing, 1),
    ("ringtone", gen_ringtone, 2),
    ("dtmf", gen_dtmf, 1),
    ("ding", gen_notification, 2),
    ("gated", gen_gated_tone, 4),
    ("buzzer", gen_buzzer, 1),
    ("tremolo", gen_tremolo, 2),
    ("tick", gen_ticking, 2),
    ("squeak", gen_squeak, 2),
    ("kettle", gen_kettle, 1),
    ("frog", gen_frog, 1),
    ("cricket", gen_cricket, 2),
    ("wind", gen_wind, 3),
    ("rain", gen_rain, 2),
    ("footsteps", gen_footsteps, 3),
    ("creak", gen_creak, 2),
]


def _room(rng: np.random.Generator, x: np.ndarray) -> np.ndarray:
    """Random household acoustics: optional small-room reverb, tilt, background noise."""
    from scipy.signal import butter, fftconvolve, sosfilt

    if rng.random() < 0.5:
        rt = rng.uniform(0.05, 0.4)
        n = int(rt * SR)
        ir = rng.standard_normal(n) * np.exp(-6.9 * np.arange(n) / n)
        ir[0] = 1 / rng.uniform(0.05, 0.3)  # direct-to-reverb ratio
        x = fftconvolve(x, ir)[: len(x) + n // 2]
    if rng.random() < 0.4:
        cut = rng.uniform(4000, 16000)
        x = sosfilt(butter(2, cut, fs=SR, output="sos"), x)
    peak = np.abs(x).max() or 1.0
    x = x / peak
    return x + 10 ** (rng.uniform(-60, -35) / 20) * rng.standard_normal(len(x))


def tonal_clip(rng: np.random.Generator, gen) -> np.ndarray:
    x = np.asarray(gen(rng), dtype="float64")
    x = _room(rng, x)
    x = x[: int(MAX_SECS * SR)]
    fade = min(len(x) // 4, int(0.02 * SR))
    if fade:
        x[-fade:] *= np.linspace(1, 0, fade)
    lead = np.zeros(int(rng.uniform(0.02, 0.2) * SR))
    x = np.concatenate([lead, x])
    if len(x) < MIN_SECS * SR:
        x = np.pad(x, (0, int(MIN_SECS * SR) - len(x)))
    x = x[: int(MAX_SECS * SR)]
    noise_floor = 10 ** (-55 / 20) * rng.standard_normal(len(x))  # no digital silence in the padding
    x = x + noise_floor * (np.abs(x).max() or 1)
    return (0.5 * x / np.abs(x).max()).astype("float32")


def make_tonal(split: str, n: int) -> None:
    for old in (OUT / split).glob("tonal_*.wav"):
        old.unlink()
    names = [name for name, _, w in FAMILIES for _ in range(w)]
    gens = {name: g for name, g, _ in FAMILIES}
    order = np.random.default_rng(TONAL_SEED[split]).permutation(
        [names[i % len(names)] for i in range(n)])
    for i, name in enumerate(order):
        rng = np.random.default_rng([TONAL_SEED[split], i])
        prefix = "tonal_" if split == "train" else "tonal_test_"  # unique names across splits
        sf.write(OUT / split / f"{prefix}{i:03d}_{name}.wav", tonal_clip(rng, gens[name]), SR, subtype="PCM_16")


def report() -> None:
    for split in ("train", "test"):
        files = list((OUT / split).glob("*.wav"))
        tonal = [f for f in files if f.name.startswith("tonal_")]
        secs = sum(sf.info(f).duration for f in files)
        tsecs = sum(sf.info(f).duration for f in tonal)
        print(f"{split}: {len(files)} files, {secs / 60:.1f} min "
              f"(tonal: {len(tonal)} files, {tsecs / 60:.1f} min)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tonal-only", action="store_true",
                    help="regenerate only the synthetic tonal_*.wav files (no `say`, keeps speech/system files)")
    args = ap.parse_args()
    if args.tonal_only:
        for split, n in (("train", TONAL_TRAIN), ("test", TONAL_TEST)):
            (OUT / split).mkdir(parents=True, exist_ok=True)
            print(f"Synthesizing {n} tonal sounds for {split}")
            make_tonal(split, n)
        report()
        return 0
    if sys.platform != "darwin":
        print("This script uses the macOS `say` command.")
        return 1
    for split in ("train", "test"):
        shutil.rmtree(OUT / split, ignore_errors=True)
        (OUT / split).mkdir(parents=True)

    vs = voices()
    print(f"Synthesizing speech with {len(vs)} voices")
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda iv: synth(iv[0], iv[1], Path(tmp)), enumerate(vs)))

    for path in sorted(Path("/System/Library/Sounds").glob("*.aiff")):
        to_wav(path, OUT / "test" / f"system_{path.stem}.wav")

    for split, n in (("train", TONAL_TRAIN), ("test", TONAL_TEST)):
        print(f"Synthesizing {n} tonal sounds for {split}")
        make_tonal(split, n)

    report()
    return 0


if __name__ == "__main__":
    sys.exit(main())
