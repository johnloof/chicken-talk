import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from chicken_talk import synthesize as syn
from chicken_talk.vocabulary import load_phrases

SR = 44_100


def _bank(tmp_path):
    """Fake clip bank: chick peeps with real gaps, a few crows, one noisy and one clipped category."""
    rows = []

    def clip(category, src, start, dur, snr=40.0, peak=-6.0, gap=None, freq=3000):
        rel = f"{category}/{src}_{int(start * 1000)}.wav"
        (tmp_path / category).mkdir(exist_ok=True)
        t = np.arange(int(dur * SR)) / SR
        sf.write(tmp_path / rel, (0.1 * np.sin(2 * np.pi * freq * t)).astype("float32"), SR)
        rows.append(dict(clip_path=rel, category=category, label=category, source="test", source_file=src,
                         start=start, end=start + dur, duration=dur, gap_after=gap, sample_rate=SR,
                         rms_dbfs=-23, peak_dbfs=peak, snr_db=snr, license="CC0", author="me", url=""))

    for i in range(8):
        clip("chick_pleasure", "r1", i * 0.4, 0.15, gap=0.25)
        clip("chick_distress", "r2", i * 0.5, 0.3, gap=0.1)
    for i in range(4):
        clip("crow", f"c{i}", 0.0, 2.0, freq=800)
    clip("cluck", "noisy", 0.0, 0.2, snr=5.0, freq=500)  # only noisy clucks: fallback keeps them
    clip("cluck", "noisy", 0.5, 0.2, snr=None, freq=500)
    clip("cackle", "bad", 0.0, 0.5, peak=0.0)  # clipped -> always dropped
    return pd.DataFrame(rows)


@pytest.fixture
def synth(tmp_path):
    return syn.Synthesizer(index=_bank(tmp_path), clips_dir=tmp_path, seed=0)


def test_select_clean_drops_clipped_and_keeps_fallback(synth):
    cats = set(synth.index["category"])
    assert "cackle" not in cats
    assert len(synth.clips_for("cluck")) == 2  # fallback: best available, unknown SNR included


def test_playable_needs_enough_clean_clips(synth):
    p = synth.phrases
    assert synth.is_supported(p["chick_pleasure"]) and synth.is_supported(p["crow"])
    assert not synth.is_supported(p["cluck"])  # 2 < MIN_PLAYABLE_CLIPS
    assert not synth.is_supported(p["egg_song"])  # only a clipped clip


def test_chick_bout_uses_real_gaps_and_target_length(synth):
    plan = synth.plan("chick_pleasure", 2.0)
    assert len(plan) > 1
    assert all(g == pytest.approx(0.25) for _, g in plan[:-1]) and plan[-1][1] == 0.0
    total = sum(float(r.duration) + g for r, g in plan)
    assert 2.0 <= total + 0.25 < 2.0 + 0.15 + 0.25 + 1e-6
    audio = synth.render("chick_pleasure", seconds=2.0)
    assert audio.dtype == np.float32
    assert 2.0 <= len(audio) / SR <= 2.0 + 2 * syn.LEAD_SILENCE_S + 0.5
    assert np.max(np.abs(audio)) <= 10 ** (syn.OUTPUT_PEAK_DBFS / 20) + 1e-6


def test_requested_length_is_capped_per_category(synth):
    total = sum(float(r.duration) + g for r, g in synth.plan("chick_distress", 60.0))
    assert total <= syn.BOUTS["chick_distress"].max_s + 0.5


def test_crow_is_one_clip_whatever_the_length(synth):
    assert len(synth.plan("crow", 10.0)) == 1
    audio = synth.render("This is my territory!")  # by English text
    assert len(audio) / SR == pytest.approx(2.0 + 2 * syn.LEAD_SILENCE_S, abs=0.01)


def test_default_gap_without_real_gaps(tmp_path):
    index = _bank(tmp_path)
    index["gap_after"] = None
    synth = syn.Synthesizer(index=index, clips_dir=tmp_path, seed=0)
    gaps = [g for _, g in synth.plan("chick_distress", 3.0)[:-1]]
    d = syn.BOUTS["chick_distress"].default_gap_s
    assert gaps and all(0.7 * d <= g <= 1.3 * d for g in gaps)


def test_unsupported_and_unknown(synth):
    with pytest.raises(syn.UnsupportedPhrase, match="fetch_freesound"):
        synth.render("aerial_alarm")
    with pytest.raises(KeyError):
        synth.render("hello chicken")


def test_render_has_room_tone_not_digital_silence(synth):
    audio = synth.render("chick_distress", seconds=2.0)
    assert np.mean(audio == 0.0) < 0.001
    lead = audio[: int(0.1 * SR)]
    assert 20 * np.log10(np.sqrt(np.mean(lead ** 2))) < syn.ROOM_TONE_DBFS + 3


def test_chick_output_is_highpassed(tmp_path):
    index = _bank(tmp_path)
    synth = syn.Synthesizer(index=index, clips_dir=tmp_path, seed=0)
    rel = index.loc[index["category"] == "chick_distress", "clip_path"]
    t = np.arange(int(0.3 * SR)) / SR
    for r in rel:  # add strong 200 Hz hum to every chick clip
        sf.write(tmp_path / r, (0.1 * np.sin(2 * np.pi * 3000 * t) + 0.1 * np.sin(2 * np.pi * 200 * t))
                 .astype("float32"), SR)
    audio = synth.render("chick_distress", seconds=2.0)
    spec = np.abs(np.fft.rfft(audio)) ** 2
    f = np.fft.rfftfreq(len(audio), 1 / SR)
    hum = spec[(f > 150) & (f < 250)].sum()
    peep = spec[(f > 2900) & (f < 3100)].sum()
    assert hum < 0.01 * peep


def test_play_requires_confirmation_and_caps_volume(monkeypatch, tmp_path):
    played = []
    monkeypatch.setattr(syn, "_play_audio", lambda a, sr: played.append(a))
    phrases = load_phrases()
    limiter = syn.PlaybackLimiter(tmp_path / "log.json")
    audio = np.ones(10, dtype="float32")

    with pytest.raises(syn.ConfirmationRequired, match="rooster"):
        syn.play(audio, phrases["crow"], limiter=limiter)
    with pytest.raises(ValueError):
        syn.play(audio, phrases["cluck"], volume=1.0, limiter=limiter)
    assert not played

    syn.play(audio, phrases["crow"], confirmed=True, volume=0.5, limiter=limiter)
    syn.play(audio, phrases["chick_pleasure"], volume=0.8, limiter=limiter)
    assert np.allclose(played[0], 0.5) and np.allclose(played[1], 0.8)


def test_rate_limiter_persists_across_instances(tmp_path):
    now = [1000.0]
    path = tmp_path / "log.json"
    for _ in range(syn.MAX_PLAYS_PER_MINUTE):
        syn.PlaybackLimiter(path, clock=lambda: now[0]).check_and_record()
    with pytest.raises(syn.RateLimited):
        syn.PlaybackLimiter(path, clock=lambda: now[0]).check_and_record()
    now[0] += 61
    syn.PlaybackLimiter(path, clock=lambda: now[0]).check_and_record()


def test_every_phrase_category_has_a_bout_spec():
    for p in load_phrases().values():
        assert p.vocalization in syn.BOUTS, p.id
