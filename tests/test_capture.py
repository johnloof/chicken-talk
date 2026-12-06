import numpy as np
import pytest

from chicken_talk.capture import (
    FRAME_S, MAX_EVENT_S, MERGE_GAP_S, MIN_EVENT_S, PAD_S, WARMUP_S, EventDetector, detect_events,
)

SR = 44_100
TOL = 0.02  # start-time tolerance after removing padding (2 frames)
# Ends run ~30 ms late: the 1024-sample FFT window (23 ms) plus 2-frame smoothing
# keeps a loud sound's tail above threshold briefly. Covered by the 50 ms padding.
END_TOL = 0.04


def make_audio(total_s, bursts, freq=4000.0, amp=0.1, seed=0):
    """Low background noise with tone bursts at (start_s, duration_s)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 0.001, int(total_s * SR)).astype("float32")
    for start, dur in bursts:
        i, n = int(start * SR), int(dur * SR)
        t = np.arange(n) / SR
        x[i:i + n] += (amp * np.sin(2 * np.pi * freq * t)).astype("float32")
    return x


def run(audio, block_size=4096, **kwargs):
    blocks = (audio[i:i + block_size] for i in range(0, len(audio), block_size))
    return list(detect_events(blocks, SR, **kwargs))


def test_warmup_learns_floor_without_detecting():
    det = EventDetector(SR)
    audio = make_audio(WARMUP_S, [(0.1, 0.2)])  # loud burst entirely inside the warm-up
    assert det.process(audio) == []
    assert det.flush() == []
    assert det.floor_db is not None
    # The per-band floor reflects the background, not the burst: it matches a
    # detector warmed up on the same noise with no burst (median ignores the burst).
    clean = EventDetector(SR)
    clean.process(make_audio(WARMUP_S, []))
    assert np.max(np.abs(det.floor_db - clean.floor_db)) < 2.0  # burst fills 40% of warm-up: ~1 dB nudge
    # ...and it scales with the background level (10x louder noise -> +20 dB).
    loud = EventDetector(SR)
    rng = np.random.default_rng(1)
    loud.process(rng.normal(0, 0.01, int(WARMUP_S * SR)).astype("float32"))
    assert np.allclose(loud.floor_db - clean.floor_db, 20.0, atol=1.5)


def test_no_events_in_noise_only():
    assert run(make_audio(3.0, [])) == []


def test_single_burst_timing():
    start, dur = 1.003, 0.3
    events = run(make_audio(2.0, [(start, dur)], freq=3500))
    assert len(events) == 1
    ev = events[0]
    assert abs(ev.start - (start - PAD_S)) <= TOL
    assert abs(ev.end - (start + dur + PAD_S)) <= END_TOL
    assert ev.peak_db_above_floor > 30
    assert ev.sample_rate == SR


@pytest.mark.parametrize("freq", [3000.0, 5000.0])
def test_burst_frequencies_detected(freq):
    assert len(run(make_audio(2.0, [(1.0, 0.2)], freq=freq))) == 1


def test_short_gap_merges():
    gap = MERGE_GAP_S * 0.6
    events = run(make_audio(2.5, [(1.0, 0.2), (1.2 + gap, 0.2)]))
    assert len(events) == 1
    assert abs(events[0].start - (1.0 - PAD_S)) <= TOL
    assert abs(events[0].end - (1.4 + gap + PAD_S)) <= END_TOL


def test_long_gap_separates():
    events = run(make_audio(3.0, [(1.0, 0.2), (2.0, 0.2)]))  # 0.8 s gap
    assert len(events) == 2
    for ev, s in zip(events, [1.0, 2.0]):
        assert abs(ev.start - (s - PAD_S)) <= TOL
        assert abs(ev.end - (s + 0.2 + PAD_S)) <= END_TOL


def test_too_short_burst_dropped():
    assert MIN_EVENT_S > 0.005
    assert run(make_audio(2.0, [(1.0, 0.005)])) == []


def test_min_event_parameter():
    audio = make_audio(3.0, [(1.0, 0.04), (2.0, 0.2)])
    events = run(audio, min_event_s=0.1)
    assert len(events) == 1
    assert abs(events[0].start - (2.0 - PAD_S)) <= TOL


def song_like(total_s, start, dur, on=0.08, off=0.02):
    """Bursts with short gaps (like syllables): one continuous event, but with quiet moments."""
    bursts, t = [], start
    while t + on <= start + dur + 1e-9:
        bursts.append((t, on))
        t += on + off
    return make_audio(total_s, bursts)


def test_long_burst_split_into_chunks():
    events = run(song_like(14.0, 1.0, 12.0))
    assert len(events) == 3
    for ev in events:
        assert ev.duration <= MAX_EVENT_S + 1e-9
    assert events[0].duration == pytest.approx(MAX_EVENT_S)
    # Chunks are contiguous and cover the burst.
    for a, b in zip(events, events[1:]):
        assert b.start == pytest.approx(a.end)
    assert abs(events[0].start - (1.0 - PAD_S)) <= TOL
    assert abs(events[-1].end - (13.0 + PAD_S)) <= END_TOL


def test_unbroken_sound_becomes_background():
    """A sound with no pauses for MAX_EVENT_S (fan, kettle, TV) is re-learned as the
    floor instead of locking the detector on in endless 5 s events."""
    events = run(make_audio(14.0, [(1.0, 12.0)]))
    assert len(events) == 1 and events[0].duration == pytest.approx(MAX_EVENT_S)


def test_room_getting_louder_does_not_lock_detector():
    """Regression (real home recording): a 20 dB rise in background noise used to keep
    the detector on forever, hiding every call after it."""
    rng = np.random.default_rng(3)
    n = 30 * SR
    x = rng.normal(0, 0.0003, n).astype("float32")
    x[5 * SR:] *= 10  # +20 dB at t = 5 s
    t = np.arange(int(0.3 * SR)) / SR
    call = (0.05 * np.sin(2 * np.pi * (3000 + 3000 * t) * t) * np.hanning(len(t))).astype("float32")
    calls = [2.0, 12.0, 18.0, 24.0]
    for c in calls:
        x[int(c * SR):int(c * SR) + len(call)] += call
    events = run(x)
    for c in calls:
        assert any(ev.start <= c + 0.15 <= ev.end and ev.duration < 1.0 for ev in events), c


def test_flush_returns_event_in_progress():
    det = EventDetector(SR)
    audio = make_audio(1.5, [(1.0, 0.5)])  # burst runs to the end of the stream
    assert det.process(audio) == []
    events = det.flush()
    assert len(events) == 1
    assert abs(events[0].start - (1.0 - PAD_S)) <= TOL
    assert det.flush() == []


def test_block_size_independent():
    audio = np.maximum(make_audio(14.0, [(1.0, 0.3), (2.0, 0.1), (2.2, 0.1)]), song_like(14.0, 4.0, 7.0))
    a, b = run(audio, 512), run(audio, 7000)
    assert len(a) == len(b) == 4
    for p, q in zip(a, b):
        assert p.start == pytest.approx(q.start)
        assert p.end == pytest.approx(q.end)
        np.testing.assert_array_equal(p.audio, q.audio)
        assert p.peak_db_above_floor == pytest.approx(q.peak_db_above_floor)


def test_audio_length_matches_duration():
    events = run(make_audio(14.0, [(1.0, 0.3), (2.0, 0.1), (4.0, 7.0)]))
    assert events
    for ev in events:
        assert ev.audio.dtype == np.float32
        assert len(ev.audio) == pytest.approx(ev.duration * SR, abs=1)
        assert len(ev.audio) % int(round(FRAME_S * SR)) == 0


def test_event_audio_is_unfiltered_input():
    audio = make_audio(2.0, [(1.0, 0.3)])
    ev = run(audio)[0]
    i = int(round(ev.start * SR))
    np.testing.assert_array_equal(ev.audio, audio[i:i + len(ev.audio)])
