import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from chicken_talk.capture import Event
from chicken_talk.soundbank import attribution, build_clip_bank, load_index, summarize

SR = 44_100


def _tone(audio, start, dur, freq, amp):
    t = np.arange(int(dur * SR)) / SR
    audio[int(start * SR):int(start * SR) + t.size] += amp * np.sin(2 * np.pi * freq * t)


def _chick_dir(tmp_path):
    """One 3 s stereo chick recording: distress peep, pleasure peep 0.03 s later, an uncertain call."""
    rng = np.random.default_rng(0)
    audio = rng.normal(0, 0.001, 3 * SR).astype("float32")
    audio += 0.02 * np.sin(2 * np.pi * 300 * np.arange(audio.size) / SR).astype("float32")  # low brooder hum
    _tone(audio, 0.5, 0.3, 3500, 0.3)
    _tone(audio, 0.83, 0.15, 3000, 0.1)
    _tone(audio, 2.0, 0.15, 3000, 0.1)
    d = tmp_path / "chick"
    d.mkdir()
    sf.write(d / "rec.wav", np.stack([audio, audio], axis=1), SR)
    pd.DataFrame({"time": [0.5, 0.8, 0.83, 0.98, 2.0, 2.15], "anno": ["d", "d", "p", "p", "q", "q"]}).to_csv(
        d / "rec.csv", index=False)
    return d


def _adult(tmp_path):
    """One crow recording with a 2 s crow and a short cluck; fake detector finds both."""
    audio = np.random.default_rng(1).normal(0, 0.001, 5 * SR).astype("float32")
    _tone(audio, 0.5, 2.0, 800, 0.3)
    _tone(audio, 3.5, 0.2, 500, 0.2)
    d = tmp_path / "fs"
    d.mkdir()
    sf.write(d / "fs_1.wav", audio, SR)
    meta = pd.DataFrame([dict(file="fs_1.wav", source="freesound", id="1", title="Rooster crowing", url="u",
                              author="someone", license="CC0", tags="", category="crow", path=str(d / "fs_1.wav"))])

    def detect(blocks, sr):
        list(blocks)
        return [Event(0.45, 2.55, np.zeros(1), sr, 0.0), Event(3.45, 3.75, np.zeros(1), sr, 0.0)]

    return meta, detect


def test_chick_clips(tmp_path):
    out = tmp_path / "clips"
    empty = pd.DataFrame(columns=["path", "category"])
    index = build_clip_bank(_chick_dir(tmp_path), empty, out, progress=False)

    assert sorted(index["category"]) == ["chick_distress", "chick_pleasure"]  # q skipped
    d = index.set_index("category")
    # distress is padded by PAD_S at the start, but only to the midpoint (0.815) before the pleasure call
    assert d.loc["chick_distress", "duration"] == pytest.approx(0.3 + 0.02 + 0.015, abs=2e-3)
    assert d.loc["chick_distress", "gap_after"] != d.loc["chick_distress", "gap_after"]  # next call differs: NaN
    assert (index["snr_db"] > 25).all()  # SNR in 2-8 kHz ignores the low hum
    assert set(index["license"]) == {"CC-BY-4.0"}
    assert set(index["classifier_label"]) == {"chick_distress", "chick_pleasure"}
    for row in index.itertuples():
        clip, sr = sf.read(out / row.clip_path)
        assert sr == SR and clip.ndim == 1
        assert abs(clip[0]) < 1e-3 and abs(clip[-1]) < 1e-3  # faded edges
    pd.testing.assert_frame_equal(load_index(out), index)
    assert summarize(index).loc["chick_distress", "clips"] == 1


def test_adult_events_filtered_by_category_duration(tmp_path):
    meta, detect = _adult(tmp_path)
    out = tmp_path / "clips"
    index = build_clip_bank(tmp_path / "none", meta, out, progress=False, detect=detect)
    assert list(index["category"]) == ["crow"]  # the 0.3 s cluck is too short for a crow
    row = index.iloc[0]
    assert row["duration"] == pytest.approx(2.1, abs=1e-3)
    assert row["classifier_label"] == "crow" and row["author"] == "someone"
    assert row["snr_db"] > 30
    assert attribution(index).iloc[0]["license"] == "CC0"


def test_no_sources_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="fetch_zenodo"):
        build_clip_bank(tmp_path / "none", pd.DataFrame(columns=["path"]), tmp_path / "clips", progress=False)


def test_rebuild_requires_force(tmp_path):
    chick = _chick_dir(tmp_path)
    out = tmp_path / "clips"
    empty = pd.DataFrame(columns=["path", "category"])
    build_clip_bank(chick, empty, out, progress=False)
    stray = out / "chick_distress" / "stale.wav"
    stray.write_bytes(b"")

    build_clip_bank(chick, empty, out, progress=False)  # no-op: index exists
    assert stray.exists()
    build_clip_bank(chick, empty, out, force=True, progress=False)
    assert not stray.exists()
