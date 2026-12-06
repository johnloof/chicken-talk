"""Fetch scripts, with all network access replaced by fakes."""

import io
import json
import sys
import urllib.error
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))

import fetch_freesound as fs  # noqa: E402
import fetch_wikimedia as wm  # noqa: E402
import fetch_zenodo as zen  # noqa: E402


def _wav_bytes(sr=48_000, seconds=1.0, channels=2, fmt="WAV"):
    t = np.arange(int(sr * seconds)) / sr
    x = np.stack([0.1 * np.sin(2 * np.pi * 1000 * t)] * channels, axis=1)
    buf = io.BytesIO()
    sf.write(buf, x, sr, format=fmt)
    return buf.getvalue()


# -- Freesound -------------------------------------------------------------------------

def _sound(i, name="Rooster crowing", license_="http://creativecommons.org/publicdomain/zero/1.0/",
           duration=5.0, tags=("rooster",)):
    return {"id": i, "name": name, "tags": list(tags), "description": "", "license": license_,
            "username": f"user{i}", "duration": duration, "url": f"https://freesound.org/s/{i}/",
            "previews": {"preview-hq-mp3": f"https://cdn.freesound.org/previews/{i}-hq.mp3"}}


@pytest.mark.parametrize("value,kind", [
    ("Creative Commons 0", "CC0"),
    ("http://creativecommons.org/publicdomain/zero/1.0/", "CC0"),
    ("Attribution", "CC-BY"),
    ("https://creativecommons.org/licenses/by/4.0/", "CC-BY"),
    ("Attribution NonCommercial", None),
    ("http://creativecommons.org/licenses/by-nc/3.0/", None),
    ("http://creativecommons.org/licenses/sampling+/1.0/", None),
    ("", None),
])
def test_license_kind(value, kind):
    assert fs.license_kind(value) == kind


def test_record_filters():
    assert fs.record_from_sound(_sound(1))["category"] == "crow"
    assert fs.record_from_sound(_sound(2, license_="Attribution NonCommercial")) is None
    assert fs.record_from_sound(_sound(3, duration=120.0)) is None
    assert fs.record_from_sound(_sound(4, name="Door slam", tags=("door",))) is None
    assert fs.record_from_sound(_sound(6, name="Chicken Scream - Roar", tags=("chicken", "dinosaur"))) is None
    pig = _sound(7, name="Hens", tags=("hen",))
    pig["description"] = "hens clucking, pigs in the background"
    assert fs.record_from_sound(pig) is None
    rec = fs.record_from_sound(_sound(5, name="Hen", tags=("cackle", "egg")))
    assert rec["category"] == "cackle" and rec["license"].startswith("CC0") and rec["file"] == "fs_5.wav"


def test_missing_key_prints_instructions(tmp_path, capsys):
    rc = fs.main([], get=lambda *a, **k: pytest.fail("no network without a key"),
                 key_file=tmp_path / ".freesound_key", out_dir=tmp_path / "out")
    assert rc == 2
    out = capsys.readouterr().out
    assert "freesound.org/apiv2/apply" in out and ".freesound_key" in out


def test_main_with_fake_api(tmp_path, capsys):
    key_file = tmp_path / ".freesound_key"
    key_file.write_text("SECRET123\n")
    calls = []
    pages = {
        "page1": {"count": 3, "next": "page2", "results": [_sound(1), _sound(2, license_="Attribution NonCommercial")]},
        "page2": {"count": 3, "next": None, "results": [_sound(3, name="Hens clucking", tags=("hen",))]},
    }

    def fake_get(url, headers=None, timeout=60.0):
        calls.append((url, headers))
        if url.startswith(fs.SEARCH_URL):
            assert headers == {"Authorization": "Token SECRET123"}
            assert "token=" not in url  # the key travels in a header, never in a logged URL
            return json.dumps(pages["page1"]).encode()
        if url == "page2":
            return json.dumps(pages["page2"]).encode()
        assert headers is None  # previews are public: the key isn't sent to the CDN
        return _wav_bytes()

    monkey_queries = ("chicken",)
    old = fs.QUERIES
    fs.QUERIES = monkey_queries
    try:
        rc = fs.main(["--per-query", "10"], get=fake_get, key_file=key_file, out_dir=tmp_path / "out")
    finally:
        fs.QUERIES = old
    assert rc == 0
    meta = pd.read_csv(tmp_path / "out" / "metadata.csv", dtype=str)
    assert meta["id"].tolist() == ["1", "3"]
    assert meta["category"].tolist() == ["crow", "cluck"]
    assert list(meta.columns) == fs.METADATA_COLUMNS
    audio, sr = sf.read(tmp_path / "out" / "fs_1.wav")
    assert sr == 44_100 and audio.ndim == 1
    assert "SECRET123" not in capsys.readouterr().out


def test_bad_key_is_reported(tmp_path, monkeypatch):
    def raise_401(req, timeout=60.0):
        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", None, None)

    monkeypatch.setattr(fs.urllib.request, "urlopen", raise_401)
    with pytest.raises(fs.MissingKey, match="401"):
        fs.http_get("https://freesound.org/apiv2/search/?query=x", {"Authorization": "Token x"})


# -- Wikimedia -------------------------------------------------------------------------

def _page(pid, title, license_="CC BY-SA 4.0", mime="application/ogg", description="", duration=5.0,
          derivatives=()):
    return {"pageid": pid, "title": f"File:{title}", "videoinfo": [{
        "mime": mime, "duration": duration, "url": f"https://upload.example/{pid}",
        "descriptionurl": f"https://commons.wikimedia.org/wiki/File:{pid}",
        "derivatives": [{"src": d, "type": "audio/mpeg"} for d in derivatives],
        "extmetadata": {"LicenseShortName": {"value": license_}, "Artist": {"value": "<a href='x'>Some One</a>"},
                        "ImageDescription": {"value": description}}}]}


@pytest.mark.parametrize("value,ok", [
    ("CC BY-SA 4.0", True), ("CC BY 3.0", True), ("CC0", True), ("Public domain", True), ("PD-author", True),
    ("CC BY-NC-SA 2.0", False), ("CC BY-ND 4.0", False), ("GFDL", False), ("", False),
])
def test_license_ok(value, ok):
    assert wm.license_ok(value) is ok


def test_record_from_page():
    rec = wm.record_from_page(_page(1, "Rooster crowing.ogg"), None)
    assert rec["category"] == "crow" and rec["author"] == "Some One" and rec["file"] == "Rooster_crowing.wav"
    assert wm.record_from_page(_page(2, "Hen.ogg", license_="CC BY-NC 4.0"), None) is None
    assert wm.record_from_page(_page(3, "De-Hahn2.ogg", description="Pronunciation recording of Hahn"), None) is None
    assert wm.record_from_page(_page(4, "Rooster.png", mime="image/png"), None) is None
    assert wm.record_from_page(_page(5, "Rooster crowing small.ogv"), None) is None  # video
    # Commons category hint when the title doesn't say (non-English title)
    assert wm.record_from_page(_page(6, "Kykyryký.ogg"), "crow")["category"] == "crow"
    assert wm.record_from_page(_page(7, "Kykyryký.ogg"), None) is None
    assert wm.record_from_page(_page(8, "Hen.ogg", derivatives=("https://x/t.mp3",)), None)["fallback_urls"] == [
        "https://x/t.mp3"]


def test_unique_files():
    recs = [{"file": "Rooster_crowing.wav", "id": "1"}, {"file": "Rooster_crowing.wav", "id": "2"},
            {"file": "Hen.wav", "id": "3"}]
    assert [r["file"] for r in wm.unique_files(recs)] == ["Hen.wav", "Rooster_crowing_1.wav",
                                                          "Rooster_crowing_2.wav"]


def test_to_wav_resamples_to_mono_44k(tmp_path):
    seconds = wm.to_wav(_wav_bytes(sr=48_000, seconds=0.5), tmp_path / "x.wav")
    audio, sr = sf.read(tmp_path / "x.wav")
    assert sr == 44_100 and audio.ndim == 1
    assert seconds == pytest.approx(0.5, abs=1e-3)
    flac = wm.to_wav(_wav_bytes(sr=22_050, seconds=0.25, channels=1, fmt="FLAC"), tmp_path / "y.wav")
    assert flac == pytest.approx(0.25, abs=1e-3)


# -- Zenodo ----------------------------------------------------------------------------

def test_zenodo_already_present(tmp_path):
    for i in range(zen.EXPECTED_RECORDINGS):
        (tmp_path / f"r{i}.wav").write_bytes(b"")
        (tmp_path / f"r{i}.csv").write_text("time,anno\n")
    assert zen.already_present(tmp_path)
    (tmp_path / "r0.csv").unlink()
    assert not zen.already_present(tmp_path)


def test_zenodo_retries_on_504():
    attempts, waits = [], []

    def flaky():
        attempts.append(1)
        if len(attempts) < 3:
            raise urllib.error.HTTPError("u", 504, "Gateway Time-out", None, None)
        return "ok"

    assert zen.with_retries(flaky, sleep=waits.append, wait_s=1.0) == "ok"
    assert len(attempts) == 3 and waits == [1.0, 1.0]


def test_zenodo_does_not_retry_404():
    def missing():
        raise urllib.error.HTTPError("u", 404, "Not Found", None, None)

    with pytest.raises(urllib.error.HTTPError):
        zen.with_retries(missing, sleep=lambda s: pytest.fail("should not retry"))
