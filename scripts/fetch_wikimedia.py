"""Download freely licensed chicken recordings from Wikimedia Commons.

Looks at the audio files in a few Commons categories (CATEGORIES), keeps those
with a public-domain or Creative Commons licence that allows redistribution
(no NC / ND), skips pronunciation recordings, music and soundscapes, sorts each
into a clip category with chicken_talk.dataset.categorize (falling back to the
Commons category: files in "Roosters crowing" are crows), and stores them as
44.1 kHz mono WAV in data/raw/wikimedia/ with a metadata.csv (author, licence,
URL) for attribution.

Most Commons chicken recordings are CC BY-SA (share-alike); their licence is
recorded so the phone build can leave them out if wanted.

Usage:
    python scripts/fetch_wikimedia.py            # skips files already downloaded
    python scripts/fetch_wikimedia.py --force    # download everything again
"""

from __future__ import annotations

import argparse
import csv
import html
import io
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from chicken_talk.config import SAMPLE_RATE, WIKIMEDIA_DIR  # noqa: E402
from chicken_talk.dataset import METADATA_COLUMNS, categorize  # noqa: E402

API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "chicken-talk-fetcher/0.1 (open-source research script; python-urllib)"
# Commons category -> clip category used when the title/description doesn't say.
CATEGORIES = {
    "Audio files of chickens": None,
    "Roosters crowing": "crow",
    "Hens": None,
    "Roosters": None,
}
# Found by searching Commons; not in the categories above.
EXTRA_FILES = ("File:Kukuriku.flac", "File:Chicks and Cock Sound.ogg")
AUDIO_MIMES = ("audio/", "application/ogg")
SKIP_WORDS = ("pronunciation", "soundscape", "columba", "pigeon", "intertitles", "music", "song by",
              "spoken", "wikipedia")
MAX_DURATION_S = 120.0  # longer files are farm soundscapes: too many other sounds for one weak label
RETRIES = 6
PAUSE_S = 3.0  # between file downloads; Commons answers 429 to fast clients
VIDEO_EXTENSIONS = (".ogv", ".webm", ".mp4")


def _get(url: str, timeout: float = 60.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(1, RETRIES + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == RETRIES:
                raise
            wait = _retry_after(e.headers.get("Retry-After") if e.headers else None, 10.0 * attempt)
        except (urllib.error.URLError, TimeoutError):
            if attempt == RETRIES:
                raise
            wait = 10.0 * attempt
        time.sleep(wait)
    raise RuntimeError("unreachable")


def _retry_after(value: str | None, default: float) -> float:
    try:
        return min(max(float(value), 1.0), 120.0) if value else default
    except ValueError:
        return default


def api(params: dict) -> dict:
    query = urllib.parse.urlencode({**params, "format": "json", "formatversion": "2"})
    return json.loads(_get(f"{API}?{query}"))


# videoinfo = imageinfo plus "derivatives": Commons' own MP3 transcodes, used when
# libsndfile can't decode the original (some older Ogg files).
INFO = {"prop": "videoinfo", "viprop": "url|mime|size|extmetadata|derivatives",
        "viextmetadatafilter": "LicenseShortName|Artist|ImageDescription|ObjectName"}


def category_pages(category: str) -> list[dict]:
    pages, cont = [], {}
    while True:
        d = api({"action": "query", "generator": "categorymembers", "gcmtitle": f"Category:{category}",
                 "gcmtype": "file", "gcmlimit": "200", **INFO, **cont})
        pages += d.get("query", {}).get("pages", [])
        if "continue" not in d:
            return pages
        cont = d["continue"]


def title_pages(titles: tuple[str, ...]) -> list[dict]:
    if not titles:
        return []
    return api({"action": "query", "titles": "|".join(titles), **INFO}).get("query", {}).get("pages", [])


def strip_html(text: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", text or "")).strip()


def license_ok(short_name: str) -> bool:
    """Public domain / CC0 / CC BY / CC BY-SA. Not NC, ND, GFDL-only or unknown."""
    s = short_name.lower().replace("-", " ")
    if not s or " nc" in s or " nd" in s or "noncommercial" in s or "noderiv" in s:
        return False
    return s.startswith(("public domain", "pd", "cc0", "cc by", "cc zero")) or "public domain" in s


def record_from_page(page: dict, hint: str | None) -> dict | None:
    """Metadata row for a Commons file page, or None if it isn't a usable chicken recording."""
    info = (page.get("videoinfo") or page.get("imageinfo") or [{}])[0]
    mime = info.get("mime", "")
    if not mime.startswith(AUDIO_MIMES) or page["title"].lower().endswith(VIDEO_EXTENSIONS):
        return None
    meta = info.get("extmetadata", {})
    value = lambda k: strip_html(meta.get(k, {}).get("value", ""))  # noqa: E731
    title = page["title"].removeprefix("File:")
    description = value("ImageDescription")
    text = f"{title} {description}".lower()
    if any(w in text for w in SKIP_WORDS):
        return None
    if float(info.get("duration") or 0) > MAX_DURATION_S:
        return None
    lic = value("LicenseShortName")
    if not license_ok(lic):
        return None
    name = Path(title).stem
    category = categorize(name, "", description)
    if hint and category in (None, "cluck"):
        category = hint
    if category is None:
        return None
    return {
        "file": re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_")[:80] + ".wav",
        "source": "wikimedia",
        "id": str(page.get("pageid", "")),
        "title": title,
        "url": info.get("descriptionurl") or f"https://commons.wikimedia.org/wiki/{urllib.parse.quote(page['title'])}",
        "author": value("Artist"),
        "license": lic,
        "tags": "",
        "category": category,
        "download_url": info.get("url", ""),
        "fallback_urls": [d["src"] for d in info.get("derivatives", []) if d.get("type") == "audio/mpeg"],
    }


def to_wav(data: bytes, target: Path, sr: int = SAMPLE_RATE) -> float:
    """Decode audio bytes, mix to mono, resample to sr and write 16-bit WAV. Returns duration (s)."""
    audio, in_sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if in_sr != sr:
        g = np.gcd(int(in_sr), sr)
        audio = resample_poly(audio, sr // g, int(in_sr) // g).astype("float32")
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 1.0:
        audio /= peak
    target.parent.mkdir(parents=True, exist_ok=True)
    sf.write(target, audio, sr, subtype="PCM_16")
    return audio.size / sr


def write_metadata(rows: list[dict], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "metadata.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=METADATA_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def collect() -> list[dict]:
    seen: dict[str, dict] = {}
    for category, hint in CATEGORIES.items():
        for page in category_pages(category):
            rec = record_from_page(page, hint)
            if rec and rec["id"] not in seen:
                seen[rec["id"]] = rec
    for page in title_pages(EXTRA_FILES):
        rec = record_from_page(page, None)
        if rec and rec["id"] not in seen:
            seen[rec["id"]] = rec
    return unique_files(list(seen.values()))


def unique_files(records: list[dict]) -> list[dict]:
    """Give records whose WAV names collide (e.g. "X.ogg" and "X.oga") their page id as a suffix."""
    counts: dict[str, int] = {}
    for r in records:
        counts[r["file"]] = counts.get(r["file"], 0) + 1
    for r in records:
        if counts[r["file"]] > 1:
            r["file"] = f"{Path(r['file']).stem}_{r['id']}.wav"
    return sorted(records, key=lambda r: r["file"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="download files again even if present")
    args = parser.parse_args()

    records = collect()
    kept = []
    for rec in records:
        target = WIKIMEDIA_DIR / rec["file"]
        if target.exists() and not args.force:
            kept.append(rec)
            continue
        seconds, error = None, None
        for url in [rec["download_url"], *rec.get("fallback_urls", [])]:
            try:
                seconds = to_wav(_get(url, timeout=120), target)
                break
            except Exception as e:  # undecodable original: try Commons' MP3 transcode
                error = e
            finally:
                time.sleep(PAUSE_S)  # be polite to Commons
        if seconds is None:
            print(f"  skipped {rec['title']}: {error}")
            continue
        print(f"  {rec['category']:14} {seconds:6.1f} s  {rec['license']:14} {rec['title']}", flush=True)
        kept.append(rec)
    write_metadata(kept, WIKIMEDIA_DIR)
    print(f"{len(kept)} recordings in {WIKIMEDIA_DIR.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
