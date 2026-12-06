"""Download chicken recordings from Freesound (CC0 and CC-BY only).

Needs a free Freesound API key:
  1. Make an account at https://freesound.org and apply for a key at
     https://freesound.org/apiv2/apply (any name/description).
  2. Save the "Client secret/Api key" value to .freesound_key in the project
     folder (git ignores it), without pasting it anywhere else:
         read -s "k?Freesound key: " && echo "$k" > .freesound_key

The script searches several chicken queries (QUERIES) with a licence filter,
keeps only CC0 and CC-BY sounds (CC-BY-NC and Sampling+ are dropped again on our
side, in case the filter lets any through), skips clips longer than
MAX_DURATION_S, drops anything that isn't real chickens alone (toys, imitations,
sound effects, cooking, other animals in the recording: dataset.not_chicken),
sorts each into a clip category with
chicken_talk.dataset.categorize (title, tags, description), downloads the HQ
preview MP3 (originals need OAuth2), decodes it to 44.1 kHz mono WAV in
data/raw/freesound/ and writes metadata.csv with author, licence and URL so
CC-BY clips can be credited.

Usage:
    python scripts/fetch_freesound.py                 # up to --per-query sounds per query
    python scripts/fetch_freesound.py --per-query 300
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from chicken_talk.config import FREESOUND_DIR, FREESOUND_KEY_FILE  # noqa: E402
from chicken_talk.dataset import METADATA_COLUMNS, categorize  # noqa: E402

SEARCH_URL = "https://freesound.org/apiv2/search/"
USER_AGENT = "chicken-talk-fetcher/0.1 (open-source research script; python-urllib)"
QUERIES = ("chicken", "hen", "rooster", "rooster crowing", "chicken cluck", "hen cackle egg",
           "chicks peeping", "chicken alarm", "chicken coop", "broody hen", "hen purring")
LICENSE_FILTER = 'license:("Creative Commons 0" OR "Attribution")'
FIELDS = "id,name,tags,description,license,username,duration,previews,url"
PAGE_SIZE = 150  # API maximum
MAX_DURATION_S = 60.0
MIN_DURATION_S = 0.3
RETRIES = 4

MISSING_KEY_HELP = f"""No Freesound API key found at {FREESOUND_KEY_FILE}.

To get one (free):
  1. Make an account at https://freesound.org
  2. Apply for an API key at https://freesound.org/apiv2/apply
     (any name and description will do)
  3. Save the "Client secret/Api key" value, without pasting it anywhere else:
       read -s "k?Freesound key: " && echo "$k" > {FREESOUND_KEY_FILE}
Then run this script again."""


class MissingKey(Exception):
    pass


def read_key(path: Path = FREESOUND_KEY_FILE) -> str:
    key = path.read_text().strip() if path.exists() else ""
    if not key:
        raise MissingKey(MISSING_KEY_HELP)
    return key


def http_get(url: str, headers: dict | None = None, timeout: float = 60.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    for attempt in range(1, RETRIES + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            if e.code == 401:
                raise MissingKey("Freesound rejected the API key (HTTP 401). Check .freesound_key.") from None
            if e.code not in (429, 500, 502, 503, 504) or attempt == RETRIES:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == RETRIES:
                raise
        time.sleep(5 * attempt)
    raise RuntimeError("unreachable")


def license_kind(license_value: str) -> str | None:
    """'CC0' or 'CC-BY' for usable licences, else None.

    Freesound returns either a name ("Creative Commons 0", "Attribution",
    "Attribution NonCommercial") or a licence URL
    (http://creativecommons.org/publicdomain/zero/1.0/, .../licenses/by/4.0/,
    .../licenses/by-nc/3.0/, .../licenses/sampling+/1.0/).
    """
    s = license_value.lower()
    if "noncommercial" in s or "by-nc" in s or "sampling" in s:
        return None
    if "zero" in s or "creative commons 0" in s or "cc0" in s:
        return "CC0"
    if s.strip() == "attribution" or "/licenses/by/" in s:
        return "CC-BY"
    return None


def search_url(query: str, page: int = 1) -> str:
    params = {"query": query, "filter": LICENSE_FILTER, "fields": FIELDS,
              "page_size": str(PAGE_SIZE), "page": str(page), "sort": "score"}
    return f"{SEARCH_URL}?{urllib.parse.urlencode(params)}"


def search(query: str, key: str, limit: int, get: Callable = http_get) -> list[dict]:
    results, url = [], search_url(query)
    while url and len(results) < limit:
        d = json.loads(get(url, {"Authorization": f"Token {key}"}))
        results += d.get("results", [])
        url = d.get("next")
    return results[:limit]


def record_from_sound(sound: dict) -> dict | None:
    """Metadata row for a Freesound search result, or None if it can't be used."""
    kind = license_kind(sound.get("license", ""))
    if kind is None:
        return None
    duration = float(sound.get("duration") or 0)
    if not MIN_DURATION_S <= duration <= MAX_DURATION_S:
        return None
    preview = (sound.get("previews") or {}).get("preview-hq-mp3")
    if not preview:
        return None
    tags = " ".join(sound.get("tags") or [])
    category = categorize(sound.get("name", ""), tags, sound.get("description", ""))
    if category is None:
        return None
    return {
        "file": f"fs_{sound['id']}.wav",
        "source": "freesound",
        "id": str(sound["id"]),
        "title": sound.get("name", ""),
        "url": sound.get("url", f"https://freesound.org/s/{sound['id']}/"),
        "author": sound.get("username", ""),
        "license": f"{kind} ({sound.get('license', '')})",
        "tags": tags,
        "category": category,
        "download_url": preview,
    }


def collect(key: str, per_query: int, get: Callable = http_get) -> list[dict]:
    seen: dict[str, dict] = {}
    for q in QUERIES:
        found = search(q, key, per_query, get)
        kept = 0
        for sound in found:
            rec = record_from_sound(sound)
            if rec and rec["id"] not in seen:
                seen[rec["id"]] = rec
                kept += 1
        print(f"  '{q}': {len(found)} results, {kept} new usable", flush=True)
    return sorted(seen.values(), key=lambda r: int(r["id"]))


def write_metadata(rows: list[dict], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "metadata.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=METADATA_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def download_all(records: list[dict], directory: Path, get: Callable = http_get, force: bool = False,
                 pause_s: float = 0.2) -> list[dict]:
    from fetch_wikimedia import to_wav  # same decoder (MP3 via libsndfile)

    kept = []
    for i, rec in enumerate(records, 1):
        target = directory / rec["file"]
        if not target.exists() or force:
            try:
                to_wav(get(rec["download_url"]), target)  # previews are public CDN files, no key sent
            except Exception as e:  # one broken file shouldn't stop the rest
                print(f"  skipped {rec['id']} {rec['title']}: {e}")
                continue
            time.sleep(pause_s)
        kept.append(rec)
        if i % 50 == 0:
            print(f"  {i}/{len(records)} downloaded", flush=True)
    return kept


def main(argv: list[str] | None = None, get: Callable = http_get, key_file: Path = FREESOUND_KEY_FILE,
         out_dir: Path = FREESOUND_DIR) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-query", type=int, default=150, help="max results looked at per query")
    parser.add_argument("--force", action="store_true", help="download files again even if present")
    args = parser.parse_args(argv)
    try:
        key = read_key(key_file)
        records = collect(key, args.per_query, get)
    except MissingKey as e:
        print(e)
        return 2
    kept = download_all(records, out_dir, get, args.force)
    write_metadata(kept, out_dir)
    counts: dict[str, int] = {}
    for r in kept:
        counts[r["category"]] = counts.get(r["category"], 0) + 1
    print(f"{len(kept)} recordings in {out_dir}: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
