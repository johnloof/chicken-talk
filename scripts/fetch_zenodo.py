"""Download and extract the Chick Call Dataset (Zenodo record 6655837, CC-BY-4.0).

Four ~11-minute recordings of chicks under 12 hours old, every call annotated as
pleasure (p), distress/contact (d) or uncertain (q).
https://zenodo.org/records/6655837

Usage:
    python scripts/fetch_zenodo.py

Files land in data/raw/zenodo_chickcall/chickcall_dataset/. If the audio and
annotations are already there, nothing is downloaded. Downloads resume if
interrupted, are retried when Zenodo is busy (it sometimes answers 504), and are
verified against Zenodo's MD5 checksum before extraction.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

RECORD_ID = "6655837"
API_URL = f"https://zenodo.org/api/records/{RECORD_ID}"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEST = PROJECT_ROOT / "data" / "raw" / "zenodo_chickcall"
DATASET_DIR = DEST / "chickcall_dataset"
EXPECTED_RECORDINGS = 4
RETRIES = 6
RETRY_WAIT_S = 20.0
CHUNK = 1 << 20  # 1 MiB


def with_retries(fn, *args, retries: int = RETRIES, wait_s: float = RETRY_WAIT_S, sleep=time.sleep):
    """Call fn(*args), retrying on network errors and 5xx answers (Zenodo is sometimes overloaded)."""
    for attempt in range(1, retries + 1):
        try:
            return fn(*args)
        except urllib.error.HTTPError as e:
            if e.code < 500 or attempt == retries:
                raise
            print(f"  Zenodo answered {e.code}; retrying in {wait_s:.0f} s ({attempt}/{retries})", flush=True)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt == retries:
                raise
            print(f"  network error ({e}); retrying in {wait_s:.0f} s ({attempt}/{retries})", flush=True)
        sleep(wait_s)


def already_present(directory: Path = DATASET_DIR) -> bool:
    """True when every recording has its annotation CSV next to it."""
    waves = sorted(directory.glob("*.wav"))
    return len(waves) >= EXPECTED_RECORDINGS and all(w.with_suffix(".csv").exists() for w in waves)


def fetch_file_list() -> list[dict]:
    with urllib.request.urlopen(API_URL, timeout=30) as resp:
        record = json.load(resp)
    return [
        {
            "name": f["key"],
            "size": f["size"],
            "md5": f["checksum"].removeprefix("md5:"),
            "url": f["links"]["self"],
        }
        for f in record["files"]
    ]


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        while chunk := fh.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, target: Path, size: int) -> None:
    """Download url to target, resuming a partial file if present."""
    part = target.with_suffix(target.suffix + ".part")
    have = part.stat().st_size if part.exists() else 0
    if have >= size:
        part.rename(target)
        return

    req = urllib.request.Request(url)
    if have:
        req.add_header("Range", f"bytes={have}-")
    with urllib.request.urlopen(req, timeout=60) as resp:
        if have and resp.status != 206:  # server ignored Range; start over
            have = 0
        mode = "ab" if have else "wb"
        with part.open(mode) as out:
            done = have
            last_pct = -1
            while chunk := resp.read(CHUNK):
                out.write(chunk)
                done += len(chunk)
                pct = done * 100 // size
                if pct != last_pct and pct % 5 == 0:
                    print(f"  {target.name}: {pct}% ({done / 1e6:.0f}/{size / 1e6:.0f} MB)", flush=True)
                    last_pct = pct
    part.rename(target)


def extract(zip_path: Path, dest: Path) -> None:
    dest_resolved = dest.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            # Guard against path traversal in archive member names.
            if not (dest / member).resolve().is_relative_to(dest_resolved):
                raise RuntimeError(f"Unsafe path in archive: {member}")
        zf.extractall(dest)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--keep-zips", action="store_true", help="keep the zip file after extraction")
    args = parser.parse_args()

    if already_present():
        print(f"Chick Call Dataset already in {DATASET_DIR.relative_to(PROJECT_ROOT)}, skipping")
        return 0

    DEST.mkdir(parents=True, exist_ok=True)
    for f in with_retries(fetch_file_list):
        zip_path = DEST / f["name"]
        if not zip_path.exists():
            print(f"Downloading {f['name']} ({f['size'] / 1e6:.1f} MB)")
            with_retries(download, f["url"], zip_path, f["size"])

        print(f"Verifying {f['name']}")
        actual = md5sum(zip_path)
        if actual != f["md5"]:
            zip_path.unlink()
            print(f"Checksum mismatch for {f['name']} (got {actual}, expected {f['md5']}); deleted, re-run to retry")
            return 1

        print(f"Extracting {f['name']}")
        extract(zip_path, DEST)
        if not args.keep_zips:
            zip_path.unlink()

    if not already_present():
        print(f"Extraction finished but {DATASET_DIR} doesn't hold {EXPECTED_RECORDINGS} wav+csv pairs")
        return 1
    print(f"Done. Data in {DATASET_DIR.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
