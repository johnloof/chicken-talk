"""Loaders for the chicken sound sources.

1. Chick Call Dataset (Zenodo 6655837, CC-BY-4.0), data/raw/zenodo_chickcall/.
   Four ~11-minute stereo recordings of chicks under 12 h old. Each CSV has
   columns time,anno and lists every call as two rows with the same label: its
   onset, then its offset. Labels: p = pleasure, d = distress/contact,
   q = uncertain.

2. Adult recordings with one weak label per recording: Freesound (CC0 / CC-BY)
   and Wikimedia Commons. Each source folder has a metadata.csv
   (see METADATA_COLUMNS); `category` comes from categorize() applied to the
   recording's title, tags and description. A recording labelled "crow" can
   still contain clucks between the crows, so these labels are weak; classify.py
   and soundbank.py filter events by plausible duration per category.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from .config import CHICK_DIR, FREESOUND_DIR, WIKIMEDIA_DIR

CHICK_LABELS = {"p": "chick_pleasure", "d": "chick_distress", "q": "chick_uncertain"}

METADATA_COLUMNS = ["file", "source", "id", "title", "url", "author", "license", "tags", "category"]
ADULT_SOURCES = {"freesound": FREESOUND_DIR, "wikimedia": WIKIMEDIA_DIR}

# Clip categories (the "vocalization" field of phrases.json). Order matters in
# categorize(): the first matching rule wins, most specific first. A key matches
# whole words; a trailing * matches any word starting with it ("cackl*" matches
# "cackle", "cackling"). Hyphens and underscores count as spaces.
CATEGORY_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("aerial_alarm", ("aerial alarm", "hawk alarm", "raptor*")),
    ("ground_alarm", ("ground alarm", "predator alarm", "fox alarm")),
    ("distress_squawk", ("distress", "squawk*", "screaming chicken", "scream*", "caught")),
    ("food_call", ("food call*", "tidbit*", "foodcall*")),
    ("contentment_trill", ("purr*", "trill*", "contented")),
    ("gakel", ("gakel*", "frustrat*")),
    ("brooding_cluck", ("brood*", "mother hen", "hen with chicks", "hen and chicks", "mama hen")),
    ("chick_peep", ("chick", "chicks", "peep*", "baby chicken*", "poult*")),
    ("cackle", ("egg song", "egg laying", "laying", "laid an egg", "cackl*", "egg", "eggs")),
    ("crow", ("crow", "crows", "crowing", "cock a doodle*", "cockadoodle*", "kikeriki", "cockerel*")),
    ("alarm", ("alarm*", "alert", "panic*", "scared", "fright*")),
    ("cluck", ("cluck*", "hen", "hens", "chicken", "chickens", "poultry", "farmyard", "coop", "henhouse")),
    # A recording only described as a rooster is most often crowing.
    ("crow", ("rooster", "roosters", "cock", "kukuriku", "kikiriki", "chantecler")),
]
# Categories the classifier is trained on (adult categories collapse into these).
CLASSIFIER_LABEL = {
    "chick_distress": "chick_distress",
    "chick_pleasure": "chick_pleasure",
    "crow": "crow",
    "cackle": "cackle",
    "aerial_alarm": "alarm",
    "ground_alarm": "alarm",
    "distress_squawk": "alarm",
    "alarm": "alarm",
    "cluck": "cluck",
    "food_call": "cluck",
    "contentment_trill": "cluck",
    "gakel": "cluck",
    "brooding_cluck": "cluck",
}


def _words(text: str) -> str:
    return " " + " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split()) + " "


def _matches(key: str, words: str) -> bool:
    if key.endswith("*"):
        return f" {key[:-1]}" in words
    return f" {key} " in words


def categorize(title: str, tags: str = "", description: str = "") -> str | None:
    """Clip category for a recording from its title, tags and description, or None.

    Title and tags are checked before the description, so a clip titled
    "Rooster crowing" stays "crow" even if the description mentions hens.
    """
    for text in (title + " " + tags, description):
        words = _words(text)
        for category, keys in CATEGORY_RULES:
            if any(_matches(k, words) for k in keys):
                return category
    return None


def chick_annotations(directory: Path = CHICK_DIR) -> pd.DataFrame:
    """All chick calls: wave, start, end, label (chick_pleasure / chick_distress / chick_uncertain), duration."""
    files = sorted(directory.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No chick annotations in {directory}. Run scripts/fetch_zenodo.py first.")
    frames = []
    for f in files:
        d = pd.read_csv(f)
        on, off = d.iloc[0::2].reset_index(drop=True), d.iloc[1::2].reset_index(drop=True)
        if len(on) != len(off) or (on["anno"].values != off["anno"].values).any():
            raise ValueError(f"{f.name}: expected onset/offset row pairs with matching labels")
        frames.append(pd.DataFrame({
            "wave": f.with_suffix(".wav").name,
            "start": on["time"].astype(float),
            "end": off["time"].astype(float),
            "label": on["anno"].map(CHICK_LABELS),
        }))
    df = pd.concat(frames, ignore_index=True)
    df["duration"] = df["end"] - df["start"]
    return df


def adult_recordings(sources: dict[str, Path] | None = None) -> pd.DataFrame:
    """Metadata of every downloaded adult recording that has a category, with a `path` column."""
    frames = []
    for name, directory in (sources or ADULT_SOURCES).items():
        meta = directory / "metadata.csv"
        if not meta.exists():
            continue
        df = pd.read_csv(meta, dtype=str).fillna("")
        df["path"] = [str(directory / f) for f in df["file"]]
        frames.append(df[df["category"] != ""])
    if not frames:
        return pd.DataFrame(columns=METADATA_COLUMNS + ["path"])
    return pd.concat(frames, ignore_index=True)
