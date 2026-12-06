"""Project paths and audio constants."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CLIPS_DIR = DATA_DIR / "clips"

# Chick Call Dataset (Zenodo 6655837, CC-BY-4.0): 4 recordings of chicks < 12 h old,
# every call annotated as pleasure (p), distress/contact (d) or uncertain (q).
CHICK_DIR = RAW_DIR / "zenodo_chickcall" / "chickcall_dataset"

# Adult chicken recordings with weak (per-recording) labels: Freesound (CC0 / CC-BY
# only, needs an API key in .freesound_key) and Wikimedia Commons. Each source keeps
# a metadata.csv: file, source, id, title, url, author, license, tags, category.
FREESOUND_DIR = RAW_DIR / "freesound"
WIKIMEDIA_DIR = RAW_DIR / "wikimedia"
FREESOUND_KEY_FILE = PROJECT_ROOT / ".freesound_key"

PHRASES_FILE = Path(__file__).resolve().parent / "phrases.json"

SAMPLE_RATE = 44_100
# Chicken vocal energy: adult clucks/food calls ~0.3-1.5 kHz, crows ~0.5-4 kHz,
# chick peeps ~2-6 kHz. 250 Hz keeps clucks and removes room hum and handling noise.
BAND_LOW_HZ = 250
BAND_HIGH_HZ = 8_000
