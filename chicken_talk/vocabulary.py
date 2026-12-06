"""The English phrase vocabulary (chicken_talk/phrases.json)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .config import PHRASES_FILE


@dataclass(frozen=True)
class Phrase:
    id: str
    english: str
    vocalization: str
    producer: str
    evidence: str
    playback_caution: bool
    notes: str = field(default="")
    warning: str = field(default="")
    recognition: str = field(default="")
    sources: tuple[str, ...] = field(default=())


def load_phrases(path: Path = PHRASES_FILE) -> dict[str, Phrase]:
    data = json.loads(path.read_text())
    return {p["id"]: Phrase(**{**p, "sources": tuple(p.get("sources", ()))}) for p in data["phrases"]}
