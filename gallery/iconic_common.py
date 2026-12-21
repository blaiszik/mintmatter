"""Loaders shared by plates R and S: vendored snapshots in, checked posters out."""

from __future__ import annotations

import csv
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

GALLERY = Path(__file__).resolve().parent
DATA = GALLERY / "data" / "iconic"
BLUE, RED, GREEN, OCHRE = "#2C5A87", "#A00000", "#3F9C78", "#D08A1E"


@lru_cache(maxsize=1)
def manifest() -> dict[str, Any]:
    return json.loads((DATA / "MANIFEST.json").read_text(encoding="utf-8"))["files"]


def rows(name: str) -> list[dict[str, str]]:
    with (DATA / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def molecules(name: str) -> list[dict[str, Any]]:
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def credit(name: str) -> str:
    entry = manifest()[name]
    return f"{entry['credit']}; retrieved {entry['retrieved_at']}"


def ship(card: Any, folder: str, stem: str) -> dict[str, Any]:
    """Save ``output/<folder>/<stem>.png``; refuse a poster with any open issue."""
    summary = card.summary()
    assert summary["ship"] and not summary["issues"], f"{stem}: {summary['issues']}"
    out = GALLERY / "output" / folder
    out.mkdir(parents=True, exist_ok=True)
    saved = card.save(out / f"{stem}.png")
    plt.close(card.fig)
    print(f"OK  {folder}/{stem}.png  {saved['pixels']}")
    return saved
