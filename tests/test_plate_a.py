"""Gallery plate A, one spec, three surfaces: builds, ships on every surface, at the journal's and the slide's exact width."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import mintfig as mint
import pytest
from mintfig.specs import JOURNALS

import mintmatter as mm

SCRIPT = Path(__file__).resolve().parents[1] / "gallery" / "plate_a_three_surfaces.py"


def _load():
    spec = importlib.util.spec_from_file_location("plate_a_three_surfaces", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.slow
def test_plate_a_ships_at_width(tmp_path: Path) -> None:
    plate = _load()
    res = plate.build(tmp_path)
    assert res["ship"] == {"manuscript": True, "chat": True, "slide": True}, res["blocking"]
    assert res["sizes_mm"]["manuscript"][0] == pytest.approx(JOURNALS["nature"].resolve_width_mm("single"), abs=0.1)
    chat = mint.explain("w", mint.compare({"a": 1.0, "b": 2.0}), width="chat").fig.get_figwidth() * 25.4
    assert res["sizes_mm"]["chat"][0] == pytest.approx(chat, abs=0.1)  # mintfig's screen chat preset
    # The slide surface: the two-thirds region of a 16:9 slide, under the title band.
    geo = mm.slide_regions("slide_16x9")
    assert res["sizes_mm"]["slide"][0] == pytest.approx(geo["regions"]["two_thirds"]["width_mm"], abs=0.1)
    assert res["sizes_mm"]["slide"][1] <= geo["max_height_mm"] + 0.5
    assert res["slide_px"][0] == geo["regions"]["two_thirds"]["width_px"]
    assert (tmp_path / "plate_a_sheet.png").exists() and (tmp_path / "plate_a.json").exists()
