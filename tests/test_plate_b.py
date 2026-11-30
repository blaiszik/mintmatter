"""Gallery plate B, file to figure: builds, ships in both modes, at the journal's exact width."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from mintfig.specs import JOURNALS

SCRIPT = Path(__file__).resolve().parents[1] / "gallery" / "plate_b_file_to_figure.py"


def _load():
    spec = importlib.util.spec_from_file_location("plate_b_file_to_figure", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.slow
def test_plate_b_ships_at_width(tmp_path: Path) -> None:
    plate = _load()
    res = plate.build(tmp_path)
    assert res["ship"] == {"explain": True, "manuscript": True}, res["blocking"]
    width = JOURNALS["nature"].resolve_width_mm("double")
    assert res["sizes_mm"]["explain"][0] == pytest.approx(width, abs=0.1)
    assert res["sizes_mm"]["manuscript"][0] == pytest.approx(width, abs=0.1)
    assert (tmp_path / "plate_b.json").exists() and (tmp_path / "plate_b_bundle" / "figure.pdf").exists()
    assert res["cross_cell_xrd"]["explain"]["status"] == "passed"
