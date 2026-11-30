"""Plate H: the gallery script builds shippable explain and manuscript figures at the journal's width."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from mintfig.specs import JOURNALS

pytestmark = pytest.mark.slow

SCRIPT = Path(__file__).resolve().parents[1] / "gallery" / "plate_h_campaign.py"


def _load():
    spec = importlib.util.spec_from_file_location("plate_h_campaign", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_plate_h_ships_in_both_modes(tmp_path):
    res = _load().build(tmp_path)
    width = JOURNALS["wiley"].resolve_width_mm("double")
    assert res["explain"]["ship"], res["explain"]["issues"]
    assert res["manuscript"]["ship"], res["manuscript"]["issues"]
    assert res["manuscript"]["size_mm"][0] == pytest.approx(width, abs=0.1)
    assert res["loop"]["round_n"]["ship"] and res["loop"]["round_n1"]["ship"]
    assert (tmp_path / "plate_h.json").exists()
