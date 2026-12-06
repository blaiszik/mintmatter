"""Gallery plate O, physics measurements: builds, ships, round-trips its specs, keeps one-line headers."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import mintfig as mint
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "gallery" / "plate_o_physics.py"


def _load():
    spec = importlib.util.spec_from_file_location("plate_o_physics", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.slow
def test_plate_o_ships(tmp_path: Path) -> None:
    plate = _load()
    res = plate.build(tmp_path)
    for key in ("prl_explain", "prl_manuscript", "corner_obsidian"):
        assert res[key]["ship"], res[key]["issues"]
        assert not [i for i in res[key]["issues"] if i.get("rule") == "claim_number_mismatch"]
        assert Path(res[key]["path"]).stat().st_size > 0
    assert res["prl_explain"]["size_mm"][0] == pytest.approx(res["prl_manuscript"]["size_mm"][0], abs=0.1)
    w, h = res["corner_obsidian"]["size_mm"]
    assert 0.75 <= w / h <= 1.25, "the posterior card is near-square"
    for stem in ("plate_o_prl_explain", "plate_o_corner_obsidian"):
        spec = json.loads((tmp_path / f"{stem}.spec.json").read_text("utf-8"))
        assert mint.load(spec).panels
    caption = (tmp_path / "caption.txt").read_text("utf-8")
    assert all(f"({k})" in caption for k in "abcd") and "Garwood" in caption


def test_plate_o_headers_are_short() -> None:
    plate = _load()
    panels = plate.prl_panels()
    assert not re.search(r"\d", plate.PLATE_TAKEAWAY), "a plate of independent panels claims no number"
    for p in panels:
        assert len(p.measure_note or "") <= 45, p.measure_note
    assert {p.kind for p in panels} == {"matter.arpes", "matter.hysteresis", "matter.hist_ratio", "matter.bloch"}
