"""matter.periodic_table: coverage and extremes, clipping, validation, tile simplification."""

from __future__ import annotations

import math

import mintfig as mint
import pytest

import mintmatter as mm


def _facts(panel) -> dict:
    return {f.quantity: f for f in panel.matter_facts}


def test_coverage_and_extremes() -> None:
    kw = mm.periodic_table.example()
    facts = _facts(mm.periodic_table(**kw))
    assert facts["elements_covered"].value == len(kw["values"])
    assert facts["maximum"].item == "Os" and facts["maximum"].value == 462
    assert facts["minimum"].item == "Cs" and facts["minimum"].value == 2
    assert "Os" in facts["maximum"].sentence() and "GPa" in facts["maximum"].sentence()


def test_ties_nan_and_clipping() -> None:
    panel = mm.periodic_table({"Fe": 5.0, "Co": 5.0, "Ni": math.nan, "Cu": 1.0}, vmin=2.0, vmax=4.0)
    facts = _facts(panel)
    assert facts["elements_covered"].value == 3
    assert facts["maximum"].item == "Co, Fe"
    assert facts["clipped"].value == 3
    assert panel.matter_data["clipped"] == ["Co", "Cu", "Fe"]


def test_hidden_f_block_values_are_stated() -> None:
    facts = _facts(mm.periodic_table({"La": 28.0, "Fe": 170.0}, include_f_block=False))
    assert facts["hidden"].item == "La"


@pytest.mark.parametrize(
    "over",
    [
        {"values": {"Xx": 1.0}},
        {"values": {}},
        {"values": {"Fe": "high"}},
        {"values": {"Fe": math.nan}},
        {"highlight": ["Qq"]},
        {"fmt": "%d"},
        {"vmin": 500.0, "vmax": 100.0},
    ],
)
def test_bad_input(over: dict) -> None:
    with pytest.raises(mint.ExplainError) as info:
        mm.periodic_table(**{**mm.periodic_table.example(), **over})
    assert info.value.fix_hint


def _tile_texts(exp) -> list[str]:
    return [t.get_text() for t in exp.axes["a"].texts if getattr(t, "_mintfig_heatmap_text", False)]


def test_tiles_simplify_with_column_width() -> None:
    kw = mm.periodic_table.example()
    double = _tile_texts(mint.explain("Os is stiffest", mm.periodic_table(**kw), target="nature", width="double"))
    narrow = _tile_texts(mint.explain("Os is stiffest", mm.periodic_table(**kw), target="science", width="single"))
    assert "462" in double and "Og" in double  # symbols and values
    assert "462" not in narrow and set(narrow) <= set(kw["highlight"])  # colour only, highlights named


def test_panel_is_no_taller_than_the_table() -> None:
    panel = mm.periodic_table(**mm.periodic_table.example())
    assert panel._height_mm(80.0, None, None, None) < 72.0
    assert panel._height_mm(400.0, None, None, None) == 72.0


@pytest.mark.parametrize("journal", ["aps", "wiley"])
def test_ships_at_large_type_single_columns(journal: str) -> None:
    exp = mint.explain("Os is stiffest", mm.periodic_table(**mm.periodic_table.example()), target=journal, width="single")
    assert exp.ship, exp.issues
    assert not {i["rule"] for i in exp.issues} & {"font_sizes", "text_overlaps"}
