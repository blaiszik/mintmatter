"""matter.parity: error metrics against their definitions, NaN pairs, narrow simplification."""

from __future__ import annotations

import mintfig as mint
import numpy as np
import pytest

import mintmatter as mm


def _facts(panel) -> dict:
    return {f.quantity: f for f in panel.matter_facts}


def test_metrics_match_their_definitions() -> None:
    kw = mm.parity.example()
    yt, yp = np.asarray(kw["y_true"]), np.asarray(kw["y_pred"])
    err = (yp - yt) * 1000.0
    facts = _facts(mm.parity(**kw))
    assert facts["n_points"].value == len(yt)
    assert facts["mae"].value == pytest.approx(np.mean(np.abs(err)), abs=1e-3)
    assert facts["rmse"].value == pytest.approx(np.sqrt(np.mean(err**2)), abs=1e-3)
    r2 = 1 - np.sum((yp - yt) ** 2) / np.sum((yt - yt.mean()) ** 2)
    assert facts["r2"].value == pytest.approx(r2, abs=1e-5)
    assert facts["max_abs_error"].value == pytest.approx(np.max(np.abs(err)), abs=1e-3)
    assert facts["mae"].unit == "meV/Å"


def test_nan_pairs_are_left_out_and_counted() -> None:
    yt = [0.0, 1.0, 2.0, float("nan"), 4.0]
    yp = [0.1, 0.9, 2.2, 3.0, float("nan")]
    panel = mm.parity(yt, yp, error_scale=1.0, error_unit="eV/Å")
    facts = _facts(panel)
    assert facts["n_points"].value == 3
    assert facts["mae"].value == pytest.approx((0.1 + 0.1 + 0.2) / 3, abs=1e-6)
    assert "2 with NaN left out" in facts["mae"].method


def test_constant_reference_has_no_r2() -> None:
    assert "r2" not in _facts(mm.parity([1.0, 1.0, 1.0], [1.1, 0.9, 1.0]))


@pytest.mark.parametrize(
    "over",
    [
        {"y_pred": [1.0, 2.0]},
        {"y_true": [float("nan")] * 600},
        {"error_scale": 0.0},
        {"gridsize": 1},
        {"xlabel": 3},
    ],
)
def test_bad_input(over: dict) -> None:
    with pytest.raises(mint.ExplainError) as info:
        mm.parity(**{**mm.parity.example(), **over})
    assert info.value.fix_hint


def test_square_axes_and_narrow_cell_drops_the_inset() -> None:
    wide = mint.explain("MAE 19 meV/Å", mm.parity(**mm.parity.example()), target="nature", width="single")
    narrow = mint.explain("MAE 19 meV/Å", mm.parity(**mm.parity.example()), target="science", width="single")
    assert wide.axes["a"].get_aspect() == 1.0
    assert len(wide.axes["a"].child_axes) == 2  # colour bar and error inset
    assert len(narrow.axes["a"].child_axes) == 1  # colour bar only
    assert wide.axes["a"]._mintmatter.data["aspect_equal"] is True


@pytest.mark.parametrize("journal", ["aps", "wiley"])
def test_ships_at_large_type_single_columns(journal: str) -> None:
    exp = mint.explain("MAE 19 meV/Å", mm.parity(**mm.parity.example()), target=journal, width="single")
    assert exp.ship, exp.issues
    assert not {i["rule"] for i in exp.issues} & {"font_sizes", "text_overlaps"}


def test_split_is_named_in_the_measure_line() -> None:
    panel = mm.parity(**mm.parity.example(), split="test")
    n = panel.matter_data["n"]
    assert panel.measure_note.startswith(f"test set, n = {n:,}; ") and panel.matter_data["split"] == "test"
    assert mm.parity(**mm.parity.example()).matter_data["split"] is None
