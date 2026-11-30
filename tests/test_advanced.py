"""matter.arrhenius, matter.ashby, matter.operando_contour, matter.chem_space: computed facts,
supplied values, validation, the craft fixes (one unit in the header, a colour bar, honest clipping)."""

from __future__ import annotations

import mintfig as mint
import numpy as np
import pytest

import mintmatter as mm

K_B = 8.617333262e-5


def _facts(panel) -> dict:
    return {(f.quantity, f.item, f.provenance): f for f in panel.matter_facts}


# ---- Arrhenius ---------------------------------------------------------------------


def test_activation_energy_and_conductivity_from_the_fit() -> None:
    t = np.array([100.0, 60.0, 25.0, 0.0])
    sig = 12.0 * np.exp(-(0.30 / K_B) * (1 / (t + 273.15) - 1 / 298.15))
    panel = mm.arrhenius({"LPS": (t, sig)})
    facts = _facts(panel)
    assert facts[("activation_energy", "LPS", "computed")].value == pytest.approx(0.30, abs=1e-3)
    assert "standard error" in facts[("activation_energy", "LPS", "computed")].method
    assert facts[("conductivity", "LPS", "computed")].value == pytest.approx(12.0, rel=1e-2)


def test_typed_activation_energy_is_supplied_and_checked() -> None:
    kw = mm.arrhenius.example()
    assert not [i for i in mm.arrhenius(**kw).issues if i["rule"] == "matter_fact_mismatch"]
    t, s, _ea = kw["series"]["LGPS"]
    off = mm.arrhenius(**{**kw, "series": {**kw["series"], "LGPS": (t, s, 0.50)}})
    issues = [i for i in off.issues if i["rule"] == "matter_fact_mismatch"]
    assert len(issues) == 1 and issues[0]["blocks_ship"] is False
    assert ("activation_energy", "LGPS", "supplied") in _facts(off)


def test_header_states_the_unit_once_and_no_raw_markup() -> None:
    exp = mint.explain("LGPS conducts best", mm.arrhenius(**mm.arrhenius.example()), target="nature", width="single")
    header = " ".join(t.get_text() for t in exp.fig.texts)
    assert "mS/cm" not in header and "E_a" not in header
    assert exp.panels["a"].unit == "mS cm⁻¹"


@pytest.mark.parametrize(
    "over",
    [{"series": {}}, {"series": {"A": ([25.0, 25.0], [1.0, 2.0])}}, {"series": {"A": ([25.0, 50.0], [1.0, -2.0])}},
     {"fit_form": "log"}, {"target_sigma": (10.0,)}, {"highlight": "nope"}],
)  # fmt: skip
def test_arrhenius_bad_input(over: dict) -> None:
    with pytest.raises(mint.ExplainError) as info:
        mm.arrhenius(**{**mm.arrhenius.example(), **over})
    assert info.value.fix_hint


# ---- Ashby -------------------------------------------------------------------------


def test_ashby_extremes_merit_and_front() -> None:
    panel = mm.ashby(**mm.ashby.example())
    texts = panel.facts
    assert any(s.startswith("Highest Young's modulus E: Ceramics") for s in texts)
    assert any(s.startswith("Lowest Density ρ: Foams") for s in texts)
    best = [f for f in panel.matter_facts if f.quantity == "best_merit"]
    assert best[0].item == "Carbon nanolattice"  # largest E/ρ = 38 / 0.24
    assert "Carbon nanolattice" in panel.matter_data["non_dominated"]
    assert "Polymers" not in panel.matter_data["non_dominated"]  # dominated by the nanolattice


def test_ashby_legacy_offsets_and_merit_label_positions_still_work() -> None:
    kw = mm.ashby.example()
    kw["highlights"] = [("Ti-6Al-4V", 4.43, 114.0, "#1E4E8C", 0.14, -1.05)]
    kw["merit_lines"] = [(1.0, 1.35, "E/ρ = const", -1.32, "left")]
    exp = mint.explain("Ti alloys are stiff and dense", mm.ashby(**kw), target="nature", width="double")
    assert exp.ship, exp.issues


@pytest.mark.parametrize(
    "over",
    [{"families": [("Metals", 0.86, 1.92, 0.56)]}, {"families": [("Metals", 0.86, 1.92, 0.56, 0.72, 10.0, "notacolour")]},
     {"xlim": (0.0, 10.0)}, {"objectives": ("max",)}, {"merit_lines": [(0.0, 1.0, "flat")]}],
)  # fmt: skip
def test_ashby_bad_input(over: dict) -> None:
    with pytest.raises(mint.ExplainError) as info:
        mm.ashby(**{**mm.ashby.example(), **over})
    assert info.value.fix_hint


# ---- operando ----------------------------------------------------------------------


def test_operando_tracks_the_reflection_and_keys_the_colour() -> None:
    kw = mm.operando_contour.example()
    panel = mm.operando_contour(**kw)
    pos = panel.matter_data["peak_position"]
    assert pos[0] == pytest.approx(18.96, abs=0.02)
    assert pos.min() == pytest.approx(18.44, abs=0.03)  # 18.96 − 0.52 at full charge
    shift = _facts(panel)[("peak_shift", None, "computed")]
    assert shift.value == pytest.approx(-0.52, abs=0.03) and "t = 5 h" in shift.method
    exp = mint.explain("The reflection moves", panel, target="nature", width="single")
    assert any(getattr(a, "_colorbar", None) is not None or a.get_label() == "<colorbar>" for a in exp.fig.axes)
    assert exp.ship, exp.issues


@pytest.mark.parametrize(
    "over",
    [{"cmap": "jet"}, {"cmap": "not_a_map"}, {"track": (30.0, 31.0)}, {"peak_annotations": [(18.9, 1.0)]}],
)
def test_operando_bad_input(over: dict) -> None:
    with pytest.raises(mint.ExplainError) as info:
        mm.operando_contour(**{**mm.operando_contour.example(), **over})
    assert info.value.fix_hint


def test_operando_transposed_map_names_the_fix() -> None:
    kw = mm.operando_contour.example()
    with pytest.raises(mint.ExplainError) as info:
        mm.operando_contour(**{**kw, "intensity_2d": np.asarray(kw["intensity_2d"]).T})
    assert "Transpose" in info.value.fix_hint


# ---- chem space --------------------------------------------------------------------


def test_pareto_front_and_target_window() -> None:
    kw = mm.chem_space.example()
    panel = mm.chem_space(**kw)
    x = np.r_[kw["x_vals"], [h[1] for h in kw["highlights"]]]
    y = np.r_[kw["y_vals"], [h[2] for h in kw["highlights"]]]
    # minimise x, maximise y: brute-force non-dominated set
    front = {i for i in range(len(x)) if not np.any((x <= x[i]) & (y >= y[i]) & ((x < x[i]) | (y > y[i])))}
    assert set(panel.matter_data["pareto_indices"].tolist()) == front
    x0, y0, x1, y1, _ = kw["target_box"]
    xv, yv = np.asarray(kw["x_vals"]), np.asarray(kw["y_vals"])
    inside = int(np.sum((xv >= x0) & (xv <= x1) & (yv >= y0) & (yv <= y1)))
    assert _facts(panel)[("in_target", kw["target_box"][4], "computed")].value == inside


def test_clipped_values_are_shown_as_censored() -> None:
    rng = np.random.default_rng(55)
    x = rng.normal(6.3, 0.95, 300)
    y = np.clip(125.0 - 11.5 * (x - 5.0) + rng.normal(0.0, 22.0, 300), 8.0, 140.0)
    panel = mm.chem_space(x, y, xlabel="pIC_50", ylabel="t_{1/2} (min)")
    cens = panel.matter_data["censored"]["y"]
    assert cens["high"][0] == 140.0 and cens["high"][1] == int(np.sum(y == 140.0))
    assert "ceiling" in panel.measure_note
    exp = mint.explain("Potency and stability trade off", panel, target="acs", width="single")
    assert exp.ship, exp.issues
    markers = {c.get_paths()[0].vertices.shape[0] for c in exp.axes["a"].collections if len(c.get_offsets())}
    assert len(markers) >= 2  # round candidates plus triangles at the ceiling


@pytest.mark.parametrize(
    "over",
    [{"highlights": [("A", 1.0)]}, {"target_box": (0.0, 1.0, 0.0, 2.0, "zero width")}, {"maximize_x": "yes"}],
)
def test_chem_space_bad_input(over: dict) -> None:
    with pytest.raises(mint.ExplainError) as info:
        mm.chem_space(**{**mm.chem_space.example(), **over})
    assert info.value.fix_hint


def test_operando_ticks_never_collide_in_a_narrow_cell() -> None:
    ex = mm.operando_contour.example()
    tt = np.asarray(ex["two_theta"])
    sel = (tt > 18.2) & (tt < 19.4)
    narrow = {**ex, "two_theta": tt[sel].tolist(), "intensity_2d": np.asarray(ex["intensity_2d"])[:, sel].tolist()}
    exp = mm.render("Lattice expands on charging", mm.operando_contour(**narrow), journal="nature", columns=44)
    assert "text_overlaps" not in {i["rule"] for i in exp.issues}
