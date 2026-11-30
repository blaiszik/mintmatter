"""matter.convex_hull, matter.ternary, matter.isotherm: computed facts, supplied values, validation."""

from __future__ import annotations

import mintfig as mint
import numpy as np
import pytest

import mintmatter as mm


def _facts(panel) -> dict:
    return {(f.quantity, f.item, f.provenance): f for f in panel.matter_facts}


# ---- convex hull -------------------------------------------------------------------


def test_hull_membership_and_energy_above_hull() -> None:
    kw = mm.convex_hull.example()
    panel = mm.convex_hull(**kw)
    data = panel.matter_data
    on = [n for n, s in zip(kw["labels"], data["on_hull"], strict=True) if s]
    assert on == ["Si", "Li12Si7", "Li9Si4", "Li15Si4", "Li22Si5", "Li"]
    # LiSi (x = 0.5) against the Si–Li12Si7 segment of the hull.
    hull_y = np.interp(0.5, [0.0, 0.545], [0.0, -0.27])
    facts = _facts(panel)
    assert facts[("energy_above_hull", "LiSi", "computed")].value == pytest.approx(1000 * (-0.21 - hull_y), abs=0.1)
    assert facts[("formation_energy", "Li15Si4", "computed")].value == pytest.approx(-0.38)
    assert data["deepest"] == "Li15Si4"


def test_hull_takes_the_lowest_polymorph() -> None:
    panel = mm.convex_hull([0, 0.5, 0.5, 1], [0, -0.1, -0.3, 0], labels=["A", "AB-hi", "AB", "B"])
    assert list(panel.matter_data["on_hull"]) == [True, False, True, True]


@pytest.mark.parametrize(
    "over",
    [
        {"x": [0.1, 0.25, 0.5, 0.545, 0.62, 0.692, 0.786, 0.815, 0.88, 1.0]},  # no x = 0 end member
        {"x": [0.0, 0.25, 0.5, 0.545, 0.62, 0.692, 0.786, 0.815, 0.88, 1.2]},
        {"labels": ["Si", "Li"]},
        {"highlight": "LiX"},
        {"threshold_ev": -0.1},
        {"endmembers": "SiLi"},
    ],
)
def test_hull_bad_input(over: dict) -> None:
    with pytest.raises(mint.ExplainError) as info:
        mm.convex_hull(**{**mm.convex_hull.example(), **over})
    assert info.value.fix_hint


# ---- ternary -----------------------------------------------------------------------


def test_ternary_composition_and_join() -> None:
    panel = mm.ternary(**mm.ternary.example())
    facts = _facts(panel)
    assert facts[("composition", "Li3PS4", "computed")].value == "Li 0.375, P 0.125, S 0.500"
    assert "Li2S–P2S5" in panel.matter_data["joins"]
    assert facts[("stable_phases", "Li–P–S", "computed")].value.count(",") == 6


def test_ternary_fractions_must_sum_to_one() -> None:
    kw = mm.ternary.example()
    kw["points"] = [*kw["points"][:-1], (3, 1, 4, "Li3PS4-counts", True)]
    with pytest.raises(mint.ExplainError) as info:
        mm.ternary(**kw)
    assert info.value.rule == "matter_fractions_sum" and "sum to 1" in info.value.fix_hint


@pytest.mark.parametrize(
    "over",
    [{"tie_lines": [(0, 99)]}, {"highlight_point": "Li9PS6"}, {"corners": ("Li", "P")},
     {"highlight_region": [(0.5, 0.5, 0.0)]}, {"points": [(1, 0, 0, "Li", "yes")] * 3}],
)  # fmt: skip
def test_ternary_bad_input(over: dict) -> None:
    with pytest.raises(mint.ExplainError) as info:
        mm.ternary(**{**mm.ternary.example(), **over})
    assert info.value.fix_hint


# ---- isotherm ----------------------------------------------------------------------


def _bet_isotherm(q_m: float, c: float, p: np.ndarray) -> np.ndarray:
    return q_m * c * p / ((1 - p) * (1 - p + c * p))


def test_bet_area_recovers_the_monolayer() -> None:
    p = np.linspace(0.02, 0.6, 30)
    q = _bet_isotherm(200.0, 80.0, p)  # 200 cm³ STP/g monolayer -> 871 m²/g
    panel = mm.isotherm(p, q, gas="N₂ (77 K)", series_label="silica")
    area = _facts(panel)[("bet_area", "silica", "computed")].value
    assert area == pytest.approx(200.0 / 22414.0 * 6.02214076e23 * 0.162e-18, rel=0.01)


def test_supplied_bet_area_is_checked() -> None:
    kw = mm.isotherm.example()
    off = mm.isotherm(**kw, bet_summary="Type-I\nS_BET = 1,000 m² g⁻¹")
    issues = [i for i in off.issues if i["rule"] == "matter_fact_mismatch"]
    assert len(issues) == 1 and issues[0]["blocks_ship"] is False
    assert ("bet_area", "MOF-5", "supplied") in _facts(off)


def test_uptake_at_pressure_and_hysteresis() -> None:
    p = np.linspace(0.05, 0.95, 19)
    q = 100 + 400 * p
    q_des = q + 60 * np.exp(-(((p - 0.6) / 0.1) ** 2))  # an H2-like loop near P/P0 = 0.6
    panel = mm.isotherm(p, q, uptake_des=q_des, report_p_rel=0.5, gas="Ar (87 K)", unit="mmol g^-1")
    facts = _facts(panel)
    assert facts[("uptake", "MOF-5", "computed")].value == pytest.approx(300.0)
    hyst = panel.matter_data["hysteresis"]
    assert hyst["open"] and hyst["at_p_rel"] == pytest.approx(0.6, abs=0.03)
    assert facts[("temperature", None, "computed")].value == 87.0
    assert ("bet_area", "MOF-5", "computed") not in facts  # BET is computed for N2 at 77 K only


@pytest.mark.parametrize(
    "over",
    [{"gas": "N2"}, {"p_rel": [0.1] * 15 + [1.5]}, {"uptake_des": [1.0, 2.0]},
     {"comparison": ("AC", [0.1, 0.2])}, {"report_p_rel": 2.0}],
)  # fmt: skip
def test_isotherm_bad_input(over: dict) -> None:
    with pytest.raises(mint.ExplainError) as info:
        mm.isotherm(**{**mm.isotherm.example(), **over})
    assert info.value.fix_hint


def test_thermo_kinds_ship_narrow_and_carry_no_legacy_flags() -> None:
    for builder in (mm.convex_hull, mm.ternary, mm.isotherm):
        exp = mint.explain("The panel shows the measured result", builder(**builder.example()), target="science", width="single")
        assert exp.ship, exp.issues
        ax = exp.axes["a"]
        assert not [a for a in vars(ax) if a.startswith("_mintchem")]
        assert ax._mintmatter.kind == builder.matter_kind


def test_convex_hull_states_its_energy_unit() -> None:
    assert mm.convex_hull(**mm.convex_hull.example()).matter_data["energy_unit"] == "eV/atom"


def test_ternary_draws_unlabelled_samples_with_a_value_key_and_a_best() -> None:
    rng = np.random.default_rng(1)
    pts = rng.dirichlet([2, 2, 2], 40)
    vals = 1 - ((pts - [0.5, 0.2, 0.3]) ** 2).sum(1)
    corners = [(1, 0, 0, None, True), (0, 1, 0, "", True), (0, 0, 1, None, True)]
    p = mm.ternary(corners, corners=("Pt", "Ru", "Ir"), samples=[(*q, v) for q, v in zip(pts, vals)],
                   sample_label="Activity", best="max")
    assert "tie-lines" not in p.measure_note and "metastable" not in p.measure_note
    assert "sampled compositions" in p.measure_note and "ringed: best sample" in p.measure_note
    assert mm.data(p)["best_sample"] == int(np.argmax(vals))
    exp = mint.explain("Activity peaks near Pt-rich compositions", p, target="nature", width="single")
    assert exp.ship, exp.issues


@pytest.mark.parametrize(("delta", "mismatch"), [(0.0, False), (0.2, True)])
def test_the_best_sample_can_be_claimed_in_ordinary_words(delta: float, mismatch: bool) -> None:
    from mintfig.epistemic import audit_epistemic

    rng = np.random.default_rng(1)
    pts = rng.dirichlet([2, 2, 2], 40)
    vals = 0.3 + 0.4 * (1 - 3 * ((pts - [0.5, 0.2, 0.3]) ** 2).sum(1))
    corners = [(1, 0, 0, None, True), (0, 1, 0, None, True), (0, 0, 1, None, True)]
    p = mm.ternary(corners, corners=("Pt", "Ru", "Ir"), samples=[(*q, v) for q, v in zip(pts, vals)],
                   sample_label="Mass activity (A/mg Pt)", best="max")
    assert "coloured by mass activity" in p.measure_note
    rules = {i["rule"] for i in audit_epistemic(f"The best mass activity is {max(vals) + delta:.2f} A/mg Pt", {"a": p})}
    assert ("claim_number_mismatch" in rules) is mismatch
    assert "claim_number_unverified" not in rules
