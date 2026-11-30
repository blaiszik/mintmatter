"""matter.xrd: computed R-factors, supplied values, validation, audit data, legibility."""

from __future__ import annotations

import math
from pathlib import Path

import mintfig as mint
import numpy as np
import pytest

import mintmatter as mm

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _example(**over):
    return {**mm.xrd.example(), **over}


def _facts(panel) -> dict:
    return {(f.quantity, f.provenance): f for f in panel.matter_facts}


def test_r_factors_match_their_definitions() -> None:
    kw = _example()
    yo, yc = np.asarray(kw["intensity"]), np.asarray(kw["calculated"])
    w = 1.0 / np.maximum(yo, 1.0)
    r_wp = 100 * math.sqrt(np.sum(w * (yo - yc) ** 2) / np.sum(w * yo**2))
    r_p = 100 * np.sum(np.abs(yo - yc)) / np.sum(np.abs(yo))
    facts = _facts(mm.xrd(**kw))
    assert facts[("r_wp", "computed")].value == pytest.approx(r_wp, abs=1e-3)
    assert facts[("r_p", "computed")].value == pytest.approx(r_p, abs=1e-3)
    assert ("chi2", "computed") not in facts  # needs sigma


def test_chi2_with_sigma() -> None:
    kw = _example()
    yo, yc = np.asarray(kw["intensity"]), np.asarray(kw["calculated"])
    sigma = np.sqrt(np.maximum(yo, 1.0))
    panel = mm.xrd(**kw, sigma=sigma, n_params=12)
    chi2 = np.sum((yo - yc) ** 2 / sigma**2) / (len(yo) - 12)
    assert _facts(panel)[("chi2", "computed")].value == pytest.approx(chi2, rel=1e-3)


def test_supplied_values_are_kept_and_checked() -> None:
    computed = _facts(mm.xrd(**_example()))[("r_wp", "computed")].value
    agree = mm.xrd(**_example(gof={"R_wp": round(computed, 1)}))
    assert ("r_wp", "supplied") in _facts(agree)
    assert not [i for i in agree.issues if i["rule"] == "matter_fact_mismatch"]
    off = mm.xrd(**_example(gof={"Rwp": computed * 2, "GOF": 1.1}))
    issues = [i for i in off.issues if i["rule"] == "matter_fact_mismatch"]
    assert len(issues) == 1 and issues[0]["blocks_ship"] is False
    assert ("gof", "supplied") in _facts(off)
    assert any("supplied" in s for s in off.facts)


def test_strongest_reflection_and_indexed_count() -> None:
    panel = mm.xrd(**_example())
    facts = _facts(panel)
    assert facts[("strongest_reflection", "computed")].value == pytest.approx(14.1, abs=0.06)
    assert facts[("strongest_reflection", "computed")].item == "(100)"
    assert facts[("indexed_reflections", "computed")].value == 8


@pytest.mark.parametrize(
    "over",
    [
        {"two_theta": list(range(10, 0, -1)), "intensity": [1.0] * 10, "calculated": None},
        {"peaks": [(80.0, "(999)")]},
        {"calculated": None, "gof": {"R_wp": 4.0}},
        {"radiation": ""},
        {"gof": {"R_wp": "four"}},
        {"intensity": [0.0] * 721},
        {"reference_sticks": [(20.0, -1.0)]},
        {"xlim": (40, 20)},
        {"height_mm": 0},
        {"sigma": [0.0] * 721},
    ],
)
def test_bad_input(over: dict) -> None:
    with pytest.raises(mint.ExplainError) as info:
        mm.xrd(**_example(**over))
    assert info.value.fix_hint


def test_plain_pattern_and_legacy_positional_call() -> None:
    kw = _example()
    panel = mm.xrd(kw["two_theta"], kw["intensity"], reference_sticks=kw["reference_sticks"], peaks=kw["peaks"])
    assert panel.kind == "matter.xrd" and panel.spec["two_theta"] == kw["two_theta"]
    exp = mint.explain("The pattern indexes to a cubic cell", panel, target="nature", width="single")
    assert exp.ship, exp.issues


def test_audit_reads_the_data_not_flags() -> None:
    exp = mint.explain("The fit leaves a trace δ-phase", mm.xrd(**_example()), target="nature", width="single")
    ax = exp.axes["a"]
    assert not [a for a in vars(ax) if a.startswith("_mintchem")]
    assert ax._mintmatter.kind == "matter.xrd" and ax._mintmatter.data["rietveld"] is True
    assert ax._mintmatter.data["difference"] is not None
    rules = {i["rule"] for i in mm.check_matter(exp)["issues"]}
    assert not rules & {"matter_rietveld_missing_diff", "matter_xrd_missing_radiation"}


def test_radiation_is_never_assumed() -> None:
    """No radiation= and no wavelength=: the panel builds, names no source, and says so."""
    kw = {k: v for k, v in _example().items() if k != "radiation"}
    panel = mm.xrd(**kw)
    assert panel.matter_data["radiation"] is None and panel.matter_data["wavelength"] is None
    unstated = [i for i in panel.issues if i["rule"] == "matter_condition_unstated"]
    assert unstated and unstated[0]["blocks_ship"] is False and "wavelength" in unstated[0]["message"]
    exp = mint.explain("The fit leaves a trace δ-phase", panel, target="nature", width="single")
    assert exp.ship, exp.issues
    assert exp.axes["a"].get_xlabel() == "2θ (°)"
    assert "Cu" not in " ".join(panel.facts) + (panel.measure_note or "") + panel.describe
    by_wavelength = mm.xrd(**kw, wavelength=0.7093)
    assert by_wavelength.matter_data["radiation"] == "λ = 0.7093 Å"
    assert not [i for i in by_wavelength.issues if i["rule"] == "matter_condition_unstated"]


def test_a_pattern_file_supplies_its_wavelength() -> None:
    panel = mm.xrd(FIXTURES / "NaCl_CuKa.xy")
    assert panel.matter_data["wavelength"] == pytest.approx(1.540562)
    assert not [i for i in panel.issues if i["rule"] == "matter_condition_unstated"]


def test_mismatch_reaches_the_figure_issues_without_blocking_ship() -> None:
    exp = mint.explain("The fit leaves a trace δ-phase", mm.xrd(**_example(gof={"R_wp": 40.0})))
    assert "matter_fact_mismatch" in {i["rule"] for i in exp.issues}
    assert exp.ship


def test_vertical_labels_when_crowded() -> None:
    kw = _example(xlim=None)
    exp = mint.explain("The fit leaves a trace δ-phase", mm.xrd(**kw), target="science", width="single")
    rotations = {round(t.get_rotation()) for t in exp.axes["a"].texts if t.get_text().startswith("(")}
    assert exp.ship, exp.issues
    assert rotations <= {0, 90}


def test_wavelength_phase_and_cell_reach_the_data() -> None:
    kw = mm.xrd.example()
    assert mm.xrd(**kw).matter_data["wavelength"] == pytest.approx(1.5406)
    mo = mm.xrd(**{**kw, "radiation": "Mo Kα"}, phase="α-CsPbI3", cell=(6.29, 6.29, 6.29, 90, 90, 90)).matter_data
    assert mo["wavelength"] == pytest.approx(0.7093) and mo["phase"] == "α-CsPbI3"
    assert mo["cell"] == {"a": 6.29, "b": 6.29, "c": 6.29, "alpha": 90.0, "beta": 90.0, "gamma": 90.0}
    assert mm.xrd(**kw, wavelength=1.5406).matter_data["wavelength"] == pytest.approx(1.5406)
    with pytest.raises(mint.ExplainError):
        mm.xrd(**kw, wavelength=0.71)  # radiation= states 1.5406 Å
