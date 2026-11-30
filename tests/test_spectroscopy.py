"""matter.spectrum and matter.xps: measured peaks, doublets, supplied values, validation."""

from __future__ import annotations

import math
from pathlib import Path

import mintfig as mint
import numpy as np
import pytest

import mintmatter as mm

FIXTURES = Path(__file__).parent / "fixtures"


def _facts(panel) -> dict:
    return {(f.quantity, f.item, f.provenance): f for f in panel.matter_facts}


def _gauss(x, mu, sigma, amp=1.0):
    return amp * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def test_spectrum_peak_position_and_fwhm_from_the_data() -> None:
    x = np.linspace(1000.0, 2000.0, 501)
    y = 0.05 + _gauss(x, 1503.0, 20.0)
    panel = mm.spectrum(x, {"film": y}, modality="raman", peaks=[(1500.0, "G band")])
    facts = _facts(panel)
    assert facts[("peak_position", "G band", "computed")].value == pytest.approx(1503.0, abs=0.5)
    assert facts[("fwhm", "G band", "computed")].value == pytest.approx(2 * math.sqrt(2 * math.log(2)) * 20.0, rel=0.02)
    assert panel.matter_data["reversed_x"] is False


def test_spectrum_without_labels_reports_each_strongest_band_and_accepts_descending_x() -> None:
    x = np.linspace(4000.0, 400.0, 721)
    panel = mm.spectrum(x, {"a": _gauss(x, 1700.0, 15.0), "b": _gauss(x, 2900.0, 30.0)})
    facts = _facts(panel)
    assert facts[("peak_position", "a", "computed")].value == pytest.approx(1700.0, abs=1.0)
    assert facts[("peak_position", "b", "computed")].value == pytest.approx(2900.0, abs=1.0)
    assert np.all(np.diff(panel.matter_data["x"]) > 0)


def test_spectrum_takes_a_spectrum_dataset() -> None:
    x = np.linspace(1450.0, 3750.0, 461)
    ds = mm.Spectrum(x=x, y=_gauss(x, 3190.0, 40.0), x_kind="wavenumber", x_unit="cm^-1")
    panel = mm.spectrum(ds, peaks=[(3190.0, "ν(N–H)")])
    assert panel.matter_data["modality"] == "ftir" and panel.matter_data["reversed_x"]
    assert len(panel.spec["x"]) == 461
    exp = mint.explain("N–H stretch at 3190", panel, target="nature", width="single")
    assert exp.ship, exp.issues


def test_spectrum_from_a_transmittance_file_reads_bands_as_dips() -> None:
    panel = mm.spectrum(FIXTURES / "polystyrene_affn.jdx", peaks=[(1601.0, "ring")])
    assert panel.matter_data["minima"] is True and panel.label == "Transmittance"
    assert _facts(panel)[("peak_position", "ring", "computed")].value == pytest.approx(1601.0, abs=2.0)


@pytest.mark.parametrize(
    "over",
    [
        {"highlight": "missing"},
        {"peaks": [(9000.0, "out of range")]},
        {"bands": [(1500.0, 1500.0, "empty")]},
        {"x": [1.0, 3.0, 2.0] * 10, "series": {"a": [1.0] * 30}},
        {"offset": -1.0},
        {"series": {"a": [1.0, 2.0]}},
    ],
)
def test_spectrum_bad_input(over: dict) -> None:
    with pytest.raises(mint.ExplainError) as info:
        mm.spectrum(**{**mm.spectrum.example(), **over})
    assert info.value.fix_hint


def test_xps_components_doublets_and_calibration() -> None:
    kw = mm.xps.example()
    panel = mm.xps(**kw)
    facts = _facts(panel)
    fractions = [f.value for (q, item, _), f in facts.items() if q == "area_fraction" and item in kw["components"]]
    assert sum(fractions) == pytest.approx(100.0, abs=0.05)
    split = facts[("doublet_splitting", "Ti⁴⁺ 2p", "computed")]
    assert split.value == pytest.approx(5.7, abs=0.05)
    ratio = facts[("doublet_area_ratio", "Ti⁴⁺ 2p", "computed")]
    assert ratio.value == pytest.approx(2.0, rel=0.05) and "2:1" in ratio.method
    assert "matter_xps_doublet_ratio" not in {i["rule"] for i in panel.issues}
    assert facts[("calibration", None, "supplied")].value == "C 1s = 284.8 eV"
    doublets = panel.matter_data["doublets"]
    assert {d["state"] for d in doublets} == {"Ti⁴⁺ 2p", "Ti³⁺ 2p"}
    assert all(d["expected_ratio"] == pytest.approx(2.0) for d in doublets)


def test_xps_doublet_ratio_far_from_2j_plus_1_draws_an_advisory() -> None:
    kw = mm.xps.example()
    comps = dict(kw["components"])
    comps["Ti^{4+} 2p_{1/2}"] = (np.asarray(comps["Ti^{4+} 2p_{1/2}"]) * 1.6).tolist()
    issues = [i for i in mm.xps(**{**kw, "components": comps}).issues if i["rule"] == "matter_xps_doublet_ratio"]
    assert len(issues) == 1 and issues[0]["blocks_ship"] is False and "2:1" in issues[0]["message"]


def test_xps_supplied_splitting_is_checked() -> None:
    kw = mm.xps.example()
    agree = mm.xps(**kw, doublet_splitting=(458.6, 464.3, "Δ = 5.7 eV"))
    assert not [i for i in agree.issues if i["rule"] == "matter_fact_mismatch"]
    off = mm.xps(**kw, doublet_splitting=(458.6, 464.9, "Δ = 6.3 eV"))
    issues = [i for i in off.issues if i["rule"] == "matter_fact_mismatch"]
    assert len(issues) == 1 and issues[0]["blocks_ship"] is False


def test_xps_combined_doublet_component_is_split() -> None:
    kw = mm.xps.example()
    comps = kw["components"]
    combined = {
        "Ti^{4+}": (np.add(comps["Ti^{4+} 2p_{3/2}"], comps["Ti^{4+} 2p_{1/2}"])).tolist(),
        "Ti^{3+}": (np.add(comps["Ti^{3+} 2p_{3/2}"], comps["Ti^{3+} 2p_{1/2}"])).tolist(),
    }
    panel = mm.xps(**{**kw, "components": combined})
    split = _facts(panel)[("doublet_splitting", "Ti⁴⁺", "computed")]
    assert split.value == pytest.approx(5.7, abs=0.1) and "split at the minimum" in split.method


@pytest.mark.parametrize(
    "over",
    [
        {"calibration": ""},
        {"components": {}},
        {"doublet_splitting": (458.6, "x")},
        {"doublets": [("Ti^{4+} 2p_{3/2}", "nope")]},
        {"peak_labels": [(400.0, "outside", 0)]},
    ],
)
def test_xps_bad_input(over: dict) -> None:
    with pytest.raises(mint.ExplainError) as info:
        mm.xps(**{**mm.xps.example(), **over})
    assert info.value.fix_hint


@pytest.mark.parametrize("kind", ["spectrum", "xps"])
@pytest.mark.parametrize("journal", ["aps", "wiley"])
def test_ships_at_large_type_single_columns(kind: str, journal: str) -> None:
    builder = getattr(mm, kind)
    exp = mint.explain("The spectrum shows the assignment", builder(**builder.example()), target=journal, width="single")
    assert exp.ship, exp.issues
    assert not {i["rule"] for i in exp.issues} & {"font_sizes", "text_overlaps"}
