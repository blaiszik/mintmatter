"""matter.cv and matter.nyquist: peaks, E½, R_s / R_ct, datasets, supplied values, validation."""

from __future__ import annotations

from pathlib import Path

import mintfig as mint
import numpy as np
import pytest

import mintmatter as mm

FIXTURES = Path(__file__).parent / "fixtures"


def _facts(panel) -> dict:
    return {(f.quantity, f.item, f.provenance): f for f in panel.matter_facts}


def _loop(e_ox: float, e_red: float, amp: float = 2.0):
    e_fwd = np.linspace(0.2, 1.2, 201)
    e_rev = e_fwd[::-1]
    jf = 0.1 + amp * np.exp(-0.5 * ((e_fwd - e_ox) / 0.05) ** 2)
    jr = -0.1 - amp * np.exp(-0.5 * ((e_rev - e_red) / 0.05) ** 2)
    return np.concatenate([e_fwd, e_rev]), np.concatenate([jf, jr])


def test_cv_peaks_separation_and_half_wave_potential() -> None:
    e, j = _loop(0.75, 0.65)
    panel = mm.cv({"film": (e, j)}, reference_electrode="vs. RHE", scan_rate="10 mV s^-1")
    facts = _facts(panel)
    assert panel.matter_data["scan_rate_mV_s"] == pytest.approx(10.0)
    assert facts[("e_pa", "film", "computed")].value == pytest.approx(0.75, abs=0.006)
    assert facts[("e_pc", "film", "computed")].value == pytest.approx(0.65, abs=0.006)
    assert facts[("delta_e_p", "film", "computed")].value == pytest.approx(100.0, abs=10.0)
    assert facts[("e_half", "film", "computed")].value == pytest.approx(0.70, abs=0.006)
    assert facts[("e_half", "film", "computed")].unit == "V vs. RHE"
    assert facts[("i_pa", "film", "computed")].value == pytest.approx(2.1, abs=0.01)


def test_cv_supplied_e_half_is_checked() -> None:
    kw = mm.cv.example()
    assert not [i for i in mm.cv(**kw, e_half=0.70).issues if i["rule"] == "matter_fact_mismatch"]
    off = mm.cv(**kw, e_half=0.80)
    assert [i for i in off.issues if i["rule"] == "matter_fact_mismatch"]
    assert ("e_half", "Co-doped NiOOH", "supplied") in _facts(off)


def test_cv_current_rising_to_the_vertex_has_no_peak() -> None:
    e = np.concatenate([np.linspace(1.2, 1.7, 101), np.linspace(1.7, 1.2, 101)])
    j = np.exp((e - 1.5) / 0.05)  # OER onset: no anodic maximum before the switch
    facts = _facts(mm.cv({"OER": (e, j)}, reference_electrode="vs. RHE"))
    assert ("e_pa", "OER", "computed") not in facts
    assert facts[("e_half", "OER", "computed")].value == "n/a"


def test_cv_takes_an_echem_dataset_last_cycle() -> None:
    e, j = _loop(0.75, 0.65)
    ds = mm.Echem(potential=np.concatenate([e, e]), current=np.concatenate([j, 2 * j]),
                  cycle=np.repeat([1, 2], len(e)), mode="cv", reference="Ag/AgCl")  # fmt: skip
    panel = mm.cv(ds)
    (name,) = panel.matter_data["curves"]
    assert name.endswith("cycle 2") and panel.matter_data["reference_electrode"] == "vs. Ag/AgCl"
    assert panel.matter_data["current_unit"] == "mA"


def test_cv_from_files_keeps_only_stated_conditions() -> None:
    stated = mm.cv(FIXTURES / "cv_biologic.mpt")
    assert stated.matter_data["reference_electrode"].startswith("vs. Ag/AgCl")
    # The fixture sweeps at 50 mV/s (make_fixtures.py): measured from its time column.
    assert stated.matter_data["scan_rate_mV_s"] == pytest.approx(50.0, rel=0.02)
    with pytest.raises(mint.ExplainError) as info:
        mm.cv(FIXTURES / "cv_gamry.DTA")  # the file names no reference electrode
    assert "reference_electrode" in info.value.fix_hint
    bare = mm.cv(FIXTURES / "cv_gamry.DTA", reference_electrode="vs. Ag/AgCl")
    assert "KOH" not in (bare.measure_note or "") and bare.matter_data["electrolyte"] is None


def test_cv_states_no_condition_it_was_not_given() -> None:
    e, j = _loop(0.75, 0.65)
    with pytest.raises(mint.ExplainError, match="potential scale"):
        mm.cv({"film": (e, j)})
    panel = mm.cv({"film": (e, j)}, reference_electrode="vs. RHE")
    assert "mV" not in (panel.measure_note or "") and "KOH" not in (panel.measure_note or "")
    assert panel.matter_data["scan_rate"] is None and panel.matter_data["scan_rate_mV_s"] is None
    (adv,) = [i for i in panel.issues if i["rule"] == "matter_condition_unstated"]
    assert not adv["blocks_ship"] and "scan rate and electrolyte" in adv["message"]
    given = mm.cv({"film": (e, j)}, reference_electrode="vs. RHE", scan_rate="0.05 V/s", electrolyte="1 M KOH")
    assert not [i for i in given.issues if i["rule"] == "matter_condition_unstated"]
    assert given.matter_data["scan_rate_mV_s"] == pytest.approx(50.0)


def _randles(f, rs, rct, cdl):
    w = 2 * np.pi * f
    return rs + rct / (1 + 1j * w * rct * cdl)


def test_nyquist_resistances_from_a_semicircle() -> None:
    f = np.logspace(5, -1, 40)
    z = _randles(f, 5.0, 80.0, 1e-5)
    panel = mm.nyquist({"cell": (z.real, -z.imag)}, frequencies={"cell": f}, unit="Ω")
    facts = _facts(panel)
    assert facts[("r_s", "cell", "computed")].value == pytest.approx(5.0, abs=0.05)
    assert facts[("r_ct", "cell", "computed")].value == pytest.approx(80.0, rel=0.005)
    apex = facts[("apex_frequency", "cell", "computed")].value
    assert apex == pytest.approx(1 / (2 * np.pi * 80.0 * 1e-5), rel=0.25)


def test_nyquist_change_and_supplied_summary() -> None:
    kw = mm.nyquist.example()
    facts = _facts(mm.nyquist(**kw))
    change = facts[("rct_change", "Co-doped NiOOH vs Bare Ni foam", "computed")].value
    assert -70.0 < change < -60.0
    agree = mm.nyquist(**kw, rct_summary=["R_ct: 42 → 14.5 Ω cm² (−65%)"])
    assert not [i for i in agree.issues if i["rule"] == "matter_fact_mismatch"]
    off = mm.nyquist(**kw, rct_summary=["R_ct: 42 → 9 Ω cm²"])
    assert [i for i in off.issues if i["rule"] == "matter_fact_mismatch"]


def test_nyquist_from_an_eis_file() -> None:
    facts = _facts(mm.nyquist(FIXTURES / "peis_biologic.mpt"))
    (rct,) = [f for (q, _, prov), f in facts.items() if q == "r_ct" and prov == "computed"]
    assert rct.value == pytest.approx(50.0, rel=0.02) and rct.unit == "Ω"


def test_nyquist_takes_an_impedance_dataset_and_draws_equal_axes() -> None:
    f = np.logspace(5, -1, 30)
    z = _randles(f, 2.0, 30.0, 2e-5)
    panel = mm.nyquist(mm.Impedance(frequency=f, z_real=z.real, z_imag=z.imag))
    (name,) = panel.matter_data["series"]
    assert np.all(panel.matter_data["series"][name][1] >= -1e-9)
    exp = mint.explain("One arc", panel, target="nature", width="single")
    ax = exp.axes["a"]
    assert ax.get_aspect() == 1.0 and exp.ship, exp.issues


@pytest.mark.parametrize(
    ("kind", "over"),
    [
        ("cv", {"curves": {"a": ([0.1, 0.2, 0.3, 0.4, 0.5], [1.0, 2.0])}}),
        ("cv", {"reference_electrode": ""}),
        ("cv", {"highlight": "nope"}),
        ("cv", {"arrow_indices": (0, 10_000)}),
        ("nyquist", {"fits": {"nope": ([1.0, 2.0], [0.0, 1.0])}}),
        ("nyquist", {"frequencies": {"Bare Ni foam": [-1.0] * 36}}),
        ("nyquist", {"freq_markers": {"Bare Ni foam": [(1.0, "x")]}}),
    ],
)
def test_bad_input(kind: str, over: dict) -> None:
    builder = getattr(mm, kind)
    with pytest.raises(mint.ExplainError) as info:
        builder(**{**builder.example(), **over})
    assert info.value.fix_hint


@pytest.mark.parametrize("kind", ["cv", "nyquist"])
@pytest.mark.parametrize("journal", ["aps", "wiley"])
def test_ships_at_large_type_single_columns(kind: str, journal: str) -> None:
    builder = getattr(mm, kind)
    exp = mint.explain("Co doping speeds the electrode", builder(**builder.example()), target=journal, width="single")
    assert exp.ship, exp.issues
    assert not {i["rule"] for i in exp.issues} & {"font_sizes", "text_overlaps"}


def test_nyquist_records_the_model_of_supplied_fits() -> None:
    kw = mm.nyquist.example()
    name = kw["highlight"]
    zr, zi = kw["series"][name]
    panel = mm.nyquist(**kw, fits={name: (zr, zi)}, fit_model="Rs + (Rct || CPE) + W")
    assert panel.matter_data["fit_model"] == {name: "Rs + (Rct || CPE) + W"}
    assert "supplied fit (Rs + (Rct || CPE) + W)" in panel.measure_note
    with pytest.raises(mint.ExplainError):
        mm.nyquist(**kw, fit_model="Randles")  # no fits to describe


_F = np.logspace(5, -2, 71)  # 100 kHz to 10 mHz, 10 points per decade


def _randles_warburg(rs: float, rct: float, cdl: float, sigma: float) -> np.ndarray:
    w = 2 * np.pi * _F
    return rs + 1 / (1j * w * cdl + 1 / (rct + sigma * (1 - 1j) / np.sqrt(w)))


def _rct(panel) -> float:
    return next(f.value for f in panel.matter_facts if f.quantity == "r_ct")


def test_nyquist_fits_the_charge_transfer_arc_not_the_warburg_tail() -> None:
    """Randles cell, Rs 3.5 Ω, Rct 15 Ω, Cdl 20 µF, Warburg σ 8 Ω s^-1/2: the tail rises above the arc."""
    z = _randles_warburg(3.5, 15.0, 20e-6, 8.0)
    assert (-z.imag).max() > 3 * (-z.imag[:40]).max()  # the tail, not the arc, holds the global maximum
    panel = mm.nyquist({"cell": (z.real, -z.imag)}, frequencies={"cell": _F}, unit="Ω")
    assert _rct(panel) == pytest.approx(15.0, rel=0.06)  # the tail's Warburg term adds a little
    method = next(f.method for f in panel.matter_facts if f.quantity == "r_ct")
    assert "high-frequency arc" in method and "points 1–" in method


def test_nyquist_takes_the_first_of_two_arcs() -> None:
    w = 2 * np.pi * _F
    z = 2.0 + 1 / (1j * w * 2e-6 + 1 / 6.0) + 1 / (1j * w * 200e-6 + 1 / 20.0)
    panel = mm.nyquist({"cell": (z.real, -z.imag)}, frequencies={"cell": _F}, unit="Ω")
    assert _rct(panel) == pytest.approx(6.0, rel=0.05)


def test_nyquist_reports_no_number_when_no_arc_closes() -> None:
    panel = mm.nyquist({"tail": (3 + np.linspace(0, 10, 30), np.linspace(0.1, 10, 30))}, unit="Ω")
    assert not [f for f in panel.matter_facts if f.quantity in ("r_ct", "r_s")]
    assert "matter_arc_not_isolated" in {i["rule"] for i in panel.issues}
    assert mint.explain("t", panel).ship


def test_nyquist_labels_every_series_or_names_the_one_it_drops() -> None:
    z1 = _randles_warburg(3.5, 15.0, 20e-6, 8.0)
    z2 = _randles_warburg(3.5, 43.0, 20e-6, 8.0)
    panel = mm.nyquist({"After formation": (z1.real, -z1.imag), "After 300 cycles": (z2.real, -z2.imag)},
                       frequencies={"After formation": _F, "After 300 cycles": _F}, unit="Ω",
                       highlight="After 300 cycles")
    exp = mint.explain("Rct triples over 300 cycles", panel, target="nature", width="single")
    texts = " ".join(t.get_text() for t in exp.axes["a"].texts)
    dropped = [i["message"] for i in exp.issues if i["rule"] == "matter_label_dropped"]
    for name in ("After formation", "After 300 cycles"):
        assert name in texts or any(name in msg for msg in dropped)
