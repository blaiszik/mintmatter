"""matter.lsv and matter.tafel: overpotentials and Tafel slopes recovered from the synthetic
Butler–Volmer generator, iR correction, reaction presets and scales, supplied slopes, and the C3
acceptance checks (run here too, until ``mintmatter/__init__`` imports ``mintmatter.kinetics``)."""

from __future__ import annotations

import json
import math
import re

import mintfig as mint
import numpy as np
import pytest
from mintfig.specs import JOURNALS

from mintmatter import kinetics
from mintmatter._core import facts as matter_facts
from mintmatter.kinetics import lsv, tafel

KINDS = {"lsv": lsv, "tafel": tafel}
TAKEAWAY = "The panel shows the measured result"
LAYOUT_RULES = {"font_sizes", "text_overlaps"}


def _facts(panel) -> dict:
    return {(f.quantity, f.item, f.provenance): f.value for f in panel.matter_facts}


def _eta10(b: float, j0: float, background: float = 0.0) -> float:
    return b * math.log10((10.0 - background) / j0)


# ---- lsv ----------------------------------------------------------------------------------


def test_lsv_recovers_the_generated_overpotentials() -> None:
    panel = lsv(**lsv.example())
    f = _facts(panel)
    want = {name: _eta10(b, j0, kinetics._SYN_CAP) for name, b, j0 in kinetics._SYN_CATALYSTS}
    for name, eta in want.items():
        assert f[("overpotential", name, "computed")] == pytest.approx(eta, abs=0.5)
        assert f[("potential_at_benchmark", name, "computed")] == pytest.approx(1.23 + eta / 1000, abs=5e-4)
    assert f[("overpotential_difference", "IrO2 vs. NiFe-LDH", "computed")] == pytest.approx(want["IrO2"] - want["NiFe-LDH"], abs=0.5)
    assert "iR-corrected (as supplied)" in panel.measure_note and "5 mV s⁻¹" in panel.measure_note


def test_lsv_applies_and_states_a_solution_resistance() -> None:
    area, rs = 0.196, 8.0
    e = np.linspace(1.2, 1.62, 421)
    j = kinetics._syn_j(40.0, 2.0e-6, e)
    keep = j <= 120
    raw = e[keep] + j[keep] * area / 1000 * rs  # measured without compensation
    base = {"curves": {"A": (raw, j[keep])}, "reference_electrode": "vs. RHE", "reaction": "OER", "scan_rate": 5}
    corrected = _facts(lsv(**base, r_solution_ohm=rs, area_cm2=area))
    plain = _facts(lsv(**base))
    assert corrected[("overpotential", "A", "computed")] == pytest.approx(_eta10(40.0, 2.0e-6), abs=0.5)
    assert plain[("overpotential", "A", "computed")] - corrected[("overpotential", "A", "computed")] == pytest.approx(10 * area * rs, abs=0.5)
    note = lsv(**base, r_solution_ohm=rs, area_cm2=area, ir_fraction=0.85).measure_note
    assert "Rs = 8 Ω" in note and "85%" in note
    assert "not iR-corrected" in lsv(**base).measure_note


def test_lsv_her_is_cathodic_and_the_overpotential_positive() -> None:
    e = np.linspace(-0.40, 0.05, 181)
    j = -kinetics._syn_j(120.0, 1e-2, -e + 1.23)  # cathodic: η = −E on RHE, j < 0
    panel = lsv({"Pt/C": (e, j)}, reference_electrode="RHE", reaction="HER", scan_rate="2 mV s^-1")
    f = _facts(panel)
    assert panel.matter_data["benchmark"] == -10.0
    assert f[("overpotential", "Pt/C", "computed")] == pytest.approx(_eta10(120.0, 1e-2), abs=0.5)
    exp = mint.explain(TAKEAWAY, panel, target="nature", width="single")
    assert exp.ship, exp.issues


def test_lsv_without_reaction_reports_potentials_and_their_difference() -> None:
    kw = lsv.example()
    panel = lsv(kw["curves"], reference_electrode="Ag/AgCl (3 M KCl)", scan_rate=10)
    f = _facts(panel)
    assert ("overpotential", "IrO2", "computed") not in f
    assert f[("overpotential_difference", "IrO2 vs. NiFe-LDH", "computed")] == pytest.approx(32.0, abs=0.6)
    assert panel.matter_data["reference_electrode"] == "vs. Ag/AgCl (3 M KCl)"


def test_lsv_states_a_missing_scan_rate() -> None:
    kw = {k: v for k, v in lsv.example().items() if k != "scan_rate"}
    panel = lsv(**kw)
    assert "scan rate not stated" in panel.measure_note
    assert [i for i in panel.issues if i["rule"] == "matter_condition_unstated" and i["blocks_ship"] is False]


@pytest.mark.parametrize(
    "over",
    [{"reference_electrode": None}, {"reference_electrode": ""}, {"reference_electrode": "cell"},
     {"reference_electrode": "Ag/AgCl"},  # the OER preset is on RHE
     {"reaction": "CO2RR"}, {"benchmark": -10}, {"ir_corrected": "yes"}, {"r_solution_ohm": 5.0},
     {"ir_corrected": False, "r_solution_ohm": 5.0}, {"ir_fraction": 1.5}, {"current_unit": "A"},
     {"highlight": "Pt"}, {"curves": {"A": ([1.2] * 6, [0, 1, 2, 3, 4, 5])}}],
)  # fmt: skip
def test_bad_lsv_input(over: dict) -> None:
    with pytest.raises(mint.ExplainError) as info:
        lsv(**{**lsv.example(), **over})
    assert info.value.fix_hint.strip()


# ---- tafel --------------------------------------------------------------------------------


def test_tafel_recovers_the_generated_slopes_and_exchange_currents() -> None:
    panel = tafel(**tafel.example())
    f = _facts(panel)
    for name, b, j0 in kinetics._SYN_CATALYSTS:
        assert f[("tafel_slope", name, "computed")] == pytest.approx(b, abs=0.3)
        assert f[("exchange_current_density", name, "computed")] == pytest.approx(j0, rel=0.03)
        assert panel.matter_data["fits"][name]["r2"] > 0.999
    assert f[("tafel_slope", "NiFe-LDH", "supplied")] == 41.0
    assert not [i for i in panel.issues if i["rule"] == "matter_fact_mismatch"]  # 41 is within 10% of 40
    assert "Rs = 8 Ω" in panel.measure_note
    method = next(x.method for x in panel.matter_facts if x.quantity == "tafel_slope" and x.provenance == "computed")
    assert "R² =" in method and "SE" in method and "fit range given" in method


def test_tafel_flags_a_typed_slope_the_fit_contradicts() -> None:
    panel = tafel(**{**tafel.example(), "slopes": {"NiFe-LDH": 55.0}})
    issues = [i for i in panel.issues if i["rule"] == "matter_fact_mismatch"]
    assert len(issues) == 1 and issues[0]["blocks_ship"] is False and "55" in issues[0]["message"]


def test_tafel_auto_window_finds_the_linear_region() -> None:
    kw = {k: v for k, v in tafel.example().items() if k not in ("fit_range", "slopes")}
    panel = tafel(**kw)
    for name, b, _ in kinetics._SYN_CATALYSTS:
        assert panel.matter_data["fits"][name]["slope"] == pytest.approx(b, abs=0.5)
    assert "auto-selected" in panel.matter_facts[0].method


def test_tafel_without_iR_correction_overstates_the_slope() -> None:
    kw = {k: v for k, v in tafel.example().items() if k not in ("r_solution_ohm", "slopes")}
    slope = _facts(tafel(**kw))[("tafel_slope", "NiFe-LDH", "computed")]
    assert slope > 41.0  # the uncompensated 8 Ω adds iR to the high-current end of the fit
    assert "not iR-corrected" in tafel(**kw).measure_note


def test_tafel_takes_overpotentials_without_a_reference() -> None:
    eta = np.linspace(0.15, 0.35, 41)
    j = kinetics._syn_j(50.0, 1e-4, eta + 1.23)
    f = _facts(tafel({"A": (eta, j)}, potential_kind="overpotential"))
    assert f[("tafel_slope", "A", "computed")] == pytest.approx(50.0, abs=0.3)


@pytest.mark.parametrize(
    "over",
    [{"reference_electrode": None}, {"reaction": None}, {"fit_range": (-1.0, 10.0)}, {"fit_range": (1e3, 1e4)},
     {"slopes": {"Pt": 30.0}}, {"slopes": [40.0]}, {"potential_kind": "eta"}, {"fit_decades": 0}],
)  # fmt: skip
def test_bad_tafel_input(over: dict) -> None:
    with pytest.raises(mint.ExplainError) as info:
        tafel(**{**tafel.example(), **over})
    assert info.value.fix_hint.strip()


# ---- C3 acceptance for these kinds --------------------------------------------------------


def _rules(exp) -> set[str]:
    return {str(i.get("rule")) for i in [*exp.issues, *exp.advisories]}


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_spec_round_trips_through_json(kind: str) -> None:
    panel = KINDS[kind](**KINDS[kind].example())
    again = mint.load(json.loads(json.dumps(mint.explain(TAKEAWAY, panel).to_spec())))
    assert again.panels["a"].kind == f"matter.{kind}"
    assert again.panels["a"].to_spec() == panel.to_spec()


_TARGETS = [("nature", "single", None), ("nature", "double", None)]
_SLOW_TARGETS = [("science", "single", None), ("acs", "single", None), ("aps", "single", None),
                 ("wiley", "single", None), ("nature", "single", "obsidian")]  # fmt: skip


def _ships(kind: str, journal: str, width: str, style: str | None) -> None:
    kw = {"target": journal, "width": width} | ({"style": style} if style else {})
    exp = mint.explain(TAKEAWAY, KINDS[kind](**KINDS[kind].example()), **kw)
    assert abs(exp.width_mm - JOURNALS[journal].widths_mm[width]) < 0.1
    assert exp.ship, exp.issues
    assert not (_rules(exp) & LAYOUT_RULES), exp.issues


@pytest.mark.parametrize(("journal", "width", "style"), _TARGETS)
@pytest.mark.parametrize("kind", sorted(KINDS))
def test_ships_at_nature_widths(kind: str, journal: str, width: str, style: str | None) -> None:
    _ships(kind, journal, width, style)


@pytest.mark.slow
@pytest.mark.parametrize(("journal", "width", "style"), _SLOW_TARGETS)
@pytest.mark.parametrize("kind", sorted(KINDS))
def test_ships_at_the_other_targets(kind: str, journal: str, width: str, style: str | None) -> None:
    _ships(kind, journal, width, style)


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_generic_bad_input(kind: str) -> None:
    builder = KINDS[kind]
    good = builder.example()
    cases = [{**good, "not_an_argument": 1}]
    for name in builder.positional:
        cases += [{k: v for k, v in good.items() if k != name}, {**good, name: "not data"}, {**good, name: math.nan}]
    curves = good["curves"]
    first = next(iter(curves))
    e, j = curves[first]
    cases += [{**good, "curves": {first: ([], [])}}, {**good, "curves": {first: (e, j[:-1])}},
              {**good, "curves": {first: ([math.nan] * len(e), j)}}]  # fmt: skip
    for kwargs in cases:
        with pytest.raises(mint.ExplainError) as info:
            builder(**kwargs)
        assert info.value.fix_hint.strip()


_MATH = re.compile(r"(?<!\\)\$.*?(?<!\\)\$")


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_no_raw_markup_in_figure_or_text_surfaces(kind: str) -> None:
    from matplotlib.text import Text

    exp = mint.explain(TAKEAWAY, KINDS[kind](**KINDS[kind].example()), target="nature", width="single")
    for t in exp.fig.findobj(Text):
        if t.get_visible() and t.get_text().strip():
            shown = _MATH.sub("", t.get_text()).replace(r"\$", "$")
            assert not re.search(r"[A-Za-z0-9)][_^]", shown), f"raw markup drawn: {t.get_text()!r}"
    surfaces = [exp.alt_text, exp.to_text(), *exp.panels["a"].facts, str(exp.summary()["deliver"]["caption"])]
    surfaces += [f.sentence() for f in matter_facts(exp)["a"]]
    for text in surfaces:
        assert "$" not in text and not re.search(r"[A-Za-z0-9)][_^]", text), text
