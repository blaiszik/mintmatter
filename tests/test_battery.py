"""matter.gcd, matter.dqdv, matter.cycling, matter.rate_capability: values recovered from the
synthetic generators, BioLogic files with and without a capacity column, validation, and the C3
acceptance checks (run here too, since the generic tests see these kinds only once
``mintmatter/__init__`` imports ``mintmatter.battery``)."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import mintfig as mint
import numpy as np
import pytest
from mintfig.specs import JOURNALS

from mintmatter import battery
from mintmatter._core import facts as matter_facts
from mintmatter.battery import cycling, dqdv, gcd, rate_capability

FIX = Path(__file__).parent / "fixtures"
WITH_Q, NO_Q = FIX / "gcd_biologic_capacity.mpt", FIX / "gcd_biologic_nocapacity.mpt"
KINDS = {"gcd": gcd, "dqdv": dqdv, "cycling": cycling, "rate_capability": rate_capability}
TAKEAWAY = "The panel shows the measured result"
LAYOUT_RULES = {"font_sizes", "text_overlaps"}


def _facts(panel) -> dict:
    return {(f.quantity, f.item, f.provenance): f.value for f in panel.matter_facts}


# ---- values built into the examples ----------------------------------------------------


def test_gcd_recovers_the_generated_capacity_fade_and_efficiency() -> None:
    f = _facts(gcd(**gcd.example()))
    q0, mass_g = battery._SYN_Q0, battery._SYN_MASS_MG / 1000.0
    assert f[("discharge_capacity", "cycle 1", "computed")] == pytest.approx(q0 / mass_g, rel=1e-3)
    q100 = q0 * (1 - battery._SYN_FADE * 99) / mass_g
    assert f[("discharge_capacity", "cycle 100", "computed")] == pytest.approx(q100, rel=1e-3)
    assert f[("coulombic_efficiency", "cycle 1", "computed")] == pytest.approx(100 * battery._SYN_CE1, abs=0.01)
    # Hysteresis tracks the generated polarisation (40 mV, +0.4 mV per cycle).
    h1, h100 = f[("voltage_hysteresis", "cycle 1", "computed")], f[("voltage_hysteresis", "cycle 100", "computed")]
    assert 30.0 < h1 < 45.0 and 30.0 < h100 - h1 < 45.0
    assert 3.7 < f[("average_discharge_voltage", "cycle 1", "computed")] < 3.95


def test_dqdv_recovers_the_generated_peak_positions_and_shift() -> None:
    panel = dqdv(**dqdv.example())
    peaks = panel.matter_data["peaks"]
    pol1 = battery._SYN_POL[0]
    centres = [v for v, _, _ in battery._SYN_FEATURES]
    assert peaks[1]["charge"] == pytest.approx([c + pol1 / 2 for c in centres], abs=0.005)
    assert peaks[1]["discharge"] == pytest.approx([c - pol1 / 2 for c in centres], abs=0.005)
    shift = 1000 * battery._SYN_POL[1] * 99 / 2  # each branch moves half the added polarisation
    moves = panel.matter_data["peak_shifts"]
    assert [round(s["shift_mv"] / shift) for s in moves] == [1, 1, 1, -1, -1, -1]
    assert all(abs(abs(s["shift_mv"]) - shift) < 3.0 for s in moves)
    assert "10 mV bins, 3-bin moving average" in panel.measure_note


def test_dqdv_binning_and_smoothing_are_parameters() -> None:
    panel = dqdv(**{**dqdv.example(), "bin_mv": 5.0, "smooth_bins": 1})
    assert panel.matter_data["bin_mv"] == pytest.approx(5.0) and panel.matter_data["smooth_bins"] == 1
    assert "5 mV bins, no smoothing" in panel.measure_note
    with pytest.raises(mint.ExplainError) as info:
        dqdv(**{**dqdv.example(), "smooth_bins": 4})
    assert "odd" in str(info.value) and info.value.fix_hint


def test_cycling_recovers_the_generated_fade() -> None:
    panel = cycling(**cycling.example())
    f = _facts(panel)
    assert f[("capacity_retention", "Coated NMC811, cycle 300", "computed")] == pytest.approx(100 * (1 - 0.0006 * 299), abs=0.3)
    assert f[("capacity_retention", "Coated NMC811, cycle 100", "computed")] == pytest.approx(100 * (1 - 0.0006 * 99), abs=0.3)
    assert f[("capacity_retention", "Bare NMC811, cycle 300", "computed")] == pytest.approx(100 * (1 - 0.0010 * 299), abs=0.3)
    # Bare fades 0.10% of cycle 1 per cycle, so it reaches 80% near cycle 201.
    assert abs(f[("retention_threshold_cycle", "Bare NMC811", "computed")] - 201) <= 3
    assert f[("retention_threshold_cycle", "Coated NMC811", "computed")] == "not reached"
    assert 99.6 < f[("mean_coulombic_efficiency", "Coated NMC811", "computed")] < 99.9
    assert "cycles 2 to 300" in next(x for x in panel.facts if x.startswith("Mean coulombic efficiency of Coated"))


def test_cycling_checks_a_supplied_efficiency_and_retention_options() -> None:
    kw = cycling.example()
    cell = kw["cells"]["Coated NMC811"]
    eff = (100 * np.asarray(cell["discharge"]) / np.asarray(cell["charge"]) - 0.5).tolist()
    panel = cycling(**{**kw, "cells": {"Coated NMC811": {**cell, "efficiency": eff}}})
    assert [i for i in panel.issues if i["rule"] == "matter_fact_mismatch" and i["blocks_ship"] is False]
    ret = cycling(**{**kw, "y": "retention", "reference_cycle": 3, "ce_range": (10, 50)})
    f = _facts(ret)
    assert f[("initial_capacity", "Coated NMC811", "computed")] == pytest.approx(kw["cells"]["Coated NMC811"]["discharge"][2], abs=0.05)
    assert "cycles 10 to 50" in " ".join(ret.facts)


def test_rate_capability_recovers_the_generated_means() -> None:
    panel = rate_capability(**rate_capability.example())
    f = _facts(panel)

    def law(q0: float, r_half: float, r: float) -> float:
        return q0 / (1 + (r / r_half) ** 1.2)

    for rate, label in ((0.1, "0.1C"), (1.0, "1C"), (5.0, "5C")):
        assert f[("rate_capacity", f"Porous graphite at {label}", "computed")] == pytest.approx(law(372, 2.0, rate), abs=0.6)
        assert f[("rate_capacity", f"Graphite at {label}", "computed")] == pytest.approx(law(360, 0.8, rate), abs=0.6)
    kept = 100 * law(372, 2.0, 5.0) / law(372, 2.0, 0.1)
    assert f[("high_rate_retention", "Porous graphite", "computed")] == pytest.approx(kept, abs=0.3)
    assert f[("capacity_recovery", "Graphite", "computed")] == pytest.approx(100.0, abs=0.5)
    assert [b[2] for b in panel.matter_data["schedule"]] == [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 0.1]


# ---- instrument files -------------------------------------------------------------------


@pytest.mark.parametrize("path", [WITH_Q, NO_Q], ids=["capacity column", "no capacity column"])
def test_gcd_from_a_biologic_file(path: Path) -> None:
    panel = gcd(path, reference_electrode="Li/Li+", mass_mg=8.0)
    f = _facts(panel)
    # The file's generator: Qdis(n) = 1.600 (1 − 0.01 n) mA h for EC-Lab cycles n = 0..4, CE 0.90 then 0.995.
    assert panel.matter_data["shown"] == [1, 2, 3, 4, 5]
    assert f[("discharge_capacity", "cycle 1", "computed")] == pytest.approx(1.600 / 0.008, rel=1e-3)
    assert f[("discharge_capacity", "cycle 5", "computed")] == pytest.approx(1.536 / 0.008, rel=1e-3)
    assert f[("coulombic_efficiency", "cycle 1", "computed")] == pytest.approx(90.0, abs=0.05)
    method = "from the file's capacity column" if path == WITH_Q else "integrated from current and time"
    assert method in panel.measure_note
    assert "$file" not in json.dumps(panel.to_spec())  # the spec holds the arrays, not the file


def test_both_files_give_the_same_cycles() -> None:
    a = gcd(WITH_Q).matter_data["capacities"]  # the capacity file names its reference electrode
    b = gcd(NO_Q, reference_electrode="Li/Li+").matter_data["capacities"]
    for n in a:
        for br in a[n]:
            assert a[n][br] == pytest.approx(b[n][br], rel=1e-4)
    assert gcd(WITH_Q).matter_data["reference_electrode"] == "vs. Li/Li^+"


def test_a_file_without_a_reference_electrode_needs_one() -> None:
    with pytest.raises(mint.ExplainError) as info:
        gcd(NO_Q)
    assert "reference_electrode" in info.value.fix_hint and "Li/Li+" in info.value.fix_hint
    assert gcd(NO_Q, reference_electrode="cell").matter_data["reference_electrode"] is None


@pytest.mark.parametrize("path", [WITH_Q, NO_Q], ids=["capacity column", "no capacity column"])
def test_cycling_and_dqdv_from_a_biologic_file(path: Path) -> None:
    f = _facts(cycling(path))
    name = path.stem.replace("_", " ")
    assert f[("capacity_retention", f"{name}, cycle 5", "computed")] == pytest.approx(96.0, abs=0.05)
    assert f[("mean_coulombic_efficiency", name, "computed")] == pytest.approx(99.5, abs=0.05)
    d = dqdv(path, reference_electrode="Li/Li+")
    assert d.matter_data["peaks"][1]["charge"][0] == pytest.approx(3.72 + 0.020, abs=0.01)


def test_a_file_of_another_technique_is_refused() -> None:
    with pytest.raises(mint.ExplainError) as info:
        gcd(FIX / "cv_biologic.mpt", reference_electrode="Ag/AgCl")
    assert "galvanostatic" in str(info.value) and info.value.fix_hint


def test_a_file_spec_rebuilds_without_the_file() -> None:
    exp = mint.explain(TAKEAWAY, gcd(NO_Q, reference_electrode="Li/Li+"))
    again = mint.load(json.loads(json.dumps(exp.to_spec())))
    assert again.panels["a"].to_spec() == exp.panels["a"].to_spec()


# ---- validation -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "over"),
    [("gcd", {"reference_electrode": None}), ("gcd", {"reference_electrode": "  "}), ("gcd", {"area_cm2": 1.0}),
     ("gcd", {"mass_mg": None, "capacity_unit": "mAh/g", "area_cm2": 1.0}), ("gcd", {"show": [7]}),
     ("gcd", {"cycles": {}}), ("gcd", {"cycles": {1: {"charging": ([0, 1, 2], [3, 4, 4.2])}}}),
     ("gcd", {"cycles": {1: {"charge": ([0, -1, 2], [3, 4, 4.2])}}}), ("gcd", {"cycles": {"x": {"charge": ([0, 1, 2], [3, 4, 4.2])}}}),
     ("gcd", {"first_branch": "lithiation"}), ("dqdv", {"bin_mv": 0}), ("dqdv", {"bin_mv": 900.0}),
     ("cycling", {"cells": {"A": {"cycle": [1, 1, 2], "discharge": [1.0, 1.0, 1.0]}}}),
     ("cycling", {"cells": {"A": {"cycle": [1, 2], "discharge": [1.0, 1.0], "capacity": [1, 1]}}}),
     ("cycling", {"report_cycles": [9999]}), ("cycling", {"y": "fade"}), ("cycling", {"retention_threshold": 0}),
     ("rate_capability", {"series": {"A": {"cycle": [1, 2], "capacity": [1.0, 1.0], "rate": [1.0, 1.0]}}}),
     ("rate_capability", {"rate_unit": "Hz"})],
)  # fmt: skip
def test_bad_battery_input(kind: str, over: dict) -> None:
    builder = KINDS[kind]
    with pytest.raises(mint.ExplainError) as info:
        builder(**{**builder.example(), **over})
    assert info.value.fix_hint.strip()


def test_rate_schedules_must_agree() -> None:
    kw = rate_capability.example()
    other = dict(kw["series"]["Graphite"])
    other["rate"] = [r * 2 for r in other["rate"]]
    with pytest.raises(mint.ExplainError) as info:
        rate_capability(**{**kw, "series": {**kw["series"], "Graphite": other}})
    assert "disagree" in str(info.value)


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
