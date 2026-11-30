"""matter.phase_diagram and matter.pourbaix: values recovered from the synthetic diagrams (the
eutectic, the lever rule, the water lines), validation, and the C3 acceptance checks (run here
too, since the generic tests see these kinds only once ``mintmatter/__init__`` imports
``mintmatter.phase``)."""

from __future__ import annotations

import json
import math
import re

import mintfig as mint
import pytest
from mintfig.specs import JOURNALS

from mintmatter import phase
from mintmatter._core import facts as matter_facts
from mintmatter.phase import phase_diagram, pourbaix

KINDS = {"phase_diagram": phase_diagram, "pourbaix": pourbaix}
TAKEAWAY = "The panel shows the measured result"
LAYOUT_RULES = {"font_sizes", "text_overlaps"}


def _facts(panel) -> dict:
    return {(f.quantity, f.item, f.provenance): f.value for f in panel.matter_facts}


# ---- binary phase diagram -----------------------------------------------------------------


def test_phase_diagram_recovers_the_eutectic_and_the_lever_rule() -> None:
    panel = phase_diagram(**phase_diagram.example())
    f = _facts(panel)
    x_e, t_e = phase._SYN_EUTECTIC
    assert f[("invariant_temperature", "eutectic L → α + β", "computed")] == pytest.approx(t_e, abs=1e-6)
    assert f[("invariant_composition", "eutectic L → α + β", "computed")] == pytest.approx(x_e, abs=1e-6)
    # Lever rule at 20 at% B, 640 °C, from the straight solidus (0, 960)–(12, 580) and liquidus (0, 960)–(40, 580).
    x_s, x_l = 12.0 * 320 / 380, 40.0 * 320 / 380
    f_liquid = (20.0 - x_s) / (x_l - x_s)
    state = "20 at% B, 640 °C"
    assert f[("phases_present", state, "computed")] == "α + L"
    assert f[("phase_fraction", f"L at {state}", "computed")] == pytest.approx(100 * f_liquid, abs=0.05)
    assert f[("phase_fraction", f"α at {state}", "computed")] == pytest.approx(100 * (1 - f_liquid), abs=0.05)
    crossed = panel.matter_data["composition_line"]
    assert [s[0] for s in crossed["sequence"]] == ["L", "L + α", "α + β"]
    assert crossed["temperatures"] == pytest.approx([960 - 30 / 40 * 380, 580.0])


def test_a_misplaced_invariant_is_snapped_and_flagged() -> None:
    kw = phase_diagram.example()
    panel = phase_diagram(**{**kw, "invariants": [("eutectic", 43.0, 590.0, "L → α + β")]})
    f = _facts(panel)
    assert f[("invariant_composition", "eutectic L → α + β", "computed")] == pytest.approx(40.0)
    assert [i for i in panel.issues if i["rule"] == "matter_fact_mismatch"]
    off = phase_diagram(**{**kw, "invariants": [("peritectic", 60.0, 300.0)]})
    assert [i for i in off.issues if i["rule"] == "matter_invariant_off_curves"]


def test_single_phase_state_point() -> None:
    panel = phase_diagram(**{**phase_diagram.example(), "lever": (50.0, 900.0)})
    assert _facts(panel)[("phases_present", "50 at% B, 900 °C", "computed")] == "L"


# ---- Pourbaix -----------------------------------------------------------------------------


def test_pourbaix_point_window_and_species_range() -> None:
    panel = pourbaix(**pourbaix.example())
    f = _facts(panel)
    assert f[("stable_species", "pH 7, 0.2 V vs. SHE", "computed")] == "Fe2O3"
    assert f[("water_stability", "operating window", "computed")] == "inside"
    assert f[("stability_ph_range", "Fe^{2+}", "computed")] == "0–9"
    assert f[("stability_potential_range", "Fe^{2+}", "computed")] == "-0.618 to 0.771 V"
    lines = panel.matter_data["water_lines"]
    assert lines["o2_at_ph0"] == pytest.approx(1.229, abs=1e-4) and lines["h2_at_ph0"] == 0.0
    assert lines["slope_v_per_ph"] == pytest.approx(-0.05916, abs=1e-5)
    assert "25 °C, ion activity 10⁻⁶" in panel.measure_note


def test_pourbaix_window_outside_water() -> None:
    panel = pourbaix(**{**pourbaix.example(), "window": ((0.0, 2.0), (1.0, 1.5))})
    assert _facts(panel)[("water_stability", "operating window", "computed")] == "outside"
    assert "above O2 evolution" in " ".join(panel.facts)
    hot = pourbaix(**{**pourbaix.example(), "temperature_c": 80.0})
    assert hot.matter_data["water_lines"]["slope_v_per_ph"] == pytest.approx(-math.log(10) * 8.314462618 * 353.15 / 96485.33212)


# ---- validation -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "over"),
    [("phase_diagram", {"composition_unit": "ppm"}), ("phase_diagram", {"boundaries": {"l": ([0, 150], [900, 500])}}),
     ("phase_diagram", {"fields": [(50.0, 850.0)]}), ("phase_diagram", {"invariants": [("triple", 40.0, 580.0)]}),
     ("phase_diagram", {"lever": (30.0,)}), ("phase_diagram", {"composition_line": 140.0}),
     ("phase_diagram", {"boundaries": {"l": ([0, 50, 100], [900, 500])}}), ("phase_diagram", {"components": ("A",)}),
     ("pourbaix", {"regions": {"Fe": [(0, 0), (1, 1)]}}), ("pourbaix", {"regions": {"Fe": [(0, 0), (1, 1), (2, 2)]}}),
     ("pourbaix", {"species": "Cu"}), ("pourbaix", {"activity": 2.0}), ("pourbaix", {"point": (7.0,)}),
     ("pourbaix", {"window": ((8.0, 6.0), (0.0, 0.3))})],
)  # fmt: skip
def test_bad_phase_input(kind: str, over: dict) -> None:
    builder = KINDS[kind]
    with pytest.raises(mint.ExplainError) as info:
        builder(**{**builder.example(), **over})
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
        cases += [{k: v for k, v in good.items() if k != name}, {**good, name: "not data"}, {**good, name: math.nan},
                  {**good, name: []}]  # fmt: skip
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
