"""matter.eds_map and matter.line_profile: area, correlation and interface width recovered from
the synthetic maps and profiles, extraction from maps, calibration and colour rules, the narrow
fallback, validation, and the C3 acceptance checks (run here too, since the generic tests see
these kinds only once ``mintmatter/__init__`` imports ``mintmatter.eds``)."""

from __future__ import annotations

import json
import math
import re

import mintfig as mint
import numpy as np
import pytest
from mintfig.specs import JOURNALS
from test_all_kinds import LAYOUT_RULES, TAKEAWAY, _bad_inputs, _drawn_texts, _rules, _shown

from mintmatter import eds
from mintmatter._core import facts as matter_facts
from mintmatter.eds import eds_map, line_profile

KINDS = {"eds_map": eds_map, "line_profile": line_profile}


def _facts(panel) -> dict:
    return {(f.quantity, f.item): f.value for f in panel.matter_facts}


def _step(d: np.ndarray, x0: float, w1090: float, lo: float, hi: float) -> np.ndarray:
    return lo + (hi - lo) * 0.5 * (1.0 + eds._erf((d - x0) / (math.sqrt(2.0) * w1090 / eds._ERF_K)))


# ---- values built into the examples ----------------------------------------------------


def test_eds_map_recovers_the_built_core_area_and_colocation() -> None:
    panel = eds_map(**eds_map.example())
    f = _facts(panel)
    n = 96
    yy, xx = np.mgrid[0:n, 0:n]
    core = np.hypot(yy - 22, xx - 24) <= eds._SYN_CORE_PX
    expected = 100.0 * eds._SYN_PARTICLES * core.sum() / n**2
    assert f[("area_fraction", "Ni")] == pytest.approx(expected, abs=1.0)
    # O counts are low (15 per pixel), so Poisson noise drops part of it below the threshold.
    shell = np.hypot(yy - 22, xx - 24) <= eds._SYN_SHELL_PX
    assert f[("area_fraction", "Ni")] < f[("area_fraction", "O")] <= 100.0 * eds._SYN_PARTICLES * shell.sum() / n**2
    assert f[("correlation", "Ni and O")] > 0.4 and f[("correlation", "Co and O")] > 0.4
    assert f[("correlation", "Ni and Co")] < f[("correlation", "Ni and O")]
    assert f[("pixel_size", None)] == 2.0 and f[("field_of_view", None)] == "192 × 192 nm"
    assert "Ni (magenta), Co (cyan), O (yellow)" in panel.measure_note


def test_eds_map_rules_calibration_colours_and_overlay() -> None:
    kw = eds_map.example()
    with pytest.raises(mint.ExplainError) as info:
        eds_map(kw["maps"])
    assert info.value.rule == "matter_uncalibrated" and "nm_per_px" in info.value.fix_hint
    with pytest.raises(mint.ExplainError) as info:
        eds_map(**{**kw, "colors": {"Ni": "#E02020", "Co": "#20C020"}})
    assert info.value.rule == "matter_cvd_colours"
    two = eds_map({k: kw["maps"][k] for k in ("Ni", "Co")}, nm_per_px=2.0)
    assert "Ni (magenta), Co (green)" in two.measure_note
    four = {**kw["maps"], "C": np.ones((96, 96)).tolist()}
    with pytest.raises(mint.ExplainError):
        eds_map(four, nm_per_px=2.0)
    ok = eds_map(four, nm_per_px=2.0, overlay=["Ni", "Co"])
    assert ok.matter_data["overlay"] == ["Ni", "Co"]


def test_eds_map_row_falls_back_to_the_overlay_when_narrow() -> None:
    kw = eds_map.example()
    wide = mint.explain(TAKEAWAY, eds_map(**kw), target="nature", width="single")
    narrow = mint.explain(TAKEAWAY, eds_map(**kw), target="science", width="single")
    assert len(wide.axes["a"].images) == 4 and len(narrow.axes["a"].images) == 1
    only = mint.explain(TAKEAWAY, eds_map(**{**kw, "layout": "overlay"}), target="nature", width="double")
    assert len(only.axes["a"].images) == 1 and only.ship


def test_line_profile_recovers_the_built_interface() -> None:
    f = _facts(line_profile(**line_profile.example()))
    assert f[("interface_position", "the interface")] == pytest.approx(eds._SYN_X0_NM, abs=0.15)
    for el in ("La", "Sr"):
        assert f[("interface_width", el)] == pytest.approx(eds._SYN_W1090_NM, rel=0.12)
    assert f[("plateau_left", "La")] == pytest.approx(19.5, abs=0.4)
    assert f[("plateau_right", "La")] == pytest.approx(0.5, abs=0.4)
    assert f[("profile_length", None)] == pytest.approx(48.0)


def test_line_profile_extracted_from_maps_along_a_tilted_line() -> None:
    n, px = 80, 0.5  # nm per px
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    th = math.radians(30.0)
    u = (xx - 10) * math.cos(th) + (yy - 10) * math.sin(th)  # distance along the line, px
    rng = np.random.default_rng(2)
    a = _step(u * px, 20.0, 4.0, 50.0, 5.0) + rng.normal(0, 1.5, (n, n))
    b = _step(u * px, 20.0, 4.0, 5.0, 40.0) + rng.normal(0, 1.5, (n, n))
    end = (10 + 70 * math.cos(th), 10 + 70 * math.sin(th))
    panel = line_profile(maps={"Ga": a, "Al": b}, nm_per_px=px, start=(10, 10), end=end, width_px=7)
    f = _facts(panel)
    assert f[("interface_position", "the interface")] == pytest.approx(20.0, abs=0.3)
    assert f[("interface_width", "Ga")] == pytest.approx(4.0, rel=0.15)
    assert f[("integration_width", None)] == pytest.approx(3.5)
    assert f[("profile_length", None)] == pytest.approx(35.0, abs=0.5)
    assert "averaged across 3.5 nm (7 px)" in panel.measure_note
    # a spec built from maps= has no distance/profiles keys and still loads
    reloaded = mint.load(mint.explain("t", panel).to_spec())
    assert reloaded.panels["a"].spec == panel.spec
    with pytest.raises(mint.ExplainError) as info:
        line_profile(maps={"Ga": a}, start=(10, 10), end=end)
    assert info.value.rule == "matter_uncalibrated"


def test_line_profile_two_interfaces_and_a_flat_element() -> None:
    d = np.arange(0.0, 60.0, 0.25)
    layer = _step(d, 20.0, 2.0, 1.0, 30.0) - _step(d, 40.0, 3.0, 0.0, 29.0)
    flat = np.full(d.size, 12.0) + np.random.default_rng(4).normal(0, 0.3, d.size)
    panel = line_profile(d, {"Hf": layer, "O": flat}, interfaces=[18, 42])
    f = _facts(panel)
    assert f[("interface_position", "interface 1")] == pytest.approx(20.0, abs=0.1)
    assert f[("interface_position", "interface 2")] == pytest.approx(40.0, abs=0.1)
    assert f[("interface_width", "Hf, interface 1")] == pytest.approx(2.0, rel=0.05)
    assert f[("interface_width", "Hf, interface 2")] == pytest.approx(3.0, rel=0.05)
    assert ("interface_width", "O, interface 1") not in f
    assert any("no step" in s for s in panel.facts)


@pytest.mark.parametrize(
    ("kind", "over"),
    [("eds_map", {"layout": "grid"}), ("eds_map", {"maps": {"Ni": [[1.0] * 9] * 9, "Co": [[1.0] * 8] * 8}}),
     ("eds_map", {"overlay": ["Fe"]}), ("eds_map", {"scalebar_nm": 1000.0}), ("eds_map", {"threshold": 2.0}),
     ("line_profile", {"interfaces": [60.0]}), ("line_profile", {"maps": {"La": [[1.0] * 9] * 9}}),
     ("line_profile", {"distance_unit": "furlong"}), ("line_profile", {"profiles": {"La": [1.0] * 5}})],
)  # fmt: skip
def test_eds_bad_input(kind: str, over: dict) -> None:
    with pytest.raises(mint.ExplainError) as info:
        KINDS[kind](**{**KINDS[kind].example(), **over})
    assert info.value.fix_hint.strip()


# ---- C3 acceptance for these kinds --------------------------------------------------------


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_spec_round_trips_through_json(kind: str) -> None:
    panel = KINDS[kind](**KINDS[kind].example())
    again = mint.load(json.loads(json.dumps(mint.explain(TAKEAWAY, panel).to_spec())))
    assert again.panels["a"].kind == f"matter.{kind}"
    assert again.panels["a"].to_spec() == panel.to_spec()


_VARIANTS = {"eds_map": [{}, {"layout": "overlay"}], "line_profile": [{}]}
_TARGETS = [("nature", "single", None), ("nature", "double", None)]
_SLOW_TARGETS = [("science", "single", None), ("acs", "single", None), ("aps", "single", None),
                 ("wiley", "single", None), ("nature", "single", "obsidian")]  # fmt: skip
_CASES = [(k, i) for k in sorted(KINDS) for i in range(len(_VARIANTS[k]))]


def _ships(kind: str, variant: int, journal: str, width: str, style: str | None) -> None:
    kw = {"target": journal, "width": width} | ({"style": style} if style else {})
    exp = mint.explain(TAKEAWAY, KINDS[kind](**{**KINDS[kind].example(), **_VARIANTS[kind][variant]}), **kw)
    assert abs(exp.width_mm - JOURNALS[journal].widths_mm[width]) < 0.1
    assert exp.ship, exp.issues
    assert not (_rules(exp) & LAYOUT_RULES), exp.issues


@pytest.mark.parametrize(("journal", "width", "style"), _TARGETS)
@pytest.mark.parametrize(("kind", "variant"), _CASES)
def test_ships_at_nature_widths(kind: str, variant: int, journal: str, width: str, style: str | None) -> None:
    _ships(kind, variant, journal, width, style)


@pytest.mark.slow
@pytest.mark.parametrize(("journal", "width", "style"), _SLOW_TARGETS)
@pytest.mark.parametrize(("kind", "variant"), _CASES)
def test_ships_at_the_other_targets(kind: str, variant: int, journal: str, width: str, style: str | None) -> None:
    _ships(kind, variant, journal, width, style)


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_generic_bad_input(kind: str) -> None:
    for label, kwargs in _bad_inputs(f"matter.{kind}"):
        with pytest.raises(mint.ExplainError) as info:
            KINDS[kind](**kwargs)
        assert info.value.fix_hint.strip(), label


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_no_raw_markup_in_figure_or_text_surfaces(kind: str) -> None:
    exp = mint.explain(TAKEAWAY, KINDS[kind](**KINDS[kind].example()), target="nature", width="single")
    for text in _drawn_texts(exp.fig):
        assert not re.search(r"[A-Za-z0-9)][_^]", _shown(text)), f"raw markup drawn: {text!r}"
    surfaces = [exp.alt_text, exp.to_text(), *exp.panels["a"].facts, str(exp.summary()["deliver"]["caption"])]
    surfaces += [f.sentence() for f in matter_facts(exp)["a"]]
    for text in surfaces:
        assert "$" not in text and not re.search(r"[A-Za-z0-9)][_^]", text), text


def test_eds_map_marks_a_line_profile_path() -> None:
    import mintmatter as mm

    ex = eds_map.example()
    p = eds_map(**ex, line=((40, 20), (85, 45)))
    assert "line-profile path" in p.measure_note and mm.data(p)["line"] == ((40.0, 20.0), (85.0, 45.0))
    with pytest.raises(mint.ExplainError):
        eds_map(**ex, line=((-5, 0), (10, 10)))
