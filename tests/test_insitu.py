"""matter.pattern_stack: the lattice expansion and phase onset recovered from the synthetic
series, lists of datasets and files as input, waterfall and map styles, validation, and the C3
acceptance checks (run here too, since the generic tests see this kind only once
``mintmatter/__init__`` imports ``mintmatter.insitu``)."""

from __future__ import annotations

import json
import math

import mintfig as mint
import numpy as np
import pytest
from mintfig.specs import JOURNALS
from test_all_kinds import LAYOUT_RULES, TAKEAWAY, _rules

from mintmatter import insitu
from mintmatter._core import matter_kinds
from mintmatter.insitu import pattern_stack
from mintmatter.io import Pattern


def _facts(panel) -> dict:
    return {(f.quantity, f.item): f.value for f in panel.matter_facts}


def _d(two_theta: float) -> float:
    return insitu._SYN_LAMBDA / (2.0 * math.sin(math.radians(two_theta / 2.0)))


def test_recovers_the_built_lattice_expansion_and_spinel_onset() -> None:
    kw = pattern_stack.example()
    f = _facts(pattern_stack(**kw))
    span = kw["sequence"][-1] - kw["sequence"][0]
    for refl in ("(110)", "(200)"):
        d0, d1 = _d(f[("reflection_first", refl)]), _d(f[("reflection_last", refl)])
        assert (d1 / d0 - 1.0) / span == pytest.approx(insitu._SYN_ALPHA, rel=0.03)
        assert f[("peak_shift", refl)] < 0
    assert f[("appears_at", "Fe3O4 (311)")] == 425.0
    assert _d(f[("reflection_first", "Fe3O4 (311)")]) * math.sqrt(11) == pytest.approx(insitu._SYN_SPINEL_A, rel=0.002)
    assert f[("sequence_range", None)] == "25–575 °C"


def test_cooling_order_reports_the_disappearance() -> None:
    kw = pattern_stack.example()
    panel = pattern_stack(**{**kw, "patterns": kw["patterns"][::-1], "sequence": kw["sequence"][::-1]})
    f = _facts(panel)
    assert f[("disappears_at", "Fe3O4 (311)")] == 375.0
    assert ("appears_at", "Fe3O4 (311)") not in f
    assert f[("peak_shift", "(200)")] > 0


def test_a_list_of_patterns_or_files_is_expanded_into_arrays(tmp_path) -> None:
    kw = pattern_stack.example()
    x = np.asarray(kw["x"])
    sets = [Pattern(x=x, y=np.asarray(row)) for row in kw["patterns"]]
    extra = {k: kw[k] for k in ("reflections", "phases", "sequence_label")}
    a = pattern_stack(sets, sequence=kw["sequence"], **extra)
    files = []
    for i, row in enumerate(kw["patterns"]):
        path = tmp_path / f"scan_{i:02d}.xy"
        path.write_text("\n".join(f"{u:.3f} {v:.4f}" for u, v in zip(x, row, strict=True)))
        files.append(path)
    b = matter_kinds()["matter.pattern_stack"]([str(p) for p in files], sequence=kw["sequence"], **extra)
    assert isinstance(a.spec["patterns"], list) and isinstance(b.spec["x"], list)
    assert _facts(a)[("appears_at", "Fe3O4 (311)")] == _facts(b)[("appears_at", "Fe3O4 (311)")] == 425.0
    assert a.spec["xlabel"] == "2θ (°)"
    again = mint.load(json.loads(json.dumps(mint.explain(TAKEAWAY, b).to_spec())))
    assert again.panels["a"].to_spec() == b.to_spec()
    with pytest.raises(mint.ExplainError) as info:
        pattern_stack([sets[0]], sequence=[25.0])
    assert info.value.fix_hint


def test_map_style_and_threshold_and_trace_thinning() -> None:
    kw = pattern_stack.example()
    m = pattern_stack(**{**kw, "style": "map", "intensity_scale": "sqrt"})
    assert m.matter_data["style"] == "map" and m.matter_data["colorbar"]
    assert "√(I/Imax)" in m.measure_note
    strict = _facts(pattern_stack(**{**kw, "threshold": 0.15}))
    assert strict[("appears_at", "Fe3O4 (311)")] > 425.0
    thin = pattern_stack(**{**kw, "max_traces": 5})
    assert len(thin.matter_data["shown"]) == 5 and "5 of 12 scans shown" in thin.measure_note


@pytest.mark.parametrize(
    "over",
    [{"sequence": [25.0, 75.0, 50.0] + list(range(100, 1000, 100))}, {"patterns": [[1.0, 2.0, 3.0, 4.0, 5.0]] * 12},
     {"cmap": "jet"}, {"style": "contour"}, {"reflections": [(10.0, 11.0, "(100)")]},
     {"phases": {"X": [80.0]}}, {"threshold": 0.0}, {"intensity_scale": "log"}],
)  # fmt: skip
def test_pattern_stack_bad_input(over: dict) -> None:
    with pytest.raises(mint.ExplainError) as info:
        pattern_stack(**{**pattern_stack.example(), **over})
    assert info.value.fix_hint.strip()


# ---- Non-default map variant acceptance (default waterfall variant lives in test_all_kinds.py) ----

_MAP_VARIANT = {"style": "map", "intensity_scale": "sqrt"}
_TARGETS = [("nature", "single", None), ("nature", "double", None)]
_SLOW_TARGETS = [("science", "single", None), ("acs", "single", None), ("wiley", "single", None),
                 ("nature", "single", "obsidian")]  # fmt: skip


def _ships_map(journal: str, width: str, style: str | None) -> None:
    kw = {"target": journal, "width": width} | ({"style": style} if style else {})
    exp = mint.explain(TAKEAWAY, pattern_stack(**{**pattern_stack.example(), **_MAP_VARIANT}), **kw)
    assert abs(exp.width_mm - JOURNALS[journal].widths_mm[width]) < 0.1
    assert exp.ship, exp.issues
    assert not (_rules(exp) & LAYOUT_RULES), exp.issues


@pytest.mark.parametrize(("journal", "width", "style"), _TARGETS)
def test_map_variant_ships_at_nature_widths(journal: str, width: str, style: str | None) -> None:
    _ships_map(journal, width, style)


@pytest.mark.slow
@pytest.mark.parametrize(("journal", "width", "style"), _SLOW_TARGETS)
def test_map_variant_ships_at_other_targets(journal: str, width: str, style: str | None) -> None:
    _ships_map(journal, width, style)
