"""The C3 acceptance checks for every registered ``matter.*`` kind, discovered from the registry.

A new kind needs no edit here: register it with ``@matter_kind(..., example=...)``.
"""

from __future__ import annotations

import json
import math
import re

import mintfig as mint
import pytest
from mintfig.specs import JOURNALS

import mintmatter as mm

KINDS = sorted(mm.matter_kinds())
TAKEAWAY = "The panel shows the measured result"
LAYOUT_RULES = {"font_sizes", "text_overlaps"}


def _build(kind: str):
    builder = mm.matter_kinds()[kind]
    assert callable(builder.example), f"{kind} registers no example"
    return builder(**builder.example())


def _rules(exp: mint.Explanation) -> set[str]:
    return {str(i.get("rule")) for i in [*exp.issues, *exp.advisories]}


def _drawn_texts(fig) -> list[str]:
    from matplotlib.text import Text

    return [t.get_text() for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]


_MATH = re.compile(r"(?<!\\)\$.*?(?<!\\)\$")


def _shown(text: str) -> str:
    """What a reader sees outside mathtext groups (where _ and ^ are real scripts)."""
    return _MATH.sub("", text).replace(r"\$", "$")


def test_registry_is_namespaced() -> None:
    from mintfig.explainer import registered_kinds

    assert KINDS, "no matter kinds registered"
    assert all(k.startswith("matter.") for k in KINDS)
    assert set(KINDS) <= set(registered_kinds())


@pytest.mark.parametrize("kind", KINDS)
def test_spec_round_trips_through_json(kind: str) -> None:
    panel = _build(kind)
    exp = mint.explain(TAKEAWAY, panel)
    spec = json.loads(json.dumps(exp.to_spec()))
    again = mint.load(spec)
    assert again.panels["a"].kind == kind
    assert again.panels["a"].to_spec() == panel.to_spec()


@pytest.mark.parametrize("width", ["single", "double"])
@pytest.mark.parametrize("kind", KINDS)
def test_ships_at_nature_widths(kind: str, width: str) -> None:
    exp = mint.explain(TAKEAWAY, _build(kind), target="nature", width=width)
    assert abs(exp.width_mm - JOURNALS["nature"].widths_mm[width]) < 0.1
    assert exp.ship, exp.issues
    assert not (_rules(exp) & LAYOUT_RULES), exp.issues
    if width == "single":
        # Check drawn text and text surfaces on the same Nature single-column render (no raw markup).
        for text in _drawn_texts(exp.fig):
            shown = _shown(text)
            assert not re.search(r"[A-Za-z0-9)][_^]", shown), f"raw markup drawn: {text!r}"
        surfaces = [exp.alt_text, exp.to_text(), *exp.panels["a"].facts, str(exp.summary()["deliver"]["caption"])]
        surfaces += [f.sentence() for f in mm.facts(exp)["a"]]
        for text in surfaces:
            assert "$" not in text and not re.search(r"[A-Za-z0-9)][_^]", text), text


_SLOW_CASES = [
    ("science", "single", "mintfig"),
    ("acs", "single", "mintfig"),
    ("wiley", "single", "mintfig"),
    ("nature", "single", "obsidian"),
]


@pytest.mark.slow
@pytest.mark.parametrize(("journal", "width", "style"), _SLOW_CASES)
@pytest.mark.parametrize("kind", KINDS)
def test_ships_in_the_slow_matrix(kind: str, journal: str, width: str, style: str) -> None:
    if journal not in JOURNALS:
        pytest.skip(f"mintfig.specs.JOURNALS has no {journal!r} yet")
    exp = mint.explain(TAKEAWAY, _build(kind), target=journal, width=width, style=style)
    assert exp.ship, exp.issues
    assert not (_rules(exp) & LAYOUT_RULES), exp.issues


def _bad_inputs(kind: str) -> list[tuple[str, dict]]:
    """Mutations of the example: missing, empty, all-NaN, wrong type, mismatched length."""
    builder = mm.matter_kinds()[kind]
    good = builder.example()
    cases: list[tuple[str, dict]] = [("unknown argument", {**good, "not_an_argument": 1})]
    lengths = {}
    for name in builder.positional:
        value = good.get(name)
        cases.append((f"missing {name}", {k: v for k, v in good.items() if k != name}))
        cases.append((f"{name} wrong type", {**good, name: "not data"}))
        if isinstance(value, list) and value and all(isinstance(v, (int, float)) for v in value):
            lengths[name] = len(value)
            cases.append((f"{name} empty", {**good, name: []}))
            cases.append((f"{name} all NaN", {**good, name: [math.nan] * len(value)}))
    same = [n for n, ln in lengths.items() if list(lengths.values()).count(ln) > 1]
    if same:
        cases.append((f"{same[0]} mismatched", {**good, same[0]: good[same[0]][:-1]}))
    return cases


_BAD = [(kind, label, kwargs) for kind in KINDS for label, kwargs in _bad_inputs(kind)]


@pytest.mark.parametrize(("kind", "label", "kwargs"), _BAD, ids=[f"{k}-{lbl}" for k, lbl, _ in _BAD])
def test_bad_input_raises_explain_error(kind: str, label: str, kwargs: dict) -> None:
    with pytest.raises(mint.ExplainError) as info:
        mm.matter_kinds()[kind](**kwargs)
    assert info.value.fix_hint.strip()
