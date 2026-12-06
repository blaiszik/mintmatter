"""The materials and chemistry audit rules :func:`mintmatter.check_matter` runs.

One module per family (``general``, ``spectroscopy``, ``diffraction``, ``microscopy``,
``electrochem``, ``electronic``, ``thermo``, ``parity``, ``crosspanel``); each registers its
rules with :func:`rule`. :func:`run_rules` applies them to a figure and says, rule by rule,
what was examined. :func:`rule_table` lists them (id, tier, family, severity, blocks_ship,
scope, basis).

Each finding is an issue dict (``rule``, ``severity``, ``blocks_ship``, ``message``,
``fix_hint``, ``axes``, ``tier``, ``basis``) and, when the rule says where it points, an
optional ``where``: ``{"part": "xaxis" | "yaxis" | "image" | "colorbar" | "text" | "inset" |
"axes", "text": ..., "axes_compared": [...]}`` (any subset of those keys).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from matplotlib.figure import Figure

from . import (
    astro,
    battery,
    crosspanel,
    diffraction,
    electrochem,
    electronic,
    general,
    microscopy,
    parity,
    physics,
    spectroscopy,
    thermo,
)
from ._base import PARTS, RULES, AxesView, FigureView, Finding, Rule, finding, is_colorbar, rule

__all__ = [
    "PARTS",
    "RULES",
    "AxesView",
    "FigureView",
    "Finding",
    "Rule",
    "audited_axes",
    "finding",
    "rule",
    "rule_table",
    "run_rules",
]

_FAMILIES = (
    general,
    spectroscopy,
    diffraction,
    microscopy,
    electrochem,
    battery,
    electronic,
    thermo,
    parity,
    crosspanel,
    astro,
    physics,
)


def rule_table() -> list[dict[str, Any]]:
    """Every rule as a row: id, tier, family, severity, blocks_ship, scope, basis."""
    return [r.row() for r in RULES]


def _inside_image_axes(ax: Any, others: Iterable[Any]) -> bool:
    """True for a small image axes drawn inside another (an inset added with fig.add_axes)."""
    if not ax.images:
        return False
    p = ax.get_position()
    for o in others:
        if o is ax or not o.images:
            continue
        q = o.get_position()
        if p.x0 >= q.x0 and p.x1 <= q.x1 and p.y0 >= q.y0 and p.y1 <= q.y1 and p.width < q.width:
            return True
    return False


def audited_axes(fig: Figure, known: Iterable[str] = ()) -> list[AxesView]:
    """The axes the rules examine: visible, not colour bars, not insets of another image."""
    known = frozenset(known)
    axes = list(fig.axes)
    out: list[AxesView] = []
    for idx, ax in enumerate(axes):
        if not ax.get_visible() or is_colorbar(ax) or _inside_image_axes(ax, axes):
            continue
        out.append(AxesView(idx, ax, fig, getattr(ax, "_mintmatter", None), known, first=not out))
    return out


def _issue(r: Rule, message: str, axes: int | None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "rule": r.id,
        "severity": r.severity,
        "blocks_ship": r.blocks_ship,
        "message": str(message),
        "fix_hint": r.fix_hint,
        "axes": axes,
        "tier": r.tier,
        "basis": r.basis,
    }
    where = {**({"part": r.part} if r.part else {}), **dict(getattr(message, "where", None) or {})}
    if where:
        out["where"] = where
    return out


def run_rules(
    fig: Figure, known: Iterable[str] = (), *, tiers: Iterable[str] = ("data", "heuristic")
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Apply every rule of ``tiers`` to ``fig``.

    Returns ``(issues, checked)``. ``checked`` has one row per rule and tier: ``id``,
    ``tier``, ``family``, ``applied`` (how many axes it examined), ``findings`` and
    ``status`` ("failed", "passed", or "not_applicable" when it examined nothing). A
    finding whose message repeats one in ``known`` counts but is not issued twice.
    """
    known = frozenset(known)
    views = audited_axes(fig, known)
    tiers = set(tiers)
    issues: list[dict[str, Any]] = []
    checked: list[dict[str, Any]] = []
    for r in RULES:
        if r.tier not in tiers:
            continue
        applied = 0
        found = 0
        if r.scope == "figure":
            got = r.check(FigureView(fig, [v for v in views if v.info is not None], known))
            if got is not None:
                applied, messages = got
                for msg in messages:
                    found += 1
                    if not any(k and k in msg for k in known):
                        issues.append(_issue(r, msg, None))
        else:
            for v in views:
                if (v.info is not None) != (r.tier == "data"):
                    continue
                got = r.check(v)
                if got is None:
                    continue
                applied += 1
                for msg in got:
                    found += 1
                    if not any(k and k in msg for k in known):
                        issues.append(_issue(r, msg, v.index))
        status = "not_applicable" if applied == 0 else ("failed" if found else "passed")
        checked.append(
            {"id": r.id, "tier": r.tier, "family": r.family, "applied": applied, "findings": found, "status": status}
        )
    return issues, checked
