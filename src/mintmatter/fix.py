"""``mm.fix``: apply the mechanical, safe fixes for heuristic-tier findings on a Matplotlib figure.

Only presentation changes: the direction of an axis, its limits, its aspect, a colour map.
The plotted data are never touched. Findings that need knowledge the figure does not hold
(the reference electrode, the scan rate, a scale bar's length) are returned for a person.
"""

from __future__ import annotations

import math
from typing import Any

import mintfig as mint
from matplotlib.figure import Figure

from .rules import run_rules
from .rules.general import BANNED_CMAPS

__all__ = ["fix"]

#: What replaces a banned colour map (perceptually uniform, colour-blind safe).
REPLACEMENT_CMAP = "viridis"


def _invert_x(ax: Any) -> str:
    x0, x1 = ax.get_xlim()
    ax.set_xlim(max(x0, x1), min(x0, x1))
    return f"reversed the x axis ({x1:.4g} to {x0:.4g}, high to low)"


def _tidy_range(lo: float, hi: float) -> tuple[float, float]:
    """``(lo, hi)`` widened outward to the nearest ticks of a 1-2-2.5-5 step (about six
    intervals): "-3.478 to 0.4561" -> "-4 to 1"."""
    from matplotlib.ticker import MaxNLocator

    if not hi > lo:
        return lo, hi
    ticks = MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, hi)
    step = float(ticks[1] - ticks[0]) if len(ticks) > 1 else hi - lo
    t_lo = max((float(t) for t in ticks if t <= lo), default=lo)
    t_hi = min((float(t) for t in ticks if t >= hi), default=hi)
    t_lo = t_lo if t_lo <= lo else math.floor(lo / step) * step
    t_hi = t_hi if t_hi >= hi else math.ceil(hi / step) * step
    return round(t_lo, 12), round(t_hi, 12)


def _square(ax: Any) -> str:
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    lo, hi = _tidy_range(min(x0, x1, y0, y1), max(x0, x1, y0, y1))
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    return f"set equal limits ({lo:g} to {hi:g}) and equal aspect"


def _equal(ax: Any) -> str:
    ax.set_aspect("equal", adjustable="box")
    return "set equal aspect (one Z' unit as long as one −Z'' unit)"


def _recolour(ax: Any) -> str:
    swapped = []
    targets = [ax, *getattr(ax, "child_axes", ())]
    bars = [cb for cax in ax.figure.axes if (cb := getattr(cax, "_colorbar", None)) is not None]
    for a in targets:
        for artist in [*a.images, *a.collections]:
            cmap = getattr(artist, "cmap", None)
            name = str(getattr(cmap, "name", "") or "")
            if name.removesuffix("_r").lower() in BANNED_CMAPS:
                artist.set_cmap(REPLACEMENT_CMAP + ("_r" if name.endswith("_r") else ""))
                swapped.append(name)
                # The bar follows its image through a callback, which a figure loaded from a
                # pickle no longer has: redraw every bar of this artist from it directly.
                for cb in bars:
                    if cb.mappable is artist:
                        cb.update_normal(artist)
    return f"replaced the colour map {', '.join(sorted(set(swapped)))} with {REPLACEMENT_CMAP!r}"


_FIXES = {
    "matter_axis_not_reversed": _invert_x,
    "matter_parity_not_square": _square,
    "matter_nyquist_not_equal": _equal,
    "matter_banned_colormap": _recolour,
}


def fix(fig_or_exp: Figure | mint.Explanation) -> dict[str, Any]:
    """Apply the safe fixes for heuristic-tier findings in place and report them.

    Fixes: reverse an IR / NMR / XPS x axis plotted ascending; give a parity plot equal
    limits and aspect; give a Nyquist plot equal aspect; replace a rainbow colour map with
    ``viridis``. Returns ``{"changed": [{rule, axes, action}], "needs_human": [{rule, axes,
    message, fix_hint}], "remaining": [rule ids still found after the fixes]}``. Axes that
    are mintmatter panels (data tier) are left alone: rebuild those from their arguments.
    """
    from ._plotly_audit import fix_plotly_matter, is_plotly_figure

    if is_plotly_figure(fig_or_exp):
        return fix_plotly_matter(fig_or_exp)

    fig = fig_or_exp.fig if hasattr(fig_or_exp, "fig") else fig_or_exp
    if not isinstance(fig, Figure):
        raise mint.ExplainError(
            f"fix() needs a Matplotlib Figure, Plotly Figure, or mint.Explanation, got {type(fig_or_exp).__name__}.",
            fix_hint="Pass the figure (plt.gcf(), exp.fig, or a Plotly go.Figure).",
        )
    issues, _ = run_rules(fig, tiers=("heuristic",))
    changed: list[dict[str, Any]] = []
    needs_human: list[dict[str, Any]] = []
    done: set[tuple[str, int | None]] = set()
    for issue in issues:
        rule_id, idx = issue["rule"], issue.get("axes")
        action = _FIXES.get(rule_id)
        if action is None or idx is None:
            needs_human.append({k: issue[k] for k in ("rule", "axes", "message", "fix_hint")})
            continue
        if (rule_id, idx) in done:
            continue
        done.add((rule_id, idx))
        changed.append({"rule": rule_id, "axes": idx, "action": action(fig.axes[idx])})
    remaining, _ = run_rules(fig, tiers=("heuristic",))
    return {
        "changed": changed,
        "needs_human": needs_human,
        "remaining": sorted({i["rule"] for i in remaining}),
    }
