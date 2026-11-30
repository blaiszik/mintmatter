"""Catalysis: free-energy reaction profiles (``matter.reaction_profile``) and Sabatier
activity volcanoes (``matter.volcano``)."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from mintfig._explain.core import PT_TO_MM

from ._core import (
    QUANTITY_LABELS,
    Fact,
    MatterCtx,
    as_1d,
    as_float,
    check_supplied,
    fact_mismatch_issue,
    fail,
    matter_kind,
    matter_panel,
    one_of,
    same_length,
)
from ._style import advise_dropped, clean_axes
from ._style import ring_offsets as _ring
from ._text import chem
from .electrochem import _Placer  # LabelPlacer with the offset-strategy call shape

__all__ = ["reaction_profile", "volcano"]

QUANTITY_LABELS.update(
    {
        "limiting_step": "Limiting step",
        "limiting_step_dg": "Limiting-step ΔG",
        "overpotential": "Overpotential η",
        "volcano_apex": "Volcano apex",
        "apex_activity": "Activity at the apex",
        "best_catalyst": "Most active catalyst",
        "apex_distance": "Descriptor offset from the apex",
        "activity_gap": "Activity below the apex",
        "catalysts": "Catalysts compared",
    }
)

_NUMBER = re.compile(r"[-+−]?\d+(?:\.\d+)?")


def _num(text: str) -> float | None:
    hit = _NUMBER.search(text)
    return float(hit.group().replace("−", "-")) if hit else None


def _signed(v: float, digits: int = 2) -> str:
    return (f"{v:+.{digits}f}" if abs(v) >= 0.5 * 10**-digits else f"{0:.{digits}f}").replace("-", "\N{MINUS SIGN}")


# --------------------------------------------------------------------------- #
# reaction_profile
# --------------------------------------------------------------------------- #


def _example_reaction_profile() -> dict[str, Any]:
    """Synthetic OER free-energy profiles at the equilibrium potential (U = 1.23 V)."""
    return {
        "steps": ["* + H2O", "*OH", "*O", "*OOH", "* + O2"],
        "pathways": {
            "RuO2(110)": [0.00, -0.35, 0.12, 0.68, 0.00],
            "Ni–Fe–N6": [0.00, -0.10, 0.08, 0.34, 0.00],
        },
        "highlight": "Ni–Fe–N6",
        "conditions": "OER at U = 1.23 V vs. RHE, 298 K",
        "potential": 1.23,
        "equilibrium_potential": 1.23,
        "title": "The dual site halves the limiting step",
    }


@matter_kind("reaction_profile", positional=("steps", "pathways"), example=_example_reaction_profile)
def reaction_profile(
    steps: Sequence[str],
    pathways: Mapping[str, Sequence[float]],
    *,
    highlight: str | None = None,
    rds: tuple[str, int, str] | None = None,
    unit: str = "eV",
    conditions: str | None = None,
    title: str | None = None,
    height_mm: float = 64.0,
    potential: float | None = None,
    equilibrium_potential: float | None = None,
    process: str = "oxidation",
    overpotential: float | None = None,
) -> Any:
    """Stepwise free-energy diagram: one bar per intermediate, one row per pathway.

    For each pathway the limiting step (the largest uphill ΔG between consecutive
    intermediates) is computed. With ``potential`` (the U the energies are drawn at, V)
    and ``equilibrium_potential`` (1.23 V for OER/ORR), the overpotential follows from the
    computational hydrogen electrode, one proton-electron transfer per step:
    η = ΔG_max/e + (U − U_eq) for an ``process="oxidation"`` (OER), η = ΔG_max/e − (U − U_eq)
    for a reduction (ORR, HER, CO2RR). ``rds=(pathway, step index, label)`` and
    ``overpotential`` are kept as supplied values and checked against the computed ones.
    ``conditions`` (``"U = 0 V vs. RHE, 298 K"``) is shown when given; left out, the figure
    does not state the potential and temperature and a ``matter_condition_unstated``
    advisory says so.
    """
    if isinstance(steps, (str, bytes)) or not isinstance(steps, Sequence):
        fail(f"steps must be a list of intermediate names, got {type(steps).__name__}.", "Pass steps=['*', '*OH', '*O'].")
    step_list = [str(s) for s in steps]
    if len(step_list) < 2 or any(not s.strip() for s in step_list):
        fail("steps needs at least two named intermediates.", "Pass steps=['* + H2O', '*OH', ...].")
    if not isinstance(pathways, Mapping) or not pathways:
        fail("pathways must map names to one free energy per step.", "Pass pathways={'catalyst': [0.0, -0.3, ...]}.")
    paths: dict[str, np.ndarray] = {}
    for name, vals in pathways.items():
        if not isinstance(name, str) or not name.strip():
            fail(f"pathway names must be text, got {name!r}.", "Name each pathway.")
        paths[name] = as_1d(vals, f"pathways[{name!r}]")
        same_length(steps=step_list, **{f"pathways[{name!r}]": paths[name]})
    names = list(paths)
    if highlight is not None and highlight not in paths:
        fail(f"highlight={highlight!r} is not one of the pathways ({', '.join(names)}).", "Pass a pathway name.")
    focus = highlight if highlight is not None else names[-1]
    for label, val in (("unit", unit), ("conditions", conditions)):
        if not isinstance(val, str) and not (label == "conditions" and val is None):
            fail(f"{label} must be text.", f"Pass {label}= as a string.")
    conditions = conditions.strip() if conditions and conditions.strip() else None
    if title is not None and not isinstance(title, str):
        fail("title must be text.", "Pass title= as a string.")
    height = as_float(height_mm, "height_mm", positive=True)
    proc = one_of(process, "process", ("oxidation", "reduction"))
    u = as_float(potential, "potential") if potential is not None else None
    u_eq = as_float(equilibrium_potential, "equilibrium_potential") if equilibrium_potential is not None else None
    n = len(step_list)
    rds_given = None
    if rds is not None:
        if isinstance(rds, (str, bytes)) or not isinstance(rds, Sequence) or len(rds) != 3:
            fail("rds must be (pathway, step index, label).", "Pass rds=('catalyst', 2, 'RDS').")
        if rds[0] not in paths:
            fail(f"rds names {rds[0]!r}, which is not a pathway.", f"Use one of: {', '.join(names)}.")
        idx = int(as_float(rds[1], "rds step index", minimum=0, maximum=n - 2))
        rds_given = (str(rds[0]), idx, str(rds[2]))

    # ---- facts ------------------------------------------------------------------------
    is_ev = chem(unit, "plain").strip() == "eV"
    fact_list: list[Fact] = []
    issues: list[dict[str, Any]] = []
    limit: dict[str, dict[str, Any]] = {}
    for name, g in paths.items():
        dg = np.diff(g)
        i = int(np.argmax(dg))
        info: dict[str, Any] = {"index": i, "dg": float(dg[i]), "from": step_list[i], "to": step_list[i + 1]}
        where = f"{chem(step_list[i], 'plain')} → {chem(step_list[i + 1], 'plain')}"
        fact_list.append(Fact("limiting_step", where, item=name, method="largest ΔG between consecutive intermediates"))
        fact_list.append(Fact("limiting_step_dg", round(info["dg"], 4), unit, item=name, method=f"step {where}"))
        if u is not None and u_eq is not None and is_ev:
            sign = 1.0 if proc == "oxidation" else -1.0
            info["eta"] = info["dg"] + sign * (u - u_eq)
            fact_list.append(Fact(
                "overpotential", round(info["eta"], 4), "V", item=name,
                method=f"computational hydrogen electrode, one e⁻ per step: ΔGmax/e {'+' if sign > 0 else '−'} "
                       f"(U − Ueq), U = {u:g} V, Ueq = {u_eq:g} V",
            ))  # fmt: skip
        limit[name] = info
    if rds_given is not None:
        path, idx, label = rds_given
        computed = Fact("limiting_step", f"{chem(step_list[limit[path]['index']], 'plain')} → "
                        f"{chem(step_list[limit[path]['index'] + 1], 'plain')}", item=path)  # fmt: skip
        claimed = Fact("limiting_step", f"{chem(step_list[idx], 'plain')} → {chem(step_list[idx + 1], 'plain')}",
                       item=path, method="rds= supplied by the caller", provenance="supplied")  # fmt: skip
        fact_list.append(claimed)
        if idx != limit[path]["index"]:
            issues.append(fact_mismatch_issue(computed, claimed, "same step"))
        value = _num(label)
        if value is not None:
            twin = next(f for f in fact_list if f.quantity == "limiting_step_dg" and f.item == path)
            supplied, issue = check_supplied(twin, value, rel_tol=0.0, abs_tol=0.02)
            fact_list.append(supplied)
            if issue is not None:
                issues.append(issue)
    if overpotential is not None:
        value = as_float(overpotential, "overpotential")
        twin = next((f for f in fact_list if f.quantity == "overpotential" and f.item == focus), None)
        if twin is None:
            fact_list.append(Fact("overpotential", value, "V", item=focus, method="supplied by the caller", provenance="supplied"))
        else:
            supplied, issue = check_supplied(twin, value, rel_tol=0.0, abs_tol=0.02)
            fact_list.append(supplied)
            if issue is not None:
                issues.append(issue)

    # ---- drawing ------------------------------------------------------------------------
    def _draw(ax: Axes, m: MatterCtx) -> None:
        clean_axes(ax, m, grid_x=False, grid_y=True)
        half = 0.24
        xs = np.arange(n, dtype=float)
        all_g = np.concatenate([[0.0], *paths.values()])
        lo, hi = float(all_g.min()), float(all_g.max())
        pad = max(0.3, 0.22 * (hi - lo))
        ax.set_xlim(-0.55, n - 0.45)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xticks(xs)
        ax.set_xticklabels([m.chem(s) for s in step_list], fontsize=m.tick_pt)
        ax.set_xlabel("Reaction coordinate", fontsize=m.label_pt)
        ax.set_ylabel(m.chem(f"ΔG ({unit})"), fontsize=m.label_pt)
        m.refit(ax)
        w_mm, _h = m.axes_mm(ax)
        pitch = w_mm / n
        if max(m.text_mm(m.chem(s), m.tick_pt) for s in step_list) > 0.92 * pitch:
            for t in ax.get_xticklabels():
                t.set_rotation(35)
                t.set_ha("right")
                t.set_rotation_mode("anchor")
            m.refit(ax)
        ax.axhline(0.0, color=m.theme.axis, lw=m.lw(0.7), ls=":", zorder=1)
        col_f = m.accent(0)
        order = [nm for nm in names if nm != focus] + [focus]
        for name in order:
            g = paths[name]
            is_f = name == focus
            col = col_f if is_f else m.theme.muted
            for i in range(n):
                ax.plot([xs[i] - half, xs[i] + half], [g[i], g[i]], color=col, lw=m.lw(2.4 if is_f else 1.8),
                        solid_capstyle="butt", zorder=5 if is_f else 3)  # fmt: skip
                if i + 1 < n:
                    ax.plot([xs[i] + half, xs[i + 1] - half], [g[i], g[i + 1]], color=col,
                            lw=m.lw(0.9 if is_f else 0.8), ls="--", alpha=0.85, zorder=4 if is_f else 2)  # fmt: skip
        pl = _Placer(ax, m, margin_mm=0.35)
        pl.add_zero_line()
        for name in order:
            g = paths[name]
            for i in range(n):
                pl.add_line([xs[i] - half, xs[i] + half], [g[i], g[i]], width_mm=0.8)
                if i + 1 < n:
                    pl.add_line([xs[i] + half, xs[i + 1] - half], [g[i], g[i + 1]], width_mm=0.35)
        # The limiting step of the highlighted pathway: a dotted guide from the lower
        # bar and a vertical arrow up to the next one, with its ΔG (and η).
        lim = limit[focus]
        i = lim["index"]
        g = paths[focus]
        txt_col = m.ctx.text_color(m.accent(1))
        if lim["dg"] > 0:
            ax.plot([xs[i] + half, xs[i + 1]], [g[i], g[i]], color=txt_col, lw=m.lw(0.7), ls=":", zorder=4)
            ax.annotate("", xy=(xs[i + 1], g[i + 1]), xytext=(xs[i + 1], g[i]), zorder=6,
                        arrowprops={"arrowstyle": "->", "color": txt_col, "lw": m.lw(1.0), "shrinkA": 0,
                                    "shrinkB": 0, "mutation_scale": m.ms(7.0)})  # fmt: skip
            pl.add_line([xs[i + 1], xs[i + 1]], [g[i], g[i + 1]], width_mm=0.6)
            pl.add_line([xs[i] + half, xs[i + 1]], [g[i], g[i]], width_mm=0.3)
        # The limiting step's ΔG (and η) beside its arrow, in the arrow's colour.
        if lim["dg"] > 0:
            lines = [m.chem(f"ΔG = {_signed(lim['dg'])} {unit}")]
            if "eta" in lim and m.width_em >= 24:
                lines.append(m.chem(f"η = {lim['eta']:.2f} V"))
            mid = (xs[i + 1], 0.5 * (g[i] + g[i + 1]))
            offs = [(1.0, 0.0, "left", "center"), (-1.0, 0.0, "right", "center"), (2.5, 0.0, "left", "center"),
                    (-2.5, 0.0, "right", "center")] + _ring(m.annot_pt * PT_TO_MM * 0.8, rings=5)  # fmt: skip
            got = pl.place(mid, lines, m.annot_pt, offs, weight="bold")
            if got is None and len(lines) > 1:
                lines = lines[:1]
                got = pl.place(mid, lines, m.annot_pt, offs, weight="bold")
            if got is not None:
                ax.text(got[0], got[1], "\n".join(lines), ha=got[2], va=got[3], fontsize=m.annot_pt,
                        fontweight="bold", color=txt_col, linespacing=1.15, zorder=7)  # fmt: skip
            else:
                advise_dropped(m, lines[0], "limiting-step label")
        # Values on the highlighted bars, all or none: a partial set would read as complete.
        line = m.tick_pt * PT_TO_MM
        kept = len(pl.boxes)
        spots = []
        for k in range(n):
            text = _signed(float(g[k]))
            offs = [(dx, sgn * (0.6 + lift * line), "center", "bottom" if sgn > 0 else "top")
                    for lift in (0.0, 0.6, 1.2) for dx in (0.0, -1.2, 1.2) for sgn in (1, -1)]
            got = pl.place((xs[k], float(g[k])), [text], m.tick_pt, offs, weight="bold")
            if got is None:
                del pl.boxes[kept:]
                spots = []
                break
            spots.append((got, text))
        for got, text in spots:
            ax.text(got[0], got[1], text, ha=got[2], va=got[3], fontsize=m.tick_pt, fontweight="bold",
                    color=m.ctx.text_color(col_f), zorder=7)  # fmt: skip

    others = [nm for nm in names if nm != focus]
    key = f"{focus} (highlighted)" + (f", {', '.join(others)} (grey)" if others else "")
    note = "; ".join(t for t in (conditions, "bars: intermediates", key, "arrow: limiting step") if t)
    if conditions is None:
        issues.append({
            "rule": "matter_condition_unstated", "severity": "warning", "blocks_ship": False,
            "message": "The conditions of the free-energy diagram (electrode potential, temperature) are not stated, so the figure does not show them.",
            "fix_hint": "Pass conditions= (e.g. 'U = 0 V vs. RHE, 298 K'); the free energies of the electrochemical steps shift with U.",
        })  # fmt: skip
    return matter_panel(
        "reaction_profile",
        _draw,
        title=title or "Reaction free-energy diagram",
        label="ΔG",
        unit=unit,
        height_mm=height,
        describe="Stepwise free-energy diagram" + (f" ({chem(conditions, 'plain')})" if conditions else ""),
        facts=fact_list,
        measure_note=note,
        issues=issues,
        data={
            "steps": step_list,
            "pathways": paths,
            "highlight": focus,
            "unit": unit,
            "conditions": conditions,
            "limiting": limit,
            "potential": u,
            "equilibrium_potential": u_eq,
            "process": proc,
        },
    )


# --------------------------------------------------------------------------- #
# volcano
# --------------------------------------------------------------------------- #


def _example_volcano() -> dict[str, Any]:
    """Synthetic OER activity volcano: two linear scaling limbs meeting at 1.55 eV."""
    desc = np.linspace(0.7, 2.3, 81)
    return {
        "descriptor_x": np.round(desc, 4).tolist(),
        "volcano_y": np.round(-0.30 - 0.85 * np.abs(desc - 1.55), 4).tolist(),
        "catalysts": [
            (0.92, -0.84, "MnO2", True), (1.18, -0.63, "IrO2", True), (1.36, -0.47, "RuO2", True),
            (1.56, -0.31, "Ni–Fe–N6", True), (1.74, -0.48, "Co3O4", True),
            (1.98, -0.68, "NiO", False), (2.14, -0.82, "Fe2O3", False),
        ],
        "apex_x": 1.55,
        "xlabel": "ΔG(*O) − ΔG(*OH) (eV)",
        "ylabel": "−η_OER (V)",
        "left_regime": "Strong binding",
        "right_regime": "Weak binding",
        "highlight": "Ni–Fe–N6",
        "title": "Ni–Fe–N6 sits at the volcano apex",
    }  # fmt: skip


def _unit_of(label: str) -> str:
    hit = re.search(r"\(([^()]*)\)\s*$", label)
    return hit.group(1) if hit else ""


@matter_kind("volcano", positional=("descriptor_x", "volcano_y", "catalysts"), example=_example_volcano)
def volcano(
    descriptor_x: Sequence[float],
    volcano_y: Sequence[float],
    catalysts: Sequence[tuple[float, float, str, bool]],
    *,
    apex_x: float | None = None,
    xlabel: str = "Binding descriptor ΔG(*OH) (eV)",
    ylabel: str = "Negative overpotential −η_OER (V)",
    left_regime: str = "Strong binding\n(desorption limited)",
    right_regime: str = "Weak binding\n(activation limited)",
    highlight: str | None = None,
    title: str | None = None,
    height_mm: float = 64.0,
) -> Any:
    """Sabatier activity volcano: the scaling-relation curve and candidate catalysts.

    ``catalysts`` lists ``(descriptor, activity, label, experimental)``. The apex (the
    curve's maximum, refined by a parabola) and the most active catalyst, with its
    descriptor offset and activity gap from the apex, are computed. ``apex_x`` is kept
    as a supplied value and checked against the computed apex (±2% of the descriptor
    range). Units are read from the trailing "(...)" of ``xlabel`` and ``ylabel``.
    """
    vx = as_1d(descriptor_x, "descriptor_x", min_len=3)
    vy = as_1d(volcano_y, "volcano_y", min_len=3)
    same_length(descriptor_x=vx, volcano_y=vy)
    order = np.argsort(vx, kind="stable")
    vx, vy = vx[order], vy[order]
    if np.any(np.diff(vx) <= 0):
        fail("descriptor_x has repeated values.", "Pass one activity per distinct descriptor value.")
    if isinstance(catalysts, (str, bytes)) or not isinstance(catalysts, Sequence):
        fail(f"catalysts must be a list of (x, y, label, experimental), got {type(catalysts).__name__}.",
             "Pass catalysts=[(1.36, -0.47, 'RuO2', True), ...].")  # fmt: skip
    if not catalysts:
        fail("catalysts is empty.", "Pass at least one (x, y, label, experimental) entry.")
    cats: list[tuple[float, float, str, bool]] = []
    for i, c in enumerate(catalysts):
        if isinstance(c, (str, bytes)) or not isinstance(c, Sequence) or len(c) not in (3, 4):
            fail(f"catalysts[{i}] must be (x, y, label, experimental), got {c!r}.", "Pass (1.36, -0.47, 'RuO2', True).")
        if not isinstance(c[2], str) or not c[2].strip():
            fail(f"catalysts[{i}] needs a text label.", "Pass (x, y, 'RuO2', True).")
        cats.append((as_float(c[0], f"catalysts[{i}] x"), as_float(c[1], f"catalysts[{i}] y"), c[2],
                     bool(c[3]) if len(c) == 4 else True))  # fmt: skip
    labels = [c[2] for c in cats]
    if len(set(labels)) != len(labels):
        fail("catalyst labels repeat.", "Give each catalyst a distinct label.")
    if highlight is not None and highlight not in labels:
        fail(f"highlight={highlight!r} is not a catalyst label.", f"Use one of: {', '.join(labels)}.")
    for label, val in (("xlabel", xlabel), ("ylabel", ylabel), ("left_regime", left_regime), ("right_regime", right_regime)):
        if not isinstance(val, str):
            fail(f"{label} must be text.", f"Pass {label}= as a string.")
    if title is not None and not isinstance(title, str):
        fail("title must be text.", "Pass title= as a string.")
    height = as_float(height_mm, "height_mm", positive=True)
    x_unit, y_unit = _unit_of(xlabel), _unit_of(ylabel)

    # ---- facts ------------------------------------------------------------------------
    i = int(np.argmax(vy))
    apex, apex_y = float(vx[i]), float(vy[i])
    if 0 < i < len(vx) - 1:
        den = vy[i - 1] - 2 * vy[i] + vy[i + 1]
        if den < 0:
            shift = 0.5 * (vy[i - 1] - vy[i + 1]) / den
            if abs(shift) <= 1:
                apex = float(vx[i] + shift * (vx[i + 1] - vx[i] if shift > 0 else vx[i] - vx[i - 1]))
    span_x = float(vx[-1] - vx[0])
    best = max(cats, key=lambda c: c[1])
    side = "at" if abs(best[0] - apex) <= 0.02 * span_x else ("left of" if best[0] < apex else "right of")
    n_exp = sum(1 for c in cats if c[3])
    apex_fact = Fact("volcano_apex", round(apex, 4), x_unit, method="maximum of the volcano curve (parabola-refined)")
    fact_list = [
        apex_fact,
        Fact("apex_activity", round(apex_y, 4), y_unit, method="curve value at its maximum"),
        Fact("catalysts", len(cats), method=f"{n_exp} experimental, {len(cats) - n_exp} computed"),
        Fact("best_catalyst", chem(best[2], "plain"),
             method=f"highest activity, {best[1]:.4g} {chem(y_unit, 'plain')}".strip().replace("-", "\N{MINUS SIGN}")),
        Fact("apex_distance", round(best[0] - apex, 4), x_unit, item=best[2], method=f"descriptor − apex; {side} the apex"),
        Fact("activity_gap", round(apex_y - best[1], 4), y_unit, item=best[2], method="apex activity − catalyst activity"),
    ]
    issues: list[dict[str, Any]] = []
    if apex_x is not None:
        supplied, issue = check_supplied(apex_fact, as_float(apex_x, "apex_x"), rel_tol=0.0, abs_tol=0.02 * span_x)
        fact_list.append(supplied)
        if issue is not None:
            issues.append(issue)

    # ---- drawing ------------------------------------------------------------------------
    def _draw(ax: Axes, m: MatterCtx) -> None:
        clean_axes(ax, m, grid_x=False, grid_y=True)
        ys_all = np.concatenate([vy, [c[1] for c in cats]])
        y_lo, y_hi = float(ys_all.min()), float(ys_all.max())
        y_span = max(y_hi - y_lo, 1e-9)
        base = y_lo - 0.12 * y_span
        ax.set_xlim(float(vx[0]) - 0.04 * span_x, float(vx[-1]) + 0.04 * span_x)
        ax.set_ylim(base - 0.04 * y_span, y_hi + 0.32 * y_span)
        ax.set_xlabel(m.chem(xlabel), fontsize=m.label_pt)
        ax.set_ylabel(m.chem(ylabel), fontsize=m.label_pt)
        m.refit(ax)
        ax.fill_between(vx, base, vy, facecolor=m.theme.grid, edgecolor="none", alpha=0.35, zorder=1)
        ax.plot(vx, vy, color=m.theme.context_line, lw=m.lw(1.4), ls="--", zorder=2)
        ax.plot([apex, apex], [base, apex_y], color=m.accent(0), lw=m.lw(0.8), ls=":", zorder=2)
        pl = _Placer(ax, m, margin_mm=0.4)
        pl.add_zero_line()
        pl.add_line(vx, vy, width_mm=0.6)
        pl.add_line([apex, apex], [base, apex_y], width_mm=0.3)
        size = {True: m.area(40.0), False: m.area(26.0)}
        for cx, cy, lbl, exp in cats:
            is_hi = lbl == highlight
            col = m.accent(0) if is_hi else (m.theme.ink if exp else m.accent(1))
            ax.scatter([cx], [cy], s=size[is_hi], marker="o" if exp else "D",
                       facecolor=col if exp else m.theme.background, edgecolor=m.theme.background if exp else col,
                       linewidths=m.lw(0.9), zorder=6 if is_hi else 5)  # fmt: skip
            pl.add_points([cx], [cy], (size[is_hi] ** 0.5) / 2 * PT_TO_MM)
        for text, ha, x0 in ((left_regime, "left", 0.02), (right_regime, "right", 0.98)):
            if not text:
                continue
            lines = [m.chem(s) for s in text.splitlines()]
            xd = ax.get_xlim()[0] + x0 * (ax.get_xlim()[1] - ax.get_xlim()[0])
            got = pl.place((xd, ax.get_ylim()[1]), lines, m.tick_pt, [(0.0, -0.5, ha, "top")])
            if got is not None:
                ax.text(got[0], got[1], "\n".join(lines), ha=ha, va="top", fontsize=m.tick_pt, color=m.theme.muted,
                        fontstyle="italic", linespacing=1.1, zorder=5)  # fmt: skip
        step = m.annot_pt * PT_TO_MM * 0.7
        for cx, cy, lbl, _exp in sorted(cats, key=lambda c: (c[2] != highlight, -c[1])):
            is_hi = lbl == highlight
            weight = "bold" if is_hi else "normal"
            got = pl.place((cx, cy), [m.chem(lbl)], m.annot_pt, _ring(step, rings=3), weight=weight)
            if got is None:
                advise_dropped(m, lbl, "catalyst label")
                continue
            ax.text(got[0], got[1], m.chem(lbl), ha=got[2], va=got[3], fontsize=m.annot_pt, fontweight=weight,
                    color=m.ctx.text_color(m.accent(0)) if is_hi else m.theme.ink, zorder=7)  # fmt: skip

    kinds = []
    if n_exp:
        kinds.append("filled circles: experiment")
    if len(cats) - n_exp:
        kinds.append("open diamonds: computed")
    note = f"dashed: scaling-relation volcano; dotted: apex; {'; '.join(kinds)}"
    return matter_panel(
        "volcano",
        _draw,
        title=title or "Sabatier activity volcano",
        label=ylabel,
        height_mm=height,
        describe=f"Sabatier volcano of {len(cats)} catalysts; apex at {apex:.3g} {chem(x_unit, 'plain')}".strip(),
        facts=fact_list,
        measure_note=note,
        issues=issues,
        data={
            "descriptor_x": vx,
            "volcano_y": vy,
            "catalysts": cats,
            "apex_x": apex,
            "apex_y": apex_y,
            "best": best,
            "highlight": highlight,
            "x_unit": x_unit,
            "y_unit": y_unit,
        },
    )
