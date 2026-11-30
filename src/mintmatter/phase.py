"""Phase diagrams: ``matter.phase_diagram`` (binary T–x) and ``matter.pourbaix`` (E–pH).

Conventions (stated in each panel's measure line or facts):

* Binary diagrams take boundary curves and labelled points inside the phase fields. The fields
  are the regions the curves (and the frame) enclose, found on a 240 × 240 grid; each field is
  named by the label inside it. A two-phase field holds the phase named at each end of the
  horizontal tie line. The lever rule gives fractions in the composition basis of the axis
  (mole fractions for at%, mass fractions for wt%). Invariant points are snapped to the nearest
  junction of two or more boundary curves.
* Pourbaix diagrams take stability regions as polygons in (pH, E vs. SHE). The water lines are
  E = 0 − (ln 10 RT/F)·pH (H₂/H₂O) and E = 1.229 V − 0.846 mV/K·(T − 298.15 K) − (ln 10 RT/F)·pH
  (O₂/H₂O), at 1 bar of gas: 0 and 1.229 V at pH 0 and −0.0592 V per pH at 25 °C. The
  temperature and the dissolved-ion activity the regions were computed for are stated.
"""

from __future__ import annotations

import itertools
import math
from collections import deque
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import Polygon, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.ticker import MaxNLocator
from mintfig._explain.core import PT_TO_MM

from ._core import (
    CLAIM_ALIASES,
    QUANTITY_LABELS,
    Fact,
    MatterCtx,
    as_1d,
    as_float,
    as_range,
    check_supplied,
    fail,
    matter_kind,
    matter_panel,
    one_of,
)
from ._style import NARROW_EM as _NARROW_EM
from ._style import Label as _Label
from ._style import LabelPlacer as _Placer
from ._style import advise_dropped as _advise_dropped
from ._style import clean_axes
from ._style import draw_label as _draw_spot
from ._style import text_arg as _text_arg
from ._text import chem
from .dynamics import _fmt, _series_colour

__all__ = ["phase_diagram", "pourbaix"]

QUANTITY_LABELS.update(
    {
        "invariant_temperature": "Invariant temperature",
        "invariant_composition": "Invariant composition",
        "phases_present": "Phases present",
        "phase_fraction": "Phase fraction",
        "phases_crossed": "Phases crossed",
        "stable_species": "Stable species",
        "stability_ph_range": "pH range of stability",
        "stability_potential_range": "Potential range of stability",
        "water_stability": "Water stability",
    }
)
CLAIM_ALIASES.update(
    {
        "invariant_temperature": ("eutectic temperature", "peritectic temperature", "melting point", "eutectic", "peritectic"),
        "invariant_composition": ("eutectic composition", "peritectic composition"),
        "phase_fraction": ("fraction", "lever rule", "phase fraction"),
    }
)

_INVARIANT_TYPES = ("eutectic", "peritectic", "congruent", "monotectic", "eutectoid", "peritectoid")
_COMP_UNITS = {"at%": (0.0, 100.0), "wt%": (0.0, 100.0), "fraction": (0.0, 1.0)}
_GRID = 240


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #


def _curve(value: Any, name: str) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(value, Mapping):
        if not {"x", "T"} <= set(value):
            fail(f"{name} must hold 'x' and 'T'.", f"Pass {name} as (x_values, T_values) or {{'x': [...], 'T': [...]}}.")
        xs, ts = value["x"], value["T"]
    elif isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 2:
        fail(f"{name} must be (x_values, T_values).", f"Pass {name} as two equal-length lists: compositions and temperatures.")
    else:
        xs, ts = value
    x = as_1d(xs, f"{name} x", min_len=2)
    t = as_1d(ts, f"{name} T", min_len=2)
    if len(x) != len(t):
        fail(f"{name} has {len(x)} compositions and {len(t)} temperatures.", "Pass one temperature per composition.",
             rule="matter_length_mismatch")  # fmt: skip
    return x, t


def _seg_intersections(a: np.ndarray, b: np.ndarray) -> list[tuple[float, float]]:
    """Intersection points of two polylines (rows of x, y)."""
    out = []
    for (p1, p2), (q1, q2) in itertools.product(itertools.pairwise(a), itertools.pairwise(b)):
        d1, d2 = p2 - p1, q2 - q1
        den = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(den) < 1e-15:
            continue
        w = q1 - p1
        s = (w[0] * d2[1] - w[1] * d2[0]) / den
        u = (w[0] * d1[1] - w[1] * d1[0]) / den
        if -1e-9 <= s <= 1 + 1e-9 and -1e-9 <= u <= 1 + 1e-9:
            out.append((float(p1[0] + s * d1[0]), float(p1[1] + s * d1[1])))
    return out


def _crossings(x: np.ndarray, t: np.ndarray, level: float, axis: str) -> list[float]:
    """Where a polyline crosses T = level (axis "T": returns x) or x = level (axis "x": returns T)."""
    a, b = (t, x) if axis == "T" else (x, t)
    out = []
    for i in range(len(a) - 1):
        a0, a1 = a[i], a[i + 1]
        if a0 == a1:
            continue
        if min(a0, a1) <= level <= max(a0, a1):
            f = (level - a0) / (a1 - a0)
            out.append(float(b[i] + f * (b[i + 1] - b[i])))
    return out


class _Fields:
    """The regions the boundary curves enclose, labelled on a grid in normalised (x, T)."""

    def __init__(self, curves: Mapping[str, tuple[np.ndarray, np.ndarray]], xr: tuple[float, float], tr: tuple[float, float]):
        self.xr, self.tr = xr, tr
        n = _GRID
        wall = np.zeros((n, n), bool)
        for x, t in curves.values():
            u, v = self.norm(x, t)
            for i in range(len(u) - 1):
                steps = max(2, int(math.hypot(u[i + 1] - u[i], v[i + 1] - v[i]) * n * 3) + 1)
                s = np.linspace(0.0, 1.0, steps)
                cu = np.clip(((u[i] + (u[i + 1] - u[i]) * s) * n).astype(int), 0, n - 1)
                cv = np.clip(((v[i] + (v[i + 1] - v[i]) * s) * n).astype(int), 0, n - 1)
                wall[cv, cu] = True
        self.wall = wall
        lab = np.full((n, n), -1, int)
        k = 0
        for j0, i0 in zip(*np.nonzero(~wall), strict=True):
            if lab[j0, i0] >= 0:
                continue
            lab[j0, i0] = k
            q = deque([(j0, i0)])
            while q:
                j, i = q.popleft()
                for dj, di in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    jj, ii = j + dj, i + di
                    if 0 <= jj < n and 0 <= ii < n and not wall[jj, ii] and lab[jj, ii] < 0:
                        lab[jj, ii] = k
                        q.append((jj, ii))
            k += 1
        self.lab = lab
        self.names: dict[int, str] = {}

    def norm(self, x: Any, t: Any) -> tuple[np.ndarray, np.ndarray]:
        u = (np.asarray(x, float) - self.xr[0]) / (self.xr[1] - self.xr[0])
        v = (np.asarray(t, float) - self.tr[0]) / (self.tr[1] - self.tr[0])
        return u, v

    def region(self, x: float, t: float) -> int | None:
        """Region id at (x, T); a point on a wall takes the nearest open cell."""
        n = _GRID
        u, v = self.norm(x, t)
        i, j = int(np.clip(u * n, 0, n - 1)), int(np.clip(v * n, 0, n - 1))
        for r in range(4):
            best = None
            for jj in range(max(0, j - r), min(n, j + r + 1)):
                for ii in range(max(0, i - r), min(n, i + r + 1)):
                    if self.lab[jj, ii] >= 0:
                        d = (jj - j) ** 2 + (ii - i) ** 2
                        if best is None or d < best[0]:
                            best = (d, int(self.lab[jj, ii]))
            if best is not None:
                return best[1]
        return None

    def name_at(self, x: float, t: float) -> str | None:
        rid = self.region(x, t)
        return self.names.get(rid) if rid is not None else None


# --------------------------------------------------------------------------- #
# 1. Binary phase diagram
# --------------------------------------------------------------------------- #

# Synthetic eutectic system A–B (at% B, °C): A melts at 960, B at 820; eutectic at 40 at% B,
# 580 °C, where α holds 12 at% B and β 82 at% B. Boundaries are straight or piecewise straight.
_SYN_EUTECTIC = (40.0, 580.0)
_SYN_PD = {
    "liquidus A": ([0.0, 40.0], [960.0, 580.0]),
    "liquidus B": ([40.0, 100.0], [580.0, 820.0]),
    "solidus α": ([0.0, 12.0], [960.0, 580.0]),
    "solidus β": ([82.0, 100.0], [580.0, 820.0]),
    "eutectic line": ([12.0, 82.0], [580.0, 580.0]),
    "solvus α": ([12.0, 6.0, 3.0], [580.0, 300.0, 100.0]),
    "solvus β": ([82.0, 90.0, 93.0], [580.0, 300.0, 100.0]),
}


def _example_phase_diagram() -> dict[str, Any]:
    """Synthetic A–B eutectic (40 at% B, 580 °C) with terminal solid solutions α and β."""
    return {
        "boundaries": {k: list(v) for k, v in _SYN_PD.items()},
        "fields": [(50.0, 850.0, "L"), (4.0, 450.0, "α"), (95.0, 420.0, "β"), (22.0, 680.0, "L + α"),
                   (70.0, 625.0, "L + β"), (47.0, 330.0, "α + β")],
        "invariants": [("eutectic", 40.0, 580.0, "L → α + β")],
        "components": ("A", "B"),
        "temperature_range": (100.0, 1000.0),
        "composition_line": 30.0,
        "lever": (20.0, 640.0),
        "title": "Synthetic A–B eutectic",
    }


@matter_kind("phase_diagram", positional=("boundaries", "fields"), example=_example_phase_diagram)
def phase_diagram(
    boundaries: Mapping[str, Any],
    fields: Sequence[tuple[float, float, str]],
    *,
    invariants: Sequence[Sequence[Any]] = (),
    components: tuple[str, str] = ("A", "B"),
    composition_unit: str = "at%",
    temperature_unit: str = "°C",
    temperature_range: tuple[float, float] | None = None,
    composition_line: float | None = None,
    lever: tuple[float, float] | None = None,
    title: str | None = None,
    height_mm: float = 70.0,
) -> Any:
    """Binary temperature–composition phase diagram from boundary curves and labelled fields.

    ``boundaries`` maps a curve name to ``(x_values, T_values)`` (liquidus, solidus, solvus,
    invariant lines); ``fields`` gives ``(x, T, label)`` points inside the phase fields, with
    two-phase labels written "L + α". ``invariants`` lists ``(type, x, T)`` or ``(type, x, T,
    reaction)`` with type eutectic, peritectic, congruent, monotectic, eutectoid or peritectoid;
    each is snapped to the junction of the curves it sits on. ``composition_line`` draws a
    vertical line at that composition and names the fields it crosses; ``lever=(x, T)`` marks a
    state point and gives its phases and their fractions by the lever rule.
    """
    if not isinstance(boundaries, Mapping) or not boundaries:
        fail("boundaries must map curve names to (x_values, T_values).",
             "Pass boundaries={'liquidus': ([0, 40], [960, 580]), ...}.")  # fmt: skip
    curves = {str(k): _curve(v, f"boundaries[{k!r}]") for k, v in boundaries.items()}
    if isinstance(fields, (str, bytes)) or not isinstance(fields, Sequence) or not fields:
        fail("fields must list (x, T, label) points inside the phase fields.", "Pass fields=[(50, 850, 'L'), (22, 680, 'L + α'), ...].")
    unit = one_of(composition_unit, "composition_unit", tuple(_COMP_UNITS))
    xr = _COMP_UNITS[unit]
    t_unit = _text_arg(temperature_unit, "temperature_unit")
    if isinstance(components, (str, bytes)) or not isinstance(components, Sequence) or len(components) != 2:
        fail("components must be two names, e.g. ('Pb', 'Sn').", "Pass components=(A, B), B being the one x counts.")
    comp_a, comp_b = (_text_arg(c, "components") for c in components)
    all_x = np.concatenate([c[0] for c in curves.values()])
    all_t = np.concatenate([c[1] for c in curves.values()])
    if all_x.min() < xr[0] - 1e-9 or all_x.max() > xr[1] + 1e-9:
        fail(f"boundary compositions span {all_x.min():g} to {all_x.max():g}, outside {xr[0]:g} to {xr[1]:g} ({unit}).",
             f"Pass compositions in {unit} of {comp_b}, or set composition_unit=.")  # fmt: skip
    if temperature_range is not None:
        tr = as_range(temperature_range, "temperature_range")
    else:
        pad = 0.06 * float(all_t.max() - all_t.min() or 1.0)
        tr = (float(all_t.min()) - pad, float(all_t.max()) + pad)
    labels: list[tuple[float, float, str]] = []
    for i, item in enumerate(fields):
        if isinstance(item, (str, bytes)) or not isinstance(item, Sequence) or len(item) != 3:
            fail(f"fields[{i}] must be (x, T, label), got {item!r}.", "Pass fields=[(50, 850, 'L'), ...].")
        labels.append((as_float(item[0], f"fields[{i}] x"), as_float(item[1], f"fields[{i}] T"), _text_arg(item[2], f"fields[{i}] label")))
    height = as_float(height_mm, "height_mm", positive=True)
    if title is not None:
        _text_arg(title, "title")

    grid = _Fields(curves, xr, tr)
    issues: list[dict[str, Any]] = []
    for x, t, lbl in labels:
        rid = grid.region(x, t)
        if rid is None:
            fail(f"the field label {lbl!r} at ({x:g}, {t:g}) is not inside any field.", "Move it off the boundary lines.")
        if rid in grid.names and grid.names[rid] != lbl:
            issues.append({"rule": "matter_phase_fields_merge", "severity": "warning", "blocks_ship": False,
                           "message": f"Fields {grid.names[rid]!r} and {lbl!r} are not separated by any boundary.",
                           "fix_hint": "Add the boundary between them, or make the curves meet at their shared ends."})  # fmt: skip
            continue
        grid.names[rid] = lbl
    xu, tu = chem(unit, "plain"), chem(t_unit, "plain")

    # ---- invariant points: snapped to the curve junctions ---------------------------------
    pts = []
    names = list(curves)
    for a, b in itertools.combinations(names, 2):
        ca, cb = np.column_stack(curves[a]), np.column_stack(curves[b])
        pts += _seg_intersections(ca, cb)
    for x, t in curves.values():
        pts += [(float(x[0]), float(t[0])), (float(x[-1]), float(t[-1]))]
    sx, st = xr[1] - xr[0], tr[1] - tr[0]

    def _junction(x0: float, t0: float) -> tuple[float, float] | None:
        best = None
        for px, pt in pts:
            d = math.hypot((px - x0) / sx, (pt - t0) / st)
            if d > 0.05:
                continue
            near = 0
            for cx, ct in curves.values():
                cu, cv = (cx - px) / sx, (ct - pt) / st
                seg = np.column_stack([cu, cv])
                dist = min(_point_seg(seg[i], seg[i + 1]) for i in range(len(seg) - 1))
                near += dist < 2e-3
            if near >= 2 and (best is None or d < best[0]):
                best = (d, (px, pt))
        return best[1] if best else None

    fact_list: list[Fact] = []
    inv_out: list[dict[str, Any]] = []
    for i, item in enumerate(invariants):
        if isinstance(item, (str, bytes)) or not isinstance(item, Sequence) or len(item) not in (3, 4):
            fail(f"invariants[{i}] must be (type, x, T) or (type, x, T, reaction).", "Pass invariants=[('eutectic', 40, 580, 'L → α + β')].")
        kind = one_of(item[0], f"invariants[{i}] type", _INVARIANT_TYPES)
        xs_, ts_ = as_float(item[1], f"invariants[{i}] x"), as_float(item[2], f"invariants[{i}] T")
        reaction = _text_arg(item[3], f"invariants[{i}] reaction") if len(item) == 4 and item[3] is not None else None
        j = _junction(xs_, ts_)
        name = f"{kind} {reaction}" if reaction else kind
        if j is None:
            issues.append({"rule": "matter_invariant_off_curves", "severity": "warning", "blocks_ship": False,
                           "message": f"The {kind} at ({xs_:g} {xu}, {ts_:g} {tu}) is not where two boundary curves meet.",
                           "fix_hint": "Check its composition and temperature, or add the curves that meet there."})  # fmt: skip
            xc, tc, prov = xs_, ts_, "supplied"
        else:
            xc, tc, prov = j[0], j[1], "computed"
        method = "junction of the boundary curves" if prov == "computed" else "supplied; no curve junction nearby"
        f_t = Fact("invariant_temperature", round(tc, 2), t_unit, item=name, method=method, provenance=prov)
        f_x = Fact("invariant_composition", round(xc, 3), f"{unit} {comp_b}", item=name, method=method, provenance=prov)
        fact_list += [f_t, f_x]
        if prov == "computed":
            for fact, val, tol in ((f_t, ts_, 0.01 * st), (f_x, xs_, 0.01 * sx)):
                sup, issue = check_supplied(fact, val, rel_tol=0.0, abs_tol=tol)
                if issue is not None:
                    fact_list.append(sup)
                    issues.append(issue)
        inv_out.append({"type": kind, "x": xc, "T": tc, "reaction": reaction, "supplied": (xs_, ts_)})

    # ---- lever rule and composition line -------------------------------------------------
    def _tie(x0: float, t0: float) -> dict[str, Any]:
        here = grid.name_at(x0, t0)
        if here is None:
            fail(f"the state point ({x0:g}, {t0:g}) lies in a field with no label.", "Label every field in fields=.")
        hits = sorted(x for c in curves.values() for x in _crossings(c[0], c[1], t0, "T"))
        left = [x for x in hits if x < x0 - 1e-9]
        right = [x for x in hits if x > x0 + 1e-9]
        x_l = left[-1] if left else xr[0]
        x_r = right[0] if right else xr[1]
        out = {"x": x0, "T": t0, "field": here, "two_phase": "+" in here}
        if out["two_phase"]:
            d = 2.5 * sx / _GRID
            p_l = grid.name_at(max(x_l - d, xr[0]), t0) or here.split("+")[0].strip()
            p_r = grid.name_at(min(x_r + d, xr[1]), t0) or here.split("+")[-1].strip()
            f_r = (x0 - x_l) / (x_r - x_l)
            out.update({"x_left": x_l, "x_right": x_r, "phases": [(p_l, 1.0 - f_r, x_l), (p_r, f_r, x_r)]})
        else:
            out["phases"] = [(here, 1.0, x0)]
        return out

    tie = None
    if lever is not None:
        if isinstance(lever, (str, bytes)) or not isinstance(lever, Sequence) or len(lever) != 2:
            fail("lever must be (x, T).", "Pass lever=(30, 650): the overall composition and temperature.")
        lx, lt = as_float(lever[0], "lever x", minimum=xr[0], maximum=xr[1]), as_float(lever[1], "lever T")
        tie = _tie(lx, lt)
        state = f"{lx:g} {xu} {chem(comp_b, 'plain')}, {lt:g} {tu}"
        names_ = " + ".join(p for p, _, _ in tie["phases"])
        fact_list.append(Fact("phases_present", names_, item=state, text=f"At {state}: {chem(names_, 'plain')}"))
        if tie["two_phase"]:
            basis = "mass" if unit == "wt%" else "mole"
            for p, f, xc in tie["phases"]:
                fact_list.append(Fact("phase_fraction", round(100.0 * f, 2), "%", item=f"{p} at {state}",
                                      method=f"lever rule, tie line {tie['x_left']:.3g}–{tie['x_right']:.3g} {xu}; "
                                             f"{p} holds {xc:.3g} {xu} {chem(comp_b, 'plain')}; {basis} fraction"))  # fmt: skip
    crossed = None
    if composition_line is not None:
        cx = as_float(composition_line, "composition_line", minimum=xr[0], maximum=xr[1])
        temps = sorted({round(t, 9) for c in curves.values() for t in _crossings(c[0], c[1], cx, "x") if tr[0] < t < tr[1]}, reverse=True)
        edges = [tr[1], *temps, tr[0]]
        seq: list[tuple[str, float, float]] = []
        for hi_, lo_ in itertools.pairwise(edges):
            nm = grid.name_at(cx, 0.5 * (hi_ + lo_)) or "unlabelled field"
            if seq and seq[-1][0] == nm:
                seq[-1] = (nm, seq[-1][1], lo_)
            else:
                seq.append((nm, hi_, lo_))
        crossed = {"x": cx, "sequence": seq, "temperatures": temps}
        steps = " → ".join(nm for nm, _, _ in seq)
        at = ", ".join(f"{t:.4g}" for t in temps)
        fact_list.append(Fact("phases_crossed", steps, item=f"{cx:g} {xu} {chem(comp_b, 'plain')}",
                              text=f"Cooling at {cx:g} {xu} {chem(comp_b, 'plain')}: {chem(steps, 'plain')}"
                                   + (f" (boundaries at {at} {tu})" if temps else "")))  # fmt: skip

    def _draw(ax: Axes, m: MatterCtx) -> None:
        clean_axes(ax, m, grid_x=False, grid_y=False)
        narrow = m.width_em < _NARROW_EM
        ax.set_xlim(*xr)
        ax.set_ylim(*tr)
        step = (xr[1] - xr[0]) / (2 if narrow else 5)
        ticks = [xr[0] + k * step for k in range(round((xr[1] - xr[0]) / step) + 1)]
        ax.set_xticks(ticks)
        ax.set_xticklabels([m.chem(comp_a)] + [f"{t:g}" for t in ticks[1:-1]] + [m.chem(comp_b)])
        ax.yaxis.set_major_locator(MaxNLocator(5 if narrow else 6))
        ax.set_yticks([t for t in ax.get_yticks() if tr[0] <= t <= tr[1]])
        ax.set_xlabel(m.chem(f"Composition ({unit} {comp_b})" if unit != "fraction" else f"x_{comp_b}"), fontsize=m.label_pt)
        ax.set_ylabel(m.chem(f"Temperature ({t_unit})"), fontsize=m.label_pt)
        m.refit(ax)
        place = _Placer(ax, m, m.annot_pt)
        for x, t in curves.values():
            ax.plot(x, t, color=m.theme.ink, lw=m.lw(1.2), solid_capstyle="round", zorder=4)
            place.add_line(x, t, m.lw(1.2) * PT_TO_MM / 2 + 0.25)
        if crossed is not None:
            ax.axvline(crossed["x"], color=m.accent(1), lw=m.lw(0.9), ls=(0, (3.0, 2.0)), zorder=3)
            place.add_line([crossed["x"]] * 2, list(tr), 0.3)
        tie_col = m.accent(0)
        if tie is not None:
            if tie["two_phase"]:
                ax.plot([tie["x_left"], tie["x_right"]], [tie["T"]] * 2, color=tie_col, lw=m.lw(1.3), zorder=5)
                ax.plot([tie["x_left"], tie["x_right"]], [tie["T"]] * 2, "|", ms=m.ms(5.0), mew=m.lw(1.3), color=tie_col, zorder=5)
                place.add_line([tie["x_left"], tie["x_right"]], [tie["T"]] * 2, 0.5)
            ax.plot([tie["x"]], [tie["T"]], "o", ms=m.ms(5.0), color=tie_col, mec=m.theme.background, mew=m.lw(0.7), zorder=6)
            place.add_points([tie["x"]], [tie["T"]], m.ms(5.0) * PT_TO_MM / 2)
        for inv in inv_out:
            ax.plot([inv["x"]], [inv["T"]], "o", ms=m.ms(5.0), color=m.theme.ink, mec=m.theme.background, mew=m.lw(0.7), zorder=6)
            place.add_points([inv["x"]], [inv["T"]], m.ms(5.0) * PT_TO_MM / 2)
        # Field names sit where the caller put them, or, if a line would cross them there, at
        # the clearest point of the same field nearest to it. The labeller then avoids them.
        lines_mm = [place.mm(x, t) for x, t in curves.values()] + [_frame_mm(ax)]
        if crossed is not None:
            lines_mm.append(place.mm([crossed["x"]] * 2, list(tr)))
        if tie is not None and tie["two_phase"]:
            lines_mm.append(place.mm([tie["x_left"], tie["x_right"]], [tie["T"]] * 2))
        gx, gt = np.meshgrid(np.linspace(xr[0], xr[1], 41)[1:-1], np.linspace(tr[0], tr[1], 41)[1:-1])
        cand_all = np.column_stack([gx.ravel(), gt.ravel()])
        cand_rid = np.array([grid.region(float(a), float(b)) if grid.region(float(a), float(b)) is not None else -1 for a, b in cand_all])
        # The pad around a field name clears the boundary strokes' half-width, and grows with
        # type larger than the screen's (a slide).
        u = max(1.0, m.scale)
        stroke = m.lw(1.2) * PT_TO_MM / 2
        for x, t, lbl in labels:
            text = m.chem(lbl)
            w, h = place.size(text, "bold")
            hw, hh = w / 2 + 0.4 * u + stroke, h / 2 + 0.2 * u + stroke
            home = place.mm([x], [t])[0]
            if _clearance(home, hw, hh, lines_mm) < 1.0:
                rid = grid.region(x, t)
                pool = cand_all[cand_rid == rid]
                pmm = place.mm(pool[:, 0], pool[:, 1]) if len(pool) else np.empty((0, 2))
                score = _clearances(pmm, hw, hh, lines_mm)
                ok = score >= 1.0
                if not ok.any():
                    # The field is too small for its name at this type size: leave it out, say so.
                    _advise_dropped(m, chem(lbl, "plain"), "phase-field label")
                    continue
                dist = np.hypot(*(pmm[ok] - home).T)
                j = int(np.argmin(dist))
                x, t = (float(v) for v in pool[ok][j])
                home = pmm[ok][j]
            place.add_box_mm((home[0] - w / 2, home[1] - h / 2, home[0] + w / 2, home[1] + h / 2))
            ax.text(x, t, text, ha="center", va="center", fontsize=m.annot_pt, fontweight="bold", color=m.theme.ink, zorder=7)
        for inv in inv_out:
            text = m.chem(f"{inv['type']} {inv['T']:.4g} {t_unit}" if not narrow else f"{inv['T']:.4g} {t_unit}")
            spot = place.place(_Label(inv["x"], inv["T"], text, m.theme.ink, "normal",
                                      ("below", "below_right", "below_left", "above_right", "above_left"), 1.2, optional=True))  # fmt: skip
            if spot is not None:
                _draw_spot(ax, m, spot, m.annot_pt)
        if tie is not None and tie["two_phase"]:
            # Each fraction at its end of the tie line; failing either, both beside the state point.
            spots = [place.place(_Label(xc, tie["T"], m.chem(f"{p} {100 * f:.0f}%"), m.ctx.text_color(tie_col), "bold",
                                        prefs, 0.8, optional=True))
                     for (p, f, xc), prefs in zip(tie["phases"], (("above_left", "below_left", "above", "below_right", "below"),
                                                                 ("above_right", "below_right", "above", "below_left", "below")), strict=True)]  # fmt: skip
            if all(sp is not None for sp in spots):
                for sp in spots:
                    _draw_spot(ax, m, sp, m.annot_pt)
            else:
                both = ", ".join(f"{p} {100 * f:.0f}%" for p, f, _ in tie["phases"])
                spot = place.place(_Label(tie["x"], tie["T"], m.chem(both), m.ctx.text_color(tie_col), "bold",
                                          ("above_right", "below_right", "above_left", "below_left", "above", "below",
                                           "right", "left", "right_up", "left_up"), 1.5,
                                          optional=True), tiers=(1.0, 2.0, 3.0, 4.0, 5.5, 7.0, 9.0))  # fmt: skip
                if spot is not None:
                    _draw_spot(ax, m, spot, m.annot_pt)

    parts = []
    if tie is not None:
        parts.append("dot and tie line: state point, lever-rule fractions" if tie["two_phase"] else "dot: state point")
    if crossed is not None:
        parts.append(f"dashed: {crossed['x']:g} {xu} {chem(comp_b, 'unicode')}")
    if inv_out:
        parts.append("black dots: invariant points")
    data = {
        "boundaries": curves,
        "fields": labels,
        "components": (comp_a, comp_b),
        "composition_unit": unit,
        "temperature_unit": t_unit,
        "temperature_range": tr,
        "invariants": inv_out,
        "lever": tie,
        "composition_line": crossed,
        "region_grid": grid.lab,
        "region_names": dict(grid.names),
    }
    return matter_panel(
        "phase_diagram",
        _draw,
        title=title or f"{comp_a}–{comp_b} phase diagram",
        label="Temperature",
        unit=t_unit,
        height_mm=height,
        describe=f"Binary {comp_a}–{comp_b} temperature–composition phase diagram ({len(labels)} fields)",
        facts=fact_list,
        measure_note="; ".join(parts) or None,
        data=data,
        issues=issues,
    )


def _segments(polylines: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Stack all segment start/end points from ``polylines`` into two ``(N, 2)`` arrays."""
    starts: list[np.ndarray] = []
    ends: list[np.ndarray] = []
    for poly in polylines:
        arr = np.asarray(poly, dtype=float)
        if len(arr) >= 2:
            starts.append(arr[:-1])
            ends.append(arr[1:])
    if not starts:
        empty = np.empty((0, 2), dtype=float)
        return empty, empty
    return np.vstack(starts), np.vstack(ends)


def _clearances(centers: np.ndarray, half_w: float, half_h: float, polylines: Sequence[np.ndarray]) -> np.ndarray:
    """Exact box clearance for each centre in ``centers`` (shape ``(M, 2)``) against ``polylines`` (mm).

    Computes ``min_{s in [0, 1]} max(|ax + s*dx|, |ay + s*dy|)`` across all segments using the
    6 closed-form breakpoints of the piecewise-linear convex objective (0, 1, x=0, y=0, x=y, x=-y).
    """
    pts = np.asarray(centers, dtype=float)
    if len(pts) == 0:
        return np.empty(0, dtype=float)
    seg_a, seg_b = _segments(polylines)
    if len(seg_a) == 0:
        return np.full(len(pts), math.inf, dtype=float)
    inv_w, inv_h = 1.0 / half_w, 1.0 / half_h
    ax = (seg_a[None, :, 0] - pts[:, None, 0]) * inv_w
    ay = (seg_a[None, :, 1] - pts[:, None, 1]) * inv_h
    bx = (seg_b[None, :, 0] - pts[:, None, 0]) * inv_w
    by = (seg_b[None, :, 1] - pts[:, None, 1]) * inv_h
    dx = bx - ax
    dy = by - ay
    best = np.minimum(np.maximum(np.abs(ax), np.abs(ay)), np.maximum(np.abs(bx), np.abs(by)))
    for num, den in ((-ax, dx), (-ay, dy), (ay - ax, dx - dy), (-(ax + ay), dx + dy)):
        s = np.zeros_like(ax)
        np.divide(num, den, out=s, where=den != 0.0)
        np.clip(s, 0.0, 1.0, out=s)
        val = np.maximum(np.abs(ax + s * dx), np.abs(ay + s * dy))
        np.minimum(best, val, out=best)
    return best.min(axis=1)


def _clearance(c: np.ndarray, half_w: float, half_h: float, polylines: Sequence[np.ndarray]) -> float:
    """How clear a text box centred at ``c`` (mm) is of ``polylines`` (mm): the distance to the
    nearest segment in a frame where the box's half-size is 1 (>= 1: nothing crosses the box)."""
    return float(_clearances(np.asarray(c, dtype=float)[None, :], half_w, half_h, polylines)[0])


def _frame_mm(ax: Axes) -> np.ndarray:
    bb = ax.get_window_extent()
    k = 25.4 / float(ax.figure.dpi)
    return np.array([[bb.x0, bb.y0], [bb.x1, bb.y0], [bb.x1, bb.y1], [bb.x0, bb.y1], [bb.x0, bb.y0]]) * k


def _box_seg(a: np.ndarray, b: np.ndarray) -> float:
    """The smallest max(|x|, |y|) along segment a–b: below 1 the segment enters the unit box.

    (A Euclidean distance would let a diagonal line clip a label's corner.)"""
    ax, ay = float(a[0]), float(a[1])
    bx, by = float(b[0]), float(b[1])
    dx, dy = bx - ax, by - ay
    best = min(max(abs(ax), abs(ay)), max(abs(bx), abs(by)))
    for num, den in ((-ax, dx), (-ay, dy), (ay - ax, dx - dy), (-(ax + ay), dx + dy)):
        if den != 0.0:
            s = min(max(num / den, 0.0), 1.0)
            best = min(best, max(abs(ax + s * dx), abs(ay + s * dy)))
    return best


def _point_seg(a: np.ndarray, b: np.ndarray) -> float:
    """Distance from the origin to segment a–b."""
    d = b - a
    den = float(d @ d)
    s = 0.0 if den == 0 else min(max(-float(a @ d) / den, 0.0), 1.0)
    p = a + s * d
    return math.hypot(float(p[0]), float(p[1]))


# --------------------------------------------------------------------------- #
# 2. Pourbaix diagram
# --------------------------------------------------------------------------- #

_R, _F = 8.314462618, 96485.33212
_E_O2 = 1.229  # V vs. SHE at 25 °C, O2 + 4H+ + 4e- = 2H2O
_DE_O2_DT = -0.846e-3  # V/K (Bard, Parsons & Jordan, Standard Potentials in Aqueous Solution)

# Synthetic Fe–H2O regions at 25 °C and ion activity 1e-6: boundaries from rounded textbook
# standard potentials (Fe2+/Fe −0.44 V, Fe3+/Fe2+ 0.771 V, Fe2O3/Fe2+, Fe3O4/Fe2+, Fe2O3/Fe3O4,
# Fe3O4/Fe), simplified (no hydroxo or ferrate species). Illustrative, not a computed diagram.
_SYN_POURBAIX = {
    "Fe^{3+}": [(0.0, 0.771), (1.76, 0.771), (1.76, 1.6), (0.0, 1.6)],
    "Fe^{2+}": [(0.0, -0.618), (9.0, -0.618), (7.26, -0.204), (1.76, 0.771), (0.0, 0.771)],
    "Fe2O3": [(1.76, 0.771), (7.26, -0.204), (14.0, -0.608), (14.0, 1.6), (1.76, 1.6)],
    "Fe3O4": [(7.26, -0.204), (9.0, -0.618), (14.0, -0.914), (14.0, -0.608)],
    "Fe": [(0.0, -1.2), (14.0, -1.2), (14.0, -0.914), (9.0, -0.618), (0.0, -0.618)],
}


def _example_pourbaix() -> dict[str, Any]:
    """Synthetic, simplified Fe–H2O diagram (25 °C, ion activity 10⁻⁶) with a neutral operating window."""
    return {
        "regions": {k: [list(p) for p in v] for k, v in _SYN_POURBAIX.items()},
        "ph_range": (0.0, 14.0),
        "e_range": (-1.2, 1.6),
        "point": (7.0, 0.2),
        "window": ((6.0, 8.0), (-0.3, 0.3)),
        "species": "Fe^{2+}",
        "title": "Synthetic Fe–H2O: the oxide is stable at neutral pH",
    }


def _water_lines(t_c: float) -> tuple[float, float, float]:
    """(E of H2/H2O at pH 0, E of O2/H2O at pH 0, slope per pH) in V vs. SHE."""
    t_k = t_c + 273.15
    slope = -math.log(10) * _R * t_k / _F
    return 0.0, _E_O2 + _DE_O2_DT * (t_k - 298.15), slope


def _polygon(value: Any, name: str) -> np.ndarray:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        fail(f"{name} must be a list of (pH, E) vertices.", f"Pass {name}=[(0, -0.6), (9, -0.6), ...], three or more vertices.")
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        fail(f"{name} holds vertices that are not number pairs.", "Pass each vertex as (pH, E).")
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 3:
        fail(f"{name} must hold three or more (pH, E) vertices.", "Pass the region's outline as (pH, E) pairs.")
    if not np.isfinite(arr).all():
        fail(f"{name} has non-finite vertices.", "Pass finite (pH, E) numbers.")
    area = 0.5 * float(np.sum(arr[:, 0] * np.roll(arr[:, 1], -1) - np.roll(arr[:, 0], -1) * arr[:, 1]))
    if abs(area) < 1e-12:
        fail(f"{name} encloses no area.", "Check the vertex order: they should trace the region's outline.")
    return arr


def _inside_window(lo: float, hi: float, ph: float, e: float, slope: float) -> float:
    """Signed margin (V) of (pH, E) inside the water window: >= 0 inside."""
    return min(e - (lo + slope * ph), (hi + slope * ph) - e)


@matter_kind("pourbaix", positional=("regions",), example=_example_pourbaix)
def pourbaix(
    regions: Mapping[str, Sequence[tuple[float, float]]],
    *,
    ph_range: tuple[float, float] = (0.0, 14.0),
    e_range: tuple[float, float] | None = None,
    temperature_c: float = 25.0,
    activity: float = 1e-6,
    point: tuple[float, float] | None = None,
    window: tuple[tuple[float, float], tuple[float, float]] | None = None,
    species: str | None = None,
    title: str | None = None,
    height_mm: float = 66.0,
) -> Any:
    """Potential–pH (Pourbaix) diagram from stability regions, with water's stability lines.

    ``regions`` maps a species ("Fe^{2+}", "Fe2O3") to its region's outline, ``[(pH, E vs. SHE
    in V), ...]``. ``temperature_c`` sets the water lines' slope (−0.0592 V per pH at 25 °C) and
    ``activity`` states the dissolved-ion activity the regions were computed for. ``point=(pH,
    E)`` marks an operating point and names the species stable there; ``window=((pH_lo, pH_hi),
    (E_lo, E_hi))`` marks an operating window and checks it against water's stability region;
    ``species`` (default: the one at ``point``) gets its pH and potential range of stability.
    """
    if not isinstance(regions, Mapping) or not regions:
        fail("regions must map species to (pH, E) outlines.", "Pass regions={'Fe2O3': [(1.8, 0.77), (14, -0.6), ...], ...}.")
    polys: dict[str, np.ndarray] = {}
    for key, val in regions.items():
        if not isinstance(key, str) or not key.strip():
            fail(f"regions key {key!r} is not a species name.", "Use text keys such as 'Fe2O3' or 'Fe^{2+}'.")
        polys[key] = _polygon(val, f"regions[{key!r}]")
    ph_lo, ph_hi = as_range(ph_range, "ph_range")
    if e_range is not None:
        e_lo, e_hi = as_range(e_range, "e_range")
    else:
        e_all = np.concatenate([p[:, 1] for p in polys.values()])
        e_lo, e_hi = float(e_all.min()), float(e_all.max())
    t_c = as_float(temperature_c, "temperature_c", minimum=0.0, maximum=300.0)
    act = as_float(activity, "activity", positive=True, maximum=1.0)
    w_h2, w_o2, slope = _water_lines(t_c)
    height = as_float(height_mm, "height_mm", positive=True)
    if title is not None:
        _text_arg(title, "title")
    paths = {k: MplPath(np.vstack([p, p[:1]]), closed=True) for k, p in polys.items()}

    def _at(ph: float, e: float) -> list[str]:
        return [k for k, pa in paths.items() if pa.contains_point((ph, e), radius=1e-9) or pa.contains_point((ph, e), radius=-1e-9)]

    fact_list: list[Fact] = []
    pt = None
    here: list[str] = []
    if point is not None:
        if isinstance(point, (str, bytes)) or not isinstance(point, Sequence) or len(point) != 2:
            fail("point must be (pH, E).", "Pass point=(7.0, 0.2): pH and potential in V vs. SHE.")
        pt = (as_float(point[0], "point pH"), as_float(point[1], "point E"))
        here = _at(*pt)
        where = f"pH {pt[0]:g}, {_fmt(pt[1])} V vs. SHE"
        if not here:
            fact_list.append(Fact("stable_species", "none", item=where, text=f"No region covers {where}"))
        elif len(here) == 1:
            fact_list.append(Fact("stable_species", here[0], item=where, text=f"{chem(here[0], 'plain')} is stable at {where}"))
        else:
            both = " and ".join(chem(h, "plain") for h in here)
            fact_list.append(Fact("stable_species", " / ".join(here), item=where, text=f"{where} lies on the boundary of {both}"))
        margin = _inside_window(w_h2, w_o2, pt[0], pt[1], slope)
        fact_list.append(Fact("water_stability", "inside" if margin >= 0 else "outside", item=where,
                              text=f"The point at {where} lies {'inside' if margin >= 0 else 'outside'} water's stability region "
                                   f"({abs(margin):.2f} V {'from the nearer' if margin >= 0 else 'beyond the'} water line)"))  # fmt: skip
    win = None
    if window is not None:
        if isinstance(window, (str, bytes)) or not isinstance(window, Sequence) or len(window) != 2:
            fail("window must be ((pH_lo, pH_hi), (E_lo, E_hi)).", "Pass window=((6, 8), (-0.3, 0.3)).")
        (wp_lo, wp_hi), (we_lo, we_hi) = as_range(window[0], "window pH"), as_range(window[1], "window E")
        win = (wp_lo, wp_hi, we_lo, we_hi)
        corners = [(a, b) for a in (wp_lo, wp_hi) for b in (we_lo, we_hi)]
        margin = min(_inside_window(w_h2, w_o2, a, b, slope) for a, b in corners)
        desc = f"pH {wp_lo:g}–{wp_hi:g}, {_fmt(we_lo)} to {_fmt(we_hi)} V vs. SHE"
        if margin >= 0:
            text = f"The operating window ({desc}) lies inside water's stability region, at least {margin:.2f} V from either water line"
        else:
            over_o2 = max(b - (w_o2 + slope * a) for a, b in corners)
            under_h2 = max((w_h2 + slope * a) - b for a, b in corners)
            bits = ([f"{over_o2:.2f} V above O2 evolution"] if over_o2 > 0 else []) + ([f"{under_h2:.2f} V below H2 evolution"] if under_h2 > 0 else [])
            text = f"The operating window ({desc}) extends outside water's stability region: {' and '.join(bits)}"
        fact_list.append(Fact("water_stability", "inside" if margin >= 0 else "outside", item="operating window", text=text))
        covered = sorted({s for a, b in [*corners, (0.5 * (wp_lo + wp_hi), 0.5 * (we_lo + we_hi))] for s in _at(a, b)})
        if covered:
            fact_list.append(Fact("stable_species", ", ".join(covered), item="operating window",
                                  text=f"Species across the operating window: {', '.join(chem(c, 'plain') for c in covered)}"))  # fmt: skip
    target = species if species is not None else (here[0] if len(here) == 1 else None)
    if target is not None:
        if target not in polys:
            fail(f"species={target!r} is not a region.", f"Use one of: {', '.join(polys)}.")
        p = polys[target]
        pr = (max(float(p[:, 0].min()), ph_lo), min(float(p[:, 0].max()), ph_hi))
        er = (max(float(p[:, 1].min()), e_lo), min(float(p[:, 1].max()), e_hi))
        sp = chem(target, "plain")
        clip = " (to the edge of the diagram)" if pr[1] >= ph_hi - 1e-9 or er[1] >= e_hi - 1e-9 or er[0] <= e_lo + 1e-9 else ""
        fact_list.append(Fact("stability_ph_range", f"{pr[0]:.3g}–{pr[1]:.3g}", item=target,
                              text=f"{sp} is stable from pH {pr[0]:.3g} to {pr[1]:.3g}{clip}"))  # fmt: skip
        fact_list.append(Fact("stability_potential_range", f"{er[0]:.3g} to {er[1]:.3g} V", item=target,
                              text=f"{sp} is stable from {_fmt(er[0])} to {_fmt(er[1])} V vs. SHE{clip}"))  # fmt: skip

    def _draw(ax: Axes, m: MatterCtx) -> None:
        clean_axes(ax, m, grid_x=False, grid_y=False)
        narrow = m.width_em < _NARROW_EM
        ax.set_xlim(ph_lo, ph_hi)
        ax.set_ylim(e_lo, e_hi)
        ax.xaxis.set_major_locator(MaxNLocator(5 if narrow else 8, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(5 if narrow else 7))
        ax.set_yticks([t for t in ax.get_yticks() if e_lo <= t <= e_hi])
        ax.set_xlabel("pH", fontsize=m.label_pt)
        ax.set_ylabel("E vs. SHE (V)", fontsize=m.label_pt)
        m.refit(ax)
        for i, (k, p) in enumerate(polys.items()):
            ax.add_patch(Polygon(p, closed=True, facecolor=_series_colour(m, i), alpha=0.13, edgecolor="none", zorder=1))
            ax.add_patch(Polygon(p, closed=True, facecolor="none", edgecolor=m.theme.ink, lw=m.lw(0.9), zorder=3))
        xs = np.array([ph_lo, ph_hi])
        for e0 in (w_h2, w_o2):
            ax.plot(xs, e0 + slope * xs, color=m.theme.muted, lw=m.lw(1.0), ls=(0, (4.0, 2.2)), zorder=4)
        # Species names at the interior point clearest of every line, at the annotation size,
        # else the smallest permitted size, else beside the region with a leader.
        k_mm = 25.4 / float(ax.figure.dpi)
        water = [ax.transData.transform(np.column_stack([xs, e0 + slope * xs])) * k_mm for e0 in (w_h2, w_o2)]
        edges = [ax.transData.transform(np.vstack([p, p[:1]])) * k_mm for p in polys.values()]
        lines_mm = [*edges, *water, _frame_mm(ax)]
        if win is not None:
            lines_mm.append(ax.transData.transform(np.array([[win[0], win[2]], [win[1], win[2]], [win[1], win[3]],
                                                             [win[0], win[3]], [win[0], win[2]]])) * k_mm)  # fmt: skip
        place = _Placer(ax, m, m.annot_pt)
        for poly in lines_mm:
            place.add_line(*ax.transData.inverted().transform(poly / k_mm).T, 0.3)
        if pt is not None:
            place.add_points([pt[0]], [pt[1]], m.ms(5.5) * PT_TO_MM / 2)
        taken: list[np.ndarray] = []
        for k, p in polys.items():
            pa = paths[k]
            gx, gy = np.meshgrid(np.linspace(p[:, 0].min(), p[:, 0].max(), 28), np.linspace(p[:, 1].min(), p[:, 1].max(), 28))
            cand = np.column_stack([gx.ravel(), gy.ravel()])
            cand = cand[(cand[:, 0] > ph_lo) & (cand[:, 0] < ph_hi) & (cand[:, 1] > e_lo) & (cand[:, 1] < e_hi)]
            cand = cand[pa.contains_points(cand)] if len(cand) else cand
            pix = ax.transData.transform(cand) * k_mm if len(cand) else np.empty((0, 2))
            done = False
            for size in dict.fromkeys((m.annot_pt, m.fine_pt)):
                text = m.chem(k)
                hw = m.text_mm(text, size, "bold") / 2 + 0.4
                hh = size * PT_TO_MM * 0.7 + 0.2
                scores = _clearances(pix, hw, hh, [*lines_mm, *taken])
                if len(scores) and scores.max() >= 1.0:
                    j = int(np.argmax(scores))
                    ax.text(float(cand[j][0]), float(cand[j][1]), text, ha="center", va="center", fontsize=size,
                            fontweight="bold", color=m.theme.ink, zorder=7)  # fmt: skip
                    c = pix[j]
                    box = np.array([[c[0] - hw, c[1] - hh], [c[0] + hw, c[1] - hh], [c[0] + hw, c[1] + hh],
                                    [c[0] - hw, c[1] + hh], [c[0] - hw, c[1] - hh]])  # fmt: skip
                    taken.append(box)
                    place.add_box_mm((c[0] - hw, c[1] - hh, c[0] + hw, c[1] + hh))
                    done = True
                    break
            if not done:
                anchor = cand[int(np.argmax(scores))] if len(cand) and len(scores) else p.mean(axis=0)
                spot = None
                for size in dict.fromkeys((m.annot_pt, m.fine_pt)):
                    side = _Placer(ax, m, size)
                    side.pts, side.boxes = place.pts, place.boxes
                    spot = side.place(_Label(float(anchor[0]), float(anchor[1]), m.chem(k), m.theme.ink, "bold",
                                             ("right", "left", "above", "below", "above_right", "below_right", "above_left",
                                              "below_left"), 1.2, optional=True), tiers=(1.0, 2.2, 3.6, 5.0, 7.0, 9.0))  # fmt: skip
                    if spot is not None:
                        _draw_spot(ax, m, spot, size)
                        place.pts, place.boxes = side.pts, side.boxes
                        taken.append(np.array([[spot.box[0], spot.box[1]], [spot.box[2], spot.box[1]],
                                               [spot.box[2], spot.box[3]], [spot.box[0], spot.box[3]],
                                               [spot.box[0], spot.box[1]]]))  # fmt: skip
                        break
                if spot is None:  # no room for the name inside or beside its region at this size
                    _advise_dropped(m, chem(k, "plain"), "region label")
        col = m.accent(1)
        if win is not None:
            ax.add_patch(Rectangle((win[0], win[2]), win[1] - win[0], win[3] - win[2], facecolor="none", edgecolor=m.ctx.text_color(col),
                                   lw=m.lw(1.3), zorder=6))  # fmt: skip
        if pt is not None:
            ax.plot([pt[0]], [pt[1]], "o", ms=m.ms(5.5), color=m.ctx.text_color(col), mec=m.theme.background, mew=m.lw(0.7), zorder=8)

    parts = [f"{t_c:g} °C, ion activity {_activity(act)}", "dashed: water stability limits"]
    if pt is not None or win is not None:
        parts.append("; ".join(x for x in (("dot: operating point" if pt is not None else ""), ("box: operating window" if win is not None else "")) if x))
    data = {
        "regions": polys,
        "ph_range": (ph_lo, ph_hi),
        "e_range": (e_lo, e_hi),
        "temperature_c": t_c,
        "activity": act,
        "water_lines": {"h2_at_ph0": w_h2, "o2_at_ph0": w_o2, "slope_v_per_ph": slope},
        "reference": "SHE",
        "point": pt,
        "point_species": here,
        "window": win,
        "species": target,
    }
    return matter_panel(
        "pourbaix",
        _draw,
        title=title or "Pourbaix diagram",
        label="E vs. SHE",
        unit="V",
        height_mm=height,
        describe=f"Potential–pH (Pourbaix) diagram of {len(polys)} species at {t_c:g} °C",
        facts=fact_list,
        measure_note="; ".join(parts),
        data=data,
    )


def _activity(a: float) -> str:
    if a == 1.0:
        return "1"
    k = math.log10(a)
    return f"10^{round(k)}" if abs(k - round(k)) < 1e-9 else f"{a:.2g}"
