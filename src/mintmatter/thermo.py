"""Thermodynamics panels: ``matter.convex_hull``, ``matter.ternary`` and ``matter.isotherm``.

The direct-label placer this module used to hold is :class:`mintmatter._style.LabelPlacer`;
the old private names (``_Placer``, ``_Label``, ``_draw_spot`` ...) remain as aliases.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon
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
    same_length,
)
from ._style import (
    ALL_DIRS,
    FAR_TIERS,
    LABEL_DIRS,
    NARROW_EM,
    WIDE_DIRS,
    Label,
    LabelPlacer,
    Spot,
    clean_axes,
    draw_label,
    seq_cmap,
    split_unit,
    text_arg,
)
from ._text import chem

__all__ = ["convex_hull", "isotherm", "ternary"]

QUANTITY_LABELS.update(
    {
        "hull_phases": "Phases on the hull",
        "formation_energy": "Formation energy",
        "energy_above_hull": "Energy above hull",
        "stable_phases": "Stable phases",
        "composition": "Composition",
        "uptake": "Uptake",
        "max_uptake": "Maximum uptake",
        "hysteresis": "Hysteresis",
        "adsorbate": "Adsorbate",
        "temperature": "Temperature",
        "bet_area": "BET surface area",
        "pore_volume": "Total pore volume",
        "best_sample_value": "Best sample",
        "n_samples": "Sampled compositions",
    }
)
CLAIM_ALIASES.update({"best_sample_value": ("best", "highest", "top", "best sample", "best composition")})

# Stable within this many eV/atom of the hull (numerical tolerance, not a physical window).
_HULL_TOL_EV = 1e-6
# Shared helpers live in _style; these private names stay for modules written against them
# (advanced, battery, kinetics, eds, dynamics, ml, phase ...).
_NARROW_EM = NARROW_EM
_DIRS = LABEL_DIRS
_ALL_DIRS = ALL_DIRS
_WIDE_DIRS = WIDE_DIRS
_FAR_TIERS = FAR_TIERS
_Label = Label
_Spot = Spot
_Placer = LabelPlacer
_draw_spot = draw_label
_split_unit = split_unit
_text_arg = text_arg


def _labels(value: Any, n: int, name: str = "labels") -> list[str]:
    if isinstance(value, str) or not isinstance(value, Sequence):
        fail(f"{name} must be a list of names, got {type(value).__name__}.", f"Pass {name}=['A', 'AB', ...], one per point.")
    out = list(value)
    if len(out) != n:
        fail(f"{name} has {len(out)} names for {n} points.", f"Pass one name per point in {name}= (or leave it empty).",
             rule="matter_length_mismatch")  # fmt: skip
    for i, s in enumerate(out):
        if not isinstance(s, str):
            fail(f"{name}[{i}] is not text ({s!r}).", f"Pass {name}= as strings.")
    return out


# --------------------------------------------------------------------------- #
# Binary convex hull
# --------------------------------------------------------------------------- #


def _lower_hull(xs: np.ndarray, ys: np.ndarray) -> list[int]:
    """Indices of the lower-hull vertices, left to right (lowest entry per composition)."""
    best: dict[float, int] = {}
    for i, (x, y) in enumerate(zip(xs, ys, strict=True)):
        if float(x) not in best or y < ys[best[float(x)]]:
            best[float(x)] = i
    order = [best[x] for x in sorted(best)]
    hull: list[int] = []
    for idx in order:
        while len(hull) >= 2:
            i1, i2 = hull[-2], hull[-1]
            cross = (xs[i2] - xs[i1]) * (ys[idx] - ys[i1]) - (ys[i2] - ys[i1]) * (xs[idx] - xs[i1])
            if cross <= 0.0:
                hull.pop()
            else:
                break
        hull.append(idx)
    return hull


def _example_convex_hull() -> dict[str, Any]:
    """Li–Si formation energies (eV/atom), illustrative values shaped like the 0 K DFT hull."""
    return {
        "x": [0.0, 0.25, 0.5, 0.545, 0.62, 0.692, 0.786, 0.815, 0.88, 1.0],
        "formation_energy": [0.0, -0.04, -0.21, -0.27, -0.19, -0.34, -0.38, -0.35, -0.14, 0.0],
        "labels": ["Si", "LiSi3", "LiSi", "Li12Si7", "Li13Si8", "Li9Si4", "Li15Si4", "Li22Si5", "Li7Si", "Li"],
        "endmembers": ["Si", "Li"],
        "threshold_ev": 0.05,
        "highlight": "Li15Si4",
        "title": "Li15Si4 is the deepest phase on the Li–Si hull",
    }


@matter_kind("convex_hull", positional=("x", "formation_energy"), example=_example_convex_hull)
def convex_hull(
    x: Sequence[float],
    formation_energy: Sequence[float],
    *,
    labels: Sequence[str] = (),
    endmembers: tuple[str, str] = ("A", "B"),
    threshold_ev: float | None = 0.05,
    highlight: str | None = None,
    title: str | None = None,
    height_mm: float = 64.0,
) -> Any:
    """Binary formation-energy convex hull for ``A(1−x)B(x)``, energies in eV/atom.

    The lower convex hull is computed from the points (the lowest entry at each
    composition); every phase off it gets its energy above the hull (meV/atom), and phases
    within ``threshold_ev`` of it are shaded and labelled. Both end members (x = 0 and
    x = 1) must be present, since the hull is anchored on them.
    """
    xs = as_1d(x, "x", min_len=2)
    ys = as_1d(formation_energy, "formation_energy", min_len=2)
    n = same_length(x=xs, formation_energy=ys)
    if (xs < -1e-9).any() or (xs > 1 + 1e-9).any():
        fail(f"x spans {xs.min():g} to {xs.max():g}; a binary composition lies in 0 to 1.",
             "Pass x as the fraction of the second end member, from 0 to 1.")  # fmt: skip
    if xs.min() > 1e-9 or xs.max() < 1 - 1e-9:
        fail("the hull needs both end members (x = 0 and x = 1).",
             "Add the elemental references at x = 0 and x = 1 (formation energy 0 eV/atom).")  # fmt: skip
    names = _labels(labels, n) if len(labels) else [f"x = {v:.2f}" for v in xs]
    if isinstance(endmembers, str) or not isinstance(endmembers, Sequence) or len(endmembers) != 2:
        fail("endmembers must be two names, e.g. ('Si', 'Li').", "Pass endmembers=(A, B).")
    end_a, end_b = (_text_arg(e, "endmembers") for e in endmembers)
    thr = as_float(threshold_ev, "threshold_ev", minimum=0.0) if threshold_ev is not None else None
    if highlight is not None and highlight not in names:
        fail(f"highlight={highlight!r} is not one of the labels.", f"Use one of: {', '.join(names)}.")
    if title is not None:
        _text_arg(title, "title")
    height = as_float(height_mm, "height_mm", positive=True)

    hull_idx = _lower_hull(xs, ys)
    hx, hy = xs[hull_idx], ys[hull_idx]
    e_hull = ys - np.interp(xs, hx, hy)
    on_hull = e_hull <= _HULL_TOL_EV
    deepest = int(np.argmin(np.where(on_hull, ys, np.inf)))
    system = f"{end_a}–{end_b}"

    stable_names = [names[i] for i in np.argsort(xs) if on_hull[i]]
    off = [i for i in np.argsort(e_hull) if not on_hull[i]]
    fact_list = [
        Fact("hull_phases", ", ".join(chem(s, "plain") for s in stable_names), item=system,
             method="lower convex hull of the formation energies",
             text=f"{len(stable_names)} phases on the {system} hull: {', '.join(stable_names)}"),
        Fact("formation_energy", round(float(ys[deepest]), 4), "eV/atom", item=names[deepest],
             method="deepest point on the hull"),
    ]  # fmt: skip
    fact_list += [
        Fact("energy_above_hull", round(1000.0 * float(e_hull[i]), 1), "meV/atom", item=names[i],
             method="vertical distance to the hull")
        for i in off
    ]  # fmt: skip
    if thr is not None and off:
        near = [names[i] for i in off if e_hull[i] <= thr]
        fact_list.append(Fact("near_hull", len(near), item=system, method=f"within {thr * 1000:g} meV/atom",
                              text=f"{len(near)} phase(s) off the hull lie within {thr * 1000:g} meV/atom"
                              + (f": {', '.join(near)}" if near else "")))  # fmt: skip

    def _draw(ax: Axes, m: MatterCtx) -> None:
        clean_axes(ax, m, grid_x=False, grid_y=True)
        narrow = m.width_em < _NARROW_EM
        accent, warm, ink = m.accent(0), m.accent(1), m.theme.ink
        y_lo = float(np.min(ys))
        y_hi = max(float(np.max(ys)), float(np.max(hy)) + (thr or 0.0), 0.0)
        pad = max(0.05, 0.2 * (y_hi - y_lo))
        ax.set_xlim(-0.04, 1.04)
        ax.set_ylim(y_lo - pad, y_hi + 0.6 * pad)
        ticks = [0.0, 0.5, 1.0] if narrow else [0.0, 0.25, 0.5, 0.75, 1.0]
        ax.set_xticks(ticks)
        ax.set_xticklabels([chem(end_a, "mathtext")] + [f"{t:g}" for t in ticks[1:-1]] + [chem(end_b, "mathtext")])
        ax.set_xlabel(m.chem(f"x in {end_a}_{{1-x}}{end_b}_x"), fontsize=m.label_pt)
        ax.set_ylabel(m.chem("ΔH_f (eV/atom)"), fontsize=m.label_pt)
        m.refit(ax)

        if thr:
            ax.fill_between(hx, hy, hy + thr, facecolor=accent, edgecolor="none", alpha=0.12, zorder=1)
        ax.axhline(0.0, color=m.theme.axis, lw=m.lw(0.7), ls=":", zorder=2)
        ax.plot(hx, hy, color=ink, lw=m.lw(1.5), zorder=3)
        r_on, r_off = m.ms(6.5) * PT_TO_MM / 2, m.ms(5.5) * PT_TO_MM / 2
        place = _Placer(ax, m, m.annot_pt)
        place.add_line(hx, hy, m.lw(1.5) * PT_TO_MM / 2 + 0.2)
        place.add_line([-0.04, 1.04], [0.0, 0.0], 0.2)
        for i in off:
            within = thr is not None and e_hull[i] <= thr
            col = warm if within else m.theme.context_line
            ax.plot([xs[i], xs[i]], [ys[i] - e_hull[i], ys[i]], color=col, lw=m.lw(0.8), ls="--", zorder=2)
            ax.plot([xs[i]], [ys[i]], "o", ms=m.ms(5.5), mfc=m.theme.background, mec=col, mew=m.lw(1.2), zorder=5)
            place.add_line([xs[i], xs[i]], [ys[i] - e_hull[i], ys[i]], 0.3)
        for i in np.flatnonzero(on_hull):
            col = accent if names[i] == highlight else ink
            ax.plot([xs[i]], [ys[i]], "o", ms=m.ms(7.0 if names[i] == highlight else 6.0), color=col,
                    mec=m.theme.background, mew=m.lw(0.8), zorder=6)  # fmt: skip
        place.add_points(xs, ys, r_on)

        gap = r_on + 0.8
        labels_: list[_Label] = []
        for i in np.flatnonzero(on_hull):
            if xs[i] <= 1e-9 or xs[i] >= 1 - 1e-9:
                continue  # end members are named on the axis
            hi = names[i] == highlight
            col = m.ctx.text_color(accent) if hi else ink
            labels_.append(_Label(float(xs[i]), float(ys[i]), m.chem(names[i]), col, "bold" if hi else "normal",
                                  ("below", "below_right", "below_left", "right", "left"), gap))  # fmt: skip
        for i in off:
            within = thr is not None and e_hull[i] <= thr
            key = within or names[i] == highlight
            if narrow and not key:
                continue
            col = m.ctx.text_color(warm if within else m.theme.muted)
            labels_.append(_Label(float(xs[i]), float(ys[i]), m.chem(names[i]), col, "bold" if key else "normal",
                                  ("above", "above_left", "above_right", "left", "right"), r_off + 0.8,
                                  optional=not key or (narrow and names[i] != highlight)))  # fmt: skip
        # Highlight first, then the deepest phases: the ones a reader looks for win the space.
        labels_.sort(key=lambda lb: (lb.weight != "bold", lb.y))
        for lab in labels_:
            spot = place.place(lab)
            if spot is not None:
                _draw_spot(ax, m, spot, m.annot_pt, shrink_pt=m.ms(6.0) / 2 + 1)

    near_txt = f"; shaded: within {thr * 1000:g} meV/atom of the hull" if thr else ""
    note = f"filled: on the hull; open: above it (dashed: distance to the hull){near_txt}"
    data = {
        "x": xs,
        "formation_energy": ys,
        "labels": names,
        "endmembers": (end_a, end_b),
        "hull_indices": hull_idx,
        "on_hull": on_hull,
        "e_above_hull": e_hull,
        "hull_x": hx,
        "hull_y": hy,
        "threshold_ev": thr,
        "deepest": names[deepest],
        "highlight": highlight,
        # formation_energy, e_above_hull, hull_y and threshold_ev are all in this unit
        "energy_unit": "eV/atom",
    }
    return matter_panel(
        "convex_hull",
        _draw,
        title=title or f"{system} convex hull",
        label="Formation energy",
        unit="eV/atom",
        height_mm=height,
        describe=f"Binary formation-energy convex hull for {system}",
        facts=fact_list,
        measure_note=note,
        data=data,
    )


# --------------------------------------------------------------------------- #
# Gibbs ternary
# --------------------------------------------------------------------------- #

_H_TRI = math.sqrt(3.0) / 2.0


def _bary_to_xy(a: float, b: float, c: float) -> tuple[float, float]:
    s = a + b + c
    a, b, c = a / s, b / s, c / s
    return (b + 0.5 * c, _H_TRI * c)


def _fractions(value: Any, name: str) -> tuple[float, float, float]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) < 3:
        fail(f"{name} must start with three mole fractions (a, b, c).", f"Pass {name} as (a, b, c, ...).")
    a, b, c = (as_float(v, f"{name} fraction") for v in value[:3])
    if min(a, b, c) < -1e-9:
        fail(f"{name} has a negative fraction ({a:g}, {b:g}, {c:g}).", "Pass mole fractions between 0 and 1.")
    s = a + b + c
    if abs(s - 1.0) > 0.01:
        fail(
            f"{name} fractions sum to {s:.4g}, not 1.",
            "Pass mole fractions that sum to 1, e.g. Li3PS4 -> (3/8, 1/8, 4/8).",
            rule="matter_fractions_sum",
        )
    return (max(a, 0.0) / s, max(b, 0.0) / s, max(c, 0.0) / s)


def _example_ternary() -> dict[str, Any]:
    """Li–P–S phases (mole fractions), stability flags illustrative, after the 0 K Li–P–S hull."""
    return {
        "points": [
            (1.0, 0.0, 0.0, "Li", True), (0.0, 1.0, 0.0, "P", True), (0.0, 0.0, 1.0, "S", True),
            (2 / 3, 0.0, 1 / 3, "Li2S", True), (0.75, 0.25, 0.0, "Li3P", True), (0.0, 2 / 7, 5 / 7, "P2S5", True),
            (3 / 8, 1 / 8, 4 / 8, "Li3PS4", True), (7 / 21, 3 / 21, 11 / 21, "Li7P3S11", False),
        ],
        "corners": ["Li", "P", "S"],
        "tie_lines": [(0, 3), (0, 4), (3, 4), (3, 6), (4, 6), (1, 4), (1, 6), (1, 5), (2, 5), (2, 6), (5, 6)],
        "highlight_region": [(0.42, 0.11, 0.47), (0.30, 0.16, 0.54), (0.34, 0.10, 0.56)],
        "highlight_label": "superionic glass window",
        "highlight_point": "Li3PS4",
        "title": "Li3PS4 lies on the Li2S–P2S5 join",
    }  # fmt: skip


def _lower_first(text: str) -> str:
    """"Mass activity" -> "mass activity" mid-sentence; "BET area", "Pt loading" kept."""
    from ._text import _ELEMENTS

    first = text.split()[0] if text.split() else ""
    if len(text) > 1 and text[0].isupper() and text[1].islower() and first not in _ELEMENTS and first.isalpha():
        return text[0].lower() + text[1:]
    return text


def _tri_side_mm(w_mm: float, margin_mm: float, label_mm: float) -> float:
    """The ternary triangle's side (mm) in a plot box ``w_mm`` wide: margins on both sides and
    room for the widest point label beside the triangle."""
    return w_mm - 2 * margin_mm - 1.2 * label_mm


@matter_kind("ternary", positional=("points",), example=_example_ternary)
def ternary(
    points: Sequence[tuple[float, float, float, str, bool]],
    *,
    corners: tuple[str, str, str] = ("A", "B", "C"),
    tie_lines: Sequence[tuple[int, int]] = (),
    highlight_region: Sequence[tuple[float, float, float]] = (),
    highlight_label: str | None = None,
    highlight_point: str | None = None,
    title: str | None = None,
    height_mm: float = 64.0,
    samples: Sequence[Sequence[float]] | None = None,
    sample_label: str | None = None,
    best: int | str | None = None,
    sample_unit: str | None = None,
) -> Any:
    """Gibbs ternary phase diagram: ``points`` are ``(a, b, c, label, stable)`` mole fractions.

    Fractions must sum to 1 (within 0.01; they are then normalised exactly). The stable
    phases are counted and named; the highlighted phase's composition is stated, and so is
    any two-phase join (between two other stable phases) it lies on. A point's label may be
    ``None`` or ``""`` (drawn, not named).

    ``samples`` is an unlabelled layer of sampled compositions ``(a, b, c)`` or, with a value,
    ``(a, b, c, value)``: values colour the samples on a sequential ramp with a key named
    ``sample_label`` (its unit from ``sample_unit=``, else from a parenthesised unit ending the
    label: "Mass activity (A/mg Pt)"). ``best`` rings one sample: its index, or ``"max"`` / ``"min"`` of the
    values. With samples, ``points`` may be empty.
    """
    if isinstance(points, (str, bytes)) or not isinstance(points, Sequence):
        fail("points must be a list of (a, b, c, label, stable) tuples.", "Pass points=[(1, 0, 0, 'A', True), ...].")
    if len(points) < 3 and not samples:
        fail(f"points has {len(points)} entries; a ternary needs at least 3 (or samples=).",
             "Pass at least the three corners, or samples=[(a, b, c), ...].")  # fmt: skip
    comps: list[tuple[float, float, float]] = []
    names: list[str] = []
    stable: list[bool] = []
    for i, p in enumerate(points):
        if isinstance(p, (str, bytes)) or not isinstance(p, Sequence) or len(p) != 5:
            fail(f"points[{i}] must be (a, b, c, label, stable), got {p!r}.", "Pass points=[(a, b, c, 'name', True), ...].")
        comps.append(_fractions(p, f"points[{i}]"))
        names.append("" if p[3] is None or p[3] == "" else _text_arg(p[3], f"points[{i}] label"))
        if not isinstance(p[4], (bool, np.bool_)):
            fail(f"points[{i}] stable flag must be True or False, got {p[4]!r}.", "Pass the fifth item as a bool.")
        stable.append(bool(p[4]))
    if isinstance(corners, str) or not isinstance(corners, Sequence) or len(corners) != 3:
        fail("corners must be three names, e.g. ('Li', 'P', 'S').", "Pass corners=(A, B, C).")
    corner_names = tuple(_text_arg(c, "corners") for c in corners)
    ties: list[tuple[int, int]] = []
    for k, t in enumerate(tie_lines):
        if isinstance(t, (str, bytes)) or not isinstance(t, Sequence) or len(t) != 2:
            fail(f"tie_lines[{k}] must be a pair of point indices.", "Pass tie_lines=[(i, j), ...].")
        i, j = (int(as_float(v, f"tie_lines[{k}]")) for v in t)
        if not (0 <= i < len(points) and 0 <= j < len(points)) or i == j:
            fail(f"tie_lines[{k}]=({i}, {j}) does not join two of the {len(points)} points.",
                 f"Use indices 0 to {len(points) - 1}, two different ones.")  # fmt: skip
        ties.append((i, j))
    region = [_fractions(v, f"highlight_region[{k}]") for k, v in enumerate(highlight_region)]
    if region and len(region) < 3:
        fail("highlight_region needs at least three vertices.", "Pass three or more (a, b, c) vertices, or none.")
    if highlight_label is not None:
        _text_arg(highlight_label, "highlight_label")
    if highlight_point is not None and (not highlight_point or highlight_point not in names):
        fail(f"highlight_point={highlight_point!r} is not one of the point labels.",
             f"Use one of: {', '.join(n for n in names if n)}.")  # fmt: skip
    samp: list[tuple[float, float, float]] = []
    samp_v: list[float] = []
    for k, v in enumerate(samples or ()):
        samp.append(_fractions(v, f"samples[{k}]"))
        if len(v) > 3:
            samp_v.append(as_float(v[3], f"samples[{k}] value"))
    if samp_v and len(samp_v) != len(samp):
        fail("some samples carry a value and some do not.", "Pass every sample as (a, b, c) or every one as (a, b, c, value).")
    if sample_label is not None:
        _text_arg(sample_label, "sample_label")
    s_name, s_unit = split_unit(sample_label) if sample_label else ("value", "")
    if sample_unit is not None:
        s_unit = _text_arg(sample_unit, "sample_unit", empty_ok=True)
    best_i: int | None = None
    if best is not None:
        if not samp:
            fail("best= picks one of the samples, and there are none.", "Pass samples=, or drop best=.")
        if best in ("max", "min"):
            if not samp_v:
                fail(f"best={best!r} needs sample values.", "Pass samples as (a, b, c, value), or best= an index.")
            best_i = int(np.argmax(samp_v) if best == "max" else np.argmin(samp_v))
        else:
            best_i = int(as_float(best, "best"))
            if not 0 <= best_i < len(samp):
                fail(f"best={best!r} is not a sample index (0 to {len(samp) - 1}).", "Pass an index, 'max' or 'min'.")
    if title is not None:
        _text_arg(title, "title")
    height = as_float(height_mm, "height_mm", positive=True)

    system = "–".join(corner_names)
    xy = [_bary_to_xy(*c) for c in comps]
    st_names = [n for n, s in zip(names, stable, strict=True) if s and n]
    meta_names = [n for n, s in zip(names, stable, strict=True) if not s and n]
    fact_list = [
        Fact("stable_phases", ", ".join(chem(s, "plain") for s in st_names), item=system,
             text=f"{len(st_names)} stable phases in {system}: {', '.join(st_names)}"),
    ] if st_names else []  # fmt: skip
    if samp:
        fact_list.append(Fact("n_samples", len(samp), item=system, method="sampled compositions drawn",
                              text=f"{len(samp)} sampled compositions in {system}"))  # fmt: skip
    if best_i is not None:
        frac_b = ", ".join(f"{corner_names[k]} {samp[best_i][k]:.3f}" for k in range(3))
        fact_list.append(Fact("composition", frac_b, item="best sample", method="normalised mole fractions"))
        if samp_v:
            fact_list.append(Fact("best_sample_value", samp_v[best_i], s_unit, item=chem(s_name, "plain"),
                                  method=f"best={best!r} of the sampled values"))  # fmt: skip
    if meta_names:
        fact_list.append(Fact("metastable_phases", len(meta_names), item=system,
                              text=f"{len(meta_names)} metastable: {', '.join(meta_names)}"))  # fmt: skip
    joins: list[str] = []
    if highlight_point is not None:
        h = names.index(highlight_point)
        frac = ", ".join(f"{corner_names[k]} {comps[h][k]:.3f}" for k in range(3))
        fact_list.append(Fact("composition", frac, item=highlight_point, method="normalised mole fractions"))
        px, py = xy[h]
        st_idx = [i for i in range(len(points)) if stable[i] and i != h]
        for a_i, i in enumerate(st_idx):
            for j in st_idx[a_i + 1 :]:
                (x0, y0), (x1, y1) = xy[i], xy[j]
                seg = math.hypot(x1 - x0, y1 - y0)
                if seg < 1e-9:
                    continue
                dist = abs((x1 - x0) * (y0 - py) - (x0 - px) * (y1 - y0)) / seg
                t = ((px - x0) * (x1 - x0) + (py - y0) * (y1 - y0)) / seg**2
                if dist < 2e-3 and 0.0 < t < 1.0:
                    joins.append(f"{names[i]}–{names[j]}")
        if joins:
            fact_list.append(Fact("on_join", ", ".join(joins), item=highlight_point,
                                  method="collinear with two other stable phases",
                                  text=f"{highlight_point} lies on the {' and '.join(joins)} join{'s' if len(joins) > 1 else ''}"))  # fmt: skip

    def _draw(ax: Axes, m: MatterCtx) -> None:
        ax.set_facecolor(m.theme.background)
        ax.set_axis_off()
        accent, warm, ink = m.accent(0), m.accent(1), m.theme.ink
        m.refit(ax)
        # Equal aspect by the limits, not set_aspect: the plot box stays the cell, so text
        # placed now stays where it was measured. Margins hold the corner and edge labels.
        w_mm, h_mm = m.axes_mm(ax)
        margin = 2.2 * m.annot_pt * PT_TO_MM  # mm kept free around the triangle
        lab_w = max((m.text_mm(m.chem(n), m.annot_pt) for n in names if n), default=0.0)
        side_mm = min(_tri_side_mm(w_mm, margin, lab_w), (h_mm - 2 * margin) / _H_TRI)
        side_mm = max(side_mm, 0.5 * min(w_mm, h_mm))
        per = 1.0 / side_mm  # data units per mm
        cx, cy = 0.5, _H_TRI / 2
        ax.set_xlim(cx - per * w_mm / 2, cx + per * w_mm / 2)
        ax.set_ylim(cy - per * h_mm / 2, cy + per * h_mm / 2)

        # The composition grid is drawn like axis gridlines: one collection, under the data.
        grid = [
            [p1, p2]
            for t in (0.2, 0.4, 0.6, 0.8)
            for p1, p2 in ((_bary_to_xy(t, 1 - t, 0), _bary_to_xy(t, 0, 1 - t)),
                           (_bary_to_xy(1 - t, t, 0), _bary_to_xy(0, t, 1 - t)),
                           (_bary_to_xy(1 - t, 0, t), _bary_to_xy(0, 1 - t, t)))
        ]  # fmt: skip
        ax.add_collection(LineCollection(grid, colors=m.theme.grid, linewidths=m.lw(0.45), zorder=1))
        if region:
            poly = [_bary_to_xy(*v) for v in region]
            ax.add_patch(Polygon(poly, closed=True, facecolor=accent, edgecolor=accent, alpha=0.18,
                                 linewidth=m.lw(0.8), zorder=2))  # fmt: skip
        tri_x, tri_y = [0.0, 1.0, 0.5, 0.0], [0.0, 0.0, _H_TRI, 0.0]
        ax.plot(tri_x, tri_y, color=ink, lw=m.lw(1.1), zorder=3.5)
        for i, j in ties:
            ax.plot([xy[i][0], xy[j][0]], [xy[i][1], xy[j][1]], color=m.theme.axis, lw=m.lw(0.8), zorder=3)

        place = _Placer(ax, m, m.annot_pt)
        place.add_line(tri_x, tri_y, 0.3)
        for i, j in ties:
            place.add_line([xy[i][0], xy[j][0]], [xy[i][1], xy[j][1]], 0.25)
        r = m.ms(6.0) * PT_TO_MM / 2
        place.add_points([p[0] for p in xy], [p[1] for p in xy], r)
        # Corner names sit outside their vertices, in bold at label size.
        for (cx, cy), name, prefs in (((0.0, 0.0), corner_names[0], ("below_left", "left", "below")),
                                      ((1.0, 0.0), corner_names[1], ("below_right", "right", "below")),
                                      ((0.5, _H_TRI), corner_names[2], ("above", "above_right", "above_left"))):  # fmt: skip
            spot = place.place(_Label(cx, cy, m.chem(name), ink, "bold", prefs, r + 0.8, leaders=False))
            if spot is not None:
                _draw_spot(ax, m, spot, m.annot_pt)
        for (a, b, c), (px, py), name, st in zip(comps, xy, names, stable, strict=True):
            hi = name == highlight_point
            if st:
                ax.plot([px], [py], "o", ms=m.ms(7.0 if hi else 6.0), color=accent if hi else ink,
                        mec=m.theme.background, mew=m.lw(0.8), zorder=6)  # fmt: skip
            else:
                ax.plot([px], [py], "o", ms=m.ms(5.5), mfc=m.theme.background, mec=warm, mew=m.lw(1.2), zorder=5)
        if samp:
            sxy = np.array([_bary_to_xy(*c) for c in samp])
            if samp_v:
                cmap = seq_cmap(m, "mintmatter_ternary_samples")
                vlo, vhi = min(samp_v), max(samp_v)
                sc = ax.scatter(sxy[:, 0], sxy[:, 1], c=samp_v, cmap=cmap, vmin=vlo, vmax=vhi if vhi > vlo else vlo + 1,
                                s=m.area(14.0), edgecolors="none", zorder=4)  # fmt: skip
                cax = ax.inset_axes([0.70, 0.93, 0.27, 0.035])
                cb = ax.figure.colorbar(sc, cax=cax, orientation="horizontal")
                cb.set_ticks([vlo, vhi] if vhi > vlo else [vlo])
                cb.ax.tick_params(labelsize=m.tick_pt, colors=m.theme.ink, length=m.lw(2.0),
                                  width=max(m.theme.axis_lw, m.min_lw))  # fmt: skip
                cb.outline.set_linewidth(max(m.theme.axis_lw, m.min_lw))
                cb.dividers.set_linewidth(max(m.theme.axis_lw, m.min_lw))
                cb.set_ticklabels([f"{t:.3g}".replace("-", "\N{MINUS SIGN}") for t in cb.get_ticks()])
                cb.outline.set_edgecolor(m.theme.axis)
                if sample_label:
                    cax.set_title(m.chem(sample_label), fontsize=m.tick_pt, color=m.theme.ink, pad=2)
            else:
                ax.scatter(sxy[:, 0], sxy[:, 1], s=m.area(12.0), color=m.theme.muted, edgecolors="none", zorder=4)
            place.add_points(sxy[:, 0], sxy[:, 1], math.sqrt(m.area(14.0)) / 2 * PT_TO_MM)
            if best_i is not None:
                bx, by = sxy[best_i]
                ax.plot([bx], [by], "o", ms=m.ms(9.0), mfc="none", mec=m.theme.ink, mew=m.lw(1.2), zorder=6)
                spot = place.place(_Label(float(bx), float(by), "best", ink, "bold", _WIDE_DIRS, r + 0.9),
                                   tiers=_FAR_TIERS)  # fmt: skip
                if spot is not None:
                    _draw_spot(ax, m, spot, m.annot_pt)
        order = sorted(range(len(names)), key=lambda k: (names[k] != highlight_point, not stable[k]))
        for k in order:
            a, b, c = comps[k]
            if not names[k]:
                continue  # an unlabelled point
            if max(a, b, c) >= 0.999:
                continue  # a corner, already named
            if c < 0.02:
                prefs: tuple[str, ...] = ("below", "below_right", "below_left")
            elif b < 0.02:
                prefs = ("left", "above_left", "below_left")
            elif a < 0.02:
                prefs = ("right", "above_right", "below_right")
            else:
                prefs = _WIDE_DIRS
            hi = names[k] == highlight_point
            col = m.ctx.text_color(accent) if hi else (ink if stable[k] else m.ctx.text_color(warm))
            spot = place.place(_Label(*xy[k], m.chem(names[k]), col, "bold" if hi else "normal", prefs, r + 0.7),
                               tiers=_FAR_TIERS)  # fmt: skip
            if spot is not None:
                _draw_spot(ax, m, spot, m.annot_pt, shrink_pt=m.ms(6.0) / 2 + 1)

    parts = []
    if any(stable):
        parts.append("filled: stable")
    if not all(stable):
        parts.append("open: metastable")
    if ties:
        parts.append("lines: tie-lines")
    if samp:
        parts.append("small dots: sampled compositions" + (f", coloured by {_lower_first(chem(sample_label, 'unicode'))} (key)"
                                                           if samp_v and sample_label else ", coloured by value (key)"
                                                           if samp_v else ""))  # fmt: skip
        if best_i is not None:
            parts.append("ringed: best sample")
    parts.append("grid: 20% steps")
    if region:
        parts.append(f"shaded: {highlight_label}" if highlight_label else "shaded: highlighted region")
    note = "; ".join(parts)

    def _height(w: float, sizes: Any, text_mm: Callable[..., float]) -> float:
        """No taller than the triangle the cell's width allows (screen mm): a width-limited
        triangle in a tall cell left an empty band above and below it."""
        sc, pt = float(sizes.scale), float(sizes.small)
        margin = 2.2 * pt * PT_TO_MM
        lab_w = max((text_mm(chem(n, "mathtext"), pt) for n in names if n), default=0.0)
        side = _tri_side_mm(w * sc, margin, lab_w)
        return min(height, max(_H_TRI * side + 2 * margin, 0.5 * w * sc) / sc)
    data = {
        "compositions": np.asarray(comps),
        "labels": names,
        "stable": stable,
        "corners": corner_names,
        "tie_lines": ties,
        "highlight_region": np.asarray(region) if region else None,
        "highlight_point": highlight_point,
        "joins": joins,
        "samples": np.asarray(samp) if samp else None,
        "sample_values": np.asarray(samp_v) if samp_v else None,
        "best_sample": best_i,
    }
    return matter_panel(
        "ternary",
        _draw,
        title=title or f"{system} ternary phase diagram",
        label="Mole fraction",
        height_mm=_height,
        describe=f"Gibbs ternary phase diagram for {system}",
        facts=fact_list,
        measure_note=note,
        data=data,
    )


# --------------------------------------------------------------------------- #
# Gas sorption isotherm
# --------------------------------------------------------------------------- #

# N2 at 77 K: cross-section 0.162 nm², molar volume 22414 cm³ (STP)/mol, liquid density factor
# 0.001547 cm³ liquid per cm³ STP (Gurvich rule; Rouquerol et al., Adsorption by Powders and
# Porous Solids, 2nd ed., 2014).
_N_A = 6.02214076e23
_N2_SIGMA_M2 = 0.162e-18
_STP_CM3_PER_MOL = 22414.0
_N2_LIQ_PER_STP = 0.001547
_SUPPLIED_TOL = 0.10

_UNICODE_DIGITS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")


def _bet(p: np.ndarray, q: np.ndarray, rng: tuple[float, float] | None) -> dict[str, float] | None:
    """BET monolayer capacity and C, with the pressure range chosen by Rouquerol's criteria
    (ISO 9277): q·(1 − p) increasing over the range, C > 0, and the monolayer pressure
    1/(√C + 1) inside it. The widest consecutive run of at least three points that passes
    wins (ties: best linear fit). ``rng`` limits the search. None when no run passes."""
    order = np.argsort(p)
    p, q = p[order], q[order]
    p_cap = float(p[int(np.argmax(q * (1.0 - p)))])
    lo, hi = rng if rng is not None else (0.0, 0.35)
    idx = np.flatnonzero((p > 0) & (p >= lo) & (p <= min(hi, p_cap)) & (q > 0) & (p < 1))
    best: tuple[int, float, dict[str, float]] | None = None
    for a in range(len(idx)):
        for b in range(a + 2, len(idx)):
            ps, qs = p[idx[a : b + 1]], q[idx[a : b + 1]]
            yv = ps / (qs * (1.0 - ps))
            slope, icpt = np.polyfit(ps, yv, 1)
            if icpt <= 0 or slope <= 0:
                continue
            c = 1.0 + slope / icpt
            p_m = 1.0 / (math.sqrt(c) + 1.0)
            if not (ps[0] <= p_m <= ps[-1]):
                continue
            r2 = float(np.corrcoef(ps, yv)[0, 1] ** 2)
            key = (len(ps), r2)
            if best is None or key > best[:2]:
                best = (len(ps), r2, {"q_m": float(1.0 / (slope + icpt)), "c": float(c), "p_lo": float(ps[0]),
                                      "p_hi": float(ps[-1]), "n": len(ps), "r2": r2})  # fmt: skip
    return best[2] if best else None


def _supplied_numbers(text: str) -> dict[str, float]:
    """``S_BET = 3,520`` / ``V_pore = 1.41`` values typed into a BET summary."""
    flat = text.translate(_UNICODE_DIGITS)
    out: dict[str, float] = {}
    for key, pat in (("bet_area", r"S\s*_?\s*\{?\s*BET\s*\}?\s*[=≈:]\s*([0-9][0-9,]*(?:\.[0-9]+)?)"),
                     ("pore_volume", r"V\s*_?\s*\{?\s*(?:pore|p|tot|total)\s*\}?\s*[=≈:]\s*([0-9][0-9,]*(?:\.[0-9]+)?)")):  # fmt: skip
        mt = re.search(pat, flat, re.IGNORECASE)
        if mt:
            out[key] = float(mt.group(1).replace(",", ""))
    return out


def _example_isotherm() -> dict[str, Any]:
    """Synthetic type-I N₂ isotherm shaped like MOF-5, with an activated-carbon comparison."""
    p = np.array([0.002, 0.006, 0.015, 0.03, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35, 0.48, 0.62, 0.76, 0.88, 0.96, 0.99])
    q = 920.0 * (1.0 - np.exp(-p / 0.018)) + 52.0 * p + 18.0 * p**6
    q_des = q + 8.0 * np.exp(-(((p - 0.45) / 0.22) ** 2))
    q_ac = 310.0 * (1.0 - np.exp(-p / 0.045)) + 45.0 * p
    return {
        "p_rel": p.tolist(),
        "uptake_ads": np.round(q, 2).tolist(),
        "uptake_des": np.round(q_des, 2).tolist(),
        "comparison": ("Activated carbon", p.tolist(), np.round(q_ac, 2).tolist()),
        "gas": "N₂ (77 K)",
        "series_label": "MOF-5",
        "title": "MOF-5 takes up three times the N2 of activated carbon",
    }


@matter_kind("isotherm", positional=("p_rel", "uptake_ads"), example=_example_isotherm)
def isotherm(
    p_rel: Sequence[float],
    uptake_ads: Sequence[float],
    *,
    uptake_des: Sequence[float] | None = None,
    comparison: tuple[str, Sequence[float], Sequence[float]] | None = None,
    gas: str = "N₂ (77 K)",
    series_label: str = "MOF-5",
    unit: str = "cm³ (STP) g⁻¹",
    bet_summary: str | None = None,
    title: str | None = None,
    height_mm: float = 64.0,
    p_rel_des: Sequence[float] | None = None,
    report_p_rel: float = 0.95,
    temperature_k: float | None = None,
    bet_range: tuple[float, float] | None = None,
) -> Any:
    """Gas sorption isotherm: uptake against relative pressure P/P₀.

    Uptake at ``report_p_rel`` is interpolated for every series; with ``uptake_des`` (on
    ``p_rel``, or on its own ``p_rel_des``) the hysteresis between the branches is measured.
    The adsorbate and temperature come from ``gas`` ("N₂ (77 K)") or ``temperature_k``.
    For N₂ at 77 K in cm³ (STP) g⁻¹, the BET area (range chosen by the Rouquerol criteria, within ``bet_range`` if given) and
    total pore volume (Gurvich, at ``report_p_rel``) are computed; numbers typed into
    ``bet_summary`` ("S_BET = 3,520 m² g⁻¹") are kept as supplied facts and checked.
    """
    px = as_1d(p_rel, "p_rel", min_len=3)
    qa = as_1d(uptake_ads, "uptake_ads", min_len=3)
    same_length(p_rel=px, uptake_ads=qa)
    if (px < 0).any() or (px > 1.0 + 1e-6).any():
        fail(f"p_rel spans {px.min():g} to {px.max():g}; relative pressure lies in 0 to 1.",
             "Pass P/P0 (divide by the saturation pressure).")  # fmt: skip
    if (qa < 0).any():
        fail("uptake_ads has negative values.", "Pass the amount adsorbed (≥ 0).")
    qd = pd = None
    if uptake_des is not None:
        qd = as_1d(uptake_des, "uptake_des", min_len=3)
        pd = as_1d(p_rel_des, "p_rel_des", min_len=3) if p_rel_des is not None else px
        same_length(p_rel_des=pd, uptake_des=qd)
    elif p_rel_des is not None:
        fail("p_rel_des= needs uptake_des=.", "Pass the desorption uptakes with their pressures, or drop p_rel_des=.")
    comp = None
    if comparison is not None:
        if isinstance(comparison, (str, bytes)) or not isinstance(comparison, Sequence) or len(comparison) != 3:
            fail("comparison must be (label, p_rel, uptake).", "Pass comparison=('Activated carbon', p, q).")
        c_lbl = _text_arg(comparison[0], "comparison label")
        cx = as_1d(comparison[1], "comparison p_rel", min_len=2)
        cy = as_1d(comparison[2], "comparison uptake", min_len=2)
        same_length(comparison_p_rel=cx, comparison_uptake=cy)
        comp = (c_lbl, cx, cy)
    gas = _text_arg(gas, "gas")
    series_label = _text_arg(series_label, "series_label")
    unit = _text_arg(unit, "unit")
    if bet_summary is not None:
        _text_arg(bet_summary, "bet_summary")
    if title is not None:
        _text_arg(title, "title")
    height = as_float(height_mm, "height_mm", positive=True)
    p_rep = as_float(report_p_rel, "report_p_rel", minimum=0.0, maximum=1.0)
    b_rng = as_range(bet_range, "bet_range") if bet_range is not None else None

    gas_plain = chem(gas, "plain")
    t_match = re.search(r"(\d+(?:\.\d+)?)\s*K\b", gas_plain)
    temp = as_float(temperature_k, "temperature_k", positive=True) if temperature_k is not None else (
        float(t_match.group(1)) if t_match else None)  # fmt: skip
    if temp is None:
        fail(f"the isotherm temperature is not stated (gas={gas!r}).",
             "State it in gas= ('N₂ (77 K)') or pass temperature_k=.")  # fmt: skip
    adsorbate = re.sub(r"\s*\(.*?\)\s*", " ", gas_plain).strip() or gas_plain
    is_n2_77 = adsorbate.replace(" ", "") in {"N2", "N₂", "nitrogen", "Nitrogen"} and abs(temp - 77.0) < 1.5
    unit_plain = chem(unit, "plain").replace(" ", "").lower()
    is_stp = "cm³" in unit_plain and "stp" in unit_plain and ("g⁻¹" in unit_plain or "/g" in unit_plain)

    def _at(p: np.ndarray, q: np.ndarray, at: float) -> tuple[float, float]:
        o = np.argsort(p)
        at_c = float(np.clip(at, p[o][0], p[o][-1]))
        return float(np.interp(at_c, p[o], q[o])), at_c

    unit_short = chem(unit, "plain")
    fact_list: list[Fact] = [
        Fact("adsorbate", chem(adsorbate, "plain")),
        Fact("temperature", temp, "K"),
    ]
    q_rep, p_used = _at(px, qa, p_rep)
    fact_list.append(Fact("uptake", round(q_rep, 1), unit_short, item=series_label,
                          method=f"adsorption branch at P/P0 = {p_used:.2f}"))  # fmt: skip
    comp_rep = None
    if comp is not None:
        comp_rep, cp_used = _at(comp[1], comp[2], p_rep)
        fact_list.append(Fact("uptake", round(comp_rep, 1), unit_short, item=comp[0],
                              method=f"at P/P0 = {cp_used:.2f}"))  # fmt: skip
        if comp_rep > 0:
            fact_list.append(Fact("uptake_ratio", round(q_rep / comp_rep, 2), item=f"{series_label} / {comp[0]}",
                                  method=f"uptake at P/P0 = {p_used:.2f}",
                                  text=f"{series_label} takes up {q_rep / comp_rep:.1f}× the {comp[0]} uptake at P/P0 = {p_used:.2f}"))  # fmt: skip
    hyst: dict[str, Any] = {}
    if qd is not None and pd is not None:
        lo, hi = max(px.min(), pd.min()), min(px.max(), pd.max())
        grid = np.linspace(lo, hi, 400)
        gap = np.interp(grid, *_sorted(pd, qd)) - np.interp(grid, *_sorted(px, qa))
        q_max = float(np.max(qa))
        k = int(np.argmax(np.abs(gap)))
        open_ = np.abs(gap) > 0.01 * q_max
        hyst = {"max_gap": float(gap[k]), "at_p_rel": float(grid[k]), "open": bool(open_.any())}
        if open_.any():
            hyst["from"], hyst["to"] = float(grid[open_].min()), float(grid[open_].max())
            fact_list.append(Fact("hysteresis", round(abs(float(gap[k])), 1), unit_short, item=series_label,
                                  method=f"largest desorption − adsorption gap, at P/P0 = {grid[k]:.2f}; "
                                  f"loop open from {hyst['from']:.2f} to {hyst['to']:.2f}"))  # fmt: skip
        else:
            fact_list.append(Fact("hysteresis", "none", item=series_label,
                                  text=f"No hysteresis for {series_label}: the branches agree within 1% of the maximum uptake"))  # fmt: skip
    issues: list[dict[str, Any]] = []
    computed: dict[str, Fact] = {}
    bet = _bet(px, qa, b_rng) if (is_n2_77 and is_stp) else None
    if bet is not None:
        area = bet["q_m"] / _STP_CM3_PER_MOL * _N_A * _N2_SIGMA_M2
        computed["bet_area"] = Fact("bet_area", round(area, -1 if area > 100 else 0), "m² g⁻¹", item=series_label,
                                    method=f"BET fit over P/P0 {bet['p_lo']:.2f} to {bet['p_hi']:.2f}, C = {bet['c']:.0f}, σ(N2) = 0.162 nm²")  # fmt: skip
    if is_n2_77 and is_stp and px.max() >= p_rep - 0.02:
        computed["pore_volume"] = Fact("pore_volume", round(q_rep * _N2_LIQ_PER_STP, 3), "cm³ g⁻¹", item=series_label,
                                       method=f"Gurvich rule at P/P0 = {p_used:.2f}")  # fmt: skip
    fact_list.extend(computed.values())
    for key, val in _supplied_numbers(bet_summary or "").items():
        twin = computed.get(key)
        if twin is None:
            fact_list.append(Fact(key, val, {"bet_area": "m² g⁻¹", "pore_volume": "cm³ g⁻¹"}[key], item=series_label,
                                  method="supplied by the caller", provenance="supplied"))  # fmt: skip
            continue
        supplied, issue = check_supplied(twin, val, rel_tol=_SUPPLIED_TOL)
        fact_list.append(supplied)
        if issue is not None:
            issues.append(issue)
    # Lines of the summary that restate a computed number are replaced by the computed one.
    shown_lines: list[str] = []
    for line in (bet_summary or "").split("\n"):
        keys = _supplied_numbers(line)
        if keys and all(k in computed for k in keys):
            continue
        if line.strip():
            shown_lines.append(line.strip())
    if "bet_area" in computed:
        shown_lines.append(f"S_BET = {computed['bet_area'].value:,.0f} m^2 g^-1")
    if "pore_volume" in computed and _supplied_numbers(bet_summary or "").get("pore_volume") is not None:
        shown_lines.append(f"V_pore = {computed['pore_volume'].value:.2f} cm^3 g^-1")

    def _draw(ax: Axes, m: MatterCtx) -> None:
        clean_axes(ax, m, grid_x=False, grid_y=True)
        narrow = m.width_em < _NARROW_EM
        col, ctx_col = m.accent(0), m.theme.context_line
        tops = [float(np.max(qa))] + ([float(np.max(qd))] if qd is not None else []) + ([float(np.max(comp[2]))] if comp else [])
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(0.0, max(tops) * 1.12)
        ax.set_xticks([0.0, 0.5, 1.0] if narrow else [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_xlabel(m.chem("P/P_0"), fontsize=m.label_pt)
        ax.set_ylabel(m.chem(f"Uptake ({unit})"), fontsize=m.label_pt)
        m.refit(ax)
        place = _Placer(ax, m, m.annot_pt)
        if comp is not None:
            ax.plot(comp[1], comp[2], color=ctx_col, lw=m.lw(1.1), ls="--", zorder=2)
            ax.plot(comp[1], comp[2], "o", ms=m.ms(4.0), mfc=m.theme.background, mec=m.theme.muted, mew=m.lw(0.8), zorder=3)
            place.add_line(comp[1], comp[2], 0.5)
        ax.plot(px, qa, color=col, lw=m.lw(1.5), zorder=4)
        ax.plot(px, qa, "o", ms=m.ms(4.6), color=col, mec=m.theme.background, mew=m.lw(0.6), zorder=6)
        place.add_line(px, qa, 0.8)
        if qd is not None and pd is not None:
            ax.plot(pd, qd, color=col, lw=m.lw(0.9), ls=":", zorder=3)
            ax.plot(pd, qd, "o", ms=m.ms(4.2), mfc=m.theme.background, mec=col, mew=m.lw(0.9), zorder=5)
            place.add_line(pd, qd, 0.8)
        o = np.argsort(px)
        x_end = float(px[o][-1])
        lab = _Label(x_end, float(qa[o][-1]), m.chem(series_label), m.ctx.text_color(col), "bold",
                     ("above_left", "above", "below_left"), 1.0)  # fmt: skip
        spot = place.place(lab)
        if spot is not None:
            _draw_spot(ax, m, spot, m.annot_pt)
        if comp is not None:
            co = np.argsort(comp[1])
            lab = _Label(float(comp[1][co][-1]), float(comp[2][co][-1]), m.chem(comp[0]), m.ctx.text_color(m.theme.muted),
                         "normal", ("below_left", "above_left", "below"), 1.0)  # fmt: skip
            spot = place.place(lab)
            if spot is not None:
                _draw_spot(ax, m, spot, m.annot_pt)
        if shown_lines and not narrow:
            text = "\n".join(m.chem(s) for s in shown_lines)
            w, h = place.size(text)
            fx0, fy0, fx1, fy1 = place.frame
            for bx, by in ((fx1 - 1.0 - w, fy0 + 1.0), (fx1 - 1.0 - w, (fy0 + fy1) / 2 - h / 2), (fx0 + 1.0 + 0.3 * (fx1 - fx0), fy0 + 1.0)):
                box = (bx, by, bx + w, by + h)
                if not place._hits(box) and not place._overlaps(box):
                    place.add_box_mm(box)
                    k = 1.0 / place.k
                    xd, yd = ax.transData.inverted().transform((bx * k, by * k))
                    ax.text(xd, yd, text, ha="left", va="bottom", fontsize=m.annot_pt, color=m.theme.ink,
                            linespacing=1.25, zorder=7)  # fmt: skip
                    break

    keys = "filled circles: adsorption" + ("; open circles: desorption" if qd is not None else "")
    note = f"{gas}; {keys}"
    data = {
        "p_rel": px,
        "uptake_ads": qa,
        "uptake_des": qd,
        "p_rel_des": pd,
        "comparison": comp,
        "adsorbate": adsorbate,
        "temperature_k": temp,
        "unit": unit,
        "report_p_rel": p_used,
        "uptake_at_report": q_rep,
        "hysteresis": hyst or None,
        "bet": bet,
        "bet_area": computed["bet_area"].value if "bet_area" in computed else None,
        "pore_volume": computed["pore_volume"].value if "pore_volume" in computed else None,
    }
    return matter_panel(
        "isotherm",
        _draw,
        title=title or f"{gas} adsorption–desorption isotherm",
        label=f"{adsorbate} uptake (STP)" if "STP" in unit else f"{adsorbate} uptake",
        unit=re.sub(r"\s*\(STP\)\s*", " ", unit).strip(),
        height_mm=height,
        describe=f"{gas_plain} sorption isotherm of {chem(series_label, 'plain')}",
        facts=fact_list,
        measure_note=note,
        data=data,
        issues=issues,
    )


def _sorted(p: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    o = np.argsort(p)
    return p[o], q[o]
