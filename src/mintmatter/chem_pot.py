"""2D chemical potential stability diagram: ``matter.chem_pot``."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import Polygon
from matplotlib.path import Path as MplPath
from matplotlib.ticker import MaxNLocator
from mintfig._explain.core import PT_TO_MM

from ._core import (
    CLAIM_ALIASES,
    QUANTITY_LABELS,
    Fact,
    MatterCtx,
    as_float,
    as_range,
    fail,
    matter_kind,
    matter_panel,
)
from ._style import (
    NARROW_EM,
    Label,
    LabelPlacer,
    advise_dropped,
    clean_axes,
    draw_label,
    text_arg,
)
from ._text import chem

__all__ = ["chem_pot"]

QUANTITY_LABELS.update(
    {
        "n_phases": "Stability domains",
        "stability_area": "Stability area",
        "mu_a_min": "Minimum Δμ (x-axis)",
        "mu_a_max": "Maximum Δμ (x-axis)",
        "mu_b_min": "Minimum Δμ (y-axis)",
        "mu_b_max": "Maximum Δμ (y-axis)",
    }
)
CLAIM_ALIASES.update(
    {
        "n_phases": ("phases", "domains", "stability domains", "regions"),
        "stability_area": ("area", "stability area", "stability region", "domain area"),
        "mu_a_min": ("minimum chemical potential", "lower chemical potential", "min μ"),
        "mu_a_max": ("maximum chemical potential", "upper chemical potential", "max μ"),
        "mu_b_min": ("minimum chemical potential", "lower chemical potential", "min μ"),
        "mu_b_max": ("maximum chemical potential", "upper chemical potential", "max μ"),
    }
)


def _fmt_num(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}g}".replace("-", "\N{MINUS SIGN}")


def _poly_area(verts: np.ndarray) -> float:
    """Unsigned area of a simple 2D polygon via the shoelace formula."""
    x = verts[:, 0]
    y = verts[:, 1]
    return 0.5 * abs(float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))


def _validate_polygon(value: Any, name: str) -> np.ndarray:
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Sequence):
        fail(
            f"{name} must be a sequence of (mu_a, mu_b) vertices.",
            f"Pass {name}=[(x1, y1), (x2, y2), (x3, y3), ...] with at least 3 vertices.",
        )
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        fail(
            f"{name} contains non-numeric or ragged vertices.",
            "Pass each vertex as a pair of finite numbers (mu_a, mu_b).",
        )
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 3:
        fail(
            f"{name} must hold at least three (mu_a, mu_b) vertices, got shape {tuple(arr.shape)}.",
            "Pass three or more (mu_a, mu_b) pairs tracing the phase boundary.",
        )
    if not np.isfinite(arr).all():
        fail(f"{name} contains non-finite vertices.", "Pass finite (mu_a, mu_b) coordinates.")
    if _poly_area(arr) < 1e-12:
        fail(f"{name} encloses zero area.", "Check the polygon vertices: they must enclose a non-degenerate region.")
    return arr


def _format_axis_label(raw: str | None, fallback_el: str, unit: str) -> tuple[str, str, str]:
    """Return (axis_markup_with_unit, bare_markup, plain_symbol) for a chemical potential axis."""
    if raw is None:
        sym = fallback_el
        bare = f"Δμ_{{{sym}}}"
        markup = f"{bare} ({unit})" if unit else bare
        return markup, bare, f"Δμ({sym})"
    txt = text_arg(raw, "axis label").strip()
    if "μ" in txt or "mu" in txt.lower() or "(" in txt:
        bare = txt.split("(")[0].strip() or txt
        markup = txt if ("(" in txt or not unit) else f"{txt} ({unit})"
        return markup, bare, chem(bare, "plain")
    bare = f"Δμ_{{{txt}}}"
    markup = f"{bare} ({unit})" if unit else bare
    return markup, bare, f"Δμ({chem(txt, 'plain')})"


def _domain_colour(m: MatterCtx, index: int) -> str:
    cols = list(m.theme.series_colors or ()) + list(m.theme.accent_colors or ())
    if not cols:
        return m.accent(index)
    return cols[index % len(cols)]


def _segments_from_polys(polylines: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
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


def _box_clearances(centers: np.ndarray, half_w: float, half_h: float, polylines: Sequence[np.ndarray]) -> np.ndarray:
    """Minimum normalised L-infinity clearance from each center to all polyline segments."""
    pts = np.asarray(centers, dtype=float)
    if len(pts) == 0:
        return np.empty(0, dtype=float)
    seg_a, seg_b = _segments_from_polys(polylines)
    if len(seg_a) == 0:
        return np.full(len(pts), math.inf, dtype=float)
    inv_w, inv_h = 1.0 / max(half_w, 1e-9), 1.0 / max(half_h, 1e-9)
    ax_ = (seg_a[None, :, 0] - pts[:, None, 0]) * inv_w
    ay_ = (seg_a[None, :, 1] - pts[:, None, 1]) * inv_h
    bx_ = (seg_b[None, :, 0] - pts[:, None, 0]) * inv_w
    by_ = (seg_b[None, :, 1] - pts[:, None, 1]) * inv_h
    dx, dy = bx_ - ax_, by_ - ay_
    best = np.minimum(np.maximum(np.abs(ax_), np.abs(ay_)), np.maximum(np.abs(bx_), np.abs(by_)))
    for num, den in ((-ax_, dx), (-ay_, dy), (ay_ - ax_, dx - dy), (-(ax_ + ay_), dx + dy)):
        s = np.zeros_like(ax_)
        np.divide(num, den, out=s, where=den != 0.0)
        np.clip(s, 0.0, 1.0, out=s)
        val = np.maximum(np.abs(ax_ + s * dx), np.abs(ay_ + s * dy))
        np.minimum(best, val, out=best)
    return best.min(axis=1)


def _frame_mm(ax: Axes) -> np.ndarray:
    bb = ax.get_window_extent()
    k = 25.4 / float(ax.figure.dpi)
    return np.array([[bb.x0, bb.y0], [bb.x1, bb.y0], [bb.x1, bb.y1], [bb.x0, bb.y1], [bb.x0, bb.y0]]) * k


# Synthetic Li-Co-O 2D chemical potential stability diagram (Delta mu_Li vs Delta mu_O in eV),
# constructed from clean illustrative formation enthalpies so all six domains tile
# [-4.5, 0.0] x [-4.0, 0.0] exactly (total area = 18.0 eV^2) with stoichiometric slopes.
_SYN_CHEM_POT: dict[str, list[list[float]]] = {
    "Co": [[-4.5, -4.0], [-1.0, -4.0], [-1.7, -2.6], [-2.1, -2.4], [-4.5, -2.4]],
    "CoO": [[-4.5, -2.4], [-2.1, -2.4], [-3.3, -1.2], [-4.5, -1.2]],
    "Co3O4": [[-4.5, -1.2], [-3.3, -1.2], [-4.1, 0.0], [-4.5, 0.0]],
    "LiCoO2": [[-4.1, 0.0], [-3.3, -1.2], [-2.1, -2.4], [-1.7, -2.6], [-2.6, -0.8], [-3.4, 0.0]],
    "Li2O": [[-1.0, -4.0], [0.0, -4.0], [0.0, -0.8], [-2.6, -0.8], [-1.7, -2.6]],
    "Li2O2": [[-3.4, 0.0], [-2.6, -0.8], [0.0, -0.8], [0.0, 0.0]],
}


def _example_chem_pot() -> dict[str, Any]:
    """Synthetic Li–Co–O chemical potential stability diagram (eV) highlighting LiCoO2."""
    return {
        "domains": {k: [list(pt) for pt in v] for k, v in _SYN_CHEM_POT.items()},
        "xlabel": "Li",
        "ylabel": "O",
        "highlight": "LiCoO2",
        "limits": ((-4.5, 0.0), (-4.0, 0.0)),
        "unit": "eV",
        "title": "Synthetic Li–Co–O: LiCoO2 stability window",
    }


@matter_kind("chem_pot", positional=("domains",), example=_example_chem_pot)
def chem_pot(
    domains: Mapping[str, Sequence[tuple[float, float]]],
    *,
    xlabel: str | None = None,
    ylabel: str | None = None,
    highlight: str | None = None,
    limits: tuple[tuple[float, float], tuple[float, float]] | None = None,
    unit: str = "eV",
    title: str | None = None,
    height_mm: float = 68.0,
) -> Any:
    """2D chemical potential stability diagram (``Δμ_A`` vs ``Δμ_B``).

    ``domains`` maps each phase label (e.g. ``"LiCoO2"``, ``"Co3O4"``) to its stability
    polygon vertices ``[(mu_a, mu_b), ...]`` in ``unit`` (default ``"eV"``). ``highlight``
    accentuates a target phase and reports its stability area and ``Δμ`` bounds in the
    computed facts. ``xlabel`` and ``ylabel`` may be element names (``"Li"``, ``"O"``) or
    full axis labels; ``limits`` sets ``((x_lo, x_hi), (y_lo, y_hi))``.
    """
    if not isinstance(domains, Mapping) or not domains:
        fail(
            "domains must be a non-empty mapping of phase labels to (mu_a, mu_b) vertex lists.",
            "Pass domains={'LiCoO2': [(-4.1, 0.0), (-3.3, -1.2), (-2.6, -0.8)], ...}.",
        )
    polys: dict[str, np.ndarray] = {}
    for key, raw in domains.items():
        if not isinstance(key, str) or not key.strip():
            fail(f"domains key {key!r} is not a phase name.", "Use non-empty strings such as 'LiCoO2' or 'CoO'.")
        polys[key] = _validate_polygon(raw, f"domains[{key!r}]")

    unit_clean = text_arg(unit, "unit", empty_ok=True)
    x_markup, _x_bare, x_plain = _format_axis_label(xlabel, "A", unit_clean)
    y_markup, y_bare, y_plain = _format_axis_label(ylabel, "B", unit_clean)

    if highlight is not None and (not isinstance(highlight, str) or highlight not in polys):
        fail(
            f"highlight={highlight!r} is not one of the domain phase labels.",
            f"Pass one of: {', '.join(polys)}.",
        )
    if title is not None:
        text_arg(title, "title")
    height = as_float(height_mm, "height_mm", positive=True)

    all_x = np.concatenate([p[:, 0] for p in polys.values()])
    all_y = np.concatenate([p[:, 1] for p in polys.values()])
    if limits is not None:
        if isinstance(limits, (str, bytes, Mapping)) or not isinstance(limits, Sequence) or len(limits) != 2:
            fail(
                "limits must be ((x_lo, x_hi), (y_lo, y_hi)).",
                "Pass limits=((-4.5, 0.0), (-4.0, 0.0)).",
            )
        x_lo, x_hi = as_range(limits[0], "limits[0]")
        y_lo, y_hi = as_range(limits[1], "limits[1]")
    else:
        x_lo, x_hi = float(all_x.min()), float(all_x.max())
        y_lo, y_hi = float(all_y.min()), float(all_y.max())
        if x_lo == x_hi:
            x_lo, x_hi = x_lo - 0.5, x_hi + 0.5
        if y_lo == y_hi:
            y_lo, y_hi = y_lo - 0.5, y_hi + 0.5

    # ---- facts ------------------------------------------------------------------------
    area_unit = f"{unit_clean}^2" if unit_clean else ""
    u_plain = chem(unit_clean, "plain")
    u_sfx = f" {u_plain}" if u_plain else ""
    area_u_plain = chem(area_unit, "plain")
    area_sfx = f" {area_u_plain}" if area_u_plain else ""

    areas = {name: _poly_area(p) for name, p in polys.items()}
    phase_order = ([highlight] if highlight is not None else []) + [k for k in polys if k != highlight]

    fact_list: list[Fact] = [
        Fact(
            "n_phases",
            len(polys),
            method="stability polygons in the diagram",
            text=f"{len(polys)} stability domains: {', '.join(chem(k, 'plain') for k in polys)}",
        )
    ]
    for name in phase_order:
        a_val = round(areas[name], 4)
        fact_list.append(
            Fact(
                "stability_area",
                a_val,
                area_unit,
                item=name,
                method="shoelace polygon area",
                text=f"Stability area of {chem(name, 'plain')}: {_fmt_num(a_val, 4)}{area_sfx}",
            )
        )

    hi_bounds: dict[str, tuple[float, float]] | None = None
    if highlight is not None:
        hp = polys[highlight]
        ax_min, ax_max = float(hp[:, 0].min()), float(hp[:, 0].max())
        ay_min, ay_max = float(hp[:, 1].min()), float(hp[:, 1].max())
        hi_bounds = {"x": (ax_min, ax_max), "y": (ay_min, ay_max)}
        h_plain = chem(highlight, "plain")
        fact_list.extend(
            [
                Fact(
                    "mu_a_min",
                    round(ax_min, 4),
                    unit_clean,
                    item=highlight,
                    method=f"minimum {x_plain} vertex of {h_plain}",
                    text=f"{h_plain} minimum {x_plain}: {_fmt_num(ax_min, 4)}{u_sfx}",
                ),
                Fact(
                    "mu_a_max",
                    round(ax_max, 4),
                    unit_clean,
                    item=highlight,
                    method=f"maximum {x_plain} vertex of {h_plain}",
                    text=f"{h_plain} maximum {x_plain}: {_fmt_num(ax_max, 4)}{u_sfx}",
                ),
                Fact(
                    "mu_b_min",
                    round(ay_min, 4),
                    unit_clean,
                    item=highlight,
                    method=f"minimum {y_plain} vertex of {h_plain}",
                    text=f"{h_plain} minimum {y_plain}: {_fmt_num(ay_min, 4)}{u_sfx}",
                ),
                Fact(
                    "mu_b_max",
                    round(ay_max, 4),
                    unit_clean,
                    item=highlight,
                    method=f"maximum {y_plain} vertex of {h_plain}",
                    text=f"{h_plain} maximum {y_plain}: {_fmt_num(ay_max, 4)}{u_sfx}",
                ),
            ]
        )

    paths = {k: MplPath(np.vstack([p, p[:1]]), closed=True) for k, p in polys.items()}

    # ---- drawing ------------------------------------------------------------------------
    def _draw(ax: Axes, m: MatterCtx) -> None:
        clean_axes(ax, m, grid_x=False, grid_y=False)
        narrow = m.width_em < NARROW_EM
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(y_lo, y_hi)
        ax.xaxis.set_major_locator(MaxNLocator(5 if narrow else 6))
        ax.yaxis.set_major_locator(MaxNLocator(5 if narrow else 6))
        ax.set_xticks([t for t in ax.get_xticks() if x_lo - 1e-9 <= t <= x_hi + 1e-9])
        ax.set_yticks([t for t in ax.get_yticks() if y_lo - 1e-9 <= t <= y_hi + 1e-9])
        ax.set_xlabel(m.chem(x_markup), fontsize=m.label_pt)
        ax.set_ylabel(m.chem(y_markup), fontsize=m.label_pt)
        m.refit(ax)

        hi_col = m.accent(0)
        other_idx = 1
        for k, p in polys.items():
            is_hi = k == highlight
            if is_hi:
                face = hi_col
                alpha = 0.34 if m.dark else 0.24
                edge = hi_col
                lw = m.lw(1.5)
                z_fill, z_edge = 2, 4
            else:
                face = _domain_colour(m, other_idx)
                other_idx += 1
                alpha = 0.20 if m.dark else 0.13
                edge = m.theme.ink
                lw = m.lw(0.9)
                z_fill, z_edge = 1, 3
            ax.add_patch(Polygon(p, closed=True, facecolor=face, edgecolor="none", alpha=alpha, zorder=z_fill))
            ax.add_patch(Polygon(p, closed=True, facecolor="none", edgecolor=edge, linewidth=lw, zorder=z_edge))

        if x_lo < 0.0 < x_hi:
            ax.axvline(0.0, color=m.theme.muted, lw=m.lw(0.75), ls=":", zorder=2.5)
        if y_lo < 0.0 < y_hi:
            ax.axhline(0.0, color=m.theme.muted, lw=m.lw(0.75), ls=":", zorder=2.5)

        k_mm = 25.4 / float(ax.figure.dpi)
        edges_mm = [ax.transData.transform(np.vstack([p, p[:1]])) * k_mm for p in polys.values()]
        lines_mm = [*edges_mm, _frame_mm(ax)]
        place = LabelPlacer(ax, m, m.annot_pt)
        for poly_mm in lines_mm:
            xy_data = ax.transData.inverted().transform(poly_mm / k_mm)
            place.add_line(xy_data[:, 0], xy_data[:, 1], 0.3)

        taken: list[np.ndarray] = []
        # Place the highlighted phase first so it always claims its clearest interior spot.
        for k in phase_order:
            p = polys[k]
            pa = paths[k]
            is_hi = k == highlight
            gx, gy = np.meshgrid(
                np.linspace(max(float(p[:, 0].min()), x_lo), min(float(p[:, 0].max()), x_hi), 28),
                np.linspace(max(float(p[:, 1].min()), y_lo), min(float(p[:, 1].max()), y_hi), 28),
            )
            cand = np.column_stack([gx.ravel(), gy.ravel()])
            cand = cand[(cand[:, 0] > x_lo) & (cand[:, 0] < x_hi) & (cand[:, 1] > y_lo) & (cand[:, 1] < y_hi)]
            cand = cand[pa.contains_points(cand)] if len(cand) else cand
            pix = ax.transData.transform(cand) * k_mm if len(cand) else np.empty((0, 2))
            text = m.chem(k)
            weight = "bold" if is_hi else "normal"
            col = m.ctx.text_color(hi_col) if is_hi else m.theme.ink
            done = False
            scores = np.empty(0, dtype=float)
            for size in dict.fromkeys((m.annot_pt, m.fine_pt)):
                hw = m.text_mm(text, size, weight) / 2 + 0.4
                hh = size * PT_TO_MM * 0.72 + 0.25
                scores = _box_clearances(pix, hw, hh, [*lines_mm, *taken])
                if len(scores) and scores.max() >= 1.0:
                    j = int(np.argmax(scores))
                    ax.text(
                        float(cand[j][0]),
                        float(cand[j][1]),
                        text,
                        ha="center",
                        va="center",
                        fontsize=size,
                        fontweight=weight,
                        color=col,
                        zorder=7,
                    )
                    c = pix[j]
                    box_poly = np.array(
                        [
                            [c[0] - hw, c[1] - hh],
                            [c[0] + hw, c[1] - hh],
                            [c[0] + hw, c[1] + hh],
                            [c[0] - hw, c[1] + hh],
                            [c[0] - hw, c[1] - hh],
                        ]
                    )
                    taken.append(box_poly)
                    place.add_box_mm((c[0] - hw, c[1] - hh, c[0] + hw, c[1] + hh))
                    done = True
                    break
            if not done:
                anchor = cand[int(np.argmax(scores))] if len(cand) and len(scores) else p.mean(axis=0)
                spot = None
                for size in dict.fromkeys((m.annot_pt, m.fine_pt)):
                    side = LabelPlacer(ax, m, size)
                    side.pts, side.boxes = place.pts, place.boxes
                    spot = side.place(
                        Label(
                            float(anchor[0]),
                            float(anchor[1]),
                            text,
                            col,
                            weight,
                            ("right", "left", "above", "below", "above_right", "below_right", "above_left", "below_left"),
                            1.2,
                            optional=True,
                        ),
                        tiers=(1.0, 2.2, 3.6, 5.0, 7.0, 9.0),
                    )
                    if spot is not None:
                        draw_label(ax, m, spot, size)
                        place.pts, place.boxes = side.pts, side.boxes
                        taken.append(
                            np.array(
                                [
                                    [spot.box[0], spot.box[1]],
                                    [spot.box[2], spot.box[1]],
                                    [spot.box[2], spot.box[3]],
                                    [spot.box[0], spot.box[3]],
                                    [spot.box[0], spot.box[1]],
                                ]
                            )
                        )
                        break
                if spot is None:
                    advise_dropped(m, chem(k, "plain"), "phase label")

    note_parts = ["2D chemical potential stability domains"]
    if highlight is not None:
        note_parts.append(f"accent outline: {highlight}")
    panel_data = {
        "domains": polys,
        "areas": areas,
        "xlabel": xlabel,
        "ylabel": ylabel,
        "highlight": highlight,
        "highlight_bounds": hi_bounds,
        "limits": ((x_lo, x_hi), (y_lo, y_hi)),
        "unit": unit_clean,
    }
    return matter_panel(
        "chem_pot",
        _draw,
        title=title or "Chemical potential stability diagram",
        label=y_bare,
        unit=unit_clean or None,
        height_mm=height,
        describe=f"2D chemical potential stability diagram of {len(polys)} phases",
        facts=fact_list,
        measure_note="; ".join(note_parts),
        data=panel_data,
    )
