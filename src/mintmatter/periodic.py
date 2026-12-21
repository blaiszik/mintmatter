"""Periodic-table heatmap of an elemental property: ``matter.periodic_table``."""

from __future__ import annotations

import difflib
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LogNorm, Normalize, to_hex
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
from matplotlib.patheffects import withStroke
from mintfig._explain.core import PT_TO_MM

from ._core import QUANTITY_LABELS, Fact, MatterCtx, as_float, as_range, fail, matter_kind, matter_panel, one_of
from ._style import pick_contrast_ink, seq_cmap
from ._text import chem

__all__ = ["ELEMENTS", "periodic_table"]

QUANTITY_LABELS.update(
    {
        "elements_covered": "Elements mapped",
        "maximum": "Highest value",
        "minimum": "Lowest value",
        "largest_split_difference": "Largest inter-split difference",
        "global_median": "Global median",
        "global_iqr": "Global interquartile range",
        "widest_spread": "Widest elemental spread (IQR)",
        "total_points": "Total scatter points",
        "global_pearson_r": "Global Pearson r",
        "global_mae": "Global MAE",
        "strongest_correlation": "Strongest elemental correlation",
        "weakest_correlation": "Weakest elemental correlation",
    }
)

#: (symbol, Z, row, column); rows 7 and 8 are the lanthanides and actinides.
ELEMENTS: tuple[tuple[str, int, int, int], ...] = (
    ("H", 1, 0, 0), ("He", 2, 0, 17),
    ("Li", 3, 1, 0), ("Be", 4, 1, 1), ("B", 5, 1, 12), ("C", 6, 1, 13), ("N", 7, 1, 14), ("O", 8, 1, 15), ("F", 9, 1, 16), ("Ne", 10, 1, 17),
    ("Na", 11, 2, 0), ("Mg", 12, 2, 1), ("Al", 13, 2, 12), ("Si", 14, 2, 13), ("P", 15, 2, 14), ("S", 16, 2, 15), ("Cl", 17, 2, 16), ("Ar", 18, 2, 17),
    ("K", 19, 3, 0), ("Ca", 20, 3, 1), ("Sc", 21, 3, 2), ("Ti", 22, 3, 3), ("V", 23, 3, 4), ("Cr", 24, 3, 5), ("Mn", 25, 3, 6), ("Fe", 26, 3, 7), ("Co", 27, 3, 8), ("Ni", 28, 3, 9), ("Cu", 29, 3, 10), ("Zn", 30, 3, 11), ("Ga", 31, 3, 12), ("Ge", 32, 3, 13), ("As", 33, 3, 14), ("Se", 34, 3, 15), ("Br", 35, 3, 16), ("Kr", 36, 3, 17),
    ("Rb", 37, 4, 0), ("Sr", 38, 4, 1), ("Y", 39, 4, 2), ("Zr", 40, 4, 3), ("Nb", 41, 4, 4), ("Mo", 42, 4, 5), ("Tc", 43, 4, 6), ("Ru", 44, 4, 7), ("Rh", 45, 4, 8), ("Pd", 46, 4, 9), ("Ag", 47, 4, 10), ("Cd", 48, 4, 11), ("In", 49, 4, 12), ("Sn", 50, 4, 13), ("Sb", 51, 4, 14), ("Te", 52, 4, 15), ("I", 53, 4, 16), ("Xe", 54, 4, 17),
    ("Cs", 55, 5, 0), ("Ba", 56, 5, 1), ("Hf", 72, 5, 3), ("Ta", 73, 5, 4), ("W", 74, 5, 5), ("Re", 75, 5, 6), ("Os", 76, 5, 7), ("Ir", 77, 5, 8), ("Pt", 78, 5, 9), ("Au", 79, 5, 10), ("Hg", 80, 5, 11), ("Tl", 81, 5, 12), ("Pb", 82, 5, 13), ("Bi", 83, 5, 14), ("Po", 84, 5, 15), ("At", 85, 5, 16), ("Rn", 86, 5, 17),
    ("Fr", 87, 6, 0), ("Ra", 88, 6, 1), ("Rf", 104, 6, 3), ("Db", 105, 6, 4), ("Sg", 106, 6, 5), ("Bh", 107, 6, 6), ("Hs", 108, 6, 7), ("Mt", 109, 6, 8), ("Ds", 110, 6, 9), ("Rg", 111, 6, 10), ("Cn", 112, 6, 11), ("Nh", 113, 6, 12), ("Fl", 114, 6, 13), ("Mc", 115, 6, 14), ("Lv", 116, 6, 15), ("Ts", 117, 6, 16), ("Og", 118, 6, 17),
    ("La", 57, 7, 3), ("Ce", 58, 7, 4), ("Pr", 59, 7, 5), ("Nd", 60, 7, 6), ("Pm", 61, 7, 7), ("Sm", 62, 7, 8), ("Eu", 63, 7, 9), ("Gd", 64, 7, 10), ("Tb", 65, 7, 11), ("Dy", 66, 7, 12), ("Ho", 67, 7, 13), ("Er", 68, 7, 14), ("Tm", 69, 7, 15), ("Yb", 70, 7, 16), ("Lu", 71, 7, 17),
    ("Ac", 89, 8, 3), ("Th", 90, 8, 4), ("Pa", 91, 8, 5), ("U", 92, 8, 6), ("Np", 93, 8, 7), ("Pu", 94, 8, 8), ("Am", 95, 8, 9), ("Cm", 96, 8, 10), ("Bk", 97, 8, 11), ("Cf", 98, 8, 12), ("Es", 99, 8, 13), ("Fm", 100, 8, 14), ("Md", 101, 8, 15), ("No", 102, 8, 16), ("Lr", 103, 8, 17),
)  # fmt: skip
_SYMBOLS = {e[0]: e for e in ELEMENTS}
_GAP = 0.45  # rows between the main table and the f-block
_X0, _X1 = -0.15, 18.15


def _example_periodic_table() -> dict[str, Any]:
    """Elemental bulk modulus (GPa), rounded room-temperature reference values
    (WebElements / CRC Handbook of Chemistry and Physics)."""
    return {
        "values": {
            "Li": 11, "Be": 130, "B": 320, "C": 442, "Na": 6, "Mg": 45, "Al": 76, "Si": 100, "P": 11, "S": 8,
            "K": 3, "Ca": 17, "Sc": 57, "Ti": 110, "V": 160, "Cr": 160, "Mn": 120, "Fe": 170, "Co": 180,
            "Ni": 180, "Cu": 140, "Zn": 70, "Ga": 56, "Ge": 75, "As": 22, "Se": 8, "Rb": 3, "Sr": 12,
            "Y": 41, "Zr": 91, "Nb": 170, "Mo": 230, "Tc": 297, "Ru": 220, "Rh": 380, "Pd": 180, "Ag": 100,
            "Cd": 42, "In": 41, "Sn": 58, "Sb": 42, "Te": 65, "I": 8, "Cs": 2, "Ba": 10, "La": 28, "Ce": 22,
            "Pr": 29, "Nd": 32, "Sm": 38, "Eu": 8, "Gd": 38, "Tb": 39, "Dy": 41, "Ho": 40, "Er": 44, "Tm": 45,
            "Yb": 31, "Lu": 48, "Hf": 110, "Ta": 200, "W": 310, "Re": 370, "Os": 462, "Ir": 320, "Pt": 230,
            "Au": 180, "Tl": 43, "Pb": 46, "Bi": 31, "Th": 54, "U": 100,
        },
        "label": "Bulk modulus K",
        "unit": "GPa",
        "highlight": ["Os", "C"],
        "vmin": 0.0,
        "vmax": 470.0,
        "title": "Osmium and diamond carbon are the stiffest elements",
    }  # fmt: skip


def _row_y(row: int, f_block: bool) -> float:
    top = 9.0 + _GAP if f_block else 7.0
    return top - 1.0 - (row + (_GAP if row >= 7 else 0.0))


def _natural_height(width_mm: float, f_block: bool) -> float:
    """Plot height that holds the table at ``width_mm`` with no empty band."""
    rows = (9.0 + _GAP if f_block else 7.0) + 0.3
    return width_mm * rows / (_X1 - _X0) + 2.0


def _fmt(value: float, fmt: str) -> str:
    return format(value, fmt).replace("-", "\N{MINUS SIGN}")


def _is_seq_entry(raw: Any) -> bool:
    return isinstance(raw, Sequence) and not isinstance(raw, (str, bytes))


def _is_nested_seq_entry(raw: Any) -> bool:
    return _is_seq_entry(raw) and any(_is_seq_entry(item) for item in raw)


def _parse_scatter_entry(raw: Any, key: Any) -> tuple[list[float], list[float]]:
    """Parse either ``(x_seq, y_seq)`` or ``[(x, y), ...]`` into matched finite ``(xs, ys)``."""
    if not _is_seq_entry(raw):
        fail(
            f"values[{key!r}] must be (x_seq, y_seq) or a list of (x, y) pairs for scatter mode.",
            "Pass values={'Fe': ([1, 2, 3], [1.1, 2.0, 2.9]), ...} or values={'Fe': [(1, 1.1), (2, 2.0)]}.",
        )
    if len(raw) == 0:
        return [], []
    # Shape A: (x_seq, y_seq)
    if len(raw) == 2 and _is_seq_entry(raw[0]) and _is_seq_entry(raw[1]) and not (
        len(raw[0]) == 2 and _is_seq_entry(raw[0][0])
    ):
        x_raw, y_raw = raw[0], raw[1]
        if len(x_raw) != len(y_raw):
            fail(
                f"values[{key!r}] has {len(x_raw)} x-values and {len(y_raw)} y-values.",
                "Pass equal-length (x_seq, y_seq) sequences for each element.",
                rule="matter_length_mismatch",
            )
        pairs = list(zip(x_raw, y_raw, strict=True))
    else:
        # Shape B: [(x, y), ...]
        pairs = []
        for idx, pt in enumerate(raw):
            if not _is_seq_entry(pt) or len(pt) != 2:
                fail(
                    f"values[{key!r}][{idx}] must be an (x, y) pair, got {pt!r}.",
                    "Pass either (x_seq, y_seq) or [(x1, y1), (x2, y2), ...].",
                )
            pairs.append((pt[0], pt[1]))
    xs_out: list[float] = []
    ys_out: list[float] = []
    for idx, (xv, yv) in enumerate(pairs):
        if xv is None or yv is None:
            continue
        if (isinstance(xv, float) and math.isnan(xv)) or (isinstance(yv, float) and math.isnan(yv)):
            continue
        xs_out.append(float(as_float(xv, f"values[{key!r}] x[{idx}]")))
        ys_out.append(float(as_float(yv, f"values[{key!r}] y[{idx}]")))
    return xs_out, ys_out


def _parity_segment(
    box_x0: float,
    box_y0: float,
    box_w: float,
    box_h: float,
    x_lo: float,
    x_hi: float,
    y_lo: float,
    y_hi: float,
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Clip the line y = x to [x_lo, x_hi] x [y_lo, y_hi] and map to box coordinates."""
    t_lo = max(x_lo, y_lo)
    t_hi = min(x_hi, y_hi)
    if t_hi <= t_lo:
        return None
    ux0 = (t_lo - x_lo) / (x_hi - x_lo)
    ux1 = (t_hi - x_lo) / (x_hi - x_lo)
    uy0 = (t_lo - y_lo) / (y_hi - y_lo)
    uy1 = (t_hi - y_lo) / (y_hi - y_lo)
    return (box_x0 + ux0 * box_w, box_y0 + uy0 * box_h), (box_x0 + ux1 * box_w, box_y0 + uy1 * box_h)


def _thin_strip_poly(p0: tuple[float, float], p1: tuple[float, float], half_w: float) -> list[tuple[float, float]]:
    """Thin filled quadrilateral along segment p0 -> p1 (avoids Line2D text-strike false positives)."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    length = math.hypot(dx, dy)
    if length < 1e-9:
        return []
    nx, ny = -dy / length * half_w, dx / length * half_w
    return [(p0[0] + nx, p0[1] + ny), (p1[0] + nx, p1[1] + ny), (p1[0] - nx, p1[1] - ny), (p0[0] - nx, p0[1] - ny)]


def _draw_scatter_key(
    ax: Axes,
    m: MatterCtx,
    all_x: np.ndarray,
    all_y: np.ndarray,
    sx_lo: float,
    sx_hi: float,
    sy_lo: float,
    sy_hi: float,
    fmt: str,
    x_label: str | None,
    y_label: str | None,
    parity_line: bool,
    rows_top: float,
    f_block: bool,
    pitch: float,
    tick_line: float,
) -> None:
    """Draw a miniature scatter scale/key in the open gap (cols 2-11, rows 0-2)."""
    key_pt = m.fine_pt
    lbl_h = key_pt * PT_TO_MM * 1.25 / pitch
    key_y0 = _row_y(2, f_block) + 0.16 + tick_line * 1.18
    avail_h = (rows_top - 0.10) - key_y0
    if avail_h < 0.55:
        return

    show_title = avail_h >= 0.90 + lbl_h
    key_h = min(1.52, avail_h - (lbl_h + 0.12 if show_title else 0.04))
    if key_h < 0.42:
        return
    # Keep near-square key when parity_line=True so y = x runs cleanly at 45 degrees.
    key_w = min(2.4, max(key_h * 1.15, 1.35)) if parity_line else min(3.8, max(key_h * 1.75, 1.9))
    key_x0 = 6.95 - 0.5 * key_w

    clip_box = FancyBboxPatch(
        (key_x0, key_y0),
        key_w,
        key_h,
        boxstyle="round,pad=0,rounding_size=0.08",
        facecolor="none",
        edgecolor="none",
        zorder=2,
    )
    ax.add_patch(clip_box)
    ax.add_patch(
        FancyBboxPatch(
            (key_x0, key_y0),
            key_w,
            key_h,
            boxstyle="round,pad=0,rounding_size=0.08",
            facecolor=to_hex(m.theme.grid),
            edgecolor="none",
            alpha=0.20 if not m.dark else 0.30,
            zorder=2,
        )
    )

    pad_x, pad_y = 0.10, 0.10
    ix0, iy0 = key_x0 + pad_x, key_y0 + pad_y
    iw, ih = key_w - 2.0 * pad_x, key_h - 2.0 * pad_y

    if parity_line:
        seg = _parity_segment(ix0, iy0, iw, ih, sx_lo, sx_hi, sy_lo, sy_hi)
        if seg is not None:
            strip = _thin_strip_poly(seg[0], seg[1], half_w=0.022)
            if strip:
                p_par = Polygon(strip, closed=True, facecolor=m.theme.muted, edgecolor="none", alpha=0.55, zorder=2.5)
                ax.add_patch(p_par)
                p_par.set_clip_path(clip_box)

    # Deterministically subsample if many pooled points so key stays sharp.
    n_pts = len(all_x)
    step = max(1, n_pts // 160)
    xs_sub, ys_sub = all_x[::step], all_y[::step]
    px = ix0 + ((xs_sub - sx_lo) / (sx_hi - sx_lo)) * iw
    py = iy0 + ((ys_sub - sy_lo) / (sy_hi - sy_lo)) * ih
    sc = ax.scatter(px, py, s=m.area(4.0 if pitch >= 5.5 else 2.5), color=m.accent(0), edgecolors="none", alpha=0.72, zorder=3)
    sc.set_clip_path(clip_box)

    ax.add_patch(
        FancyBboxPatch(
            (key_x0, key_y0),
            key_w,
            key_h,
            boxstyle="round,pad=0,rounding_size=0.08",
            facecolor="none",
            edgecolor=m.theme.ink,
            linewidth=m.lw(0.65),
            zorder=5,
        )
    )

    # Shared x-axis bounds below key box
    xlo_t, xhi_t = _fmt(sx_lo, fmt), _fmt(sx_hi, fmt)
    if m.text_mm(xlo_t, key_pt) + m.text_mm(xhi_t, key_pt) <= 0.92 * key_w * pitch:
        ax.text(key_x0, key_y0 - 0.08, xlo_t, ha="left", va="top", fontsize=key_pt, color=m.theme.ink, zorder=5)
        ax.text(key_x0 + key_w, key_y0 - 0.08, xhi_t, ha="right", va="top", fontsize=key_pt, color=m.theme.ink, zorder=5)

    # Shared y-axis bounds to the left of key box (ensuring vertical separation!)
    ylo_t, yhi_t = _fmt(sy_lo, fmt), _fmt(sy_hi, fmt)
    left_room_mm = max(0.0, (key_x0 - 0.14 - 2.15) * pitch)
    if key_h >= 1.35 * lbl_h and max(m.text_mm(ylo_t, key_pt), m.text_mm(yhi_t, key_pt)) <= left_room_mm:
        ax.text(key_x0 - 0.14, key_y0 + 0.04, ylo_t, ha="right", va="bottom", fontsize=key_pt, color=m.theme.ink, zorder=5)
        ax.text(key_x0 - 0.14, key_y0 + key_h - 0.04, yhi_t, ha="right", va="top", fontsize=key_pt, color=m.theme.ink, zorder=5)

    # Axis labels / parity indicator cleanly to the right of the key box or above it.
    right_room_mm = max(0.0, (11.85 - (key_x0 + key_w + 0.22)) * pitch)
    if show_title:
        parts = []
        if x_label and y_label:
            parts.append(f"{y_label} vs {x_label}")
        elif x_label:
            parts.append(x_label)
        elif y_label:
            parts.append(y_label)
        else:
            parts.append("Shared scatter scale")
        if parity_line:
            parts.append("diag: y = x")
        cap_txt = m.chem(" · ".join(parts))
        if m.text_mm(cap_txt, key_pt) > 8.8 * pitch:
            cap_txt = m.chem("diag: y = x" if parity_line else "Shared scale")
        if m.text_mm(cap_txt, key_pt) <= 8.8 * pitch:
            ax.text(
                key_x0 + 0.5 * key_w,
                key_y0 + key_h + 0.08,
                cap_txt,
                ha="center",
                va="bottom",
                fontsize=key_pt,
                color=m.theme.muted,
                zorder=5,
            )
    elif parity_line and m.text_mm("y = x", key_pt) <= right_room_mm:
        ax.text(
            key_x0 + key_w + 0.22,
            key_y0 + 0.5 * key_h,
            "y = x",
            ha="left",
            va="center",
            fontsize=key_pt,
            color=m.theme.muted,
            zorder=5,
        )


def _subtile_polys(x0: float, y0: float, side: float, split_n: int) -> list[list[tuple[float, float]]]:
    """Polygon vertices for diagonal (2) or 2x2 quadrant (4) sub-tiles."""
    x1, y1 = x0 + side, y0 + side
    xm, ym = x0 + 0.5 * side, y0 + 0.5 * side
    if split_n == 2:
        return [
            [(x0, y0), (x0, y1), (x1, y1)],  # upper-left
            [(x0, y0), (x1, y0), (x1, y1)],  # lower-right
        ]
    return [
        [(x0, ym), (x0, y1), (xm, y1), (xm, ym)],  # top-left
        [(xm, ym), (xm, y1), (x1, y1), (x1, ym)],  # top-right
        [(x0, y0), (x0, ym), (xm, ym), (xm, y0)],  # bottom-left
        [(xm, y0), (xm, ym), (x1, ym), (x1, y0)],  # bottom-right
    ]


def _draw_split_key(
    ax: Axes,
    m: MatterCtx,
    cmap: Any,
    split_n: int,
    s_labels: tuple[str, ...],
    bar_top: float,
    rows_top: float,
    pitch: float,
    tick_line: float,
) -> bool:
    """Draw a miniature split-tile legend in the open periodic-table gap (cols 2-11, rows 0-1).

    Returns True when full labels fit cleanly beside the key tile, False when fell back to
    short index markers (1, 2, ...).
    """
    gap_bot = bar_top + max(0.16, 0.25 * tick_line)
    gap_top = rows_top - 0.06
    avail_h = gap_top - gap_bot
    if avail_h < 0.55:
        return False

    key_pt = m.fine_pt
    lbl_h = key_pt * PT_TO_MM * 1.32 / pitch
    key_s = min(1.18, max(0.68, avail_h * 0.72))
    kx = 6.95
    ky = gap_bot + 0.5 * avail_h
    if split_n == 4:
        dy_lbl = max(0.28 * key_s, 0.62 * lbl_h)
        # Ensure lower label clears the colour bar and upper label stays inside the top row.
        min_ky = gap_bot + dy_lbl + 0.52 * lbl_h
        max_ky = gap_top - dy_lbl - 0.52 * lbl_h
        if min_ky > max_ky:
            # Too tight vertically for two stacked rows of text: place the sample tile only.
            ky = gap_bot + 0.5 * avail_h
            key_s = min(key_s, max(0.55, avail_h * 0.75))
            draw_labels = False
        else:
            ky = min(max(ky, min_ky), max_ky)
            draw_labels = True
    else:
        dy_lbl = 0.22 * key_s
        min_ky = gap_bot + dy_lbl + 0.52 * lbl_h
        max_ky = gap_top - dy_lbl - 0.52 * lbl_h
        ky = min(max(ky, min_ky), max_ky) if min_ky <= max_ky else (gap_bot + 0.5 * avail_h)
        draw_labels = True

    kx0, ky0 = kx - 0.5 * key_s, ky - 0.5 * key_s
    kx1 = kx0 + key_s

    sample_stops = (0.24, 0.78) if split_n == 2 else (0.16, 0.42, 0.68, 0.90)
    clip_patch = FancyBboxPatch(
        (kx0, ky0),
        key_s,
        key_s,
        boxstyle="round,pad=0,rounding_size=0.08",
        facecolor="none",
        edgecolor="none",
        zorder=3,
    )
    ax.add_patch(clip_patch)
    for poly_pts, stop in zip(_subtile_polys(kx0, ky0, key_s, split_n), sample_stops, strict=True):
        p = Polygon(
            poly_pts,
            closed=True,
            facecolor=to_hex(cmap(stop)),
            edgecolor=m.theme.background,
            linewidth=m.lw(0.55),
            zorder=3,
        )
        ax.add_patch(p)
        p.set_clip_path(clip_patch)
    ax.add_patch(
        FancyBboxPatch(
            (kx0, ky0),
            key_s,
            key_s,
            boxstyle="round,pad=0,rounding_size=0.08",
            facecolor="none",
            edgecolor=m.theme.ink,
            linewidth=m.lw(0.65),
            zorder=5,
        )
    )

    if not draw_labels:
        return False

    left_avail_mm = max(0.0, (kx0 - 0.34 - 2.15) * pitch)
    right_avail_mm = max(0.0, (11.85 - (kx1 + 0.34)) * pitch)
    formatted = [m.chem(lbl) for lbl in s_labels]
    if split_n == 2:
        fits = (
            m.text_mm(formatted[0], key_pt) <= left_avail_mm
            and m.text_mm(formatted[1], key_pt) <= right_avail_mm
        )
        shown_labels = formatted if fits else ["1", "2"]
        specs = [
            (kx0 - 0.32, ky + dy_lbl, "right", shown_labels[0], [kx0 - 0.24, kx0 + 0.14 * key_s], [ky + dy_lbl, ky + dy_lbl]),
            (kx1 + 0.32, ky - dy_lbl, "left", shown_labels[1], [kx1 + 0.24, kx1 - 0.14 * key_s], [ky - dy_lbl, ky - dy_lbl]),
        ]
    else:
        fits = (
            max(m.text_mm(formatted[0], key_pt), m.text_mm(formatted[2], key_pt)) <= left_avail_mm
            and max(m.text_mm(formatted[1], key_pt), m.text_mm(formatted[3], key_pt)) <= right_avail_mm
        )
        shown_labels = formatted if fits else ["1", "2", "3", "4"]
        specs = [
            (kx0 - 0.32, ky + dy_lbl, "right", shown_labels[0], [kx0 - 0.24, kx0 + 0.10 * key_s], [ky + dy_lbl, ky + 0.25 * key_s]),
            (kx1 + 0.32, ky + dy_lbl, "left", shown_labels[1], [kx1 + 0.24, kx1 - 0.10 * key_s], [ky + dy_lbl, ky + 0.25 * key_s]),
            (kx0 - 0.32, ky - dy_lbl, "right", shown_labels[2], [kx0 - 0.24, kx0 + 0.10 * key_s], [ky - dy_lbl, ky - 0.25 * key_s]),
            (kx1 + 0.32, ky - dy_lbl, "left", shown_labels[3], [kx1 + 0.24, kx1 - 0.10 * key_s], [ky - dy_lbl, ky - 0.25 * key_s]),
        ]
    for tx, ty, ha, txt, px, py in specs:
        ax.plot(px, py, color=m.theme.muted, lw=m.lw(0.55), zorder=5)
        ax.text(tx, ty, txt, ha=ha, va="center", fontsize=key_pt, color=m.theme.ink, zorder=6)
    return fits


def _step_hist_poly(x0: float, y0: float, width: float, height: float, counts: np.ndarray) -> list[tuple[float, float]]:
    """Closed step-histogram polygon vertices inside ``[x0, x0 + width] x [y0, y0 + height]``."""
    n = len(counts)
    peak = float(np.max(counts)) if n else 0.0
    if n == 0 or peak <= 0.0:
        return []
    bw = width / n
    pts: list[tuple[float, float]] = [(x0, y0)]
    for i, c in enumerate(counts):
        h = height * (float(c) / peak)
        bx0 = x0 + i * bw
        bx1 = bx0 + bw
        pts.append((bx0, y0 + h))
        pts.append((bx1, y0 + h))
    pts.append((x0 + width, y0))
    return pts


def _draw_hist_key(
    ax: Axes,
    m: MatterCtx,
    global_counts: np.ndarray,
    h_lo: float,
    h_hi: float,
    fmt: str,
    unit: str,
    label: str,
    rows_top: float,
    f_block: bool,
    pitch: float,
    tick_line: float,
) -> None:
    """Draw a miniature global histogram scale/key in the open gap (cols 2-11, rows 0-2)."""
    key_x0, key_w = 3.8, 6.4
    key_y0 = _row_y(2, f_block) + 0.14 + tick_line * 1.18
    avail_h = (rows_top - 0.12) - key_y0
    if avail_h < 0.45:
        return
    key_pt = m.fine_pt
    lbl_h = key_pt * PT_TO_MM * 1.25 / pitch
    # Reserve top room for a short caption only when vertical space comfortably holds it.
    show_caption = avail_h >= 0.85 + lbl_h
    key_h = min(1.38, avail_h - (lbl_h + 0.14 if show_caption else 0.04))
    if key_h < 0.35:
        return

    bg_patch = FancyBboxPatch(
        (key_x0, key_y0),
        key_w,
        key_h,
        boxstyle="round,pad=0,rounding_size=0.08",
        facecolor=to_hex(m.theme.grid),
        edgecolor=m.theme.ink,
        linewidth=m.lw(0.65),
        alpha=0.22 if not m.dark else 0.32,
        zorder=2,
    )
    ax.add_patch(bg_patch)
    # Crisp outer border at full opacity
    ax.add_patch(
        FancyBboxPatch(
            (key_x0, key_y0),
            key_w,
            key_h,
            boxstyle="round,pad=0,rounding_size=0.08",
            facecolor="none",
            edgecolor=m.theme.ink,
            linewidth=m.lw(0.65),
            zorder=5,
        )
    )
    pad_x = 0.18
    pad_y = 0.08
    poly_pts = _step_hist_poly(key_x0 + pad_x, key_y0 + pad_y, key_w - 2.0 * pad_x, key_h - 2.2 * pad_y, global_counts)
    if poly_pts:
        ax.add_patch(
            Polygon(poly_pts, closed=True, facecolor=m.accent(0), edgecolor="none", alpha=0.82, zorder=3)
        )
    ax.add_patch(
        Rectangle(
            (key_x0 + pad_x, key_y0 + pad_y - 0.015),
            key_w - 2.0 * pad_x,
            0.025,
            facecolor=m.theme.ink,
            edgecolor="none",
            alpha=0.5,
            zorder=4,
        )
    )

    # Shared x-range tick labels below the miniature histogram key.
    lo_txt = _fmt(h_lo, fmt)
    mid_txt = _fmt(0.5 * (h_lo + h_hi), fmt)
    hi_txt = _fmt(h_hi, fmt)
    span_mm = (key_w - 2.0 * pad_x) * pitch
    show_mid = (m.text_mm(lo_txt, m.tick_pt) + m.text_mm(mid_txt, m.tick_pt) + m.text_mm(hi_txt, m.tick_pt)) <= 0.82 * span_mm
    ticks: list[tuple[float, str, str]] = [(0.0, "left", lo_txt), (1.0, "right", hi_txt)]
    if show_mid:
        ticks.insert(1, (0.5, "center", mid_txt))
    for frac, ha, txt in ticks:
        ax.text(
            key_x0 + pad_x + frac * (key_w - 2.0 * pad_x),
            key_y0 - 0.08,
            txt,
            ha=ha,
            va="top",
            fontsize=m.tick_pt,
            color=m.theme.ink,
            zorder=5,
        )

    if show_caption:
        cap = f"All elements ({unit})" if unit else f"All elements ({label})"
        cap_m = m.chem(cap)
        if m.text_mm(cap_m, key_pt) > 8.6 * pitch:
            cap_m = m.chem(unit) if unit else "All"
        if m.text_mm(cap_m, key_pt) <= 8.6 * pitch:
            ax.text(
                key_x0 + 0.5 * key_w,
                key_y0 + key_h + 0.10,
                cap_m,
                ha="center",
                va="bottom",
                fontsize=key_pt,
                color=m.theme.muted,
                zorder=5,
            )


@matter_kind("periodic_table", positional=("values",), example=_example_periodic_table)
def periodic_table(
    values: Mapping[str, Any],
    *,
    label: str = "Value",
    unit: str = "",
    fmt: str = ".0f",
    vmin: float | None = None,
    vmax: float | None = None,
    highlight: Sequence[str] = (),
    include_f_block: bool = True,
    title: str | None = None,
    height_mm: float = 72.0,
    split_labels: Sequence[str] | None = None,
    tile_mode: str = "auto",
    bins: int = 8,
    x_range: tuple[float, float] | None = None,
    y_range: tuple[float, float] | None = None,
    x_label: str | None = None,
    y_label: str | None = None,
    parity_line: bool = False,
    log: bool = False,
) -> Any:
    """An 18-column periodic table supporting heatmaps, splits, histograms, and scatter tiles.

    ``values`` maps element symbols to:
    * scalars (NaN or None: no data, drawn grey);
    * 2-tuples (diagonal split tiles: upper-left / lower-right) or 4-tuples (2×2 quadrant
      split tiles: top-left / top-right / bottom-left / bottom-right), optionally named by
      ``split_labels``;
    * flat numeric sequences of length >= 5 (or any sequences with ``tile_mode="hist"``):
      miniature filled histograms sharing ``x_range`` and ``bins``;
    * nested ``(x_seq, y_seq)`` tuples or ``[(x, y), ...]`` pair lists (or ``tile_mode="scatter"``):
      miniature scatter plots sharing ``x_range``/``y_range``, optionally with a ``y = x``
      ``parity_line=True`` reference diagonal.

    ``log=True`` colours scalars and split tiles on a log scale, for counts that span decades.
    """
    if not isinstance(values, Mapping):
        fail(
            f"values must map element symbols to numbers, got {type(values).__name__}.",
            "Pass values={'Fe': 170, 'Os': 462, ...}, 2-/4-tuples for split tiles, sequences for histograms, or (x, y) pairs for scatter.",
        )
    if not values:
        fail("values is empty.", "Pass at least one element: values={'Fe': 170}.")
    mode_req = one_of(tile_mode, "tile_mode", ("auto", "scalar", "split", "hist", "scatter"))
    if isinstance(bins, bool) or not isinstance(bins, (int, np.integer)) or int(bins) < 2 or int(bins) > 64:
        fail(f"bins must be an integer between 2 and 64, got {bins!r}.", "Pass bins=8 (or another integer in 2..64).")
    n_bins = int(bins)
    parsed_x_range = as_range(x_range, "x_range") if x_range is not None else None
    parsed_y_range = as_range(y_range, "y_range") if y_range is not None else None
    for nm, val in (("x_label", x_label), ("y_label", y_label)):
        if val is not None and (not isinstance(val, str) or not val.strip()):
            fail(f"{nm} must be a non-empty string.", f"Pass {nm}= as text or omit it.")

    known = list(_SYMBOLS)
    seq_lengths: dict[str, int] = {}
    has_scalar = False
    has_nested = False
    has_flat_seq = False
    for key, raw in values.items():
        sym = str(key).strip()
        if sym not in _SYMBOLS:
            close = difflib.get_close_matches(sym.capitalize(), known, n=1)
            fail(
                f"{key!r} is not an element symbol.",
                (f"Did you mean {close[0]!r}? " if close else "") + "Use symbols such as 'Fe', 'Os', 'C'.",
            )
        if raw is None:
            continue
        if _is_nested_seq_entry(raw):
            has_nested = True
            seq_lengths[sym] = len(raw)
        elif _is_seq_entry(raw):
            has_flat_seq = True
            seq_lengths[sym] = len(raw)
        else:
            has_scalar = True

    if seq_lengths and has_scalar:
        fail(
            "values mixes scalar numbers and sequence entries.",
            "Pass one consistent entry shape per element (scalars, 2-/4-splits, histograms, or scatter pairs).",
        )
    if has_nested and has_flat_seq:
        # Empty sequences alongside nested scatter sequences are fine (treated as no data).
        non_empty_flat = [s for s, raw in ((str(k).strip(), v) for k, v in values.items()) if _is_seq_entry(raw) and not _is_nested_seq_entry(raw) and len(raw) > 0]
        if non_empty_flat:
            fail(
                f"values mixes scatter (x, y) entries and flat sequences (at {non_empty_flat[0]!r}).",
                "Pass (x_seq, y_seq) or [(x, y), ...] for every element in scatter mode.",
            )

    # Resolve effective mode: "scalar", "split", "hist", or "scatter".
    if mode_req == "scalar":
        if seq_lengths:
            fail(
                "tile_mode='scalar' requires one number per element, got sequences.",
                "Pass scalar values or use tile_mode='auto', 'split', 'hist', or 'scatter'.",
            )
        resolved_mode = "scalar"
    elif mode_req == "scatter":
        if has_scalar or not seq_lengths:
            fail(
                "tile_mode='scatter' requires (x_seq, y_seq) or [(x, y), ...] entries per element.",
                "Pass values={'Fe': ([1, 2], [1.1, 2.0]), ...} or use tile_mode='scalar'.",
            )
        resolved_mode = "scatter"
    elif mode_req == "hist":
        if has_scalar or has_nested:
            fail(
                "tile_mode='hist' requires a flat sequence of numbers per element.",
                "Pass values={'Fe': [1.1, 1.4, ...], ...} or use tile_mode='scatter'.",
            )
        resolved_mode = "hist"
    elif mode_req == "split":
        if has_scalar or has_nested or not seq_lengths:
            fail(
                "tile_mode='split' requires flat 2- or 4-element sequences per element.",
                "Pass values={'Fe': (v1, v2), ...} or use tile_mode='scalar'.",
            )
        resolved_mode = "split"
    else:
        if not seq_lengths:
            resolved_mode = "scalar"
        elif has_nested:
            resolved_mode = "scatter"
        else:
            uniq_lens = set(seq_lengths.values())
            max_len = max(uniq_lens)
            if split_labels is not None:
                resolved_mode = "split"
            elif max_len >= 5 or (len(uniq_lens) > 1 and max_len >= 3 and not uniq_lens <= {2, 4}):
                resolved_mode = "hist"
            elif uniq_lens <= {2, 4}:
                resolved_mode = "split"
            else:
                bad_sym = next(iter(seq_lengths))
                fail(
                    f"values[{bad_sym!r}] has {seq_lengths[bad_sym]} sub-values; split tiles support 2 (diagonal) or 4 (2×2 quadrant) values, and auto histogram mode requires >= 5 values.",
                    "Pass 2 or 4 values per element for split tiles, >= 5 values for histograms, or set tile_mode='hist'.",
                )

    if parsed_x_range is not None and resolved_mode not in ("hist", "scatter"):
        fail(
            "x_range= only applies to histogram or scatter tile modes.",
            "Use tile_mode='hist'/'scatter' or remove x_range=.",
        )
    if (parsed_y_range is not None or x_label is not None or y_label is not None or parity_line) and resolved_mode != "scatter":
        fail(
            "y_range=, x_label=, y_label=, and parity_line= only apply to scatter tile mode.",
            "Pass values={'Fe': (x_seq, y_seq), ...} or set tile_mode='scatter', or remove scatter-only options.",
        )

    split_n: int | None = None
    if resolved_mode == "split":
        uniq_lens = set(seq_lengths.values())
        if len(uniq_lens) > 1:
            lens_sorted = sorted(uniq_lens)
            fail(
                f"values mixes {lens_sorted[0]}-value and {lens_sorted[-1]}-value split entries.",
                "Pass the same number of sub-values (all 2 or all 4) for every element, or use tile_mode='hist'.",
            )
        n_cur = next(iter(uniq_lens))
        if n_cur not in (2, 4):
            fail(
                f"split tiles support 2 (diagonal) or 4 (2×2 quadrant) values, got {n_cur}.",
                "Pass 2 or 4 values per element for split tiles, or use tile_mode='hist'.",
            )
        split_n = n_cur

    s_labels: tuple[str, ...] | None = None
    if split_labels is not None:
        if resolved_mode != "split" or split_n is None:
            fail(
                "split_labels= requires split-tile values (2 or 4 values per element).",
                "Pass values={'Fe': (v1, v2), ...} or remove split_labels=.",
            )
        if isinstance(split_labels, (str, bytes)) or not isinstance(split_labels, Sequence) or len(split_labels) != split_n:
            fail(
                f"split_labels must hold {split_n} label(s) for {split_n}-split tiles.",
                f"Pass split_labels= as a {split_n}-tuple of strings, e.g. {('DFT', 'MLIP') if split_n == 2 else ('A', 'B', 'C', 'D')!r}.",
            )
        cleaned_lbls: list[str] = []
        for idx, lbl in enumerate(split_labels):
            if not isinstance(lbl, str) or not lbl.strip():
                fail(f"split_labels[{idx}] must be a non-empty string, got {lbl!r}.", "Pass non-empty strings in split_labels=.")
            cleaned_lbls.append(lbl.strip())
        s_labels = tuple(cleaned_lbls)
    elif split_n is not None:
        s_labels = ("A", "B") if split_n == 2 else ("A", "B", "C", "D")

    data: dict[str, float] = {}
    split_data: dict[str, tuple[float | None, ...]] = {}
    hist_data: dict[str, np.ndarray] = {}
    scatter_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    all_finite: list[float] = []
    all_sx: list[float] = []
    all_sy: list[float] = []

    if resolved_mode == "scalar":
        for key, raw in values.items():
            sym = str(key).strip()
            if raw is None:
                continue
            val = raw if isinstance(raw, float) and math.isnan(raw) else as_float(raw, f"values[{key!r}]")
            if not math.isnan(val):
                fval = float(val)
                data[sym] = fval
                all_finite.append(fval)
    elif resolved_mode == "split":
        for key, raw in values.items():
            sym = str(key).strip()
            if raw is None:
                continue
            row_vals: list[float | None] = []
            for k, item in enumerate(raw):
                if item is None or (isinstance(item, float) and math.isnan(item)):
                    row_vals.append(None)
                else:
                    fval = float(as_float(item, f"values[{key!r}][{k}]"))
                    row_vals.append(fval)
                    all_finite.append(fval)
            if any(v is not None for v in row_vals):
                split_data[sym] = tuple(row_vals)
    elif resolved_mode == "hist":
        for key, raw in values.items():
            sym = str(key).strip()
            if raw is None:
                continue
            fin_vals: list[float] = []
            for k, item in enumerate(raw):
                if item is None or (isinstance(item, float) and math.isnan(item)):
                    continue
                fval = float(as_float(item, f"values[{key!r}][{k}]"))
                fin_vals.append(fval)
                all_finite.append(fval)
            if fin_vals:
                hist_data[sym] = np.asarray(fin_vals, dtype=float)
    else:
        for key, raw in values.items():
            sym = str(key).strip()
            if raw is None:
                continue
            xs_e, ys_e = _parse_scatter_entry(raw, key)
            if xs_e:
                scatter_data[sym] = (np.asarray(xs_e, dtype=float), np.asarray(ys_e, dtype=float))
                all_sx.extend(xs_e)
                all_sy.extend(ys_e)
                all_finite.extend(xs_e)
                all_finite.extend(ys_e)

    if not all_finite:
        fail("values has no finite number.", "Pass a number for at least one element.")

    for name, val in (("label", label), ("unit", unit), ("fmt", fmt)):
        if not isinstance(val, str):
            fail(f"{name} must be text, got {type(val).__name__}.", f"Pass {name}= as a string.")
    if title is not None and not isinstance(title, str):
        fail("title must be text.", "Pass title= as a string.")
    try:
        _fmt(1.5, fmt)
    except (TypeError, ValueError):
        fail(f"fmt={fmt!r} is not a number format.", "Pass a format spec such as '.0f', '.2f' or '.3g'.")
    if isinstance(highlight, str) or not isinstance(highlight, Sequence):
        fail("highlight must be a list of element symbols.", "Pass highlight=['Os', 'C'].")
    for sym in highlight:
        if sym not in _SYMBOLS:
            fail(f"highlight lists {sym!r}, which is not an element symbol.", "Pass element symbols such as 'Os'.")
    hi_set = set(highlight)
    f_block = bool(include_f_block)
    height = as_float(height_mm, "height_mm", positive=True)
    d_lo, d_hi = min(all_finite), max(all_finite)
    lo = as_float(vmin, "vmin") if vmin is not None else d_lo
    hi = as_float(vmax, "vmax") if vmax is not None else d_hi
    if hi < lo or (hi == lo and (vmin is not None and vmax is not None)):
        fail(f"vmin={lo:g} is not below vmax={hi:g}.", "Pass vmin < vmax, or leave them unset for the data range.")
    if hi == lo:
        hi = lo + 1.0
    if log and lo <= 0:
        fail(f"log=True needs values above zero, got {lo:g}.", "Drop zeros (or set them to None), pass vmin above zero, or use log=False.")

    mapped_syms = (
        data
        if resolved_mode == "scalar"
        else (split_data if resolved_mode == "split" else (hist_data if resolved_mode == "hist" else scatter_data))
    )
    hidden = [s for s in mapped_syms if not f_block and _SYMBOLS[s][2] >= 7]

    # Histogram pre-computations when in hist mode
    h_lo, h_hi = (parsed_x_range if parsed_x_range is not None else (d_lo, d_hi))
    if h_hi == h_lo:
        h_lo, h_hi = h_lo - 0.5, h_hi + 0.5
    hist_edges = np.linspace(h_lo, h_hi, n_bins + 1)
    hist_counts: dict[str, np.ndarray] = {}
    global_counts = np.zeros(n_bins, dtype=int)
    hist_stats: dict[str, Any] | None = None

    # Scatter pre-computations when in scatter mode
    sx_arr = np.asarray(all_sx, dtype=float)
    sy_arr = np.asarray(all_sy, dtype=float)
    sx_lo = sx_hi = sy_lo = sy_hi = 0.0
    scatter_stats: dict[str, Any] | None = None
    if resolved_mode == "scatter":
        if parsed_x_range is not None:
            sx_lo, sx_hi = parsed_x_range
        elif parity_line and parsed_y_range is None:
            lo_all, hi_all = float(min(sx_arr.min(), sy_arr.min())), float(max(sx_arr.max(), sy_arr.max()))
            pad = 0.06 * (hi_all - lo_all) if hi_all > lo_all else 0.5
            sx_lo, sx_hi = lo_all - pad, hi_all + pad
        else:
            xmn, xmx = float(sx_arr.min()), float(sx_arr.max())
            pad = 0.06 * (xmx - xmn) if xmx > xmn else 0.5
            sx_lo, sx_hi = xmn - pad, xmx + pad
        if parsed_y_range is not None:
            sy_lo, sy_hi = parsed_y_range
        elif parity_line and parsed_x_range is None:
            sy_lo, sy_hi = sx_lo, sx_hi
        else:
            ymn, ymx = float(sy_arr.min()), float(sy_arr.max())
            pad = 0.06 * (ymx - ymn) if ymx > ymn else 0.5
            sy_lo, sy_hi = ymn - pad, ymx + pad

    # ---- facts ------------------------------------------------------------------------
    u = chem(unit, "plain")
    u_sfx = f" {u}" if u else ""
    lab = chem(label, "plain")
    fact_list: list[Fact] = []
    series_stats: dict[str, dict[str, Any]] = {}
    largest_diff_info: dict[str, Any] | None = None
    clipped: list[str] = []
    top: list[str] = []
    bot: list[str] = []

    if resolved_mode == "scalar":
        top = sorted(s for s, v in data.items() if v == d_hi)
        bot = sorted(s for s, v in data.items() if v == d_lo)
        fact_list = [
            Fact("elements_covered", len(data), method=f"elements with a finite {lab}"),
            Fact("maximum", d_hi, unit, item=", ".join(top),
                 text=f"Highest {lab}: {', '.join(top)} ({_fmt(d_hi, fmt)}{u_sfx})"),
            Fact("minimum", d_lo, unit, item=", ".join(bot),
                 text=f"Lowest {lab}: {', '.join(bot)} ({_fmt(d_lo, fmt)}{u_sfx})"),
        ]  # fmt: skip
        clipped = sorted(s for s, v in data.items() if v < lo or v > hi)
    elif resolved_mode == "split":
        assert s_labels is not None
        split_tag = "/".join(chem(s, "plain") for s in s_labels)
        ctx_sfx = f", {lab}" if lab != "Value" else ""
        fact_list.append(
            Fact("elements_covered", len(split_data), method=f"elements with a finite {lab} in at least one split")
        )
        for k, s_lbl in enumerate(s_labels):
            s_lbl_plain = chem(s_lbl, "plain")
            s_vals = {s: vals[k] for s, vals in split_data.items() if vals[k] is not None}
            if not s_vals:
                series_stats[s_lbl] = {"count": 0, "min": None, "max": None}
                continue
            s_hi_val = max(s_vals.values())
            s_lo_val = min(s_vals.values())
            s_top = sorted(s for s, v in s_vals.items() if v == s_hi_val)
            s_bot = sorted(s for s, v in s_vals.items() if v == s_lo_val)
            series_stats[s_lbl] = {
                "count": len(s_vals),
                "min": (s_bot, s_lo_val),
                "max": (s_top, s_hi_val),
            }
            fact_list.extend(
                [
                    Fact(
                        "elements_covered",
                        len(s_vals),
                        item=f"{s_lbl_plain} ({split_tag}{ctx_sfx})",
                        method=f"elements mapped for {s_lbl_plain}",
                    ),
                    Fact(
                        "maximum",
                        s_hi_val,
                        unit,
                        item=f"{', '.join(s_top)} ({s_lbl_plain}{ctx_sfx})",
                        text=f"Highest {lab} ({s_lbl_plain}): {', '.join(s_top)} ({_fmt(s_hi_val, fmt)}{u_sfx})",
                    ),
                    Fact(
                        "minimum",
                        s_lo_val,
                        unit,
                        item=f"{', '.join(s_bot)} ({s_lbl_plain}{ctx_sfx})",
                        text=f"Lowest {lab} ({s_lbl_plain}): {', '.join(s_bot)} ({_fmt(s_lo_val, fmt)}{u_sfx})",
                    ),
                ]
            )
        diffs: dict[str, float] = {}
        for s, vals in split_data.items():
            fin = [v for v in vals if v is not None]
            if len(fin) >= 2:
                diffs[s] = max(fin) - min(fin)
        if diffs:
            max_diff = max(diffs.values())
            diff_elems = sorted(s for s, d in diffs.items() if math.isclose(d, max_diff, rel_tol=1e-12, abs_tol=1e-12))
            largest_diff_info = {"elements": diff_elems, "difference": max_diff}
            fact_list.append(
                Fact(
                    "largest_split_difference",
                    round(max_diff, 6),
                    unit,
                    item=f"{', '.join(diff_elems)} ({split_tag}{ctx_sfx})",
                    method="largest spread across sub-tiles",
                    text=f"Largest inter-split {lab} difference: {', '.join(diff_elems)} ({_fmt(max_diff, fmt)}{u_sfx})",
                )
            )
        top = sorted(s for s, vals in split_data.items() if any(v is not None and v == d_hi for v in vals))
        bot = sorted(s for s, vals in split_data.items() if any(v is not None and v == d_lo for v in vals))
        clipped = sorted(s for s, vals in split_data.items() if any(v is not None and (v < lo or v > hi) for v in vals))
    elif resolved_mode == "hist":
        for sym, arr in hist_data.items():
            cnt, _ = np.histogram(arr, bins=hist_edges)
            hist_counts[sym] = cnt
        all_arr = np.asarray(all_finite, dtype=float)
        global_counts, _ = np.histogram(all_arr, bins=hist_edges)
        g_med = float(np.median(all_arr))
        q25, q75 = (float(x) for x in np.percentile(all_arr, [25.0, 75.0]))
        g_iqr = q75 - q25
        elem_iqr = {s: float(np.percentile(a, 75.0) - np.percentile(a, 25.0)) for s, a in hist_data.items()}
        elem_rng = {s: float(np.max(a) - np.min(a)) for s, a in hist_data.items()}
        use_iqr = max(elem_iqr.values(), default=0.0) > 0.0
        spread_map = elem_iqr if use_iqr else elem_rng
        max_spread = max(spread_map.values())
        spread_elems = sorted(s for s, v in spread_map.items() if math.isclose(v, max_spread, rel_tol=1e-12, abs_tol=1e-12))
        spread_kind = "IQR" if use_iqr else "range"
        hist_stats = {
            "global_median": g_med,
            "global_iqr": g_iqr,
            "widest_spread": {"elements": spread_elems, "spread": max_spread, "metric": spread_kind},
            "x_range": (h_lo, h_hi),
            "bins": n_bins,
        }
        ctx_item = lab if lab != "Value" else None
        widest_item = f"{', '.join(spread_elems)} ({lab})" if lab != "Value" else ", ".join(spread_elems)
        fact_list = [
            Fact("elements_covered", len(hist_data), method=f"elements with {lab} distributions"),
            Fact(
                "global_median",
                round(g_med, 4),
                unit,
                item=ctx_item,
                method="median across all mapped values",
                text=f"Global median {lab}: {_fmt(g_med, fmt)}{u_sfx}",
            ),
            Fact(
                "global_iqr",
                round(g_iqr, 4),
                unit,
                item=ctx_item,
                method="interquartile range across all mapped values",
                text=f"Global IQR of {lab}: {_fmt(g_iqr, fmt)}{u_sfx}",
            ),
            Fact(
                "widest_spread",
                round(max_spread, 4),
                unit,
                item=widest_item,
                method=f"largest elemental {spread_kind}",
                text=f"Widest-spread element ({lab} {spread_kind}): {', '.join(spread_elems)} ({_fmt(max_spread, fmt)}{u_sfx})",
            ),
        ]
        top = sorted(s for s, a in hist_data.items() if float(np.max(a)) == d_hi)
        bot = sorted(s for s, a in hist_data.items() if float(np.min(a)) == d_lo)
    else:
        n_total_pts = len(sx_arr)
        ctx_item = lab if lab != "Value" else None
        fact_list = [
            Fact("elements_covered", len(scatter_data), method=f"elements with {lab} scatter pairs"),
            Fact("total_points", n_total_pts, item=ctx_item, method="total (x, y) pairs across all mapped elements"),
        ]
        g_r: float | None = None
        if n_total_pts >= 2 and float(np.std(sx_arr)) > 0.0 and float(np.std(sy_arr)) > 0.0:
            g_r = float(np.corrcoef(sx_arr, sy_arr)[0, 1])
            fact_list.append(
                Fact(
                    "global_pearson_r",
                    round(g_r, 4),
                    item=ctx_item,
                    method="pooled Pearson correlation across all mapped points",
                    text=f"Global Pearson r ({lab}): {g_r:.3f}".replace("-", "\N{MINUS SIGN}"),
                )
            )
        g_mae: float | None = None
        if parity_line:
            g_mae = float(np.mean(np.abs(sy_arr - sx_arr)))
            fact_list.append(
                Fact(
                    "global_mae",
                    round(g_mae, 4),
                    unit,
                    item=ctx_item,
                    method="pooled mean absolute error |y − x|",
                    text=f"Global MAE ({lab}): {_fmt(g_mae, fmt)}{u_sfx}",
                )
            )
        elem_r: dict[str, float] = {}
        for sym, (xe, ye) in scatter_data.items():
            if len(xe) >= 2 and float(np.std(xe)) > 0.0 and float(np.std(ye)) > 0.0:
                rv = float(np.corrcoef(xe, ye)[0, 1])
                if math.isfinite(rv):
                    elem_r[sym] = rv
        strong_info = weak_info = None
        if elem_r:
            r_hi = max(elem_r.values())
            r_lo = min(elem_r.values())
            strong_syms = sorted(s for s, v in elem_r.items() if math.isclose(v, r_hi, rel_tol=1e-12, abs_tol=1e-12))
            weak_syms = sorted(s for s, v in elem_r.items() if math.isclose(v, r_lo, rel_tol=1e-12, abs_tol=1e-12))
            strong_info = {"elements": strong_syms, "r": r_hi}
            weak_info = {"elements": weak_syms, "r": r_lo}
            s_sfx = f" ({lab})" if lab != "Value" else ""
            fact_list.append(
                Fact(
                    "strongest_correlation",
                    round(r_hi, 4),
                    item=f"{', '.join(strong_syms)}{s_sfx}",
                    method="highest elemental Pearson r",
                    text=f"Strongest elemental correlation: {', '.join(strong_syms)} (r = {r_hi:.3f})".replace("-", "\N{MINUS SIGN}"),
                )
            )
            if len(elem_r) >= 2:
                fact_list.append(
                    Fact(
                        "weakest_correlation",
                        round(r_lo, 4),
                        item=f"{', '.join(weak_syms)}{s_sfx}",
                        method="lowest elemental Pearson r",
                        text=f"Weakest elemental correlation: {', '.join(weak_syms)} (r = {r_lo:.3f})".replace("-", "\N{MINUS SIGN}"),
                    )
                )
        scatter_stats = {
            "total_points": n_total_pts,
            "global_pearson_r": g_r,
            "global_mae": g_mae,
            "strongest_correlation": strong_info,
            "weakest_correlation": weak_info,
            "x_range": (sx_lo, sx_hi),
            "y_range": (sy_lo, sy_hi),
            "parity_line": bool(parity_line),
        }
        top = sorted(s for s, (xe, ye) in scatter_data.items() if max(float(xe.max()), float(ye.max())) == d_hi)
        bot = sorted(s for s, (xe, ye) in scatter_data.items() if min(float(xe.min()), float(ye.min())) == d_lo)

    if clipped:
        span = f"{_fmt(lo, fmt)} to {_fmt(hi, fmt)}{u_sfx}"
        text = f"{len(clipped)} value(s) outside the colour range {span}: {', '.join(clipped)}"
        fact_list.append(Fact("clipped", len(clipped), item=", ".join(clipped), text=text))
    if hidden:
        fact_list.append(
            Fact("hidden", len(hidden), item=", ".join(hidden),
                 text=f"{len(hidden)} f-block value(s) not drawn (include_f_block=False): {', '.join(hidden)}")
        )

    # ---- drawing ------------------------------------------------------------------------
    def _draw(ax: Axes, m: MatterCtx) -> None:
        ax.set_facecolor(m.theme.background)
        ax.set_axis_off()
        rows_top = 9.0 + _GAP if f_block else 7.0
        ax.set_xlim(_X0, _X1)
        ax.set_ylim(-0.15, rows_top + 0.15)
        ax.set_aspect("equal", adjustable="box")
        m.refit(ax)
        w_mm, h_mm = m.axes_mm(ax)
        pitch = min(w_mm / (_X1 - _X0), h_mm / (rows_top + 0.3))
        cmap = seq_cmap(m, "mintmatter_ptable")
        norm = LogNorm(vmin=lo, vmax=hi) if log else Normalize(vmin=lo, vmax=hi)
        shown = [e for e in ELEMENTS if f_block or e[2] < 7]

        # How much fits in a tile: symbol and value (scalar mode); symbol only; or, when
        # even a symbol at the smallest size overflows its tile, colour only with the
        # highlighted elements named.
        def _widest(pt: float, weight: str) -> float:
            return max(m.text_mm(s, pt, weight) for s, *_ in shown)

        if resolved_mode == "scalar":
            sym_pt, sym_weight = min(m.annot_pt, m.fine_pt + 0.5), "bold"
            val_w = max(m.text_mm(_fmt(v, fmt), m.fine_pt) for v in data.values())
            sep = 0.58 * (sym_pt + m.fine_pt) * PT_TO_MM / pitch
            with_values = _widest(sym_pt, "bold") <= 0.9 * pitch and val_w <= 0.9 * pitch and sep <= 0.52
        else:
            sym_pt, sym_weight = m.fine_pt if resolved_mode in ("hist", "scatter") else m.annot_pt, "bold"
            sep = 0.0
            with_values = False

        if not with_values and resolved_mode not in ("hist", "scatter"):
            sym_pt = m.annot_pt
        if not with_values and _widest(sym_pt, "bold") > 0.88 * pitch:
            sym_pt = m.fine_pt
            if _widest(sym_pt, "bold") > 0.88 * pitch:
                sym_weight = "normal"
        # Symbols only: neighbours in a row may share the gap between tiles, not overlap.
        widths = {sym: m.text_mm(sym, sym_pt, sym_weight) for sym, *_ in shown}
        cells = {(r, c): sym for sym, _z, r, c in shown}
        pair_w = max((widths[a] + widths[cells[(r, c + 1)]]) / 2 for (r, c), a in cells.items() if (r, c + 1) in cells)
        symbols = with_values or (pair_w <= 0.92 * pitch and max(widths.values()) <= 1.05 * pitch)

        for sym, _z, r, c in shown:
            y = _row_y(r, f_block)
            is_hi = sym in hi_set
            if resolved_mode == "scalar":
                has = sym in data
                face_hex = to_hex(cmap(norm(min(max(data[sym], lo), hi)))) if has else to_hex(m.theme.grid)
                ink = pick_contrast_ink(face_hex, m) if has else m.theme.muted
                ax.add_patch(FancyBboxPatch(
                    (c + 0.06, y + 0.06), 0.88, 0.88, boxstyle="round,pad=0,rounding_size=0.1",
                    facecolor=face_hex, edgecolor=m.accent(1) if is_hi else "none",
                    linewidth=m.lw(1.4), alpha=1.0 if has else 0.5, zorder=4 if is_hi else 2,
                ))  # fmt: skip
                if not symbols and not is_hi:
                    continue
                ty = y + (0.5 + 0.5 * sep if (has and with_values) else 0.5)
                weight = sym_weight if has else "normal"
                t = ax.text(c + 0.5, ty, sym, ha="center", va="center", fontsize=sym_pt,
                            fontweight=weight, color=ink, zorder=5)  # fmt: skip
                t._mintfig_heatmap_text = True  # type: ignore[attr-defined]
                if has and with_values:
                    t = ax.text(c + 0.5, y + 0.5 - 0.5 * sep, _fmt(data[sym], fmt), ha="center", va="center",
                                fontsize=m.fine_pt, color=ink, zorder=5)  # fmt: skip
                    t._mintfig_heatmap_text = True  # type: ignore[attr-defined]
            elif resolved_mode == "split":
                assert split_n is not None
                has = sym in split_data
                if not has:
                    ax.add_patch(FancyBboxPatch(
                        (c + 0.06, y + 0.06), 0.88, 0.88, boxstyle="round,pad=0,rounding_size=0.1",
                        facecolor=to_hex(m.theme.grid), edgecolor=m.accent(1) if is_hi else "none",
                        linewidth=m.lw(1.4), alpha=0.5, zorder=4 if is_hi else 2,
                    ))  # fmt: skip
                    if symbols or is_hi:
                        t = ax.text(c + 0.5, y + 0.5, sym, ha="center", va="center", fontsize=sym_pt,
                                    fontweight="normal", color=m.theme.muted, zorder=5)  # fmt: skip
                        t._mintfig_heatmap_text = True  # type: ignore[attr-defined]
                    continue

                tx0, ty0, side = c + 0.06, y + 0.06, 0.88
                clip_box = FancyBboxPatch(
                    (tx0, ty0), side, side, boxstyle="round,pad=0,rounding_size=0.1",
                    facecolor="none", edgecolor="none", zorder=2,
                )
                ax.add_patch(clip_box)
                sub_vals = split_data[sym]
                sub_inks: set[str] = set()
                div_lw = m.lw(0.35 if split_n == 2 else 0.32)
                for poly_pts, sv in zip(_subtile_polys(tx0, ty0, side, split_n), sub_vals, strict=True):
                    if sv is not None:
                        fhex = to_hex(cmap(norm(min(max(sv, lo), hi))))
                        sub_inks.add(pick_contrast_ink(fhex, m))
                        poly = Polygon(
                            poly_pts,
                            closed=True,
                            facecolor=fhex,
                            edgecolor=m.theme.background,
                            linewidth=div_lw,
                            zorder=2,
                        )
                    else:
                        poly = Polygon(
                            poly_pts,
                            closed=True,
                            facecolor=to_hex(m.theme.grid),
                            edgecolor=m.theme.background,
                            linewidth=div_lw,
                            alpha=0.5,
                            zorder=2,
                        )
                    ax.add_patch(poly)
                    poly.set_clip_path(clip_box)
                if is_hi:
                    ax.add_patch(FancyBboxPatch(
                        (tx0, ty0), side, side, boxstyle="round,pad=0,rounding_size=0.1",
                        facecolor="none", edgecolor=m.accent(1), linewidth=m.lw(1.4), zorder=4,
                    ))
                if not symbols and not is_hi:
                    continue
                if len(sub_inks) == 1:
                    ink = next(iter(sub_inks))
                    effects = None
                else:
                    ink = m.theme.ink
                    effects = [withStroke(linewidth=m.lw(1.6), foreground=m.theme.background)]
                t = ax.text(c + 0.5, y + 0.5, sym, ha="center", va="center", fontsize=sym_pt,
                            fontweight=sym_weight, color=ink, zorder=5)  # fmt: skip
                if effects is not None:
                    t.set_path_effects(effects)
                t._mintfig_heatmap_text = True  # type: ignore[attr-defined]
            elif resolved_mode == "hist":
                has = sym in hist_counts
                tx0, ty0, side = c + 0.06, y + 0.06, 0.88
                if not has:
                    ax.add_patch(FancyBboxPatch(
                        (tx0, ty0), side, side, boxstyle="round,pad=0,rounding_size=0.1",
                        facecolor=to_hex(m.theme.grid), edgecolor=m.accent(1) if is_hi else "none",
                        linewidth=m.lw(1.4), alpha=0.45, zorder=4 if is_hi else 2,
                    ))  # fmt: skip
                    if symbols or is_hi:
                        t = ax.text(c + 0.5, y + 0.5, sym, ha="center", va="center", fontsize=sym_pt,
                                    fontweight="normal", color=m.theme.muted, zorder=5)  # fmt: skip
                        t._mintfig_heatmap_text = True  # type: ignore[attr-defined]
                    continue

                clip_box = FancyBboxPatch(
                    (tx0, ty0), side, side, boxstyle="round,pad=0,rounding_size=0.1",
                    facecolor="none", edgecolor="none", zorder=2,
                )
                ax.add_patch(clip_box)
                ax.add_patch(FancyBboxPatch(
                    (tx0, ty0), side, side, boxstyle="round,pad=0,rounding_size=0.1",
                    facecolor=to_hex(m.theme.grid), edgecolor="none",
                    alpha=0.20 if not m.dark else 0.30, zorder=2,
                ))
                show_sym = symbols or is_hi
                hist_h = (0.45 if show_sym else 0.74) * side
                hist_y0 = ty0 + 0.06 * side
                hist_x0 = tx0 + 0.06 * side
                hist_w = 0.88 * side
                bar_col = m.accent(1) if is_hi else m.accent(0)
                poly_pts = _step_hist_poly(hist_x0, hist_y0, hist_w, hist_h, hist_counts[sym])
                if poly_pts:
                    poly = Polygon(poly_pts, closed=True, facecolor=bar_col, edgecolor="none", alpha=0.84, zorder=3)
                    ax.add_patch(poly)
                    poly.set_clip_path(clip_box)
                ax.add_patch(FancyBboxPatch(
                    (tx0, ty0), side, side, boxstyle="round,pad=0,rounding_size=0.1",
                    facecolor="none", edgecolor=m.accent(1) if is_hi else m.theme.grid,
                    linewidth=m.lw(1.4 if is_hi else 0.5), zorder=4 if is_hi else 3.5,
                ))
                if show_sym:
                    t = ax.text(c + 0.5, ty0 + 0.73 * side, sym, ha="center", va="center", fontsize=sym_pt,
                                fontweight=sym_weight, color=m.theme.ink, zorder=5)  # fmt: skip
                    t._mintfig_heatmap_text = True  # type: ignore[attr-defined]
            else:
                has = sym in scatter_data
                tx0, ty0, side = c + 0.06, y + 0.06, 0.88
                if not has:
                    ax.add_patch(FancyBboxPatch(
                        (tx0, ty0), side, side, boxstyle="round,pad=0,rounding_size=0.1",
                        facecolor=to_hex(m.theme.grid), edgecolor=m.accent(1) if is_hi else "none",
                        linewidth=m.lw(1.4), alpha=0.45, zorder=4 if is_hi else 2,
                    ))  # fmt: skip
                    if symbols or is_hi:
                        t = ax.text(c + 0.5, y + 0.5, sym, ha="center", va="center", fontsize=sym_pt,
                                    fontweight="normal", color=m.theme.muted, zorder=5)  # fmt: skip
                        t._mintfig_heatmap_text = True  # type: ignore[attr-defined]
                    continue

                clip_box = FancyBboxPatch(
                    (tx0, ty0), side, side, boxstyle="round,pad=0,rounding_size=0.1",
                    facecolor="none", edgecolor="none", zorder=2,
                )
                ax.add_patch(clip_box)
                ax.add_patch(FancyBboxPatch(
                    (tx0, ty0), side, side, boxstyle="round,pad=0,rounding_size=0.1",
                    facecolor=to_hex(m.theme.grid), edgecolor="none",
                    alpha=0.20 if not m.dark else 0.30, zorder=2,
                ))
                show_sym = symbols or is_hi
                sc_y0 = ty0 + 0.07 * side
                sc_h = (0.48 if show_sym else 0.78) * side
                sc_x0 = tx0 + 0.08 * side
                sc_w = 0.84 * side
                if parity_line:
                    seg = _parity_segment(sc_x0, sc_y0, sc_w, sc_h, sx_lo, sx_hi, sy_lo, sy_hi)
                    if seg is not None:
                        strip = _thin_strip_poly(seg[0], seg[1], half_w=0.016)
                        if strip:
                            p_par = Polygon(strip, closed=True, facecolor=m.theme.muted, edgecolor="none", alpha=0.48, zorder=2.5)
                            ax.add_patch(p_par)
                            p_par.set_clip_path(clip_box)
                xe, ye = scatter_data[sym]
                px = sc_x0 + ((xe - sx_lo) / (sx_hi - sx_lo)) * sc_w
                py = sc_y0 + ((ye - sy_lo) / (sy_hi - sy_lo)) * sc_h
                pt_col = m.accent(1) if is_hi else m.accent(0)
                sc = ax.scatter(
                    px,
                    py,
                    s=m.area(3.8 if pitch >= 6.0 else 2.2),
                    color=pt_col,
                    edgecolors="none",
                    alpha=0.84,
                    zorder=3,
                )
                sc.set_clip_path(clip_box)
                ax.add_patch(FancyBboxPatch(
                    (tx0, ty0), side, side, boxstyle="round,pad=0,rounding_size=0.1",
                    facecolor="none", edgecolor=m.accent(1) if is_hi else m.theme.grid,
                    linewidth=m.lw(1.4 if is_hi else 0.5), zorder=4 if is_hi else 3.5,
                ))
                if show_sym:
                    t = ax.text(c + 0.5, ty0 + 0.74 * side, sym, ha="center", va="center", fontsize=sym_pt,
                                fontweight=sym_weight, color=m.theme.ink, zorder=5)  # fmt: skip
                    t._mintfig_heatmap_text = True  # type: ignore[attr-defined]

        # Key in the empty block above the transition metals (rows 0-2, columns 2-11).
        tick_line = m.tick_pt * PT_TO_MM / pitch
        if resolved_mode == "hist":
            _draw_hist_key(ax, m, global_counts, h_lo, h_hi, fmt, unit, label, rows_top, f_block, pitch, tick_line)
        elif resolved_mode == "scatter":
            _draw_scatter_key(
                ax, m, sx_arr, sy_arr, sx_lo, sx_hi, sy_lo, sy_hi, fmt, x_label, y_label, parity_line, rows_top, f_block, pitch, tick_line
            )
        else:
            if resolved_mode == "scalar":
                bar_h = min(max(0.3, 1.2 / pitch), 0.5)
                bar_y = _row_y(2, f_block) + 0.15 + tick_line * 1.15
            else:
                bar_h = min(max(0.26, 1.05 / pitch), 0.42)
                bar_y = _row_y(2, f_block) + 0.08 + tick_line * 1.08
            x0, bar_w = 2.6, 9.0
            steps = 64
            for i in range(steps):
                ax.add_patch(Rectangle((x0 + bar_w * i / steps, bar_y), bar_w / steps * 1.02, bar_h,
                                       facecolor=cmap((i + 0.5) / steps), edgecolor="none", zorder=3))  # fmt: skip
            marks = [(0.0, lo, "left"), (0.5, lo + 0.5 * (hi - lo), "center"), (1.0, hi, "right")]
            if log:  # the ends, and the powers of ten whose measured labels fit between them
                def label_w(v: float) -> float:
                    return m.text_mm(_fmt(v, fmt), m.tick_pt) / (bar_w * pitch)

                gap = m.text_mm("00", m.tick_pt) / (bar_w * pitch)
                inner, left, right = [], label_w(lo) + gap, 1.0 - label_w(hi) - gap
                for k in range(math.ceil(math.log10(lo)), math.floor(math.log10(hi)) + 1):
                    at, half = float(norm(10.0**k)), label_w(10.0**k) / 2
                    if at - half >= left and at + half <= right:
                        inner.append((at, 10.0**k, "center"))
                        left = at + half + gap
                marks = [marks[0], *inner, marks[2]]
            for frac, at, ha in marks:
                ax.text(x0 + frac * bar_w, bar_y - 0.08, _fmt(at, fmt), ha=ha, va="top",
                        fontsize=m.tick_pt, color=m.theme.ink, zorder=5)  # fmt: skip

            if resolved_mode == "split":
                assert split_n is not None and s_labels is not None
                _draw_split_key(ax, m, cmap, split_n, s_labels, bar_y + bar_h, rows_top, pitch, tick_line)

        if f_block:
            for row, text in ((7, "La–Lu"), (8, "Ac–Lr")):
                if m.text_mm(text, m.tick_pt) <= 2.7 * pitch:
                    ax.text(2.85, _row_y(row, f_block) + 0.5, text, ha="right", va="center",
                            fontsize=m.tick_pt, color=m.theme.muted)  # fmt: skip

    note_parts: list[str] = []
    if resolved_mode == "split":
        assert s_labels is not None
        if split_n == 2:
            note_parts.append(f"split tiles: upper-left {s_labels[0]}, lower-right {s_labels[1]}")
        elif split_n == 4:
            note_parts.append(
                f"quadrants: top-left {s_labels[0]}, top-right {s_labels[1]}, "
                f"bottom-left {s_labels[2]}, bottom-right {s_labels[3]}"
            )
    elif resolved_mode == "hist":
        note_parts.append(f"tile histograms: shared range {_fmt(h_lo, fmt)} to {_fmt(h_hi, fmt)}{u_sfx} ({n_bins} bins)")
        note_parts.append("key: global distribution")
    elif resolved_mode == "scatter":
        axis_desc = f"{y_label} vs {x_label}" if (x_label and y_label) else f"x {_fmt(sx_lo, fmt)}..{_fmt(sx_hi, fmt)}, y {_fmt(sy_lo, fmt)}..{_fmt(sy_hi, fmt)}"
        note_parts.append(f"tile scatter: {axis_desc}")
        if parity_line:
            note_parts.append("diagonal: y = x")
    note_parts.append("grey tiles: no data")
    if hi_set:
        note_parts.append("outlined: highlighted elements")
    if log and resolved_mode in ("scalar", "split"):
        note_parts.append("log colour scale")
    if clipped:
        note_parts.append(f"ramp clipped at {_fmt(lo, fmt)} to {_fmt(hi, fmt)}")
    note = "; ".join(note_parts)

    panel_data: dict[str, Any] = {
        "values": (
            data
            if resolved_mode == "scalar"
            else (split_data if resolved_mode == "split" else (hist_data if resolved_mode == "hist" else scatter_data))
        ),
        "tile_mode": resolved_mode,
        "vmin": lo,
        "vmax": hi,
        "highlight": sorted(hi_set),
        "include_f_block": f_block,
        "clipped": clipped,
        "not_drawn": hidden,
        "maximum": (top, d_hi),
        "minimum": (bot, d_lo),
        "unit": unit,
        "label": label,
        "split_mode": split_n,
        "split_labels": list(s_labels) if s_labels is not None else None,
    }
    if resolved_mode == "split":
        panel_data["series_stats"] = series_stats
        panel_data["largest_split_difference"] = largest_diff_info
    elif resolved_mode == "hist":
        panel_data["hist_stats"] = hist_stats
        panel_data["hist_edges"] = hist_edges
    elif resolved_mode == "scatter":
        panel_data["scatter_stats"] = scatter_stats

    desc = (
        f"Periodic-table heatmap of {lab} for {len(data)} elements"
        if resolved_mode == "scalar"
        else (
            f"Split-tile ({split_n}-way) periodic-table heatmap of {lab} for {len(split_data)} elements"
            if resolved_mode == "split"
            else (
                f"Periodic-table tile histograms of {lab} for {len(hist_data)} elements"
                if resolved_mode == "hist"
                else f"Periodic-table tile scatter plots of {lab} for {len(scatter_data)} elements"
            )
        )
    )

    return matter_panel(
        "periodic_table",
        _draw,
        title=title or f"Periodic table: {label}",
        label=label,
        unit=unit or None,
        # The table has a fixed aspect: never draw it taller than its width needs.
        height_mm=lambda w: min(height, _natural_height(w, f_block)),
        # Squeezed (a figure too tall for its target, as on a slide), the table narrows with its
        # aspect; at 70% of its natural size a tile still holds its symbol and value.
        min_height_mm=lambda w: 0.7 * min(height, _natural_height(w, f_block)),
        describe=desc,
        facts=fact_list,
        measure_note=note,
        data=panel_data,
        stretch=False,
    )
