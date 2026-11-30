"""Periodic-table heatmap of an elemental property: ``matter.periodic_table``."""

from __future__ import annotations

import difflib
import math
from collections.abc import Mapping, Sequence
from typing import Any

from matplotlib.axes import Axes
from matplotlib.colors import Normalize, to_hex
from matplotlib.patches import FancyBboxPatch, Rectangle
from mintfig._explain.core import PT_TO_MM

from ._core import QUANTITY_LABELS, Fact, MatterCtx, as_float, fail, matter_kind, matter_panel
from ._style import pick_contrast_ink, seq_cmap
from ._text import chem

__all__ = ["ELEMENTS", "periodic_table"]

QUANTITY_LABELS.update({"elements_covered": "Elements mapped", "maximum": "Highest value", "minimum": "Lowest value"})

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


@matter_kind("periodic_table", positional=("values",), example=_example_periodic_table)
def periodic_table(
    values: Mapping[str, float],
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
) -> Any:
    """An 18-column periodic table coloured by one value per element.

    ``values`` maps element symbols to numbers (NaN: no data, drawn grey). The colour
    ramp spans ``vmin`` to ``vmax`` (default: the data range); values outside it are
    drawn at the end colour and counted in the facts. Values are printed in the tiles
    when they fit the column width; otherwise the tiles show symbols only.
    ``height_mm`` is a maximum: the panel is no taller than the table needs.
    """
    if not isinstance(values, Mapping):
        fail(
            f"values must map element symbols to numbers, got {type(values).__name__}.",
            "Pass values={'Fe': 170, 'Os': 462, ...}.",
        )
    if not values:
        fail("values is empty.", "Pass at least one element: values={'Fe': 170}.")
    known = list(_SYMBOLS)
    data: dict[str, float] = {}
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
        val = raw if isinstance(raw, float) and math.isnan(raw) else as_float(raw, f"values[{key!r}]")
        if not math.isnan(val):
            data[sym] = float(val)
    if not data:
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
    d_lo, d_hi = min(data.values()), max(data.values())
    lo = as_float(vmin, "vmin") if vmin is not None else d_lo
    hi = as_float(vmax, "vmax") if vmax is not None else d_hi
    if hi < lo or (hi == lo and (vmin is not None and vmax is not None)):
        fail(f"vmin={lo:g} is not below vmax={hi:g}.", "Pass vmin < vmax, or leave them unset for the data range.")
    if hi == lo:
        hi = lo + 1.0
    hidden = [s for s in data if not f_block and _SYMBOLS[s][2] >= 7]

    # ---- facts ------------------------------------------------------------------------
    u = chem(unit, "plain")
    u_sfx = f" {u}" if u else ""
    lab = chem(label, "plain")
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
        norm = Normalize(vmin=lo, vmax=hi)
        shown = [e for e in ELEMENTS if f_block or e[2] < 7]

        # How much fits in a tile: symbol and value; symbol only; or, when even a
        # symbol at the smallest size overflows its tile, colour only with the
        # highlighted elements named.
        def _widest(pt: float, weight: str) -> float:
            return max(m.text_mm(s, pt, weight) for s, *_ in shown)

        # With values in the tiles, the symbol is set just above the value size.
        sym_pt, sym_weight = min(m.annot_pt, m.fine_pt + 0.5), "bold"
        val_w = max(m.text_mm(_fmt(v, fmt), m.fine_pt) for v in data.values())
        # Centre-to-centre distance (tile units) that keeps the two lines' boxes apart.
        sep = 0.58 * (sym_pt + m.fine_pt) * PT_TO_MM / pitch
        with_values = _widest(sym_pt, "bold") <= 0.9 * pitch and val_w <= 0.9 * pitch and sep <= 0.52
        if not with_values:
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
            has = sym in data
            face_hex = to_hex(cmap(norm(min(max(data[sym], lo), hi)))) if has else to_hex(m.theme.grid)
            ink = pick_contrast_ink(face_hex, m) if has else m.theme.muted
            is_hi = sym in hi_set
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

        # Colour bar in the empty block above the transition metals (rows 1-2, columns
        # 2-11); the header already names the quantity and unit.
        tick_line = m.tick_pt * PT_TO_MM / pitch
        bar_h = min(max(0.3, 1.2 / pitch), 0.5)
        bar_y = _row_y(2, f_block) + 0.15 + tick_line * 1.15
        x0, bar_w = 2.6, 9.0
        steps = 64
        for i in range(steps):
            ax.add_patch(Rectangle((x0 + bar_w * i / steps, bar_y), bar_w / steps * 1.02, bar_h,
                                   facecolor=cmap((i + 0.5) / steps), edgecolor="none", zorder=3))  # fmt: skip
        for frac, ha in ((0.0, "left"), (0.5, "center"), (1.0, "right")):
            ax.text(x0 + frac * bar_w, bar_y - 0.08, _fmt(lo + frac * (hi - lo), fmt), ha=ha, va="top",
                    fontsize=m.tick_pt, color=m.theme.ink, zorder=5)  # fmt: skip

        if f_block:
            for row, text in ((7, "La–Lu"), (8, "Ac–Lr")):
                if m.text_mm(text, m.tick_pt) <= 2.7 * pitch:
                    ax.text(2.85, _row_y(row, f_block) + 0.5, text, ha="right", va="center",
                            fontsize=m.tick_pt, color=m.theme.muted)  # fmt: skip

    note = "grey tiles: no data"
    if hi_set:
        note += "; outlined: highlighted elements"
    if clipped:
        note += f"; ramp clipped at {_fmt(lo, fmt)} to {_fmt(hi, fmt)}"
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
        describe=f"Periodic-table heatmap of {lab} for {len(data)} elements",
        facts=fact_list,
        measure_note=note,
        data={
            "values": data,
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
        },
        stretch=False,
    )
