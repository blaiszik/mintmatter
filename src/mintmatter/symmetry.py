"""Crystallographic symmetry distribution panel: ``matter.spacegroup_bar``."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from mintfig._explain.core import PT_TO_MM

from ._core import (
    CLAIM_ALIASES,
    QUANTITY_LABELS,
    Fact,
    MatterCtx,
    as_float,
    fail,
    matter_kind,
    matter_panel,
)
from ._style import (
    FAR_TIERS,
    NARROW_EM,
    Label,
    LabelPlacer,
    clean_axes,
    draw_label,
    text_arg,
)
from ._text import space_group

__all__ = ["CENTROSYMMETRIC", "CRYSTAL_SYSTEMS", "spacegroup_bar"]

QUANTITY_LABELS.update(
    {
        "total_structures": "Total structures",
        "unique_spacegroups": "Unique space groups",
        "dominant_crystal_system": "Dominant crystal system",
        "dominant_system_share": "Dominant crystal system share",
        "most_frequent_spacegroup": "Most frequent space group",
        "centrosymmetric_fraction": "Centrosymmetric fraction",
    }
)
CLAIM_ALIASES.update(
    {
        "total_structures": ("structures", "total structures", "crystals", "entries"),
        "unique_spacegroups": ("unique space groups", "space groups", "distinct space groups"),
        "dominant_system_share": ("dominant crystal system", "crystal system share", "share"),
        "most_frequent_spacegroup": ("most frequent", "most common", "top space group"),
        "centrosymmetric_fraction": ("centrosymmetric", "inversion symmetry", "centrosymmetric fraction"),
    }
)

#: International Tables Vol. A crystal system ranges: (name, short_name, spg_lo, spg_hi).
CRYSTAL_SYSTEMS: tuple[tuple[str, str, int, int], ...] = (
    ("Triclinic", "Tri", 1, 2),
    ("Monoclinic", "Mono", 3, 15),
    ("Orthorhombic", "Ortho", 16, 74),
    ("Tetragonal", "Tetra", 75, 142),
    ("Trigonal", "Trig", 143, 167),
    ("Hexagonal", "Hex", 168, 194),
    ("Cubic", "Cub", 195, 230),
)

#: All 92 centrosymmetric International Tables space group numbers (Laue classes with inversion).
CENTROSYMMETRIC: frozenset[int] = frozenset(
    {
        2,
        *range(10, 16),
        *range(47, 75),
        *range(83, 89),
        *range(123, 143),
        147,
        148,
        *range(162, 168),
        175,
        176,
        *range(191, 195),
        *range(200, 207),
        *range(221, 231),
    }
)

#: Standard short Hermann-Mauguin symbols for ubiquitous inorganic/organic space groups.
_HM_SYMBOLS: dict[int, str] = {
    1: "P1",
    2: "P-1",
    4: "P2_1",
    5: "C2",
    9: "Cc",
    11: "P2_1/m",
    12: "C2/m",
    14: "P2_1/c",
    15: "C2/c",
    19: "P2_12_12_1",
    26: "Pmc2_1",
    29: "Pca2_1",
    31: "Pmn2_1",
    33: "Pna2_1",
    36: "Cmc2_1",
    38: "Amm2",
    44: "Imm2",
    51: "Pmma",
    55: "Pbam",
    58: "Pnnm",
    59: "Pmmn",
    60: "Pbcn",
    61: "Pbca",
    62: "Pnma",
    63: "Cmcm",
    64: "Cmce",
    65: "Cmmm",
    71: "Immm",
    72: "Ibam",
    74: "Imma",
    82: "I-4",
    87: "I4/m",
    88: "I4_1/a",
    99: "P4mm",
    107: "I4mm",
    113: "P-42_1m",
    119: "I-4m2",
    121: "I-42m",
    122: "I-42d",
    123: "P4/mmm",
    127: "P4/mbm",
    129: "P4/nmm",
    136: "P4_2/mnm",
    139: "I4/mmm",
    140: "I4/mcm",
    141: "I4_1/amd",
    146: "R3",
    148: "R-3",
    152: "P3_121",
    160: "R3m",
    161: "R3c",
    164: "P-3m1",
    166: "R-3m",
    167: "R-3c",
    173: "P6_3",
    176: "P6_3/m",
    186: "P6_3mc",
    187: "P-6m2",
    189: "P-62m",
    191: "P6/mmm",
    193: "P6_3/mcm",
    194: "P6_3/mmc",
    198: "P2_13",
    204: "Im-3",
    205: "Pa-3",
    206: "Ia-3",
    215: "P-43m",
    216: "F-43m",
    217: "I-43m",
    220: "I-43d",
    221: "Pm-3m",
    223: "Pm-3n",
    225: "Fm-3m",
    227: "Fd-3m",
    229: "Im-3m",
    230: "Ia-3d",
}

_HM_TO_NUM: dict[str, int] = {
    sym.replace("_", "").replace(" ", "").lower(): num for num, sym in _HM_SYMBOLS.items()
}

# Colorblind-safe 7-system palettes (Tol/Okabe-Ito editorial muted tones for light & dark themes).
_SYSTEM_COLORS_LIGHT: dict[str, str] = {
    "Triclinic": "#7C5295",
    "Monoclinic": "#3B7A9E",
    "Orthorhombic": "#1F8A70",
    "Tetragonal": "#C88A2B",
    "Trigonal": "#C85A32",
    "Hexagonal": "#A8446C",
    "Cubic": "#2C4D75",
}
_SYSTEM_COLORS_DARK: dict[str, str] = {
    "Triclinic": "#C39CE0",
    "Monoclinic": "#67B7E1",
    "Orthorhombic": "#4ED4B0",
    "Tetragonal": "#F0C35A",
    "Trigonal": "#F08C62",
    "Hexagonal": "#E67DA3",
    "Cubic": "#82A8E8",
}


def _crystal_system(spg: int) -> str:
    for name, _short, lo, hi in CRYSTAL_SYSTEMS:
        if lo <= spg <= hi:
            return name
    return "Cubic"


def _parse_spg(raw: Any, ctx_name: str) -> int:
    if isinstance(raw, bool):
        fail(
            f"{ctx_name} has boolean {raw!r}; expected an International Tables space group number (1–230).",
            "Pass space group numbers from 1 to 230 (e.g. 225 for Fm-3m).",
        )
    if isinstance(raw, (int, np.integer)):
        num = int(raw)
    elif isinstance(raw, (float, np.floating)):
        fval = float(raw)
        if not math.isfinite(fval) or not fval.is_integer():
            fail(
                f"{ctx_name} has non-integer space group {raw!r}.",
                "Pass integer space group numbers from 1 to 230.",
            )
        num = int(fval)
    elif isinstance(raw, str):
        s = raw.strip()
        if s.isdigit():
            num = int(s)
        else:
            key = s.replace("_", "").replace(" ", "").lower()
            if key in _HM_TO_NUM:
                num = _HM_TO_NUM[key]
            else:
                fail(
                    f"{ctx_name} has unrecognised space group {raw!r}.",
                    "Pass International Tables numbers 1–230 (e.g. 62, 166, 225) or standard symbols like 'Fm-3m'.",
                )
    else:
        fail(
            f"{ctx_name} must be an integer space group number (1–230), got {type(raw).__name__}.",
            "Pass space group numbers from 1 to 230.",
        )
    if not 1 <= num <= 230:
        fail(
            f"{ctx_name}={num} is outside the International Tables range 1–230.",
            "Pass space group numbers between 1 (P1) and 230 (Ia-3d).",
        )
    return num


def _fmt_count(val: float) -> str:
    return f"{round(val):,}" if abs(val - round(val)) < 1e-9 else f"{val:.4g}"


def _example_spacegroup_bar() -> dict[str, Any]:
    """Synthetic inorganic crystal dataset (1,000 structures) shaped after ICSD/MP space-group frequencies."""
    return {
        "spacegroups": {
            "2": 58,
            "11": 24,
            "12": 66,
            "14": 98,
            "15": 62,
            "19": 22,
            "33": 14,
            "36": 18,
            "55": 16,
            "62": 112,
            "63": 54,
            "71": 18,
            "87": 12,
            "123": 36,
            "129": 28,
            "136": 22,
            "139": 58,
            "141": 24,
            "148": 16,
            "164": 26,
            "166": 62,
            "167": 20,
            "186": 14,
            "191": 18,
            "194": 54,
            "216": 22,
            "221": 40,
            "225": 68,
            "227": 34,
            "229": 18,
            "230": 10,
        },
        "title": "Synthetic dataset: Pnma and P2_1/c dominate",
    }


@matter_kind("spacegroup_bar", positional=("spacegroups",), example=_example_spacegroup_bar)
def spacegroup_bar(
    spacegroups: Sequence[int | str] | Mapping[int | str, int | float],
    *,
    top_n: int | None = None,
    log_y: bool = False,
    show_systems: bool = True,
    annotate_top: int = 5,
    ylabel: str = "Structure count",
    title: str | None = None,
    height_mm: float = 64.0,
) -> Any:
    """Distribution of crystal structures across the 230 International Tables space groups.

    ``spacegroups`` may be either a sequence of space group numbers ``1–230`` (tallied
    automatically) or a mapping ``{spg_number: count}``. Bars are coloured by the 7 crystal
    systems (Triclinic 1–2, Monoclinic 3–15, Orthorhombic 16–74, Tetragonal 75–142, Trigonal
    143–167, Hexagonal 168–194, Cubic 195–230). Pass ``top_n=`` to show only the ``top_n``
    most frequent space groups as ranked horizontal bars; ``log_y=True`` uses a logarithmic
    count scale.
    """
    counts: dict[int, float] = {}
    if isinstance(spacegroups, Mapping):
        if not spacegroups:
            fail("spacegroups mapping is empty.", "Pass {225: 68, 62: 112, ...} or a list of space group numbers.")
        for k, v in spacegroups.items():
            spg = _parse_spg(k, f"spacegroups key {k!r}")
            cnt = as_float(v, f"spacegroups[{k!r}]", minimum=0.0)
            if cnt > 0.0:
                counts[spg] = counts.get(spg, 0.0) + cnt
    elif isinstance(spacegroups, Sequence) and not isinstance(spacegroups, (str, bytes)):
        if not spacegroups:
            fail("spacegroups sequence is empty.", "Pass at least one space group number in 1–230, e.g. [225, 62, 166].")
        tally = Counter(_parse_spg(item, f"spacegroups[{idx}]") for idx, item in enumerate(spacegroups))
        counts = {spg: float(c) for spg, c in tally.items()}
    else:
        fail(
            f"spacegroups must be a list of space group numbers (1–230) or a {{spg: count}} mapping, got {type(spacegroups).__name__}.",
            "Pass spacegroups=[225, 62, 14, ...] or spacegroups={225: 68, 62: 112}.",
        )

    if not counts:
        fail("spacegroups has no positive counts.", "Pass at least one space group with count > 0.")

    n_top: int | None = None
    if top_n is not None:
        if isinstance(top_n, bool) or not isinstance(top_n, (int, np.integer)) or int(top_n) < 1 or int(top_n) > 230:
            fail(f"top_n must be an integer between 1 and 230, got {top_n!r}.", "Pass top_n=10 or omit top_n=.")
        n_top = int(top_n)

    if isinstance(annotate_top, bool) or not isinstance(annotate_top, (int, np.integer)) or int(annotate_top) < 0:
        fail(f"annotate_top must be a non-negative integer, got {annotate_top!r}.", "Pass annotate_top=5 or 0.")
    n_annot = int(annotate_top)

    y_lab = text_arg(ylabel, "ylabel")
    if title is not None:
        text_arg(title, "title")
    height = as_float(height_mm, "height_mm", positive=True)

    # ---- computed facts ----------------------------------------------------------------
    total = float(sum(counts.values()))
    all_int = all(abs(v - round(v)) < 1e-9 for v in counts.values())
    total_val: int | float = round(total) if all_int else round(total, 2)
    n_unique = len(counts)

    sys_counts: dict[str, float] = {name: 0.0 for name, *_ in CRYSTAL_SYSTEMS}
    for spg, cnt in counts.items():
        sys_counts[_crystal_system(spg)] += cnt
    sys_shares: dict[str, float] = {k: 100.0 * v / total for k, v in sys_counts.items()}

    dom_sys = max(sys_counts, key=lambda k: (sys_counts[k], -next(i for i, s in enumerate(CRYSTAL_SYSTEMS) if s[0] == k)))
    dom_share = round(sys_shares[dom_sys], 1)

    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    top_spg, top_cnt = ranked[0]
    top_cnt_val: int | float = round(top_cnt) if all_int else round(top_cnt, 2)
    top_hm = _HM_SYMBOLS.get(top_spg)
    top_label = f"#{top_spg} ({space_group(top_hm, 'plain')})" if top_hm else f"#{top_spg}"

    centro_total = sum(cnt for spg, cnt in counts.items() if spg in CENTROSYMMETRIC)
    centro_pct = round(100.0 * centro_total / total, 1)

    fact_list: list[Fact] = [
        Fact(
            "total_structures",
            total_val,
            method="sum of space-group counts",
            text=f"Total structures: {_fmt_count(total)}",
        ),
        Fact(
            "unique_spacegroups",
            n_unique,
            method="distinct International Tables space groups represented (out of 230)",
            text=f"{n_unique} unique space groups represented (out of 230)",
        ),
        Fact(
            "dominant_crystal_system",
            dom_sys,
            method="highest aggregate share across the 7 crystal systems",
            text=f"Dominant crystal system: {dom_sys} ({dom_share:.1f}%)",
        ),
        Fact(
            "dominant_system_share",
            dom_share,
            "%",
            item=dom_sys,
            method="percentage of structures in the dominant crystal system",
            text=f"{dom_sys} accounts for {dom_share:.1f}% of structures",
        ),
        Fact(
            "most_frequent_spacegroup",
            top_cnt_val,
            item=top_label,
            method="highest individual space-group count",
            text=f"Most frequent space group: {top_label} with {_fmt_count(top_cnt)} structures",
        ),
        Fact(
            "centrosymmetric_fraction",
            centro_pct,
            "%",
            method="92 centrosymmetric International Tables space groups",
            text=f"Centrosymmetric structures: {centro_pct:.1f}%",
        ),
    ]

    # ---- drawing -----------------------------------------------------------------------
    def _draw(ax: Axes, m: MatterCtx) -> None:
        pal = _SYSTEM_COLORS_DARK if m.dark else _SYSTEM_COLORS_LIGHT
        narrow = m.width_em < NARROW_EM

        if n_top is not None:
            # Ranked horizontal bar chart for the top_n space groups.
            clean_axes(ax, m, grid_x=True, grid_y=False)
            shown_items = ranked[:n_top]
            ys_idx = np.arange(len(shown_items))[::-1]
            vals = np.array([c for _, c in shown_items], dtype=float)
            cols = [pal[_crystal_system(spg)] for spg, _ in shown_items]
            tick_labels = [
                f"{spg} {space_group(_HM_SYMBOLS[spg], 'mathtext')}" if spg in _HM_SYMBOLS else f"#{spg}"
                for spg, _ in shown_items
            ]
            ax.barh(ys_idx, vals, height=0.72, color=cols, edgecolor="none", zorder=3)
            ax.set_yticks(ys_idx)
            ax.set_yticklabels(tick_labels, fontsize=m.tick_pt)
            if log_y:
                ax.set_xscale("log")
                x_min = max(0.5, float(vals.min()) * 0.5)
                x_max = float(vals.max()) * 2.2
                ax.set_xlim(x_min, x_max)
            else:
                ax.set_xlim(0.0, float(vals.max()) * 1.24)
                ax.xaxis.set_major_locator(MaxNLocator(4 if narrow else 5, integer=all_int))
            ax.set_ylim(-0.6, len(shown_items) - 0.4)
            ax.set_xlabel(m.chem(y_lab), fontsize=m.label_pt)
            m.refit(ax)
            w_mm, _ = m.axes_mm(ax)
            x0_, x1_ = ax.get_xlim()
            for y_i, val in zip(ys_idx, vals, strict=True):
                txt = _fmt_count(val)
                if log_y:
                    tx = val * 1.12
                else:
                    tx = val + 0.02 * (x1_ - x0_)
                if m.text_mm(txt, m.fine_pt) < 0.22 * w_mm:
                    ax.text(tx, float(y_i), txt, ha="left", va="center", fontsize=m.fine_pt, color=m.theme.ink, zorder=5)
            return

        # Full International Tables 1–230 view coloured by the 7 crystal systems.
        clean_axes(ax, m, grid_x=False, grid_y=True)
        ax.set_xlim(0.0, 232.0)
        xs = np.array(sorted(counts), dtype=float)
        ys = np.array([counts[int(s)] for s in xs], dtype=float)
        cols = [pal[_crystal_system(int(s))] for s in xs]

        y_max = float(np.max(ys))
        y_min_pos = float(np.min(ys))
        if log_y:
            ax.set_yscale("log")
            y_bot = max(0.5, 0.5 * y_min_pos)
            span_dec = max(1.0, math.log10(max(y_max, 1.0) / y_bot))
            y_top = y_bot * (10.0 ** (span_dec * (1.42 if show_systems else 1.22)))
            ax.set_ylim(y_bot, y_top)
        else:
            ax.set_ylim(0.0, y_max * (1.42 if show_systems else 1.22))
            ax.yaxis.set_major_locator(MaxNLocator(4 if narrow else 5, integer=all_int))

        ax.set_xticks([1, 75, 150, 230] if narrow else [1, 50, 100, 150, 200, 230])
        ax.set_xlabel("Space group number", fontsize=m.label_pt)
        ax.set_ylabel(m.chem(y_lab), fontsize=m.label_pt)
        m.refit(ax)
        w_mm, h_mm = m.axes_mm(ax)

        # Subtle crystal-system background bands.
        for name, _short, lo_s, hi_s in CRYSTAL_SYSTEMS:
            ax.axvspan(
                lo_s - 0.5,
                hi_s + 0.5,
                facecolor=pal[name],
                edgecolor="none",
                alpha=0.09 if m.dark else 0.06,
                zorder=0.5,
            )

        bar_w = 1.6 if narrow else 1.4
        ax.bar(xs, ys, width=bar_w, color=cols, edgecolor="none", zorder=3)

        # Crystal-system span brackets + percentage labels in the reserved top band.
        band_box_bottom_y_frac = 0.84
        bracket_boxes_mm: list[tuple[float, float, float, float]] = []
        k_mm = 25.4 / float(ax.figure.dpi)
        bb_ax = ax.get_window_extent()
        ax_x0_mm, ax_y0_mm = bb_ax.x0 * k_mm, bb_ax.y0 * k_mm

        if show_systems:
            trans = ax.get_xaxis_transform()
            lbl_pt = m.fine_pt
            line_h_mm = lbl_pt * PT_TO_MM * 1.22
            two_line_ok = (0.14 * h_mm) >= (2.0 * line_h_mm + 0.6)
            y_bar = 0.845 if two_line_ok else 0.885
            y_txt = y_bar + 0.022
            band_box_bottom_y_frac = y_bar - 0.02

            # Reserve bracket bars + try placing labels for systems that fit cleanly.
            placed_x: list[tuple[float, float]] = []
            placed_names: set[str] = set()
            # Prioritize wider / higher-share systems first so they never get crowded out.
            sys_order = sorted(CRYSTAL_SYSTEMS, key=lambda s: -(s[3] - s[2] + 1))
            for name, short, lo_s, hi_s in CRYSTAL_SYSTEMS:
                ax.add_patch(
                    Rectangle(
                        (lo_s - 0.5, y_bar),
                        hi_s - lo_s + 1.0,
                        0.012,
                        transform=trans,
                        facecolor=pal[name],
                        edgecolor="none",
                        alpha=0.9,
                        zorder=4,
                    )
                )

            # Check if narrow left-side systems (Triclinic 1-2, Monoclinic 3-15) need a compact
            # stacked left-aligned callout at x=1 so all 7 crystal systems visibly sum to 100%.
            left_narrow = [
                (name, short, sys_shares[name])
                for name, short, _lo, _hi in CRYSTAL_SYSTEMS[:2]
                if sys_counts[name] > 0
            ]
            left_block_w_mm = 0.0
            left_lines: list[tuple[str, str]] = []
            if left_narrow:
                mono_span_mm = (15 - 3 + 1.0) / 232.0 * w_mm
                tri_span_mm = (2 - 1 + 1.0) / 232.0 * w_mm
                # Triclinic (2/232 of axis) almost never fits its own span; combine narrow left systems
                # into a crisp left-aligned block right above spans 1-15 whenever they can't fit solo.
                need_left_block = any(
                    m.text_mm(f"{pct:.0f}%", lbl_pt) + 0.8 > (tri_span_mm if nm == "Triclinic" else mono_span_mm)
                    for nm, _sh, pct in left_narrow
                )
                if need_left_block:
                    if two_line_ok:
                        left_lines = [(f"{sh} {pct:.0f}%", pal[nm]) for nm, sh, pct in left_narrow]
                        left_block_w_mm = max(m.text_mm(txt, lbl_pt) for txt, _ in left_lines)
                    else:
                        joined = ", ".join(f"{sh} {pct:.0f}%" for _nm, sh, pct in left_narrow)
                        left_lines = [(joined, m.theme.ink)]
                        left_block_w_mm = m.text_mm(joined, lbl_pt)

            # Place the wide crystal systems (Orthorhombic..Cubic, plus Mono/Tri if not bundled).
            bundled_names = {nm for nm, _, _ in left_narrow} if left_lines else set()
            left_reserve_x = ax_x0_mm + left_block_w_mm + 1.2 if left_lines else ax_x0_mm
            for name, short, lo_s, hi_s in sys_order:
                if name in bundled_names:
                    continue
                span_mm = (hi_s - lo_s + 1.0) / 232.0 * w_mm
                pct = sys_shares[name]
                mid_x = 0.5 * (lo_s + hi_s)
                cands = (
                    [f"{name}\n{pct:.0f}%", f"{short}\n{pct:.0f}%", f"{short} {pct:.0f}%", f"{pct:.0f}%"]
                    if two_line_ok
                    else [f"{name} {pct:.0f}%", f"{short} {pct:.0f}%", f"{pct:.0f}%"]
                )
                chosen: str | None = None
                chosen_w = 0.0
                chosen_x = mid_x
                lo_mm = ax_x0_mm + ((lo_s - 0.5) / 232.0) * w_mm
                hi_mm = ax_x0_mm + ((hi_s + 0.5) / 232.0) * w_mm
                for cand in cands:
                    cw = max(m.text_mm(ln, lbl_pt) for ln in cand.split("\n"))
                    if cw + 0.8 > span_mm:
                        continue
                    cx_mm = ax_x0_mm + (mid_x / 232.0) * w_mm
                    # If Orthorhombic's centered box would brush the bundled Tri/Mono block,
                    # shift it slightly right while staying strictly inside its own span [lo_s, hi_s].
                    min_cx = max(lo_mm + 0.5 * cw + 0.3, left_reserve_x + 0.5 * cw + 0.3 if name == "Orthorhombic" else ax_x0_mm + 0.5 * cw + 0.2)
                    max_cx = min(hi_mm - 0.5 * cw - 0.3, ax_x0_mm + w_mm - 0.5 * cw - 0.2)
                    if min_cx > max_cx:
                        continue
                    cx_use = min(max(cx_mm, min_cx), max_cx)
                    x_l, x_r = cx_use - 0.5 * cw - 0.4, cx_use + 0.5 * cw + 0.4
                    if not any(x_l < pr and pl < x_r for pl, pr in placed_x):
                        chosen, chosen_w = cand, cw
                        chosen_x = (cx_use - ax_x0_mm) / w_mm * 232.0
                        placed_x.append((x_l, x_r))
                        placed_names.add(name)
                        break
                if chosen is not None:
                    ax.text(
                        chosen_x,
                        y_txt,
                        chosen,
                        transform=trans,
                        ha="center",
                        va="bottom",
                        fontsize=lbl_pt,
                        color=m.ctx.text_color(pal[name]),
                        linespacing=1.05,
                        zorder=6,
                    )
                    n_lines = chosen.count("\n") + 1
                    cx_use = ax_x0_mm + (chosen_x / 232.0) * w_mm
                    by0 = ax_y0_mm + y_txt * h_mm
                    bracket_boxes_mm.append(
                        (cx_use - 0.5 * chosen_w - 0.3, by0 - 0.3, cx_use + 0.5 * chosen_w + 0.3, by0 + n_lines * line_h_mm + 0.3)
                    )

            # Now draw the bundled narrow left-side systems (Triclinic / Monoclinic) if clear.
            if left_lines:
                lx0 = ax_x0_mm + 0.4
                lx1 = lx0 + left_block_w_mm + 0.5
                if lx1 <= ax_x0_mm + w_mm - 0.2 and not any(lx0 < pr and pl < lx1 for pl, pr in placed_x):
                    by0 = ax_y0_mm + y_txt * h_mm
                    step_frac = (line_h_mm * 0.92) / max(h_mm, 1e-6)
                    # Draw bottom-to-top so Triclinic sits on top and Monoclinic right underneath it.
                    for rev_i, (l_txt, l_col) in enumerate(reversed(left_lines)):
                        ax.text(
                            1.0,
                            y_txt + rev_i * step_frac,
                            l_txt,
                            transform=trans,
                            ha="left",
                            va="bottom",
                            fontsize=lbl_pt,
                            color=m.ctx.text_color(l_col),
                            zorder=6,
                        )
                    placed_x.append((lx0, lx1))
                    placed_names.update(bundled_names)
                    bracket_boxes_mm.append(
                        (lx0 - 0.3, by0 - 0.3, lx1 + 0.3, by0 + len(left_lines) * line_h_mm + 0.3)
                    )

        # Annotate top-k space groups using LabelPlacer (avoiding bars & top crystal-system band).
        eff_annot = min(n_annot, 3 if narrow else n_annot, len(ranked))
        if eff_annot > 0:
            place = LabelPlacer(ax, m, m.fine_pt, margin_mm=0.5)
            for bx in bracket_boxes_mm:
                place.add_box_mm(bx)
            # Reserve the top crystal-system band across the whole width so bar labels stay below it.
            if show_systems:
                place.add_box_mm(
                    (ax_x0_mm, ax_y0_mm + band_box_bottom_y_frac * h_mm, ax_x0_mm + w_mm, ax_y0_mm + h_mm)
                )
            for spg_x, cnt_y in zip(xs, ys, strict=True):
                y_start = float(ax.get_ylim()[0])
                place.add_line([float(spg_x), float(spg_x)], [y_start, float(cnt_y)], max(0.3, 0.5 * bar_w / 232.0 * w_mm))

            for spg, cnt in ranked[:eff_annot]:
                hm = _HM_SYMBOLS.get(spg)
                if hm and not narrow:
                    lbl_txt = f"{spg} {space_group(hm, 'mathtext')}"
                else:
                    lbl_txt = f"{spg}"
                col = m.ctx.text_color(pal[_crystal_system(spg)])
                spot = place.place(
                    Label(
                        float(spg),
                        float(cnt),
                        lbl_txt,
                        col,
                        "bold",
                        ("above", "above_right", "above_left", "right_up", "left_up"),
                        1.0,
                        optional=True,
                        leaders=True,
                    ),
                    tiers=FAR_TIERS,
                )
                if spot is not None and spot.clear:
                    draw_label(ax, m, spot, m.fine_pt, shrink_pt=1.2)

    narrow_left_note = ", ".join(
        f"{short} {sys_shares[name]:.0f}%" for name, short, *_ in CRYSTAL_SYSTEMS[:2] if sys_counts[name] > 0
    )
    note_parts = [f"coloured by crystal system ({narrow_left_note})" if narrow_left_note else "coloured by crystal system"]
    note_parts.append(f"{centro_pct:.1f}% centrosymmetric")
    if log_y:
        note_parts.append("log scale")

    panel_data = {
        "counts": dict(sorted(counts.items())),
        "total_structures": total_val,
        "unique_spacegroups": n_unique,
        "system_counts": sys_counts,
        "system_shares": sys_shares,
        "dominant_crystal_system": dom_sys,
        "most_frequent_spacegroup": (top_spg, top_cnt_val),
        "centrosymmetric_fraction": centro_pct,
        "top_n": n_top,
        "log_y": bool(log_y),
    }

    return matter_panel(
        "spacegroup_bar",
        _draw,
        title=title or "Space group distribution",
        label=y_lab,
        height_mm=height,
        describe=f"Space group distribution of {_fmt_count(total)} structures across {n_unique} space groups",
        facts=fact_list,
        measure_note="; ".join(note_parts),
        data=panel_data,
        stretch=True,
    )
