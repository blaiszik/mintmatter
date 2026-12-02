"""Cumulative error distribution (ECDF) panel: ``matter.cumulative_error``."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.ticker import MaxNLocator
from mintfig._explain.core import PT_TO_MM

from ._core import (
    CLAIM_ALIASES,
    QUANTITY_LABELS,
    Fact,
    MatterCtx,
    as_1d,
    as_float,
    fail,
    matter_kind,
    matter_panel,
)
from ._style import (
    NARROW_EM,
    Label,
    LabelPlacer,
    clean_axes,
    draw_label,
    text_arg,
)
from ._text import chem

__all__ = ["cumulative_error"]

QUANTITY_LABELS.update(
    {
        "median_error": "Median error",
        "p90_error": "90th-percentile error",
        "p95_error": "95th-percentile error",
        "fraction_within_threshold": "Predictions within threshold",
        "best_model": "Best model (lowest MAE)",
    }
)
CLAIM_ALIASES.update(
    {
        "median_error": ("median error", "median absolute error", "MdAE", "p50"),
        "p90_error": ("90th percentile", "P90", "p90"),
        "p95_error": ("95th percentile", "P95", "p95"),
        "fraction_within_threshold": ("within threshold", "within target", "within chemical accuracy", "below threshold"),
        "best_model": ("best model", "lowest MAE", "most accurate"),
    }
)


def _fmt_num(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}g}".replace("-", "\N{MINUS SIGN}")


def _series_color(m: MatterCtx, idx: int) -> str:
    cols = list(m.theme.series_colors or ()) + list(m.theme.accent_colors or ())
    if not cols:
        return m.accent(idx)
    return cols[idx % len(cols)]


def _example_cumulative_error() -> dict[str, Any]:
    """Synthetic formation-energy absolute errors (eV/atom) for four MLIP models."""
    rng = np.random.default_rng(42)
    n = 120
    return {
        "errors": {
            "MACE": np.round(rng.gamma(1.6, 0.015, n), 4).tolist(),
            "SevenNet": np.round(rng.gamma(1.7, 0.020, n), 4).tolist(),
            "CHGNet": np.round(rng.gamma(1.8, 0.027, n), 4).tolist(),
            "M3GNet": np.round(rng.gamma(1.9, 0.036, n), 4).tolist(),
        },
        "unit": "eV/atom",
        "threshold": 0.043,
        "threshold_label": "1 kcal/mol",
        "highlight": "MACE",
        "max_error": 0.16,
        "title": "Synthetic MLIPs: MACE reaches 1 kcal/mol on most structures",
    }


@matter_kind("cumulative_error", positional=("errors",), example=_example_cumulative_error)
def cumulative_error(
    errors: Mapping[str, Sequence[float]] | Sequence[float],
    *,
    absolute: bool = True,
    unit: str = "eV/atom",
    threshold: float | None = None,
    threshold_label: str = "target",
    highlight: str | None = None,
    max_error: float | None = None,
    log_x: bool = False,
    title: str | None = None,
    height_mm: float = 64.0,
) -> Any:
    """Cumulative error distribution (ECDF) comparing one or more models.

    ``errors`` maps model names to 1-D sequences of errors (or takes a single 1-D sequence).
    When ``absolute=True`` (default), absolute errors ``|e|`` are plotted so curves show the
    percentage of predictions with ``|error| <= x``. Set ``absolute=False`` to plot signed
    cumulative residuals. ``threshold`` draws a vertical reference line (e.g. chemical
    accuracy ``0.043`` eV/atom) and reports each model's percentage within threshold.
    """
    raw_series: dict[str, np.ndarray] = {}
    if isinstance(errors, Mapping):
        if not errors:
            fail("errors mapping is empty.", "Pass errors={'MACE': [0.01, 0.02, ...], ...} or a 1-D list of errors.")
        for key, raw in errors.items():
            if not isinstance(key, str) or not key.strip():
                fail(f"errors key {key!r} must be a non-empty model name.", "Pass string keys such as 'MACE', 'CHGNet'.")
            arr = as_1d(raw, f"errors[{key!r}]", min_len=2, allow_nan=True)
            fin = arr[np.isfinite(arr)]
            if len(fin) < 2:
                fail(f"errors[{key!r}] has fewer than 2 finite values.", "Pass at least 2 finite error values per model.")
            raw_series[key.strip()] = fin
    elif isinstance(errors, Sequence) and not isinstance(errors, (str, bytes)):
        arr = as_1d(errors, "errors", min_len=2, allow_nan=True)
        fin = arr[np.isfinite(arr)]
        if len(fin) < 2:
            fail("errors has fewer than 2 finite values.", "Pass at least 2 finite error values.")
        raw_series["Model"] = fin
    else:
        fail(
            f"errors must be a mapping of model names to error arrays or a 1-D sequence, got {type(errors).__name__}.",
            "Pass errors={'MACE': [0.01, 0.03, ...]} or errors=[0.01, 0.03, ...].",
        )

    use_abs = bool(absolute)
    use_log_x = bool(log_x)
    if use_log_x and not use_abs:
        fail(
            "log_x=True requires absolute=True (non-negative errors).",
            "Set absolute=True for a logarithmic error axis, or set log_x=False for signed residuals.",
        )

    unit_clean = text_arg(unit, "unit", empty_ok=True)
    thr_lbl = text_arg(threshold_label, "threshold_label")
    thr: float | None = None
    if threshold is not None:
        thr = as_float(threshold, "threshold", positive=use_abs)
    if highlight is not None and (not isinstance(highlight, str) or highlight not in raw_series):
        fail(
            f"highlight={highlight!r} is not one of the model names.",
            f"Use one of: {', '.join(raw_series)}.",
        )
    x_cap: float | None = None
    if max_error is not None:
        x_cap = as_float(max_error, "max_error", positive=use_abs)
    if title is not None:
        text_arg(title, "title")
    height = as_float(height_mm, "height_mm", positive=True)

    # Transform series & compute per-model statistics ordered by ascending MAE.
    series: dict[str, np.ndarray] = {
        name: np.sort(np.abs(arr) if use_abs else arr) for name, arr in raw_series.items()
    }
    stats: dict[str, dict[str, Any]] = {}
    for name, raw_arr in raw_series.items():
        vals = series[name]
        mae = float(np.mean(np.abs(raw_arr)))
        med = float(np.median(vals))
        p90 = float(np.percentile(vals, 90.0))
        p95 = float(np.percentile(vals, 95.0))
        within_pct: float | None = None
        if thr is not None:
            within_pct = 100.0 * float(np.mean(vals <= thr) if use_abs else np.mean(np.abs(vals) <= abs(thr)))
        stats[name] = {
            "n": len(vals),
            "mae": mae,
            "median_error": med,
            "p90_error": p90,
            "p95_error": p95,
            "fraction_within_threshold": within_pct,
        }

    ordered_names = sorted(series, key=lambda k: (stats[k]["mae"], k))
    best_name = ordered_names[0]

    # Determine x-axis display range.
    all_vals = np.concatenate(list(series.values()))
    if use_abs:
        if x_cap is not None:
            x_cut = x_cap
        else:
            p98 = float(np.percentile(all_vals, 98.0))
            vmax_all = float(all_vals.max())
            x_cut = p98 if p98 > 0 and vmax_all > 1.8 * p98 else vmax_all
            if thr is not None:
                x_cut = max(x_cut, thr * 1.45)
        if x_cut <= 0.0:
            x_cut = 1.0
        pos_vals = all_vals[all_vals > 0]
        x_lo = (max(float(pos_vals.min()) * 0.5, x_cut * 1e-3) if len(pos_vals) else 1e-4) if use_log_x else 0.0
        if use_log_x and x_lo >= x_cut:
            x_lo = x_cut * 0.1
    else:
        lo_raw, hi_raw = float(all_vals.min()), float(all_vals.max())
        span = max(hi_raw - lo_raw, 1e-6)
        x_lo = lo_raw - 0.04 * span
        x_cut = x_cap if x_cap is not None else hi_raw
        if x_cut <= x_lo:
            fail(
                f"max_error={x_cut:g} is not above the minimum residual {lo_raw:g}.",
                "Pass max_error larger than the minimum residual, or omit max_error=.",
            )

    # ---- facts ------------------------------------------------------------------------
    u_plain = chem(unit_clean, "plain")
    u_sfx = f" {u_plain}" if u_plain else ""
    fact_list: list[Fact] = []
    if len(ordered_names) >= 2:
        fact_list.append(
            Fact(
                "best_model",
                best_name,
                method="lowest MAE",
                text=f"Lowest MAE: {best_name} ({_fmt_num(stats[best_name]['mae'])}{u_sfx})",
            )
        )
    for name in ordered_names:
        st = stats[name]
        fact_list.extend(
            [
                Fact("mae", round(st["mae"], 4), unit_clean, item=name, method="mean absolute error"),
                Fact(
                    "median_error",
                    round(st["median_error"], 4),
                    unit_clean,
                    item=name,
                    method="median absolute error" if use_abs else "median signed residual",
                ),
                Fact("p90_error", round(st["p90_error"], 4), unit_clean, item=name, method="90th percentile"),
                Fact("p95_error", round(st["p95_error"], 4), unit_clean, item=name, method="95th percentile"),
            ]
        )
        if thr is not None and st["fraction_within_threshold"] is not None:
            pct = round(st["fraction_within_threshold"], 1)
            fact_list.append(
                Fact(
                    "fraction_within_threshold",
                    pct,
                    "%",
                    item=name,
                    method=f"within {_fmt_num(thr)}{u_sfx} ({thr_lbl})",
                    text=f"{name}: {pct:.1f}% within {_fmt_num(thr)}{u_sfx} ({thr_lbl})",
                )
            )

    # ---- drawing -----------------------------------------------------------------------
    def _draw(ax: Axes, m: MatterCtx) -> None:
        clean_axes(ax, m, grid_x=True, grid_y=True)
        narrow = m.width_em < NARROW_EM

        # Reserve right-hand open strip inside axes for direct end-of-curve labels.
        multi = len(ordered_names) > 1
        thr_in_view = thr is not None and x_lo < thr <= x_cut
        if use_log_x:
            ax.set_xscale("log")
            dec = max(0.8, math.log10(x_cut / max(x_lo, 1e-12)))
            x_lim_lo = x_lo
            x_lim_hi = x_cut * (10.0 ** (dec * (0.44 if narrow else 0.34))) if multi else x_cut * 1.15
        else:
            span_x = max(x_cut - x_lo, 1e-9)
            x_lim_lo = x_lo - 0.025 * span_x
            right_frac = (0.42 if narrow else (0.34 if thr_in_view else 0.28)) if multi else 0.04
            x_lim_hi = x_cut + span_x * right_frac

        ax.set_xlim(x_lim_lo, x_lim_hi)
        ax.set_ylim(-2.0, 105.0)
        if not use_log_x:
            ax.xaxis.set_major_locator(MaxNLocator(4 if narrow else 5))
            ax.set_xticks([t for t in ax.get_xticks() if x_lo - 1e-9 <= t <= x_cut + 1e-9])
        ax.set_yticks([0, 25, 50, 75, 100])

        x_base = "Absolute error" if use_abs else "Signed residual"
        ax.set_xlabel(m.chem(f"{x_base} ({unit_clean})" if unit_clean else x_base), fontsize=m.label_pt)
        ax.set_ylabel("Cumulative share (%)", fontsize=m.label_pt)
        m.refit(ax)
        w_mm, h_mm = m.axes_mm(ax)

        # Colour assignment: highlighted model gets accent(0), others distinct muted/series colours.
        col_map: dict[str, str] = {}
        other_i = 0
        for name in ordered_names:
            if highlight is not None:
                if name == highlight:
                    col_map[name] = m.accent(0)
                else:
                    c = _series_color(m, other_i + 1)
                    if c == m.accent(0):
                        other_i += 1
                        c = _series_color(m, other_i + 1)
                    col_map[name] = c
                    other_i += 1
            else:
                col_map[name] = _series_color(m, other_i)
                other_i += 1

        # Draw threshold vertical reference line.
        if thr_in_view:
            assert thr is not None
            ax.axvline(thr, color=m.theme.muted, lw=m.lw(0.95), ls=(0, (3.5, 2.2)), zorder=2.5)
        if not use_abs and x_lo < 0.0 < x_cut:
            ax.axvline(0.0, color=m.theme.axis, lw=m.lw(0.75), ls=":", zorder=2)

        # Draw step ECDF curves clipped cleanly at x_cut and record right-hand endpoints.
        endpoints: list[tuple[str, float, str]] = []
        drawn_curves: list[tuple[np.ndarray, np.ndarray]] = []
        for name in ordered_names:
            vals = series[name]
            n = len(vals)
            y_full = 100.0 * np.arange(1, n + 1, dtype=float) / n
            mask = (vals >= x_lo) & (vals <= x_cut)
            xs_c = vals[mask]
            ys_c = y_full[mask]
            # Start cleanly from x_lo
            y_start = 100.0 * float(np.sum(vals < x_lo)) / n
            y_end = 100.0 * float(np.sum(vals <= x_cut)) / n
            xs_plot = np.concatenate([[x_lo], xs_c, [x_cut]])
            ys_plot = np.concatenate([[y_start], ys_c, [y_end]])

            is_hi = name == highlight or (highlight is None and len(ordered_names) == 1)
            lw = m.lw(1.85 if is_hi else 1.25)
            alpha = 1.0 if (highlight is None or is_hi) else 0.85
            z = 5 if is_hi else 3.5
            col = col_map[name]
            ax.step(xs_plot, ys_plot, where="post", color=col, lw=lw, alpha=alpha, zorder=z)
            drawn_curves.append((xs_plot, ys_plot))

            # Crisp terminal marker at x_cut
            if multi:
                ax.plot(
                    [x_cut],
                    [y_end],
                    "o",
                    ms=m.ms(4.5 if is_hi else 3.8),
                    color=col,
                    mec=m.theme.background,
                    mew=m.lw(0.6),
                    zorder=z + 1,
                )
            endpoints.append((name, y_end, col))

            if thr_in_view:
                assert thr is not None
                y_thr = 100.0 * float(np.sum(vals <= thr)) / n
                ax.plot(
                    [thr],
                    [y_thr],
                    "o",
                    ms=m.ms(4.8 if is_hi else 4.0),
                    color=col,
                    mec=m.theme.background,
                    mew=m.lw(0.7),
                    zorder=6.5 if is_hi else 6,
                )

        # Place direct end-of-curve labels cleanly in the open right strip [x_cut, x_lim_hi].
        lbl_pt = m.fine_pt if narrow else m.annot_pt
        line_h_pct = (lbl_pt * PT_TO_MM * 1.38 / max(h_mm, 1e-6)) * 105.0
        right_label_boxes: list[tuple[float, float, float, float]] = []
        k_mm = 25.4 / float(ax.figure.dpi)

        if multi:
            # Measure available width in the right margin strip (in mm).
            p_cut_mm = ax.transData.transform([[x_cut, 50.0]])[0] * k_mm
            bb_ax = ax.get_window_extent()
            avail_r_mm = max(0.0, bb_ax.x1 * k_mm - p_cut_mm[0] - 2.0)

            # Sort descending by y_end (top curve first), breaking ties by lowest MAE.
            endpoints.sort(key=lambda item: (-item[1], stats[item[0]]["mae"], item[0]))
            ys_placed = [ep[1] for ep in endpoints]
            min_gap = max(line_h_pct, 7.5)
            # Push down from top to maintain min_gap
            for i in range(1, len(ys_placed)):
                if ys_placed[i - 1] - ys_placed[i] < min_gap:
                    ys_placed[i] = ys_placed[i - 1] - min_gap
            # If bottom label fell below 5%, shift block up while respecting top <= 101%.
            if ys_placed[-1] < 5.0:
                shift = 5.0 - ys_placed[-1]
                ys_placed = [y + shift for y in ys_placed]
                for i in range(len(ys_placed) - 2, -1, -1):
                    if ys_placed[i] - ys_placed[i + 1] < min_gap:
                        ys_placed[i] = ys_placed[i + 1] + min_gap

            gap_x_mm = 2.0
            if use_log_x:
                # Convert x_cut + gap_x_mm back to data x
                tx_data = float(ax.transData.inverted().transform([[p_cut_mm[0] / k_mm + gap_x_mm / k_mm, p_cut_mm[1] / k_mm]])[0][0])
            else:
                tx_data = x_cut + (gap_x_mm / max(w_mm, 1e-6)) * (x_lim_hi - x_lim_lo)

            # Decide consistently across all models whether (% within threshold) fits cleanly.
            show_pct_all = False
            use_pt = lbl_pt
            if thr_in_view:
                full_widths = [
                    m.text_mm(
                        m.chem(f"{nm} ({stats[nm]['fraction_within_threshold']:.0f}%)"),
                        lbl_pt,
                        "bold" if nm == highlight else "normal",
                    )
                    for nm, _, _ in endpoints
                    if stats[nm]["fraction_within_threshold"] is not None
                ]
                if full_widths and max(full_widths) <= avail_r_mm:
                    show_pct_all = True
                else:
                    fine_widths = [
                        m.text_mm(
                            m.chem(f"{nm} ({stats[nm]['fraction_within_threshold']:.0f}%)"),
                            m.fine_pt,
                            "bold" if nm == highlight else "normal",
                        )
                        for nm, _, _ in endpoints
                        if stats[nm]["fraction_within_threshold"] is not None
                    ]
                    if fine_widths and max(fine_widths) <= avail_r_mm:
                        show_pct_all = True
                        use_pt = m.fine_pt
            if not show_pct_all:
                name_widths = [m.text_mm(m.chem(nm), lbl_pt, "bold" if nm == highlight else "normal") for nm, _, _ in endpoints]
                if name_widths and max(name_widths) > avail_r_mm:
                    use_pt = m.fine_pt

            for (name, y_end, col), y_pos in zip(endpoints, ys_placed, strict=True):
                if y_pos < 2.0 or y_pos > 103.0:
                    continue
                is_hi = name == highlight
                weight = "bold" if is_hi else "normal"
                st = stats[name]
                if show_pct_all and st["fraction_within_threshold"] is not None:
                    txt = m.chem(f"{name} ({st['fraction_within_threshold']:.0f}%)")
                else:
                    txt = m.chem(name)
                ax.text(
                    tx_data,
                    y_pos,
                    txt,
                    ha="left",
                    va="center",
                    fontsize=use_pt,
                    fontweight=weight,
                    color=m.ctx.text_color(col),
                    zorder=7,
                )
                # Subtle hairline connector when label nudged vertically from curve endpoint
                dy_mm = abs(y_pos - y_end) / 105.0 * h_mm
                if dy_mm > 0.9:
                    ax.plot(
                        [x_cut, tx_data],
                        [y_end, y_pos],
                        color=col,
                        lw=m.lw(0.5),
                        alpha=0.55,
                        zorder=4,
                    )
                p_lbl = ax.transData.transform([[tx_data, y_pos]])[0] * k_mm
                tw = m.text_mm(txt, use_pt, weight)
                th = use_pt * PT_TO_MM * 1.25
                right_label_boxes.append((p_lbl[0] - 0.3, p_lbl[1] - 0.5 * th, p_lbl[0] + tw + 0.3, p_lbl[1] + 0.5 * th))

        # Place direct threshold callout via LabelPlacer avoiding all curves and right labels.
        if thr_in_view:
            assert thr is not None
            place = LabelPlacer(ax, m, m.fine_pt, margin_mm=0.5)
            for bx in right_label_boxes:
                place.add_box_mm(bx)
            place.add_line([thr, thr], [0.0, 105.0], 0.4)
            for xc, yc in drawn_curves:
                place.add_line(xc, yc, m.lw(1.5) * PT_TO_MM / 2.0 + 0.3)

            thr_txt = m.chem(f"{thr_lbl}: {_fmt_num(thr)}{u_sfx}" if not narrow else f"{_fmt_num(thr)}{u_sfx}")
            placed_thr = None
            for anchor_y, prefs in (
                (8.0, ("right", "left", "above_right", "above_left")),
                (94.0, ("right", "left", "below_right", "below_left")),
                (50.0, ("right", "left")),
            ):
                spot = place.place(
                    Label(thr, anchor_y, thr_txt, m.theme.muted, "normal", prefs, 1.0, optional=True, leaders=False),
                )
                if spot is not None and spot.clear:
                    placed_thr = spot
                    break
            if placed_thr is not None:
                draw_label(ax, m, placed_thr, m.fine_pt)

    note_parts = ["ECDF: share of predictions with |error| ≤ x" if use_abs else "ECDF: share of predictions with residual ≤ x"]
    if thr is not None:
        note_parts.append(f"dashed: {thr_lbl} ({_fmt_num(thr)}{u_sfx})")
    if highlight is not None:
        note_parts.append(f"bold: {highlight}")
    if x_cap is not None:
        note_parts.append(f"axis capped at {_fmt_num(x_cap)}{u_sfx}")

    panel_data = {
        "series": series,
        "stats": stats,
        "ordered_models": ordered_names,
        "best_model": best_name,
        "absolute": use_abs,
        "unit": unit_clean,
        "threshold": thr,
        "threshold_label": thr_lbl,
        "highlight": highlight,
        "max_error": x_cap,
        "log_x": use_log_x,
    }
    return matter_panel(
        "cumulative_error",
        _draw,
        title=title or "Cumulative error distribution",
        label="Cumulative share",
        unit="%",
        height_mm=height,
        describe=f"Cumulative error distribution for {len(series)} model(s) ({best_name} lowest MAE: {_fmt_num(stats[best_name]['mae'])}{u_sfx})",
        facts=fact_list,
        measure_note="; ".join(note_parts),
        data=panel_data,
        stretch=True,
    )
