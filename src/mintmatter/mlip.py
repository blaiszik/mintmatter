"""Machine-learned potential (MLIP) parity plot: ``matter.parity``."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LogNorm
from mintfig._explain.core import PT_TO_MM

from ._core import (
    QUANTITY_LABELS,
    Fact,
    MatterCtx,
    as_1d,
    as_float,
    fail,
    matter_kind,
    matter_panel,
    same_length,
)
from ._style import clean_axes, seq_cmap
from ._text import chem

__all__ = ["parity"]

QUANTITY_LABELS.update({"n_points": "Points compared", "max_abs_error": "Largest absolute error"})

#: Below this many points every point is drawn; above it, a log-count hexbin.
_HEXBIN_MIN = 150


def _example_parity() -> dict[str, Any]:
    """Synthetic held-out force components: Gaussian DFT forces, MLIP error ~25 meV/Å."""
    rng = np.random.default_rng(42)
    f_dft = np.clip(rng.normal(0.0, 1.35, 600), -4.5, 4.5)
    f_mlip = f_dft + rng.normal(0.0, 0.024, 600) + rng.normal(0.0, 0.012, 600) * (np.abs(f_dft) > 2.5)
    return {
        "y_true": np.round(f_dft, 5).tolist(),
        "y_pred": np.round(f_mlip, 5).tolist(),
        "xlabel": "DFT force (eV/Å)",
        "ylabel": "MLIP force (eV/Å)",
        "title": "Force predictions track DFT within 20 meV/Å",
    }


@matter_kind("parity", positional=("y_true", "y_pred"), example=_example_parity)
def parity(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    *,
    xlabel: str = "DFT reference (eV/Å)",
    ylabel: str = "MLIP prediction (eV/Å)",
    unit: str = "eV/Å",
    error_scale: float = 1000.0,
    error_unit: str = "meV/Å",
    gridsize: int = 34,
    show_residual_inset: bool = True,
    title: str | None = None,
    height_mm: float = 64.0,
    split: str | None = None,
) -> Any:
    """Parity of predictions against reference values on 1:1 square axes.

    n, MAE, RMSE, R² and the largest absolute error are computed from the finite
    (reference, prediction) pairs; errors are reported in ``error_unit``, which is
    ``unit`` times ``error_scale`` (1000: eV/Å to meV/Å). Pairs where either value is NaN
    are left out. With 150 or more points the density is a log-count hexbin. ``split``
    (``"test"``, ``"validation"``, ``"training"``) names the data the errors are measured on;
    given, it leads the measure line ("test set, n = 600").
    """
    yt_all = as_1d(y_true, "y_true", allow_nan=True)
    yp_all = as_1d(y_pred, "y_pred", allow_nan=True)
    same_length(y_true=yt_all, y_pred=yp_all)
    ok = np.isfinite(yt_all) & np.isfinite(yp_all)
    if ok.sum() < 2:
        fail("fewer than two (y_true, y_pred) pairs are both finite.", "Pass at least two pairs with numbers in both.")
    for name, val in (("xlabel", xlabel), ("ylabel", ylabel), ("unit", unit), ("error_unit", error_unit)):
        if not isinstance(val, str):
            fail(f"{name} must be text, got {type(val).__name__}.", f"Pass {name}= as a string.")
    if title is not None and not isinstance(title, str):
        fail("title must be text.", "Pass title= as a string.")
    if split is not None and (not isinstance(split, str) or not split.strip()):
        fail("split must name the data split, e.g. 'test'.", "Pass split='test' (or 'validation', 'training'), or leave it out.")
    split = split.strip() if split else None
    scale = as_float(error_scale, "error_scale", positive=True)
    grid = int(as_float(gridsize, "gridsize", minimum=5, maximum=200))
    height = as_float(height_mm, "height_mm", positive=True)
    yt, yp = yt_all[ok], yp_all[ok]
    n = int(yt.size)

    err = (yp - yt) * scale
    mae = float(np.mean(np.abs(err)))
    rmse = float(math.sqrt(np.mean(err**2)))
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    r2 = 1.0 - float(np.sum((yp - yt) ** 2)) / ss_tot if ss_tot > 0 else None
    i_max = int(np.argmax(np.abs(err)))
    max_err = float(abs(err[i_max]))
    eu = error_unit
    dropped = int(yt_all.size - n)
    pairs = f"over {n:,} finite pairs" + (f" ({dropped} with NaN left out)" if dropped else "")

    fact_list = [
        Fact("n_points", n, method="finite (reference, prediction) pairs"),
        Fact("mae", float(f"{mae:.6g}"), eu, method=f"mean |prediction − reference| {pairs}"),
        Fact("rmse", float(f"{rmse:.6g}"), eu, method=f"root-mean-square error {pairs}"),
    ]
    if r2 is not None:
        fact_list.append(Fact("r2", float(f"{r2:.6g}"), method="1 − SS_res/SS_tot about the reference mean"))
    where = f"at reference = {yt[i_max]:.4g} {chem(unit, 'plain')}"
    fact_list.append(Fact("max_abs_error", float(f"{max_err:.6g}"), eu, method=where))

    def _draw(ax: Axes, m: MatterCtx) -> None:
        clean_axes(ax, m, grid_x=True, grid_y=True)
        lo = float(min(yt.min(), yp.min()))
        hi = float(max(yt.max(), yp.max()))
        span = max(hi - lo, 1e-9)
        lim = (lo - 0.06 * span, hi + 0.06 * span)
        narrow = m.width_em < 24
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(m.chem(xlabel), fontsize=m.label_pt)
        ax.set_ylabel(m.chem(ylabel), fontsize=m.label_pt)

        hb = None
        if n >= _HEXBIN_MIN:
            hb = ax.hexbin(yt, yp, gridsize=grid, extent=(*lim, *lim), cmap=seq_cmap(m, "mintmatter_parity"),
                           mincnt=1, norm=LogNorm(), edgecolors="face", linewidths=m.lw(0.2), zorder=3)  # fmt: skip
        else:
            ax.scatter(yt, yp, s=m.area(16.0), color=m.accent(0), alpha=0.75, edgecolors="none", zorder=3)
        ax.plot(lim, lim, color=m.theme.ink, lw=m.lw(0.9), ls="--", zorder=5)

        if hb is not None:
            cax = ax.inset_axes([1.04, 0.10, 0.04, 0.80])
            cbar = ax.figure.colorbar(hb, cax=cax)
            cbar.outline.set_edgecolor(m.theme.grid)
            cbar.outline.set_linewidth(m.lw(0.5))
            cbar.ax.tick_params(labelsize=m.tick_pt, length=m.lw(2.0), width=m.lw(0.5), colors=m.theme.ink)
            cbar.dividers.set_visible(False)
            c_lo, c_hi = hb.norm.vmin, hb.norm.vmax
            decades = [10.0**k for k in range(12) if c_lo <= 10.0**k <= c_hi]
            cbar.set_ticks(decades or [c_lo, c_hi])
            cbar.ax.minorticks_off()
            cbar.set_label("Count", fontsize=m.tick_pt, color=m.theme.ink, labelpad=m.lw(2.0))
        m.refit(ax)

        # Statistics in the empty upper-left triangle (above the 1:1 line), dropping the
        # least important lines until the block clears the line; facts keep them all.
        w_mm, h_mm = m.axes_mm(ax)
        side = max(min(w_mm, h_mm), 1e-6)
        stats = [f"MAE {mae:.3g} {eu}", f"RMSE {rmse:.3g} {eu}"]
        if r2 is not None:
            stats.append(f"R^2 = {r2:.4f}" if r2 > 0.99 else f"R^2 = {r2:.3f}")
        stats.append(f"n = {n:,}")
        line_mm = m.annot_pt * PT_TO_MM * 1.3
        pad = 0.04
        for keep in (stats, [stats[0], stats[2]] if len(stats) > 3 else stats[:1], stats[:1], []):
            if not keep:
                break
            wide = max(m.text_mm(m.chem(s), m.annot_pt) for s in keep) / side
            tall = len(keep) * line_mm / side
            if (1.0 - pad - tall) - (pad + wide) > 0.04:
                ax.text(pad, 1.0 - pad, "\n".join(m.chem(s) for s in keep), transform=ax.transAxes, ha="left",
                        va="top", fontsize=m.annot_pt, color=m.theme.ink, linespacing=1.3, zorder=8)  # fmt: skip
                break

        if show_residual_inset and n >= 30 and not narrow:
            ins = ax.inset_axes([0.58, 0.10, 0.38, 0.24])
            ins.set_facecolor(m.theme.background)
            for spine in ("top", "right", "left"):
                ins.spines[spine].set_visible(False)
            ins.spines["bottom"].set_color(m.theme.axis)
            ins.spines["bottom"].set_linewidth(m.lw(0.5))
            bound = max(float(np.percentile(np.abs(err), 99)), mae * 2.5, 1e-9)
            ins.hist(np.clip(err, -bound, bound), bins=21, range=(-bound, bound), color=m.accent(0),
                     alpha=0.7, edgecolor="none")  # fmt: skip
            ins.axvline(0.0, color=m.theme.ink, lw=m.lw(0.6), ls="--")
            ins.set_yticks([])
            ins.set_xlim(-bound, bound)
            ins.locator_params(axis="x", nbins=3)
            ins.tick_params(axis="x", labelsize=m.tick_pt, length=m.lw(2.0), width=m.lw(0.5), colors=m.theme.ink, pad=1)
            ins_w = 0.38 * side
            head = f"Error ({eu})" if m.text_mm(m.chem(f"Error ({eu})"), m.tick_pt) < ins_w else "Error"
            ins.set_title(m.chem(head), fontsize=m.tick_pt, color=m.theme.ink, pad=m.lw(1.5))
            ins.patch.set_alpha(0.0)

    density = "log-count hexbin density" if n >= _HEXBIN_MIN else "one point per pair"
    note = f"dashed: y = x; {density}"
    if split:
        noun = split if re.search(r"\b(set|split|data)$", split, re.IGNORECASE) else f"{split} set"
        note = f"{noun}, n = {n:,}; {note}"
    data = {
        "y_true": yt_all,
        "y_pred": yp_all,
        "finite": ok,
        "n": n,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "max_abs_error": max_err,
        "unit": unit,
        "error_unit": eu,
        "error_scale": scale,
        "aspect_equal": True,
        "split": split,
    }
    return matter_panel(
        "parity",
        _draw,
        title=title or "Prediction against reference",
        label=ylabel,
        height_mm=height,
        describe=f"Parity plot on 1:1 axes (MAE {mae:.3g} {chem(eu, 'plain')}, n = {n})",
        facts=fact_list,
        measure_note=note,
        data=data,
    )
