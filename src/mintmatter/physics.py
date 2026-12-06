"""Physics panels (Condensed Matter, Quantum, Bayesian & Experimental/HEP):
``matter.corner``, ``matter.hist_ratio``, ``matter.hysteresis``, ``matter.arpes``,
and ``matter.bloch``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import matplotlib as mpl
import numpy as np
from matplotlib import patheffects
from matplotlib.axes import Axes
from matplotlib.patches import Circle, FancyArrowPatch
from matplotlib.ticker import MaxNLocator, NullFormatter
from matplotlib.transforms import Bbox, TransformedBbox
from mintfig._explain.core import PT_TO_MM

from ._core import (
    CLAIM_ALIASES,
    QUANTITY_LABELS,
    Fact,
    MatterCtx,
    as_1d,
    as_2d,
    as_float,
    fail,
    matter_kind,
    matter_panel,
    one_of,
    same_length,
)
from ._style import (
    ALL_DIRS,
    NARROW_EM,
    Label,
    LabelPlacer,
    advise_dropped,
    clean_axes,
    draw_label,
    text_arg,
)
from ._text import chem

__all__ = ["arpes", "bloch", "corner", "hist_ratio", "hysteresis"]

QUANTITY_LABELS.update(
    {
        "posterior_median": "Posterior median",
        "posterior_uncertainty": "Posterior 1σ uncertainty",
        "strongest_correlation": "Strongest parameter correlation",
        "chi2_ndf": "Reduced χ²",
        "total_events": "Total observed events",
        "max_pull": "Maximum pull",
        "saturation": "Saturation",
        "remanence": "Remanence",
        "coercivity": "Coercivity",
        "hysteresis_loss": "Hysteresis loss",
        "fermi_level": "Fermi level",
        "bandwidth": "Band width",
        "peak_k": "Peak momentum",
        "purity": "State purity",
        "bloch_radius": "Bloch vector radius",
        "theta_deg": "Polar angle θ",
        "fidelity_to_target": "Fidelity to target",
    }
)

CLAIM_ALIASES.update(
    {
        "posterior_median": ("median", "posterior median", "best fit"),
        "posterior_uncertainty": ("uncertainty", "1σ", "68% CI", "credible interval", "sigma"),
        "strongest_correlation": ("correlation", "Pearson r", "correlated", "r"),
        "chi2_ndf": ("χ²/ndf", "chi2/ndf", "reduced chi2", "reduced χ²", "chi-squared per dof", "goodness of fit"),
        "total_events": ("total events", "events", "counts", "observed events", "N"),
        "max_pull": ("max pull", "maximum pull", "largest pull", "peak pull", "pull"),
        "saturation": ("saturation", "Ms", "M_s", "Ps", "P_s", "saturation magnetization", "saturation polarization"),
        "remanence": ("remanence", "Mr", "M_r", "Pr", "P_r", "remanent magnetization", "remanent polarization"),
        "coercivity": ("coercivity", "Hc", "H_c", "Ec", "E_c", "coercive field"),
        "hysteresis_loss": ("hysteresis loss", "loop area", "energy loss", "dissipated energy"),
        "fermi_level": ("Fermi level", "EF", "E_F", "Fermi energy"),
        "bandwidth": ("bandwidth", "band width", "dispersion width", "occupied bandwidth"),
        "peak_k": ("peak k", "k_peak", "peak momentum", "band maximum"),
        "purity": ("purity", "Tr(ρ²)", "state purity"),
        "bloch_radius": ("Bloch radius", "|r|", "radius", "Bloch vector length"),
        "theta_deg": ("theta", "θ", "polar angle"),
        "fidelity_to_target": ("fidelity", "state fidelity", "target fidelity", "F"),
    }
)


# --------------------------------------------------------------------------- #
# Shared formatting & geometry helpers
# --------------------------------------------------------------------------- #

_BARE_SYM_SUB = re.compile(r"(?<=\S)_([^\s{}$A-Za-z0-9])")


def _norm_markup(text: str) -> str:
    """Wrap non-alphanumeric bare subscripts (like ``k_∥`` -> ``k_{∥}``) for ``chem()``."""
    return _BARE_SYM_SUB.sub(r"_{\1}", text)


def _fmt_label(text: str, form: str = "mathtext") -> str:
    """Format a physics symbol/unit without turning parameter names into chemical formulas."""
    out = chem(_norm_markup(text), form, formulas=False)  # type: ignore[arg-type]
    if form == "mathtext":
        out = out.replace("⟨", r"$\langle$").replace("⟩", r"$\rangle$")
    return out


def _axis_title(label: str, unit: str | None, form: str = "mathtext") -> str:
    lbl = _fmt_label(label.strip(), form)
    if unit and unit.strip():
        u = _fmt_label(unit.strip(), form)
        return f"{lbl} ({u})"
    return lbl


def _fmt_num(val: float, digits: int = 3) -> str:
    return f"{val:.{digits}g}".replace("-", "\N{MINUS SIGN}")


def _series_color(m: MatterCtx, idx: int) -> str:
    cols = m.theme.series_colors or m.theme.accent_colors
    return cols[idx % len(cols)]


def _fit_ticks_1d(
    ax: Axes,
    axis: str,
    m: MatterCtx,
    *,
    max_n: int = 3,
    pt: float | None = None,
    min_gap_mm: float = 1.0,
    inset: float = 0.0,
    max_count: int | None = None,
) -> None:
    """Pick clean round ticks along ``axis`` ('x' or 'y') that never collide at ``pt``.

    ``inset`` (a fraction of the span) keeps ticks that far inside both ends, so labels on
    stacked cells (a corner plot) never meet the neighbouring cell's labels; ``max_count``
    caps the number of ticks (round sets with more are skipped).
    """
    lim_lo, lim_hi = sorted(ax.get_xlim() if axis == "x" else ax.get_ylim())
    if not (math.isfinite(lim_lo) and math.isfinite(lim_hi) and lim_hi > lim_lo):
        return
    lo = lim_lo + inset * (lim_hi - lim_lo)
    hi = lim_hi - inset * (lim_hi - lim_lo)
    w_mm, h_mm = m.axes_mm(ax)
    span_mm = w_mm if axis == "x" else h_mm
    if span_mm <= 1e-6:
        return
    font_pt = m.tick_pt if pt is None else pt
    per_mm = span_mm / (lim_hi - lim_lo)
    line_mm = font_pt * PT_TO_MM * 1.15
    fitting: list[float] = []
    for n in range(max_n, 1 if max_count is None else 0, -1):
        loc = MaxNLocator(nbins=n, steps=[1, 2, 2.5, 5, 10])
        cand = [float(t) for t in loc.tick_values(lo, hi) if lo - 1e-9 * (hi - lo) <= t <= hi + 1e-9 * (hi - lo)]
        # Keep strictly interior or edge ticks within bounds.
        cand = [t for t in cand if lo <= t <= hi]
        if len(cand) < 2 or (max_count is not None and len(cand) > max_count):
            continue
        labels = [_fmt_num(t, 3) for t in cand]
        if axis == "x":
            widths = [m.text_mm(s, font_pt) for s in labels]
            ok = all(
                (cand[i + 1] - cand[i]) * per_mm >= 0.5 * (widths[i] + widths[i + 1]) + min_gap_mm
                for i in range(len(cand) - 1)
            )
        else:
            ok = all((cand[i + 1] - cand[i]) * per_mm >= line_mm + min_gap_mm for i in range(len(cand) - 1))
        # With a tick cap, keep looking for the fullest round set that fits.
        if ok and len(cand) > len(fitting):
            fitting = cand
        if fitting and (max_count is None or len(fitting) == max_count):
            break
    if fitting:
        labels = [_fmt_num(t, 3) for t in fitting]
        if axis == "x":
            ax.set_xticks(fitting)
            ax.set_xticklabels(labels, fontsize=font_pt)
        else:
            ax.set_yticks(fitting)
            ax.set_yticklabels(labels, fontsize=font_pt)
        return
    # Fallback: two clean interior ticks at 20% and 80% rounded to 2 sig figs.
    t0, t1 = lo + 0.22 * (hi - lo), lo + 0.78 * (hi - lo)
    cand = [t0, t1]
    labels = [_fmt_num(t, 2) for t in cand]
    if axis == "x":
        ax.set_xticks(cand)
        ax.set_xticklabels(labels, fontsize=font_pt)
    else:
        ax.set_yticks(cand)
        ax.set_yticklabels(labels, fontsize=font_pt)


def _gaussian_smooth_2d(z: np.ndarray, sigma: float = 0.9) -> np.ndarray:
    """Separable pure-NumPy 2D Gaussian blur for smooth posterior density contours."""
    radius = max(1, int(math.ceil(2.5 * sigma)))
    grid = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * (grid / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(z, ((radius, radius), (radius, radius)), mode="edge")
    tmp = np.apply_along_axis(lambda r: np.convolve(r, kernel, mode="valid"), 1, padded)
    return np.apply_along_axis(lambda c: np.convolve(c, kernel, mode="valid"), 0, tmp)


def _gaussian_smooth_1d(y: np.ndarray, sigma: float) -> np.ndarray:
    """Pure-NumPy 1D Gaussian blur (edge-padded) of a histogram, ``sigma`` in bins."""
    if sigma <= 0:
        return np.asarray(y, dtype=float)
    radius = max(1, math.ceil(2.5 * sigma))
    grid = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * (grid / sigma) ** 2)
    kernel /= kernel.sum()
    return np.convolve(np.pad(np.asarray(y, dtype=float), radius, mode="edge"), kernel, mode="valid")


def _bounds_locator(parent: Axes, bounds: tuple[float, float, float, float]) -> Any:
    """An axes locator placing a child at ``bounds`` (x0, y0, w, h) in ``parent`` axes fraction."""

    def _locate(_ax: Axes, _renderer: Any) -> Bbox:
        bb = TransformedBbox(Bbox.from_bounds(*bounds), parent.transAxes)
        return bb.transformed(parent.figure.transSubfigure.inverted())

    return _locate


def _density_levels(h: np.ndarray, fractions: Sequence[float]) -> list[float]:
    """Histogram density thresholds enclosing each cumulative probability in ``fractions``."""
    flat = np.sort(h.ravel())[::-1]
    total = float(flat.sum())
    if total <= 0:
        return []
    cdf = np.cumsum(flat) / total
    thresholds: list[float] = []
    for frac in sorted(fractions, reverse=True):
        idx = int(np.searchsorted(cdf, frac))
        idx = min(max(idx, 0), len(flat) - 1)
        val = float(flat[idx])
        if not thresholds or val > thresholds[-1]:
            thresholds.append(val)
    return thresholds


def _garwood_poisson_errors(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """1σ (68.27% CL) asymmetric Garwood/Gehrels Poisson intervals (pure NumPy)."""
    n = np.maximum(np.asarray(counts, dtype=float), 0.0)
    up = (n + 1.0) * (1.0 - 1.0 / (9.0 * (n + 1.0)) + 1.0 / (3.0 * np.sqrt(n + 1.0))) ** 3
    err_hi = np.maximum(up - n, 0.0)
    pos = n > 0.0
    lo = np.zeros_like(n)
    lo[pos] = n[pos] * (1.0 - 1.0 / (9.0 * n[pos]) - 1.0 / (3.0 * np.sqrt(n[pos]))) ** 3
    err_lo = np.maximum(n - lo, 0.0)
    return err_lo, err_hi


def _camera_matrix(elev_deg: float, azim_deg: float) -> np.ndarray:
    """3×3 orthonormal camera basis (rows: screen right, screen up, depth toward viewer)."""
    el = math.radians(elev_deg)
    az = math.radians(azim_deg)
    view = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], dtype=float)
    view /= max(float(np.linalg.norm(view)), 1e-12)
    world_up = np.array([0.0, 0.0, 1.0], dtype=float)
    if abs(float(view @ world_up)) > 0.995:
        world_up = np.array([0.0, 1.0, 0.0], dtype=float)
    right = np.cross(world_up, view)
    right /= max(float(np.linalg.norm(right)), 1e-12)
    up = np.cross(view, right)
    up /= max(float(np.linalg.norm(up)), 1e-12)
    return np.vstack([right, up, view])


# --------------------------------------------------------------------------- #
# 1. Bayesian / MCMC Corner Plot: matter.corner
# --------------------------------------------------------------------------- #


def _example_corner() -> dict[str, Any]:
    """Synthetic 3-parameter correlated posterior (e.g. cosmological / EFT fit)."""
    rng = np.random.default_rng(42)
    mean = np.array([67.4, 0.315, 0.811])
    cov = np.array(
        [
            [0.25, -0.0028, 0.0012],
            [-0.0028, 0.000049, -0.000018],
            [0.0012, -0.000018, 0.000036],
        ]
    )
    pts = rng.multivariate_normal(mean, cov, size=600)
    return {
        "samples": np.round(pts, 4).tolist(),
        "param_names": ["H_0", "Ω_m", "σ_8"],
        "truths": [67.4, 0.315, 0.811],
        "units": ["km s^-1 Mpc^-1", "", ""],
        "quantiles": [0.16, 0.5, 0.84],
        "levels": [0.68, 0.95],
        "bins": 20,
        "title": "Posterior distribution (synthetic MCMC)",
    }


def _fmt_asym_mathtext(med: float, lo: float, hi: float, compact: bool = False) -> str:
    """Format ``med^{+hi}_{-lo}`` as valid Matplotlib mathtext."""
    sig = min(lo, hi)
    if sig > 0 and math.isfinite(sig):
        dec = max(0, min(3, -int(math.floor(math.log10(sig))) + (0 if compact else 1)))
    else:
        dec = 2
    m_s = f"{med:.{dec}f}"
    h_s = f"{hi:.{dec}f}"
    l_s = f"{lo:.{dec}f}"
    if compact:
        avg = 0.5 * (hi + lo)
        return f"{m_s}±{avg:.{dec}f}".replace("-", "\N{MINUS SIGN}")
    return f"${m_s}^{{+{h_s}}}_{{-{l_s}}}$"


@matter_kind("corner", positional=("samples", "param_names"), example=_example_corner)
def corner(
    samples: Sequence[Sequence[float]],
    param_names: Sequence[str],
    *,
    truths: Sequence[float | None] | None = None,
    quantiles: Sequence[float] = (0.16, 0.5, 0.84),
    levels: Sequence[float] = (0.68, 0.95),
    bins: int = 24,
    units: Sequence[str | None] | Mapping[str, str] | None = None,
    title: str | None = None,
    height_mm: float | None = None,
    smooth: float | None = None,
    square: bool = True,
) -> Any:
    """Bayesian / MCMC posterior corner plot with 1D marginals and 2D 68%/95% density contours.

    ``samples`` is an ``(N, D)`` array of posterior draws for ``2 <= D <= 6`` parameters named
    by ``param_names``. Diagonal panels draw 1D histograms with ``quantiles`` (default 16th,
    50th, 84th percentiles) and asymmetric ``val^{+hi}_{-lo}`` headers; lower-triangular
    panels draw 2D enclosed-mass density contours at ``levels`` (default 68% and 95%) and
    optional ``truths`` crosshairs.

    ``smooth`` is the Gaussian kernel width, in bins, applied to the 2D histograms before
    contouring and to the 1D marginals, which are then drawn as smooth curves (``None``:
    0.95 bins in 2D, step histograms on the diagonal). ``square`` (default) keeps every
    cell square and centres the grid in the panel; ``False`` stretches cells to the panel.
    Axes carry at most three round ticks, kept clear of the cell edges.
    """
    arr = as_2d(samples, "samples", min_shape=(5, 2))
    if isinstance(param_names, (str, bytes)) or not isinstance(param_names, Sequence):
        fail("param_names must be a sequence of parameter names.", "Pass param_names=['θ_1', 'θ_2', ...].")
    names = [text_arg(p, f"param_names[{i}]") for i, p in enumerate(param_names)]
    d = len(names)
    if d < 2 or d > 6:
        fail(
            f"corner() supports 2 to 6 parameters, got {d}.",
            "Pass between 2 and 6 parameters (select the key subset for a readable corner plot).",
        )
    if arr.shape[1] != d:
        fail(
            f"samples has {arr.shape[1]} columns, but param_names has {d} names.",
            "Pass samples with shape (n_samples, len(param_names)).",
            rule="matter_length_mismatch",
        )
    if len(set(names)) != d:
        fail("param_names repeats a parameter name.", "Give each parameter a distinct name.")
    stds = np.std(arr, axis=0)
    if np.any(stds <= 0):
        bad = [names[i] for i in range(d) if stds[i] <= 0]
        fail(
            f"parameter(s) {', '.join(bad)} have zero variance across samples.",
            "Pass non-degenerate posterior samples with finite spread in every parameter.",
        )

    truth_vals: list[float | None] | None = None
    if truths is not None:
        if isinstance(truths, (str, bytes)) or not isinstance(truths, Sequence) or len(truths) != d:
            fail(f"truths must have {d} entries (one per parameter).", "Pass truths=[v1, v2, ...] (or None entries).")
        truth_vals = [None if v is None else as_float(v, f"truths[{i}]") for i, v in enumerate(truths)]

    if isinstance(quantiles, (str, bytes)) or not isinstance(quantiles, Sequence):
        fail("quantiles must be a sequence of probabilities in (0, 1).", "Pass quantiles=(0.16, 0.5, 0.84).")
    q_list = tuple(as_float(q, f"quantiles[{i}]", minimum=1e-6, maximum=1.0 - 1e-6) for i, q in enumerate(quantiles))
    if len(q_list) >= 2 and any(b <= a for a, b in zip(q_list, q_list[1:], strict=False)):
        fail("quantiles must be strictly increasing.", "Pass quantiles in ascending order, e.g. (0.16, 0.5, 0.84).")

    if isinstance(levels, (str, bytes)) or not isinstance(levels, Sequence) or not levels:
        fail("levels must be a non-empty sequence of contour mass fractions.", "Pass levels=(0.68, 0.95).")
    lv_list = tuple(as_float(lv, f"levels[{i}]", minimum=1e-3, maximum=0.999) for i, lv in enumerate(levels))

    n_bins = int(as_float(bins, "bins", minimum=4, maximum=200))
    sigma_bins = None if smooth is None else as_float(smooth, "smooth", minimum=0.0, maximum=10.0)
    square_cells = bool(square)
    if title is not None and not isinstance(title, str):
        fail("title must be text.", "Pass title= as a string.")

    unit_list: list[str] = [""] * d
    if units is not None:
        if isinstance(units, Mapping):
            unit_list = [str(units.get(nm, "") or "").strip() for nm in names]
        elif isinstance(units, Sequence) and not isinstance(units, (str, bytes)) and len(units) == d:
            unit_list = [str(u or "").strip() for u in units]
        else:
            fail(
                f"units must be a {d}-element sequence or a {{param: unit}} mapping.",
                "Pass units=['unit1', 'unit2', ...] or {param_name: unit}.",
            )

    height_spec: float | Any
    if height_mm is not None:
        height_spec = as_float(height_mm, "height_mm", positive=True)
    else:
        # Square cells need the grid's height to match its width (plus the diagonal headers).
        grow, cap = (1.08, 150.0) if square_cells else (0.92, 118.0)
        height_spec = lambda w: min(max(w * grow, 62.0 + 10.0 * (d - 2)), cap)

    # ---- computed statistics & facts --------------------------------------------------
    q_low = q_list[0] if len(q_list) >= 2 else 0.16
    q_mid = q_list[len(q_list) // 2] if q_list else 0.5
    q_high = q_list[-1] if len(q_list) >= 2 else 0.84

    medians: dict[str, float] = {}
    sig_lo: dict[str, float] = {}
    sig_hi: dict[str, float] = {}
    fact_list: list[Fact] = []
    n_samples = int(arr.shape[0])

    for i, nm in enumerate(names):
        lo_v, med_v, hi_v = (float(x) for x in np.quantile(arr[:, i], [q_low, q_mid, q_high]))
        dl, dh = med_v - lo_v, hi_v - med_v
        medians[nm] = med_v
        sig_lo[nm] = dl
        sig_hi[nm] = dh
        u_plain = _fmt_label(unit_list[i], "plain") if unit_list[i] else ""
        nm_plain = _fmt_label(nm, "plain")
        fact_list.append(
            Fact(
                "posterior_median",
                round(med_v, 4),
                unit=u_plain,
                item=nm_plain,
                method=f"50th percentile (+{_fmt_num(dh, 3)}/−{_fmt_num(dl, 3)}) of {n_samples} draws",
                text=(
                    f"Posterior median of {nm_plain}: {_fmt_num(med_v, 4)}"
                    f" (+{_fmt_num(dh, 3)} / −{_fmt_num(dl, 3)})"
                    + (f" {u_plain}" if u_plain else "")
                ),
            )
        )
        fact_list.append(
            Fact(
                "posterior_uncertainty",
                round(0.5 * (dh + dl), 4),
                unit=u_plain,
                item=nm_plain,
                method="half-width of 68% credible interval",
            )
        )

    corr = np.corrcoef(arr, rowvar=False)
    best_pair = (0, 1)
    best_r = float(corr[1, 0])
    for i in range(d):
        for j in range(i):
            if abs(float(corr[i, j])) > abs(best_r):
                best_pair = (j, i)
                best_r = float(corr[i, j])
    p0 = _fmt_label(names[best_pair[0]], "plain")
    p1 = _fmt_label(names[best_pair[1]], "plain")
    fact_list.append(
        Fact(
            "strongest_correlation",
            round(best_r, 4),
            item=f"{p0} vs {p1}",
            method="Pearson correlation across posterior draws",
        )
    )

    # Data ranges per parameter (covering samples + optional truth with 5% padding).
    ranges: list[tuple[float, float]] = []
    for i in range(d):
        lo = float(np.percentile(arr[:, i], 0.5))
        hi = float(np.percentile(arr[:, i], 99.5))
        if truth_vals is not None and truth_vals[i] is not None:
            lo = min(lo, float(truth_vals[i]))
            hi = max(hi, float(truth_vals[i]))
        pad = max(0.08 * (hi - lo), 1e-9)
        ranges.append((lo - pad, hi + pad))

    # ---- drawing ----------------------------------------------------------------------
    def _draw(ax: Axes, m: MatterCtx) -> None:
        ax.set_axis_off()
        accent = m.accent(0)
        truth_col = m.accent(1) if len(m.theme.accent_colors or ()) > 1 else m.theme.ink
        narrow = m.width_em < NARROW_EM or (d >= 4 and m.width_em < 38)
        tick_font = m.fine_pt if (d >= 3 or narrow) else m.tick_pt
        label_font = m.tick_pt if (d >= 3 or narrow) else m.label_pt

        gap = 0.055 if d <= 3 else 0.045
        top_head = 0.085 if q_list else 0.02
        cell_w = (1.0 - gap * (d - 1)) / d
        cell_h = (1.0 - top_head - gap * (d - 1)) / d

        def _place_cells() -> None:
            """Square cells (in mm) of equal side, the grid centred across the panel."""
            w_mm, h_mm = m.axes_mm(ax)
            if w_mm <= 1e-6 or h_mm <= 1e-6:
                return
            gap_mm = gap * min(w_mm, h_mm)
            head_mm = top_head * h_mm
            side = min((w_mm - gap_mm * (d - 1)) / d, (h_mm - head_mm - gap_mm * (d - 1)) / d)
            x_off = 0.5 * (w_mm - (d * side + gap_mm * (d - 1)))
            for (row, col), sub in sub_axes.items():
                bounds = (
                    (x_off + col * (side + gap_mm)) / w_mm,
                    (d - 1 - row) * (side + gap_mm) / h_mm,
                    side / w_mm,
                    side / h_mm,
                )
                sub.set_axes_locator(_bounds_locator(ax, bounds))

        sub_axes: dict[tuple[int, int], Axes] = {}
        for row in range(d):
            for col in range(row + 1):
                x0 = col * (cell_w + gap)
                y0 = (d - 1 - row) * (cell_h + gap)
                sub = ax.inset_axes([x0, y0, cell_w, cell_h])
                clean_axes(sub, m, grid_x=False, grid_y=False)
                # Keep subtle top/right box frame for standard corner-plot geometry.
                for side in ("top", "right"):
                    sub.spines[side].set_visible(row != col)
                    sub.spines[side].set_color(m.theme.grid)
                    sub.spines[side].set_linewidth(m.lw(0.5))
                sub.set_xlim(*ranges[col])
                if row == col:
                    sub.set_yticks([])
                    sub.spines["left"].set_visible(False)
                else:
                    sub.set_ylim(*ranges[row])
                if row < d - 1:
                    sub.set_xticklabels([])
                if col > 0 and row != col:
                    sub.set_yticklabels([])
                # Axis labels on bottom row and left column (skipping diagonal (0, 0) y-axis).
                if row == d - 1:
                    lbl_x = _fmt_label(names[col], "mathtext")
                    if unit_list[col] and not narrow and d <= 3:
                        lbl_x = f"{lbl_x}\n({_fmt_label(unit_list[col], 'mathtext')})"
                    sub.set_xlabel(lbl_x, fontsize=label_font, labelpad=2.5)
                if col == 0 and row > 0:
                    lbl_y = _fmt_label(names[row], "mathtext")
                    if unit_list[row] and not narrow and d <= 3:
                        lbl_y = f"{lbl_y}\n({_fmt_label(unit_list[row], 'mathtext')})"
                    sub.set_ylabel(lbl_y, fontsize=label_font, labelpad=2.5)
                sub_axes[(row, col)] = sub

        # First refit to measure actual cell widths before placing ticks & diagonal headers.
        m.refit(ax)
        if square_cells:
            for _ in range(2):
                _place_cells()
                m.refit(ax)

        # Configure non-overlapping round ticks on visible outer axes, clear of cell edges.
        max_ticks = 2 if (d >= 4 or narrow) else 3
        tick_kw = {"max_n": max_ticks + 1, "max_count": max_ticks, "pt": tick_font, "inset": 0.03}
        for col in range(d):
            _fit_ticks_1d(sub_axes[(d - 1, col)], "x", m, min_gap_mm=1.2, **tick_kw)
            # Share exact tick positions up the column (unlabelled).
            xticks = sub_axes[(d - 1, col)].get_xticks()
            for row in range(col, d - 1):
                sub_axes[(row, col)].set_xticks(xticks)
                sub_axes[(row, col)].set_xticklabels([])
        for row in range(1, d):
            _fit_ticks_1d(sub_axes[(row, 0)], "y", m, min_gap_mm=1.0, **tick_kw)
            yticks = sub_axes[(row, 0)].get_yticks()
            for col in range(1, row):
                sub_axes[(row, col)].set_yticks(yticks)
                sub_axes[(row, col)].set_yticklabels([])

        # Draw 1D diagonal histograms and quantile headers.
        for i in range(d):
            sub = sub_axes[(i, i)]
            vals = arr[:, i]
            counts, edges = np.histogram(vals, bins=n_bins, range=ranges[i], density=True)
            if sigma_bins:
                counts = _gaussian_smooth_1d(counts, sigma_bins)
                xc = 0.5 * (edges[:-1] + edges[1:])
                yc = counts
            else:
                xc = np.repeat(edges, 2)[1:-1]
                yc = np.repeat(counts, 2)
            sub.fill_between(xc, 0.0, yc, facecolor=accent, edgecolor="none", alpha=0.18, zorder=2)
            sub.plot(xc, yc, color=accent, lw=m.lw(1.1), zorder=3)
            sub.set_ylim(0.0, float(counts.max()) * 1.12 if counts.size else 1.0)
            if q_list:
                q_vals = np.quantile(vals, q_list)
                for qi, qv in enumerate(q_vals):
                    is_mid = len(q_list) >= 3 and qi == len(q_list) // 2
                    sub.axvline(
                        float(qv),
                        color=m.theme.ink if is_mid else m.theme.muted,
                        lw=m.lw(0.85 if is_mid else 0.7),
                        ls="-" if is_mid else "--",
                        alpha=0.85 if is_mid else 0.75,
                        zorder=4,
                    )
            if truth_vals is not None and truth_vals[i] is not None:
                sub.axvline(float(truth_vals[i]), color=truth_col, lw=m.lw(0.95), ls=":", zorder=5)
            if q_list:
                cell_w_mm, _ = m.axes_mm(sub)
                hdr = _fmt_asym_mathtext(medians[names[i]], sig_lo[names[i]], sig_hi[names[i]], compact=False)
                if m.text_mm(hdr, tick_font) > cell_w_mm * 1.05:
                    hdr = _fmt_asym_mathtext(medians[names[i]], sig_lo[names[i]], sig_hi[names[i]], compact=True)
                # Anchor headers inside column i so they never encroach on cell (i-1, i-1) to the left.
                if m.text_mm(hdr, tick_font) <= cell_w_mm:
                    hx, h_ha = 0.5, "center"
                elif i == d - 1:
                    hx, h_ha = 1.0, "right"
                else:
                    hx, h_ha = 0.0, "left"
                sub.text(
                    hx,
                    1.05,
                    hdr,
                    transform=sub.transAxes,
                    ha=h_ha,
                    va="bottom",
                    fontsize=tick_font,
                    color=m.theme.ink,
                    zorder=7,
                )

        # Draw 2D lower-triangular density contours.
        for row in range(1, d):
            for col in range(row):
                sub = sub_axes[(row, col)]
                xv, yv = arr[:, col], arr[:, row]
                h2d, xe, ye = np.histogram2d(xv, yv, bins=n_bins, range=[ranges[col], ranges[row]])
                hs = _gaussian_smooth_2d(h2d, sigma=0.95 if sigma_bins is None else sigma_bins) if sigma_bins != 0.0 else h2d
                cx = 0.5 * (xe[:-1] + xe[1:])
                cy = 0.5 * (ye[:-1] + ye[1:])
                thresh = _density_levels(hs, lv_list)
                h_max = float(hs.max())
                if thresh and h_max > thresh[-1]:
                    fill_levels = [*thresh, h_max * 1.01]
                    alphas = np.linspace(0.18, 0.45, len(thresh))
                    for k_lv in range(len(thresh)):
                        sub.contourf(
                            cx,
                            cy,
                            hs.T,
                            levels=[fill_levels[k_lv], fill_levels[k_lv + 1]],
                            colors=[accent],
                            alpha=float(alphas[k_lv]),
                            zorder=2,
                        )
                    sub.contour(
                        cx,
                        cy,
                        hs.T,
                        levels=thresh,
                        colors=[accent],
                        linewidths=[m.lw(0.85)] * len(thresh),
                        zorder=3,
                    )
                    # Subtle points outside outermost contour for tail visibility.
                    ix = np.clip(np.searchsorted(xe, xv) - 1, 0, len(cx) - 1)
                    iy = np.clip(np.searchsorted(ye, yv) - 1, 0, len(cy) - 1)
                    outside = np.flatnonzero(hs[ix, iy] < thresh[0])
                    # A long chain leaves thousands of tail draws: an even subsample of at most
                    # 300 shows the tail without a grey fuzz.
                    outside = outside[:: max(1, len(outside) // 300)]
                    if outside.size:
                        sub.scatter(
                            xv[outside],
                            yv[outside],
                            s=m.area(2.2),
                            color=m.theme.muted,
                            alpha=0.35,
                            edgecolors="none",
                            zorder=1,
                        )
                else:
                    sub.scatter(xv, yv, s=m.area(3.0), color=accent, alpha=0.4, edgecolors="none", zorder=2)

                if truth_vals is not None:
                    tx, ty = truth_vals[col], truth_vals[row]
                    if tx is not None:
                        sub.axvline(tx, color=truth_col, lw=m.lw(0.85), ls=":", zorder=4)
                    if ty is not None:
                        sub.axhline(ty, color=truth_col, lw=m.lw(0.85), ls=":", zorder=4)
                    if tx is not None and ty is not None:
                        sub.scatter([tx], [ty], s=m.area(14.0), color=truth_col, edgecolors="none", zorder=5)

        # Final refit so all headers, ticks, and outer labels stay cleanly inside cell_rect.
        m.refit(ax)

    lv_txt = "/".join(f"{round(100 * lv)}%" for lv in sorted(lv_list))
    parts = [f"{lv_txt} contours"]
    if q_list:
        pcts = [round(100 * q) for q in q_list]
        parts.append(f"lines: {'/'.join(map(str, pcts))}th percentiles")
    if truth_vals is not None and any(t is not None for t in truth_vals):
        parts.append("dotted: truth")
    note = "; ".join(parts)

    data = {
        "samples": arr,
        "param_names": names,
        "units": unit_list,
        "truths": truth_vals,
        "quantiles": q_list,
        "levels": lv_list,
        "bins": n_bins,
        "smooth": sigma_bins,
        "square": square_cells,
        "medians": medians,
        "sigma_lo": sig_lo,
        "sigma_hi": sig_hi,
        "corr_matrix": corr,
        "strongest_pair": (names[best_pair[0]], names[best_pair[1]]),
        "strongest_correlation": best_r,
    }
    return matter_panel(
        "corner",
        _draw,
        title=title or "Posterior parameter distributions",
        label="Posterior density",
        unit=None,
        height_mm=height_spec,
        describe=f"{d}-parameter Bayesian corner plot ({n_samples} draws; strongest r = {best_r:.2f})",
        facts=fact_list,
        measure_note=note,
        data=data,
    )


# --------------------------------------------------------------------------- #
# 2. Experimental / HEP Histogram + Pull/Ratio: matter.hist_ratio
# --------------------------------------------------------------------------- #


def _label_stack(
    ax: Axes,
    m: MatterCtx,
    edges: np.ndarray,
    bands: Sequence[tuple[str, np.ndarray, np.ndarray, str]],
    centers: np.ndarray,
    counts: np.ndarray,
    err_lo: np.ndarray,
    err_hi: np.ndarray,
    model_total: np.ndarray,
) -> None:
    """Name each stacked band: inside it where the text fits, else above the stack with a leader."""
    pt = m.annot_pt
    placer = LabelPlacer(ax, m, pt=pt, margin_mm=0.6)
    placer.add_points(centers, counts, r_mm=0.9)
    for c, n, lo, hi in zip(centers, counts, err_lo, err_hi, strict=True):
        placer.add_path([c, c], [n - lo, n + hi], width_mm=0.8)
    for txt in ax.texts:
        bb = txt.get_window_extent()
        placer.add_box_mm((bb.x0 * placer.k, bb.y0 * placer.k, bb.x1 * placer.k, bb.y1 * placer.k))
    x_lo, x_hi = float(edges[0]), float(edges[-1])
    y_lo, y_hi = ax.get_ylim()
    (fx0, fy0), (fx1, fy1) = placer.mm([x_lo, x_hi], [y_lo, y_hi])
    x_per_mm = (x_hi - x_lo) / max(fx1 - fx0, 1e-9)
    y_per_mm = (y_hi - y_lo) / max(fy1 - fy0, 1e-9)
    pad_y = 0.8 * y_per_mm
    stack_top = np.maximum(model_total, counts + err_hi)

    def _span(arr: np.ndarray, a: float, b: float, how: Any) -> float:
        i0 = max(int(np.searchsorted(edges, a, side="right")) - 1, 0)
        i1 = min(int(np.searchsorted(edges, b, side="left")), len(arr))
        return float(how(arr[i0:max(i1, i0 + 1)]))

    for name, lower, upper, color in bands:
        text = _fmt_label(name, "mathtext")
        w_mm, h_mm = placer.size(text, "bold")
        w_d, h_d = w_mm * x_per_mm, h_mm * y_per_mm
        ink = m.ctx.text_color(color)
        best: tuple[float, float, float] | None = None  # slack, x0, y-centre
        for x0 in np.linspace(x_lo + 1.2 * x_per_mm, x_hi - w_d - 1.2 * x_per_mm, 60):
            floor = _span(lower, x0, x0 + w_d, np.max) + pad_y
            ceil = _span(upper, x0, x0 + w_d, np.min) - pad_y
            slack = ceil - floor - h_d
            if slack < 0:
                continue
            yc = 0.5 * (floor + ceil)
            (bx, by), = placer.mm([x0], [yc])
            box = (bx, by - h_mm / 2, bx + w_mm, by + h_mm / 2)
            if placer.is_clear(box) and (best is None or slack > best[0]):
                best = (slack, float(x0), float(yc))
        if best is not None:
            _, x0, yc = best
            (bx, by), = placer.mm([x0], [yc])
            placer.add_box_mm((bx, by - h_mm / 2, bx + w_mm, by + h_mm / 2))
            ax.text(x0, yc, text, ha="left", va="center", fontsize=pt, fontweight="bold", color=ink, zorder=7)
            continue
        # Too thin to hold its name: above the stack, joined by a vertical leader dropped at a
        # bin edge (between data points) into the band; the shortest clear leader wins.
        thick_mm = (upper - lower) / y_per_mm
        options: list[tuple[float, tuple[float, float, float, float], float, float, float]] = []
        for j in range(1, len(edges) - 1):
            i_band = j - 1 if thick_mm[j - 1] >= thick_mm[j] else j
            if thick_mm[i_band] < 1.2:
                continue
            xe = float(edges[j])
            ya = float(lower[i_band] + 0.5 * (upper[i_band] - lower[i_band]))
            y0 = _span(stack_top, xe - 0.5 * w_d, xe + 0.5 * w_d, np.max) + 2.0 * pad_y
            (bx, by), = placer.mm([xe], [y0])
            box = (bx - 0.5 * w_mm, by, bx + 0.5 * w_mm, by + h_mm)
            anchor = placer.mm([xe], [ya])[0]
            if not placer.is_clear(box) or not placer.segment_clear(anchor, np.array([bx, by]), skip_mm=0.0):
                continue
            options.append((float(by - anchor[1]), box, xe, y0, ya))
        if not options:
            advise_dropped(m, name, "component label")
            continue
        _, box, xe, y0, ya = min(options, key=lambda o: o[0])
        placer.add_box_mm(box)
        ax.text(xe, y0, text, ha="center", va="bottom", fontsize=pt, fontweight="bold", color=ink, zorder=7)
        ax.plot([xe, xe], [ya, y0 - 0.6 * pad_y], color=ink, lw=m.lw(0.6), solid_capstyle="butt", zorder=6.5)


def _example_hist_ratio() -> dict[str, Any]:
    """Synthetic diphoton invariant-mass spectrum (H -> γγ style resonance on falling background)."""
    rng = np.random.default_rng(7)
    edges = np.linspace(105.0, 155.0, 26)
    centers = 0.5 * (edges[:-1] + edges[1:])
    qcd = 180.0 * np.exp(-(centers - 105.0) / 28.0)
    ewk = 28.0 * np.exp(-(centers - 105.0) / 45.0)
    signal = 68.0 * np.exp(-0.5 * ((centers - 125.1) / 2.6) ** 2)
    total = qcd + ewk + signal
    obs = rng.poisson(total).astype(float)
    return {
        "bin_edges": np.round(edges, 3).tolist(),
        "data_counts": obs.tolist(),
        "model_components": {
            "Continuum bkg": np.round(qcd, 2).tolist(),
            "EWK bkg": np.round(ewk, 2).tolist(),
            "Signal (125 GeV)": np.round(signal, 2).tolist(),
        },
        "data_label": "Observed",
        "ratio_mode": "pull",
        "x_label": "Invariant mass m_{γγ}",
        "x_unit": "GeV",
        "y_unit": "Events",
        "title": "Diphoton mass spectrum and pulls (synthetic)",
    }


@matter_kind(
    "hist_ratio",
    positional=("bin_edges", "data_counts", "model_components"),
    example=_example_hist_ratio,
)
def hist_ratio(
    bin_edges: Sequence[float],
    data_counts: Sequence[float],
    model_components: Mapping[str, Sequence[float]] | Sequence[float],
    *,
    data_label: str = "Data",
    ratio_mode: str = "pull",
    x_label: str = "Invariant mass",
    x_unit: str = "GeV",
    y_unit: str = "Events",
    data_errors: Sequence[float] | None = None,
    y_scale: str = "linear",
    title: str | None = None,
    height_mm: float = 72.0,
    component_labels: bool = True,
) -> Any:
    """Stacked experimental/HEP histogram with observed data points and aligned pull or ratio panel.

    ``model_components`` maps component names to per-bin expected counts (stacked bottom to top),
    or may be a single 1-D total-model array. When ``data_errors`` is omitted, asymmetric 68%
    Garwood/Gehrels Poisson intervals are drawn on ``data_counts``; pulls are
    ``(Data − Model) / σ`` with ``σ = data_errors`` if supplied else Pearson ``√Model``.

    ``component_labels`` (default) names each stacked component on the plot: inside its
    band where the name fits, otherwise in clear space above the stack with a leader.
    """
    edges = as_1d(bin_edges, "bin_edges", min_len=3)
    if np.any(np.diff(edges) <= 0):
        fail("bin_edges must increase strictly.", "Sort bin_edges in strictly ascending order.")
    n_bins = len(edges) - 1
    counts = as_1d(data_counts, "data_counts", min_len=2)
    if len(counts) != n_bins:
        fail(
            f"data_counts has {len(counts)} bins, but bin_edges defines {n_bins} bins.",
            "Pass len(bin_edges) == len(data_counts) + 1.",
            rule="matter_length_mismatch",
        )
    if (counts < 0).any():
        fail("data_counts has negative entries.", "Pass non-negative event counts per bin.")

    comp_map: dict[str, np.ndarray] = {}
    if isinstance(model_components, Mapping):
        if not model_components:
            fail("model_components is empty.", "Pass at least one named model component.")
        for k_name, vals in model_components.items():
            cname = text_arg(k_name, "model_components key")
            carr = as_1d(vals, f"model_components[{cname!r}]", min_len=2)
            if len(carr) != n_bins:
                fail(
                    f"model_components[{cname!r}] has {len(carr)} bins, expected {n_bins}.",
                    "Every model component must match len(data_counts).",
                    rule="matter_length_mismatch",
                )
            if (carr < 0).any():
                fail(f"model_components[{cname!r}] has negative counts.", "Model counts per bin must be >= 0.")
            comp_map[cname] = carr
    else:
        carr = as_1d(model_components, "model_components", min_len=2)
        if len(carr) != n_bins:
            fail(
                f"model_components has {len(carr)} bins, expected {n_bins}.",
                "Pass one model count per bin.",
                rule="matter_length_mismatch",
            )
        if (carr < 0).any():
            fail("model_components has negative counts.", "Model counts per bin must be >= 0.")
        comp_map["Model"] = carr

    d_label = text_arg(data_label, "data_label")
    mode = one_of(ratio_mode, "ratio_mode", ("pull", "ratio"))
    yscale = one_of(y_scale, "y_scale", ("linear", "log"))
    x_lbl = text_arg(x_label, "x_label")
    x_u = str(x_unit or "").strip()
    y_u = str(y_unit or "").strip()
    height = as_float(height_mm, "height_mm", positive=True)
    if title is not None and not isinstance(title, str):
        fail("title must be text.", "Pass title= as a string.")
    label_comps = bool(component_labels)

    centers = 0.5 * (edges[:-1] + edges[1:])
    widths = np.diff(edges)
    model_total = np.sum(list(comp_map.values()), axis=0)

    if data_errors is not None:
        d_err = as_1d(data_errors, "data_errors", min_len=2)
        same_length(data_counts=counts, data_errors=d_err)
        if (d_err < 0).any():
            fail("data_errors has negative values.", "Pass non-negative uncertainties.")
        err_lo = d_err.copy()
        err_hi = d_err.copy()
        sigma = d_err.copy()
        has_uncertainty = bool(np.any(d_err > 0))
    else:
        err_lo, err_hi = _garwood_poisson_errors(counts)
        sigma = np.sqrt(np.maximum(model_total, 0.0))
        has_uncertainty = bool(np.any(err_hi > 0) or np.any(sigma > 0))

    valid_pull = sigma > 0.0
    pulls = np.full(n_bins, np.nan, dtype=float)
    pulls[valid_pull] = (counts[valid_pull] - model_total[valid_pull]) / sigma[valid_pull]

    valid_ratio = model_total > 0.0
    ratios = np.full(n_bins, np.nan, dtype=float)
    ratios[valid_ratio] = counts[valid_ratio] / model_total[valid_ratio]

    ndf = int(valid_pull.sum())
    chi2 = float(np.sum(pulls[valid_pull] ** 2)) if ndf > 0 else float("nan")
    chi2_ndf = chi2 / ndf if ndf > 0 else float("nan")
    total_events = float(np.sum(counts))
    if ndf > 0:
        abs_pulls = np.where(valid_pull, np.abs(pulls), -1.0)
        i_max = int(np.argmax(abs_pulls))
        max_pull = float(abs_pulls[i_max])
        max_pull_x = float(centers[i_max])
    else:
        max_pull = 0.0
        max_pull_x = float(centers[0])

    # ---- facts ------------------------------------------------------------------------
    total_val: int | float = int(round(total_events)) if abs(total_events - round(total_events)) < 1e-6 else round(total_events, 2)
    fact_list: list[Fact] = []
    if math.isfinite(chi2_ndf):
        fact_list.append(
            Fact(
                "chi2_ndf",
                round(chi2_ndf, 3),
                method=f"χ² = {chi2:.2f} over {ndf} bins",
            )
        )
    fact_list.append(
        Fact(
            "total_events",
            total_val,
            unit=_fmt_label(y_u, "plain"),
            method=f"sum of {d_label} across {n_bins} bins",
        )
    )
    if ndf > 0:
        fact_list.append(
            Fact(
                "max_pull",
                round(max_pull, 3),
                unit="σ",
                method=f"at {_fmt_label(x_lbl, 'plain')} = {_fmt_num(max_pull_x, 4)}"
                + (f" {_fmt_label(x_u, 'plain')}" if x_u else ""),
            )
        )

    # ---- drawing ----------------------------------------------------------------------
    def _draw(ax: Axes, m: MatterCtx) -> None:
        ax.set_axis_off()
        ax_top = ax.inset_axes([0.0, 0.30, 1.0, 0.70])
        ax_bot = ax.inset_axes([0.0, 0.0, 1.0, 0.25])
        clean_axes(ax_top, m, grid_x=False, grid_y=True)
        clean_axes(ax_bot, m, grid_x=False, grid_y=False)

        x_lo, x_hi = float(edges[0]), float(edges[-1])
        ax_top.set_xlim(x_lo, x_hi)
        ax_bot.set_xlim(x_lo, x_hi)
        ax_top.set_xticklabels([])

        # Stacked model components (background first, signal last/top in vivid accent).
        names_list = list(comp_map.keys())
        n_comp = len(names_list)
        accent0 = m.accent(0)
        other_cols = [c for c in (m.theme.series_colors or ()) if c != accent0]
        if not other_cols:
            other_cols = [m.accent(1)]
        # Backgrounds are context, so neutral: the first a light fill, the second a mid grey;
        # only a third background onward takes a series hue. The signal (last) is the accent.
        palette: list[str] = []
        for i in range(n_comp):
            if n_comp > 1 and i == n_comp - 1:
                palette.append(accent0)
            elif n_comp > 1 and i == 0:
                palette.append(m.theme.context_fill)
            elif n_comp > 1 and i == 1:
                palette.append(m.theme.muted)
            else:
                palette.append(other_cols[max(i - 2, 0) % len(other_cols)])
        base = np.zeros(n_bins, dtype=float)
        ex = np.repeat(edges, 2)[1:-1]
        bands: list[tuple[str, np.ndarray, np.ndarray, str]] = []
        for idx, (cname, carr) in enumerate(comp_map.items()):
            top_c = base + carr
            bands.append((cname, base.copy(), top_c.copy(), palette[idx]))
            y_lo_s = np.repeat(base, 2)
            y_hi_s = np.repeat(top_c, 2)
            alpha = 0.60 if idx == n_comp - 1 else (0.35 if idx == 0 and n_comp > 2 else (0.30 if idx == 1 and n_comp > 2 else 0.48))
            ax_top.fill_between(ex, y_lo_s, y_hi_s, facecolor=palette[idx], edgecolor="none", alpha=alpha, zorder=2 + idx * 0.1)
            base = top_c

        ax_top.plot(ex, np.repeat(model_total, 2), color=m.theme.muted if n_comp > 1 else accent0, lw=m.lw(0.9), zorder=4)

        # Observed data with error bars.
        if has_uncertainty:
            ax_top.errorbar(
                centers,
                counts,
                yerr=[err_lo, err_hi],
                fmt="o",
                color=m.theme.ink,
                ms=m.ms(3.2),
                elinewidth=m.lw(0.9),
                capsize=0.0,
                zorder=6,
            )
        else:
            ax_top.scatter(centers, counts, s=m.area(10.0), color=m.theme.ink, edgecolors="none", zorder=6)

        y_max = max(float(np.max(counts + err_hi)), float(np.max(model_total)), 1.0)
        if yscale == "log":
            ax_top.set_yscale("log")
            pos_vals = counts[counts > 0]
            y_min = max(0.5, 0.4 * float(pos_vals.min())) if pos_vals.size else 0.5
            y_top_lim = y_max * 2.4
            ax_top.set_ylim(y_min, y_top_lim)
            e0 = math.ceil(math.log10(y_min))
            e1 = math.floor(math.log10(y_top_lim))
            major_log = [10.0**k for k in range(e0, e1 + 1) if y_min <= 10.0**k <= y_top_lim]
            if len(major_log) >= 2:
                ax_top.set_yticks(major_log)
            ax_top.yaxis.set_minor_formatter(NullFormatter())
        else:
            ax_top.set_ylim(0.0, y_max * 1.16)

        y_top_lbl = f"{_fmt_label(y_u)} / bin" if y_u and "bin" not in y_u.lower() else _fmt_label(y_u or "Counts")
        ax_top.set_ylabel(y_top_lbl, fontsize=m.label_pt)

        # Bottom panel: pull or Data/Model ratio.
        if mode == "pull":
            ax_bot.axhspan(-1.0, 1.0, facecolor=m.theme.context_fill, edgecolor="none", alpha=0.35, zorder=1)
            ax_bot.axhline(0.0, color=m.theme.axis, lw=m.lw(0.75), ls="--", zorder=2)
            lim = max(3.0, math.ceil(max_pull + 0.5)) if ndf > 0 else 3.0
            lim = min(lim, 8.0)
            ax_bot.set_ylim(-lim, lim)
            tick_step = 2.0 if lim <= 4.5 else 3.0
            ax_bot.set_yticks([-tick_step, 0.0, tick_step])
            ax_bot.set_yticklabels([_fmt_num(-tick_step, 2), "0", _fmt_num(tick_step, 2)], fontsize=m.tick_pt)
            if valid_pull.any():
                ax_bot.bar(
                    centers[valid_pull],
                    pulls[valid_pull],
                    width=widths[valid_pull] * 0.72,
                    color=m.accent(0),
                    edgecolor="none",
                    alpha=0.82,
                    zorder=4,
                )
            ax_bot.set_ylabel(m.chem("(D − M)/σ"), fontsize=m.tick_pt)
        else:
            ax_bot.axhspan(0.9, 1.1, facecolor=m.theme.context_fill, edgecolor="none", alpha=0.35, zorder=1)
            ax_bot.axhline(1.0, color=m.theme.axis, lw=m.lw(0.75), ls="--", zorder=2)
            r_err_lo = np.where(valid_ratio, err_lo / np.where(valid_ratio, model_total, 1.0), 0.0)
            r_err_hi = np.where(valid_ratio, err_hi / np.where(valid_ratio, model_total, 1.0), 0.0)
            if valid_ratio.any():
                if has_uncertainty:
                    ax_bot.errorbar(
                        centers[valid_ratio],
                        ratios[valid_ratio],
                        yerr=[r_err_lo[valid_ratio], r_err_hi[valid_ratio]],
                        fmt="o",
                        color=m.theme.ink,
                        ms=m.ms(2.8),
                        elinewidth=m.lw(0.85),
                        capsize=0.0,
                        zorder=5,
                    )
                else:
                    ax_bot.scatter(centers[valid_ratio], ratios[valid_ratio], s=m.area(8.0), color=m.theme.ink, edgecolors="none", zorder=5)
                r_hi = min(max(float(np.nanmax(ratios + r_err_hi)), 1.35), 3.0)
                r_lo = max(min(float(np.nanmin(ratios - r_err_lo)), 0.65), 0.0)
            else:
                r_lo, r_hi = 0.5, 1.5
            ax_bot.set_ylim(r_lo, r_hi)
            ax_bot.set_yticks([round(r_lo, 1), 1.0, round(r_hi, 1)])
            ax_bot.set_ylabel("Data / Model", fontsize=m.tick_pt)

        ax_bot.set_xlabel(_axis_title(x_lbl, x_u), fontsize=m.label_pt)
        # Filter top-panel y-ticks strictly inside ylim so no tick pokes into the header above.
        if yscale == "log":
            yl0, yl1 = ax_top.get_ylim()
            ax_top.set_yticks([t for t in ax_top.get_yticks() if yl0 <= t <= yl1])
        m.refit(ax)
        if yscale != "log":
            _fit_ticks_1d(ax_top, "y", m, max_n=4, pt=m.tick_pt, min_gap_mm=1.0)
        _fit_ticks_1d(ax_bot, "x", m, max_n=5 if m.width_em >= NARROW_EM else 3, pt=m.tick_pt, min_gap_mm=1.2)
        ax_top.set_xticks(ax_bot.get_xticks())
        ax_top.set_xticklabels([])
        m.refit(ax)

        # Clean top-right χ²/ndf callout on the top panel when clear.
        if math.isfinite(chi2_ndf) and m.width_em >= NARROW_EM:
            ax_top.text(
                0.98,
                0.95,
                m.chem(f"χ^2/ndf = {chi2_ndf:.2f}"),
                transform=ax_top.transAxes,
                ha="right",
                va="top",
                fontsize=m.annot_pt,
                color=m.theme.ink,
                zorder=7,
            )
        if label_comps and yscale == "linear" and n_comp > 1 and m.width_em >= NARROW_EM:
            _label_stack(ax_top, m, edges, bands, centers, counts, err_lo, err_hi, model_total)

    err_desc = "supplied errors" if data_errors is not None else "68% Poisson intervals"
    note = f"bars: {err_desc}; lower: {'pulls' if mode == 'pull' else 'data/model'}"
    if not label_comps or yscale != "linear":
        note = f"{note}; stacked: {', '.join(comp_map.keys())}"

    data = {
        "bin_edges": edges,
        "bin_centers": centers,
        "data_counts": counts,
        "data_errors_lo": err_lo,
        "data_errors_hi": err_hi,
        "has_uncertainty": has_uncertainty,
        "model_components": comp_map,
        "model_total": model_total,
        "pulls": pulls,
        "ratios": ratios,
        "ratio_mode": mode,
        "chi2": chi2,
        "ndf": ndf,
        "chi2_ndf": chi2_ndf,
        "total_events": total_events,
        "max_pull": max_pull,
        "x_label": x_lbl,
        "x_unit": x_u,
        "y_unit": y_u,
        "component_labels": label_comps,
    }
    return matter_panel(
        "hist_ratio",
        _draw,
        title=title or f"{_fmt_label(x_lbl, 'unicode')} distribution",
        label=y_u or "Events",
        unit="per bin" if y_u and "bin" not in y_u.lower() else None,
        height_mm=height,
        describe=f"Stacked histogram ({n_bins} bins, {total_val} events) with {mode} panel",
        facts=fact_list,
        measure_note=note,
        data=data,
    )


# --------------------------------------------------------------------------- #
# 3. Magnetic / Ferroelectric Hysteresis Loop: matter.hysteresis
# --------------------------------------------------------------------------- #


def _example_hysteresis() -> dict[str, Any]:
    """Synthetic ferromagnetic M(H) loop with Ms = 3.2 μB/f.u. and Hc = 0.45 T."""
    h_down = np.linspace(2.0, -2.0, 121)
    h_up = np.linspace(-2.0, 2.0, 121)[1:]
    m_sat, h_c, width = 3.2, 0.45, 0.35
    m_down = m_sat * np.tanh((h_down + h_c) / width)
    m_up = m_sat * np.tanh((h_up - h_c) / width)
    field = np.concatenate([h_down, h_up])
    mag = np.concatenate([m_down, m_up])
    return {
        "field": np.round(field, 4).tolist(),
        "polarization": np.round(mag, 4).tolist(),
        "sweep": "full",
        "field_label": "H",
        "field_unit": "T",
        "y_label": "M",
        "y_unit": "μ_B f.u.^-1",
        "show_arrows": True,
        "title": "Ferromagnetic M(H) hysteresis loop (synthetic)",
    }


def _zero_crossings(x: np.ndarray, y: np.ndarray, closed: bool = True) -> list[float]:
    """Interpolated values of ``y`` where ``x`` crosses 0 along an ordered curve."""
    n = len(x)
    count = n if closed else n - 1
    out: list[float] = []
    for i in range(count):
        j = (i + 1) % n
        x0, x1 = float(x[i]), float(x[j])
        y0, y1 = float(y[i]), float(y[j])
        if x0 == 0.0:
            val = y0
        elif x0 * x1 < 0.0:
            t = -x0 / (x1 - x0)
            val = y0 + t * (y1 - y0)
        else:
            continue
        if not out or abs(val - out[-1]) > 1e-6 * max(1.0, abs(val)):
            out.append(val)
    return out


@matter_kind("hysteresis", positional=("field", "polarization"), example=_example_hysteresis)
def hysteresis(
    field: Sequence[float],
    polarization: Sequence[float],
    *,
    sweep: str = "full",
    field_label: str = "H",
    field_unit: str = "T",
    y_label: str = "M",
    y_unit: str = "μ_B f.u.^-1",
    show_arrows: bool = True,
    title: str | None = None,
    height_mm: float = 64.0,
) -> Any:
    """Magnetic ``M(H)`` or ferroelectric ``P(E)`` hysteresis loop with sweep arrows.

    Auto-computes saturation ``(max − min)/2``, remanence (mean ``|y|`` at zero field),
    coercivity (mean ``|field|`` at zero ``y``), and enclosed hysteresis loop area
    ``∮ y d(field)``. Saturation, remanence and coercivity are marked alike on the loop
    (one dot style, one label style), each label placed only where it is clear.
    """
    h = as_1d(field, "field", min_len=4)
    p = as_1d(polarization, "polarization", min_len=4)
    same_length(field=h, polarization=p)
    sw = one_of(sweep, "sweep", ("full", "half", "virgin"))
    f_lbl = text_arg(field_label, "field_label")
    y_lbl = text_arg(y_label, "y_label")
    f_u = str(field_unit or "").strip()
    y_u = str(y_unit or "").strip()
    arrows = bool(show_arrows)
    height = as_float(height_mm, "height_mm", positive=True)
    if title is not None and not isinstance(title, str):
        fail("title must be text.", "Pass title= as a string.")

    closed = sw == "full"
    m_sat = 0.5 * (float(np.max(p)) - float(np.min(p)))
    rem_vals = _zero_crossings(h, p, closed=closed)
    coer_vals = _zero_crossings(p, h, closed=closed)
    remanence = float(np.mean(np.abs(rem_vals))) if rem_vals else None
    coercivity = float(np.mean(np.abs(coer_vals))) if coer_vals else None
    loop_area = 0.5 * abs(float(np.sum(h * np.roll(p, -1) - np.roll(h, -1) * p))) if closed else 0.0

    y_u_plain = _fmt_label(y_u, "plain")
    f_u_plain = _fmt_label(f_u, "plain")
    area_u_plain = f"{y_u_plain}·{f_u_plain}" if (y_u_plain and f_u_plain) else ""

    # ---- facts ------------------------------------------------------------------------
    fact_list: list[Fact] = [
        Fact("saturation", round(m_sat, 4), unit=y_u_plain, method="half peak-to-peak amplitude (max − min)/2")
    ]
    if remanence is not None:
        fact_list.append(
            Fact(
                "remanence",
                round(remanence, 4),
                unit=y_u_plain,
                method=f"mean |{_fmt_label(y_lbl, 'plain')}| at {_fmt_label(f_lbl, 'plain')} = 0 crossings",
            )
        )
    if coercivity is not None:
        fact_list.append(
            Fact(
                "coercivity",
                round(coercivity, 4),
                unit=f_u_plain,
                method=f"mean |{_fmt_label(f_lbl, 'plain')}| at {_fmt_label(y_lbl, 'plain')} = 0 crossings",
            )
        )
    if closed and loop_area > 0:
        fact_list.append(
            Fact(
                "hysteresis_loss",
                round(loop_area, 4),
                unit=area_u_plain,
                method=f"enclosed loop area ∮ {_fmt_label(y_lbl, 'plain')} d{_fmt_label(f_lbl, 'plain')}",
            )
        )

    # ---- drawing ----------------------------------------------------------------------
    def _draw(ax: Axes, m: MatterCtx) -> None:
        clean_axes(ax, m, grid_x=False, grid_y=False)
        accent = m.accent(0)
        mark_col = m.accent(1) if len(m.theme.accent_colors or ()) > 1 else m.theme.ink

        h_span = max(float(h.max() - h.min()), 1e-9)
        p_span = max(float(p.max() - p.min()), 1e-9)
        ax.set_xlim(float(h.min()) - 0.03 * h_span, float(h.max()) + 0.03 * h_span)
        ax.set_ylim(float(p.min()) - 0.06 * p_span, float(p.max()) + 0.06 * p_span)
        ax.set_xlabel(_axis_title(f_lbl, f_u), fontsize=m.label_pt)
        ax.set_ylabel(_axis_title(y_lbl, y_u), fontsize=m.label_pt)
        m.refit(ax)
        _fit_ticks_1d(ax, "x", m, max_n=5 if m.width_em >= NARROW_EM else 3, pt=m.tick_pt, min_gap_mm=1.2)
        _fit_ticks_1d(ax, "y", m, max_n=5, pt=m.tick_pt, min_gap_mm=1.0)

        # Zero crosshairs.
        ax.axhline(0.0, color=m.theme.grid, lw=m.lw(0.75), zorder=1)
        ax.axvline(0.0, color=m.theme.grid, lw=m.lw(0.75), zorder=1)

        if closed:
            ax.fill(h, p, facecolor=accent, edgecolor="none", alpha=0.09, zorder=2)
        ax.plot(h, p, color=accent, lw=m.lw(1.35), zorder=4)

        # Directional sweep arrows on upper & lower branches.
        if arrows and len(h) >= 8:
            dh = np.diff(h)
            dec_idx = np.where(dh < 0)[0]
            inc_idx = np.where(dh > 0)[0]
            for seg_idx in (dec_idx, inc_idx):
                if len(seg_idx) < 3:
                    continue
                mid = int(seg_idx[len(seg_idx) // 2])
                nxt = min(mid + 1, len(h) - 1)
                if math.hypot(float(h[nxt] - h[mid]), float(p[nxt] - p[mid])) <= 1e-12:
                    continue
                ax.add_patch(
                    FancyArrowPatch(
                        (float(h[mid]), float(p[mid])),
                        (float(h[nxt]), float(p[nxt])),
                        arrowstyle="-|>",
                        mutation_scale=m.ms(8.0),
                        linewidth=m.lw(1.1),
                        color=accent,
                        zorder=6,
                    )
                )

        # Saturation, remanence and coercivity: one dot style and one label style, each label
        # drawn only where it is clear (LabelPlacer).
        placer = LabelPlacer(ax, m, pt=m.annot_pt, margin_mm=0.9)
        placer.add_path(h, p, width_mm=1.8)
        placer.add_zero_line()
        y0_lim, y1_lim = ax.get_ylim()
        placer.add_path([0.0, 0.0], [y0_lim, y1_lim], width_mm=1.4)
        narrow = m.width_em < NARROW_EM
        lab_col = m.ctx.text_color(mark_col)
        sym = f_lbl if len(f_lbl) <= 2 else "H"
        ysym = y_lbl if len(y_lbl) <= 2 else "M"
        marks: list[tuple[float, float, str, tuple[str, ...]]] = []
        # Saturation is marked mid-plateau (the median field where the response is within 2% of
        # its maximum), so its label can sit under the plateau rather than at the frame edge.
        plateau = np.flatnonzero(p >= float(np.max(p)) - 0.02 * p_span)
        i_sat = int(plateau[np.argsort(h[plateau])[len(plateau) // 2]])
        marks.append(
            (
                float(h[i_sat]),
                float(p[i_sat]),
                f"{ysym}_s = {_fmt_num(m_sat, 3)}",
                ("below", "below_left", "below_right", "above"),
            )
        )
        if remanence is not None:
            pos_r = [v for v in rem_vals if v > 0]
            mr_y = pos_r[0] if pos_r else rem_vals[0]
            marks.append((0.0, float(mr_y), f"{ysym}_r = {_fmt_num(remanence, 3)}", ("above_left", "left", "above", "below_left")))
        if coercivity is not None:
            pos_c = [v for v in coer_vals if v > 0]
            hc_x = pos_c[0] if pos_c else coer_vals[0]
            marks.append(
                (
                    float(hc_x),
                    0.0,
                    f"{sym}_c = {_fmt_num(coercivity, 3)}" + (f" {f_u}" if f_u else ""),
                    ("below_right", "right", "below", "above_right", "above_left"),
                )
            )
        for mx, my, _txt, _prefs in marks:
            ax.scatter([mx], [my], s=m.area(16.0), color=mark_col, edgecolors=m.theme.background,
                       linewidths=m.lw(0.5), zorder=6)
            placer.add_points([mx], [my], r_mm=1.0)
        if not narrow:
            for mx, my, txt, prefs in marks:
                spot = placer.place(
                    Label(mx, my, m.chem(txt), lab_col, weight="bold", prefs=prefs, gap_mm=1.6, optional=True)
                )
                if spot is not None and spot.clear:
                    draw_label(ax, m, spot, m.annot_pt)

    note = "arrows: sweep direction" if arrows else f"{sw} sweep"

    data = {
        "field": h,
        "polarization": p,
        "sweep": sw,
        "field_label": f_lbl,
        "field_unit": f_u,
        "y_label": y_lbl,
        "y_unit": y_u,
        "show_arrows": arrows,
        "saturation": m_sat,
        "remanence": remanence,
        "coercivity": coercivity,
        "hysteresis_loss": loop_area if closed else None,
    }
    return matter_panel(
        "hysteresis",
        _draw,
        title=title or f"{_fmt_label(y_lbl, 'unicode')}({_fmt_label(f_lbl, 'unicode')}) hysteresis loop",
        label=_fmt_label(y_lbl, "unicode"),
        unit=_fmt_label(y_u, "unicode") or None,
        height_mm=height,
        describe=f"Hysteresis loop ({sw} sweep; saturation {_fmt_num(m_sat, 3)}"
        + (f" {y_u_plain}" if y_u_plain else "")
        + ")",
        facts=fact_list,
        measure_note=note,
        data=data,
    )


# --------------------------------------------------------------------------- #
# 4. ARPES 2D Photoemission Map: matter.arpes
# --------------------------------------------------------------------------- #


def _example_arpes() -> dict[str, Any]:
    """Synthetic ARPES parabolic surface state (Au(111) Shockley-like) with Fermi cutoff."""
    k = np.linspace(-0.35, 0.35, 71)
    e = np.linspace(-0.65, 0.15, 65)
    kk, ee = np.meshgrid(k, e)
    e_band = -0.45 + 7.5 * kk**2
    spectral = 1.0 / ((ee - e_band) ** 2 + 0.045**2)
    fermi_dirac = 1.0 / (1.0 + np.exp(ee / 0.025))
    intensity = spectral * fermi_dirac + 4.0 * np.exp(-((ee + 0.55) / 0.4) ** 2)
    intensity = intensity / float(intensity.max())
    return {
        "k": np.round(k, 4).tolist(),
        "energy": np.round(e, 4).tolist(),
        "intensity": np.round(intensity, 4).tolist(),
        "fermi_energy": 0.0,
        "k_label": "k_∥",
        "k_unit": "Å^-1",
        "energy_unit": "eV",
        "edc_k": 0.0,
        "mdc_e": -0.05,
        "cmap": "magma",
        "title": "Surface-state ARPES dispersion (synthetic)",
    }


@matter_kind("arpes", positional=("k", "energy", "intensity"), example=_example_arpes)
def arpes(
    k: Sequence[float],
    energy: Sequence[float],
    intensity: Sequence[Sequence[float]],
    *,
    fermi_energy: float | None = 0.0,
    k_label: str = "k_∥",
    k_unit: str = "Å^-1",
    energy_unit: str = "eV",
    edc_k: float | None = None,
    mdc_e: float | None = None,
    cmap: str = "magma",
    title: str | None = None,
    height_mm: float = 68.0,
) -> Any:
    """2D angle-resolved photoemission spectroscopy (ARPES) map ``I(k, E − E_F)``.

    Draws the photoemission intensity map with a dashed Fermi-level reference line at ``E_F``
    (when inside the energy window), a perceptually uniform colour bar, and optional right-hand
    EDC (at ``edc_k``) and/or top MDC (at ``mdc_e``) marginal slices (automatically simplified
    when ``m.width_em < 24``).
    """
    k_arr = as_1d(k, "k", min_len=3)
    if np.any(np.diff(k_arr) <= 0):
        fail("k must increase strictly.", "Sort the momentum axis k in ascending order.")
    e_arr = as_1d(energy, "energy", min_len=3)
    if np.any(np.diff(e_arr) <= 0):
        fail("energy must increase strictly.", "Sort the energy axis in ascending order.")
    z = as_2d(intensity, "intensity", min_shape=(3, 3), allow_nan=True)
    if z.shape != (len(e_arr), len(k_arr)):
        fail(
            f"intensity has shape {tuple(z.shape)}, expected ({len(e_arr)}, {len(k_arr)}) for (energy, k).",
            "Pass intensity with rows along energy and columns along k.",
            rule="matter_length_mismatch",
        )
    ef = as_float(fermi_energy, "fermi_energy") if fermi_energy is not None else None
    k_lbl = text_arg(k_label, "k_label")
    k_u = str(k_unit or "").strip()
    e_u = str(energy_unit or "").strip()
    cmap_name = text_arg(cmap, "cmap")
    if cmap_name not in mpl.colormaps:
        fail(f"Unknown colormap {cmap_name!r}.", "Pass a Matplotlib colormap name such as 'magma', 'inferno', or 'viridis'.")
    height = as_float(height_mm, "height_mm", positive=True)
    if title is not None and not isinstance(title, str):
        fail("title must be text.", "Pass title= as a string.")

    e_rel = e_arr - ef if ef is not None else e_arr.copy()
    k_lo, k_hi = float(k_arr[0]), float(k_arr[-1])
    e_lo, e_hi = float(e_rel[0]), float(e_rel[-1])
    fermi_in_range = bool(ef is not None and e_lo <= 0.0 <= e_hi)

    edc_val = None
    if edc_k is not None:
        edc_val = as_float(edc_k, "edc_k", minimum=k_lo, maximum=k_hi)
    mdc_val = None
    if mdc_e is not None:
        mdc_val = as_float(mdc_e, "mdc_e", minimum=e_lo, maximum=e_hi)

    z_max = float(np.nanmax(z))
    z_min = float(np.nanmin(z))
    z_span = max(z_max - z_min, 1e-12)
    z_norm = (z - z_min) / z_span

    # ---- computed facts ---------------------------------------------------------------
    i_peak, j_peak = np.unravel_index(int(np.nanargmax(z)), z.shape)
    peak_e = float(e_rel[i_peak])
    peak_k = float(k_arr[j_peak])

    # Bandwidth: energy span of band ridges where column peak >= 25% of global max (below E_F + margin).
    occ_mask = (e_rel <= 0.02) if fermi_in_range else np.ones(len(e_rel), dtype=bool)
    z_occ = z_norm[occ_mask]
    e_occ = e_rel[occ_mask]
    ridge_e: list[float] = []
    if z_occ.size:
        for j in range(len(k_arr)):
            col = z_occ[:, j]
            if np.isfinite(col).any() and float(np.nanmax(col)) >= 0.25:
                ridge_e.append(float(e_occ[int(np.nanargmax(col))]))
    bandwidth = float(max(ridge_e) - min(ridge_e)) if len(ridge_e) >= 2 else float(e_hi - e_lo)

    k_u_plain = _fmt_label(k_u, "plain")
    e_u_plain = _fmt_label(e_u, "plain")
    fact_list: list[Fact] = []
    if ef is not None:
        fact_list.append(
            Fact("fermi_level", round(ef, 4), unit=e_u_plain, method="Fermi energy E_F reference")
        )
    fact_list.append(
        Fact("bandwidth", round(bandwidth, 4), unit=e_u_plain, method="energy span of band dispersion ridge")
    )
    fact_list.append(
        Fact(
            "peak_k",
            round(peak_k, 4),
            unit=k_u_plain,
            method=f"momentum of maximum intensity (at E − E_F = {_fmt_num(peak_e, 3)} {e_u_plain})"
            if ef is not None
            else f"momentum of maximum intensity (at E = {_fmt_num(peak_e, 3)} {e_u_plain})",
        )
    )

    # ---- drawing ----------------------------------------------------------------------
    def _draw(ax: Axes, m: MatterCtx) -> None:
        narrow = m.width_em < NARROW_EM
        show_edc = edc_val is not None and not narrow
        show_mdc = mdc_val is not None and not narrow
        ax.set_axis_off()

        w_map = 0.67 if show_edc else 0.85
        h_map = 0.72 if show_mdc else 1.0
        ax_map = ax.inset_axes([0.0, 0.0, w_map, h_map])
        cb_x0 = (w_map + 0.24) if show_edc else (w_map + 0.04)
        cax = ax.inset_axes([cb_x0, 0.0, 0.04, h_map])
        cax.set_label("<colorbar>")

        clean_axes(ax_map, m, grid_x=False, grid_y=False)
        for side in ("top", "right"):
            ax_map.spines[side].set_visible(True)
            ax_map.spines[side].set_color(m.theme.axis)
            ax_map.spines[side].set_linewidth(m.lw(m.theme.axis_lw))

        mesh = ax_map.pcolormesh(k_arr, e_rel, z_norm, shading="auto", cmap=cmap_name, vmin=0.0, vmax=1.0, rasterized=True)
        ax_map.set_xlim(k_lo, k_hi)
        ax_map.set_ylim(e_lo, e_hi)
        ax_map.set_xlabel(_axis_title(k_lbl, k_u), fontsize=m.label_pt)
        y_title = m.chem(f"E − E_F ({e_u})") if ef is not None and e_u else (m.chem("E − E_F") if ef is not None else _axis_title("E", e_u))
        ax_map.set_ylabel(y_title, fontsize=m.label_pt)

        # Fermi level line.
        if fermi_in_range:
            ax_map.axhline(0.0, color="#FFFFFF", lw=m.lw(0.95), ls="--", alpha=0.92, zorder=5)
            t_ef = ax_map.text(
                k_hi - 0.03 * (k_hi - k_lo),
                0.0 + 0.03 * (e_hi - e_lo),
                m.chem("E_F"),
                ha="right",
                va="bottom",
                fontsize=m.annot_pt,
                fontweight="bold",
                color="#FFFFFF",
                zorder=7,
                path_effects=[patheffects.withStroke(linewidth=m.lw(1.2), foreground="#111111")],
            )
            t_ef._mintfig_heatmap_text = True  # type: ignore[attr-defined]

        # Colorbar.
        cb = ax.figure.colorbar(mesh, cax=cax)
        if cb.dividers is not None:
            cb.dividers.set_visible(False)
        cb.set_ticks([0.0, 0.5, 1.0])
        cb.set_ticklabels(["0", "0.5", "1"])
        cb.ax.tick_params(colors=m.theme.ink, labelsize=m.fine_pt, length=m.lw(2.2), width=m.lw(0.75))
        cb.outline.set_edgecolor(m.theme.axis)
        cb.outline.set_linewidth(m.lw(0.75))
        cb.set_label(m.chem("I/I_max"), fontsize=m.tick_pt, color=m.theme.ink, labelpad=2.0)

        # Optional right-hand EDC slice.
        if show_edc and edc_val is not None:
            j_edc = int(np.argmin(np.abs(k_arr - edc_val)))
            edc_curve = z_norm[:, j_edc]
            ax_map.axvline(float(k_arr[j_edc]), color="#FFFFFF", lw=m.lw(0.75), ls=":", alpha=0.75, zorder=4)
            ax_edc = ax.inset_axes([w_map + 0.035, 0.0, 0.165, h_map])
            clean_axes(ax_edc, m, grid_x=False, grid_y=False)
            ax_edc.set_ylim(e_lo, e_hi)
            ax_edc.set_xlim(0.0, 1.12)
            ax_edc.set_yticks([])
            ax_edc.set_xticks([])
            ax_edc.set_xlabel("EDC", fontsize=m.tick_pt)
            if fermi_in_range:
                ax_edc.axhline(0.0, color=m.theme.muted, lw=m.lw(0.75), ls="--", zorder=2)
            ax_edc.fill_betweenx(e_rel, 0.0, edc_curve, facecolor=m.accent(0), edgecolor="none", alpha=0.2, zorder=2)
            ax_edc.plot(edc_curve, e_rel, color=m.accent(0), lw=m.lw(1.1), zorder=3)

        # Optional top MDC slice.
        if show_mdc and mdc_val is not None:
            i_mdc = int(np.argmin(np.abs(e_rel - mdc_val)))
            mdc_curve = z_norm[i_mdc, :]
            ax_map.axhline(float(e_rel[i_mdc]), color="#FFFFFF", lw=m.lw(0.75), ls=":", alpha=0.75, zorder=4)
            ax_mdc = ax.inset_axes([0.0, h_map + 0.05, w_map, 1.0 - h_map - 0.05])
            clean_axes(ax_mdc, m, grid_x=False, grid_y=False)
            ax_mdc.set_xlim(k_lo, k_hi)
            ax_mdc.set_ylim(0.0, 1.15)
            ax_mdc.set_xticks([])
            ax_mdc.set_yticks([])
            ax_mdc.set_ylabel("MDC", fontsize=m.tick_pt)
            ax_mdc.fill_between(k_arr, 0.0, mdc_curve, facecolor=m.accent(1), edgecolor="none", alpha=0.2, zorder=2)
            ax_mdc.plot(k_arr, mdc_curve, color=m.accent(1), lw=m.lw(1.1), zorder=3)

        m.refit(ax)
        _fit_ticks_1d(ax_map, "x", m, max_n=5 if not narrow else 3, pt=m.tick_pt, min_gap_mm=1.2)
        _fit_ticks_1d(ax_map, "y", m, max_n=5, pt=m.tick_pt, min_gap_mm=1.0)

    # One line: the colour bar and the E_F tag say the rest; cut positions are drawn dotted.
    cuts = [c for c, v in (("EDC", edc_val), ("MDC", mdc_val)) if v is not None]
    parts = [f"dotted: {'cuts' if len(cuts) > 1 else 'cut'}"] if cuts else []
    if not cuts and fermi_in_range:
        parts.append("dashed: E_F")

    data = {
        "k": k_arr,
        "energy": e_arr,
        "energy_rel": e_rel,
        "intensity": z,
        "fermi_energy": ef,
        "fermi_in_range": fermi_in_range,
        "fermi_marked": fermi_in_range,
        "k_label": k_lbl,
        "k_unit": k_u,
        "energy_unit": e_u,
        "edc_k": edc_val,
        "mdc_e": mdc_val,
        "cmap": cmap_name,
        "colorbar": True,
        "bandwidth": bandwidth,
        "peak_k": peak_k,
        "peak_energy": peak_e,
    }
    return matter_panel(
        "arpes",
        _draw,
        title=title or "ARPES electronic dispersion",
        label="Photoemission intensity",
        unit="I/I_max",
        height_mm=height,
        describe=f"ARPES intensity map ({len(e_arr)}×{len(k_arr)}; bandwidth {_fmt_num(bandwidth, 3)} {e_u_plain})",
        facts=fact_list,
        measure_note="; ".join(parts) or None,
        data=data,
    )


# --------------------------------------------------------------------------- #
# 5. 3D Orthographic Quantum Bloch Sphere: matter.bloch
# --------------------------------------------------------------------------- #


def _example_bloch() -> dict[str, Any]:
    """Synthetic damped Rabi / Ramsey precession spiral from |0> toward the equatorial plane."""
    t = np.linspace(0.0, 2.2 * np.pi, 90)
    decay = np.exp(-0.08 * t)
    theta = 0.42 * t
    phi = 1.65 * t
    rx = decay * np.sin(theta) * np.cos(phi)
    ry = decay * np.sin(theta) * np.sin(phi)
    rz = decay * np.cos(theta)
    traj = np.column_stack([rx, ry, rz])
    return {
        "trajectory": np.round(traj, 4).tolist(),
        "target": [1.0, 0.0, 0.0],
        "elev": 22.0,
        "azim": -55.0,
        "show_axes": True,
        "title": "Damped single-qubit evolution (synthetic)",
    }


def _parse_vec3(value: Any, name: str) -> np.ndarray:
    arr = as_1d(value, name, min_len=3)
    if len(arr) != 3:
        fail(f"{name} must be a 3-component Bloch vector [rx, ry, rz], got length {len(arr)}.", f"Pass {name}=[rx, ry, rz].")
    return arr


def _split_front_back_arc(pts_cam: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Split a closed 3D projected curve (N, 3) into contiguous front (z>=0) and back (z<0) runs."""
    front: list[np.ndarray] = []
    back: list[np.ndarray] = []
    n = len(pts_cam)
    if n < 2:
        return front, back
    cur = [pts_cam[0]]
    cur_front = bool(pts_cam[0, 2] >= 0.0)
    for i in range(1, n):
        p0, p1 = pts_cam[i - 1], pts_cam[i]
        is_f = bool(p1[2] >= 0.0)
        if is_f == cur_front:
            cur.append(p1)
        else:
            dz = float(p1[2] - p0[2])
            t = -float(p0[2]) / dz if abs(dz) > 1e-12 else 0.5
            mid = p0 + t * (p1 - p0)
            cur.append(mid)
            (front if cur_front else back).append(np.asarray(cur, dtype=float))
            cur = [mid, p1]
            cur_front = is_f
    (front if cur_front else back).append(np.asarray(cur, dtype=float))
    return front, back


@matter_kind("bloch", positional=("trajectory",), example=_example_bloch)
def bloch(
    trajectory: Sequence[Sequence[float]] | None = None,
    *,
    states: Sequence[Sequence[float]] | Mapping[str, Sequence[float]] | None = None,
    labels: Sequence[str] | None = None,
    target: Sequence[float] | None = None,
    elev: float = 22.0,
    azim: float = -55.0,
    show_axes: bool = True,
    title: str | None = None,
    height_mm: float = 68.0,
    readout: str | None = "auto",
) -> Any:
    """Publication-grade 3D orthographic Bloch sphere for single-qubit states and trajectories.

    Accepts a continuous state evolution ``trajectory`` (``(N, 3)`` Bloch vectors) and/or
    discrete ``states`` (``(M, 3)`` array or ``{label: [rx, ry, rz]}`` mapping), plus an
    optional ``target`` Bloch vector. Computes final state purity
    ``Tr(ρ²) = (1 + |r|²)/2``, Bloch radius ``|r|``, polar angle ``θ``, and single-qubit
    Uhlmann fidelity to ``target``.

    ``readout`` writes one computed number beside the final state: ``"purity"``,
    ``"radius"`` (``|r|``) or ``"fidelity"`` (needs ``target``); ``"auto"`` (default) is
    ``"purity"`` for a trajectory and nothing for discrete states; ``None`` draws none.
    The sphere fills the panel, leaving room only for the pole labels.
    """
    if trajectory is None and states is None:
        fail(
            "pass at least one of trajectory= or states=.",
            "Pass trajectory=[[rx, ry, rz], ...] or states={'|ψ⟩': [rx, ry, rz], ...}.",
        )

    traj_arr: np.ndarray | None = None
    if trajectory is not None:
        traj_arr = as_2d(trajectory, "trajectory", min_shape=(2, 3))
        if traj_arr.shape[1] != 3:
            fail(
                f"trajectory has {traj_arr.shape[1]} columns, expected 3 ([rx, ry, rz]).",
                "Pass trajectory as shape (N, 3) Bloch coordinates.",
                rule="matter_length_mismatch",
            )

    state_vecs: list[np.ndarray] = []
    state_labels: list[str] = []
    if states is not None:
        if isinstance(states, Mapping):
            if not states:
                fail("states mapping is empty.", "Pass at least one named Bloch vector in states=.")
            if labels is not None:
                fail("labels= cannot be combined with a {label: vector} states mapping.", "Drop labels=.")
            for k_nm, vec in states.items():
                state_labels.append(text_arg(k_nm, "states key"))
                state_vecs.append(_parse_vec3(vec, f"states[{k_nm!r}]"))
        else:
            if isinstance(states, (str, bytes)) or np.isscalar(states):
                fail("states must be a 3-vector, list of 3-vectors, or {label: vector} map.", "Pass states=[[rx, ry, rz], ...].")
            raw = np.asarray(states, dtype=float)
            if raw.ndim == 1:
                state_vecs = [_parse_vec3(raw, "states")]
            else:
                mat = as_2d(raw, "states", min_shape=(1, 3))
                if mat.shape[1] != 3:
                    fail(
                        f"states has {mat.shape[1]} columns, expected 3 ([rx, ry, rz]).",
                        "Pass states with shape (M, 3).",
                        rule="matter_length_mismatch",
                    )
                state_vecs = [mat[i] for i in range(mat.shape[0])]
            if labels is not None:
                if isinstance(labels, (str, bytes)) or not isinstance(labels, Sequence) or len(labels) != len(state_vecs):
                    fail(
                        f"labels must have {len(state_vecs)} name(s) matching states.",
                        "Pass one label per state in labels=.",
                        rule="matter_length_mismatch",
                    )
                state_labels = [text_arg(lb, f"labels[{i}]") for i, lb in enumerate(labels)]
            else:
                state_labels = [f"|ψ_{i + 1}⟩" for i in range(len(state_vecs))]
    elif labels is not None:
        fail("labels= requires states=.", "Pass states= alongside labels=, or drop labels=.")

    target_vec = _parse_vec3(target, "target") if target is not None else None
    read_kind = None if readout is None else one_of(readout, "readout", ("auto", "purity", "radius", "fidelity"))
    if read_kind == "auto":
        read_kind = "purity" if trajectory is not None else None
    if read_kind == "fidelity" and target_vec is None:
        fail("readout='fidelity' needs target=.", "Pass target=[rx, ry, rz], or readout='purity'.")
    elev_deg = as_float(elev, "elev", minimum=-90.0, maximum=90.0)
    azim_deg = as_float(azim, "azim")
    height = as_float(height_mm, "height_mm", positive=True)
    if title is not None and not isinstance(title, str):
        fail("title must be text.", "Pass title= as a string.")

    # ---- computed quantum state facts -------------------------------------------------
    final_vec = traj_arr[-1] if traj_arr is not None else state_vecs[-1]
    r_final = float(np.linalg.norm(final_vec))
    purity = 0.5 * (1.0 + r_final**2)
    theta_deg = math.degrees(math.acos(float(np.clip(final_vec[2] / r_final, -1.0, 1.0)))) if r_final > 1e-12 else 0.0
    phi_deg = math.degrees(math.atan2(float(final_vec[1]), float(final_vec[0]))) if r_final > 1e-12 else 0.0

    fidelity: float | None = None
    if target_vec is not None:
        t_norm = float(np.linalg.norm(target_vec))
        dot = float(final_vec @ target_vec)
        mixed_term = math.sqrt(max(0.0, 1.0 - r_final**2) * max(0.0, 1.0 - t_norm**2))
        fidelity = 0.5 * (1.0 + dot + mixed_term)

    all_vecs: list[np.ndarray] = []
    if traj_arr is not None:
        all_vecs.extend(traj_arr)
    all_vecs.extend(state_vecs)
    radii = np.array([float(np.linalg.norm(v)) for v in all_vecs], dtype=float)
    max_radius = float(radii.max()) if radii.size else 0.0

    r_txt = ""
    if read_kind is not None:
        value = {"purity": purity, "radius": r_final, "fidelity": fidelity}[read_kind]
        r_txt = f"purity {float(value):.2f}" if read_kind == "purity" else f"{'|r|' if read_kind == 'radius' else 'F'} = {float(value):.2f}"

    fact_list: list[Fact] = [
        Fact("purity", round(purity, 4), method="Tr(ρ²) = (1 + |r|²)/2 of final state"),
        Fact("bloch_radius", round(r_final, 4), method="Bloch vector length |r| of final state"),
        Fact("theta_deg", round(theta_deg, 2), unit="°", method="polar angle θ = arccos(rz / |r|)"),
    ]
    if fidelity is not None:
        fact_list.append(Fact("fidelity_to_target", round(fidelity, 4), method="single-qubit Uhlmann fidelity F(ρ, σ)"))

    # ---- drawing ----------------------------------------------------------------------
    def _draw(ax: Axes, m: MatterCtx) -> None:
        ax.set_facecolor(m.theme.background)
        ax.set_axis_off()
        m.refit(ax)
        w_mm, h_mm = m.axes_mm(ax)

        cam = _camera_matrix(elev_deg, azim_deg)
        accent = m.accent(0)
        sec_col = m.accent(1) if len(m.theme.accent_colors or ()) > 1 else m.theme.ink
        ink = m.theme.ink
        muted = m.theme.muted

        # Equal-aspect limits: the sphere fills the panel, less room for the pole labels
        # (one label height above and below, one label width at the sides) and, on the final
        # state's side, the readout; the sphere shifts away from the readout.
        pole_pt = m.label_pt
        lab_h = pole_pt * PT_TO_MM * 1.35 + 1.6
        room = [m.text_mm(r"$|+\rangle$", pole_pt, "bold") + 2.0] * 2  # left, right
        if r_txt:
            side = 0 if float((final_vec @ cam.T)[0]) < 0 else 1
            room[side] = max(room[side], m.text_mm(r_txt, pole_pt, "bold") + 2.5)
        r_out = max(1.0, max_radius * 1.04)
        radius_mm = max(min((0.5 * h_mm - lab_h) / 1.1, 0.5 * (w_mm - sum(room))) / r_out, 0.24 * min(w_mm, h_mm))
        per_mm = 1.0 / radius_mm
        cx_mm = room[0] + r_out * radius_mm + 0.5 * max(w_mm - sum(room) - 2 * r_out * radius_mm, 0.0)
        ax.set_xlim(-per_mm * cx_mm, per_mm * (w_mm - cx_mm))
        ax.set_ylim(-0.5 * per_mm * h_mm, 0.5 * per_mm * h_mm)

        # 1. Translucent shaded sphere silhouette + soft specular highlight.
        sphere_alpha = 0.10 if m.dark else 0.06
        ax.add_patch(
            Circle((0.0, 0.0), 1.0, facecolor=accent, edgecolor=muted, linewidth=m.lw(0.85), alpha=sphere_alpha, zorder=1)
        )
        # Subtle inner highlight for 3D spherical volume cue.
        ax.add_patch(
            Circle((-0.26, 0.28), 0.52, facecolor="#FFFFFF" if not m.dark else accent, edgecolor="none", alpha=0.07, zorder=1.2)
        )
        # Crisp outer rim.
        ax.add_patch(Circle((0.0, 0.0), 1.0, facecolor="none", edgecolor=muted, linewidth=m.lw(0.85), alpha=0.75, zorder=2))

        placer = LabelPlacer(ax, m, pt=m.annot_pt, margin_mm=0.8)

        # 2. Equatorial & meridian great circles with back-arc dashing.
        ang = np.linspace(0.0, 2.0 * np.pi, 181)
        c, s = np.cos(ang), np.sin(ang)
        z0 = np.zeros_like(ang)
        # Register outer unit rim as obstacle so no label straddles the sphere boundary.
        placer.add_path(c, s, width_mm=1.0)
        circles_3d = [
            (np.column_stack([c, s, z0]), 0.62, 0.85),   # equator
            (np.column_stack([c, z0, s]), 0.40, 0.65),   # xz meridian
            (np.column_stack([z0, c, s]), 0.40, 0.65),   # yz meridian
        ]
        for pts3, a_front, lw_f in circles_3d:
            proj = pts3 @ cam.T
            placer.add_path(proj[:, 0], proj[:, 1], width_mm=0.9)
            front_runs, back_runs = _split_front_back_arc(proj)
            for run in back_runs:
                ax.plot(run[:, 0], run[:, 1], color=muted, lw=m.lw(0.6), ls=(0, (3.0, 2.5)), alpha=0.30, zorder=1.6)
            for run in front_runs:
                ax.plot(run[:, 0], run[:, 1], color=muted, lw=m.lw(lw_f), alpha=a_front, zorder=2.5)

        # 3. Coordinate axes protruding slightly past the unit sphere for crisp outer pole labels.
        axis_ext = 1.18
        if show_axes:
            axis_vecs = [
                (np.array([-1.0, 0.0, 0.0]), np.array([axis_ext, 0.0, 0.0])),
                (np.array([0.0, -1.0, 0.0]), np.array([0.0, axis_ext, 0.0])),
                (np.array([0.0, 0.0, -axis_ext]), np.array([0.0, 0.0, axis_ext])),
            ]
            for a0, a1 in axis_vecs:
                p0, p1 = a0 @ cam.T, a1 @ cam.T
                ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=muted, lw=m.lw(0.65), ls=":", alpha=0.55, zorder=2.2)
                placer.add_path([p0[0], p1[0]], [p0[1], p1[1]], width_mm=0.9)

        # 4. Target marker (if given).
        if target_vec is not None:
            tc = target_vec @ cam.T
            ax.scatter(
                [tc[0]],
                [tc[1]],
                s=m.area(28.0),
                marker="*",
                facecolor=sec_col,
                edgecolor=m.theme.background,
                linewidths=m.lw(0.4),
                zorder=7,
            )
            placer.add_points([tc[0]], [tc[1]], r_mm=1.6)

        # 5. Evolution trajectory (depth-cued front/back + start/end markers + final Bloch arrow).
        if traj_arr is not None:
            t_cam = traj_arr @ cam.T
            front_t, back_t = _split_front_back_arc(t_cam)
            for run in back_t:
                ax.plot(run[:, 0], run[:, 1], color=accent, lw=m.lw(1.1), ls="--", alpha=0.45, zorder=3)
            for run in front_t:
                ax.plot(run[:, 0], run[:, 1], color=accent, lw=m.lw(1.55), alpha=0.95, zorder=6)
            placer.add_path(t_cam[:, 0], t_cam[:, 1], width_mm=1.4)
            # Start point (open circle).
            ax.scatter(
                [t_cam[0, 0]],
                [t_cam[0, 1]],
                s=m.area(22.0),
                facecolor=m.theme.background,
                edgecolor=accent,
                linewidths=m.lw(1.1),
                zorder=7,
            )
            # Final Bloch vector arrow from origin + filled end marker.
            end_xy = (float(t_cam[-1, 0]), float(t_cam[-1, 1]))
            if math.hypot(*end_xy) > 1e-4:
                ax.add_patch(
                    FancyArrowPatch(
                        (0.0, 0.0),
                        end_xy,
                        arrowstyle="-|>",
                        mutation_scale=m.ms(8.5),
                        linewidth=m.lw(1.35),
                        color=accent,
                        zorder=7.5,
                    )
                )
                placer.add_path([0.0, end_xy[0]], [0.0, end_xy[1]], width_mm=1.4)
            ax.scatter([end_xy[0]], [end_xy[1]], s=m.area(24.0), color=accent, edgecolors="none", zorder=8)

        # 6. Discrete state vectors (draw geometry first, then place labels).
        state_tips: list[tuple[tuple[float, float], str, str]] = []
        for idx, (vec, slbl) in enumerate(zip(state_vecs, state_labels, strict=True)):
            col = _series_color(m, idx if traj_arr is None else idx + 1)
            vc = vec @ cam.T
            tip = (float(vc[0]), float(vc[1]))
            if math.hypot(*tip) > 1e-4:
                ax.add_patch(
                    FancyArrowPatch(
                        (0.0, 0.0),
                        tip,
                        arrowstyle="-|>",
                        mutation_scale=m.ms(8.5),
                        linewidth=m.lw(1.35),
                        color=col,
                        zorder=7.5,
                    )
                )
                placer.add_path([0.0, tip[0]], [0.0, tip[1]], width_mm=1.4)
            ax.scatter([tip[0]], [tip[1]], s=m.area(20.0), color=col, edgecolors="none", zorder=8)
            placer.add_points([tip[0]], [tip[1]], r_mm=1.4)
            state_tips.append((tip, slbl, col))

        # 7. The readout beside the final state, placed before the pole labels so it gets the
        # nearest clear spot.
        placer.pt = pole_pt
        if r_txt:
            fin = final_vec @ cam.T
            r_col = m.ctx.text_color(accent)
            spot = placer.place(
                Label(
                    float(fin[0]),
                    float(fin[1]),
                    r_txt,
                    r_col,
                    weight="bold",
                    prefs=("right", "left", "below_right", "above_right", "below_left", "above_left"),
                    gap_mm=2.0,
                    optional=True,
                    leaders=False,
                ),
            )
            if spot is not None:
                draw_label(ax, m, spot, pole_pt)
            else:
                # Crowded inside the sphere: beside the rim at the final state's height, with a leader.
                tw, th = placer.size(r_txt, "bold")
                (fx, fy), = placer.mm([fin[0]], [fin[1]])
                (rx, _), = placer.mm([r_out], [0.0])
                (lx, _), = placer.mm([-r_out], [0.0])
                sides = [(rx + 1.5, "left"), (lx - 1.5, "right")]
                for x_mm, ha in sides if fin[0] >= 0 else sides[::-1]:
                    for dy in (0.0, th, -th, 2 * th, -2 * th):
                        box = placer.box_at(x_mm, fy + dy, tw, th, ha, "center")
                        if placer.is_clear(box):
                            placer.add_box_mm(box)
                            tx, ty = placer.data(x_mm, fy + dy)
                            ax.text(tx, ty, r_txt, ha=ha, va="center", fontsize=pole_pt, fontweight="bold",
                                    color=r_col, zorder=8)
                            ex_mm = box[0] - 0.6 if ha == "left" else box[2] + 0.6
                            (ex, ey), (sx, sy) = placer.data(ex_mm, fy + dy), placer.data(fx, fy)
                            ax.plot([sx, ex], [sy, ey], color=r_col, lw=m.lw(0.6), zorder=7.4)
                            break
                    else:
                        continue
                    break

        # 8. Canonical pole labels placed outside the sphere along radial outward directions.
        if show_axes:
            poles = [
                (np.array([0.0, 0.0, 1.0]), r"$\mathrm{|0\rangle}$"),
                (np.array([0.0, 0.0, -1.0]), r"$\mathrm{|1\rangle}$"),
                (np.array([1.0, 0.0, 0.0]), r"$\mathrm{|+\rangle}$"),
                (np.array([0.0, 1.0, 0.0]), r"$\mathrm{|i\rangle}$"),
            ]
            for p3, ptxt in poles:
                pc = p3 @ cam.T
                ax.scatter([pc[0]], [pc[1]], s=m.area(9.0), color=muted, edgecolors="none", zorder=4)
                # Anchor radially outside the unit circle so text never crosses sphere lines.
                rad_2d = math.hypot(float(pc[0]), float(pc[1]))
                if rad_2d > 1e-6:
                    ux, uy = float(pc[0]) / rad_2d, float(pc[1]) / rad_2d
                else:
                    ux, uy = 0.0, 1.0
                # Put anchor past the sphere rim (1.10) along the projected radial ray.
                outer_r = max(1.08, rad_2d * axis_ext)
                ax_pt = (ux * outer_r, uy * outer_r)
                ha = "left" if ux > 0.25 else ("right" if ux < -0.25 else "center")
                va = "bottom" if uy > 0.25 else ("top" if uy < -0.25 else "center")
                w_t, h_t = placer.size(ptxt, "bold")
                (amx, amy), = placer.mm([ax_pt[0]], [ax_pt[1]])
                # Step radially outward until clear of all sphere/trajectory lines.
                placed_xy = None
                for step_mm in (1.0, 2.0, 3.2, 4.5):
                    cx_mm = amx + ux * step_mm
                    cy_mm = amy + uy * step_mm
                    box = placer.box_at(cx_mm, cy_mm, w_t, h_t, ha, va)
                    if placer.is_clear(box):
                        placer.add_box_mm(box)
                        placed_xy = placer.data(cx_mm, cy_mm)
                        break
                if placed_xy is not None:
                    ax.text(
                        placed_xy[0],
                        placed_xy[1],
                        ptxt,
                        ha=ha,
                        va=va,
                        fontsize=pole_pt,
                        fontweight="bold",
                        color=ink,
                        zorder=8,
                    )

        # 9. State vector labels placed clear of all geometry and pole labels.
        for tip, slbl, col in state_tips:
            spot = placer.place(
                Label(
                    tip[0],
                    tip[1],
                    _fmt_label(slbl, "mathtext"),
                    m.ctx.text_color(col),
                    weight="bold",
                    prefs=ALL_DIRS,
                    gap_mm=1.6,
                    optional=True,
                )
            )
            if spot is not None and spot.clear:
                draw_label(ax, m, spot, pole_pt)

    parts = []
    if traj_arr is not None:
        parts.append("open circle: start; arrow: final state")
    if target_vec is not None:
        parts.append("star: target")
    if read_kind is None:
        parts.append(f"purity {purity:.3f}")
    if fidelity is not None and read_kind != "fidelity":
        parts.append(f"fidelity {fidelity:.3f}")

    data = {
        "trajectory": traj_arr,
        "states": np.vstack(state_vecs) if state_vecs else None,
        "state_labels": state_labels,
        "target": target_vec,
        "final_vector": final_vec,
        "bloch_radius": r_final,
        "max_radius": max_radius,
        "all_radii": radii,
        "purity": purity,
        "theta_deg": theta_deg,
        "phi_deg": phi_deg,
        "fidelity_to_target": fidelity,
        "elev": elev_deg,
        "azim": azim_deg,
        "show_axes": bool(show_axes),
        "readout": read_kind,
    }
    return matter_panel(
        "bloch",
        _draw,
        title=title or "Bloch sphere state representation",
        label="Bloch vector",
        unit=None,
        height_mm=height,
        describe=f"3D orthographic Bloch sphere (final |r| = {r_final:.3f}, purity = {purity:.3f})",
        facts=fact_list,
        measure_note="; ".join(parts),
        data=data,
    )
