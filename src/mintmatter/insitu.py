"""In-situ and series diffraction: ``matter.pattern_stack``.

A series of 1D patterns (diffraction or spectra) keyed by a sequence variable (temperature,
time, state of charge, composition), drawn as offset traces on a sequential colour ramp
(``style="waterfall"``) or as a heat map (``style="map"``), with selected reflections
labelled once and reference tick rows for named phases below. For each selected reflection
the position at the first and last scan, the shift, and the scan where it appears or
disappears above a stated threshold are computed.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from matplotlib import colormaps
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_hex
from matplotlib.ticker import FixedLocator, MaxNLocator
from matplotlib.transforms import Bbox, blended_transform_factory, offset_copy
from mintfig._explain.core import PT_TO_MM, _fit_axes

from ._core import (
    QUANTITY_LABELS,
    Fact,
    MatterCtx,
    as_1d,
    as_2d,
    as_float,
    as_range,
    fail,
    matter_kind,
    matter_panel,
    one_of,
)
from ._style import (
    TAG_FIT_ROUNDS,
    PeakTag,
    clean_axes,
    place_peak_tags,
    seq_cmap,
    split_unit,
    text_arg,
)
from ._text import chem


def _spread(xs: Sequence[float], sep: float, lo: float, hi: float) -> list[float] | None:
    """Positions as close to ``xs`` (sorted) as possible (least squares), at least ``sep``
    apart and inside [lo, hi]; None when they cannot fit. With y_k = x_k − k·sep the spacing
    constraint is y non-decreasing, solved by pooling adjacent violators."""
    n = len(xs)
    if n == 0 or sep * (n - 1) > hi - lo:
        return None
    blocks: list[list[float]] = []  # [mean of y, count]
    for k, x in enumerate(xs):
        blocks.append([x - k * sep, 1.0])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            (m0, c0), (m1, c1) = blocks[-2], blocks[-1]
            blocks[-2:] = [[(m0 * c0 + m1 * c1) / (c0 + c1), c0 + c1]]
    ys = [mean for mean, count in blocks for _ in range(int(count))]
    out = [y + k * sep for k, y in enumerate(ys)]
    for k in range(n):  # inside the range, keeping the spacing
        out[k] = min(max(out[k], lo + k * sep), hi - (n - 1 - k) * sep)
    return out


# Shared helpers (mintmatter._style) under the names this module was written with.
_Tag = PeakTag
_place_tags = place_peak_tags
_split_unit = split_unit
_text_arg = text_arg

__all__ = ["pattern_stack"]

QUANTITY_LABELS.update(
    {
        "sequence_range": "Sequence range",
        "reflection_first": "Reflection position, first scan",
        "reflection_last": "Reflection position, last scan",
        "peak_shift": "Peak shift",
        "appears_at": "Appears at",
        "disappears_at": "Disappears at",
    }
)

_BANNED_CMAPS = frozenset({"jet", "rainbow", "hsv", "gist_rainbow", "nipy_spectral", "turbo", "gist_ncar"})
_UNIFORM_CMAPS = ("cividis", "viridis", "inferno", "magma", "plasma", "gray", "Greys", "Greys_r", "binary")
_RAMP = (0.38, 1.0)  # share of the theme's sequential ramp the waterfall traces use
_MAX_PHASE_ROWS = 4
_X_LABELS = {"two_theta": "2θ (°)", "q": "Q (Å^-1)", "d": "d (Å)"}


def _fmt(v: float, digits: int = 3) -> str:
    return f"{v:.{digits}f}".replace("-", "\N{MINUS SIGN}")


def _num(v: float) -> str:
    return f"{v:g}".replace("-", "\N{MINUS SIGN}")


# --------------------------------------------------------------------------- #
# Lists of datasets as the first argument (matter_kind(expand=...) passes the list)
# --------------------------------------------------------------------------- #


def _expand_series(items: Any) -> dict[str, Any] | None:
    """``x``, ``patterns`` (and the x label and radiation) from Pattern / Spectrum datasets
    or files; later scans are interpolated onto the first scan's grid. A single dataset or
    path is left to the builder (``None``): a stack needs a list."""
    from ._core import load_dataset
    from .io import Pattern, Spectrum

    if not isinstance(items, (list, tuple)):
        return None
    sets = [load_dataset(v, (Pattern, Spectrum), f"patterns[{i}]") for i, v in enumerate(items)]
    if len(sets) < 2:
        fail("a pattern stack needs at least two scans.", "Pass a list of two or more patterns or files.")
    kinds = {(type(s).__name__, s.x_kind) for s in sets}
    if len(kinds) > 1:
        fail(f"the scans mix x axes ({', '.join(sorted(k for _t, k in kinds))}).",
             "Convert every scan to the same x axis (all 2θ, all Q ...) before stacking.")  # fmt: skip
    first = sets[0]
    x = np.asarray(first.x, dtype=float)
    rows = []
    for i, s in enumerate(sets):
        sx, sy = np.asarray(s.x, dtype=float), np.asarray(s.y, dtype=float)
        order = np.argsort(sx)
        sx, sy = sx[order], sy[order]
        if sx.size == x.size and np.allclose(sx, x):
            rows.append(sy)
        else:
            row = np.interp(x, sx, sy, left=np.nan, right=np.nan)
            if not np.isfinite(row).any():
                fail(f"patterns[{i}] does not overlap the first scan's x range.", "Stack scans over a shared x range.")
            rows.append(row)
    out: dict[str, Any] = {"x": x, "patterns": np.vstack(rows)}
    if isinstance(first, Pattern):
        out["xlabel"] = _X_LABELS.get(first.x_kind, "2θ (°)")
        if first.wavelength is not None:
            out["radiation"] = f"λ = {first.wavelength:.4f} Å"
    else:
        unit = f" ({first.x_unit})" if first.x_unit else ""
        out["xlabel"] = first.x_kind.replace("_", " ").capitalize() + unit
    return out


# --------------------------------------------------------------------------- #
# Measures
# --------------------------------------------------------------------------- #


def _window_measure(x: np.ndarray, z: np.ndarray, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
    """Per scan, the height above a linear background across ``lo``–``hi`` (end means of two
    points) and the half-maximum centroid of the peak."""
    sel = np.flatnonzero((x >= lo) & (x <= hi))
    xs = x[sel]
    heights = np.full(z.shape[0], np.nan)
    pos = np.full(z.shape[0], np.nan)
    for k, row in enumerate(z[:, sel]):
        ok = np.isfinite(row)
        if ok.sum() < 5:
            continue
        xr, yr = xs[ok], row[ok]
        b0, b1 = float(np.mean(yr[:2])), float(np.mean(yr[-2:]))
        x0, x1 = float(np.mean(xr[:2])), float(np.mean(xr[-2:]))
        y = yr - (b0 + (b1 - b0) * (xr - x0) / (x1 - x0 if x1 != x0 else 1.0))
        i = int(np.argmax(y))
        heights[k] = float(y[i])
        if y[i] <= 0:
            continue
        half = 0.5 * y[i]
        a = i
        while a > 0 and y[a - 1] > half:
            a -= 1
        b = i
        while b < len(y) - 1 and y[b + 1] > half:
            b += 1
        w = y[a : b + 1] - half
        pos[k] = float(np.sum(xr[a : b + 1] * w) / np.sum(w)) if np.sum(w) > 0 else float(xr[i])
    return heights, pos


def _phases(value: Any, rng: tuple[float, float]) -> list[tuple[str, list[float]]]:
    if value is None:
        return []
    items = list(value.items()) if isinstance(value, Mapping) else value
    if isinstance(items, (str, bytes)) or not isinstance(items, Sequence):
        fail("phases must map phase names to reflection positions.", "Pass phases={'NaCl (Fm-3m)': [27.4, 31.7, 45.5]}.")
    out = []
    for i, item in enumerate(items):
        if isinstance(item, (str, bytes)) or not isinstance(item, Sequence) or len(item) != 2:
            fail(f"phases[{i}] must be (name, positions).", "Pass phases={'NaCl': [27.4, 31.7]} or [('NaCl', [27.4, 31.7])].")
        name = _text_arg(item[0], f"phases[{i}] name")
        pos = as_1d(item[1], f"phases[{name!r}] positions", min_len=1)
        inside = [float(p) for p in pos if rng[0] <= p <= rng[1]]
        if not inside:
            fail(f"phases[{name!r}] has no position inside the data range {rng[0]:g}–{rng[1]:g}.",
                 "Pass reflection positions in the same x units as the patterns.")  # fmt: skip
        out.append((name, inside))
    if len(out) > _MAX_PHASE_ROWS:
        fail(f"{len(out)} phase tick rows are too many to read.", f"Show at most {_MAX_PHASE_ROWS} phases.")
    return out


#: The synthetic example: lattice parameter (Å) at 25 °C, expansion (K⁻¹), spinel cell (Å), λ (Å).
_SYN_A0, _SYN_ALPHA, _SYN_SPINEL_A, _SYN_LAMBDA = 4.000, 2.0e-5, 8.396, 1.5406


def _example_pattern_stack() -> dict[str, Any]:
    """Synthetic in-situ heating, Cu Kα: a primitive cubic perovskite "BaFeO3" (a = 4.000 Å at
    25 °C) with a linear expansion of 2.0e-5 K⁻¹, 25–575 °C in 50 °C steps; a spinel "Fe3O4"
    (a = 8.396 Å) grows from 425 °C. Pseudo-Voigt peaks (FWHM 0.25°), Gaussian noise 0.6% of the maximum."""
    lam, a0, alpha = _SYN_LAMBDA, _SYN_A0, _SYN_ALPHA
    tt = np.round(np.arange(20.0, 58.0 + 1e-9, 0.05), 3)
    temps = 25.0 + 50.0 * np.arange(12)
    hkl = [((1, 0, 0), 0.35), ((1, 1, 0), 1.0), ((1, 1, 1), 0.22), ((2, 0, 0), 0.45), ((2, 1, 0), 0.12), ((2, 1, 1), 0.3)]
    spinel = [((2, 2, 0), 0.30), ((3, 1, 1), 1.0), ((4, 0, 0), 0.22), ((4, 2, 2), 0.10), ((5, 1, 1), 0.28)]

    def two_theta(a: float, h: tuple[int, int, int]) -> float:
        d = a / math.sqrt(h[0] ** 2 + h[1] ** 2 + h[2] ** 2)
        return 2.0 * math.degrees(math.asin(lam / (2.0 * d)))

    def pv(x0: float) -> np.ndarray:
        u = (tt - x0) / 0.25
        return 0.6 * np.exp(-4 * math.log(2) * u**2) + 0.4 / (1 + 4 * u**2)

    rng = np.random.default_rng(23)
    rows = []
    for t in temps:
        a = a0 * (1.0 + alpha * (t - 25.0))
        frac = float(np.clip((t - 400.0) / 150.0, 0.0, 1.0))
        y = 0.04 + 0.02 * np.exp(-(tt - 20.0) / 15.0)
        y = y + (1.0 - 0.3 * frac) * sum(amp * pv(two_theta(a, h)) for h, amp in hkl)
        y = y + 0.5 * frac * sum(amp * pv(two_theta(_SYN_SPINEL_A, h)) for h, amp in spinel)
        rows.append(np.round(y + rng.normal(0.0, 0.006, tt.size), 4))
    return {
        "x": tt.tolist(),
        "patterns": [r.tolist() for r in rows],
        "sequence": temps.tolist(),
        "sequence_label": "Temperature (°C)",
        "radiation": "Cu Kα",
        "reflections": [(30.6, 32.6, "(110)"), (44.4, 46.2, "(200)"), (34.6, 36.2, "Fe3O4 (311)")],
        "phases": {
            "BaFeO3": [round(two_theta(a0, h), 2) for h, _ in hkl],
            "Fe3O4": [round(two_theta(_SYN_SPINEL_A, h), 2) for h, _ in spinel],
        },
        "title": "BaFeO3 expands on heating and Fe3O4 forms above 400 °C",
    }


# --------------------------------------------------------------------------- #
# The kind
# --------------------------------------------------------------------------- #


@matter_kind("pattern_stack", positional=("x", "patterns", "sequence"), example=_example_pattern_stack,
             expand=_expand_series)
def pattern_stack(
    x: Sequence[float],
    patterns: Any,
    sequence: Sequence[float],
    *,
    sequence_label: str = "Temperature (°C)",
    style: str = "waterfall",
    xlabel: str = "2θ (°)",
    radiation: str | None = None,
    reflections: Sequence[tuple[float, float, str]] = (),
    phases: Mapping[str, Sequence[float]] | Sequence[tuple[str, Sequence[float]]] | None = None,
    threshold: float = 0.05,
    offset: float | None = None,
    cmap: str = "cividis",
    intensity_scale: str = "linear",
    max_traces: int = 40,
    title: str | None = None,
    height_mm: float = 72.0,
) -> Any:
    """A series of patterns against a sequence variable: waterfall or heat map.

    ``patterns`` has one row per scan (``len(sequence)`` × ``len(x)``); the first argument
    may instead be a list of ``Pattern`` / ``Spectrum`` datasets or files (later scans are
    interpolated onto the first scan's grid; pass ``sequence=`` too). Intensities are shown
    over the series maximum. ``style="waterfall"`` offsets the traces by ``offset`` (of that
    maximum; default from the scan count) on a sequential colour ramp keyed by a colour bar,
    labelling the first and last scans; ``style="map"`` draws I/I_max on ``cmap``.
    ``intensity_scale="sqrt"`` shows (I/I_max)^1/2 (weak reflections stay visible). Each
    ``reflections`` window ``(low, high, label)`` is labelled once and followed scan by scan:
    height above a linear background across the window, position the half-maximum centroid.
    It counts as present when that height is at least ``threshold`` of the tallest peak of
    the series (height above its scan's median); the position at the first and last scan
    where it is present, the shift, and the scan where it appears or disappears are computed.
    ``phases`` draws a tick row of reflection positions per named phase below the patterns.
    """
    xs = as_1d(x, "x", min_len=5)
    if np.any(np.diff(xs) <= 0):
        fail("x must increase strictly.", "Sort the patterns by x and drop repeated points.")
    seq = as_1d(sequence, "sequence", min_len=2)
    z = as_2d(patterns, "patterns", min_shape=(2, 5), allow_nan=True)
    if z.shape != (len(seq), len(xs)):
        hint = ("Transpose it: rows are scans." if z.shape == (len(xs), len(seq)) else
                f"Pass one row per sequence value ({len(seq)}) of one value per x ({len(xs)}).")  # fmt: skip
        fail(f"patterns has shape {z.shape}, expected ({len(seq)}, {len(xs)}).", hint, rule="matter_length_mismatch")
    d_seq = np.diff(seq)
    if not (np.all(d_seq > 0) or np.all(d_seq < 0)):
        fail("sequence must increase (or decrease) strictly, one value per scan.",
             "Pass scan time or scan number as the sequence, or split heating and cooling into two panels.")  # fmt: skip
    if np.isnan(z).all(axis=1).any():
        fail("a scan in patterns is all NaN.", "Drop empty scans (and their sequence values).")
    mode = one_of(style, "style", ("waterfall", "map"))
    i_scale = one_of(intensity_scale, "intensity_scale", ("linear", "sqrt"))
    sequence_label = _text_arg(sequence_label, "sequence_label")
    xlabel = _text_arg(xlabel, "xlabel")
    if radiation is not None:
        radiation = _text_arg(radiation, "radiation")
    if title is not None:
        _text_arg(title, "title")
    thr = as_float(threshold, "threshold", positive=True, maximum=1.0)
    off_v = as_float(offset, "offset", minimum=0.0) if offset is not None else None
    n_max = int(as_float(max_traces, "max_traces", minimum=2))
    height = as_float(height_mm, "height_mm", positive=True)
    if not isinstance(cmap, str) or cmap.lower() in _BANNED_CMAPS:
        fail(f"cmap={cmap!r} is not perceptually uniform.", f"Use one of: {', '.join(_UNIFORM_CMAPS)}.", rule="matter_banned_colormap")
    if cmap not in colormaps:
        fail(f"cmap={cmap!r} is not a Matplotlib colormap.", f"Use one of: {', '.join(_UNIFORM_CMAPS)}.")
    rng = (float(xs[0]), float(xs[-1]))
    refl = []
    if isinstance(reflections, (str, bytes)) or not isinstance(reflections, Sequence):
        fail("reflections must be a list of (low, high, label) windows.", "Pass reflections=[(31.2, 32.4, '(110)')].")
    for i, r in enumerate(reflections):
        if isinstance(r, (str, bytes)) or not isinstance(r, Sequence) or len(r) != 3:
            fail(f"reflections[{i}] must be (low, high, label).", "Pass reflections=[(31.2, 32.4, '(110)')].")
        lo, hi = as_range(r[:2], f"reflections[{i}] window")
        if ((xs >= lo) & (xs <= hi)).sum() < 5:
            fail(f"reflections[{i}] window {lo:g}–{hi:g} holds fewer than five x points.",
                 f"Widen the window, inside {rng[0]:g}–{rng[1]:g}.")  # fmt: skip
        refl.append((lo, hi, _text_arg(r[2], f"reflections[{i}] label")))
    phase_rows = _phases(phases, rng)
    z_max = float(np.nanmax(z))
    if z_max <= 0:
        fail("patterns has no positive value.", "Pass measured intensities (counts or relative).")
    zn = z / z_max
    zs = np.sqrt(np.clip(zn, 0.0, None)) if i_scale == "sqrt" else zn
    i_label = "(I/I_max)^{1/2}" if i_scale == "sqrt" else "I/I_max"
    i_head = "√(I/I_max)" if i_scale == "sqrt" else "I/I_max"
    n = len(seq)
    s_name, s_unit = _split_unit(sequence_label)
    _x_name, x_unit = _split_unit(xlabel)
    su, xu = chem(s_unit, "plain"), chem(x_unit, "plain")

    def _sv(v: float) -> str:
        return f"{_num(v)} {su}".strip() if su not in ("°", "%") else f"{_num(v)}{su}"

    # ---- facts ------------------------------------------------------------------------
    fact_list: list[Fact] = [
        Fact("sequence_range", f"{_num(seq[0])}–{_num(seq[-1])} {su}".strip(),
             text=f"{chem(s_name, 'plain')} runs from {_sv(seq[0])} to {_sv(seq[-1])} over {n} scans"),
    ]  # fmt: skip
    ref_h = float(np.nanmax([np.nanmax(row) - np.nanmedian(row) for row in zn]))
    tracked = []
    for lo, hi, label in refl:
        h, pos = _window_measure(xs, zn, lo, hi)
        present = np.isfinite(h) & (h >= thr * ref_h) & np.isfinite(pos)
        info: dict[str, Any] = {"label": label, "window": (lo, hi), "height": h, "position": pos, "present": present}
        idx = np.flatnonzero(present)
        lab = chem(label, "plain")
        if idx.size:
            i0, i1 = int(idx[0]), int(idx[-1])
            p0, p1 = float(pos[i0]), float(pos[i1])
            info.update(first=i0, last=i1)
            fact_list.append(Fact("reflection_first", round(p0, 4), xu, item=label,
                                  text=f"{lab} at {_fmt(p0)}{' ' if xu not in ('°', '') else ''}{xu} at {_sv(seq[i0])} (scan {i0 + 1})"))  # fmt: skip
            if i1 != i0:
                fact_list.append(Fact("reflection_last", round(p1, 4), xu, item=label,
                                      text=f"{lab} at {_fmt(p1)}{' ' if xu not in ('°', '') else ''}{xu} at {_sv(seq[i1])} (scan {i1 + 1})"))  # fmt: skip
                fact_list.append(Fact("peak_shift", round(p1 - p0, 4), xu, item=label,
                                      method=f"half-maximum centroid, scan {i0 + 1} to scan {i1 + 1}",
                                      text=f"{lab} shifts by {_fmt(p1 - p0)}{' ' if xu not in ('°', '') else ''}{xu} from {_sv(seq[i0])} to {_sv(seq[i1])}"))  # fmt: skip
            how = f"height above a linear background over {_num(lo)}–{_num(hi)} {xu} at least {thr:.0%} of the tallest peak".replace(" °", "°")
            if not present[0]:
                fact_list.append(Fact("appears_at", float(seq[i0]), su, item=label, method=how,
                                      text=f"{lab} appears at {_sv(seq[i0])} (scan {i0 + 1}; {how})"))  # fmt: skip
            gone = [k for k in range(1, n) if present[k - 1] and not present[k:].any()]
            if gone:
                k = gone[0]
                fact_list.append(Fact("disappears_at", float(seq[k]), su, item=label, method=how,
                                      text=f"{lab} is gone from {_sv(seq[k])} (scan {k + 1}; {how})"))  # fmt: skip
        else:
            fact_list.append(Fact("appears_at", "never", item=label,
                                  text=f"{lab} stays below {thr:.0%} of the tallest peak in every scan"))  # fmt: skip
        tracked.append(info)

    if n > n_max:
        shown = np.unique(np.round(np.linspace(0, n - 1, n_max)).astype(int))
    else:
        shown = np.arange(n)
    off = off_v if off_v is not None else (0.6 if n <= 6 else max(0.18, 3.6 / n))
    extra: dict[str, Axes] = {}

    def _ramp(m: MatterCtx) -> tuple[list[str], LinearSegmentedColormap]:
        cm = seq_cmap(m)
        cols = [to_hex(cm(float(p))) for p in np.linspace(_RAMP[0], _RAMP[1], 64)]
        return cols, LinearSegmentedColormap.from_list("mintmatter_stack", cols, N=256)

    # ---- drawing ------------------------------------------------------------------------
    def _draw(ax: Axes, m: MatterCtx) -> None:
        fig = ax.figure
        renderer = fig.canvas.get_renderer()
        cell = m.cell_rect or ax.get_tightbbox(renderer)
        k_px = float(fig.dpi) / 25.4
        cax = m.ctx.tag(fig.add_axes([0.8, 0.1, 0.05, 0.5]))
        tax = m.ctx.tag(fig.add_axes([0.1, 0.05, 0.6, 0.05], sharex=ax)) if phase_rows else None
        m.ctx.extra_axes.extend([a for a in (cax, tax) if a is not None])
        extra["cb"] = cax
        if tax is not None:
            extra["ticks"] = tax
        clean_axes(ax, m, grid_x=False, grid_y=False)
        ax.set_xlim(*rng)
        ax.xaxis.set_major_locator(MaxNLocator(4 if m.width_em < 30 else 6))
        bottom_ax = tax if tax is not None else ax
        bottom_ax.set_xlabel(m.chem(xlabel), fontsize=m.label_pt)
        if tax is not None:
            ax.tick_params(axis="x", labelbottom=False)
        seq_lo, seq_hi = float(min(seq[0], seq[-1])), float(max(seq[0], seq[-1]))
        ramp_cols, ramp_cm = _ramp(m)

        def _seq_colour(v: float) -> str:
            t = (v - seq_lo) / (seq_hi - seq_lo) if seq_hi > seq_lo else 1.0
            return ramp_cols[round(t * (len(ramp_cols) - 1))]

        curves: list[np.ndarray] = []
        if mode == "waterfall":
            for j, i in enumerate(shown):
                y = zs[i] + off * j
                curves.append(y)
                ax.plot(xs, y, color=_seq_colour(float(seq[i])), lw=m.lw(1.0 if len(shown) <= 15 else 0.75), zorder=3 + j / 100)
            y_lo = float(np.nanmin(curves[0])) - 0.04
            y_hi = float(np.nanmax([np.nanmax(c) for c in curves]))
            ax.set_ylim(y_lo, y_hi + 0.06)
            base = [float(np.nanmedian(curves[0])), float(np.nanmedian(curves[-1]))]
            ax.yaxis.set_major_locator(FixedLocator(base))
            ax.set_yticklabels([_sv(seq[shown[0]]), _sv(seq[shown[-1]])])
            for t, i in zip(ax.get_yticklabels(), (shown[0], shown[-1]), strict=True):
                t.set_color(m.ctx.text_color(_seq_colour(float(seq[i]))))
                t.set_fontweight("bold")
            ax.set_ylabel("Intensity (offset)", fontsize=m.label_pt)
            sm: Any = ScalarMappable(norm=Normalize(seq_lo, seq_hi), cmap=ramp_cm)
            cb_label, cb_ticks = sequence_label, None
        else:
            cm = colormaps[cmap]
            mesh = ax.pcolormesh(xs, seq, zs, cmap=cm, vmin=0.0, vmax=1.0, shading="nearest", rasterized=True)
            ax.set_ylim(float(seq[0] - 0.5 * (seq[1] - seq[0])), float(seq[-1] + 0.5 * (seq[-1] - seq[-2])))
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.set_ylabel(m.chem(sequence_label), fontsize=m.label_pt)
            sm = mesh
            cb_label, cb_ticks = i_label, [0.0, 0.5, 1.0]
        cb = fig.colorbar(sm, cax=cax)
        if cb_ticks is not None:
            cb.set_ticks(cb_ticks)
        else:
            cb.locator = MaxNLocator(3)
            cb.update_ticks()
        cb.ax.tick_params(labelsize=m.tick_pt, colors=m.theme.ink, width=max(m.theme.axis_lw, m.min_lw), length=m.lw(2.5))
        cb.outline.set_edgecolor(m.theme.axis)
        cb.outline.set_linewidth(max(m.theme.axis_lw, m.min_lw))
        cb.dividers.set_linewidth(max(m.theme.axis_lw, m.min_lw))
        cb.set_label(m.chem(cb_label), fontsize=m.label_pt, color=m.theme.ink)

        if tax is not None:
            clean_axes(tax, m, grid_x=False, grid_y=False)
            tax.spines["left"].set_visible(False)
            pcols = m.theme.series_colors or m.theme.accent_colors
            for r, (name, pos) in enumerate(phase_rows):
                col = pcols[r % len(pcols)]
                tax.vlines(pos, r - 0.36, r + 0.36, color=col, lw=m.lw(1.2), zorder=3)
            tax.set_ylim(len(phase_rows) - 0.5, -0.5)
            tax.yaxis.set_major_locator(FixedLocator(list(range(len(phase_rows)))))
            tax.set_yticklabels([m.chem(nm) for nm, _ in phase_rows])
            tax.tick_params(axis="y", length=0)
            for r, t in enumerate(tax.get_yticklabels()):
                t.set_color(m.ctx.text_color(pcols[r % len(pcols)]))

        # ---- layout: colour bar right, tick strip below, plots aligned ------------------
        fw, fh = fig.bbox.width, fig.bbox.height
        bar = 2.2 * m.scale * k_px
        gap = 1.8 * k_px
        cax.set_position([(cell.x1 - bar) / fw, (cell.y0 + 0.3 * cell.height) / fh, bar / fw, 0.5 * cell.height / fh])
        over = cax.get_tightbbox(renderer).x1 - cell.x1
        cax.set_position([(cell.x1 - bar - over) / fw, (cell.y0 + 0.3 * cell.height) / fh, bar / fw, 0.5 * cell.height / fh])
        cb_left = cax.get_tightbbox(renderer).x0
        right = cb_left - gap
        y_main0 = cell.y0
        if tax is not None:
            row_px = m.annot_pt * PT_TO_MM * 1.45 * k_px * len(phase_rows)
            guess = Bbox.from_extents(cell.x0, cell.y0, right, cell.y0 + row_px + 12 * k_px)
            _fit_axes(fig, tax, guess)
            box, tight = tax.get_window_extent(renderer), tax.get_tightbbox(renderer)
            need = row_px + (tight.height - box.height)
            _fit_axes(fig, tax, Bbox.from_extents(cell.x0, cell.y0, right, cell.y0 + need))
            y_main0 = tax.get_tightbbox(renderer).y1 + 0.8 * k_px
        main_rect = Bbox.from_extents(cell.x0, y_main0, right, cell.y1)
        _fit_axes(fig, ax, main_rect)
        if tax is not None:
            pa, pt = ax.get_position(), tax.get_position()
            x0, x1 = max(pa.x0, pt.x0), min(pa.x1, pt.x1)
            ax.set_position([x0, pa.y0, x1 - x0, pa.height])
            tax.set_position([x0, pt.y0, x1 - x0, pt.height])
        pa = ax.get_position()
        cax.set_position([cax.get_position().x0, pa.y0, bar / fw, pa.height])

        # ---- reflection labels, once each -----------------------------------------------
        tags = []
        for info in tracked:
            i_lab = info.get("last")
            p = float(info["position"][i_lab]) if i_lab is not None else 0.5 * sum(info["window"])
            tags.append(_Tag(p, info["label"], m.theme.ink))
        if not tags:
            return
        if mode == "waterfall":
            y0, y_top = ax.get_ylim()
            for _ in range(TAG_FIT_ROUNDS):
                placed, reach = _place_tags(ax, m, xs, curves, tags, (y0, y_top), rng)
                if reach <= y_top - 0.01:
                    break
                y_top = reach + 0.04
            ax.set_ylim(y0, y_top)
            for pl in placed:
                ax.text(pl.tag.pos, pl.y0, m.chem(pl.tag.text), ha="center", va="bottom",
                        rotation=90 if pl.vertical else 0, fontsize=m.annot_pt, fontweight="bold",
                        color=m.ctx.text_color(pl.tag.colour), zorder=6)  # fmt: skip
        else:
            w_mm, _h = m.axes_mm(ax)
            per_mm = (rng[1] - rng[0]) / max(w_mm, 1e-6)
            widths = [m.text_mm(m.chem(t.text), m.annot_pt, "bold") for t in tags]
            order = sorted(range(len(tags)), key=lambda i: tags[i].pos)
            vertical = any(
                (tags[b].pos - tags[a].pos) / per_mm < 0.5 * (widths[a] + widths[b]) + 1.0
                for a, b in itertools.pairwise(order)
            ) or any(abs(tags[i].pos - rng[k]) / per_mm < 0.5 * widths[i] for i in range(len(tags)) for k in (0, 1))
            # Vertical labels closer than a line height overlap: spread them apart along x
            # (inside the axis); a label moved off its tick gets a leader back to it.
            spots = {i: tags[i].pos for i in order}
            if vertical and len(order) > 1:
                sep = (m.annot_pt * PT_TO_MM * 1.15 + 0.4) * per_mm
                half = 0.5 * m.annot_pt * PT_TO_MM * per_mm
                spread = _spread([tags[i].pos for i in order], sep, rng[0] + half, rng[1] - half)
                if spread is not None:
                    spots = dict(zip(order, spread, strict=True))
            moved = any(abs(spots[i] - tags[i].pos) / per_mm > 0.3 for i in order)
            lift_mm = 2.4 if moved else 0.8
            mixed = blended_transform_factory(ax.transData, ax.transAxes)
            tr = offset_copy(mixed, fig=fig, y=lift_mm / PT_TO_MM, units="points")
            for i, t in enumerate(tags):
                ax.text(spots[i], 1.0, m.chem(t.text), transform=tr, ha="center",
                        va="bottom", rotation=90 if vertical else 0, fontsize=m.annot_pt, fontweight="bold",
                        color=m.theme.ink, clip_on=False, zorder=6)  # fmt: skip
                ax.plot([t.pos, t.pos], [0.97, 1.0], transform=mixed,
                        color=m.theme.ink, lw=m.lw(0.9), clip_on=False, zorder=6)  # fmt: skip
                if moved:
                    dx_pt = (spots[i] - t.pos) / per_mm / PT_TO_MM
                    ax.annotate("", xy=(t.pos, 1.0), xycoords=mixed, xytext=(dx_pt, (lift_mm - 0.3) / PT_TO_MM),
                                textcoords="offset points", annotation_clip=False, zorder=6,
                                arrowprops={"arrowstyle": "-", "color": m.theme.ink, "lw": m.lw(0.6),
                                            "shrinkA": 0, "shrinkB": 0})  # fmt: skip
            _fit_axes(fig, ax, main_rect)
            if tax is not None:
                pa, pt = ax.get_position(), tax.get_position()
                x0, x1 = max(pa.x0, pt.x0), min(pa.x1, pt.x1)
                ax.set_position([x0, pa.y0, x1 - x0, pa.height])
                tax.set_position([x0, pt.y0, x1 - x0, pt.height])
            pa = ax.get_position()
            cax.set_position([cax.get_position().x0, pa.y0, bar / fw, pa.height])

    # ---- header text ----------------------------------------------------------------------
    parts = [radiation] if radiation else []
    if mode == "waterfall":
        parts.append(f"{'square-root intensity, ' if i_scale == 'sqrt' else ''}traces offset by {off:.2g} of the maximum, coloured by {chem(s_name, 'unicode').lower()} (colour bar)")
        if len(shown) < n:
            parts.append(f"{len(shown)} of {n} scans shown")
    else:
        parts.append(f"colour: {chem(i_head, 'unicode')}, dark (0) to light (1)")
    if phase_rows:
        parts.append("ticks: " + ", ".join(chem(nm, "unicode") for nm, _ in phase_rows) + " reference positions")
    data = {
        "x": xs,
        "patterns": z,
        "patterns_normalised": zn,
        "intensity_scale": i_scale,
        "sequence": seq,
        "sequence_label": sequence_label,
        "style": mode,
        "offset": off if mode == "waterfall" else None,
        "shown": shown,
        "cmap": cmap if mode == "map" else None,
        "colorbar": True,
        "reflections": tracked,
        "phases": phase_rows,
        "threshold": thr,
        "reference_height": ref_h,
        "radiation": radiation,
    }

    def _frames(ctx: Any, ax_: Axes, rect: Bbox) -> list[tuple[Axes, Bbox]]:
        renderer = ax_.figure.canvas.get_renderer()
        axes = [a for a in (extra.get("ticks"), ax_) if a is not None]
        return [(a, a.get_tightbbox(renderer)) for a in axes]

    return matter_panel(
        "pattern_stack",
        _draw,
        title=title or ("In-situ pattern series" if mode == "waterfall" else "In-situ pattern map"),
        label="Intensity",
        unit="offset" if mode == "waterfall" else i_head,
        height_mm=height,
        describe=f"{n} patterns against {chem(s_name, 'plain').lower()} ({_sv(seq[0])} to {_sv(seq[-1])}), "
        + ("offset traces" if mode == "waterfall" else "heat map"),
        facts=fact_list,
        measure_note="; ".join(parts),
        data=data,
        frames=_frames,
    )
