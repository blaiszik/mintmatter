"""Validating machine-learned models: ``matter.learning_curve`` and ``matter.parity_density``.

Conventions (stated in each panel's measure line or facts):

* Learning curves are drawn on log–log axes. The power law error = a·N^b is fitted by ordinary
  least squares of log error against log N over every training size (the mean over repeats at
  each size); b is the learning exponent (negative when the model improves with data), with the
  standard error of the slope. A target is reached at the interpolated crossing of the measured
  curve (log–log linear between sizes), or, past the largest size, at the crossing of the fitted
  power law, labelled extrapolated.
* ``parity_density`` errors are prediction − reference, in ``error_unit`` = ``unit`` ×
  ``error_scale``. The density is a 2-D histogram on square, equal limits, built with NumPy and
  drawn as one raster image (log colour scale, lightness-linear ramp) inside vector axes. Up to
  20,000 pairs the spec stores the pairs; above that it stores the binned counts, the error
  histogram and the metrics computed from every pair, and says so.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, LogNorm, to_rgb
from matplotlib.ticker import (
    FixedLocator,
    FuncFormatter,
    LogLocator,
    MaxNLocator,
    NullFormatter,
    NullLocator,
)
from mintfig._explain.core import PT_TO_MM

from ._core import (
    CLAIM_ALIASES,
    QUANTITY_LABELS,
    Fact,
    MatterCtx,
    as_1d,
    as_float,
    as_range,
    fail,
    matter_kind,
    matter_panel,
    one_of,
    same_length,
    to_jsonable,
)
from ._style import NARROW_EM as _NARROW_EM
from ._style import Label as _Label
from ._style import LabelPlacer as _Placer
from ._style import clean_axes, seq_cmap
from ._style import draw_label as _draw_spot
from ._style import text_arg as _text_arg
from ._text import chem
from .dynamics import _corner_key, _fmt, _name, _ols, _series_colour

__all__ = ["learning_curve", "parity_density"]

QUANTITY_LABELS.update(
    {
        "final_error": "Error at the largest training set",
        "learning_exponent": "Learning-curve exponent",
        "target_training_size": "Training-set size to reach the target",
        "data_efficiency_ratio": "Data-efficiency ratio",
        "n_points": "Points compared",
        "max_abs_error": "Largest absolute error",
        "p95_abs_error": "95th-percentile absolute error",
        "fraction_beyond_tolerance": "Fraction beyond the tolerance",
        "spec_storage": "Saved figure",
    }
)
CLAIM_ALIASES.update(
    {
        "learning_exponent": ("exponent", "learning exponent", "slope", "scaling exponent"),
        "target_training_size": ("training points", "training structures", "training-set size", "configurations"),
        "data_efficiency_ratio": ("fewer", "times fewer", "data efficiency", "more data-efficient"),
        "final_error": ("error", "final error"),
        "p95_abs_error": ("95th percentile", "P95", "p95"),
        "fraction_beyond_tolerance": ("beyond", "outside the tolerance", "fraction"),
    }
)


def _log_ticks(lo: float, hi: float) -> list[float]:
    """1–2–5 ticks inside (lo, hi) on a log axis; decades only when that gives more than six."""
    out = []
    for k in range(math.floor(math.log10(lo)) - 1, math.ceil(math.log10(hi)) + 1):
        for f in (1.0, 2.0, 5.0):
            v = f * 10.0**k
            if lo <= v <= hi:
                out.append(v)
    if len(out) > 6:
        out = [v for v in out if abs(math.log10(v) - round(math.log10(v))) < 1e-9]
    return out


def _tick_text(v: float, _pos: Any = None) -> str:
    if v >= 1e4:
        k = round(math.log10(v))
        if abs(v - 10.0**k) < 1e-6 * v:
            return f"$\\mathregular{{10^{{{k}}}}}$"
        return f"{v:.0e}".replace("e+0", "e")
    return f"{v:g}"


# --------------------------------------------------------------------------- #
# 1. Learning curve
# --------------------------------------------------------------------------- #

# Synthetic example: error = a·N^b meV/Å per model; 5 repeats with 5% log-normal scatter.
_SYN_LC = {"Equivariant": (400.0, -0.45), "Invariant": (300.0, -0.30)}
_SYN_LC_N = (100, 200, 500, 1000, 2000, 5000, 10000)
_SYN_LC_TARGET = 15.0


def _example_learning_curve() -> dict[str, Any]:
    """Synthetic force-MAE learning curves with known exponents (−0.45 and −0.30), 5 repeats each."""
    rng = np.random.default_rng(17)
    n = np.asarray(_SYN_LC_N, float)
    errors = {}
    for name, (a, b) in _SYN_LC.items():
        reps = a * n[None, :] ** b * np.exp(0.05 * rng.standard_normal((5, n.size)))
        errors[name] = np.round(reps, 3).tolist()
    return {
        "n_train": list(_SYN_LC_N),
        "errors": errors,
        "band": "std",
        "target": _SYN_LC_TARGET,
        "target_label": "target",
        "error_label": "Force MAE",
        "error_unit": "meV/Å",
        "title": "Synthetic learning curves: the equivariant model learns faster",
    }


def _crossing(n: np.ndarray, err: np.ndarray, fit: dict[str, Any], target: float) -> tuple[float | None, str]:
    """Training size where the curve reaches ``target``: interpolated, extrapolated or not reached."""
    ln, le, lt = np.log10(n), np.log10(err), math.log10(target)
    if le[0] <= lt:
        return float(n[0]), "already below the target at the smallest size"
    for i in range(len(n) - 1):
        if (le[i] - lt) * (le[i + 1] - lt) <= 0 and le[i] != le[i + 1]:
            f = (lt - le[i]) / (le[i + 1] - le[i])
            return float(10 ** (ln[i] + f * (ln[i + 1] - ln[i]))), "interpolated between measured sizes"
    b, log_a = fit["b"], fit["log_a"]
    if b < 0:
        return float(10 ** ((lt - log_a) / b)), "extrapolated from the power-law fit"
    return None, "not reached: the error does not fall with more data"


@matter_kind("learning_curve", positional=("n_train", "errors"), example=_example_learning_curve)
def learning_curve(
    n_train: Sequence[float],
    errors: Any,
    *,
    band: str | None = None,
    target: float | None = None,
    target_label: str = "target",
    error_label: str = "Error",
    error_unit: str = "meV/Å",
    compare: tuple[str, str] | None = None,
    title: str | None = None,
    height_mm: float = 62.0,
) -> Any:
    """Test error against training-set size on log–log axes, one curve per model.

    ``errors`` is ``{model: values}`` (or one array for one model): one error per size in
    ``n_train``, or a 2-D array of repeats (rows) × sizes. With repeats, the line is the mean and
    ``band`` must say what the band shows: ``"std"`` (±1 standard deviation) or ``"minmax"``.
    The power law error = a·N^b is fitted to the means (log–log least squares; b with its
    standard error). ``target`` (in ``error_unit``) adds a line and, per model, the training size
    that reaches it (interpolated, or extrapolated from the fit and labelled so); ``compare`` names
    the two models whose sizes at the target are compared (default: the first two).
    """
    n = as_1d(n_train, "n_train", min_len=2, positive=True)
    if np.any(np.diff(n) <= 0):
        fail("n_train must increase strictly.", "Pass the training-set sizes in increasing order, one per column.")
    if isinstance(errors, Mapping):
        raw = dict(errors)
        if not raw:
            fail("errors is empty.", "Pass errors={'model': [e1, e2, ...]}.")
    elif errors is None or isinstance(errors, (str, bytes)) or np.isscalar(errors):
        fail(f"errors must be numbers per model, got {type(errors).__name__}.",
             "Pass errors={'model': [e1, e2, ...]} with one error per training size (or rows of repeats).")  # fmt: skip
    else:
        raw = {"model": errors}
    models: dict[str, np.ndarray] = {}
    for name, vals in raw.items():
        if not isinstance(name, str) or not name.strip():
            fail(f"errors key {name!r} is not a model name.", "Use text keys, one per model.")
        if vals is None or isinstance(vals, (str, bytes)) or np.isscalar(vals):
            fail(f"errors[{name!r}] must be numbers.", f"Pass errors[{name!r}] as one error per training size.")
        try:
            arr = np.asarray(vals, dtype=float)
        except (TypeError, ValueError):
            fail(f"errors[{name!r}] is ragged or holds values that are not numbers.", "Pass equal-length rows of numbers.")
        if arr.ndim == 1:
            arr = as_1d(arr, f"errors[{name!r}]", min_len=2, positive=True)[None, :]
        elif arr.ndim != 2:
            fail(f"errors[{name!r}] must be 1-D (one per size) or 2-D (repeats × sizes).", "Pass a list, or a list of repeat rows.")
        if arr.shape[1] != len(n) and arr.shape[0] == len(n) and arr.shape[1] > 1:
            arr = arr.T
        if arr.shape[1] != len(n):
            fail(f"errors[{name!r}] has {arr.shape[1]} values per repeat, n_train has {len(n)}.",
                 "Pass one error per training size.", rule="matter_length_mismatch")  # fmt: skip
        if not np.isfinite(arr).all() or (arr <= 0).any():
            fail(f"errors[{name!r}] must be finite and positive.", "Errors are plotted on a log axis: pass values > 0, no NaN.")
        models[name] = arr
    repeats = {k: a.shape[0] for k, a in models.items()}
    has_reps = any(r > 1 for r in repeats.values())
    if has_reps and band is None:
        fail("repeats were passed, so the band needs a name.",
             'Pass band="std" (±1 standard deviation over repeats) or band="minmax" (lowest to highest repeat).')  # fmt: skip
    band_kind = one_of(band, "band", ("std", "minmax")) if band is not None else None
    tgt = as_float(target, "target", positive=True) if target is not None else None
    target_label = _text_arg(target_label, "target_label")
    error_label = _text_arg(error_label, "error_label")
    error_unit = _text_arg(error_unit, "error_unit", empty_ok=True)
    names = list(models)
    if compare is not None:
        if isinstance(compare, (str, bytes)) or not isinstance(compare, Sequence) or len(compare) != 2:
            fail("compare must name two models.", f"Pass compare=({names[0]!r}, ...), using: {', '.join(names)}.")
        bad = [c for c in compare if c not in models]
        if bad or compare[0] == compare[1]:
            fail(f"compare={tuple(compare)!r} must name two different models.", f"Use two of: {', '.join(names)}.")
        pair = (str(compare[0]), str(compare[1]))
    else:
        pair = (names[0], names[1]) if len(names) > 1 else None
    height = as_float(height_mm, "height_mm", positive=True)
    if title is not None:
        _text_arg(title, "title")
    eu = chem(error_unit, "plain")

    stats: dict[str, dict[str, Any]] = {}
    fact_list: list[Fact] = []
    for name, arr in models.items():
        mean = arr.mean(axis=0)
        lo = hi = None
        if arr.shape[0] > 1:
            if band_kind == "std":
                sd = arr.std(axis=0, ddof=1)
                lo, hi = mean - sd, mean + sd
            else:
                lo, hi = arr.min(axis=0), arr.max(axis=0)
        slope, icpt, se = _ols(np.log10(n), np.log10(mean))
        fit = {"b": slope, "log_a": icpt, "b_se": se}
        st: dict[str, Any] = {"mean": mean, "low": lo, "high": hi, "fit": fit, "repeats": int(arr.shape[0])}
        spread = ""
        if lo is not None and hi is not None:
            spread = (f" ± {float(hi[-1] - mean[-1]):.3g} (1 s.d.)" if band_kind == "std"
                      else f", {float(lo[-1]):.3g} to {float(hi[-1]):.3g} over repeats")  # fmt: skip
        fact_list.append(Fact("final_error", float(f"{mean[-1]:.4g}"), error_unit, item=name,
                              method=f"N = {n[-1]:,.0f}, mean of {arr.shape[0]} repeat{'s' if arr.shape[0] > 1 else ''}{spread}"))  # fmt: skip
        se_txt = f" ± {se:.2g}" if se is not None else ""
        fact_list.append(Fact("learning_exponent", round(slope, 3), item=name,
                              method=f"power law fitted by log–log least squares over {len(n)} sizes{se_txt} (standard error)"))  # fmt: skip
        if tgt is not None:
            n_star, how = _crossing(n, mean, fit, tgt)
            st["n_target"], st["target_how"] = n_star, how
            if n_star is None:
                fact_list.append(Fact("target_training_size", "not reached", item=name, method=how))
            else:
                fact_list.append(Fact("target_training_size", float(f"{n_star:.3g}"), "training points", item=name,
                                      method=f"error = {_fmt(tgt)} {eu}; {how}"))  # fmt: skip
        stats[name] = st
    ratio = None
    if tgt is not None and pair is not None:
        a_n, b_n = stats[pair[0]].get("n_target"), stats[pair[1]].get("n_target")
        if a_n and b_n:
            ratio = b_n / a_n
            extrap = [p for p in pair if stats[p]["target_how"].startswith("extrapolated")]
            more, less = (pair[0], pair[1]) if ratio >= 1 else (pair[1], pair[0])
            fact_list.append(Fact("data_efficiency_ratio", float(f"{max(ratio, 1 / ratio):.3g}"), item=f"{more} vs {less}",
                                  method=f"{less} needs {max(ratio, 1 / ratio):.3g}× the training points of {more} to reach "
                                         f"{_fmt(tgt)} {eu}" + (f" ({', '.join(extrap)} extrapolated)" if extrap else "")))  # fmt: skip

    def _draw(ax: Axes, m: MatterCtx) -> None:
        clean_axes(ax, m, grid_x=False, grid_y=True)
        narrow = m.width_em < _NARROW_EM
        ax.set_xscale("log")
        ax.set_yscale("log")
        x_hi_data = float(n[-1])
        reach = [st["n_target"] for st in stats.values() if st.get("n_target") and st["n_target"] > x_hi_data]
        x_lo = float(n[0]) / 1.4
        # Just past the furthest drawn point: the last measured size, or an extrapolated
        # crossing (drawn up to 4x the data) with a marker's room.
        furthest = max(x_hi_data, min(max(reach), 4.0 * x_hi_data)) if reach else x_hi_data
        x_hi = 1.15 * furthest
        ys = [st["mean"] for st in stats.values()] + [st["low"] for st in stats.values() if st["low"] is not None]
        ys += [st["high"] for st in stats.values() if st["high"] is not None]
        y_all = np.concatenate(ys)
        y_all = y_all[y_all > 0]
        y_lo, y_hi = float(y_all.min()), float(y_all.max())
        if tgt is not None:
            y_lo, y_hi = min(y_lo, tgt), max(y_hi, tgt)
        y_lo, y_hi = y_lo / 1.35, y_hi * 1.35
        ax.set_ylim(y_lo, y_hi)
        ax.set_xlim(x_lo, x_hi)
        for axis, (lo_, hi_) in ((ax.xaxis, (x_lo, x_hi)), (ax.yaxis, (y_lo, y_hi))):
            ticks = _log_ticks(lo_, hi_)
            if narrow and axis is ax.xaxis:
                ticks = [v for v in ticks if abs(math.log10(v) - round(math.log10(v))) < 1e-9] or ticks
            axis.set_major_locator(FixedLocator(ticks))
            axis.set_major_formatter(FuncFormatter(_tick_text))
            axis.set_minor_locator(NullLocator() if axis is ax.yaxis else LogLocator(base=10.0, subs="auto"))
            axis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("Training-set size N", fontsize=m.label_pt)
        ax.set_ylabel(m.chem(f"{error_label} ({error_unit})" if error_unit else error_label), fontsize=m.label_pt)
        m.refit(ax)
        texts = {k: _name(k) + f" ({st['fit']['b']:.2f})".replace("-", "\N{MINUS SIGN}") for k, st in stats.items()}
        w_mm, _ = m.axes_mm(ax)
        lab_mm = max(m.text_mm(t, m.annot_pt, "bold") for t in texts.values()) + 1.6
        frac = min(lab_mm / max(w_mm, 1e-6), 0.42)
        # The series labels sit at the end of their own line, right of the last measured point
        # when there is room: widen the axis by at most what one label needs beyond it.
        lx0, l_last = math.log10(x_lo), math.log10(x_hi_data)
        x_max = max(x_hi, min(10 ** ((l_last - frac * lx0) / (1.0 - frac)), 2.0 * x_hi)) if not reach else x_hi
        ax.set_xlim(x_lo, x_max)
        place = _Placer(ax, m, m.annot_pt)
        cols = {}
        if tgt is not None:
            ax.axhline(tgt, color=m.theme.muted, lw=m.lw(0.9), ls=(0, (4.0, 2.0)), zorder=2)
            place.add_line([x_lo, x_max], [tgt, tgt], 0.3)
        for i, (name, st) in enumerate(stats.items()):
            col = _series_colour(m, i)
            cols[name] = col
            if st["low"] is not None:
                ax.fill_between(n, st["low"], st["high"], facecolor=col, edgecolor="none", alpha=0.18, zorder=2)
            ax.plot(n, st["mean"], "o-", color=col, lw=m.lw(1.3), ms=m.ms(4.2), mec=m.theme.background, mew=m.lw(0.5), zorder=5)
            fit = st["fit"]
            xf = np.geomspace(float(n[0]), max(float(n[-1]), st.get("n_target") or 0.0) if tgt is not None else float(n[-1]), 50)
            xf = xf[xf <= x_hi]
            yf = 10 ** (fit["log_a"] + fit["b"] * np.log10(xf))
            inside = xf <= n[-1]
            ax.plot(xf[inside], yf[inside], color=col, lw=m.lw(0.8), ls=(0, (3.0, 1.6)), zorder=4)
            if (~inside).any():
                ax.plot(xf[~inside], yf[~inside], color=col, lw=m.lw(0.8), ls=(0, (1.0, 1.6)), zorder=4)
            place.add_line(n, st["mean"], m.lw(1.3) * PT_TO_MM / 2 + 0.25)
            place.add_points(n, st["mean"], m.ms(4.2) * PT_TO_MM / 2)
            place.add_line(xf, yf, 0.25)
            if st["low"] is not None:
                place.add_line(n, st["high"], 0.2)
                place.add_line(n, st["low"], 0.2)
            nt = st.get("n_target")
            if nt is not None and x_lo <= nt <= x_hi:
                ax.plot([nt], [tgt], "o", ms=m.ms(4.6), mfc=m.theme.background, mec=col, mew=m.lw(1.1), zorder=6)
                place.add_points([nt], [tgt], m.ms(4.6) * PT_TO_MM / 2)
        failed = []
        for name, st in stats.items():
            ends = [(float(n[-1]), float(st["mean"][-1]))]
            nt = st.get("n_target")
            if tgt is not None and nt is not None and nt > float(n[-1]) and x_lo <= nt <= x_hi:
                ends.append((float(nt), float(tgt)))  # the end of its extrapolated line
            spot = None
            for ex_, ey_ in ends:
                spot = place.place(_Label(ex_, ey_, texts[name], m.ctx.text_color(cols[name]), "bold",
                                          ("right", "above_right", "below_right", "above", "below", "above_left",
                                           "below_left"), 1.2, optional=True), tiers=(1.0, 2.2, 3.6))  # fmt: skip
                if spot is not None:
                    break
            if spot is None:
                failed.append(name)
            else:
                _draw_spot(ax, m, spot, m.annot_pt)
        if failed:
            _corner_key(ax, m, [(texts[k], cols[k]) for k in failed])
        if tgt is not None:
            done = False
            for text in (m.chem(f"{target_label} {_fmt(tgt)} {error_unit}".strip()), m.chem(f"{_fmt(tgt)} {error_unit}".strip())):
                for xa in np.geomspace(x_lo * 1.08, float(n[-1]), 6):
                    spot = place.place(_Label(float(xa), tgt, text, m.ctx.text_color(m.theme.muted), "normal",
                                              ("above_right", "below_right"), 0.6, optional=True, leaders=False))  # fmt: skip
                    if spot is not None:
                        _draw_spot(ax, m, spot, m.annot_pt)
                        done = True
                        break
                if done:
                    break

    parts = []
    reps = max(repeats.values())
    if has_reps:
        parts.append(f"mean of {reps} repeats, band {'±1 s.d.' if band_kind == 'std' else 'min–max'}")
    parts.append("dashed: power-law fit, exponent in labels")
    if tgt is not None:
        parts.append("○: target reached")
    data = {
        "n_train": n,
        "errors": models,
        "band": band_kind,
        "target": tgt,
        "error_unit": error_unit,
        "models": stats,
        "compare": pair,
        "data_efficiency_ratio": ratio,
        "log_axes": True,
    }
    return matter_panel(
        "learning_curve",
        _draw,
        title=title or "Learning curve",
        label=error_label,
        unit=error_unit or None,
        height_mm=height,
        describe=f"Learning curves of {chem(error_label, 'plain')} against training-set size, log–log ({', '.join(names)})",
        facts=fact_list,
        measure_note="; ".join(parts),
        data=data,
    )


# --------------------------------------------------------------------------- #
# 2. Parity density for very large test sets
# --------------------------------------------------------------------------- #

#: Up to this many pairs the spec keeps the pairs; above it, the binned counts.
_RAW_MAX = 20_000
_ERR_BINS = 41
_MAX_GROUP_FACTS = 12


def _example_parity_density() -> dict[str, Any]:
    """Synthetic held-out force components (eV/Å) for 4,000 atoms of three elements.

    Reference forces are Gaussian (σ = 1.2 eV/Å); the MLIP's error is Gaussian with an
    element-dependent width (Li 20, O 35, S 50 meV/Å) plus a 1% tail at 4× the width.
    """
    rng = np.random.default_rng(23)
    n = 4000
    elem = rng.choice(np.array(["Li", "O", "S"]), size=n, p=[0.5, 0.3, 0.2])
    width = np.select([elem == "Li", elem == "O"], [0.020, 0.035], 0.050)
    ref = rng.normal(0.0, 1.2, n)
    tail = rng.random(n) < 0.01
    pred = ref + rng.normal(0.0, 1.0, n) * width * np.where(tail, 4.0, 1.0)
    return {
        "y_true": np.round(ref, 5).tolist(),
        "y_pred": np.round(pred, 5).tolist(),
        "groups": elem.tolist(),
        "tolerance": 100.0,
        "xlabel": "DFT force (eV/Å)",
        "ylabel": "MLIP force (eV/Å)",
        "title": "Synthetic force parity on 4,000 held-out atoms",
    }


def _load_array(value: Any, name: str) -> Any:
    """``value`` itself, or the array in the ``.npy`` file it names."""
    if isinstance(value, (str, os.PathLike)):
        path = Path(value)
        if path.suffix.lower() != ".npy" or not path.is_file():
            fail(f"{name}={str(value)!r} is not an existing .npy file.",
                 f"Pass {name}= as numbers, or the path of a .npy file saved with numpy.save.")  # fmt: skip
        try:
            return np.load(path, allow_pickle=False)
        except (OSError, ValueError) as exc:
            fail(f"{str(path)!r} could not be read as a .npy array ({exc}).", "Save the array with numpy.save(path, array).")
    return value


def _expand_npy(value: Any) -> dict[str, Any] | None:
    """``parity_density("ref.npy", y_pred="pred.npy")`` or ``parity_density("pairs.npz")``."""
    if not isinstance(value, (str, os.PathLike)):
        return None
    path = Path(value)
    if path.suffix.lower() == ".npz":
        if not path.is_file():
            fail(f"{str(path)!r} does not exist.", "Pass the path of an existing .npz file.")
        with np.load(path, allow_pickle=False) as z:
            keys = list(z.files)
            if {"y_true", "y_pred"} <= set(keys):
                out = {"y_true": z["y_true"], "y_pred": z["y_pred"]}
                if "groups" in keys:
                    out["groups"] = z["groups"]
                return out
            if len(keys) == 2:
                return {"y_true": z[keys[0]], "y_pred": z[keys[1]]}
        fail(f"{str(path)!r} holds {', '.join(keys)}; expected y_true and y_pred.",
             "Save it with numpy.savez(path, y_true=reference, y_pred=prediction).")  # fmt: skip
    return {"y_true": _load_array(value, "y_true")}


def _lightness(rgb: np.ndarray) -> np.ndarray:
    """CIE L* of sRGB colours (rows of r, g, b in 0..1)."""
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    y = lin @ np.array([0.2126, 0.7152, 0.0722])
    return np.where(y > 216 / 24389, 116 * np.cbrt(y) - 16, y * 24389 / 27)


def _uniform_cmap(m: MatterCtx, start: float = 0.22) -> LinearSegmentedColormap:
    """The theme's sequential ramp resampled so lightness changes linearly (perceptually uniform
    in L*), starting past its faintest end so a single count stays visible on the background."""
    base = seq_cmap(m, "mintmatter_parity_density_base")
    pos = np.linspace(start, 1.0, 256)
    rgb = np.array([to_rgb(base(float(p))) for p in pos])
    light = _lightness(rgb)
    order = np.argsort(light)
    lv, pv = light[order], pos[order]
    lv, keep = np.unique(lv, return_index=True)
    pv = pv[keep]
    targets = np.linspace(light[0], light[-1], 256)
    new_pos = np.interp(targets, lv, pv)
    return LinearSegmentedColormap.from_list("mintmatter_parity_density", [base(float(p)) for p in new_pos], N=256)


def _metrics(yt: np.ndarray, yp: np.ndarray, scale: float, tol: float | None) -> dict[str, Any]:
    err = (yp - yt) * scale
    aerr = np.abs(err)
    n = int(yt.size)
    mean_t = float(yt.mean())
    ss_tot = float(np.dot(yt - mean_t, yt - mean_t))
    ss_res = float(np.dot(yp - yt, yp - yt))
    i_max = int(np.argmax(aerr))
    out = {
        "n": n,
        "mae": float(aerr.mean()),
        "rmse": math.sqrt(float(np.dot(err, err)) / n),
        "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else None,
        "p95": float(np.percentile(aerr, 95)),
        "max_abs_error": float(aerr[i_max]),
        "max_index": i_max,
        "max_at_reference": float(yt[i_max]),
        "max_at_prediction": float(yp[i_max]),
        "tolerance": tol,
        "frac_beyond": float(np.count_nonzero(aerr > tol)) / n if tol is not None else None,
    }
    return out


def _hist2d(yt: np.ndarray, yp: np.ndarray, lo: float, hi: float, nb: int) -> np.ndarray:
    """Counts[i_ref, i_pred] on nb × nb equal bins over (lo, hi), by integer binning and bincount."""
    w = (hi - lo) / nb
    ix = np.clip(((yt - lo) / w).astype(np.int64), 0, nb - 1)
    iy = np.clip(((yp - lo) / w).astype(np.int64), 0, nb - 1)
    return np.bincount(ix * nb + iy, minlength=nb * nb).reshape(nb, nb).astype(np.int32)


def _group_metrics(groups: np.ndarray, yt: np.ndarray, yp: np.ndarray, scale: float) -> dict[str, dict[str, float]]:
    names, inv = np.unique(groups, return_inverse=True)
    err = (yp - yt) * scale
    cnt = np.bincount(inv, minlength=len(names))
    sa = np.bincount(inv, weights=np.abs(err), minlength=len(names))
    s2 = np.bincount(inv, weights=err * err, minlength=len(names))
    return {str(g): {"n": int(c), "mae": float(a / c), "rmse": math.sqrt(float(q / c))}
            for g, c, a, q in zip(names, cnt, sa, s2, strict=True) if c}  # fmt: skip


def _binned_arg(value: Any) -> dict[str, Any]:
    """Validate a ``binned=`` record (written by the panel for large inputs)."""
    hint = "Rebuild the panel from y_true= and y_pred=; binned= is written by parity_density itself."
    if not isinstance(value, Mapping):
        fail("binned must be the record parity_density writes for large inputs.", hint)
    need = {"counts", "lim", "err_counts", "err_lim", "metrics"}
    if not need <= set(value):
        fail(f"binned lacks {', '.join(sorted(need - set(value)))}.", hint)
    counts = np.asarray(value["counts"])
    if counts.ndim != 2 or counts.shape[0] != counts.shape[1] or counts.shape[0] < 2 or (counts < 0).any():
        fail("binned counts must be a square 2-D array of counts >= 0.", hint)
    met = value["metrics"]
    if not isinstance(met, Mapping) or not {"n", "mae", "rmse", "p95", "max_abs_error"} <= set(met):
        fail("binned metrics are incomplete.", hint)
    if int(counts.sum()) != int(met["n"]) or int(np.asarray(value["err_counts"]).sum()) != int(met["n"]):
        fail(f"binned counts sum to {int(counts.sum())}, but the metrics are for n = {met['n']}.", hint)
    lo, hi = as_range(value["lim"], "binned lim")
    e_lo, e_hi = as_range(value["err_lim"], "binned err_lim")
    return {
        "counts": counts.astype(np.int32),
        "lim": (lo, hi),
        "err_counts": np.asarray(value["err_counts"], dtype=np.int64),
        "err_lim": (e_lo, e_hi),
        "metrics": dict(met),
        "groups": dict(value["groups"]) if value.get("groups") else None,
    }


@matter_kind("parity_density", positional=("y_true", "y_pred"), example=_example_parity_density, expand=_expand_npy,
             spec=lambda recorded, panel: _spec_for(recorded, panel))
def parity_density(
    y_true: Sequence[float] | str | None = None,
    y_pred: Sequence[float] | str | None = None,
    *,
    groups: Sequence[Any] | None = None,
    xlabel: str = "DFT reference (eV/Å)",
    ylabel: str = "MLIP prediction (eV/Å)",
    unit: str = "eV/Å",
    error_scale: float = 1000.0,
    error_unit: str = "meV/Å",
    tolerance: float | None = None,
    bins: int | None = None,
    show_error_inset: bool = True,
    title: str | None = None,
    height_mm: float = 66.0,
    binned: Mapping[str, Any] | None = None,
) -> Any:
    """Parity of 10⁵–10⁶ predictions against reference as a rasterised 2-D density on 1:1 axes.

    ``y_true`` and ``y_pred`` are arrays or ``.npy`` paths (or pass one ``.npz`` holding both as
    the first argument). Pairs with a NaN in either are left out. n, MAE, RMSE, R², the 95th-
    percentile and largest absolute error (and where it is) and, with ``tolerance`` (in
    ``error_unit``), the fraction of points beyond it are computed from every pair; ``groups``
    (one label per pair: element, dataset) adds per-group n, MAE and RMSE. ``bins`` per axis
    defaults to 2·n^(1/3) within 40–160. Above 20,000 pairs the saved spec holds ``binned=``
    (counts, error histogram, metrics) instead of the pairs; ``binned=`` is not for hand use.
    """
    for nm, val in (("xlabel", xlabel), ("ylabel", ylabel), ("unit", unit), ("error_unit", error_unit)):
        _text_arg(val, nm, empty_ok=nm == "unit")
    scale = as_float(error_scale, "error_scale", positive=True)
    tol = as_float(tolerance, "tolerance", positive=True) if tolerance is not None else None
    height = as_float(height_mm, "height_mm", positive=True)
    if title is not None:
        _text_arg(title, "title")
    eu = error_unit
    eu_plain = chem(eu, "plain")
    yt_all = yp_all = None
    group_arr = None
    if binned is not None:
        if y_true is not None or y_pred is not None:
            fail("pass either y_true and y_pred or binned, not both.", "Drop binned=; it is written by the panel itself.")
        rec = _binned_arg(binned)
        counts, (lo, hi) = rec["counts"], rec["lim"]
        err_counts, (e_lo, e_hi) = rec["err_counts"], rec["err_lim"]
        met, gmet = rec["metrics"], rec["groups"]
        tol = met.get("tolerance") if tol is None else tol
        stored = "binned"
    else:
        if y_true is None or y_pred is None:
            missing = "y_true" if y_true is None else "y_pred"
            fail(f"{missing} is required.", "Pass y_true= (reference) and y_pred= (prediction) as arrays or .npy paths.")
        yt_all = as_1d(_load_array(y_true, "y_true"), "y_true", allow_nan=True)
        yp_all = as_1d(_load_array(y_pred, "y_pred"), "y_pred", allow_nan=True)
        same_length(y_true=yt_all, y_pred=yp_all)
        if groups is not None:
            if isinstance(groups, (str, bytes)) or np.isscalar(groups):
                fail("groups must hold one label per pair.", "Pass groups= as a list of element or dataset names.")
            group_arr = np.asarray(groups)
            if group_arr.ndim != 1:
                fail("groups must be one-dimensional.", "Pass one label per pair in groups=.")
            same_length(y_true=yt_all, groups=group_arr)
        ok = np.isfinite(yt_all) & np.isfinite(yp_all)
        if int(ok.sum()) < 2:
            fail("fewer than two (y_true, y_pred) pairs are both finite.", "Pass at least two pairs with numbers in both.")
        all_ok = bool(ok.all())
        yt = yt_all if all_ok else yt_all[ok]
        yp = yp_all if all_ok else yp_all[ok]
        met = _metrics(yt, yp, scale, tol)
        met["dropped"] = int(yt_all.size - yt.size)
        lo_d = float(min(yt.min(), yp.min()))
        hi_d = float(max(yt.max(), yp.max()))
        span = max(hi_d - lo_d, 1e-9)
        lo, hi = lo_d - 0.04 * span, hi_d + 0.04 * span
        n_bins = int(as_float(bins, "bins", minimum=10, maximum=600)) if bins is not None else int(np.clip(round(2 * met["n"] ** (1 / 3)), 40, 160))
        counts = _hist2d(yt, yp, lo, hi, n_bins)
        bound = max(met["p95"] * 2.0, met["mae"] * 3.0, 1e-12)
        e_lo, e_hi = -bound, bound
        err = np.clip((yp - yt) * scale, -bound, bound)
        err_counts = np.bincount(np.clip(((err + bound) / (2 * bound) * _ERR_BINS).astype(np.int64), 0, _ERR_BINS - 1),
                                 minlength=_ERR_BINS)  # fmt: skip
        gmet = _group_metrics(group_arr if all_ok or group_arr is None else group_arr[ok], yt, yp, scale) if group_arr is not None else None
        stored = "pairs" if yt_all.size <= _RAW_MAX else "binned"
    n = int(met["n"])
    nb = int(counts.shape[0])

    # ---- facts ------------------------------------------------------------------------
    up = chem(unit, "plain")
    dropped = int(met.get("dropped") or 0)
    pairs = f"over {n:,} pairs" + (f" ({dropped:,} with NaN left out)" if dropped else "")
    fact_list = [
        Fact("n_points", n, method="finite (reference, prediction) pairs"),
        Fact("mae", float(f"{met['mae']:.4g}"), eu, method=f"mean |prediction − reference| {pairs}"),
        Fact("rmse", float(f"{met['rmse']:.4g}"), eu, method=f"root-mean-square error {pairs}"),
    ]
    if met.get("r2") is not None:
        fact_list.append(Fact("r2", float(f"{met['r2']:.6g}"), method="1 − SS_res/SS_tot about the reference mean"))
    fact_list.append(Fact("p95_abs_error", float(f"{met['p95']:.4g}"), eu, method="95% of pairs have a smaller |error|"))
    where = f"at reference {_fmt(met['max_at_reference'], 4)} {up}, prediction {_fmt(met['max_at_prediction'], 4)} {up}"
    if met.get("max_index") is not None:
        where += f" (pair index {int(met['max_index'])})"
    fact_list.append(Fact("max_abs_error", float(f"{met['max_abs_error']:.4g}"), eu, method=where))
    if tol is not None and met.get("frac_beyond") is not None:
        frac = float(met["frac_beyond"])
        fact_list.append(Fact("fraction_beyond_tolerance", round(100.0 * frac, 3), "%", item=f"|error| > {_fmt(tol)} {eu_plain}",
                              method=f"{round(frac * n):,} of {n:,} pairs"))  # fmt: skip
    if gmet:
        shown_groups = sorted(gmet, key=lambda g: -gmet[g]["n"])[:_MAX_GROUP_FACTS]
        for g in shown_groups:
            v = gmet[g]
            fact_list.append(Fact("mae", float(f"{v['mae']:.4g}"), eu, item=g, method=f"{v['n']:,} pairs; RMSE {v['rmse']:.3g} {eu_plain}"))
        if len(gmet) > len(shown_groups):
            fact_list.append(Fact("groups", len(gmet), text=f"{len(gmet)} groups; per-group metrics for all are in the panel data"))
    if stored == "binned":
        fact_list.append(Fact("spec_storage", "binned counts",
                              text=f"The saved figure holds {nb} × {nb} binned counts and the metrics computed from all "
                                   f"{n:,} pairs, not the pairs themselves"))  # fmt: skip

    mae, rmse, r2 = met["mae"], met["rmse"], met.get("r2")
    err_edges = np.linspace(e_lo, e_hi, len(err_counts) + 1)

    def _draw(ax: Axes, m: MatterCtx) -> None:
        clean_axes(ax, m, grid_x=False, grid_y=False)
        narrow = m.width_em < _NARROW_EM
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal", adjustable="box")
        ticks = [t for t in MaxNLocator(4 if narrow else 6).tick_values(lo, hi) if lo <= t <= hi]
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xlabel(m.chem(xlabel), fontsize=m.label_pt)
        ax.set_ylabel(m.chem(ylabel), fontsize=m.label_pt)
        cmap = _uniform_cmap(m).with_extremes(bad=(0.0, 0.0, 0.0, 0.0))
        shown = np.ma.masked_less(counts.T.astype(float), 1.0)
        top = max(float(counts.max()), 2.0)
        im = ax.imshow(shown, extent=(lo, hi, lo, hi), origin="lower", interpolation="nearest", cmap=cmap,
                       norm=LogNorm(vmin=1.0, vmax=top), aspect="equal", zorder=2)  # fmt: skip
        ax.plot([lo, hi], [lo, hi], color=m.theme.ink, lw=m.lw(0.8), ls=(0, (3.5, 2.0)), zorder=5)
        cax = ax.inset_axes([1.04, 0.10, 0.04, 0.80])
        cbar = ax.figure.colorbar(im, cax=cax)
        cbar.outline.set_edgecolor(m.theme.grid)
        cbar.outline.set_linewidth(m.lw(0.5))
        cbar.dividers.set_visible(False)
        cbar.ax.tick_params(labelsize=m.tick_pt, length=m.lw(2.0), width=m.lw(0.5), colors=m.theme.ink)
        decades = [10.0**k for k in range(10) if 10.0**k <= top]
        if narrow and len(decades) > 3:
            decades = decades[:: math.ceil(len(decades) / 3)]
        cbar.set_ticks(decades)
        cbar.ax.yaxis.set_major_formatter(FuncFormatter(_tick_text))
        cbar.ax.minorticks_off()
        cbar.set_label("Count per bin", fontsize=m.tick_pt, color=m.theme.ink, labelpad=m.lw(2.0))
        m.refit(ax)

        w_mm, h_mm = m.axes_mm(ax)
        side = max(min(w_mm, h_mm), 1e-6)
        stats = [f"MAE {mae:.3g} {eu}", f"RMSE {rmse:.3g} {eu}"]
        if r2 is not None:
            stats.append(f"R^2 = {r2:.4f}" if r2 > 0.99 else f"R^2 = {r2:.3f}")
        stats.append(f"n = {n:,}")
        line_mm = m.annot_pt * PT_TO_MM * 1.3
        pad = 0.04
        for keep in (stats, [stats[0], stats[-1]], stats[:1]):
            wide = max(m.text_mm(m.chem(s), m.annot_pt) for s in keep) / side
            tall = len(keep) * line_mm / side
            if (1.0 - pad - tall) - (pad + wide) > 0.04:
                ax.text(pad, 1.0 - pad, "\n".join(m.chem(s) for s in keep), transform=ax.transAxes, ha="left",
                        va="top", fontsize=m.annot_pt, color=m.theme.ink, linespacing=1.3, zorder=8)  # fmt: skip
                break

        if show_error_inset and not narrow:
            ins = ax.inset_axes([0.58, 0.09, 0.38, 0.22])
            ins.set_facecolor(m.theme.background)
            for spine in ("top", "right", "left"):
                ins.spines[spine].set_visible(False)
            ins.spines["bottom"].set_color(m.theme.axis)
            ins.spines["bottom"].set_linewidth(m.lw(0.5))
            ins.stairs(err_counts, err_edges, fill=True, facecolor=m.accent(0), edgecolor="none", alpha=0.7)
            ins.axvline(0.0, color=m.theme.ink, lw=m.lw(0.6), ls="--")
            ins.set_yticks([])
            ins.set_xlim(e_lo, e_hi)
            ins.locator_params(axis="x", nbins=3)
            ins.tick_params(axis="x", labelsize=m.tick_pt, length=m.lw(2.0), width=m.lw(0.5), colors=m.theme.ink, pad=1)
            ins_w = 0.38 * side
            head = f"Error ({eu})" if m.text_mm(m.chem(f"Error ({eu})"), m.tick_pt) < ins_w else "Error"
            ins.set_title(m.chem(head), fontsize=m.tick_pt, color=m.theme.ink, pad=m.lw(1.5))
            ins.patch.set_alpha(0.0)

    note = f"dashed: y = x; colour: log count, {nb} × {nb} bins"
    if stored == "binned":
        note += "; spec stores the binned counts"
    data = {
        "y_true": yt_all,
        "y_pred": yp_all,
        "groups": group_arr,
        "counts": counts,
        "lim": (lo, hi),
        "bins": nb,
        "err_counts": err_counts,
        "err_lim": (e_lo, e_hi),
        "n": n,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "p95_abs_error": met["p95"],
        "max_abs_error": met["max_abs_error"],
        "tolerance": tol,
        "fraction_beyond_tolerance": met.get("frac_beyond"),
        "group_metrics": gmet,
        "unit": unit,
        "error_unit": eu,
        "error_scale": scale,
        "aspect_equal": True,
        "rasterised": True,
        "stored": stored,
        "_binned_record": {
            "counts": counts,
            "lim": [lo, hi],
            "err_counts": np.asarray(err_counts, dtype=np.int64),
            "err_lim": [e_lo, e_hi],
            "metrics": {k: v for k, v in met.items()},
            "groups": gmet,
        } if stored == "binned" and binned is None else None,
    }  # fmt: skip
    return matter_panel(
        "parity_density",
        _draw,
        title=title or "Prediction against reference",
        label=ylabel,
        height_mm=height,
        describe=f"Parity density of {n:,} predictions on 1:1 axes (MAE {mae:.3g} {eu_plain})",
        facts=fact_list,
        measure_note=note,
        data=data,
    )


def _spec_for(spec: dict[str, Any], panel: Any) -> dict[str, Any]:
    """The recorded spec, rewritten so it never embeds a large raw array or a file path
    (``matter_kind(spec=...)``).

    Above ``_RAW_MAX`` pairs the pairs are replaced by ``binned=`` (counts, error histogram,
    metrics); a ``.npy`` path is replaced by its array.
    """
    record = panel.matter_data.get("_binned_record")
    spec = dict(spec)
    if record is not None:
        for key in ("y_true", "y_pred", "groups"):
            spec.pop(key, None)
        spec["binned"] = to_jsonable(record)
    else:
        for key in ("y_true", "y_pred", "groups"):
            val = spec.get(key)
            if isinstance(val, str) or (isinstance(val, Mapping) and "$file" in val):
                spec[key] = to_jsonable(panel.matter_data[key])
    return spec
