"""Lattice and molecular dynamics: ``matter.phonon``, ``matter.rdf`` and ``matter.msd``.

Conventions (stated in each panel's measure line or facts):

* Phonon frequencies follow the phonopy convention: an imaginary mode is drawn and passed
  as a negative frequency. The panel converts between THz, cm⁻¹ and meV
  (1 THz = 33.35641 cm⁻¹ = 4.135667696 meV). Branches are compared in ascending-frequency
  order at each q-point, so crossings do not count as differences.
* g(r) is normalised to 1 at long range. The first shell is the first stretch where g > 1;
  its peak is the highest point there and the first minimum is the lowest point between it
  and the next stretch above 1. The coordination number is
  CN = 4πρ ∫₀^r_min r² g(r) dr, with ρ the number density of the partner species.
* MSD: D = slope / 2d from an ordinary least-squares line over a stated window (default the
  middle 20–80% of the time span), reported in cm² s⁻¹. The Nernst–Einstein conductivity
  σ = n z²e² D / k_B T ignores ion–ion correlation (Haven ratio 1) and is labelled an estimate.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.ticker import LogLocator, MaxNLocator, NullFormatter
from mintfig._explain.core import PT_TO_MM

from ._core import (
    CLAIM_ALIASES,
    QUANTITY_LABELS,
    Fact,
    MatterCtx,
    as_1d,
    as_2d,
    as_float,
    as_pairs,
    as_range,
    fail,
    matter_kind,
    matter_panel,
    one_of,
)
from ._style import NARROW_EM as _NARROW_EM
from ._style import Label as _Label
from ._style import LabelPlacer as _Placer
from ._style import clean_axes
from ._style import draw_label as _draw_spot
from ._style import text_arg as _text_arg
from ._text import chem

__all__ = ["msd", "phonon", "rdf"]

QUANTITY_LABELS.update(
    {
        "max_frequency": "Highest phonon frequency",
        "imaginary_modes": "Imaginary modes",
        "max_imaginary_frequency": "Largest imaginary frequency",
        "acoustic_optical_gap": "Acoustic–optical gap",
        "rms_frequency_difference": "RMS frequency difference",
        "max_frequency_difference": "Largest frequency difference",
        "first_peak_position": "First-shell peak position",
        "first_peak_height": "First-shell peak height",
        "first_minimum": "First minimum",
        "coordination_number": "Coordination number",
        "peak_position_difference": "First-peak position difference",
        "diffusion_coefficient": "Diffusion coefficient",
        "msd_exponent": "MSD log–log exponent",
        "ne_conductivity": "Nernst–Einstein conductivity",
    }
)
CLAIM_ALIASES.update(
    {
        "diffusion_coefficient": ("diffusion coefficient", "diffusivity", "D"),
        "msd_exponent": ("exponent", "α"),
        "ne_conductivity": ("conductivity", "σ", "Nernst–Einstein conductivity"),
        "max_imaginary_frequency": ("imaginary frequency", "imaginary mode", "soft mode"),
        "acoustic_optical_gap": ("acoustic-optical gap", "acoustic–optical gap", "phonon gap"),
        "rms_frequency_difference": ("RMS difference", "RMS frequency difference"),
        "first_peak_position": ("first peak", "first-shell peak", "peak position"),
    }
)


# --------------------------------------------------------------------------- #
# Shared helpers (also used by ml.py and phase.py)
# --------------------------------------------------------------------------- #


def _series_colour(m: MatterCtx, i: int) -> str:
    cols = m.theme.series_colors or m.theme.accent_colors
    return cols[i % len(cols)]


def _name(text: str) -> str:
    """A series or model name for in-axes text: markup converted, digits left on the line."""
    return chem(text, "mathtext", formulas=False)


def _fmt(v: float, digits: int = 3) -> str:
    return f"{v:.{digits}g}".replace("-", "\N{MINUS SIGN}")


def _sci(v: float, digits: int = 2) -> str:
    """``2.1×10^-5`` markup for a number in scientific notation (plain for 0.01–1000)."""
    if v == 0 or 1e-2 <= abs(v) < 1e3:
        return _fmt(v, digits + 1)
    exp = math.floor(math.log10(abs(v)))
    mant = v / 10.0**exp
    return f"{mant:.{digits - 1}f}×10^{exp}".replace("-", "\N{MINUS SIGN}")


def _traces(value: Any, name: str, labels: Any, *, min_len: int = 2) -> dict[str, np.ndarray]:
    """One or more named 1-D traces from an array, a list of arrays or a ``{name: array}`` map."""
    if value is None:
        fail(f"{name} is required.", f"Pass {name}= as an array, a list of arrays or {{name: array}}.")
    if isinstance(value, Mapping):
        if not value:
            fail(f"{name} is empty.", f"Pass at least one trace in {name}=.")
        if labels is not None:
            fail(f"labels= names the traces of a list, but {name}= is already a {{name: array}} map.",
                 f"Drop labels=, or pass {name}= as a list of arrays.")  # fmt: skip
        out = {}
        for key, vals in value.items():
            if not isinstance(key, str) or not key.strip():
                fail(f"{name} key {key!r} is not a name.", f"Use text keys in {name}=, one per trace.")
            out[key] = as_1d(vals, f"{name}[{key!r}]", min_len=min_len, allow_nan=True)
        return out
    if isinstance(value, (str, bytes)) or np.isscalar(value):
        fail(f"{name} must be numbers, got {type(value).__name__}.",
             f"Pass {name}= as an array, a list of arrays or {{name: array}}.")  # fmt: skip
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        arr = None
    if arr is not None and arr.ndim == 1:
        rows = [as_1d(arr, name, min_len=min_len, allow_nan=True)]
    elif arr is not None and arr.ndim == 2:
        rows = [as_1d(r, f"{name}[{i}]", min_len=min_len, allow_nan=True) for i, r in enumerate(as_2d(arr, name, allow_nan=True))]
    else:
        rows = [as_1d(r, f"{name}[{i}]", min_len=min_len, allow_nan=True) for i, r in enumerate(value)]
        if not rows:
            fail(f"{name} is empty.", f"Pass at least one trace in {name}=.")
    if labels is None:
        names = [name] if len(rows) == 1 else [f"{name} {i + 1}" for i in range(len(rows))]
    else:
        if isinstance(labels, str):
            labels = [labels]
        names = [_text_arg(lb, "labels") for lb in labels]
        if len(names) != len(rows):
            fail(f"labels has {len(names)} names for {len(rows)} traces.", "Pass one name per trace in labels=.",
                 rule="matter_length_mismatch")  # fmt: skip
    if len(set(names)) != len(names):
        fail("labels repeat a name.", "Give each trace its own name.")
    return dict(zip(names, rows, strict=True))


def _per_trace(value: Any, names: Sequence[str], name: str, *, positive: bool = True) -> dict[str, float | None]:
    """A number for every trace from one number, a list (one per trace) or ``{name: number}``."""
    if value is None:
        return dict.fromkeys(names)
    if isinstance(value, Mapping):
        bad = [k for k in value if k not in names]
        if bad:
            fail(f"{name} names {', '.join(map(repr, bad))}, which are not traces.", f"Use the trace names: {', '.join(names)}.")
        return {n: (as_float(value[n], f"{name}[{n!r}]", positive=positive) if value.get(n) is not None else None) for n in names}
    if isinstance(value, (list, tuple, np.ndarray)):
        vals = list(value)
        if len(vals) != len(names):
            fail(f"{name} has {len(vals)} values for {len(names)} traces.", f"Pass one {name} per trace, or one number for all.",
                 rule="matter_length_mismatch")  # fmt: skip
        return {n: (as_float(v, f"{name}[{i}]", positive=positive) if v is not None else None) for i, (n, v) in enumerate(zip(names, vals, strict=True))}
    v = as_float(value, name, positive=positive)
    return dict.fromkeys(names, v)


def _ols(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float | None]:
    """Slope, intercept and the slope's standard error of an ordinary least-squares line."""
    slope, icpt = np.polyfit(x, y, 1)
    n = len(x)
    se = None
    if n > 2:
        resid = y - (slope * x + icpt)
        sxx = float(np.sum((x - x.mean()) ** 2))
        se = math.sqrt(float(np.sum(resid**2)) / (n - 2) / sxx) if sxx > 0 else None
    return float(slope), float(icpt), se


def _end_label(place: _Placer, ax: Axes, m: MatterCtx, x: np.ndarray, y: np.ndarray, text: str, colour: str,
               *, prefs: Sequence[str] = ("right", "above_right", "below_right", "above", "below", "left"),
               gap_mm: float = 1.0, optional: bool = True) -> bool:  # fmt: skip
    """Name a series at its last finite point, else at the first clear point scanned inward."""
    ok = np.flatnonzero(np.isfinite(x) & np.isfinite(y))
    xl, yl = ax.get_xlim(), ax.get_ylim()
    ok = [int(i) for i in ok if min(xl) <= x[i] <= max(xl) and min(yl) <= y[i] <= max(yl)]
    if not ok:
        return False
    order = ok[::-1]
    step = max(1, len(order) // 16)
    for i in order[::step]:
        spot = place.place(_Label(float(x[i]), float(y[i]), text, m.ctx.text_color(colour), "bold", prefs, gap_mm,
                                  optional=True, leaders=False))  # fmt: skip
        if spot is not None:
            _draw_spot(ax, m, spot, m.annot_pt)
            return True
    if not optional:
        spot = place.place(_Label(float(x[order[0]]), float(y[order[0]]), text, m.ctx.text_color(colour), "bold", prefs, gap_mm))
        if spot is not None:
            _draw_spot(ax, m, spot, m.annot_pt)
            return True
    return False


def _corner_key(ax: Axes, m: MatterCtx, entries: Sequence[tuple[str, str]], *, corner: str = "upper right") -> None:
    """Coloured series names stacked in a corner of the plot box (no frame), one per line."""
    w_mm, h_mm = m.axes_mm(ax)
    line = m.annot_pt * PT_TO_MM * 1.3
    right = corner.endswith("right")
    x = 1.0 - 1.0 / max(w_mm, 1e-6) if right else 1.0 / max(w_mm, 1e-6)
    y = 1.0 - 0.6 / max(h_mm, 1e-6)
    for text, colour in entries:
        ax.text(x, y, text, transform=ax.transAxes, ha="right" if right else "left", va="top",
                fontsize=m.annot_pt, fontweight="bold", color=m.ctx.text_color(colour), zorder=8)  # fmt: skip
        y -= line / max(h_mm, 1e-6)


def _in_range_ticks(ax: Axes, lo: float, hi: float, axis: str = "y") -> None:
    """Keep only ticks inside (lo, hi): the audit reads every tick label an axes holds."""
    get = ax.get_yticks if axis == "y" else ax.get_xticks
    put = ax.set_yticks if axis == "y" else ax.set_xticks
    eps = 1e-9 * abs(hi - lo)
    put([t for t in get() if lo - eps <= t <= hi + eps])


# --------------------------------------------------------------------------- #
# 1. Phonon dispersion
# --------------------------------------------------------------------------- #

#: THz to each display unit.
_FROM_THZ = {"THz": 1.0, "cm^-1": 33.35641, "meV": 4.135667696}
_UNIT_ALIASES = {"thz": "THz", "cm^-1": "cm^-1", "cm-1": "cm^-1", "cm⁻¹": "cm^-1", "1/cm": "cm^-1", "mev": "meV"}
_UNIT_AXIS = {"THz": "Frequency", "cm^-1": "Frequency", "meV": "Energy"}

# Synthetic dispersion of the example (THz): three acoustic branches rising to A at the zone
# boundary, three optical branches falling by d from O at Γ. Gap = min(O − d) − max(A).
_SYN_ACOUSTIC = (3.0, 3.6, 5.5)
_SYN_OPTICAL = ((8.6, 0.8), (9.2, 0.6), (10.4, 1.2))
_SYN_MLIP_SCALE = 0.97
_SYN_SOFT = 3.4  # THz dip of the MLIP's lowest branch at M (gives 0.97 × 3.0 − 3.4 = −0.49 THz)


def _unit(value: Any, name: str) -> str:
    key = _UNIT_ALIASES.get(str(value).strip().lower()) if isinstance(value, str) else None
    if key is None:
        fail(f"{name}={value!r} is not a phonon unit.", f"Use one of: {', '.join(_FROM_THZ)}.")
    return key


def _syn_path(s: np.ndarray) -> np.ndarray:
    """Fraction of the way to the zone boundary along Γ–X–M–Γ–R (s = 0..4)."""
    return np.select(
        [s <= 1.0, s <= 2.0, s <= 3.0],
        [s, 1.0 - 0.12 * np.sin(np.pi * (s - 1.0)), 3.0 - s],
        s - 3.0,
    )


def _example_phonon() -> dict[str, Any]:
    """Synthetic six-branch dispersion (THz) for DFT, and an MLIP 3% softer with a soft mode at M."""
    s = np.linspace(0.0, 4.0, 201)
    g = _syn_path(s)
    branches = [a * np.sin(0.5 * np.pi * g) for a in _SYN_ACOUSTIC]
    branches += [o - d * np.sin(0.5 * np.pi * g) ** 2 for o, d in _SYN_OPTICAL]
    dft = np.array(branches)
    mlip = _SYN_MLIP_SCALE * dft
    mlip[0] -= _SYN_SOFT * np.exp(-(((s - 2.0) / 0.1) ** 2))
    f = np.linspace(0.0, 11.5, 116)
    dos = np.exp(-0.5 * ((f[:, None] - dft.ravel()[None, :]) / 0.18) ** 2).sum(axis=1)
    r = lambda a: np.round(a, 4).tolist()
    return {
        "q_dist": r(s),
        "frequencies": [r(b) for b in dft],
        "q_ticks": [(0.0, "Γ"), (1.0, "X"), (2.0, "M"), (3.0, "Γ"), (4.0, "R")],
        "overlay": [r(b) for b in mlip],
        "name": "DFT",
        "overlay_name": "MLIP",
        "dos_frequency": r(f),
        "dos": r(dos / dos.max()),
        "title": "Synthetic phonons: the MLIP softens at M",
    }


def _q_where(q: float, ticks: Sequence[tuple[float, str]], span: float) -> str:
    near = [(abs(p - q), lbl) for p, lbl in ticks if abs(p - q) <= 0.02 * span]
    if near:
        return f"at {min(near)[1]}"
    before = [lbl for p, lbl in ticks if p < q]
    after = [lbl for p, lbl in ticks if p > q]
    if before and after:
        return f"between {before[-1]} and {after[0]}"
    return f"at q = {q:.3g}"


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """``[(start, stop_inclusive), ...]`` of the True stretches of ``mask``."""
    idx = np.flatnonzero(mask)
    if not idx.size:
        return []
    breaks = np.flatnonzero(np.diff(idx) > 1)
    starts = np.r_[idx[0], idx[breaks + 1]]
    stops = np.r_[idx[breaks], idx[-1]]
    return [(int(a), int(b)) for a, b in zip(starts, stops, strict=True)]


def _run_where(q: np.ndarray, a: int, b: int, ticks: Sequence[tuple[float, str]], span: float) -> str:
    lo, hi = float(q[a]), float(q[b])
    inside = [lbl for p, lbl in ticks if lo - 0.02 * span <= p <= hi + 0.02 * span]
    if inside:
        return f"around {inside[0]}" if len(inside) == 1 else f"from {inside[0]} to {inside[-1]}"
    return _q_where(0.5 * (lo + hi), ticks, span)


def _bands(value: Any, name: str, n_q: int) -> np.ndarray:
    arr = as_2d(value, name, min_shape=(1, 2))
    if arr.shape[1] != n_q and arr.shape[0] == n_q:
        arr = arr.T
    if arr.shape[1] != n_q:
        fail(f"{name} has {arr.shape[1]} frequencies per branch, q_dist has {n_q} points.",
             "Pass one row per branch with one frequency per q_dist point.", rule="matter_length_mismatch")  # fmt: skip
    return arr


@matter_kind("phonon", positional=("q_dist", "frequencies"), example=_example_phonon)
def phonon(
    q_dist: Sequence[float],
    frequencies: Sequence[Sequence[float]],
    *,
    q_ticks: Sequence[tuple[float, str]] = (),
    unit: str = "THz",
    input_unit: str = "THz",
    overlay: Sequence[Sequence[float]] | None = None,
    name: str = "DFT",
    overlay_name: str = "MLIP",
    dos_frequency: Sequence[float] | None = None,
    dos: Sequence[float] | None = None,
    n_acoustic: int = 3,
    imaginary_tol_thz: float = 0.05,
    ylim: tuple[float, float] | None = None,
    title: str | None = None,
    height_mm: float = 66.0,
) -> Any:
    """Phonon dispersion along a q-path, with an aligned DOS and an optional second set overlaid.

    ``frequencies`` is one row per branch over ``q_dist``, in ``input_unit``; the panel draws
    them in ``unit`` (THz, cm^-1 or meV). Negative values are imaginary modes (phonopy
    convention); a branch below −``imaginary_tol_thz`` counts as imaginary. ``overlay`` is a
    second set on the same q-points (e.g. an MLIP against DFT), drawn dashed; the RMS and largest
    difference compare branches in ascending order at each q-point. The acoustic–optical gap is
    the lowest of the upper branches minus the highest of the lowest ``n_acoustic``, when positive.
    ``dos`` (on ``dos_frequency``, ``input_unit``) is drawn beside the dispersion.
    """
    q = as_1d(q_dist, "q_dist", min_len=2)
    if np.any(np.diff(q) < 0) or q[-1] <= q[0]:
        fail("q_dist must be non-decreasing along the path.", "Pass cumulative distances along the q-path.")
    u_in, u_out = _unit(input_unit, "input_unit"), _unit(unit, "unit")
    conv = _FROM_THZ[u_out] / _FROM_THZ[u_in]
    fr = _bands(frequencies, "frequencies", len(q)) * conv
    ov = _bands(overlay, "overlay", len(q)) * conv if overlay is not None else None
    if ov is not None and ov.shape != fr.shape:
        fail(f"overlay has {ov.shape[0]} branches, frequencies has {fr.shape[0]}.",
             "Pass the overlay on the same q-points with the same number of branches (interpolate it first).",
             rule="matter_length_mismatch")  # fmt: skip
    name = _text_arg(name, "name")
    overlay_name = _text_arg(overlay_name, "overlay_name")
    if ov is not None and name == overlay_name:
        fail("name and overlay_name are the same.", "Name the two sets differently, e.g. 'DFT' and 'MLIP'.")
    span = float(q[-1] - q[0])
    ticks = as_pairs(q_ticks, "q_ticks", second=str, within=(float(q[0]) - 1e-6 * span, float(q[-1]) + 1e-6 * span))
    n_ac = int(as_float(n_acoustic, "n_acoustic", minimum=0, maximum=12))
    tol = as_float(imaginary_tol_thz, "imaginary_tol_thz", minimum=0.0) * _FROM_THZ[u_out]
    height = as_float(height_mm, "height_mm", positive=True)
    if title is not None:
        _text_arg(title, "title")
    dos_f = dos_v = None
    if dos is not None or dos_frequency is not None:
        if dos is None or dos_frequency is None:
            fail("dos and dos_frequency go together.", "Pass both dos= and dos_frequency= (the grid it is sampled on), or neither.")
        dos_f = as_1d(dos_frequency, "dos_frequency") * conv
        dos_v = as_1d(dos, "dos")
        if len(dos_f) != len(dos_v):
            fail(f"dos has {len(dos_v)} values, dos_frequency {len(dos_f)}.", "Pass one DOS value per frequency.",
                 rule="matter_length_mismatch")  # fmt: skip
        if (dos_v < 0).any():
            fail("dos has negative values.", "A density of states is >= 0.")
    u_plain = chem(u_out, "plain")

    # ---- facts ------------------------------------------------------------------------
    sets = {name: fr} | ({overlay_name: ov} if ov is not None else {})
    fact_list: list[Fact] = []
    per_set: dict[str, dict[str, Any]] = {}
    for label, arr in sets.items():
        i_b, i_q = np.unravel_index(int(np.argmax(arr)), arr.shape)
        f_max = float(arr[i_b, i_q])
        info: dict[str, Any] = {"max": f_max, "q_max": float(q[i_q])}
        fact_list.append(Fact("max_frequency", round(f_max, 4), u_out, item=label,
                              method=f"highest branch, {_q_where(float(q[i_q]), ticks, span)}"))  # fmt: skip
        low = arr.min(axis=0)
        runs = _runs(low < -tol)
        i_min = int(np.argmin(low))
        info.update({"min": float(low[i_min]), "imaginary": bool(runs), "imaginary_runs": [(float(q[a]), float(q[b])) for a, b in runs]})
        if runs:
            where = ", ".join(_run_where(q, a, b, ticks, span) for a, b in runs)
            fact_list.append(Fact("imaginary_modes", "yes", item=label,
                                  text=f"{label} has imaginary modes {where} (frequencies below −{tol:.2g} {u_plain})"))  # fmt: skip
            mag = -float(low[i_min])
            info.update({"max_imaginary": mag, "q_imaginary": float(q[i_min])})
            fact_list.append(Fact("max_imaginary_frequency", round(mag, 4), u_out, item=label,
                                  method=f"plotted as −{mag:.3g}, {_q_where(float(q[i_min]), ticks, span)}"))  # fmt: skip
        else:
            fact_list.append(Fact("imaginary_modes", "none", item=label,
                                  text=f"{label} has no imaginary modes (lowest frequency {_fmt(float(low[i_min]))} "
                                       f"{u_plain}; tolerance {tol:.2g} {u_plain})"))  # fmt: skip
        if n_ac and arr.shape[0] > n_ac:
            srt = np.sort(arr, axis=0)
            top_ac, bot_op = float(srt[:n_ac].max()), float(srt[n_ac:].min())
            info["gap"] = bot_op - top_ac if bot_op > top_ac else None
            if info["gap"] is not None:
                fact_list.append(Fact("acoustic_optical_gap", round(info["gap"], 4), u_out, item=label,
                                      method=f"lowest optical ({_fmt(bot_op)}) minus highest of the {n_ac} acoustic branches ({_fmt(top_ac)})"))  # fmt: skip
        per_set[label] = info
    diff = None
    if ov is not None:
        diff = np.sort(ov, axis=0) - np.sort(fr, axis=0)
        rms = float(np.sqrt(np.mean(diff**2)))
        i_b, i_q = np.unravel_index(int(np.argmax(np.abs(diff))), diff.shape)
        d_max = float(diff[i_b, i_q])
        pair = f"{overlay_name} vs {name}"
        fact_list.append(Fact("rms_frequency_difference", round(rms, 4), u_out, item=pair,
                              method=f"over {fr.shape[0]} branches × {len(q)} q-points, branches in ascending order"))  # fmt: skip
        fact_list.append(Fact("max_frequency_difference", round(abs(d_max), 4), u_out, item=pair,
                              method=f"{overlay_name} {'above' if d_max > 0 else 'below'} {name}, branch {i_b + 1} "
                                     f"{_q_where(float(q[i_q]), ticks, span)}"))  # fmt: skip

    # ---- drawing ------------------------------------------------------------------------
    all_f = np.concatenate([fr.ravel()] + ([ov.ravel()] if ov is not None else []))
    f_lo, f_hi = float(all_f.min()), float(all_f.max())
    if ylim is not None:
        y_lo, y_hi = as_range(ylim, "ylim")
    else:
        pad = 0.05 * (f_hi - min(f_lo, 0.0))
        y_lo = min(f_lo, 0.0) - (pad if f_lo < -tol else 0.0)
        y_hi = f_hi + pad
    has_dos = dos_f is not None
    imag_any = any(p["imaginary"] for p in per_set.values())

    def _draw(ax: Axes, m: MatterCtx) -> None:
        narrow = m.width_em < _NARROW_EM
        if has_dos:
            ax.set_axis_off()
            split = 0.70 if narrow else 0.76
            ax_b = ax.inset_axes([0.0, 0.0, split, 1.0])
            ax_d = ax.inset_axes([split + 0.03, 0.0, 1.0 - split - 0.03, 1.0])
        else:
            ax_b, ax_d = ax, None
        clean_axes(ax_b, m, grid_x=False, grid_y=False)
        ax_b.set_xlim(float(q[0]), float(q[-1]))
        ax_b.set_ylim(y_lo, y_hi)
        if ticks:
            ax_b.set_xticks([p for p, _ in ticks])
            ax_b.set_xticklabels([m.chem(lbl) for _, lbl in ticks], fontsize=m.tick_pt)
        else:
            ax_b.set_xticks([])
        ax_b.yaxis.set_major_locator(MaxNLocator(5 if narrow else 6))
        ax_b.set_ylabel(m.chem(f"{_UNIT_AXIS[u_out]} ({u_out})"), fontsize=m.label_pt)
        _in_range_ticks(ax_b, y_lo, y_hi)
        if ax_d is not None:
            clean_axes(ax_d, m, grid_x=False, grid_y=False)
            ax_d.set_ylim(y_lo, y_hi)
            ax_d.set_yticks([])
            ax_d.set_xticks([])
            ax_d.spines["left"].set_visible(True)
            ax_d.set_xlabel("DOS", fontsize=m.label_pt)
        m.refit(ax)

        for p, _ in ticks:
            ax_b.axvline(p, color=m.theme.grid, lw=m.lw(0.6), zorder=1)
        if y_lo < 0:
            ax_b.axhspan(y_lo, 0.0, facecolor=m.theme.context_fill, edgecolor="none", alpha=0.45, zorder=0)
            ax_b.axhline(0.0, color=m.theme.muted, lw=m.lw(0.7), zorder=2)
        main_col = m.theme.ink if ov is not None else m.accent(0)
        ov_col = m.accent(1) if ov is not None else None
        for b in fr:
            ax_b.plot(q, b, color=main_col, lw=m.lw(1.1), solid_capstyle="round", zorder=4)
        if ov is not None:
            for b in ov:
                ax_b.plot(q, b, color=ov_col, lw=m.lw(1.2), ls=(0, (3.2, 1.8)), zorder=5)
        # The largest imaginary frequency is named beside its dip.
        place = _Placer(ax_b, m, m.annot_pt)
        for arr in sets.values():
            for b in arr:
                place.add_line(q, b, m.lw(1.1) * PT_TO_MM / 2 + 0.15)
        for i, (label, info) in enumerate(per_set.items()):
            if not info["imaginary"]:
                continue
            col = ov_col if (ov is not None and i == 1) else main_col
            qi, fi = info["q_imaginary"], -info["max_imaginary"]
            ax_b.plot([qi], [fi], "o", ms=m.ms(4.0), color=col, mec=m.theme.background, mew=m.lw(0.5), zorder=6)
            place.add_points([qi], [fi], m.ms(4.0) * PT_TO_MM / 2)
            text = m.chem(f"{info['max_imaginary']:.2g}i {u_out}")
            spot = place.place(_Label(qi, fi, text, m.ctx.text_color(col), "bold",
                                      ("right", "left", "below_right", "below_left"), 1.0, optional=True))  # fmt: skip
            if spot is not None:
                _draw_spot(ax_b, m, spot, m.annot_pt)

        if ax_d is not None and dos_f is not None and dos_v is not None:
            ax_d.fill_betweenx(dos_f, 0.0, dos_v, facecolor=main_col, edgecolor="none", alpha=0.15, zorder=2)
            ax_d.plot(dos_v, dos_f, color=main_col, lw=m.lw(0.9), zorder=3)
            ax_d.set_xlim(0.0, float(dos_v.max()) * 1.08 or 1.0)
            if y_lo < 0:
                ax_d.axhline(0.0, color=m.theme.muted, lw=m.lw(0.7), zorder=2)

    parts = [f"{name} solid, {overlay_name} dashed"] if ov is not None else []
    if imag_any or y_lo < 0:
        parts.append("below 0: imaginary")
    if has_dos:
        parts.append(f"right: {name} DOS" if ov is not None else "right: DOS")
    note = "; ".join(parts) or None
    data = {
        "q_dist": q,
        "frequencies": fr,
        "overlay": ov,
        "unit": u_out,
        "input_unit": u_in,
        "q_ticks": ticks,
        "names": list(sets),
        "dos_frequency": dos_f,
        "dos": dos_v,
        "imaginary_tol": tol,
        "n_acoustic": n_ac,
        "sets": per_set,
        "difference": diff,
        "ylim": (y_lo, y_hi),
    }
    summary = f"{name} and {overlay_name} overlaid" if ov is not None else name
    return matter_panel(
        "phonon",
        _draw,
        title=title or "Phonon dispersion",
        label=_UNIT_AXIS[u_out],
        unit=u_out,
        height_mm=height,
        describe=f"Phonon dispersion ({summary}) in {u_plain}" + (" with the DOS" if has_dos else ""),
        facts=fact_list,
        measure_note=note,
        data=data,
    )


# --------------------------------------------------------------------------- #
# 2. Radial distribution function
# --------------------------------------------------------------------------- #

# Synthetic first shells of the example: (centre Å, width Å, coordination number); ρ in Å^-3.
_SYN_RDF = {"AIMD": (1.98, 0.090, 4.0), "MLIP": (2.01, 0.095, 4.0)}
_SYN_RHO = 0.05


def _syn_g(r: np.ndarray, centre: float, width: float, cn: float, rho: float) -> np.ndarray:
    shell = cn / (4.0 * np.pi * rho * np.maximum(r, 1e-6) ** 2) * np.exp(-0.5 * ((r - centre) / width) ** 2) / (width * math.sqrt(2 * np.pi))
    second = (1.0 + 0.35 * np.exp(-(((r - 4.1) / 0.45) ** 2))) / (1.0 + np.exp(-(r - 3.05) / 0.12))
    return shell + second


def _example_rdf() -> dict[str, Any]:
    """Synthetic Li–O g(r) from AIMD and an MLIP: Gaussian first shells of known CN on a smooth tail."""
    r = np.linspace(0.0, 7.0, 351)
    rng = np.random.default_rng(5)
    traces = {}
    for name, (c, w, cn) in _SYN_RDF.items():
        g = _syn_g(r, c, w, cn, _SYN_RHO) * (1.0 + 0.01 * rng.standard_normal(r.size))
        traces[name] = np.round(np.clip(g, 0.0, None), 4).tolist()
    return {
        "r": np.round(r, 4).tolist(),
        "g": traces,
        "pair": "Li–O",
        "number_density": _SYN_RHO,
        "title": "Synthetic Li–O g(r): MLIP against AIMD",
    }


def _first_shell(r: np.ndarray, g: np.ndarray) -> dict[str, Any]:
    """First-shell peak and first minimum (see the module docstring)."""
    ok = np.isfinite(g)
    gg = np.where(ok, g, -np.inf)
    above = ok & (g > 1.0)
    out: dict[str, Any] = {}
    if not above.any():
        ip = int(np.argmax(gg))
        out["rule"] = "g(r) never exceeds 1: highest point"
        i_end = len(g)
    else:
        i0 = int(np.argmax(above))
        below_after = np.flatnonzero(~above[i0:])
        i1 = i0 + int(below_after[0]) if below_after.size else len(g)
        ip = i0 + int(np.argmax(gg[i0:i1]))
        if i1 < len(g):
            again = np.flatnonzero(above[i1:])
            i_end = i1 + int(again[0]) if again.size else len(g)
            out["rule"] = "lowest point before g(r) next exceeds 1"
        else:
            i_end = len(g)
            out["rule"] = "g(r) stays above 1: first local minimum"
    out.update({"i_peak": ip, "r_peak": float(r[ip]), "g_peak": float(g[ip])})
    seg = np.where(ok[ip:i_end], g[ip:i_end], np.inf)
    if out["rule"].startswith("g(r) stays above 1") or out["rule"].startswith("g(r) never"):
        d = np.diff(np.where(np.isfinite(seg), seg, np.nan))
        rise = np.flatnonzero(d > 0)
        if not rise.size:
            out.update({"i_min": None, "r_min": None, "g_min": None})
            return out
        i_rel = int(rise[0])
    else:
        i_rel = int(np.argmin(seg))
    if i_rel == 0:
        out.update({"i_min": None, "r_min": None, "g_min": None})
        return out
    # The centre of the run of points within 1% of the peak-to-minimum depth (a flat floor).
    g_lo = float(seg[i_rel])
    depth = out["g_peak"] - g_lo
    near = np.isfinite(seg) & (seg <= g_lo + 0.01 * depth)
    a = b = i_rel
    while a > 0 and near[a - 1]:
        a -= 1
    while b < len(seg) - 1 and near[b + 1]:
        b += 1
    i_min = ip + (a + b) // 2
    out.update({"i_min": i_min, "r_min": float(r[i_min]), "g_min": float(g[i_min])})
    return out


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


@matter_kind("rdf", positional=("r", "g"), example=_example_rdf)
def rdf(
    r: Sequence[float],
    g: Any,
    *,
    labels: Sequence[str] | None = None,
    pair: str | None = None,
    number_density: Any = None,
    r_unit: str = "Å",
    title: str | None = None,
    height_mm: float = 60.0,
) -> Any:
    """Radial distribution functions g(r) with the first-shell peak and first minimum marked.

    ``g`` is one array, a list of arrays (named by ``labels``) or ``{name: array}``, all on the
    grid ``r``. ``pair`` names the atom pair ("Li–O"). The first-shell peak is the highest point
    of the first stretch where g > 1; the first minimum is the lowest point after it before g
    next exceeds 1. With ``number_density`` (ρ of the partner species, per ``r_unit``³; one
    number or one per trace) the coordination number 4πρ∫₀^r_min r²g(r) dr is computed. With
    more than one trace, each first-peak position is compared with the first trace's.
    """
    rr = as_1d(r, "r", min_len=5)
    if np.any(np.diff(rr) <= 0) or rr[0] < 0:
        fail("r must start at 0 or above and increase strictly.", "Pass the bin centres of g(r) in increasing order.")
    traces = _traces(g, "g", labels, min_len=5)
    for key, arr in traces.items():
        if len(arr) != len(rr):
            fail(f"g[{key!r}] has {len(arr)} values, r has {len(rr)}.", "Pass every trace on the same r grid.",
                 rule="matter_length_mismatch")  # fmt: skip
        if (arr[np.isfinite(arr)] < 0).any():
            fail(f"g[{key!r}] has negative values.", "g(r) is a density ratio and is >= 0.")
    if pair is not None:
        _text_arg(pair, "pair")
    r_unit = _text_arg(r_unit, "r_unit")
    names = list(traces)
    rho = _per_trace(number_density, names, "number_density")
    height = as_float(height_mm, "height_mm", positive=True)
    if title is not None:
        _text_arg(title, "title")
    ru = chem(r_unit, "plain")

    shells: dict[str, dict[str, Any]] = {}
    fact_list: list[Fact] = []
    for key, arr in traces.items():
        sh = _first_shell(rr, arr)
        if sh["r_min"] is not None and rho[key] is not None:
            sel = (rr <= sh["r_min"]) & np.isfinite(arr)
            sh["cn"] = 4.0 * math.pi * rho[key] * _trapz(rr[sel] ** 2 * arr[sel], rr[sel])
        else:
            sh["cn"] = None
        shells[key] = sh
        item = f"{pair} ({key})" if pair and len(names) > 1 else (pair or key)
        fact_list.append(Fact("first_peak_position", round(sh["r_peak"], 4), r_unit, item=item, method="highest point of the first stretch where g > 1"))
        fact_list.append(Fact("first_peak_height", round(sh["g_peak"], 3), item=item, method="g(r) at the first-shell peak"))
        if sh["r_min"] is not None:
            fact_list.append(Fact("first_minimum", round(sh["r_min"], 4), r_unit, item=item,
                                  method=f"g = {sh['g_min']:.3g}; {sh['rule']}"))  # fmt: skip
        if sh["cn"] is not None:
            fact_list.append(Fact("coordination_number", round(sh["cn"], 3), item=item,
                                  method=f"4πρ∫r²g(r)dr from 0 to {sh['r_min']:.3g} {ru}, ρ = {rho[key]:.4g} {ru}⁻³"))  # fmt: skip
    ref = names[0]
    for key in names[1:]:
        d = shells[key]["r_peak"] - shells[ref]["r_peak"]
        fact_list.append(Fact("peak_position_difference", round(d, 4), r_unit, item=f"{key} vs {ref}",
                              method="difference of first-peak positions"))  # fmt: skip

    g_max = max(float(np.nanmax(a)) for a in traces.values())

    def _draw(ax: Axes, m: MatterCtx) -> None:
        clean_axes(ax, m, grid_x=False, grid_y=False)
        narrow = m.width_em < _NARROW_EM
        ax.set_xlim(float(rr[0]), float(rr[-1]))
        top = g_max * 1.12
        ax.set_ylim(0.0, top)
        ax.xaxis.set_major_locator(MaxNLocator(5 if narrow else 7, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(4 if narrow else 5))
        ax.set_xlabel(m.chem(f"r ({r_unit})"), fontsize=m.label_pt)
        ax.set_ylabel(m.chem(f"g(r){', ' + pair if pair else ''}"), fontsize=m.label_pt)
        _in_range_ticks(ax, 0.0, top)
        m.refit(ax)
        ax.axhline(1.0, color=m.theme.grid, lw=m.lw(0.7), ls=":", zorder=1)
        place = _Placer(ax, m, m.annot_pt)
        place.add_line(list(ax.get_xlim()), [1.0, 1.0], 0.3)
        cols = {}
        for i, (key, arr) in enumerate(traces.items()):
            col = _series_colour(m, i)
            cols[key] = col
            ax.plot(rr, arr, color=col, lw=m.lw(1.3), zorder=4 + 0.1 * i)
            place.add_line(rr, arr, m.lw(1.3) * PT_TO_MM / 2 + 0.15)
        for i, (key, sh) in enumerate(shells.items()):
            col = cols[key]
            ax.plot([sh["r_peak"]], [sh["g_peak"]], "o", ms=m.ms(4.5), color=col, mec=m.theme.background, mew=m.lw(0.6), zorder=6)
            place.add_points([sh["r_peak"]], [sh["g_peak"]], m.ms(4.5) * PT_TO_MM / 2)
            if sh["r_min"] is not None:
                y1 = min(sh["g_min"] + 0.1 * top, 0.9)
                ax.plot([sh["r_min"]] * 2, [0.0, y1], color=col, lw=m.lw(0.9), ls=(0, (2.5, 1.5)), zorder=3)
                place.add_line([sh["r_min"]] * 2, [0.0, y1], 0.3)
        # Names beside the first peaks (the highest first); if any will not fit there, all
        # go in a key in the empty upper right. Then the coordination numbers.
        if len(traces) > 1:
            spots = []
            for key in sorted(shells, key=lambda k: -shells[k]["g_peak"]):
                sh = shells[key]
                spots.append(place.place(_Label(sh["r_peak"], sh["g_peak"], _name(key), m.ctx.text_color(cols[key]), "bold",
                                                ("right", "above_right", "left", "above_left", "below_right"), 1.0,
                                                optional=True, leaders=False)))  # fmt: skip
            if all(sp is not None for sp in spots):
                for sp in spots:
                    _draw_spot(ax, m, sp, m.annot_pt)
            else:
                _corner_key(ax, m, [(_name(k), cols[k]) for k in traces])
        for key, sh in shells.items():
            if sh["cn"] is None or sh["r_min"] is None:
                continue
            if narrow and key != ref:
                continue
            text = m.chem(f"CN {sh['cn']:.1f}")
            # Just above the top of the cutoff line, clear of the g = 1 guide.
            y_lab = max(min(sh["g_min"] + 0.1 * top, 0.9), 1.0)
            spot = place.place(_Label(sh["r_min"], y_lab, text, m.ctx.text_color(cols[key]), "normal",
                                      ("above_right", "above", "right", "above_left"), 0.8, optional=True, leaders=False))  # fmt: skip
            if spot is not None:
                _draw_spot(ax, m, spot, m.annot_pt)

    has_cn = any(sh["cn"] is not None for sh in shells.values())
    note = "dots: first-shell peak; dashed: first minimum"
    if has_cn:
        note += ", the coordination-number cutoff"
    data = {
        "r": rr,
        "g": traces,
        "pair": pair,
        "number_density": rho,
        "r_unit": r_unit,
        "shells": shells,
        "reference_trace": ref,
    }
    return matter_panel(
        "rdf",
        _draw,
        title=title or (f"{pair} radial distribution" if pair else "Radial distribution function"),
        label="g(r)",
        height_mm=height,
        describe=f"Radial distribution function{'s' if len(names) > 1 else ''}"
        + (f" of {chem(pair, 'plain')}" if pair else "")
        + (f" ({', '.join(names)})" if len(names) > 1 else ""),
        facts=fact_list,
        measure_note=note,
        data=data,
    )


# --------------------------------------------------------------------------- #
# 3. Mean-squared displacement
# --------------------------------------------------------------------------- #

_LEN2_CM2 = {"Å^2": 1e-16, "nm^2": 1e-14, "pm^2": 1e-20}
_LEN2_ALIASES = {"å^2": "Å^2", "å²": "Å^2", "a^2": "Å^2", "ang^2": "Å^2", "nm^2": "nm^2", "nm²": "nm^2", "pm^2": "pm^2"}
_TIME_S = {"fs": 1e-15, "ps": 1e-12, "ns": 1e-9}
_K_B = 1.380649e-23  # J/K
_E = 1.602176634e-19  # C
#: A log–log exponent below this over the fit window is flagged as sub-diffusive.
_SUBDIFFUSIVE = 0.9

# Synthetic example: Li in a solid electrolyte at three temperatures, D in cm² s⁻¹.
_SYN_MSD_D = {"600 K": 0.4e-5, "800 K": 1.0e-5, "1000 K": 2.2e-5}
_SYN_MSD_T = {"600 K": 600.0, "800 K": 800.0, "1000 K": 1000.0}
_SYN_MSD_N = 1.6e22  # Li per cm³


def _example_msd() -> dict[str, Any]:
    """Synthetic Li MSD (Å², 3-D): 6Dt with known D, a 0.3 Å² cage offset and growing noise."""
    t = np.linspace(0.0, 200.0, 201)
    rng = np.random.default_rng(9)
    out = {}
    for name, d in _SYN_MSD_D.items():
        slope = 6.0 * d * 1e4  # Å²/ps from cm²/s
        cage = 0.3 * (1.0 - np.exp(-t / 0.4))
        noise = 0.015 * slope * t * rng.standard_normal(t.size) * np.sqrt(t / t.max())
        out[name] = np.round(np.maximum(slope * t + cage + noise, 0.0), 4).tolist()
    return {
        "time": t.tolist(),
        "msd": out,
        "species": "Li^+",
        "temperature": list(_SYN_MSD_T.values()),
        "carrier_density": _SYN_MSD_N,
        "title": "Synthetic Li⁺ diffusion speeds up with temperature",
    }


@matter_kind("msd", positional=("time", "msd"), example=_example_msd)
def msd(
    time: Sequence[float],
    msd: Any,
    *,
    labels: Sequence[str] | None = None,
    species: str | None = None,
    dim: int = 3,
    fit_window: tuple[float, float] | None = None,
    time_unit: str = "ps",
    msd_unit: str = "Å^2",
    scale: str = "linear",
    temperature: Any = None,
    carrier_density: Any = None,
    charge: int = 1,
    title: str | None = None,
    height_mm: float = 60.0,
) -> Any:
    """Mean-squared displacement against time, with the fitted diffusive window drawn.

    ``msd`` is one array, a list (named by ``labels``) or ``{name: array}`` on ``time``. Over
    ``fit_window`` (default 20–80% of the time span) a least-squares line gives
    D = slope / (2 ``dim``), reported in cm² s⁻¹ with the slope's standard error, and a fit of
    log MSD against log t gives the exponent α (below 0.9 is flagged as sub-diffusive). With a
    ``temperature`` (K) and ``carrier_density`` (cm⁻³) per trace or for all, the Nernst–Einstein
    conductivity n z²e² D / k_B T is given as an estimate that ignores correlation.
    ``scale="loglog"`` draws log–log axes.
    """
    t = as_1d(time, "time", min_len=4)
    if np.any(np.diff(t) <= 0):
        fail("time must increase strictly.", "Pass the lag times in increasing order.")
    traces = _traces(msd, "msd", labels, min_len=4)
    for key, arr in traces.items():
        if len(arr) != len(t):
            fail(f"msd[{key!r}] has {len(arr)} values, time has {len(t)}.", "Pass every trace on the same time grid.",
                 rule="matter_length_mismatch")  # fmt: skip
        if (arr[np.isfinite(arr)] < 0).any():
            fail(f"msd[{key!r}] has negative values.", "A mean-squared displacement is >= 0.")
    d = int(as_float(dim, "dim", minimum=1, maximum=3))
    if d != dim:
        fail(f"dim={dim!r} must be 1, 2 or 3.", "Pass dim=3 for bulk diffusion, 2 for a plane, 1 for a channel.")
    t_unit = one_of(time_unit, "time_unit", tuple(_TIME_S))
    l_unit = _LEN2_ALIASES.get(str(msd_unit).strip().lower()) if isinstance(msd_unit, str) else None
    if l_unit is None:
        fail(f"msd_unit={msd_unit!r} is not an area unit.", f"Use one of: {', '.join(_LEN2_CM2)}.")
    log = one_of(scale, "scale", ("linear", "loglog")) == "loglog"
    if species is not None:
        _text_arg(species, "species")
    z = as_float(charge, "charge")
    if z == 0 or z != int(z):
        fail(f"charge={charge!r} must be a non-zero integer.", "Pass the carrier's charge number, e.g. 1 for Li+, 2 for Mg2+.")
    names = list(traces)
    temps = _per_trace(temperature, names, "temperature")
    dens = _per_trace(carrier_density, names, "carrier_density")
    height = as_float(height_mm, "height_mm", positive=True)
    if title is not None:
        _text_arg(title, "title")
    t_max = float(t[-1])
    if fit_window is None:
        w_lo, w_hi = float(t[0]) + 0.2 * (t_max - float(t[0])), float(t[0]) + 0.8 * (t_max - float(t[0]))
        window_note = "20–80% of the time span"
    else:
        w_lo, w_hi = as_range(fit_window, "fit_window")
        window_note = "the stated window"
    sel = (t >= w_lo - 1e-12) & (t <= w_hi + 1e-12)
    if sel.sum() < 3:
        fail(f"the fit window {w_lo:g} to {w_hi:g} {t_unit} holds {int(sel.sum())} time points; 3 are needed.",
             "Widen fit_window= or pass a finer time grid.")  # fmt: skip
    to_cm2s = _LEN2_CM2[l_unit] / _TIME_S[t_unit]
    lu = chem(l_unit, "plain")

    fits: dict[str, dict[str, Any]] = {}
    fact_list: list[Fact] = []
    issues: list[dict[str, Any]] = []
    for key, arr in traces.items():
        ok = sel & np.isfinite(arr)
        if ok.sum() < 3:
            fail(f"msd[{key!r}] has fewer than 3 finite points in the fit window.", "Widen fit_window= or fill the gaps.")
        slope, icpt, se = _ols(t[ok], arr[ok])
        dcoef = slope / (2 * d) * to_cm2s
        d_se = se / (2 * d) * to_cm2s if se is not None else None
        pos = ok & (t > 0) & (arr > 0)
        alpha = alpha_se = None
        if pos.sum() >= 3:
            alpha, _, alpha_se = _ols(np.log10(t[pos]), np.log10(arr[pos]))
        f = {"slope": slope, "intercept": icpt, "slope_se": se, "D": dcoef, "D_se": d_se, "alpha": alpha, "alpha_se": alpha_se}
        item = f"{species} {key}" if species and len(names) > 1 else (species or key)
        se_txt = f" ± {_sci(d_se)} (standard error of the slope; MSD points are correlated, so it understates the uncertainty)" if d_se is not None else ""
        fact_list.append(Fact("diffusion_coefficient", float(f"{dcoef:.4g}"), "cm^2 s^-1", item=item,
                              method=f"slope/{2 * d} of a linear fit over {w_lo:g}–{w_hi:g} {t_unit}{se_txt}"))  # fmt: skip
        if alpha is not None:
            sub = alpha < _SUBDIFFUSIVE
            f["subdiffusive"] = sub
            a_txt = f" ± {alpha_se:.2g}" if alpha_se is not None else ""
            verdict = (f"; sub-diffusive (below {_SUBDIFFUSIVE:g}), so D is not a long-time diffusion coefficient"
                       if sub else "")  # fmt: skip
            fact_list.append(Fact("msd_exponent", round(alpha, 3), item=item,
                                  method=f"slope of log MSD against log t over {w_lo:g}–{w_hi:g} {t_unit}{a_txt}{verdict}"))  # fmt: skip
            if sub:
                issues.append({
                    "rule": "matter_msd_subdiffusive", "severity": "warning", "blocks_ship": False,
                    "message": f"{chem(item, 'plain')}: MSD grows as t^{alpha:.2f} over the fit window, so the linear-fit D is not a diffusion coefficient.",
                    "fix_hint": "Fit a later window where the log–log slope is near 1 (fit_window=), or run longer.",
                })  # fmt: skip
        if temps[key] is not None and dens[key] is not None:
            sigma = dens[key] * (z * _E) ** 2 * dcoef / (_K_B * temps[key]) * 1000.0  # mS/cm
            f["sigma_ne"] = sigma
            fact_list.append(Fact("ne_conductivity", float(f"{sigma:.3g}"), "mS cm^-1", item=item,
                                  method=f"Nernst–Einstein estimate at {temps[key]:g} K, n = {_sci(dens[key])} cm⁻³, z = {int(z)}; "
                                         "ignores ion–ion correlation (Haven ratio 1)"))  # fmt: skip
        fits[key] = f

    d_vals = [f["D"] for f in fits.values()]
    d_exp = math.floor(math.log10(max(d_vals))) if all(v > 0 for v in d_vals) else None

    def _draw(ax: Axes, m: MatterCtx) -> None:
        clean_axes(ax, m, grid_x=False, grid_y=True)
        narrow = m.width_em < _NARROW_EM
        y_all = np.concatenate([a[np.isfinite(a)] for a in traces.values()])
        if log:
            ax.set_xscale("log")
            ax.set_yscale("log")
            t_pos = t[t > 0]
            y_pos = y_all[y_all > 0]
            ax.set_xlim(float(t_pos.min()), float(t_pos.max()) * 1.05)
            ax.set_ylim(float(y_pos.min()) / 1.5, float(y_pos.max()) * 1.6)
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_major_locator(LogLocator(base=10.0, numticks=6))
                axis.set_minor_formatter(NullFormatter())
        else:
            ax.set_xlim(float(t[0]), t_max)
            ax.set_ylim(0.0, float(y_all.max()) * 1.06)
            ax.xaxis.set_major_locator(MaxNLocator(4 if narrow else 6))
            ax.yaxis.set_major_locator(MaxNLocator(4 if narrow else 5))
            _in_range_ticks(ax, 0.0, float(y_all.max()) * 1.06)
        ax.set_xlabel(m.chem(f"Time ({t_unit})"), fontsize=m.label_pt)
        ax.set_ylabel(m.chem(f"MSD ({l_unit})"), fontsize=m.label_pt)
        m.refit(ax)
        # Room on the right for the series names, each with its D.
        texts = {k: _name(k) + (f": {fits[k]['D'] / 10.0**d_exp:.1f}" if d_exp is not None else "") for k in traces}
        w_mm, _ = m.axes_mm(ax)
        lab_mm = max(m.text_mm(s, m.annot_pt, "bold") for s in texts.values()) + 1.6
        frac = min(lab_mm / max(w_mm, 1e-6), 0.4)
        x0, x1 = ax.get_xlim()
        if log:
            ax.set_xlim(x0, 10 ** (math.log10(x0) + (math.log10(x1) - math.log10(x0)) / (1.0 - frac)))
        else:
            ax.set_xlim(x0, x0 + (x1 - x0) / (1.0 - frac))
            _in_range_ticks(ax, x0, x1, axis="x")
        ax.axvspan(w_lo, w_hi, facecolor=m.theme.context_fill, edgecolor="none", alpha=0.35, zorder=0)
        place = _Placer(ax, m, m.annot_pt)
        cols = {}
        for i, (key, arr) in enumerate(traces.items()):
            col = _series_colour(m, i)
            cols[key] = col
            shown = (t > 0) & (arr > 0) if log else np.isfinite(arr)
            ax.plot(t[shown], arr[shown], color=col, lw=m.lw(1.3), zorder=4)
            f = fits[key]
            tf = np.linspace(w_lo, w_hi, 40)
            yf = f["slope"] * tf + f["intercept"]
            keep = yf > 0 if log else np.ones_like(yf, bool)
            ax.plot(tf[keep], yf[keep], color=m.theme.ink, lw=m.lw(0.9), ls=(0, (3.0, 1.6)), zorder=5)
            place.add_line(t[shown], arr[shown], m.lw(1.3) * PT_TO_MM / 2 + 0.2)
        for key, arr in traces.items():
            shown = (t > 0) & (arr > 0) if log else np.isfinite(arr)
            _end_label(place, ax, m, t[shown], arr[shown], texts[key], cols[key], prefs=("right", "above_right", "below_right"))

    win_txt = f"shaded: fit window {w_lo:g}–{w_hi:g} {t_unit}" if fit_window is not None else "shaded: fit window (20–80%)"
    note = f"{win_txt}; dashed: fit"
    if d_exp is not None:
        note += f"; labels: D (10^{d_exp} cm^2 s^-1)"
    note += "; log–log axes" if log else ""
    data = {
        "time": t,
        "msd": traces,
        "species": species,
        "dim": d,
        "fit_window": (w_lo, w_hi),
        "fit_window_rule": window_note,
        "time_unit": t_unit,
        "msd_unit": l_unit,
        "scale": "loglog" if log else "linear",
        "fits": fits,
        "temperature": temps,
        "carrier_density": dens,
        "charge": int(z),
    }
    return matter_panel(
        "msd",
        _draw,
        title=title or (f"{species} mean-squared displacement" if species else "Mean-squared displacement"),
        label="MSD",
        unit=l_unit,
        height_mm=height,
        describe=f"Mean-squared displacement against time ({lu}, {t_unit})" + (f" for {chem(species, 'plain')}" if species else ""),
        facts=fact_list,
        measure_note=note,
        data=data,
        issues=issues,
    )
