"""Spectroscopy panels: FTIR / Raman / NMR / UV-vis spectra (``matter.spectrum``) and XPS
peak deconvolution (``matter.xps``)."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from mintfig._explain.core import PT_TO_MM

from ._core import (
    QUANTITY_LABELS,
    Fact,
    MatterCtx,
    as_1d,
    as_float,
    as_pairs,
    check_supplied,
    fail,
    matter_kind,
    matter_panel,
    same_length,
)
from ._style import (
    TAG_FIT_ROUNDS,
    PeakTag,
    clean_axes,
    place_peak_tags,
)
from ._text import chem

# Shared helpers (mintmatter._style) under the names this module was written with.
_Tag = PeakTag
_place_tags = place_peak_tags

__all__ = ["spectrum", "xps"]

QUANTITY_LABELS.update(
    {
        "peak_position": "Peak position",
        "area_fraction": "Area fraction",
        "doublet_splitting": "Spin-orbit splitting",
        "doublet_area_ratio": "Doublet area ratio",
        "calibration": "Binding-energy reference",
    }
)

_REVERSED_MODALITIES = frozenset({"ftir", "ir", "xps", "nmr"})
_DEFAULT_XLABELS = {
    "ftir": "Wavenumber (cm^-1)",
    "ir": "Wavenumber (cm^-1)",
    "raman": "Raman shift (cm^-1)",
    "xps": "Binding energy (eV)",
    "nmr": "Chemical shift δ (ppm)",
    "uvvis": "Wavelength (nm)",
    "uv-vis": "Wavelength (nm)",
    "pl": "Wavelength (nm)",
}
_UNITS = {"ftir": "cm^-1", "ir": "cm^-1", "raman": "cm^-1", "xps": "eV", "nmr": "ppm",
          "uvvis": "nm", "uv-vis": "nm", "pl": "nm"}  # fmt: skip
_KIND_MODALITY = {"wavenumber": "ftir", "binding_energy": "xps", "chemical_shift": "nmr", "wavelength": "uvvis"}


# --------------------------------------------------------------------------- #
# Shared peak measures
# --------------------------------------------------------------------------- #


def _half_width(x: np.ndarray, y: np.ndarray, i: int, base: float, lo: int, hi: int) -> float | None:
    """Full width at half height above ``base`` of the peak at index ``i``, searching
    indices ``lo..hi``; one-sided (doubled) when only one side crosses, None when neither."""
    half = base + 0.5 * (y[i] - base)
    if not math.isfinite(half) or y[i] <= base:
        return None

    def _cross(step: int) -> float | None:
        j = i
        while lo <= j + step <= hi:
            k = j + step
            if not math.isfinite(y[k]):
                return None
            if y[k] < half:
                t = (y[j] - half) / (y[j] - y[k]) if y[j] != y[k] else 0.0
                return float(x[j] + t * (x[k] - x[j]))
            j = k
        return None

    left, right = _cross(-1), _cross(1)
    if left is not None and right is not None:
        return abs(right - left)
    if left is not None:
        return 2.0 * abs(x[i] - left)
    if right is not None:
        return 2.0 * abs(right - x[i])
    return None


def _vertex(x: np.ndarray, y: np.ndarray, i: int) -> float:
    """Position of the maximum at index ``i``, refined by a parabola through its neighbours."""
    if 0 < i < len(x) - 1 and np.isfinite(y[i - 1 : i + 2]).all():
        den = y[i - 1] - 2.0 * y[i] + y[i + 1]
        if den < 0:
            shift = 0.5 * (y[i - 1] - y[i + 1]) / den
            if abs(shift) <= 1.0:
                step = x[i + 1] - x[i] if shift > 0 else x[i] - x[i - 1]
                return float(x[i] + shift * step)
    return float(x[i])


def _fmt_pos(value: float) -> str:
    return f"{value:.4g}".replace("-", "\N{MINUS SIGN}")


def _sorted_ascending(x: np.ndarray, name: str) -> np.ndarray | None:
    """Index order that makes ``x`` increase, or fail if it is not monotonic."""
    d = np.diff(x)
    if np.all(d > 0):
        return None
    if np.all(d < 0):
        return np.arange(len(x))[::-1]
    fail(f"{name} must increase or decrease strictly.", f"Sort the data by {name} and drop repeated values.")


# --------------------------------------------------------------------------- #
# spectrum
# --------------------------------------------------------------------------- #


def _voigt(x: np.ndarray, mu: float, w: float, amp: float, eta: float = 0.35) -> np.ndarray:
    g = np.exp(-math.log(2.0) * ((x - mu) / w) ** 2)
    return amp * ((1.0 - eta) * g + eta / (1.0 + ((x - mu) / w) ** 2))


def _example_spectrum() -> dict[str, Any]:
    """Synthetic FTIR of free nucleobases and an H-bonded G≡C pair (pseudo-Voigt bands)."""
    wn = np.linspace(1450.0, 3750.0, 461)
    free = 0.04 + _voigt(wn, 3480, 38, 0.62) + _voigt(wn, 3390, 34, 0.44) + _voigt(wn, 1715, 22, 0.82) + _voigt(wn, 1620, 26, 0.48)
    pair = 0.04 + _voigt(wn, 3190, 75, 0.78) + _voigt(wn, 3330, 48, 0.42) + _voigt(wn, 1668, 26, 0.96) + _voigt(wn, 1590, 24, 0.56)
    return {
        "x": np.round(wn, 2).tolist(),
        "series": {"Free monomers": np.round(free, 5).tolist(), "H-bonded G≡C pair": np.round(pair, 5).tolist()},
        "modality": "ftir",
        "highlight": "H-bonded G≡C pair",
        "peaks": [(3190.0, "ν(N–H)"), (1668.0, "ν(C=O)")],
        "title": "Pairing red-shifts the N–H stretch",
    }  # fmt: skip


def _expand_spectrum(value: Any) -> dict[str, Any]:
    """Arguments for :func:`spectrum` from a ``Spectrum`` or a spectrum file."""
    from ._core import load_dataset
    from .io import Spectrum

    spec = load_dataset(value, Spectrum, "x")
    src = spec.source or {}
    modality = _KIND_MODALITY.get(spec.x_kind, "other")
    if modality == "ftir" and "raman" in f"{src.get('data_type', '')} {src.get('title', '')}".lower():
        modality = "raman"
    path = src.get("path")
    # File stems use "_" as a separator, which chem markup would read as a subscript.
    name = str(src.get("title") or (Path(path).stem.replace("_", " ") if path else "spectrum")) or "spectrum"
    out: dict[str, Any] = {"x": spec.x, "series": {name: spec.y}, "modality": modality}
    if modality == "other":
        kind = spec.x_kind.replace("_", " ").capitalize()
        out["xlabel"] = f"{kind} ({spec.x_unit})" if spec.x_unit else kind
    y_unit = str(spec.y_unit or "")
    if "transmit" in y_unit.lower():
        out["ylabel"], out["minima"] = "Transmittance", True
    else:
        out["ylabel"] = f"Intensity ({y_unit})" if y_unit else "Intensity (a.u.)"
    return out


@matter_kind("spectrum", positional=("x", "series"), example=_example_spectrum, expand=_expand_spectrum)
def spectrum(
    x: Sequence[float],
    series: Mapping[str, Sequence[float]],
    *,
    modality: str = "ftir",
    highlight: str | None = None,
    bands: Sequence[tuple[float, float, str]] = (),
    peaks: Sequence[tuple[float, str]] = (),
    xlabel: str | None = None,
    ylabel: str = "Absorbance (a.u.)",
    offset: float = 0.0,
    title: str | None = None,
    height_mm: float = 64.0,
    show_positions: bool = True,
    minima: bool = False,
) -> Any:
    """One or more FTIR, Raman, NMR, UV-vis or other spectra on a shared x axis.

    FTIR, IR, XPS and NMR are drawn on a reversed x axis (their convention). ``peaks``
    labels bands ``[(x, "ν(C=O)"), ...]``: each is refined to the local maximum of the
    highlighted series near the given position, and its position and FWHM (above the
    local minimum) become facts; ``show_positions`` appends the measured position to the
    drawn label. ``bands`` shades regions ``[(x1, x2, "label"), ...]`` and reports the
    strongest maximum in each. With neither, the strongest band of every series is
    reported. ``offset`` stacks the series (added to series i as ``i * offset``).
    ``minima=True`` reads bands as dips (transmittance): positions are minima and widths
    are taken at half depth.
    ``x`` may also be a ``Spectrum`` or a spectrum file (JCAMP-DX, two-column text).
    """
    xs = as_1d(x, "x", min_len=3)
    if isinstance(series, Mapping):
        raw_series = dict(series)
    elif isinstance(series, (str, bytes)) or not isinstance(series, Sequence):
        fail(
            f"series must map names to intensity arrays, got {type(series).__name__}.",
            "Pass series={'sample': y} (one array per trace, same length as x).",
        )
    else:
        raw_series = {"spectrum": series}
    if not raw_series:
        fail("series is empty.", "Pass at least one trace: series={'sample': y}.")
    ys: dict[str, np.ndarray] = {}
    for name, vals in raw_series.items():
        if not isinstance(name, str) or not name.strip():
            fail(f"series names must be text, got {name!r}.", "Name each trace: series={'sample': y}.")
        ys[name] = as_1d(vals, f"series[{name!r}]", min_len=3, allow_nan=True)
    same_length(x=xs, **{f"series[{k!r}]": v for k, v in ys.items()})
    order = _sorted_ascending(xs, "x")
    if order is not None:
        xs = xs[order]
        ys = {k: v[order] for k, v in ys.items()}
    if not isinstance(modality, str) or not modality.strip():
        fail("modality must name the technique, e.g. 'ftir', 'raman', 'nmr'.", "Pass modality= as text.")
    mod = modality.lower().strip()
    names = list(ys)
    if highlight is not None and highlight not in ys:
        fail(f"highlight={highlight!r} is not one of the series ({', '.join(names)}).", "Pass a series name.")
    focus = highlight if highlight is not None else names[-1]
    for label, val in (("ylabel", ylabel), ("xlabel", xlabel), ("title", title)):
        if val is not None and not isinstance(val, str):
            fail(f"{label} must be text.", f"Pass {label}= as a string.")
    off = as_float(offset, "offset", minimum=0.0)
    height = as_float(height_mm, "height_mm", positive=True)
    rng = (float(xs[0]), float(xs[-1]))
    peak_list = as_pairs(peaks, "peaks", second=str, within=rng)
    band_list: list[tuple[float, float, str]] = []
    if isinstance(bands, (str, bytes)) or not isinstance(bands, Sequence):
        fail("bands must be a list of (x1, x2, label) triples.", "Pass bands=[(1600, 1700, 'amide I')].")
    for i, b in enumerate(bands):
        if isinstance(b, (str, bytes)) or not isinstance(b, Sequence) or len(b) != 3 or not isinstance(b[2], str):
            fail(f"bands[{i}] must be (x1, x2, label), got {b!r}.", "Pass bands=[(1600, 1700, 'amide I')].")
        b_lo, b_hi = sorted((as_float(b[0], f"bands[{i}]"), as_float(b[1], f"bands[{i}]")))
        if b_hi < rng[0] or b_lo > rng[1] or b_hi == b_lo:
            fail(f"bands[{i}] ({b_lo:g} to {b_hi:g}) is empty or outside the data.", "Pass a range inside x.")
        band_list.append((b_lo, b_hi, b[2]))
    unit = _UNITS.get(mod, "")
    x_lbl = xlabel or _DEFAULT_XLABELS.get(mod, "Energy / shift")
    reversed_x = mod in _REVERSED_MODALITIES

    # ---- facts ------------------------------------------------------------------------
    span = rng[1] - rng[0]
    step = span / (len(xs) - 1)
    win = max(0.015 * span, 2.0 * step)
    reach = max(0.10 * span, 6.0 * step)
    sign = -1.0 if minima else 1.0
    fy = sign * ys[focus]

    def _measure(y: np.ndarray, lo_x: float, hi_x: float) -> tuple[float, float | None] | None:
        sel = np.flatnonzero((xs >= lo_x) & (xs <= hi_x) & np.isfinite(y))
        if sel.size == 0:
            return None
        i = int(sel[np.argmax(y[sel])])
        lo_i = int(np.searchsorted(xs, xs[i] - reach))
        hi_i = min(int(np.searchsorted(xs, xs[i] + reach, side="right")) - 1, len(xs) - 1)
        base = float(np.nanmin(y[lo_i : hi_i + 1]))
        return _vertex(xs, y, i), _half_width(xs, y, i, base, lo_i, hi_i)

    fact_list: list[Fact] = []
    marked: list[tuple[float, str]] = []  # (measured x, drawn label) on the focus trace

    def _add(item: str, measured: tuple[float, float | None], method: str) -> None:
        pos, width = measured
        fact_list.append(Fact("peak_position", round(pos, 4), unit, item=item, method=method))
        if width is not None:
            fact_list.append(Fact("fwhm", round(width, 4), unit, item=item,
                                  method=f"full width at half {'depth below the local maximum' if minima else 'height above the local minimum'}"))  # fmt: skip

    for pos, lbl in peak_list:
        got = _measure(fy, pos - win, pos + win)
        if got is None:
            fail(f"the peak labelled {lbl!r} at {pos:g} has no data near it.", "Move it onto the spectrum.")
        _add(lbl, got, f"parabola-refined local {'minimum' if minima else 'maximum'} of {focus} within ±{win:.3g} {chem(unit, 'plain')} of {pos:g}")
        marked.append((got[0], f"{lbl} {_fmt_pos(got[0])}" if show_positions else lbl))
    for b_lo, b_hi, lbl in band_list:
        got = _measure(fy, b_lo, b_hi)
        if got is not None:
            _add(lbl, got, f"strongest maximum of {focus} between {b_lo:g} and {b_hi:g}")
    if not peak_list and not band_list:
        for name, y in ys.items():
            got = _measure(sign * y, rng[0], rng[1])
            if got is not None:
                _add(name, got, f"strongest {'minimum' if minima else 'maximum'} of the trace")

    # ---- drawing ------------------------------------------------------------------------
    def _draw(ax: Axes, m: MatterCtx) -> None:
        clean_axes(ax, m, grid_x=False, grid_y=False)
        shifted = {name: ys[name] + i * off for i, name in enumerate(names)}
        y_top = max(float(np.nanmax(v)) for v in shifted.values())
        y_bot = min(0.0, min(float(np.nanmin(v)) for v in shifted.values()))
        y_rng = max(y_top - y_bot, 1e-12)
        y_lo = y_bot - 0.04 * y_rng
        ax.set_xlim(*(rng[::-1] if reversed_x else rng))
        ax.set_ylim(y_lo, y_top + 0.12 * y_rng)
        ax.set_xlabel(m.chem(x_lbl), fontsize=m.label_pt)
        ax.set_ylabel(m.chem(ylabel), fontsize=m.label_pt)
        if off > 0:
            ax.set_yticks([])
        m.refit(ax)
        _w_mm, h_mm = m.axes_mm(ax)

        focus_col = m.accent(0)
        for name in names:
            is_focus = name == focus
            col = focus_col if is_focus else m.theme.muted
            ax.plot(xs, shifted[name], color=col, lw=m.lw(1.5 if is_focus else 1.0),
                    alpha=1.0 if is_focus else 0.8, zorder=4 if is_focus else 3)  # fmt: skip
            if is_focus and off == 0.0 and not minima:
                ax.fill_between(xs, y_bot, shifted[name], facecolor=col, edgecolor="none", alpha=0.10, zorder=2)

        # Peak labels above their peaks, clear of every trace; band names on one line above.
        tags = [_Tag(p, lbl, m.theme.ink) for p, lbl in marked]
        top = y_top + 0.12 * y_rng
        placed: list[Any] = []
        for _ in range(TAG_FIT_ROUNDS):
            placed, peak_reach = _place_tags(ax, m, xs, list(shifted.values()), tags, (y_lo, top), rng)
            line = m.annot_pt * PT_TO_MM * 1.3 * (top - y_lo) / max(h_mm, 1e-6)
            need = max(peak_reach, y_top) + (line if band_list else 0.0) + 0.02 * y_rng
            if need <= top:
                break
            top = need + 0.02 * y_rng
        for pl in placed:
            ax.text(pl.tag.pos, pl.y0, m.chem(pl.tag.text), ha="center", va="bottom",
                    rotation=90 if pl.vertical else 0, fontsize=m.annot_pt, fontweight="bold",
                    color=m.theme.ink, zorder=6)  # fmt: skip
        for b_lo, b_hi, lbl in band_list:
            ax.axvspan(b_lo, b_hi, facecolor=m.theme.grid, edgecolor="none", alpha=0.5, zorder=1)
            ax.text(0.5 * (b_lo + b_hi), top, m.chem(lbl), ha="center", va="top", fontsize=m.annot_pt,
                    color=m.theme.muted, zorder=5)  # fmt: skip
        ax.set_ylim(y_lo, top)
        if off > 0:
            # Stacked traces carry their names at the low-x end, just above each trace.
            x_txt = rng[0] + 0.01 * span
            for i, name in enumerate(names):
                base = float(np.nanmin(ys[name])) + i * off
                ax.text(x_txt, base + 0.02 * y_rng, m.chem(name), ha="right" if reversed_x else "left",
                        va="bottom", fontsize=m.annot_pt, zorder=6,
                        color=m.ctx.text_color(focus_col if name == focus else m.theme.muted))  # fmt: skip

    parts = []
    if reversed_x:
        parts.append(f"reversed axis ({mod.upper()} convention)")
    if len(names) > 1 and off == 0.0:
        others = [n for n in names if n != focus]
        parts.append(f"{focus} (highlighted), {', '.join(others)} (grey)")
    elif len(names) > 1:
        parts.append(f"traces offset by {off:g} for clarity")
    if band_list:
        parts.append("shaded: assigned regions")
    return matter_panel(
        "spectrum",
        _draw,
        title=title or (f"{mod.upper()} spectrum" if mod in _UNITS else "Spectrum"),
        label=ylabel,
        height_mm=height,
        describe=f"{mod.upper()} spectrum of {', '.join(names)} across {rng[0]:.4g} to {rng[1]:.4g} {chem(unit, 'plain')}".strip(),
        facts=fact_list,
        measure_note="; ".join(parts) or None,
        data={
            "x": xs,
            "series": ys,
            "modality": mod,
            "unit": unit,
            "highlight": focus,
            "reversed_x": reversed_x,
            "offset": off,
            "minima": bool(minima),
            "peaks": [(p, lbl, f[0]) for (p, lbl), f in zip(peak_list, marked, strict=True)],
            "bands": band_list,
            "xlabel": x_lbl,
            "ylabel": ylabel,
        },
    )


# --------------------------------------------------------------------------- #
# xps
# --------------------------------------------------------------------------- #

_J_PAIRS = {"p": (3, 1), "d": (5, 3), "f": (7, 5)}
_RATIO_TEXT = {"p": "2:1", "d": "3:2", "f": "4:3"}
#: A fitted doublet area ratio this far (relative) from 2j+1 draws an advisory.
_RATIO_TOL = 0.2
_ORBITAL = re.compile(r"(\d)\s*([pdf])\s*(\d)\s*/\s*2")


def _example_xps() -> dict[str, Any]:
    """Synthetic Ti 2p spectrum: Ti⁴⁺ and Ti³⁺ spin-orbit doublets (2p3/2 : 2p1/2 areas 2:1)
    on a Shirley-like step."""
    rng = np.random.default_rng(19)
    be = np.linspace(454.5, 468.0, 271)
    comps = {
        "Ti^{4+} 2p_{3/2}": _voigt(be, 458.6, 0.56, 86.0, 0.30),
        "Ti^{4+} 2p_{1/2}": _voigt(be, 464.3, 0.72, 33.4, 0.35),
        "Ti^{3+} 2p_{3/2}": _voigt(be, 457.0, 0.62, 21.0, 0.35),
        "Ti^{3+} 2p_{1/2}": _voigt(be, 462.7, 0.78, 8.3, 0.40),
    }
    total = sum(comps.values())
    cum = np.cumsum(total)
    bg = 4.5 + 11.5 * cum / cum[-1]
    raw = bg + total + rng.normal(0.0, 1.15, be.size)
    return {
        "binding_energy": np.round(be, 3).tolist(),
        "raw_counts": np.round(raw, 3).tolist(),
        "background": np.round(bg, 3).tolist(),
        "components": {k: np.round(v, 4).tolist() for k, v in comps.items()},
        "core_level": "Ti 2p",
        "calibration": "C 1s = 284.8 eV",
        "title": "A fifth of the surface titanium is Ti^{3+}",
    }


def _orbital(name: str) -> tuple[str, str, int] | None:
    """(state, orbital letter, 2j) from a component name such as ``Ti⁴⁺ 2p3/2``."""
    plain = chem(name, "plain")
    hit = _ORBITAL.search(plain)
    if not hit:
        return None
    state = (plain[: hit.start()] + plain[hit.end() :]).strip()
    shell = f"{hit.group(1)}{hit.group(2)}"
    return (f"{state} {shell}".strip(), hit.group(2), int(hit.group(3)))


@matter_kind("xps", positional=("binding_energy", "raw_counts", "background"), example=_example_xps)
def xps(
    binding_energy: Sequence[float],
    raw_counts: Sequence[float],
    background: Sequence[float],
    components: Mapping[str, Sequence[float]],
    *,
    core_level: str = "Ti 2p",
    calibration: str = "C 1s = 284.8 eV",
    background_type: str = "Shirley",
    doublet_splitting: tuple[float, float, str] | None = None,
    peak_labels: Sequence[tuple[float, str, int]] = (),
    title: str | None = None,
    height_mm: float = 64.0,
    doublets: Sequence[tuple[str, str]] | None = None,
) -> Any:
    """XPS core-level spectrum with its fitted components, envelope and background.

    ``components`` maps names to fitted peak curves (background-free, on the
    ``binding_energy`` grid). For each component the position, FWHM and share of the
    summed area are computed. Spin-orbit doublets are paired from names such as
    ``"Ti^{4+} 2p_{3/2}"`` / ``"Ti^{4+} 2p_{1/2}"`` (or given as ``doublets=[(major,
    minor), ...]``); a component holding both peaks of a doublet is split at the minimum
    between them. For each doublet the splitting and the area ratio are computed and
    compared with the 2j+1 ratio of the orbital (p 2:1, d 3:2, f 4:3).
    ``doublet_splitting=(BE1, BE2, label)`` is kept as a supplied value and checked
    against the computed splitting (±0.1 eV). ``calibration`` states the energy
    reference. ``peak_labels=[(BE, text, colour index)]`` replaces the automatic
    component labels.
    """
    be = as_1d(binding_energy, "binding_energy", min_len=3)
    raw = as_1d(raw_counts, "raw_counts", min_len=3, allow_nan=True)
    bg = as_1d(background, "background", min_len=3)
    if not isinstance(components, Mapping) or not components:
        fail("components must map names to fitted peak curves.", "Pass components={'Ti^{4+} 2p_{3/2}': curve, ...}.")
    comps: dict[str, np.ndarray] = {}
    for name, vals in components.items():
        if not isinstance(name, str) or not name.strip():
            fail(f"component names must be text, got {name!r}.", "Name each component.")
        comps[name] = as_1d(vals, f"components[{name!r}]", min_len=3)
    same_length(binding_energy=be, raw_counts=raw, background=bg, **{f"components[{k!r}]": v for k, v in comps.items()})
    order = _sorted_ascending(be, "binding_energy")
    if order is not None:
        be, raw, bg = be[order], raw[order], bg[order]
        comps = {k: v[order] for k, v in comps.items()}
    for label, val in (("core_level", core_level), ("calibration", calibration), ("background_type", background_type)):
        if not isinstance(val, str):
            fail(f"{label} must be text.", f"Pass {label}= as a string.")
    if not calibration.strip():
        fail("calibration is empty; an XPS binding-energy scale needs its reference.",
             "Pass calibration='C 1s = 284.8 eV' (or the reference you used).")  # fmt: skip
    if title is not None and not isinstance(title, str):
        fail("title must be text.", "Pass title= as a string.")
    height = as_float(height_mm, "height_mm", positive=True)
    rng = (float(be[0]), float(be[-1]))
    supplied_split = None
    if doublet_splitting is not None:
        if (isinstance(doublet_splitting, (str, bytes)) or not isinstance(doublet_splitting, Sequence)
                or len(doublet_splitting) != 3):  # fmt: skip
            fail("doublet_splitting must be (BE1, BE2, label).", "Pass doublet_splitting=(458.6, 464.3, 'Δ = 5.7 eV').")
        supplied_split = (as_float(doublet_splitting[0], "doublet_splitting"),
                          as_float(doublet_splitting[1], "doublet_splitting"), str(doublet_splitting[2]))  # fmt: skip
    labels: list[tuple[float, str, int]] = []
    for i, item in enumerate(peak_labels):
        if isinstance(item, (str, bytes)) or not isinstance(item, Sequence) or len(item) != 3:
            fail(f"peak_labels[{i}] must be (BE, text, colour index).", "Pass peak_labels=[(458.6, 'Ti^{4+}', 0)].")
        pos = as_float(item[0], f"peak_labels[{i}]")
        if not rng[0] <= pos <= rng[1]:
            fail(f"peak_labels[{i}] at {pos:g} eV is outside the data.", "Label a binding energy inside the scan.")
        labels.append((pos, str(item[1]), int(as_float(item[2], f"peak_labels[{i}] colour", minimum=0))))

    # ---- per-component measures --------------------------------------------------------
    areas = {k: float(abs(np.trapezoid(v, be))) for k, v in comps.items()}
    total_area = sum(areas.values())
    if total_area <= 0:
        fail("the components have no area.", "Pass fitted peak curves (background-free intensities).")
    n = len(be)
    info: dict[str, dict[str, Any]] = {}
    for k, v in comps.items():
        i = int(np.argmax(v))
        info[k] = {"position": _vertex(be, v, i), "height": float(v[i]),
                   "fwhm": _half_width(be, v, i, 0.0, 0, n - 1), "area": areas[k],
                   "fraction": 100.0 * areas[k] / total_area}  # fmt: skip

    # ---- doublets: explicit, by name, or both peaks inside one component -----------------
    core_l = re.search(r"\d\s*([pdf])", chem(core_level, "plain"))
    pairs: list[dict[str, Any]] = []
    used: set[str] = set()
    if doublets is not None:
        for i, pair in enumerate(doublets):
            if isinstance(pair, (str, bytes)) or not isinstance(pair, Sequence) or len(pair) != 2:
                fail(f"doublets[{i}] must be (major, minor) component names.", "Pass doublets=[('2p3/2', '2p1/2')].")
            a, b = pair
            for nm in (a, b):
                if nm not in comps:
                    fail(f"doublets[{i}] names {nm!r}, which is not a component.", f"Use names from: {', '.join(comps)}.")
            oa = _orbital(a)
            letter = oa[1] if oa else (core_l.group(1) if core_l else None)
            major, minor = (a, b) if areas[a] >= areas[b] else (b, a)
            state = oa[0] if oa else chem(major, "plain")
            pairs.append({"state": state, "orbital": letter, "major": major, "minor": minor})
            used.update((a, b))
    else:
        groups: dict[str, dict[int, str]] = {}
        letters: dict[str, str] = {}
        for k in comps:
            o = _orbital(k)
            if o is not None:
                groups.setdefault(o[0], {})[o[2]] = k
                letters[o[0]] = o[1]
        for state, js in groups.items():
            hi_j, lo_j = _J_PAIRS[letters[state]]
            if hi_j in js and lo_j in js:
                pairs.append({"state": state, "orbital": letters[state], "major": js[hi_j], "minor": js[lo_j]})
                used.update((js[hi_j], js[lo_j]))
    split_parts: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    for k, v in comps.items():
        if k in used:
            continue
        # One component holding a whole doublet: two maxima, each above 20% of the top.
        interior = np.flatnonzero((v[1:-1] >= v[:-2]) & (v[1:-1] > v[2:])) + 1
        tops = [int(i) for i in interior if v[i] >= 0.2 * v.max()]
        if len(tops) < 2:
            continue
        tops = sorted(sorted(tops, key=lambda i: -v[i])[:2])
        valley = tops[0] + int(np.argmin(v[tops[0] : tops[1] + 1]))
        lo_area = float(abs(np.trapezoid(v[: valley + 1], be[: valley + 1])))
        hi_area = float(abs(np.trapezoid(v[valley:], be[valley:])))
        # Lower binding energy carries the larger j (the major peak).
        major = {"position": float(be[tops[0]]), "area": lo_area}
        minor = {"position": float(be[tops[1]]), "area": hi_area}
        split_parts[k] = (major, minor)
        letter = core_l.group(1) if core_l else None
        pairs.append({"state": chem(k, "plain"), "orbital": letter, "major": k, "minor": k, "split": True})

    for p in pairs:
        if p.get("split"):
            mj, mn = split_parts[p["major"]]
        else:
            mj, mn = info[p["major"]], info[p["minor"]]
        p["splitting"] = abs(mn["position"] - mj["position"])
        p["ratio"] = mj["area"] / mn["area"] if mn["area"] > 0 else math.inf
        p["major_position"], p["minor_position"] = mj["position"], mn["position"]
        if p["orbital"] in _J_PAIRS:
            hj, lj = _J_PAIRS[p["orbital"]]
            p["expected_ratio"] = (hj + 1) / (lj + 1)
            p["expected_text"] = _RATIO_TEXT[p["orbital"]]
        else:
            p["expected_ratio"], p["expected_text"] = None, None

    # ---- facts ------------------------------------------------------------------------
    fact_list: list[Fact] = []
    for k, d in info.items():
        fact_list.append(Fact("peak_position", round(d["position"], 3), "eV", item=k, method="parabola-refined maximum of the fitted component"))
        if d["fwhm"] is not None:
            fact_list.append(Fact("fwhm", round(d["fwhm"], 3), "eV", item=k, method="full width at half maximum of the component"))
        fact_list.append(Fact("area_fraction", round(d["fraction"], 2), "%", item=k, method="share of the summed component areas"))
    issues: list[dict[str, Any]] = []
    split_facts: list[tuple[dict[str, Any], Fact]] = []
    for p in pairs:
        if not p.get("split"):
            frac = info[p["major"]]["fraction"] + info[p["minor"]]["fraction"]
            fact_list.append(Fact("area_fraction", round(frac, 2), "%", item=p["state"], method="both doublet components"))
        how = ("two maxima of one component, areas split at the minimum between them" if p.get("split")
               else f"BE({chem(p['minor'], 'plain')}) − BE({chem(p['major'], 'plain')})")  # fmt: skip
        sf = Fact("doublet_splitting", round(p["splitting"], 3), "eV", item=p["state"], method=how)
        fact_list.append(sf)
        split_facts.append((p, sf))
        expect = f"; expected {p['expected_text']} for a {p['orbital']} level (2j+1)" if p["expected_text"] else ""
        fact_list.append(Fact("doublet_area_ratio", round(p["ratio"], 3), item=p["state"],
                              method=f"major/minor component area{expect}"))  # fmt: skip
    for p in pairs:
        expected = p["expected_ratio"]
        if expected and not p.get("split") and abs(p["ratio"] / expected - 1.0) > _RATIO_TOL:
            issues.append({
                "rule": "matter_xps_doublet_ratio",
                "severity": "warning",
                "blocks_ship": False,
                "message": (f"The {p['state']} doublet area ratio is {p['ratio']:.2f}; spin-orbit degeneracy "
                            f"(2j+1) fixes it at {p['expected_text']} for a {p['orbital']} level."),
                "fix_hint": "Constrain the doublet components' area ratio (and splitting) in the fit, "
                            "or check the component assignment.",
            })  # fmt: skip
    if supplied_split is not None:
        value = abs(supplied_split[1] - supplied_split[0])
        twin = None
        for p, sf in split_facts:
            ends = sorted((p["major_position"], p["minor_position"]))
            if abs(ends[0] - min(supplied_split[:2])) <= 0.6 and abs(ends[1] - max(supplied_split[:2])) <= 0.6:
                twin = sf
                break
        if twin is None:
            fact_list.append(Fact("doublet_splitting", round(value, 3), "eV", method="supplied by the caller",
                                  provenance="supplied"))  # fmt: skip
        else:
            supplied, issue = check_supplied(twin, round(value, 3), rel_tol=0.0, abs_tol=0.1)
            fact_list.append(supplied)
            if issue is not None:
                issues.append(issue)
    fact_list.append(Fact("calibration", chem(calibration, "plain"), method="binding-energy scale reference", provenance="supplied"))
    envelope = bg + sum(comps.values())
    peak_max = max(float(np.nanmax(raw)), float(np.nanmax(envelope)), 1e-12)
    resid = raw - envelope
    resid_rms = float(np.sqrt(np.nanmean(resid**2)))

    # ---- drawing ------------------------------------------------------------------------
    raw_n, bg_n, env_n = raw / peak_max, bg / peak_max, envelope / peak_max
    comp_n = {k: v / peak_max for k, v in comps.items()}
    state_of = {}
    for p in pairs:
        state_of[p["major"]] = state_of[p["minor"]] = p["state"]
    states = list(dict.fromkeys(state_of.get(k, k) for k in comps))

    def _draw(ax: Axes, m: MatterCtx) -> None:
        clean_axes(ax, m, grid_x=False, grid_y=False)
        cols = list(m.theme.series_colors)
        colour = {k: cols[states.index(state_of.get(k, k)) % len(cols)] for k in comps}
        ax.set_xlim(rng[1], rng[0])
        ax.set_ylim(-0.04, 1.2)
        ax.set_yticks([])
        ax.set_xlabel("Binding energy (eV)", fontsize=m.label_pt)
        ax.set_ylabel("Intensity (a.u.)", fontsize=m.label_pt)
        m.refit(ax)
        w_mm, h_mm = m.axes_mm(ax)
        for k, v in comp_n.items():
            ax.fill_between(be, bg_n, bg_n + v, facecolor=colour[k], edgecolor="none", alpha=0.22, zorder=2)
            ax.plot(be, bg_n + v, color=colour[k], lw=m.lw(1.0), zorder=3)
        ax.plot(be, bg_n, color=m.theme.muted, lw=m.lw(0.9), ls="--", zorder=3)
        bins = max(1, math.ceil(n / max(w_mm / 0.8, 10)))
        idx = np.arange(0, n, bins)
        ax.scatter(be[idx], raw_n[idx], s=m.area(9.0), facecolor="none", edgecolor=m.theme.ink,
                   linewidths=m.lw(0.55), alpha=0.75, zorder=4)  # fmt: skip
        ax.plot(be, env_n, color=m.theme.ink, lw=m.lw(1.25), zorder=5)

        if labels:
            tags = [_Tag(pos, text, cols[ci % len(cols)]) for pos, text, ci in labels]
        else:
            tags = [_Tag(info[k]["position"], k, colour[k]) for k in comps if k not in split_parts]
            for k, (mj, _mn) in split_parts.items():
                tags.append(_Tag(mj["position"], k, colour[k]))
        top = 1.2
        y_per_mm = (top + 0.04) / max(h_mm, 1e-6)
        line = m.annot_pt * PT_TO_MM * 1.3
        show_split = m.width_em >= 24 and bool(pairs)
        placed: list[Any] = []
        for _ in range(TAG_FIT_ROUNDS):
            y_per_mm = (top + 0.04) / max(h_mm, 1e-6)
            placed, reach = _place_tags(ax, m, be, [env_n, raw_n], tags, (-0.04, top), rng)
            need = max(reach, 1.0) + (2.2 * line * y_per_mm if show_split else 0.02)
            if need <= top:
                break
            top = need + 0.02
        for pl in placed:
            ax.text(pl.tag.pos, pl.y0, m.chem(pl.tag.text), ha="center", va="bottom",
                    rotation=90 if pl.vertical else 0, fontsize=m.annot_pt, fontweight="bold",
                    color=m.ctx.text_color(pl.tag.colour), zorder=7)  # fmt: skip
        if show_split:
            # The largest doublet's splitting, as a bracket over both peaks.
            p = max(pairs, key=lambda q: info[q["major"]]["area"] + (0 if q.get("split") else info[q["minor"]]["area"]))
            y_br = max(reach, 1.0) + 0.6 * line * y_per_mm
            e1, e2 = p["major_position"], p["minor_position"]
            ax.annotate("", xy=(e1, y_br), xytext=(e2, y_br), zorder=6,
                        arrowprops={"arrowstyle": "<->", "color": m.theme.ink, "lw": m.lw(0.8),
                                    "shrinkA": 0, "shrinkB": 0, "mutation_scale": m.ms(7.0)})  # fmt: skip
            text = f"ΔE = {p['splitting']:.2f} eV"
            ax.text(0.5 * (e1 + e2), y_br + 0.25 * line * y_per_mm, text, ha="center", va="bottom",
                    fontsize=m.annot_pt, color=m.theme.ink, zorder=7)  # fmt: skip
        ax.set_ylim(-0.04, top)

    shares = ", ".join(
        f"{p['state']} {info[p['major']]['fraction'] + info[p['minor']]['fraction']:.0f}%"
        for p in pairs if not p.get("split")
    ) or ", ".join(f"{chem(k, 'plain')} {d['fraction']:.0f}%" for k, d in info.items())  # fmt: skip
    note = (f"calibrated to {calibration}; measured (circles), envelope (line), "
            f"{background_type} background (dashed); area: {shares}")  # fmt: skip
    return matter_panel(
        "xps",
        _draw,
        title=title or f"{core_level} XPS",
        label="Intensity (a.u.)",
        height_mm=height,
        describe=f"{core_level} XPS with {len(comps)} fitted components ({background_type} background; {calibration})",
        facts=fact_list,
        measure_note=note,
        issues=issues,
        data={
            "binding_energy": be,
            "raw_counts": raw,
            "background": bg,
            "components": comps,
            "envelope": envelope,
            "residual": resid,
            "residual_rms": resid_rms,
            "core_level": core_level,
            "calibration": calibration,
            "background_type": background_type,
            "reversed_x": True,
            "component_measures": info,
            "doublets": [{k: v for k, v in p.items() if k != "split"} | {"split": bool(p.get("split"))} for p in pairs],
        },
    )
