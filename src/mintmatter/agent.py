"""The agent surface (C12): inspect a file, build a checked figure in one call, edit it.

Everything here works from JSON and file paths and returns plain, JSON-serialisable dicts:

* :func:`inspect` says what a data file holds and the numbers worth citing, computed from the
  file, with the suggested panel kind and a ready-to-run call. It never renders.
* :func:`auto` builds the panel for a file's dataset type (structure -> ``crystal``, pattern ->
  ``xrd``, ...).
* :func:`figure` builds a figure from panel specs, panels and/or files and returns the agent
  payload: ``ship``, ``issues`` (each with a ``fix_hint``), ``advisories``, structured
  ``facts`` per panel, ``alt_text``, a drafted ``caption``, the full ``spec``, written
  ``paths`` and ``size_mm``.
* :func:`edit` re-renders a saved figure (spec dict, ``.json`` or a PNG carrying its spec) with
  figure-level changes and per-panel argument patches, without resending data.

Errors are :class:`mintfig.ExplainError` with a ``fix_hint``.
"""

from __future__ import annotations

import copy
import inspect as _pyinspect
import json
import math
import os
import shlex
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from mintfig._explain.core import ExplainError, Panel

from ._core import Fact, is_dataset_like, kind_arguments, matter_kinds, rebuild
from ._text import chem

__all__ = ["SPEC_FORMAT", "MatterResult", "auto", "edit", "figure", "inspect"]

#: ``spec["format"]`` of a figure spec written by :func:`figure` / :func:`edit`.
SPEC_FORMAT = "mintmatter.figure/1"
#: PNG text chunk holding that spec, beside mintfig's own ``mintfig:spec`` (mintfig reads
#: only ``mintfig:*`` chunks, hence the prefix).
PNG_SPEC_KEY = "mintfig:mintmatter_spec"

_DEFAULT_COLUMNS = "double"
_MODES = ("explain", "manuscript")
_PEAKS_SHOWN = 8


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #


def _err(message: str, fix_hint: str, rule: str = "matter_agent") -> ExplainError:
    return ExplainError(message, fix_hint=fix_hint, rule=rule)


def _existing_file(path: Any, what: str = "path") -> Path:
    if not isinstance(path, (str, os.PathLike)) or not str(path).strip():
        raise _err(f"{what} must be a file path, got {type(path).__name__}.", "Pass the path of a data file as a string.")
    p = Path(path).expanduser()
    if not p.is_file():
        raise _err(
            f"{p}: no such file.",
            f"Check the path (relative paths start from the current directory, {Path.cwd()}).",
            rule="matter_file_missing",
        )
    return p


def _r(value: float, digits: int = 4) -> float:
    """``value`` rounded to ``digits`` significant figures (plain float, JSON-safe)."""
    v = float(value)
    if not math.isfinite(v) or v == 0:
        return 0.0 if v == 0 else v
    return float(f"{v:.{digits}g}")


def _fact(quantity: str, value: Any, unit: str = "", *, text: str | None = None, method: str = "",
          item: str | None = None, provenance: str = "computed") -> dict[str, Any]:
    return Fact(quantity, value, unit, item=item, method=method, provenance=provenance, text=text).to_dict()  # type: ignore[arg-type]


def _short(kind: str) -> str:
    return kind.split(".", 1)[1] if kind.startswith("matter.") else kind


def _full(kind: str) -> str:
    return kind if "." in kind else f"matter.{kind}"


def _peaks(x: np.ndarray, y: np.ndarray, *, minima: bool = False, n: int = _PEAKS_SHOWN) -> list[dict[str, float]]:
    """The ``n`` most prominent peaks (or dips with ``minima``): position, height, prominence %.

    Topographic prominence; candidates below 5 % of the data's span are dropped.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order]
    s = -y if minima else y
    if len(s) < 5 or float(np.ptp(s)) <= 0:
        return []
    left = np.r_[-np.inf, s[:-1]]
    right = np.r_[s[1:], -np.inf]
    cand = np.nonzero((s > left) & (s >= right))[0]
    found: list[tuple[float, int]] = []
    for i in cand:
        hl = np.nonzero(s[:i] > s[i])[0]
        lo = int(hl[-1]) + 1 if len(hl) else 0
        hr = np.nonzero(s[i + 1 :] > s[i])[0]
        hi = i + 1 + int(hr[0]) if len(hr) else len(s)
        prom = float(s[i] - max(s[lo : i + 1].min(), s[i:hi].min()))
        if prom >= 0.05 * float(np.ptp(s)):
            found.append((prom, int(i)))
    found.sort(reverse=True)
    top = found[:n]
    if not top:
        return []
    best = top[0][0]
    return [
        {"x": _r(x[i], 6), "y": _r(y[i]), "relative_pct": round(100.0 * p / best, 1)}
        for p, i in sorted(top, key=lambda t: -t[0])
    ]


# --------------------------------------------------------------------------- #
# inspect
# --------------------------------------------------------------------------- #


def _structure_info(st: Any) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    from ._geometry import find_polyhedra, reduced_formula

    n = len(st.symbols)
    occ = np.asarray(st.occupancy, float) if st.occupancy is not None else np.ones(n)
    counts: dict[str, float] = {}
    for sym, o in zip(st.symbols, occ):
        counts[sym] = counts.get(sym, 0.0) + float(o)
    species = {k: (int(v) if float(v).is_integer() else round(v, 3)) for k, v in counts.items()}
    facts: list[dict[str, Any]] = []
    data: dict[str, Any] = {"periodic": bool(st.periodic), "n_atoms": n, "species": species,
                            "formula": st.formula}
    sg = st.spacegroup
    if st.periodic:
        formula = reduced_formula(st)
        data["reduced_formula"] = formula
        facts.append(_fact("formula", formula, text=f"Formula {formula} (reduced, from the sites in one cell)"))
        if sg is not None and (sg.symbol or sg.number):
            data["spacegroup"] = {"symbol": sg.symbol, "number": sg.number}
            facts.append(_fact("space_group", str(sg), provenance="supplied",
                               text=f"Space group {sg} (as stated in the file, not re-derived)"))
        cell = np.asarray(st.cell, float)
        a, b, c = (float(np.linalg.norm(v)) for v in cell)

        def ang(u: np.ndarray, v: np.ndarray) -> float:
            return math.degrees(math.acos(max(-1.0, min(1.0, float(u @ v) / (np.linalg.norm(u) * np.linalg.norm(v))))))

        alpha, beta, gamma = ang(cell[1], cell[2]), ang(cell[0], cell[2]), ang(cell[0], cell[1])
        vol = abs(float(np.linalg.det(cell)))
        data["cell"] = {"a": _r(a, 5), "b": _r(b, 5), "c": _r(c, 5), "alpha": _r(alpha, 5),
                        "beta": _r(beta, 5), "gamma": _r(gamma, 5), "volume": _r(vol, 5)}
        facts.append(_fact("cell", f"a = {a:.4g} Å, b = {b:.4g} Å, c = {c:.4g} Å; "
                           f"α = {alpha:.4g}°, β = {beta:.4g}°, γ = {gamma:.4g}°",
                           text=f"Cell a = {a:.4g} Å, b = {b:.4g} Å, c = {c:.4g} Å, "
                           f"α = {alpha:.4g}°, β = {beta:.4g}°, γ = {gamma:.4g}° (from the cell vectors)"))
        facts.append(_fact("cell_volume", _r(vol), "Å^3", method="|det(cell)|"))
        facts.append(_fact("atoms_per_cell", n, text=f"{n} atoms per cell"))
        counts_int = [round(v) for v in counts.values()]
        if all(abs(v - round(v)) < 1e-6 for v in counts.values()) and min(counts_int) > 0:
            z = math.gcd(*counts_int)
            data["formula_units_per_cell"] = z
            facts.append(_fact("formula_units", z, text=f"Z = {z} formula units per cell"))
        density = _density(st.symbols, occ, vol)
        if density is not None:
            data["density_g_cm3"] = _r(density)
            facts.append(_fact("density", _r(density), "g/cm^3",
                               text=f"Density {density:.4g} g/cm³ (cell contents and volume, standard atomic weights)"))
        try:
            polys = find_polyhedra(st)
        except ExplainError:
            polys = ()
        groups: dict[tuple[str, str, int], list[Any]] = {}
        for p in polys:
            groups.setdefault((st.symbols[p.center], p.shape, p.coordination), []).append(p)
        poly_rows = []
        for (center, shape, cn), ps in groups.items():
            ligs = sorted({st.symbols[j] for p in ps for j in p.ligands})
            mean_d = float(np.mean(np.concatenate([np.asarray(p.distances, float) for p in ps])))
            name = f"{center}{''.join(ligs)}{cn}" if len(ligs) == 1 else f"{center}({','.join(ligs)}){cn}"
            poly_rows.append({"center": center, "ligands": ligs, "coordination": cn, "shape": shape,
                              "count_per_cell": len(ps), "mean_distance": _r(mean_d)})
            facts.append(_fact("polyhedron", name, text=f"{chem(name, 'plain')} {shape}: {center} coordination {cn}, "
                               f"mean {center}–{'/'.join(ligs)} distance {mean_d:.4g} Å ({len(ps)} per cell)"))
        data["polyhedra"] = poly_rows
        summary = f"{formula}" + (f", {sg}" if sg is not None and str(sg) else "") + \
            f"; a = {a:.4g}, b = {b:.4g}, c = {c:.4g} Å; V = {vol:.4g} Å³; {n} atoms per cell"
    else:
        formula = st.formula
        facts.append(_fact("formula", formula, text=f"Formula {formula}"))
        facts.append(_fact("atom_count", n, text=f"{n} atoms"))
        mass = _mass(st.symbols)
        if mass is not None:
            data["molar_mass_g_mol"] = _r(mass, 6)
            facts.append(_fact("molar_mass", _r(mass, 6), "g/mol", text=f"Molar mass {mass:.6g} g/mol (standard atomic weights)"))
        extent = np.ptp(np.asarray(st.cart, float), axis=0)
        data["extent"] = [_r(v) for v in extent]
        facts.append(_fact("extent", f"{extent[0]:.3g} × {extent[1]:.3g} × {extent[2]:.3g} Å",
                           text=f"Extent {extent[0]:.3g} × {extent[1]:.3g} × {extent[2]:.3g} Å (coordinate span)"))
        summary = f"{formula} molecule, {n} atoms"
    facts.insert(1, _fact("species", ", ".join(species),
                 text=f"{len(species)} species: " + ", ".join(f"{k} {v}" for k, v in species.items())))
    return summary, facts, data


def _mass(symbols: Sequence[str]) -> float | None:
    from .structures import _molar_mass

    return _molar_mass(list(symbols))


def _density(symbols: Sequence[str], occ: np.ndarray, volume: float) -> float | None:
    if volume <= 0 or not np.allclose(occ, 1.0):
        return None
    mass = _mass(symbols)
    return None if mass is None else mass / (0.602214076 * volume)


_X_UNITS = {"two_theta": "°", "q": "Å^-1", "d": "Å"}
_X_NAMES = {"two_theta": "2θ", "q": "Q", "d": "d"}


def _pattern_info(p: Any) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    x, y = np.asarray(p.x, float), np.asarray(p.y, float)
    unit = _X_UNITS.get(p.x_kind, "")
    name = _X_NAMES.get(p.x_kind, p.x_kind)
    lo, hi = float(np.nanmin(x)), float(np.nanmax(x))
    step = float(np.median(np.abs(np.diff(x)))) if len(x) > 1 else 0.0
    peaks = _peaks(x, y)
    for pk in peaks:
        if p.x_kind == "two_theta" and p.wavelength:
            pk["d"] = _r(p.wavelength / (2 * math.sin(math.radians(pk["x"] / 2))), 5)
        elif p.x_kind == "q" and pk["x"] > 0:
            pk["d"] = _r(2 * math.pi / pk["x"], 5)
    data = {"x_kind": p.x_kind, "x_unit": chem(unit, "unicode"), "x_range": [_r(lo, 6), _r(hi, 6)],
            "points": len(x), "step": _r(step), "wavelength": p.wavelength,
            "has_sigma": p.sigma is not None, "has_calculated": p.calculated is not None,
            "has_background": p.background is not None,
            "reflections": 0 if p.reflections is None else len(p.reflections), "peaks": peaks}
    uu = chem(unit, "plain")
    sep = "" if uu == "°" else " "
    facts = [
        _fact("x_range", f"{lo:.4g}–{hi:.4g}{sep}{uu}", text=f"{name} range {lo:.4g}–{hi:.4g}{sep}{uu}, {len(x)} points (step {step:.3g}{sep}{uu})"),
        _fact("wavelength", p.wavelength, "Å", provenance="supplied", text=f"Wavelength {p.wavelength:.5g} Å (stated in the file)")
        if p.wavelength else _fact("wavelength", "unknown", text="Wavelength not stated in the file"),
    ]
    for k, pk in enumerate(peaks[:5], 1):
        d = f", d = {pk['d']:.4g} Å" if "d" in pk else ""
        facts.append(_fact("peak", pk["x"], unit, item=str(k),
                           text=f"Peak {k} at {name} = {pk['x']:.4g}{sep}{uu}{d} ({pk['relative_pct']:.0f}% of the strongest, by prominence)"))
    if p.calculated is not None:
        facts.append(_fact("calculated", "present", text="Includes a calculated (fitted) profile"))
    summary = f"{name} {lo:.4g}–{hi:.4g}{sep}{uu}, {len(x)} points" + (
        f", λ = {p.wavelength:.5g} Å" if p.wavelength else ", wavelength unknown") + (
        f"; strongest peak at {peaks[0]['x']:.4g}{sep}{uu}" if peaks else "")
    return summary, facts, data


def _spectrum_info(s: Any) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    x, y = np.asarray(s.x, float), np.asarray(s.y, float)
    lo, hi = float(np.nanmin(x)), float(np.nanmax(x))
    minima = "transmit" in str(s.y_unit).lower()
    peaks = _peaks(x, y, minima=minima)
    unit = chem(str(s.x_unit or ""), "plain")
    kind = s.x_kind.replace("_", " ")
    title = (s.source or {}).get("title")
    data = {"x_kind": s.x_kind, "x_unit": chem(str(s.x_unit or ""), "unicode"), "y_unit": s.y_unit,
            "x_range": [_r(lo, 6), _r(hi, 6)], "points": len(x), "title": title,
            "bands_are": "minima" if minima else "maxima", "peaks": peaks}
    facts = [_fact("x_range", f"{lo:.5g}–{hi:.5g} {unit}".strip(), text=f"{kind.capitalize()} range {lo:.5g}–{hi:.5g} {unit}, {len(x)} points".replace("  ", " "))]
    word = "Band (minimum)" if minima else "Peak"
    for k, pk in enumerate(peaks[:5], 1):
        facts.append(_fact("peak", pk["x"], str(s.x_unit or ""), item=str(k),
                           text=f"{word} {k} at {pk['x']:.5g} {unit} ({pk['relative_pct']:.0f}% of the strongest, by prominence)".replace("  ", " ")))
    summary = f"{kind} spectrum {lo:.5g}–{hi:.5g} {unit}, {len(x)} points" + (
        f"; strongest {'band' if minima else 'peak'} at {peaks[0]['x']:.5g} {unit}" if peaks else "")
    return summary, facts, data


def _echem_info(e: Any) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    v = np.asarray(e.potential, float)
    n = len(v)
    data: dict[str, Any] = {"mode": e.mode, "points": n, "reference": e.reference,
                            "potential_range_V": [_r(np.nanmin(v)), _r(np.nanmax(v))]}
    facts = [_fact("mode", e.mode, text=f"Technique: {e.mode} ({n} points)"),
             _fact("potential_window", f"{np.nanmin(v):.4g} to {np.nanmax(v):.4g} V",
                   text=f"Potential {np.nanmin(v):.4g} to {np.nanmax(v):.4g} V" + (f" vs. {e.reference}" if e.reference else " (reference not stated)"))]
    if e.current is not None:
        i = np.asarray(e.current, float)
        data["current_range_mA"] = [_r(np.nanmin(i)), _r(np.nanmax(i))]
        facts.append(_fact("current_range", f"{np.nanmin(i):.4g} to {np.nanmax(i):.4g} mA",
                           text=f"Current {np.nanmin(i):.4g} to {np.nanmax(i):.4g} mA"))
    if e.cycle is not None:
        cycles = sorted(int(c) for c in np.unique(e.cycle))
        data["cycles"] = cycles if len(cycles) <= 50 else [*cycles[:25], "...", *cycles[-5:]]
        data["n_cycles"] = len(cycles)
        facts.append(_fact("cycles", len(cycles), text=f"{len(cycles)} cycle(s) ({cycles[0]}–{cycles[-1]})"))
    if e.time is not None:
        t = np.asarray(e.time, float)
        span = float(np.nanmax(t) - np.nanmin(t))
        data["duration_s"] = _r(span)
        facts.append(_fact("duration", _r(span / 3600.0 if span > 7200 else span), "h" if span > 7200 else "s",
                           method="time column span"))
        if e.mode in ("cv", "lsv") and n > 3:
            dv, dt = np.diff(v), np.diff(t)
            ok = (dt > 0) & (np.abs(dv) > 0)
            if ok.sum() > 3:
                rate = float(np.median(np.abs(dv[ok] / dt[ok]))) * 1000.0
                data["scan_rate_mV_s"] = _r(rate, 3)
                facts.append(_fact("scan_rate", _r(rate, 3), "mV/s", method="median |dE/dt| of the time series"))
    if e.capacity is not None:
        cap = np.asarray(e.capacity, float)
        data["capacity_max_mAh"] = _r(np.nanmax(np.abs(cap)))
        facts.append(_fact("capacity_max", _r(np.nanmax(np.abs(cap))), "mAh", method="largest |capacity| in the file"))
    summary = f"{e.mode} data, {n} points, {np.nanmin(v):.4g} to {np.nanmax(v):.4g} V" + (
        f", {data['n_cycles']} cycle(s)" if "n_cycles" in data else "")
    return summary, facts, data


def _impedance_info(z: Any) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    f = np.asarray(z.frequency, float)
    zr, zi = np.asarray(z.z_real, float), np.asarray(z.z_imag, float)
    fmin, fmax = float(np.nanmin(f)), float(np.nanmax(f))
    decades = math.log10(fmax / fmin) if fmin > 0 else float("nan")
    hf = int(np.nanargmax(f))
    apex = int(np.nanargmax(-zi))
    data = {"points": len(f), "frequency_range_Hz": [_r(fmin), _r(fmax)], "decades": _r(decades, 3),
            "z_real_range_ohm": [_r(np.nanmin(zr)), _r(np.nanmax(zr))],
            "z_real_at_highest_f_ohm": _r(zr[hf]), "max_minus_z_imag_ohm": _r(-zi[apex]),
            "frequency_at_max_minus_z_imag_Hz": _r(f[apex])}
    facts = [
        _fact("frequency_range", f"{fmin:.3g}–{fmax:.3g} Hz", text=f"Frequency {fmin:.3g}–{fmax:.3g} Hz ({decades:.2g} decades, {len(f)} points)"),
        _fact("z_real_high_f", _r(zr[hf]), "Ω", text=f"Re(Z) at the highest frequency: {zr[hf]:.4g} Ω (high-frequency intercept estimate)"),
        _fact("z_imag_apex", _r(-zi[apex]), "Ω", text=f"Largest −Im(Z): {-zi[apex]:.4g} Ω at {f[apex]:.3g} Hz"),
        _fact("z_real_range", f"{np.nanmin(zr):.4g}–{np.nanmax(zr):.4g} Ω", text=f"Re(Z) {np.nanmin(zr):.4g}–{np.nanmax(zr):.4g} Ω"),
    ]
    summary = f"Impedance, {len(f)} points, {fmin:.3g}–{fmax:.3g} Hz; Re(Z) {np.nanmin(zr):.4g}–{np.nanmax(zr):.4g} Ω"
    return summary, facts, data


def _image_info(im: Any) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    arr = np.asarray(im.data)
    h, w = int(arr.shape[0]), int(arr.shape[1])
    data: dict[str, Any] = {"shape": list(arr.shape), "dtype": str(arr.dtype), "nm_per_px": im.nm_per_px,
                            "calibrated": im.nm_per_px is not None,
                            "intensity_range": [_r(np.nanmin(arr)), _r(np.nanmax(arr))],
                            "meta_keys": sorted(str(k) for k in (im.meta or {}))[:20]}
    facts = [_fact("pixels", f"{w} × {h}", text=f"{w} × {h} px" + (f", {arr.shape[2]} channels" if arr.ndim == 3 else ""))]
    if im.nm_per_px is not None:
        fw, fh = w * im.nm_per_px, h * im.nm_per_px
        data["field_of_view_nm"] = [_r(fw), _r(fh)]
        facts.append(_fact("pixel_size", _r(im.nm_per_px), "nm", provenance="supplied",
                           text=f"Pixel size {im.nm_per_px:.4g} nm (calibration stated in the file)"))
        facts.append(_fact("field_of_view", f"{fw:.4g} × {fh:.4g} nm", text=f"Field of view {fw:.4g} × {fh:.4g} nm"))
        summary = f"{w} × {h} px image, {im.nm_per_px:.4g} nm/px, field of view {fw:.4g} × {fh:.4g} nm"
    else:
        facts.append(_fact("pixel_size", "unknown", text="No calibration in the file: pixel size unknown"))
        summary = f"{w} × {h} px image, uncalibrated"
    return summary, facts, data


def _astro_image_info(im: Any) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    arr = np.asarray(im.data, dtype=float)
    h, w = int(arr.shape[0]), int(arr.shape[1])
    data: dict[str, Any] = {
        "shape": list(arr.shape),
        "dtype": str(np.asarray(im.data).dtype),
        "pixel_scale_arcsec": im.pixel_scale_arcsec,
        "unit": im.unit,
        "beam_arcsec": list(im.beam_arcsec) if im.beam_arcsec else None,
        "object_name": im.object_name,
        "intensity_range": [_r(np.nanmin(arr)), _r(np.nanmax(arr))],
        "header_keys": sorted(str(k) for k in (im.header or {}))[:20],
    }
    facts = [_fact("pixels", f"{w} × {h}", text=f"{w} × {h} px FITS image")]
    if im.pixel_scale_arcsec is not None:
        fw, fh = w * im.pixel_scale_arcsec, h * im.pixel_scale_arcsec
        data["fov_arcsec"] = [_r(fw), _r(fh)]
        facts.append(_fact("pixel_scale", _r(im.pixel_scale_arcsec), "arcsec", provenance="supplied",
                           text=f"Pixel scale {im.pixel_scale_arcsec:.4g}\" (from FITS WCS)"))
        facts.append(_fact("fov_arcsec", f"{fw:.4g} × {fh:.4g}\"", text=f"Field of view {fw:.4g} × {fh:.4g}\""))
        summary = f"{w} × {h} px FITS image ({im.object_name or 'unnamed'}), {im.pixel_scale_arcsec:.4g}\"/px"
    else:
        facts.append(_fact("pixel_scale", "unknown", text="No WCS pixel scale in FITS header"))
        summary = f"{w} × {h} px FITS image ({im.object_name or 'unnamed'}), uncalibrated WCS"
    return summary, facts, data


_INFO = {"Structure": _structure_info, "Pattern": _pattern_info, "Spectrum": _spectrum_info,
         "Echem": _echem_info, "Impedance": _impedance_info, "Image": _image_info,
         "AstroImage": _astro_image_info}


def _suggest(ds: Any) -> tuple[list[str], str]:
    """Candidate kinds for a dataset, best first, and why."""
    name = type(ds).__name__
    if name == "Structure":
        return (["matter.crystal"], "periodic structure") if ds.periodic else (["matter.molecule3d"], "molecule (no cell)")
    if name == "Pattern":
        if ds.x_kind == "two_theta" or ds.wavelength:
            return ["matter.xrd"], "powder diffraction pattern"
        return ["matter.spectrum"], f"pattern in {ds.x_kind} with no wavelength (xrd needs 2θ), shown as a 1-D profile"
    if name == "Spectrum":
        return ["matter.spectrum"], f"{ds.x_kind.replace('_', ' ')} spectrum"
    if name == "Echem":
        by_mode = {"cv": ["matter.cv"], "lsv": ["matter.lsv"], "gcd": ["matter.gcd"], "cp": ["matter.gcd"]}
        return by_mode.get(ds.mode, []), f"{ds.mode} electrochemistry"
    if name == "Impedance":
        return ["matter.nyquist"], "impedance spectrum"
    if name == "Image":
        return ["matter.micrograph"], "micrograph"
    if name == "AstroImage":
        return ["matter.cutout"], "astronomical FITS image"
    return [], name


def inspect(path: str | os.PathLike[str]) -> dict[str, Any]:
    """What a data file holds and the numbers an agent can cite, computed from the file.

    Returns ``{path, format, dataset, summary, facts, data, suggested_kind, reason, call,
    notes}``. ``facts`` are structured :class:`Fact` dicts (each with a ``sentence``);
    ``data`` holds the same numbers for programs (cell, peaks, cycles, ...). ``call`` has a
    ready-to-run ``python`` line, a ``cli`` line and a ``panel`` spec for :func:`figure` /
    the ``matter_figure`` tool. Nothing is rendered.
    """
    from .io import detect_kind, read

    p = _existing_file(path)
    ds = read(p)
    dtype = type(ds).__name__
    summary, facts, data = _INFO[dtype](ds)
    kinds, why = _suggest(ds)
    registered = matter_kinds()
    kind = next((k for k in kinds if k in registered), None)
    notes: list[str] = []
    if dtype == "Image" and ds.nm_per_px is None:
        notes.append("The image states no pixel size; pass nm_per_px= (a micrograph needs a calibrated scale bar).")
    if dtype == "AstroImage" and ds.pixel_scale_arcsec is None:
        notes.append("The FITS header states no WCS pixel scale; pass pixel_scale_arcsec= for an angular scale bar.")
    if dtype == "Pattern" and ds.x_kind == "two_theta" and not ds.wavelength:
        notes.append("No wavelength in the file: d-spacings cannot be computed; pass radiation= (e.g. 'Cu Kα') when plotting.")
    if dtype == "Echem" and ds.mode in ("gcd", "cp", "lsv", "cv") and not ds.reference:
        example = "'vs. RHE' or 'vs. Ag/AgCl (3 M KCl)'" if ds.mode == "cv" else "'Li/Li+' or 'cell'"
        notes.append(f"The file does not state the potential scale; pass reference_electrode= (e.g. {example}) "
                     "with the panel, or the builder refuses to guess.")
    if dtype == "Echem" and kind is None:
        notes.append(f"No registered panel plots {ds.mode} data yet; run `mintmatter kinds` for what exists.")
    abspath = str(p.resolve())
    call: dict[str, Any] | None = None
    if kind is not None:
        call = {
            "python": f"mm.figure(files=[{abspath!r}], journal='nature', columns='single', takeaway=...)",
            "cli": f"mintmatter plot {shlex.quote(abspath)} --journal nature --columns single --out figure.png",
            "panel": {"kind": kind, "file": abspath},
        }
    return {
        "path": abspath,
        "format": detect_kind(p),
        "dataset": dtype.lower(),
        "summary": summary,
        "facts": facts,
        "data": data,
        "suggested_kind": kind,
        "reason": why,
        "call": call,
        "notes": notes,
    }


# --------------------------------------------------------------------------- #
# auto
# --------------------------------------------------------------------------- #


def auto(path_or_dataset: Any, **kwargs: Any) -> Panel:
    """The panel for a file's (or dataset's) type: structure -> ``crystal`` (molecule ->
    ``molecule3d``), 2θ pattern -> ``xrd``, spectrum -> ``spectrum``, CV -> ``cv``, impedance ->
    ``nyquist``, image -> ``micrograph``. ``kwargs`` go to that builder."""
    from .io import Pattern, read

    if isinstance(path_or_dataset, (str, os.PathLike)):
        src: Any = _existing_file(path_or_dataset)
        ds = read(src)
    elif is_dataset_like(path_or_dataset):
        src = ds = path_or_dataset
    else:
        raise _err(
            f"auto() needs a file path or a mintmatter dataset, got {type(path_or_dataset).__name__}.",
            "Pass a path (CIF, POSCAR, XYZ, .xy/.xye/.csv, JCAMP, .mpt, .DTA, TIFF) or the result of mm.read().",
        )
    kinds, why = _suggest(ds)
    registered = matter_kinds()
    kind = next((k for k in kinds if k in registered), None)
    if kind is None:
        raise _err(
            f"No registered panel kind plots this {type(ds).__name__} ({why}).",
            "Build the panel yourself from mm.read(path) with a kind from `mintmatter kinds`, "
            "or install the package that provides it.",
            rule="matter_no_kind",
        )
    builder = registered[kind]
    if isinstance(ds, Pattern) and kind == "matter.spectrum":
        label = {"q": "Q (Å⁻¹)", "d": "d (Å)"}.get(ds.x_kind, ds.x_kind)
        name = Path(str((ds.source or {}).get("path") or "pattern")).stem.replace("_", " ")
        args = {"modality": "other", "xlabel": label, "ylabel": "Intensity (a.u.)", **kwargs}
        return builder(np.asarray(ds.x), {name: np.asarray(ds.y)}, **args)
    if isinstance(ds, Pattern) and ds.x_kind != "two_theta":
        lam = float(ds.wavelength)
        x = np.asarray(ds.x, float)
        s = lam * x / (4 * math.pi) if ds.x_kind == "q" else lam / (2 * x)
        tt = np.degrees(2 * np.arcsin(np.clip(s, -1, 1)))
        order = np.argsort(tt)
        args = {"radiation": f"λ = {lam:.4f} Å", **kwargs}
        return builder(tt[order], np.asarray(ds.y, float)[order], **args)
    if kind == "matter.lsv" and isinstance(src, (str, os.PathLike)) and ds.current is not None:
        # lsv() takes curves, not a file: one curve named after the file, in the file's mA.
        name = Path(src).stem.replace("_", " ")
        args = {"current_unit": "mA", **({"reference_electrode": ds.reference} if ds.reference else {}), **kwargs}
        return builder({name: (np.asarray(ds.potential), np.asarray(ds.current))}, **args)
    if kind == "matter.micrograph" and getattr(ds, "nm_per_px", None) is not None:
        kwargs.setdefault("scalebar_nm", None)  # a 1-2-5 bar near a fifth of the field
    return builder(src, **kwargs)


# --------------------------------------------------------------------------- #
# figure
# --------------------------------------------------------------------------- #


class MatterResult(dict):
    """The agent payload (a plain dict) that also holds the rendered figure.

    ``.figure`` is the :class:`mintfig.Explanation` or :class:`mintmatter.Manuscript`;
    notebooks display the result as its PNG.
    """

    figure: Any = None

    def _repr_png_(self) -> bytes | None:
        obj = self.figure
        if obj is None:
            return None
        return png_bytes(obj)


def png_bytes(obj: Any, dpi: int = 200) -> bytes:
    """The rendered figure as PNG bytes, drawn in its own theme and journal context."""
    import io

    from mintfig._explain.core import _GlyphCapture

    exp = getattr(obj, "explanation", obj)
    spec = getattr(obj, "spec", None) if hasattr(obj, "explanation") else exp.spec
    buf = io.BytesIO()
    with exp.theme.rc_context(spec), _GlyphCapture():
        obj.fig.savefig(buf, format="png", dpi=dpi, facecolor=exp.theme.background, edgecolor=exp.theme.background)
    return buf.getvalue()


def _panel_from_item(item: Any) -> Panel:
    """A Panel from a Panel, a path, a dataset, or a panel spec dict."""
    if isinstance(item, Panel):
        return item
    if isinstance(item, (str, os.PathLike)) or (is_dataset_like(item) and not isinstance(item, Mapping)):
        return auto(item)
    if not isinstance(item, Mapping):
        raise _err(
            f"A panel must be a panel spec dict, a Panel, a file path or a dataset, got {type(item).__name__}.",
            'Pass {"kind": "matter.xrd", ...arguments}, {"file": "scan.xye"}, mm.xrd(...), or a path.',
        )
    spec = dict(item)
    kind = spec.pop("kind", None)
    file = spec.pop("file", None)
    if file is not None:
        file = _existing_file(file, "file")
    if kind is None:
        if file is None:
            raise _err(
                "A panel spec needs 'kind' (and its arguments) or 'file'.",
                'Pass {"kind": "matter.xrd", "two_theta": [...], "intensity": [...]} or {"file": "scan.xye"}.',
            )
        return auto(file, **spec)
    if not isinstance(kind, str):
        raise _err(f"Panel 'kind' must be a string, got {type(kind).__name__}.", "Use a name from `mintmatter kinds`.")
    registered = matter_kinds()
    full = _full(kind) if _full(kind) in registered else kind
    if full in registered:
        return registered[full](file, **spec) if file is not None else rebuild(full, spec)
    if file is not None:
        raise _err(
            f"'file' works only with mintmatter kinds; {kind!r} is not one.",
            f"Use one of: {', '.join(registered)}; or pass {kind!r} its arguments.",
        )
    from mintfig._explain.layout import panel_from_spec

    return panel_from_spec({"kind": kind, **spec})


def _collect(spec_or_panels: Any, files: Any) -> list[Panel]:
    items: list[Any] = []
    if spec_or_panels is not None:
        if isinstance(spec_or_panels, (Panel, str, os.PathLike, Mapping)) or is_dataset_like(spec_or_panels):
            items.append(spec_or_panels)
        elif isinstance(spec_or_panels, Sequence):
            items.extend(spec_or_panels)
        else:
            items.append(spec_or_panels)
    if files is not None:
        if isinstance(files, (str, os.PathLike)):
            files = [files]
        if not isinstance(files, Sequence):
            raise _err("files= must be a path or a list of paths.", "Pass files=['structure.cif', 'scan.xye'].")
        items.extend(files)
    if not items:
        raise _err("figure() needs at least one panel or file.", "Pass files=['structure.cif'] or a list of panel specs.")
    return [_panel_from_item(it) for it in items]


def _plain(text: Any) -> str:
    return chem(str(text), "plain").strip() if text else ""


def _neutral_title(panels: Sequence[Panel]) -> str:
    """A descriptive title naming what is shown, with no claim."""
    parts: list[str] = []
    for p in panels:
        t = str(p.title or p.describe or _short(p.kind).replace("_", " ")).strip().rstrip(".")
        if parts and len(t) > 1 and t[0].isupper() and t[1:2].islower():
            t = t[0].lower() + t[1:]
        parts.append(t)
    text = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    if len(text) > 110:
        text = f"{len(panels)} panels: " + ", ".join(_short(p.kind).replace("_", " ") for p in panels)
    return text


def _is_spec(obj: Any) -> bool:
    return isinstance(obj, Mapping) and "panels" in obj


def _norm_journal(journal: Any) -> str | None:
    if journal is None or (isinstance(journal, str) and not journal.strip()):
        return None
    from .journals import get_journal

    get_journal(journal)  # raises ExplainError naming the valid names
    return str(journal).strip().lower()


def _norm_columns(columns: Any) -> str | float:
    if columns is None:
        return _DEFAULT_COLUMNS
    if isinstance(columns, bool):
        raise _err("columns= must be 'single', 'mid', 'double' or millimetres.", "Pass columns='single'.")
    if isinstance(columns, (int, float)):
        return float(columns)
    text = str(columns).strip().lower()
    try:
        return float(text.removesuffix("mm"))
    except ValueError:
        return text


def _norm_mode(mode: Any) -> str:
    mode = mode or "explain"
    if mode not in _MODES:
        raise _err(f"mode={mode!r} is not a mode.",
                   'Use mode="explain" (headline, for chat and slides) or "manuscript" (panel tags only, takeaway in the caption).',
                   rule="bad_mode")
    return str(mode)


def _caption(exp: Any) -> str:
    from .journals import caption_for

    profile = getattr(exp, "_mintmatter_journal", None)
    return caption_for(exp, exp.spec, legend_keys=getattr(profile, "legend_keys", None))


def _fact_dicts(exp: Any) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for key, panel in exp.panels.items():
        structured = getattr(panel, "matter_facts", None)
        if structured is not None:
            out[key] = [f.to_dict() for f in structured]
        else:
            out[key] = [{"quantity": None, "sentence": str(s), "provenance": "computed"} for s in panel.facts]
    return out


#: Figure settings beyond journal/columns/mode/style that :func:`figure` and :func:`edit` take
#: and the spec keeps: a screen width with no journal, the source line, kicker, subtitle, layout.
_EXTRAS = ("width", "source", "kicker", "subtitle", "layout")


def _norm_extras(values: Mapping[str, Any]) -> dict[str, Any]:
    """Checked ``width``/``source``/``kicker``/``subtitle``/``layout`` (None and "" dropped)."""
    out: dict[str, Any] = {}
    for key in ("source", "kicker", "subtitle"):
        v = values.get(key)
        if v is None or v == "":
            continue
        if not isinstance(v, str):
            raise _err(f"{key}= must be text.", f"Pass {key}='...' as a string, or leave it out.")
        out[key] = v.strip()
    width = values.get("width")
    if width is not None and width != "":
        if isinstance(width, bool) or not isinstance(width, (str, int, float)):
            raise _err("width= must be a mintfig preset name ('chat', 'slide' ...) or millimetres.", "Pass width='chat'.")
        out["width"] = _norm_columns(width)
    layout = values.get("layout")
    if layout is not None and layout != []:
        if isinstance(layout, str) or not isinstance(layout, Sequence) or not all(
            isinstance(row, Sequence) and not isinstance(row, str) and all(isinstance(k, str) for k in row) for row in layout
        ):
            raise _err("layout= must be rows of panel keys, e.g. [['a', 'b'], ['c', 'c']].", "Pass layout=[['a', 'b']].")
        out["layout"] = [list(row) for row in layout]
    return out


def _render(panels: list[Panel], *, takeaway: str | None, journal: str | None, columns: str | float,
            mode: str, style: str | None, out: Any = None, bundle: Any = None,
            strict_claims: bool = True, extras: Mapping[str, Any] | None = None) -> MatterResult:
    from .audit import check_matter
    from .journals import Manuscript, get_journal, render

    if takeaway is not None and (not isinstance(takeaway, str) or not takeaway.strip()):
        raise _err("takeaway= must be a non-empty sentence, or None.",
                   "State the finding with its number, e.g. 'Phase-pure LiCoO2: Rwp = 4.1%'.")
    supplied = takeaway is not None
    head = takeaway.strip() if supplied else _neutral_title(panels)  # type: ignore[union-attr]
    extras = _norm_extras(extras or {})
    obj = render(head, *panels, journal=journal, columns=columns, mode=mode, style=style,
                 strict_claims=bool(strict_claims), source=extras.get("source"), kicker=extras.get("kicker"),
                 subtitle=extras.get("subtitle"), layout=extras.get("layout"),
                 width=None if journal else extras.get("width"))  # fmt: skip
    exp = getattr(obj, "explanation", obj)
    # A manuscript reports the audit of the manuscript figure, the one its summary() gives.
    report = obj.audit() if isinstance(obj, Manuscript) else check_matter(exp)
    issues = []
    for issue in report.get("issues", []):
        d = dict(issue)
        if not supplied and d.get("rule") == "takeaway_is_a_topic":
            continue  # the neutral title is a topic by design; the advisory below says what to do
        d.setdefault("blocks_ship", d.get("severity") == "error")
        d.setdefault("fix_hint", "Address the message above, then rebuild the figure.")
        issues.append(d)
    advisories = [dict(a) for a in report.get("advisories", [])]
    facts = _fact_dicts(exp)
    if not supplied:
        first = next((f["sentence"] for fl in facts.values() for f in fl if f.get("sentence")), None)
        advisories.append({
            "rule": "matter_no_takeaway",
            "severity": "info",
            "blocks_ship": False,
            "message": "No takeaway was given, so the title only names what is shown; it makes no claim.",
            "fix_hint": "Pass takeaway= one sentence stating the finding with a number taken from facts"
            + (f" (for example, built on: {first!r})." if first else "."),
        })
    caption = getattr(obj, "caption", None) or _caption(exp)
    fig = obj.fig
    spec = {
        "format": SPEC_FORMAT,
        "takeaway": takeaway.strip() if supplied else None,  # type: ignore[union-attr]
        "journal": journal,
        "columns": columns,
        "mode": mode,
        "style": style,
        **extras,
        "panels": [p.to_spec() for p in exp.panels.values()],
    }
    paths: dict[str, str] = {}
    if out is not None:
        paths.update(_write(obj, spec, Path(out).expanduser()))
    if bundle is not None:
        bdir = Path(bundle).expanduser()
        result = obj.bundle(bdir, caption=caption)
        paths.update({f"bundle_{k}": v for k, v in result.to_dict().items() if v and k != "out_dir"})
        paths["bundle"] = str(Path(result.out_dir).resolve())
        spec_path = bdir / "mintmatter.json"
        spec_path.write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        paths["bundle_spec"] = str(spec_path.resolve())
    payload = MatterResult(
        ship=bool(report.get("ship", exp.ship)) and not any(i["blocks_ship"] for i in issues),
        issues=issues,
        advisories=advisories,
        facts=facts,
        alt_text=exp.alt_text,
        caption=caption,
        spec=spec,
        paths=paths,
        size_mm=[round(float(fig.get_figwidth()) * 25.4, 1), round(float(fig.get_figheight()) * 25.4, 1)],
        takeaway=exp.takeaway,
        panels=[{"key": k, "kind": p.kind, "title": _plain(p.title) or None} for k, p in exp.panels.items()],
        journal=get_journal(journal).name if journal else None,
        columns=columns if journal else None,
        mode=mode,
        style=exp.theme.name,
    )
    if getattr(obj, "size_px", None) is not None:  # a slide target: the 1x size, to place it
        payload["size_px"] = list(obj.size_px)
    payload.figure = obj
    return payload


def _write(obj: Any, spec: Mapping[str, Any], out: Path) -> dict[str, str]:
    from mintfig._explain.layout import _embed_png_text

    if out.suffix.lower() not in (".png", ".pdf", ".svg", ".json"):
        raise _err(f"out={str(out)!r}: cannot write a {out.suffix or 'suffix-less'} file.",
                   "Write .png (the spec embedded), .pdf or .svg, or .json for the spec alone.", rule="invalid_out")
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(spec, ensure_ascii=False)
    if out.suffix.lower() == ".json":
        out.write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return {"spec": str(out.resolve())}
    obj.save(out)
    if out.suffix.lower() == ".png":
        _embed_png_text(out, {PNG_SPEC_KEY: text})
    return {"figure": str(out.resolve())}


def figure(
    spec_or_panels: Any = None,
    *,
    files: Any = None,
    takeaway: str | None = None,
    journal: str | None = None,
    columns: str | float | None = None,
    mode: str | None = None,
    style: str | None = None,
    out: str | os.PathLike[str] | None = None,
    bundle: str | os.PathLike[str] | None = None,
    strict_claims: bool = True,
    width: str | float | None = None,
    source: str | None = None,
    kicker: str | None = None,
    subtitle: str | None = None,
    layout: Sequence[Sequence[str]] | None = None,
) -> MatterResult:
    """Build a checked figure and return the agent payload.

    ``spec_or_panels``: a figure spec (as returned in ``payload["spec"]``), one panel, or a
    list of panels; a panel is a :class:`mintfig.Panel`, a file path, a dataset, or a spec
    dict ``{"kind": "matter.xrd", ...arguments}``. In a spec dict, ``"file": path`` stands in
    for the data arguments (``{"kind": "matter.crystal", "file": "LiCoO2.cif",
    "zone_axis": [0, 0, 1]}``) and with no ``kind`` the kind is picked by :func:`auto`.
    ``files``: paths appended as panels through :func:`auto`.

    ``journal`` (``nature``, ``science``, ``acs``/``jacs``, ``wiley``, ``rsc``, ``aps`` ...)
    builds at that journal's exact ``columns`` width (``single``, ``mid``, ``double`` (default),
    or mm); ``slide_16x9`` / ``slide_4x3`` build for a slide region (``full``, ``two_thirds``,
    ``half``, ``third``) and the payload adds ``size_px``, the 1x pixel size. ``mode="manuscript"`` (needs a journal) keeps panel tags only and moves the
    takeaway into the caption. With no ``takeaway`` the title only names what is shown and an
    advisory asks for one; no claim is invented. ``out`` writes ``.png`` (the spec embedded),
    ``.pdf``, ``.svg`` or ``.json`` (the spec alone); ``bundle`` writes a submission folder.
    ``strict_claims`` (default ``True``): a takeaway number that contradicts a computed fact
    blocks ``ship``; ``False`` makes it a warning. With no journal, ``width`` is a mintfig
    preset (``"chat"``, ``"slide"`` (default) ...) or millimetres. ``source`` (the source line,
    kept as written; in a manuscript it moves into the caption), ``kicker``, ``subtitle`` and
    ``layout`` (rows of panel keys) pass to :func:`mintmatter.render`; all are kept in the spec.

    Returns a dict: ``ship``, ``issues``, ``advisories``, ``facts`` (per panel key, structured),
    ``alt_text``, ``caption``, ``spec``, ``paths``, ``size_mm``, ``takeaway``, ``panels``,
    ``journal``, ``columns``, ``mode``, ``style``. ``result.figure`` is the rendered object.
    """
    if _is_spec(spec_or_panels):
        base = _spec_settings(spec_or_panels)
        panels = _panels_from_specs(base["panels"])
        if files is not None:
            panels += _collect(None, files)
        return _render(
            panels,
            takeaway=takeaway if takeaway is not None else base["takeaway"],
            journal=_norm_journal(journal if journal is not None else base["journal"]),
            columns=_norm_columns(columns if columns is not None else base["columns"]),
            mode=_norm_mode(mode if mode is not None else base["mode"]),
            style=style if style is not None else base["style"],
            out=out,
            bundle=bundle,
            strict_claims=strict_claims,
            extras={k: (given if given is not None else base.get(k)) for k, given in
                    (("width", width), ("source", source), ("kicker", kicker), ("subtitle", subtitle),
                     ("layout", layout))},
        )
    panels = _collect(spec_or_panels, files)
    return _render(panels, takeaway=takeaway, journal=_norm_journal(journal), columns=_norm_columns(columns),
                   mode=_norm_mode(mode), style=style, out=out, bundle=bundle, strict_claims=strict_claims,
                   extras={"width": width, "source": source, "kicker": kicker, "subtitle": subtitle, "layout": layout})


# --------------------------------------------------------------------------- #
# edit
# --------------------------------------------------------------------------- #


def _spec_settings(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Normalised settings of a mintmatter figure spec, or of a plain mintfig spec."""
    panels = spec.get("panels")
    if not isinstance(panels, list) or not panels:
        raise _err("The figure spec has no panels.", "Pass a spec written by mm.figure() (payload['spec']) or saved with it.")
    extras = {k: copy.deepcopy(spec.get(k)) for k in _EXTRAS if spec.get(k) is not None}
    if str(spec.get("format", "")).startswith("mintmatter.figure"):
        return {"takeaway": spec.get("takeaway"), "journal": spec.get("journal"), "columns": spec.get("columns"),
                "mode": spec.get("mode") or "explain", "style": spec.get("style"), "panels": copy.deepcopy(panels),
                **extras}  # fmt: skip
    # A plain mintfig spec (mint.explain / mm.render saved with Explanation.save): its width is
    # the journal's column when it names a target, else a screen width.
    target = spec.get("target")
    target = None if target in (None, "screen") else target
    if target:
        extras.pop("width", None)
    return {"takeaway": spec.get("takeaway"), "journal": target, "columns": spec.get("width") if target else None,
            "mode": "explain", "style": spec.get("style"), "panels": copy.deepcopy(panels), **extras}


def _panels_from_specs(specs: Sequence[Any]) -> list[Panel]:
    out = []
    for i, s in enumerate(specs):
        if not isinstance(s, Mapping) or "kind" not in s:
            raise _err(f"panels[{i}] is not a panel spec.", 'Each panel is {"kind": ..., arguments...}.')
        out.append(_panel_from_item(s))
    return out


def load_spec(figure: Any) -> dict[str, Any]:
    """The figure spec held by a payload, a spec dict, a ``.json`` file or a PNG."""
    if isinstance(figure, Mapping) and isinstance(figure.get("spec"), Mapping):  # a payload
        return copy.deepcopy(dict(figure["spec"]))
    if isinstance(figure, Mapping):
        return copy.deepcopy(dict(figure))
    if isinstance(figure, (str, os.PathLike)):
        p = _existing_file(figure, "figure")
        if p.suffix.lower() == ".json":
            try:
                data = json.loads(p.read_text("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise _err(f"{p} is not valid JSON ({exc}).", "Pass the .json written by mm.figure(out='fig.json').") from exc
            if not isinstance(data, Mapping):
                raise _err(f"{p} holds no figure spec.", "Pass the .json written by mm.figure(out='fig.json').")
            return dict(data)
        if p.suffix.lower() == ".png":
            from mintfig._explain.layout import read_png_text

            text = read_png_text(p)
            raw = text.get(PNG_SPEC_KEY) or text.get("mintfig:spec")
            if raw is None:
                raise _err(f"{p.name} carries no figure spec.",
                           "Only PNGs written by mm.figure(out=...) / mintmatter plot --out carry their spec; "
                           "rebuild the figure, or pass its .json spec.")
            return dict(json.loads(raw))
        raise _err(f"Cannot read a figure spec from {p.name!r}.", "Pass a figure .png or .json, or the spec dict.")
    raise _err(f"edit() expected a spec dict, a .json or .png path, got {type(figure).__name__}.",
               "Pass payload['spec'], 'figure.json' or 'figure.png'.")


def _panel_key_index(panels: Sequence[Any], key: Any) -> int:
    keys = [chr(ord("a") + i) for i in range(len(panels))]
    if isinstance(key, int) and not isinstance(key, bool) and 0 <= key < len(panels):
        return key
    k = str(key).strip().lower()
    if k in keys:
        return keys.index(k)
    raise _err(f"There is no panel {key!r} in this {len(panels)}-panel figure.",
               f"Valid panel keys: {', '.join(keys)}.", rule="unknown_panel")


def _valid_args(kind: str) -> list[str]:
    if kind in matter_kinds():
        return list(kind_arguments(kind))
    from mintfig._explain.layout import _BUILDERS

    builder = _BUILDERS.get(kind)
    if builder is None:
        return []
    return [n for n, p in _pyinspect.signature(builder).parameters.items()
            if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]


def _patch_panel(pspec: dict[str, Any], patch: Any, key: str) -> None:
    if not isinstance(patch, Mapping):
        raise _err(f"panels[{key!r}] must be a dict of arguments, got {type(patch).__name__}.",
                   f'Pass panels={{"{key}": {{"argument": value}}}}.')
    kind = str(pspec.get("kind"))
    valid = _valid_args(kind)
    bad = [k for k in patch if k not in valid]
    if bad:
        import difflib

        hints = [f"did you mean {c[0]!r}?" for b in bad if (c := difflib.get_close_matches(b, valid, n=1))]
        raise _err(f"{kind} (panel {key}) has no argument {', '.join(map(repr, bad))}.",
                   (" ".join(hints).capitalize() + " " if hints else "") + f"Valid arguments: {', '.join(valid)}.",
                   rule="unknown_argument")
    for arg, value in patch.items():
        if value is None:
            pspec.pop(arg, None)  # back to the builder's default
        else:
            pspec[arg] = value


def edit(
    figure: Any,
    *,
    takeaway: str | None = None,
    journal: str | None = None,
    columns: str | float | None = None,
    mode: str | None = None,
    style: str | None = None,
    panels: Mapping[str, Mapping[str, Any]] | None = None,
    drop: str | Sequence[str] | None = None,
    out: str | os.PathLike[str] | None = None,
    strict_claims: bool = True,
    width: str | float | None = None,
    source: str | None = None,
    kicker: str | None = None,
    subtitle: str | None = None,
    layout: Sequence[Sequence[str]] | None = None,
) -> MatterResult:
    """Re-render a saved figure with changes; the data are taken from its spec.

    ``figure``: a payload from :func:`figure`, its ``spec`` dict, a ``.json`` spec, or a PNG
    written with ``out=`` (it carries its spec). Figure-level: ``takeaway`` (``""`` clears it
    back to a neutral title), ``journal``, ``columns``, ``mode``, ``style`` (``""`` restores
    the journal's default). ``panels={"a": {"zone_axis": [0, 0, 1]}}`` re-runs panel a's
    builder with its stored arguments patched (``None`` removes an argument). ``drop``
    removes panels by key. Keys refer to the figure as given (patches apply before drops).
    Unknown panel keys or arguments raise :class:`mintfig.ExplainError` naming the valid ones.
    ``strict_claims``, ``width``, ``source``, ``kicker``, ``subtitle`` and ``layout`` as in
    :func:`figure`; each is kept from the spec unless given (``""`` clears a text). Returns the
    same payload as :func:`figure`.
    """
    base = _spec_settings(load_spec(figure))
    pspecs: list[dict[str, Any]] = [dict(p) for p in base["panels"]]
    if panels is not None:
        if not isinstance(panels, Mapping):
            raise _err("panels= must map panel keys to argument dicts.", 'Pass panels={"a": {"zone_axis": [0, 0, 1]}}.')
        for key, patch in panels.items():
            _patch_panel(pspecs[_panel_key_index(pspecs, key)], patch, str(key))
    if drop is not None:
        keys = [drop] if isinstance(drop, (str, int)) else list(drop)
        idx = sorted({_panel_key_index(pspecs, k) for k in keys})
        if len(idx) >= len(pspecs):
            raise _err("edit(drop=...) would remove every panel.", "Keep at least one panel, or build a new figure.")
        pspecs = [p for i, p in enumerate(pspecs) if i not in idx]
    new_takeaway = base["takeaway"] if takeaway is None else (takeaway.strip() or None)
    new_style = base["style"] if style is None else (style or None)
    built = [_panel_from_item(p) for p in pspecs]
    return _render(
        built,
        takeaway=new_takeaway,
        journal=_norm_journal(journal if journal is not None else base["journal"]),
        columns=_norm_columns(columns if columns is not None else base["columns"]),
        mode=_norm_mode(mode if mode is not None else base["mode"]),
        style=new_style,
        out=out,
        strict_claims=strict_claims,
        extras={k: (given if given is not None else base.get(k)) for k, given in
                (("width", width), ("source", source), ("kicker", kicker), ("subtitle", subtitle),
                 ("layout", layout))},
    )
