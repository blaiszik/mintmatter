"""Powder X-ray diffraction (XRD) and Rietveld refinement: ``matter.xrd``."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from mintfig._explain.core import PT_TO_MM

from ._core import (
    Fact,
    MatterCtx,
    as_1d,
    as_float,
    as_pairs,
    as_range,
    check_supplied,
    fail,
    matter_kind,
    matter_panel,
    same_length,
)
from ._style import TAG_FIT_ROUNDS, PeakTag, PlacedTag, clean_axes, place_peak_tags
from ._text import chem

__all__ = ["xrd"]

# Tolerance for a supplied R-factor or chi-squared against the one computed from the data.
_REL_TOL = 0.10
_ABS_TOL_PCT = 0.2

_GOF_KEYS = {
    "r_wp": "r_wp",
    "rwp": "r_wp",
    "r_p": "r_p",
    "rp": "r_p",
    "chi2": "chi2",
    "chi^2": "chi2",
    "χ²": "chi2",
    "χ2": "chi2",
    "χ^2": "chi2",
    "x2": "chi2",
}


def _example_xrd() -> dict[str, Any]:
    """Synthetic cubic-perovskite Rietveld fit (Cu Kα1 positions): pseudo-Voigt peaks in counts,
    Poisson noise."""
    tt = np.linspace(10.0, 46.0, 721)
    refl = [(14.08, 96.0, "(100)"), (19.96, 49.0, "(110)"), (24.52, 26.0, "(111)"),
            (28.38, 84.0, "(200)"), (31.82, 34.0, "(210)"), (34.96, 44.0, "(211)"),
            (40.62, 22.0, "(220)"), (43.22, 31.0, "(300)")]  # fmt: skip
    calc = 160.0 + 180.0 * np.exp(-(tt - 10.0) / 14.0)
    for pos, amp, _ in refl:
        u = (tt - pos) / 0.22
        calc = calc + 100.0 * amp * (0.65 * np.exp(-4 * math.log(2) * u**2) + 0.35 / (1.0 + 4 * u**2))
    impurity = 1250.0 * np.exp(-4 * math.log(2) * ((tt - 12.78) / 0.26) ** 2)
    obs = np.random.default_rng(11).poisson(calc + impurity).astype(float)
    return {
        "two_theta": np.round(tt, 4).tolist(),
        "intensity": obs.tolist(),
        "calculated": np.round(calc, 2).tolist(),
        "peaks": [(p, hkl) for p, _, hkl in refl],
        "reference_sticks": [(p, a) for p, a, _ in refl],
        "reference_label": "α-CsPbI3 (Pm-3m)",
        "impurity_peaks": [(12.78, "δ-phase")],
        "radiation": "Cu Kα (λ = 1.5406 Å)",
        "title": "Rietveld fit of α-CsPbI3 with a trace δ-phase",
    }


def _r_factors(
    obs: np.ndarray, calc: np.ndarray, sigma: np.ndarray | None, n_params: int
) -> dict[str, float | None]:
    """R_wp and R_p (%) and, with sigma, chi-squared, over points where both are finite."""
    ok = np.isfinite(obs) & np.isfinite(calc)
    if sigma is not None:
        ok &= np.isfinite(sigma)
    yo, yc = obs[ok], calc[ok]
    w = 1.0 / sigma[ok] ** 2 if sigma is not None else 1.0 / np.maximum(yo, 1.0)
    num = float(np.sum(w * (yo - yc) ** 2))
    den = float(np.sum(w * yo**2))
    r_wp = 100.0 * math.sqrt(num / den) if den > 0 else None
    abs_obs = float(np.sum(np.abs(yo)))
    r_p = 100.0 * float(np.sum(np.abs(yo - yc))) / abs_obs if abs_obs > 0 else None
    dof = int(ok.sum()) - int(n_params)
    chi2 = num / dof if (sigma is not None and dof > 0) else None
    return {"r_wp": r_wp, "r_p": r_p, "chi2": chi2}


# Peak-tag placement is mintmatter._style.place_peak_tags; the old names stay for the
# modules written against them (spectroscopy, xas, insitu).
_Tag = PeakTag
_Placed = PlacedTag
_place_tags = place_peak_tags


def _expand_pattern(value: Any) -> dict[str, Any]:
    """Arguments for :func:`xrd` from a ``Pattern`` or a pattern file (``mm.xrd("scan.xye")``)."""
    from ._core import load_dataset
    from .io import Pattern

    pattern = load_dataset(value, Pattern, "two_theta")
    if pattern.x_kind != "two_theta":
        fail(
            f"The pattern's x axis is {pattern.x_kind!r}, and xrd() plots 2θ.",
            "Convert to 2θ first (2θ = 2·asin(λ/2d) or 2·asin(Qλ/4π)), or pass two_theta= and intensity= arrays.",
        )
    out: dict[str, Any] = {"two_theta": pattern.x, "intensity": pattern.y}
    if pattern.sigma is not None:
        out["sigma"] = pattern.sigma
    if pattern.calculated is not None:
        out["calculated"] = pattern.calculated
    if pattern.reflections is not None:
        out["reference_sticks"] = [(float(t), 1.0) for t in pattern.reflections]
    if pattern.wavelength is not None:
        out["radiation"] = f"λ = {pattern.wavelength:.4f} Å"
        out["wavelength"] = float(pattern.wavelength)
    return out


#: Kα1 wavelengths (Å) of the common laboratory anodes, for a ``radiation`` that names one.
_ANODE_KA1 = {"cu": 1.54056, "mo": 0.70930, "co": 1.78897, "cr": 2.28970, "fe": 1.93604, "ag": 0.55941}
_LAMBDA_RE = re.compile(r"λ\s*=\s*([0-9]*\.?[0-9]+)\s*(Å|A|nm|pm)\b")
_ANODE_RE = re.compile(r"\b(Cu|Mo|Co|Cr|Fe|Ag)\s*K\s*[αa]", re.IGNORECASE)
_CELL_KEYS = ("a", "b", "c", "alpha", "beta", "gamma")


def _radiation_wavelength(radiation: str) -> float | None:
    """The wavelength (Å) a ``radiation`` text states ("λ = 1.5406 Å") or names ("Mo Kα")."""
    mt = _LAMBDA_RE.search(radiation)
    if mt is not None:
        return float(mt.group(1)) * {"Å": 1.0, "A": 1.0, "nm": 10.0, "pm": 0.01}[mt.group(2)]
    mt = _ANODE_RE.search(radiation)
    return _ANODE_KA1[mt.group(1).lower()] if mt is not None else None


def _cell_arg(cell: Any) -> dict[str, float] | None:
    """``cell`` as ``{a, b, c, alpha, beta, gamma}`` (Å, °) from a mapping or 6 numbers."""
    if cell is None:
        return None
    if isinstance(cell, Mapping):
        bad = [k for k in cell if k not in _CELL_KEYS]
        if bad or not all(k in cell for k in ("a", "b", "c")):
            fail(f"cell has keys {sorted(map(str, cell))}; it needs a, b, c and optionally alpha, beta, gamma.",
                 "Pass cell={'a': 5.43, 'b': 5.43, 'c': 5.43, 'alpha': 90, 'beta': 90, 'gamma': 90} (Å, °).")  # fmt: skip
        vals = {k: cell.get(k, 90.0) for k in _CELL_KEYS}
    elif isinstance(cell, Sequence) and not isinstance(cell, (str, bytes)) and len(cell) == 6:
        vals = dict(zip(_CELL_KEYS, cell, strict=True))
    else:
        fail("cell must be a mapping {a, b, c, alpha, beta, gamma} or six numbers (Å, °).",
             "Pass cell=(5.43, 5.43, 5.43, 90, 90, 90).")  # fmt: skip
    out = {k: as_float(v, f"cell {k}", positive=True) for k, v in vals.items()}
    if not all(0.0 < out[k] < 180.0 for k in ("alpha", "beta", "gamma")):
        fail("cell angles must lie between 0 and 180°.", "Pass alpha, beta, gamma in degrees.")
    return out


@matter_kind(
    "xrd", positional=("two_theta", "intensity"), example=_example_xrd, expand=_expand_pattern
)
def xrd(
    two_theta: Sequence[float],
    intensity: Sequence[float],
    *,
    calculated: Sequence[float] | None = None,
    gof: Mapping[str, float] | None = None,
    radiation: str | None = None,
    peaks: Sequence[tuple[float, str]] = (),
    reference_sticks: Sequence[tuple[float, float]] = (),
    reference_label: str = "Bragg positions",
    impurity_peaks: Sequence[tuple[float, str]] = (),
    xlim: tuple[float, float] | None = None,
    title: str | None = None,
    height_mm: float = 66.0,
    sigma: Sequence[float] | None = None,
    n_params: int = 0,
    wavelength: float | None = None,
    phase: str | None = None,
    cell: Mapping[str, float] | Sequence[float] | None = None,
) -> Any:
    """Powder XRD pattern, or a Rietveld refinement when ``calculated`` is given.

    ``peaks`` labels reflections ``[(2θ, "(hkl)"), ...]``; ``reference_sticks`` draws Bragg
    positions ``[(2θ, relative height), ...]``; ``impurity_peaks`` flags foreign phases.
    For a refinement, R_wp and R_p are computed from ``intensity`` and ``calculated``
    (weights ``1/sigma²``, or Poisson ``1/max(Y_obs, 1)`` without ``sigma``); χ² needs
    ``sigma`` and uses ``N − n_params`` degrees of freedom. Values in ``gof`` (R-factors in
    percent) are kept as supplied facts and flagged when they disagree with the computed
    ones by more than 10% (or 0.2 percentage points).

    ``radiation`` names the source as it should read on the axis ("Cu Kα (λ = 1.5406 Å)");
    ``wavelength`` (Å) is the X-ray wavelength; without it, the one ``radiation`` states
    ("λ = 1.5406 Å") or names (Cu, Mo, Co, Cr, Fe, Ag Kα1) is used, and with it alone the
    axis reads "λ = … Å". A pattern file that records its wavelength supplies both. With
    neither, nothing is assumed: the axis reads "2θ (°)" and a non-blocking
    ``matter_condition_unstated`` advisory says the wavelength is missing. ``phase`` names the
    refined or indexed phase and ``cell`` its lattice parameters (a, b, c in Å, angles in
    °); both are recorded for the audit and the caption, not drawn.
    """
    tt = as_1d(two_theta, "two_theta", min_len=3)
    if np.any(np.diff(tt) <= 0):
        fail("two_theta must increase strictly.", "Sort the pattern by 2θ and drop repeated angles.")
    if tt[0] <= 0 or tt[-1] >= 180:
        fail(f"two_theta spans {tt[0]:g} to {tt[-1]:g}°, outside 0 to 180°.", "Pass 2θ in degrees.")
    inten = as_1d(intensity, "intensity", min_len=3, allow_nan=True)
    calc = as_1d(calculated, "calculated", min_len=3, allow_nan=True) if calculated is not None else None
    sig = as_1d(sigma, "sigma", min_len=3, allow_nan=True, positive=True) if sigma is not None else None
    same_length(two_theta=tt, intensity=inten, calculated=calc, sigma=sig)
    if radiation is not None and (not isinstance(radiation, str) or not radiation.strip()):
        fail("radiation must name the source, e.g. 'Cu Kα (λ = 1.5406 Å)'.",
             "Pass radiation= as text, or leave it out when the wavelength is not known.")  # fmt: skip
    if not isinstance(reference_label, str):
        fail("reference_label must be text.", "Pass reference_label='phase (space group)'.")
    stated_lambda = _radiation_wavelength(radiation) if radiation is not None else None
    lam = as_float(wavelength, "wavelength", positive=True) if wavelength is not None else stated_lambda
    if radiation is None and lam is not None:
        radiation = f"λ = {lam:.4f} Å"
    if wavelength is not None and stated_lambda is not None and abs(lam - stated_lambda) > 0.002 * stated_lambda:
        fail(f"wavelength={lam:g} Å disagrees with radiation={radiation!r} ({stated_lambda:g} Å).",
             "Pass one wavelength: drop wavelength=, or make radiation= state the same λ.")  # fmt: skip
    if phase is not None and (not isinstance(phase, str) or not phase.strip()):
        fail("phase must name the phase, e.g. 'α-CsPbI3'.", "Pass phase= as text, or leave it out.")
    cell_par = _cell_arg(cell)
    if title is not None and not isinstance(title, str):
        fail("title must be text.", "Pass title= as a string.")
    if gof is not None and not isinstance(gof, Mapping):
        fail("gof must map names to values, e.g. {'R_wp': 4.2, 'chi2': 1.4}.", "Pass gof= as a dict.")
    n_par = int(as_float(n_params, "n_params", minimum=0))
    height = as_float(height_mm, "height_mm", positive=True)
    rng = (float(tt[0]), float(tt[-1]))
    peak_list = as_pairs(peaks, "peaks", second=str, within=rng)
    sticks = as_pairs(reference_sticks, "reference_sticks", second=float, within=rng)
    impurities = as_pairs(impurity_peaks, "impurity_peaks", second=str, within=rng)
    if any(h < 0 for _, h in sticks):
        fail("reference_sticks heights must be >= 0.", "Pass [(2θ, relative height ≥ 0), ...].")
    x_lo, x_hi = as_range(xlim, "xlim") if xlim is not None else rng
    top = float(np.nanmax(inten))
    if top <= 0:
        fail("intensity has no positive value.", "Pass measured intensities (counts or relative).")

    is_rietveld = calc is not None
    scale = top / 100.0
    obs_n = inten / scale
    calc_n = calc / scale if calc is not None else None
    diff_n = obs_n - calc_n if calc_n is not None else None
    radiation_plain = chem(radiation, "plain") if radiation else ""

    # ---- facts ------------------------------------------------------------------
    i_top = int(np.nanargmax(obs_n))
    tt_top = float(tt[i_top])
    near = [hkl for pos, hkl in peak_list if abs(pos - tt_top) <= 0.3]
    hkl_top = near[0] if near else None
    fact_list: list[Fact] = [
        Fact(
            "strongest_reflection", round(tt_top, 3), "°", item=hkl_top,
            method="maximum of the observed intensity",
            text=f"Strongest reflection{' ' + hkl_top if hkl_top else ''} at 2θ = {tt_top:.2f}°"
            + (f", {radiation_plain}" if radiation_plain else ""),
        ),
        Fact(
            "indexed_reflections", len(peak_list), method="labelled reflections",
            text=f"{len(peak_list)} indexed reflection{'s' if len(peak_list) != 1 else ''}",
        ),
    ]  # fmt: skip
    issues: list[dict[str, Any]] = []
    if radiation is None:
        issues.append({
            "rule": "matter_condition_unstated", "severity": "warning", "blocks_ship": False,
            "message": "The X-ray wavelength is not stated, so the 2θ axis names no radiation and 2θ cannot be "
            "read as a d-spacing.",
            "fix_hint": "Pass radiation= (e.g. 'Cu Kα (λ = 1.5406 Å)') or wavelength= in Å; "
            "a pattern file that records its wavelength supplies it.",
        })  # fmt: skip
    r: dict[str, float | None] = {}
    if is_rietveld and calc is not None:
        r = _r_factors(inten, calc, sig, n_par)
        weights = "weights 1/σ²" if sig is not None else "Poisson weights 1/max(Yobs, 1)"
        computed = {
            "r_wp": Fact("r_wp", round(r["r_wp"], 3), "%", method=f"from observed and calculated profiles, {weights}")
            if r["r_wp"] is not None else None,
            "r_p": Fact("r_p", round(r["r_p"], 3), "%", method="from observed and calculated profiles")
            if r["r_p"] is not None else None,
            "chi2": Fact("chi2", round(r["chi2"], 4), method=f"Σw(Yobs − Ycalc)²/(N − {n_par}), weights 1/σ²")
            if r["chi2"] is not None else None,
        }  # fmt: skip
        fact_list.extend(f for f in computed.values() if f is not None)
        for key, val in (gof or {}).items():
            norm = re.sub(r"[\s_$]", "", str(key)).lower()
            quantity = _GOF_KEYS.get(norm, _GOF_KEYS.get(str(key).strip().lower(), norm or "gof"))
            try:
                value = float(val)
            except (TypeError, ValueError):
                fail(f"gof[{key!r}] is not a number ({val!r}).", "Pass gof values as numbers, R-factors in percent.")
            twin = computed.get(quantity)
            if twin is None:
                fact_list.append(Fact(quantity, value, method="supplied by the caller", provenance="supplied"))
                continue
            supplied, issue = check_supplied(twin, value, rel_tol=_REL_TOL, abs_tol=_ABS_TOL_PCT if twin.unit == "%" else 0.0)
            fact_list.append(supplied)
            if issue is not None:
                issues.append(issue)
    elif gof:
        fail("gof= needs calculated= (a Rietveld fit) to check against.", "Pass calculated=, or drop gof=.")

    # ---- drawing ------------------------------------------------------------------
    def _draw(ax: Axes, m: MatterCtx) -> None:
        clean_axes(ax, m, grid_x=False, grid_y=False)
        ink, line_col, calc_col = m.theme.ink, m.accent(0), m.accent(1)
        span = x_hi - x_lo
        tick_hi, tick_lo = -4.0, -11.0
        d_hi = float(np.nanmax(diff_n)) if diff_n is not None else 0.0
        d_lo = float(np.nanmin(diff_n)) if diff_n is not None else 0.0

        # Axis text first, then refit, so label placement measures the final plot box.
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(-40.0, 112.0)
        ax.set_yticks([0, 50, 100])
        ax.set_yticklabels(["0", "50", "100"])
        ax.set_xlabel(m.chem(f"2θ (°), {radiation}" if radiation else "2θ (°)"), fontsize=m.label_pt)
        ax.set_ylabel("Relative intensity (%)", fontsize=m.label_pt)
        m.refit(ax)
        w_mm, h_mm = m.axes_mm(ax)
        # The difference trace sits below the Bragg ticks with one text line between them
        # for its label; that band is a fixed height in mm, so solve for the y-range.
        band_frac = min(m.annot_pt * PT_TO_MM * 1.6 / max(h_mm, 1e-6), 0.3)

        def _lower(y_top: float) -> tuple[float, float]:
            if not is_rietveld:
                return (-28.0 if sticks else -4.0), 0.0
            fixed = y_top - (tick_lo - 3.0 - d_hi + d_lo - 4.0)
            band = band_frac * fixed / (1.0 - band_frac)
            offset = tick_lo - 3.0 - band - d_hi
            return offset + d_lo - 4.0, offset

        # Reflection and impurity labels: placed against the drawn curves, then the
        # y-limit grows to hold the tallest.
        curves = [obs_n] + ([calc_n] if calc_n is not None else [])
        tags = [_Tag(p, hkl, ink) for p, hkl in peak_list]
        tags += [_Tag(p, t, calc_col, marker=True) for p, t in impurities]
        y_top = 112.0
        y_min, offset = _lower(y_top)
        placed: list[_Placed] = []
        for _ in range(TAG_FIT_ROUNDS):
            y_min, offset = _lower(y_top)
            placed, reach = _place_tags(ax, m, tt, curves, tags, (y_min, y_top), (x_lo, x_hi))
            if reach <= y_top - 2.0:
                break
            y_top = reach + 4.0

        if is_rietveld and calc_n is not None and diff_n is not None:
            # Observed as open circles, one per ~0.6 mm, keeping each bin's maximum so
            # peak tops survive the thinning.
            bins = max(1, math.ceil(len(tt) / max(w_mm / 0.6, 10)))
            idx = [s + int(np.nanargmax(obs_n[s : s + bins])) for s in range(0, len(tt), bins)
                   if np.isfinite(obs_n[s : s + bins]).any()]  # fmt: skip
            ax.scatter(tt[idx], obs_n[idx], s=m.area(9.0), facecolor="none", edgecolor=ink,
                       linewidths=m.lw(0.6), alpha=0.8, zorder=3)  # fmt: skip
            ax.plot(tt, calc_n, color=calc_col, lw=m.lw(1.2), zorder=4)
            if sticks:
                ax.vlines([p for p, _ in sticks], tick_lo, tick_hi, color=line_col, lw=m.lw(1.1), zorder=3)
            ax.axhline(offset, color=m.theme.grid, lw=m.lw(0.7), ls=":", zorder=1)
            ax.plot(tt, diff_n + offset, color=line_col, lw=m.lw(0.9), zorder=3)
            ax.text(x_hi - 0.01 * span, tick_lo - 1.5, m.chem("Y_obs − Y_calc"), ha="right", va="top",
                    fontsize=m.annot_pt, color=m.ctx.text_color(line_col), zorder=6)  # fmt: skip
        else:
            ax.plot(tt, obs_n, color=ink, lw=m.lw(1.1), zorder=4)
            ax.fill_between(tt, 0.0, obs_n, facecolor=line_col, edgecolor="none", alpha=0.09, zorder=2)
            if sticks:
                ax.axhline(0.0, color=m.theme.axis, lw=m.lw(0.75), zorder=3)
                h_max = max(max(h for _, h in sticks), 1e-9)
                ax.vlines([p for p, _ in sticks], 0.0, [-22.0 * h / h_max for _, h in sticks],
                          color=line_col, lw=m.lw(1.2), zorder=3)  # fmt: skip

        for pl in placed:
            colour = m.ctx.text_color(pl.tag.colour)
            if pl.tag.marker:
                ax.scatter([pl.tag.pos], [pl.base], marker="v", s=m.area(25.0), color=colour,
                           linewidths=0, zorder=6)  # fmt: skip
                if pl.leader is not None:
                    ax.plot([pl.tag.pos, pl.tag.pos], list(pl.leader), color=colour, lw=m.lw(0.6), zorder=5)
            ax.text(pl.tag.pos, pl.y0, m.chem(pl.tag.text), ha="center", va="bottom",
                    rotation=90 if pl.vertical else 0,
                    fontsize=m.annot_pt, fontweight="bold", color=colour, zorder=6)  # fmt: skip

        ax.set_ylim(y_min, y_top)

    # ---- header text ----------------------------------------------------------------
    if is_rietveld:
        stats = []
        for key, name in (("r_wp", "R_wp"), ("r_p", "R_p")):
            if r.get(key) is not None:
                stats.append(f"{name} = {r[key]:.1f}%")
        if r.get("chi2") is not None:
            stats.append(f"χ^2 = {r['chi2']:.2f}")
        legend = (
            f"observed (circles), calculated (line), {reference_label} (ticks), "
            "difference (lower trace)"
            if sticks
            else "observed (circles), calculated (line), difference (lower trace)"
        )
        note = "; ".join(p for p in (radiation, legend, ", ".join(stats)) if p)
    else:
        note = "; ".join(p for p in (radiation, "normalised to the strongest reflection",
                                     f"{reference_label} (ticks)" if sticks else "") if p)  # fmt: skip

    data = {
        "two_theta": tt,
        "intensity": inten,
        "intensity_normalised": obs_n,
        "calculated": calc,
        "difference": diff_n,
        "sigma": sig,
        "radiation": radiation,
        "wavelength": lam,
        "phase": phase.strip() if phase else None,
        "cell": cell_par,
        "rietveld": is_rietveld,
        "peaks": peak_list,
        "reference_sticks": sticks,
        "reference_label": reference_label,
        "impurity_peaks": impurities,
        **r,
    }
    return matter_panel(
        "xrd",
        _draw,
        title=title or ("Rietveld refinement" if is_rietveld else "Powder X-ray diffraction"),
        label="Relative intensity",
        unit="%",
        height_mm=height,
        describe=f"{'Rietveld refinement' if is_rietveld else 'Powder XRD pattern'}"
        + (f" ({radiation_plain})" if radiation_plain else ""),
        facts=fact_list,
        measure_note=note,
        data=data,
        issues=issues,
    )
