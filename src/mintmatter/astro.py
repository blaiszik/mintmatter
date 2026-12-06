"""Astronomy and astrophysics panels: ``matter.light_curve``, ``matter.astro_spectrum``,
``matter.hr_diagram``, ``matter.cutout``, and ``matter.sky_map``.

Every panel follows astronomical plotting conventions:

* :func:`light_curve`: optional orbital phase folding, inverted magnitude axis when
  ``is_mag=True``, uncertainty bars, model overlay, and computed amplitude / transit depth.
* :func:`astro_spectrum`: rest-frame or redshifted 1-D spectrum with non-overlapping
  spectral-line tags, continuum / model overlays, uncertainty band, and equivalent width.
* :func:`hr_diagram`: colour–magnitude or Hertzsprung–Russell diagram enforcing inverted
  magnitude (brighter up) and inverted :math:`T_{\\text{eff}}` (hotter left) axes with
  optional isochrones.
* :func:`cutout`: astronomical FITS / 2-D image cutout with non-linear stretches
  (``asinh``, ``log``, ``sqrt``, ``linear``), angular scale bar, radio beam ellipse,
  North/East compass, contours, and calibrated colour bar.
* :func:`sky_map`: Mollweide or Aitoff all-sky map with Right Ascension increasing to the
  left (East), clean coordinate graticule, catalog scatter or equal-area density map.
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import LogNorm, Normalize
from matplotlib.axes import Axes
from matplotlib.patches import Ellipse, Rectangle
from matplotlib.ticker import MaxNLocator, MultipleLocator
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
    same_length,
    to_jsonable,
)
from ._style import (
    NARROW_EM,
    TAG_FIT_ROUNDS,
    Label,
    LabelPlacer,
    PeakTag,
    clean_axes,
    draw_label,
    nice_number,
    place_peak_tags,
    text_arg,
)
from ._text import chem
from .io.fits import AstroImage, read_fits

__all__ = [
    "ASTRO_LINES_ANGSTROM",
    "astro_spectrum",
    "cutout",
    "hr_diagram",
    "light_curve",
    "sky_map",
]

_BANNED_CMAPS = frozenset({"jet", "rainbow", "hsv", "gist_rainbow", "nipy_spectral", "turbo", "gist_ncar"})

#: Common astronomical rest-frame spectral lines (vacuum/air standard wavelengths in Å).
ASTRO_LINES_ANGSTROM: dict[str, float] = {
    "Lyα": 1215.67,
    "C IV": 1549.06,
    "C III]": 1908.73,
    "Mg II": 2798.75,
    "[O II]": 3727.42,
    "Ca II K": 3933.66,
    "Ca II H": 3968.47,
    "Hδ": 4101.73,
    "Hγ": 4340.47,
    "Hβ": 4861.33,
    "[O III] 4959": 4958.91,
    "[O III]": 5006.84,
    "[O III] 5007": 5006.84,
    "Na I D": 5892.90,
    "Hα": 6562.80,
    "[N II]": 6583.45,
    "[S II]": 6716.44,
    "Ca II": 8542.09,
}

QUANTITY_LABELS.update(
    {
        "amplitude": "Amplitude",
        "transit_depth": "Transit depth",
        "period": "Period",
        "n_obs": "Observations",
        "redshift": "Redshift z",
        "peak_wavelength": "Peak wavelength",
        "line_ew": "Equivalent width",
        "n_stars": "Stars",
        "brightest_mag": "Brightest magnitude",
        "brightest_lum": "Peak luminosity",
        "median_color": "Median colour",
        "median_teff": "Median effective temperature",
        "peak_snr": "Peak S/N",
        "dynamic_range": "Dynamic range",
        "fov_arcsec": "Field of view",
        "pixel_scale_arcsec": "Pixel scale",
        "n_sources": "Sources",
        "sky_fraction": "Sky coverage",
        "rp_rs": "Radius ratio Rp/R*",
        "transit_duration": "Transit duration",
        "median_abs_lat": "Median |latitude|",
    }
)

CLAIM_ALIASES.update(
    {
        "amplitude": ("amplitude", "peak-to-trough", "variation", "variability"),
        "transit_depth": ("transit depth", "depth", "dip", "eclipse depth"),
        "period": ("period", "orbital period", "P"),
        "n_obs": ("observations", "epochs", "measurements", "points"),
        "redshift": ("redshift", "z"),
        "peak_wavelength": ("peak wavelength", "strongest line", "emission peak", "λ_peak"),
        "line_ew": ("equivalent width", "EW", "line EW"),
        "n_stars": ("stars", "sources", "members"),
        "brightest_mag": ("brightest", "brightest star", "minimum magnitude", "M_G"),
        "median_color": ("median colour", "median color", "colour", "color"),
        "median_teff": ("median Teff", "effective temperature", "Teff", "temperature"),
        "peak_snr": ("peak S/N", "S/N", "SNR", "signal-to-noise"),
        "dynamic_range": ("dynamic range", "contrast"),
        "fov_arcsec": ("field of view", "FOV", "cutout size", "span"),
        "pixel_scale_arcsec": ("pixel scale", "plate scale", "arcsec per pixel"),
        "n_sources": ("sources", "catalog sources", "objects", "galaxies", "stars"),
        "sky_fraction": ("sky fraction", "sky coverage", "footprint", "f_sky"),
        "rp_rs": ("radius ratio", "Rp/R*", "Rp/Rs", "planet-to-star radius ratio"),
        "transit_duration": ("transit duration", "duration", "lasts", "hours long"),
        "median_abs_lat": ("of the plane", "of the Galactic plane", "of the equator", "median latitude", "half"),
    }
)


def _astro_text(text: str) -> str:
    """Format astronomical labels into mathtext without turning object IDs into chemical formulae."""
    return chem(text, "mathtext", formulas=False)


def _has_unit_parens(label: str) -> bool:
    return bool(re.search(r"\([^()]*\)\s*$|\[[^\[\]]*\]\s*$|\s/\s*\S+", label.strip()))


def _fmt_num(v: float) -> str:
    return f"{v:.3g}".replace("-", "\N{MINUS SIGN}")


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(fn(y, x))


#: Radial samples across the stellar disk when integrating a limb-darkened occultation.
_DISK_SAMPLES = 400
#: Default quadratic limb-darkening coefficients (u1, u2): a Sun-like star in a red optical band.
_DEFAULT_LD = (0.4, 0.2)


def transit_model(
    dt: Any,
    *,
    period: float,
    rp_rs: float,
    a_rs: float,
    b: float,
    limb_darkening: tuple[float, float] = _DEFAULT_LD,
) -> np.ndarray:
    """Relative flux of a star with quadratic limb darkening transited by a dark planet.

    ``dt`` is the time from mid-transit in the units of ``period``; the orbit is circular,
    with planet-to-star radius ratio ``rp_rs``, scaled semi-major axis ``a_rs`` and impact
    parameter ``b``. The occulted flux is integrated numerically over the stellar disk
    (exact to ~1e-5 of the stellar flux), so no special functions are needed.
    """
    u1, u2 = (float(v) for v in limb_darkening)
    p = float(rp_rs)
    phase = 2.0 * math.pi * np.asarray(dt, dtype=float) / float(period)
    cos_i = min(abs(float(b)) / float(a_rs), 1.0)
    z = float(a_rs) * np.sqrt(np.sin(phase) ** 2 + (cos_i * np.cos(phase)) ** 2)
    z = np.where(np.cos(phase) > 0.0, z, np.inf)  # planet behind the star: no transit
    return 1.0 - _occulted(z, p, u1, u2)


def _occulted(z: np.ndarray, p: float, u1: float, u2: float) -> np.ndarray:
    """Fraction of a quadratically limb-darkened disk's flux hidden by a disk of radius ``p``
    whose centre sits ``z`` stellar radii from the star's centre."""
    out = np.zeros(z.shape, dtype=float)
    hit = z < 1.0 + p
    if not hit.any():
        return out
    # Tabulate on a fine grid of separations and interpolate: cost is independent of len(z).
    z_grid = np.linspace(0.0, 1.0 + p, 600)
    dr = 1.0 / _DISK_SAMPLES
    r = (np.arange(_DISK_SAMPLES) + 0.5) * dr
    mu = np.sqrt(1.0 - r**2)
    weight = (1.0 - u1 * (1.0 - mu) - u2 * (1.0 - mu) ** 2) * r
    zz = np.maximum(z_grid[:, None], 1e-9)
    cos_arg = np.clip((r**2 + zz**2 - p**2) / (2.0 * r * zz), -1.0, 1.0)
    frac = np.arccos(cos_arg) / math.pi
    frac = np.where(r <= p - zz, 1.0, frac)
    frac = np.where((r >= zz + p) | (r <= zz - p), 0.0, frac)
    table = (frac * weight).sum(axis=1) / weight.sum()
    out[hit] = np.interp(z[hit], z_grid, table)
    return out


def _fit_transit(
    dt: np.ndarray,
    f: np.ndarray,
    sigma: np.ndarray,
    period: float,
    ld: tuple[float, float],
) -> tuple[dict[str, float], np.ndarray]:
    """Least-squares fit of :func:`transit_model` (times a flat baseline) to folded data.

    Free parameters: mid-transit offset, baseline, ``rp_rs``, ``a_rs`` and ``b``
    (Levenberg-Marquardt with a numerical Jacobian). Returns the parameters and the
    covariance-free model evaluated at ``dt``.
    """
    order = np.argsort(dt)
    dts, fs = dt[order], f[order]
    base0 = float(np.median(fs[np.abs(dts) > 0.6 * np.max(np.abs(dts))])) if len(fs) > 10 else float(np.median(fs))
    k = max(len(fs) // 60, 3)
    smooth = np.convolve(fs, np.ones(k) / k, mode="same")
    depth0 = max(base0 - float(np.min(smooth[k:-k] if len(smooth) > 2 * k else smooth)), 1e-5)
    p0 = math.sqrt(depth0 / base0)
    low = dts[smooth < base0 - 0.5 * depth0]
    dur0 = float(low.max() - low.min()) if low.size > 1 else 0.05 * period
    dur0 = max(dur0, 1e-3 * period)
    b0 = 0.3
    a0 = period / (math.pi * dur0) * math.sqrt((1.0 + p0) ** 2 - b0**2)
    theta = np.array([0.0, base0, p0, max(a0, 1.5), b0])
    lo = np.array([-0.5 * dur0, base0 - 10.0 * depth0, 1e-3, 1.05, 0.0])
    hi = np.array([0.5 * dur0, base0 + 10.0 * depth0, 0.6, 1e3, 1.5])
    w = 1.0 / np.maximum(sigma, 1e-12)

    def resid(th: np.ndarray) -> np.ndarray:
        model = th[1] * transit_model(dt - th[0], period=period, rp_rs=th[2], a_rs=th[3], b=min(th[4], th[3] - 1e-3), limb_darkening=ld)
        return (f - model) * w

    lam = 1e-3
    r0 = resid(theta)
    cost = float(r0 @ r0)
    for _ in range(80):
        steps = np.maximum(np.abs(theta) * 1e-4, 1e-7)
        jac = np.empty((len(f), len(theta)))
        for j in range(len(theta)):
            th = theta.copy()
            th[j] += steps[j]
            jac[:, j] = (resid(th) - r0) / steps[j]
        jtj = jac.T @ jac
        grad = jac.T @ r0
        improved = False
        for _ in range(10):
            delta = np.linalg.solve(jtj + lam * np.diag(np.diag(jtj) + 1e-12), -grad)
            trial = np.clip(theta + delta, lo, hi)
            r_try = resid(trial)
            c_try = float(r_try @ r_try)
            if c_try < cost:
                rel = (cost - c_try) / max(cost, 1e-30)
                theta, r0, cost, lam = trial, r_try, c_try, max(lam / 3.0, 1e-9)
                improved = True
                break
            lam *= 4.0
        if not improved or rel < 1e-9:
            break
    t_mid, base, p, a, b = (float(v) for v in theta)
    b = min(b, a - 1e-3)
    sin_i = math.sqrt(max(1.0 - (b / a) ** 2, 1e-12))
    chord = max((1.0 + p) ** 2 - b**2, 0.0)
    t14 = period / math.pi * math.asin(min(math.sqrt(chord) / (a * sin_i), 1.0))
    params = {"t_mid": t_mid, "baseline": base, "rp_rs": p, "a_rs": a, "b": b, "t14": t14}
    return params, base * transit_model(dt - t_mid, period=period, rp_rs=p, a_rs=a, b=b, limb_darkening=ld)


def _bin_series(x: np.ndarray, y: np.ndarray, edges: np.ndarray, min_n: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean and standard error of ``y`` in bins of ``x``; bins with fewer than ``min_n`` points are dropped."""
    idx = np.digitize(x, edges) - 1
    xs, ys, es = [], [], []
    for i in range(len(edges) - 1):
        sel = idx == i
        n = int(sel.sum())
        if n >= min_n:
            xs.append(float(np.mean(x[sel])))
            ys.append(float(np.mean(y[sel])))
            es.append(float(np.std(y[sel], ddof=1) / math.sqrt(n)))
    return np.array(xs), np.array(ys), np.array(es)


def _check_cmap(cmap: Any) -> Any:
    if not isinstance(cmap, str) or cmap.lower() in _BANNED_CMAPS:
        fail(
            f"colormap {cmap!r} is banned (not perceptually uniform).",
            "Use 'magma', 'inferno', 'viridis', 'cividis', 'plasma', or 'gray'.",
            rule="matter_banned_colormap",
        )
    if cmap not in colormaps:
        fail(
            f"cmap={cmap!r} is not a Matplotlib colormap.",
            "Use 'magma', 'inferno', 'viridis', 'cividis', or 'gray'.",
        )
    return colormaps[cmap]


def _parse_xy_labels(
    labels: Any,
    name: str = "labels",
) -> list[tuple[float, float, str]]:
    if labels is None:
        return []
    if isinstance(labels, (str, bytes)) or not isinstance(labels, Sequence):
        fail(f"{name} must be a sequence of (x, y, label) triples.", f"Pass {name}=[(x, y, 'name'), ...].")
    out: list[tuple[float, float, str]] = []
    for i, item in enumerate(labels):
        if isinstance(item, (str, bytes)) or not isinstance(item, Sequence) or len(item) != 3:
            fail(f"{name}[{i}] must be (x, y, text), got {item!r}.", f"Pass {name}=[(x, y, 'label'), ...].")
        x = as_float(item[0], f"{name}[{i}] x")
        y = as_float(item[1], f"{name}[{i}] y")
        txt = text_arg(item[2], f"{name}[{i}] text")
        out.append((x, y, txt))
    return out


# --------------------------------------------------------------------------- #
# 1. light_curve
# --------------------------------------------------------------------------- #


def _example_light_curve() -> dict[str, Any]:
    """Synthetic phase-folded exoplanet transit light curve (P = 3.5247 d, 1.45% depth)."""
    rng = np.random.default_rng(42)
    period = 3.5247
    t0 = 59400.25
    # 90 photometric epochs spanning 4 cycles concentrated near transit and baseline
    cycles = rng.integers(0, 4, size=90)
    phases = np.concatenate([rng.uniform(-0.48, 0.48, 45), rng.uniform(-0.08, 0.08, 45)])
    t = t0 + (cycles + phases) * period

    def _transit_model(ph: np.ndarray) -> np.ndarray:
        w = 0.028
        depth = 0.0145
        u = np.abs(ph) / w
        # Smooth limb-darkened transit profile
        dip = np.where(u < 1.0, depth * np.sqrt(np.maximum(0.0, 1.0 - u**2)) ** 0.7, 0.0)
        return 1.0 - dip

    err = np.full(len(t), 0.0014)
    flux = _transit_model(phases) + rng.normal(0.0, err)
    ph_grid = np.linspace(-0.5, 0.5, 240)
    t_mod = t0 + ph_grid * period
    f_mod = _transit_model(ph_grid)
    order = np.argsort(t)
    return {
        "time": np.round(t[order], 5).tolist(),
        "flux": np.round(flux[order], 5).tolist(),
        "flux_err": np.round(err[order], 5).tolist(),
        "is_mag": False,
        "period": period,
        "t0": t0,
        "model_time": np.round(t_mod, 5).tolist(),
        "model_flux": np.round(f_mod, 5).tolist(),
        "time_unit": "BJD",
        "title": "Phase-folded exoplanet transit light curve",
    }


@matter_kind("light_curve", positional=("time", "flux"), example=_example_light_curve)
def light_curve(
    time: Sequence[float],
    flux: Sequence[float],
    *,
    flux_err: Sequence[float] | None = None,
    is_mag: bool = False,
    period: float | None = None,
    t0: float | None = None,
    model_time: Sequence[float] | None = None,
    model_flux: Sequence[float] | None = None,
    time_unit: str = "MJD",
    flux_label: str | None = None,
    title: str | None = None,
    height_mm: float = 64.0,
    window_hours: float | None = None,
    bin_minutes: float | None = None,
    fit_transit: bool = False,
    limb_darkening: tuple[float, float] = _DEFAULT_LD,
    residuals: bool = False,
) -> Any:
    """Astronomical time-series or phase-folded light curve.

    Automatically inverts the y axis when ``is_mag=True`` (brighter magnitudes at the
    top). When ``period`` is supplied, observations (and any ``model_time``/``model_flux``)
    are phase-folded onto ``[-0.5, 0.5)`` around ``t0`` (default ``min(time)``).
    Computes ``n_obs``, ``amplitude``, ``transit_depth`` (for flux curves with a dip),
    and ``period`` facts.

    Transit options (all need ``period`` in days):

    * ``window_hours=3`` shows hours from mid-transit, ±3 h, instead of the full phase.
    * ``bin_minutes=10`` draws the raw points faint and their 10-minute means (±1 s.e.)
      on top.
    * ``fit_transit=True`` fits a quadratic limb-darkened transit (:func:`transit_model`,
      coefficients ``limb_darkening``) and draws it as the model line; ``transit_depth``
      then comes from the fitted model, and ``rp_rs`` and ``transit_duration`` are added.
    * ``residuals=True`` adds a data − model strip (ppt) under the light curve.
    """
    t = as_1d(time, "time", min_len=3)
    f = as_1d(flux, "flux", min_len=3, allow_nan=True)
    fe = as_1d(flux_err, "flux_err", min_len=3, allow_nan=True, positive=True) if flux_err is not None else None
    same_length(time=t, flux=f, flux_err=fe)
    if not isinstance(is_mag, (bool, np.bool_)):
        fail("is_mag must be True or False.", "Pass is_mag=True for magnitudes or is_mag=False for flux.")
    mag_mode = bool(is_mag)
    per = as_float(period, "period", positive=True) if period is not None else None
    epoch = as_float(t0, "t0") if t0 is not None else float(np.nanmin(t))
    if (model_time is None) != (model_flux is None):
        fail(
            "model_time and model_flux must both be provided together.",
            "Pass both model_time= and model_flux=, or leave both as None.",
        )
    mt = as_1d(model_time, "model_time", min_len=2) if model_time is not None else None
    mf = as_1d(model_flux, "model_flux", min_len=2, allow_nan=True) if model_flux is not None else None
    if mt is not None and mf is not None:
        same_length(model_time=mt, model_flux=mf)
    t_unit = text_arg(time_unit, "time_unit")
    if flux_label is not None:
        flux_label = text_arg(flux_label, "flux_label")
    if title is not None:
        text_arg(title, "title")
    height = as_float(height_mm, "height_mm", positive=True)
    win_h = as_float(window_hours, "window_hours", positive=True) if window_hours is not None else None
    bin_min = as_float(bin_minutes, "bin_minutes", positive=True) if bin_minutes is not None else None
    for flag, flag_name in ((fit_transit, "fit_transit"), (residuals, "residuals")):
        if not isinstance(flag, (bool, np.bool_)):
            fail(f"{flag_name} must be True or False.", f"Pass {flag_name}=True or {flag_name}=False.")
    do_fit, do_resid = bool(fit_transit), bool(residuals)
    ld = as_pairs([limb_darkening], "limb_darkening", second=float)[0]
    day_unit = text_arg(time_unit, "time_unit").upper() in {"MJD", "BJD", "JD", "HJD", "BTJD", "DAYS", "DAY", "D"}
    if (win_h is not None or bin_min is not None or do_fit or do_resid) and (per is None or not day_unit or mag_mode):
        fail(
            "window_hours, bin_minutes, fit_transit and residuals describe a transit in a flux light curve "
            "folded on a period in days.",
            "Pass period= (days), a day-based time_unit such as 'BJD' or 'BTJD', and is_mag=False.",
        )
    if do_fit and mt is not None:
        fail("fit_transit=True draws its own model; model_time/model_flux would be a second one.",
             "Pass either fit_transit=True or model_time= and model_flux=, not both.")
    if do_resid and not do_fit and mt is None:
        fail("residuals=True needs a model to subtract.", "Pass fit_transit=True or model_time= and model_flux=.")

    ok = np.isfinite(f)
    if not ok.any():
        fail("flux contains no finite observations.", "Pass measured flux or magnitude values.")
    f_ok = f[ok]
    n_obs = int(ok.sum())
    f_min, f_max = float(np.min(f_ok)), float(np.max(f_ok))
    amp = f_max - f_min

    # Phase folding or time offset
    phase_arr: np.ndarray | None = None
    t_offset = 0.0
    if per is not None:
        x_plot = ((t - epoch) / per + 0.5) % 1.0 - 0.5
        phase_arr = x_plot.copy()
        if mt is not None and mf is not None:
            mx_raw = ((mt - epoch) / per + 0.5) % 1.0 - 0.5
            order_m = np.argsort(mx_raw)
            mx_plot, my_plot = mx_raw[order_m], mf[order_m]
        else:
            mx_plot = my_plot = None
        x_lbl = "Orbital phase (cycles)"
    else:
        t_lo = float(np.min(t))
        t_span = float(np.max(t) - t_lo)
        if abs(t_lo) >= 10000.0 and t_span > 0.0 and t_span < 0.05 * abs(t_lo):
            t_offset = float(math.floor(t_lo / 1000.0) * 1000.0)
            x_plot = t - t_offset
            mx_plot = (mt - t_offset) if mt is not None else None
            my_plot = mf
            x_lbl = f"Time − {int(t_offset)} ({t_unit})"
        else:
            x_plot = t
            mx_plot, my_plot = mt, mf
            x_lbl = f"Time ({t_unit})"

    if flux_label is not None:
        y_lbl = flux_label if _has_unit_parens(flux_label) or not mag_mode else f"{flux_label} (mag)"
    else:
        y_lbl = "Magnitude (mag)" if mag_mode else "Relative flux"

    # Compute transit depth for flux curves when a dip exists below upper baseline
    transit_depth_pct: float | None = None
    if not mag_mode:
        baseline = float(np.percentile(f_ok, 80))
        if baseline > 0.0 and f_min < baseline:
            depth = (baseline - f_min) / baseline
            if depth > 1e-5:
                transit_depth_pct = 100.0 * depth

    period_unit = "d" if day_unit else t_unit

    # Transit view: hours from mid-transit, optional binning, fitted model and residuals.
    transit_view = win_h is not None or bin_min is not None or do_fit or do_resid
    fit: dict[str, float] | None = None
    tv: dict[str, Any] = {}
    if transit_view and per is not None and phase_arr is not None:
        dt = phase_arr[ok] * per
        f_t = f[ok]
        if do_fit:
            sig = fe[ok] if fe is not None else np.full(len(f_t), float(np.std(f_t)))
            fit, model_at = _fit_transit(dt, f_t, sig, per, ld)
            dt = dt - fit["t_mid"]
            half = win_h if win_h is not None else 24.0 * float(np.max(np.abs(dt)))
            grid_d = np.linspace(-half, half, 721) / 24.0
            mod_x = grid_d * 24.0
            mod_y = fit["baseline"] * transit_model(grid_d, period=per, rp_rs=fit["rp_rs"], a_rs=fit["a_rs"], b=fit["b"], limb_darkening=ld)
            transit_depth_pct = 100.0 * (1.0 - float(transit_model(np.array([0.0]), period=per, rp_rs=fit["rp_rs"], a_rs=fit["a_rs"], b=fit["b"], limb_darkening=ld)[0]))
        elif mx_plot is not None and my_plot is not None:
            mod_x, mod_y = mx_plot * per * 24.0, my_plot
            model_at = np.interp(dt * 24.0, mod_x, mod_y)
        else:
            mod_x = mod_y = model_at = None
        x_h = dt * 24.0
        half = win_h if win_h is not None else float(np.max(np.abs(x_h)))
        inside = np.abs(x_h) <= half
        if mod_x is not None:
            keep_m = np.abs(mod_x) <= half
            mod_x, mod_y = mod_x[keep_m], mod_y[keep_m]
        tv = {"x": x_h[inside], "f": f_t[inside], "e": fe[ok][inside] if fe is not None else None, "half": half,
              "mod_x": mod_x, "mod_y": mod_y,
              "res": (f_t - model_at)[inside] * 1e3 if (do_resid and model_at is not None) else None}
        if bin_min is not None:
            edges = np.arange(-half, half + 1e-9, bin_min / 60.0)
            tv["bins"] = _bin_series(tv["x"], tv["f"], edges)
            if tv["res"] is not None:
                tv["res_bins"] = _bin_series(tv["x"], tv["res"], edges)

    fact_list: list[Fact] = [
        Fact("n_obs", n_obs, method="finite photometric observations"),
        Fact(
            "amplitude",
            round(amp, 4),
            "mag" if mag_mode else "",
            method="peak-to-trough range of observations",
        ),
    ]
    if transit_depth_pct is not None:
        fact_list.append(
            Fact(
                "transit_depth",
                round(transit_depth_pct, 3),
                "%",
                method=(
                    "depth at mid-transit of the fitted quadratic limb-darkened model"
                    if fit is not None
                    else "fractional drop from 80th-percentile baseline to minimum flux"
                ),
            )
        )
    if per is not None:
        fact_list.append(Fact("period", round(per, 5), period_unit, method="phase-folding period"))
    if fit is not None:
        fact_list.append(Fact("rp_rs", round(fit["rp_rs"], 4), method="fitted planet-to-star radius ratio"))
        fact_list.append(
            Fact("transit_duration", round(24.0 * fit["t14"], 2), "h", method="first to fourth contact of the fitted model")
        )

    def _draw_transit(ax: Axes, m: MatterCtx) -> None:
        clean_axes(ax, m, grid_x=False, grid_y=True)
        narrow = m.width_em < NARROW_EM
        ink, muted, acc = m.theme.ink, m.theme.muted, m.accent(0)
        half = tv["half"]
        binned = tv.get("bins")
        if binned is not None:
            ax.scatter(tv["x"], tv["f"], s=m.area(2.2), color=muted, alpha=0.30, edgecolors="none", zorder=2, rasterized=True)
            ax.errorbar(binned[0], binned[1], yerr=binned[2], fmt="o", color=ink, ecolor=ink, ms=m.ms(2.4),
                        elinewidth=m.lw(0.6), capsize=0, zorder=4)
        elif tv["e"] is not None:
            ax.errorbar(tv["x"], tv["f"], yerr=tv["e"], fmt="o", color=ink, ecolor=muted, ms=m.ms(2.4),
                        elinewidth=m.lw(0.6), capsize=0, alpha=0.85, zorder=3)
        else:
            ax.scatter(tv["x"], tv["f"], s=m.area(8.0), color=ink, edgecolors="none", alpha=0.85, zorder=3)
        if tv["mod_x"] is not None:
            ax.plot(tv["mod_x"], tv["mod_y"], color=acc, lw=m.lw(1.5), zorder=5)

        ax.set_xlim(-half, half)
        step = 1.0 if half <= (3.0 if narrow else 5.0) else 2.0 if half <= 10.0 else None

        loc = MultipleLocator(step) if step else MaxNLocator(5, integer=True)
        x_ticks = [v for v in loc.tick_values(-half, half) if abs(v) <= half + 1e-9]
        ax.set_xticks(x_ticks)
        lo_q, hi_q = np.percentile(tv["f"], [0.5, 99.5])
        ys = [np.array([lo_q, hi_q])]
        if binned is not None and len(binned[0]):
            ys.append(binned[1] - binned[2])
            ys.append(binned[1] + binned[2])
        if tv["mod_y"] is not None:
            ys.append(tv["mod_y"])
        all_y = np.concatenate(ys)
        ylo, yhi = float(np.min(all_y)), float(np.max(all_y))
        ypad = 0.08 * (yhi - ylo) if yhi > ylo else 1e-3
        ax.set_ylim(ylo - ypad, yhi + ypad)
        ax.yaxis.set_major_locator(MaxNLocator(4 if narrow else 5))
        ax.set_xlabel("Time from mid-transit (h)", fontsize=m.label_pt)
        ax.set_ylabel(_astro_text(y_lbl), fontsize=m.label_pt)

        if tv["res"] is not None:
            # Residual strip under the light curve; the x label stays on the main axes, moved
            # below the strip, so the audit still reads one labelled x axis.
            gap, strip = 0.05, 0.27
            rax = ax.inset_axes([0.0, -(gap + strip), 1.0, strip])
            clean_axes(rax, m, grid_x=False, grid_y=False)
            rax.axhline(0.0, color=acc, lw=m.lw(1.0), zorder=3)
            rb = tv.get("res_bins")
            if rb is not None:
                rax.scatter(tv["x"], tv["res"], s=m.area(2.2), color=muted, alpha=0.30, edgecolors="none", zorder=2, rasterized=True)
                rax.errorbar(rb[0], rb[1], yerr=rb[2], fmt="o", color=ink, ecolor=ink, ms=m.ms(2.0),
                             elinewidth=m.lw(0.6), capsize=0, zorder=4)
                r_span = float(np.max(np.abs(rb[1]) + rb[2])) if len(rb[0]) else 1.0
                r_span = max(r_span, float(np.percentile(np.abs(tv["res"]), 90)))
            else:
                rax.scatter(tv["x"], tv["res"], s=m.area(6.0), color=ink, edgecolors="none", alpha=0.8, zorder=3)
                r_span = float(np.max(np.abs(tv["res"])))
            r_tick = nice_number(0.8 * r_span)
            rax.set_ylim(-1.6 * r_tick, 1.6 * r_tick)
            rax.set_yticks([-r_tick, 0.0, r_tick])
            rax.set_yticklabels([_fmt_num(-r_tick), "0", _fmt_num(r_tick)])
            rax.set_xlim(-half, half)
            rax.set_xticks(x_ticks)
            rax.set_ylabel("Resid. (ppt)", fontsize=m.tick_pt, color=ink)
            ax.tick_params(labelbottom=False)
            # The x label stays on the main axes but sits under the strip; both y labels
            # share one x so they read as one column.
            main_ticks = ax.yaxis.get_major_formatter().format_ticks(list(ax.get_yticks()))
            tick_w = max(m.text_mm(t, m.tick_pt) for t in [*main_ticks, *(lb.get_text() for lb in rax.get_yticklabels())])
            tick_h = m.tick_pt * PT_TO_MM * 1.25
            for _ in range(3):
                m.refit(ax)
                w_mm, h_mm = m.axes_mm(ax)
                pad_mm = tick_h * 0.6
                ax.xaxis.set_label_coords(0.5, -(gap + strip) - (tick_h + 1.5 * pad_mm) / max(h_mm, 1e-6))
                ax.xaxis.label.set_va("top")
                y_at = -(tick_w + 2.0 * pad_mm) / max(w_mm, 1e-6)
                ax.yaxis.set_label_coords(y_at, 0.5)
                rax.yaxis.set_label_coords(y_at, 0.5)
            return
        m.refit(ax)

    def _draw(ax: Axes, m: MatterCtx) -> None:
        if transit_view:
            _draw_transit(ax, m)
            return
        clean_axes(ax, m, grid_x=False, grid_y=True)
        narrow = m.width_em < NARROW_EM
        obs_col = m.accent(0)
        mod_col = m.accent(1)

        if fe is not None:
            ax.errorbar(
                x_plot[ok],
                f[ok],
                yerr=fe[ok],
                fmt="o",
                color=obs_col,
                ecolor=obs_col,
                ms=m.ms(3.0),
                elinewidth=m.lw(0.7),
                capsize=m.ms(1.4),
                alpha=0.82,
                zorder=3,
            )
        else:
            ax.scatter(
                x_plot[ok],
                f[ok],
                s=m.area(11.0),
                color=obs_col,
                edgecolors="none",
                alpha=0.85,
                zorder=3,
            )

        if mx_plot is not None and my_plot is not None:
            ax.plot(mx_plot, my_plot, color=mod_col, lw=m.lw(1.4), zorder=5)

        if per is not None:
            ax.set_xlim(-0.52, 0.52)
            ax.set_xticks([-0.5, -0.25, 0.0, 0.25, 0.5] if not narrow else [-0.5, 0.0, 0.5])
        else:
            x_span = float(np.max(x_plot) - np.min(x_plot)) or 1.0
            ax.set_xlim(float(np.min(x_plot)) - 0.03 * x_span, float(np.max(x_plot)) + 0.03 * x_span)
            ax.xaxis.set_major_locator(MaxNLocator(4 if narrow else 5))

        y_vals = [f_ok]
        if fe is not None:
            fe_ok = fe[ok]
            finite_err = np.where(np.isfinite(fe_ok), fe_ok, 0.0)
            y_vals.extend([f_ok - finite_err, f_ok + finite_err])
        if my_plot is not None and np.isfinite(my_plot).any():
            y_vals.append(my_plot[np.isfinite(my_plot)])
        all_y = np.concatenate(y_vals)
        ylo, yhi = float(np.min(all_y)), float(np.max(all_y))
        ypad = 0.10 * (yhi - ylo) if yhi > ylo else 0.1 * max(abs(yhi), 1.0)
        if mag_mode:
            ax.set_ylim(yhi + ypad, ylo - ypad)  # brighter (smaller mag) at top
        else:
            ax.set_ylim(ylo - ypad, yhi + ypad)

        ax.yaxis.set_major_locator(MaxNLocator(4 if narrow else 5))
        ax.set_xlabel(_astro_text(x_lbl), fontsize=m.label_pt)
        ax.set_ylabel(_astro_text(y_lbl), fontsize=m.label_pt)
        m.refit(ax)

    parts = []
    if transit_view:
        if bin_min is not None:
            parts += ["grey: all points", f"dots: {bin_min:g}-min means"]
        if tv.get("mod_x") is not None:
            parts.append("line: limb-darkened fit" if fit is not None else "line: model")
    else:
        parts.append("points ±1σ" if fe is not None else "points: observations")
        if mx_plot is not None:
            parts.append("line: model")
        if per is not None:
            parts.append(f"folded at P = {per:.4g} {period_unit}")
        if mag_mode:
            parts.append("brighter up")
    note = "; ".join(parts) or "observations"

    data = {
        "time": t,
        "flux": f,
        "flux_err": fe,
        "is_mag": mag_mode,
        "period": per,
        "t0": epoch,
        "phase": phase_arr,
        "amplitude": amp,
        "transit_depth": transit_depth_pct,
        "n_obs": n_obs,
        "time_unit": t_unit,
        "flux_label": y_lbl,
        "window_hours": win_h,
        "bin_minutes": bin_min,
        "transit_fit": dict(fit) if fit is not None else None,
    }
    return matter_panel(
        "light_curve",
        _draw,
        title=title or ("Phase-folded light curve" if per is not None else "Light curve"),
        label="Magnitude" if mag_mode else "Flux",
        unit="mag" if mag_mode else None,
        height_mm=height,
        describe=f"{'Phase-folded ' if per is not None else ''}light curve ({n_obs} observations)",
        facts=fact_list,
        measure_note=note,
        data=data,
    )


# --------------------------------------------------------------------------- #
# 2. astro_spectrum
# --------------------------------------------------------------------------- #


def _example_astro_spectrum() -> dict[str, Any]:
    """Synthetic optical emission-line galaxy spectrum at z = 0.12 (observed frame)."""
    rng = np.random.default_rng(17)
    z = 0.12
    lam = np.linspace(5100.0, 7700.0, 520)
    cont = 1.6e-17 * (lam / 6000.0) ** (-0.6)
    # Rest-frame lines redshifted to observed frame
    emission = [
        (4861.33, 3.2e-17, 14.0),  # Hbeta
        (4958.91, 2.4e-17, 13.0),  # [O III] 4959
        (5006.84, 7.2e-17, 13.0),  # [O III] 5007
        (6562.80, 9.6e-17, 16.0),  # Halpha
        (6583.45, 2.8e-17, 15.0),  # [N II]
    ]
    model = cont.copy()
    for l0, amp, sig in emission:
        lc = l0 * (1.0 + z)
        model = model + amp * np.exp(-0.5 * ((lam - lc) / sig) ** 2)
    err = 0.25e-17 * np.ones_like(lam)
    flux = model + rng.normal(0.0, err)
    # Scale to 10^-17 units for clean tick numbers
    scale = 1e17
    return {
        "wavelength": np.round(lam, 2).tolist(),
        "flux": np.round(flux * scale, 4).tolist(),
        "flux_err": np.round(err * scale, 4).tolist(),
        "redshift": z,
        "frame": "observed",
        "lines": ["Hβ", "[O III]", "Hα"],
        "continuum": np.round(cont * scale, 4).tolist(),
        "model_flux": np.round(model * scale, 4).tolist(),
        "wavelength_unit": "Å",
        "flux_unit": "10^-17 erg s^-1 cm^-2 Å^-1",
        "title": "Star-forming galaxy emission spectrum (z = 0.12)",
    }


def _resolve_astro_lines(
    lines: Any,
    rng: tuple[float, float],
    z: float,
    frame: str | None,
) -> list[tuple[float, str]]:
    if lines is None:
        return []
    if isinstance(lines, (str, bytes)) or not isinstance(lines, Sequence):
        fail(
            "lines must be a list of line names (e.g. ['Hβ', '[O III]', 'Hα']) or (wavelength, label) pairs.",
            "Pass lines=['Hα', 'Hβ'] or lines=[(6562.8, 'Hα')].",
        )
    out: list[tuple[float, str]] = []
    shift = (1.0 + z) if (frame != "rest" and z > 0.0) else 1.0
    lo, hi = rng
    for i, item in enumerate(lines):
        if isinstance(item, str):
            name = item.strip()
            if name not in ASTRO_LINES_ANGSTROM:
                fail(
                    f"lines[{i}]={item!r} is not a built-in spectral line name.",
                    f"Pass a (wavelength, label) pair or one of: {', '.join(ASTRO_LINES_ANGSTROM)}.",
                )
            pos = ASTRO_LINES_ANGSTROM[name] * shift
            if lo <= pos <= hi:
                out.append((pos, name))
        else:
            if isinstance(item, (str, bytes)) or not isinstance(item, Sequence) or len(item) != 2:
                fail(
                    f"lines[{i}] must be a line name or (wavelength, label) pair, got {item!r}.",
                    "Pass lines=[(4861.3, 'Hβ'), (5006.8, '[O III]')] or ['Hβ', '[O III]'].",
                )
            raw_pos = as_float(item[0], f"lines[{i}] wavelength")
            lbl = text_arg(item[1], f"lines[{i}] label")
            if lo <= raw_pos <= hi:
                out.append((raw_pos, lbl))
            elif shift != 1.0 and lo <= raw_pos * shift <= hi:
                out.append((raw_pos * shift, lbl))
            else:
                fail(
                    f"lines[{i}] ({lbl!r} at {raw_pos:g}) lies outside the spectrum range {lo:g} to {hi:g}.",
                    "Drop lines outside the plotted wavelength range or check redshift/frame.",
                )
    return out


@matter_kind("astro_spectrum", positional=("wavelength", "flux"), example=_example_astro_spectrum)
def astro_spectrum(
    wavelength: Sequence[float],
    flux: Sequence[float],
    *,
    flux_err: Sequence[float] | None = None,
    redshift: float = 0.0,
    frame: str | None = "observed",
    lines: Sequence[tuple[float, str] | str] | None = None,
    continuum: Sequence[float] | None = None,
    model_flux: Sequence[float] | None = None,
    wavelength_unit: str = "Å",
    flux_unit: str = "erg s⁻¹ cm⁻² Å⁻¹",
    title: str | None = None,
    height_mm: float = 64.0,
    rest_axis: bool = False,
) -> Any:
    """1-D astronomical spectrum with non-overlapping spectral-line tags.

    With ``model_flux`` the data are drawn in a quiet neutral and the model in the accent;
    without one the data take the accent. ``rest_axis=True`` (observed frame, ``z > 0``)
    adds a rest-frame wavelength scale along the top.

    Supports rest-frame or redshifted observed-frame wavelengths (``frame="observed"`` or
    ``"rest"``; passing ``frame=None`` when ``redshift > 0`` leaves the frame unstated and
    triggers the ``astro_missing_redshift_frame`` audit warning). ``lines`` accepts either
    built-in line names (``["Lyα", "Hβ", "[O III]", "Hα", "Ca II"]``) or ``(λ, label)``
    pairs. Computes ``redshift``, ``peak_wavelength``, and (when ``continuum`` is given)
    ``line_ew`` facts.
    """
    w = as_1d(wavelength, "wavelength", min_len=3, positive=True)
    f = as_1d(flux, "flux", min_len=3, allow_nan=True)
    fe = as_1d(flux_err, "flux_err", min_len=3, allow_nan=True, positive=True) if flux_err is not None else None
    cont = as_1d(continuum, "continuum", min_len=3, allow_nan=True) if continuum is not None else None
    mod = as_1d(model_flux, "model_flux", min_len=3, allow_nan=True) if model_flux is not None else None
    same_length(wavelength=w, flux=f, flux_err=fe, continuum=cont, model_flux=mod)

    d = np.diff(w)
    if np.all(d < 0):
        order = np.arange(len(w))[::-1]
        w, f = w[order], f[order]
        fe = fe[order] if fe is not None else None
        cont = cont[order] if cont is not None else None
        mod = mod[order] if mod is not None else None
    elif not np.all(d > 0):
        fail("wavelength must increase strictly.", "Sort the spectrum by wavelength and drop duplicates.")

    z = as_float(redshift, "redshift", minimum=0.0)
    if frame is not None:
        frame = one_of(frame.lower().strip() if isinstance(frame, str) else frame, "frame", ("observed", "rest"))
    w_unit = text_arg(wavelength_unit, "wavelength_unit")
    f_unit = text_arg(flux_unit, "flux_unit")
    if title is not None:
        text_arg(title, "title")
    height = as_float(height_mm, "height_mm", positive=True)
    if not isinstance(rest_axis, (bool, np.bool_)):
        fail("rest_axis must be True or False.", "Pass rest_axis=True to add a rest-frame wavelength scale on top.")
    show_rest = bool(rest_axis)
    if show_rest and not (frame == "observed" and z > 0.0):
        fail("rest_axis=True needs an observed-frame spectrum with redshift > 0.",
             'Pass frame="observed" and redshift=z, or drop rest_axis.')

    rng = (float(w[0]), float(w[-1]))
    line_list = _resolve_astro_lines(lines, rng, z, frame)

    ok = np.isfinite(f)
    if not ok.any():
        fail("flux contains no finite values.", "Pass measured spectral flux values.")
    i_peak = int(np.nanargmax(f))
    peak_lam = float(w[i_peak])

    # Compute equivalent width around the strongest marked line (or peak) when continuum is given
    ew_val: float | None = None
    ew_item: str | None = None
    if cont is not None:
        if line_list:
            # Pick the marked line with the largest |F - F_cont| peak
            best_score = -1.0
            best_pos, best_name = line_list[0]
            for pos, name in line_list:
                idx = int(np.argmin(np.abs(w - pos)))
                if np.isfinite(f[idx]) and np.isfinite(cont[idx]):
                    sc = abs(float(f[idx] - cont[idx]))
                    if sc > best_score:
                        best_score, best_pos, best_name = sc, pos, name
            center_lam, ew_item = best_pos, best_name
        else:
            center_lam, ew_item = peak_lam, None
        half_win = max(0.008 * center_lam, 25.0)
        sel = (w >= center_lam - half_win) & (w <= center_lam + half_win) & np.isfinite(f) & np.isfinite(cont) & (np.abs(cont) > 0)
        if int(sel.sum()) >= 3:
            integrand = 1.0 - f[sel] / cont[sel]
            ew_val = _trapz(integrand, w[sel])

    fact_list: list[Fact] = [
        Fact("redshift", round(z, 5), method="stated source redshift" if z > 0 else "rest-frame (z = 0)"),
        Fact("peak_wavelength", round(peak_lam, 2), w_unit, method="maximum observed flux"),
    ]
    if ew_val is not None:
        fact_list.append(
            Fact(
                "line_ew",
                round(ew_val, 2),
                w_unit,
                item=ew_item,
                method="trapezoidal integration of (1 − F/F_cont) dλ",
            )
        )

    if frame == "observed":
        x_lbl = f"Observed wavelength ({w_unit})"
    elif frame == "rest":
        x_lbl = f"Rest-frame wavelength ({w_unit})"
    else:
        x_lbl = f"Wavelength ({w_unit})"
    y_lbl = f"Flux ({f_unit})"

    def _draw(ax: Axes, m: MatterCtx) -> None:
        clean_axes(ax, m, grid_x=False, grid_y=True)
        narrow = m.width_em < NARROW_EM
        # With a model, the model is the subject (accent) and the data a quiet neutral.
        data_col = m.theme.muted if mod is not None else m.accent(0)
        mod_col = m.accent(0)

        if fe is not None:
            ax.fill_between(
                w,
                f - fe,
                f + fe,
                facecolor=data_col,
                edgecolor="none",
                alpha=0.18,
                zorder=2,
            )
        ax.plot(w, f, color=data_col, lw=m.lw(0.7 if mod is not None else 0.95), alpha=0.9, zorder=3)
        if cont is not None:
            ax.plot(w, cont, color=m.theme.ink, lw=m.lw(0.7), ls="--", alpha=0.6, zorder=3)
        if mod is not None:
            ax.plot(w, mod, color=mod_col, lw=m.lw(1.3), zorder=4)

        ax.set_xlim(rng[0], rng[1])
        curves = [f]
        if mod is not None:
            curves.append(mod)
        if cont is not None:
            curves.append(cont)
        all_y = np.concatenate([c[np.isfinite(c)] for c in curves])
        y_lo_data, y_hi_data = float(np.min(all_y)), float(np.max(all_y))
        span_y = (y_hi_data - y_lo_data) or max(abs(y_hi_data), 1.0)
        y_min = y_lo_data - 0.06 * span_y
        y_top = y_hi_data + 0.16 * span_y

        ax.set_ylim(y_min, y_top)
        tick_n = 3 if (narrow or m.scale > 1.2) else 5
        ax.xaxis.set_major_locator(MaxNLocator(tick_n))
        ax.yaxis.set_major_locator(MaxNLocator(tick_n))
        ax.set_xlabel(_astro_text(x_lbl), fontsize=m.label_pt)
        ax.set_ylabel(_astro_text(y_lbl), fontsize=m.label_pt)
        m.refit(ax)

        if show_rest:
            top = ax.secondary_xaxis("top", functions=(lambda lam: lam / (1.0 + z), lambda lam: lam * (1.0 + z)))
            r_lo, r_hi = rng[0] / (1.0 + z), rng[1] / (1.0 + z)
            top.set_xticks([v for v in MaxNLocator(tick_n).tick_values(r_lo, r_hi) if r_lo <= v <= r_hi])
            top.tick_params(colors=m.theme.ink, labelsize=m.tick_pt, length=m.lw(3.0), width=m.lw(m.theme.axis_lw))
            top.spines["top"].set_color(m.theme.axis)
            top.spines["top"].set_linewidth(m.lw(m.theme.axis_lw))
            top.set_xlabel(_astro_text(f"Rest wavelength ({w_unit})"), fontsize=m.label_pt, color=m.theme.ink)
            m.refit(ax)

        if line_list:
            tag_col = m.ctx.text_color(mod_col if mod is not None else data_col)
            tags = [PeakTag(pos, name, tag_col) for pos, name in line_list]
            max_y_top = y_lo_data + 2.8 * span_y
            placed = []
            for _ in range(TAG_FIT_ROUNDS):
                placed, reach = place_peak_tags(ax, m, w, curves, tags, (y_min, y_top), rng)
                if reach <= y_top - 0.03 * (y_top - y_min):
                    break
                next_top = reach + 0.06 * (y_top - y_min)
                if next_top >= max_y_top:
                    y_top = max_y_top
                    placed, _ = place_peak_tags(ax, m, w, curves, tags, (y_min, y_top), rng)
                    break
                y_top = next_top
            ax.set_ylim(y_min, y_top)
            y_span_final = max(y_top - y_min, 1e-12)
            for pl in placed:
                line_end = pl.y0 - 0.015 * y_span_final
                if line_end > y_min:
                    ax.plot(
                        [pl.tag.pos, pl.tag.pos],
                        [y_min, line_end],
                        color=m.theme.grid,
                        lw=m.lw(0.6),
                        ls=":",
                        zorder=1,
                    )
                ax.text(
                    pl.tag.pos,
                    pl.y0,
                    _astro_text(pl.tag.text),
                    ha="center",
                    va="bottom",
                    rotation=90 if pl.vertical else 0,
                    fontsize=m.annot_pt,
                    fontweight="bold",
                    color=tag_col,
                    zorder=6,
                )

    note_parts = []
    if show_rest:
        pass  # both frames are on the axes
    elif frame is not None:
        note_parts.append(f"{frame} frame" + (f" (z = {z:g})" if z > 0 else ""))
    elif z > 0:
        note_parts.append(f"z = {z:g}")
    if fe is not None:
        note_parts.append("band ±1σ")
    if mod is not None:
        note_parts.append("grey: data, line: model")
    if cont is not None:
        note_parts.append("dashed: continuum")
    note = "; ".join(note_parts) if note_parts else "1-D spectrum"

    data = {
        "wavelength": w,
        "flux": f,
        "flux_err": fe,
        "continuum": cont,
        "model_flux": mod,
        "redshift": z,
        "frame": frame,
        "lines": line_list,
        "wavelength_unit": w_unit,
        "flux_unit": f_unit,
        "peak_wavelength": peak_lam,
        "line_ew": ew_val,
        "rest_axis": show_rest,
    }
    return matter_panel(
        "astro_spectrum",
        _draw,
        title=title or "Astronomical spectrum",
        label="Flux density",
        height_mm=height,
        describe=f"Astronomical spectrum ({w[0]:.1f}–{w[-1]:.1f} {w_unit}, z = {z:g})",
        facts=fact_list,
        measure_note=note,
        data=data,
    )


# --------------------------------------------------------------------------- #
# 3. hr_diagram
# --------------------------------------------------------------------------- #


def _example_hr_diagram() -> dict[str, Any]:
    """Synthetic Gaia open-cluster colour–magnitude diagram (BP − RP vs M_G) with isochrones."""
    rng = np.random.default_rng(23)
    # Main sequence stars
    ms_c = rng.uniform(0.15, 2.35, 140)
    ms_m = 1.6 + 3.6 * ms_c + 0.35 * ms_c**2 + rng.normal(0.0, 0.24, 140)
    # Red giant branch & red clump
    rg_c = rng.uniform(1.10, 1.95, 38)
    rg_m = 2.4 - 2.3 * (rg_c - 1.10) + rng.normal(0.0, 0.22, 38)
    # A few white dwarfs
    wd_c = rng.uniform(-0.15, 0.35, 10)
    wd_m = 11.4 + 2.2 * wd_c + rng.normal(0.0, 0.25, 10)

    col = np.concatenate([ms_c, rg_c, wd_c])
    mag = np.concatenate([ms_m, rg_m, wd_m])

    # Two synthetic isochrone tracks
    c_young = np.linspace(0.10, 2.30, 40)
    m_young = 1.5 + 3.55 * c_young + 0.33 * c_young**2
    c_old = np.concatenate([np.linspace(0.68, 2.30, 26)[::-1], np.array([0.72, 0.92, 1.18, 1.48, 1.85])])
    m_old = np.concatenate([
        (1.65 + 3.62 * np.linspace(0.68, 2.30, 26)[::-1] + 0.35 * np.linspace(0.68, 2.30, 26)[::-1] ** 2),
        np.array([3.2, 2.7, 1.9, 1.1, 0.3]),
    ])
    return {
        "color_or_teff": np.round(col, 4).tolist(),
        "mag_or_lum": np.round(mag, 4).tolist(),
        "mode": "cmd",
        "teff": False,
        "isochrones": {
            "100 Myr": (np.round(c_young, 4).tolist(), np.round(m_young, 4).tolist()),
            "2 Gyr": (np.round(c_old, 4).tolist(), np.round(m_old, 4).tolist()),
        },
        "labels": [(0.82, 4.83, "Sun"), (1.55, 1.1, "Red giants")],
        "color_label": "BP − RP",
        "mag_label": "M_G",
        "title": "Gaia colour–magnitude diagram of an open cluster",
    }


def _parse_isochrones(raw: Any) -> list[tuple[str, np.ndarray, np.ndarray]]:
    if raw is None:
        return []
    out: list[tuple[str, np.ndarray, np.ndarray]] = []
    if isinstance(raw, Mapping):
        for name, pair in raw.items():
            lbl = text_arg(name, "isochrone name")
            if isinstance(pair, (str, bytes)) or not isinstance(pair, Sequence) or len(pair) != 2:
                fail(
                    f"isochrones[{lbl!r}] must be an (x, y) pair of arrays.",
                    "Pass isochrones={'1 Gyr': (colors, mags)}.",
                )
            ix = as_1d(pair[0], f"isochrones[{lbl!r}] x", min_len=2, allow_nan=True)
            iy = as_1d(pair[1], f"isochrones[{lbl!r}] y", min_len=2, allow_nan=True)
            same_length(x=ix, y=iy)
            out.append((lbl, ix, iy))
        return out
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        fail(
            "isochrones must be a dict {label: (x, y)} or sequence of (label, x, y) / {'label', 'x', 'y'}.",
            "Pass isochrones={'1 Gyr': (color_iso, mag_iso)}.",
        )
    for i, item in enumerate(raw):
        if isinstance(item, Mapping):
            lbl = text_arg(item.get("label", f"Track {i + 1}"), f"isochrones[{i}].label")
            ix = as_1d(item.get("x"), f"isochrones[{i}].x", min_len=2, allow_nan=True)
            iy = as_1d(item.get("y"), f"isochrones[{i}].y", min_len=2, allow_nan=True)
        elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)) and len(item) == 3:
            lbl = text_arg(item[0], f"isochrones[{i}] label")
            ix = as_1d(item[1], f"isochrones[{i}] x", min_len=2, allow_nan=True)
            iy = as_1d(item[2], f"isochrones[{i}] y", min_len=2, allow_nan=True)
        else:
            fail(f"isochrones[{i}] has unsupported format.", "Pass isochrones={'1 Gyr': (x, y)}.")
        same_length(x=ix, y=iy)
        out.append((lbl, ix, iy))
    return out


_MAG_HINT_RE = re.compile(r"\bmag(?:nitude)?s?\b|\bM_?[A-Za-z0-9]+\b|\bm_?[A-Za-z0-9]+\b", re.IGNORECASE)


@matter_kind("hr_diagram", positional=("color_or_teff", "mag_or_lum"), example=_example_hr_diagram)
def hr_diagram(
    color_or_teff: Sequence[float],
    mag_or_lum: Sequence[float],
    *,
    mode: str = "cmd",
    teff: bool = False,
    isochrones: Mapping[str, tuple[Sequence[float], Sequence[float]]] | Sequence[Any] | None = None,
    labels: Sequence[tuple[float, float, str]] | None = None,
    color_label: str = "BP − RP",
    mag_label: str = "M_G",
    title: str | None = None,
    height_mm: float = 68.0,
    highlight: str | None = None,
    label_isochrones: bool = True,
    label_marker: bool = True,
) -> Any:
    """Colour–magnitude (CMD) or Hertzsprung–Russell (H–R) diagram.

    Each isochrone is labelled with its name at its bright end (``label_isochrones``).
    ``highlight="4.0 Gyr"`` names the track the claim is about: it takes the accent and
    the stars and the other tracks turn neutral. ``labels`` mark points with a star
    symbol; ``label_marker=False`` drops the symbol, for naming a region such as
    "Red clump" where it sits.

    Enforces an inverted magnitude axis (brighter stars at the top) in ``mode="cmd"`` (or
    whenever ``mag_label`` names a magnitude) and an inverted temperature axis (hotter
    stars to the left) when ``teff=True`` or ``mode="hr"``. Overlays optional isochrones
    or evolutionary tracks and computes ``n_stars``, ``brightest_mag``, and ``median_color``
    (or ``median_teff``) facts.
    """
    x = as_1d(color_or_teff, "color_or_teff", min_len=2, allow_nan=True)
    y = as_1d(mag_or_lum, "mag_or_lum", min_len=2, allow_nan=True)
    same_length(color_or_teff=x, mag_or_lum=y)
    m_mode = one_of(mode.lower().strip() if isinstance(mode, str) else mode, "mode", ("cmd", "hr"))
    if not isinstance(teff, (bool, np.bool_)):
        fail("teff must be True or False.", "Pass teff=True when the x axis is effective temperature (K).")
    is_teff = bool(teff) or (m_mode == "hr")
    c_lbl_raw = text_arg(color_label, "color_label")
    m_lbl_raw = text_arg(mag_label, "mag_label")
    if title is not None:
        text_arg(title, "title")
    height = as_float(height_mm, "height_mm", positive=True)
    iso_list = _parse_isochrones(isochrones)
    lbl_list = _parse_xy_labels(labels, "labels")
    for flag, flag_name in ((label_isochrones, "label_isochrones"), (label_marker, "label_marker")):
        if not isinstance(flag, (bool, np.bool_)):
            fail(f"{flag_name} must be True or False.", f"Pass {flag_name}=True or {flag_name}=False.")
    if highlight is not None and highlight not in [name for name, _, _ in iso_list]:
        fail(
            f"highlight={highlight!r} names no isochrone.",
            f"Pass one of: {', '.join(name for name, _, _ in iso_list) or '(no isochrones given)'}.",
        )

    ok = np.isfinite(x) & np.isfinite(y)
    if not ok.any():
        fail("color_or_teff and mag_or_lum have no finite star pairs.", "Pass finite colour/Teff and magnitude/luminosity pairs.")
    x_ok, y_ok = x[ok], y[ok]
    if is_teff and np.any(x_ok <= 0):
        fail("Effective temperature (teff=True) must be positive.", "Pass temperatures in Kelvin (> 0).")

    # Axis labels with units (prevents missing-unit warnings)
    if is_teff and c_lbl_raw == "BP − RP":
        x_lbl = "T_eff (K)"
    elif is_teff and not _has_unit_parens(c_lbl_raw):
        x_lbl = f"{c_lbl_raw} (K)"
    elif not is_teff and not _has_unit_parens(c_lbl_raw):
        x_lbl = f"{c_lbl_raw} (mag)"
    else:
        x_lbl = c_lbl_raw

    is_mag_y = m_mode == "cmd" or (m_mode == "hr" and m_lbl_raw != "M_G" and bool(_MAG_HINT_RE.search(m_lbl_raw)))
    if m_mode == "hr" and m_lbl_raw == "M_G":
        y_lbl = "Luminosity log(L / L_☉)"
        is_mag_y = False
    elif is_mag_y and not _has_unit_parens(m_lbl_raw):
        y_lbl = f"{m_lbl_raw} (mag)"
    else:
        y_lbl = m_lbl_raw

    n_stars = int(ok.sum())
    brightest = float(np.min(y_ok)) if is_mag_y else float(np.max(y_ok))
    med_x = float(np.median(x_ok))

    fact_list: list[Fact] = [
        Fact("n_stars", n_stars, method="finite stellar measurements"),
        Fact(
            "brightest_mag" if is_mag_y else "brightest_lum",
            round(brightest, 3),
            "mag" if is_mag_y else "dex",
            method="minimum magnitude (brightest star)" if is_mag_y else "maximum luminosity",
        ),
        Fact(
            "median_teff" if is_teff else "median_color",
            round(med_x, 1 if is_teff else 3),
            "K" if is_teff else "mag",
            method="median across plotted stars",
        ),
    ]

    def _draw(ax: Axes, m: MatterCtx) -> None:
        clean_axes(ax, m, grid_x=True, grid_y=True)
        narrow = m.width_em < NARROW_EM
        star_col = m.theme.ink if highlight is not None else m.accent(0)

        ax.scatter(
            x_ok,
            y_ok,
            s=m.area(10.0 if n_stars <= 400 else 6.0),
            color=star_col,
            edgecolors="none",
            alpha=(0.72 if n_stars <= 400 else 0.45) * (0.75 if highlight is not None else 1.0),
            zorder=3,
        )

        iso_styles = ("-", "--", "-.", ":")
        iso_cols: list[str] = []
        for i, (name, ix, iy) in enumerate(iso_list):
            if highlight is None:
                col, lw_i, ls_i = m.accent(i + 1), m.lw(1.3), iso_styles[i % len(iso_styles)]
            elif name == highlight:
                col, lw_i, ls_i = m.accent(0), m.lw(1.6), "-"
            else:
                col, lw_i, ls_i = m.theme.muted, m.lw(1.0), "--"
            iso_cols.append(col)
            ax.plot(ix, iy, color=col, lw=lw_i, ls=ls_i, zorder=6 if name == highlight else 5)

        xs_all = [x_ok] + [ix[np.isfinite(ix)] for _, ix, _ in iso_list]
        ys_all = [y_ok] + [iy[np.isfinite(iy)] for _, _, iy in iso_list]
        xlo, xhi = float(np.min(np.concatenate(xs_all))), float(np.max(np.concatenate(xs_all)))
        ylo, yhi = float(np.min(np.concatenate(ys_all))), float(np.max(np.concatenate(ys_all)))
        xpad = 0.08 * (xhi - xlo) if xhi > xlo else 0.5
        ypad = 0.08 * (yhi - ylo) if yhi > ylo else 0.5

        if is_teff:
            ax.set_xlim(xhi + xpad, max(0.0, xlo - xpad))  # hotter (larger Teff) on left
        else:
            ax.set_xlim(xlo - xpad, xhi + xpad)

        if is_mag_y:
            ax.set_ylim(yhi + ypad, ylo - ypad)  # brighter (smaller mag) at top
        else:
            ax.set_ylim(ylo - ypad, yhi + ypad)

        ax.xaxis.set_major_locator(MaxNLocator(4 if narrow else 5))
        ax.yaxis.set_major_locator(MaxNLocator(4 if narrow else 5))
        ax.set_xlabel(_astro_text(x_lbl), fontsize=m.label_pt)
        ax.set_ylabel(_astro_text(y_lbl), fontsize=m.label_pt)
        m.refit(ax)

        if lbl_list or (label_isochrones and iso_list):
            placer = LabelPlacer(ax, m, pt=m.annot_pt)
            placer.add_points(x_ok, y_ok, r_mm=0.9)
            for _, ix, iy in iso_list:
                placer.add_line(ix, iy, r_mm=0.6)
            if label_isochrones:
                # Name each track at its bright end, where the tracks fan apart.
                for (name, ix, iy), col in zip(iso_list, iso_cols, strict=True):
                    fin = np.isfinite(ix) & np.isfinite(iy)
                    if not fin.any():
                        continue
                    j = int(np.argmin(np.where(fin, iy, np.inf))) if is_mag_y else int(np.argmax(np.where(fin, iy, -np.inf)))
                    spot = placer.place(
                        Label(float(ix[j]), float(iy[j]), _astro_text(name), m.ctx.text_color(col),
                              weight="bold" if name == highlight else "normal", gap_mm=0.8,
                              prefs=("above", "above_right", "right", "above_left", "left", "below", "below_left", "below_right"))
                    )
                    if spot is not None:
                        draw_label(ax, m, spot, m.annot_pt, zorder=8)
            lbl_col = m.theme.ink
            for lx, ly, txt in lbl_list:
                if label_marker:
                    ax.scatter([lx], [ly], s=m.area(22.0), color=lbl_col, marker="*", edgecolors="none", zorder=7)
                spot = placer.place(Label(lx, ly, _astro_text(txt), lbl_col, weight="bold" if label_marker else "normal",
                                          gap_mm=1.2 if label_marker else 0.4))
                if spot is not None:
                    draw_label(ax, m, spot, m.annot_pt, zorder=8)

    note_parts = [f"{n_stars:,} stars"]
    if iso_list and not label_isochrones:
        iso_names = ", ".join(name for name, _, _ in iso_list)
        note_parts.append(f"isochrones: {iso_names}")
    elif iso_list:
        note_parts.append("lines: isochrones")
    if is_mag_y:
        note_parts.append("brighter up")
    if is_teff:
        note_parts.append("hotter left")
    note = "; ".join(note_parts)

    data = {
        "color_or_teff": x,
        "mag_or_lum": y,
        "mode": m_mode,
        "teff": is_teff,
        "is_mag": is_mag_y,
        "n_stars": n_stars,
        "brightest_mag": brightest if is_mag_y else None,
        "median_color": med_x if not is_teff else None,
        "median_teff": med_x if is_teff else None,
        "isochrones": [name for name, _, _ in iso_list],
        "highlight": highlight,
    }
    return matter_panel(
        "hr_diagram",
        _draw,
        title=title or ("Hertzsprung–Russell diagram" if m_mode == "hr" else "Colour–magnitude diagram"),
        label=m_lbl_raw,
        unit="mag" if is_mag_y else None,
        height_mm=height,
        describe=f"{'H–R' if m_mode == 'hr' else 'Colour–magnitude'} diagram ({n_stars} stars)",
        facts=fact_list,
        measure_note=note,
        data=data,
    )


# --------------------------------------------------------------------------- #
# 4. cutout
# --------------------------------------------------------------------------- #


def _example_cutout() -> dict[str, Any]:
    """Synthetic spiral galaxy + companion source cutout (96 × 96 px, 0.25 arcsec/px, ~240× DR)."""
    rng = np.random.default_rng(7)
    n = 96
    yy, xx = np.mgrid[0:n, 0:n]
    cx, cy = 48.0, 48.0
    dx, dy = xx - cx, yy - cy
    # Inclined exponential disk + bright Sérsic core + two subtle spiral arms
    th = math.radians(32.0)
    u = dx * math.cos(th) + dy * math.sin(th)
    v = (-dx * math.sin(th) + dy * math.cos(th)) * 1.45
    r = np.hypot(u, v) + 1e-6
    phi = np.arctan2(v, u)
    core = 240.0 * np.exp(-((r / 4.2) ** 1.2))
    disk = 28.0 * np.exp(-r / 15.0) * (1.0 + 0.45 * np.cos(2.0 * phi - 0.34 * r))
    companion = 42.0 * np.exp(-0.5 * ((xx - 26.0) ** 2 + (yy - 68.0) ** 2) / 2.2**2)
    bg_noise = rng.normal(0.0, 0.85, (n, n))
    img = core + disk + companion + bg_noise
    return {
        "image": np.round(img, 3).tolist(),
        "stretch": "asinh",
        "percentile": (1.0, 99.5),
        "pixel_scale_arcsec": 0.25,
        "beam_arcsec": (1.4, 1.0, 35.0),
        "compass": True,
        "contours": [5.0, 20.0, 80.0],
        "cmap": "magma",
        "unit": "mJy beam^-1",
        "title": "Spiral galaxy continuum cutout",
    }


def _expand_fits(value: Any) -> dict[str, Any] | None:
    """Expand a FITS file path (or ``AstroImage``) into :func:`cutout` keyword arguments."""
    if isinstance(value, AstroImage):
        img = value
    elif isinstance(value, (str, os.PathLike)):
        img = read_fits(value)
    else:
        return None
    out: dict[str, Any] = {"image": np.asarray(img.data)}
    if img.pixel_scale_arcsec is not None:
        out["pixel_scale_arcsec"] = img.pixel_scale_arcsec
    if img.beam_arcsec is not None:
        out["beam_arcsec"] = img.beam_arcsec
    if img.unit is not None:
        out["unit"] = img.unit
    if img.object_name is not None:
        out["title"] = img.object_name
    return out


def _cutout_spec(recorded: dict[str, Any], panel: Any) -> dict[str, Any]:
    """Ensure ``cutout(AstroImage(...))`` stores plain JSONable image arrays without warnings."""
    img_rec = recorded.get("image")
    if isinstance(img_rec, Mapping) and "$repr" in img_rec:
        pdata = getattr(panel, "matter_data", {}) or {}
        if "image" in pdata:
            recorded["image"] = to_jsonable(pdata["image"])
            if recorded.get("pixel_scale_arcsec") is None and pdata.get("pixel_scale_arcsec") is not None:
                recorded["pixel_scale_arcsec"] = pdata["pixel_scale_arcsec"]
            if recorded.get("beam_arcsec") is None and pdata.get("beam_arcsec") is not None:
                recorded["beam_arcsec"] = list(pdata["beam_arcsec"])
            if recorded.get("unit") is None and pdata.get("unit") is not None:
                recorded["unit"] = pdata["unit"]
            panel.issues = [i for i in panel.issues if i.get("rule") != "matter_spec_not_serialisable"]
    return recorded


def _gauss_smooth(arr: np.ndarray, sigma_px: float) -> np.ndarray:
    """Separable Gaussian smoothing (reflecting edges; NaNs filled with the median first)."""
    if sigma_px <= 0.0:
        return arr
    out = np.where(np.isfinite(arr), arr, np.nanmedian(arr)).astype(float)
    half = min(max(int(math.ceil(3.0 * sigma_px)), 1), min(arr.shape) - 1)
    k = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma_px) ** 2)
    k /= k.sum()
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (half, half)
        padded = np.pad(out, pad, mode="reflect")
        out = np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), axis, padded)
    return out


def _apply_stretch(arr: np.ndarray, vmin: float, vmax: float, stretch: str) -> np.ndarray:
    span = max(vmax - vmin, 1e-30)
    u = np.clip((arr - vmin) / span, 0.0, 1.0)
    if stretch == "linear":
        return u
    if stretch == "sqrt":
        return np.sqrt(u)
    if stretch == "log":
        a = 1000.0
        return np.log1p(a * u) / math.log1p(a)
    # asinh (Lupton / DS9 standard with softening a = 0.1)
    a = 0.1
    return np.arcsinh(u / a) / math.asinh(1.0 / a)


def _inverse_stretch(s: float, vmin: float, vmax: float, stretch: str) -> float:
    span = vmax - vmin
    if stretch == "linear":
        u = s
    elif stretch == "sqrt":
        u = s * s
    elif stretch == "log":
        a = 1000.0
        u = math.expm1(s * math.log1p(a)) / a
    else:
        a = 0.1
        u = a * math.sinh(s * math.asinh(1.0 / a))
    return vmin + u * span


def _format_arcsec_bar(arcsec: float) -> str:
    if arcsec >= 60.0 and abs(arcsec % 60.0) < 1e-6:
        return f"{arcsec / 60.0:g}'"
    if arcsec >= 120.0:
        return f"{arcsec / 60.0:.2g}'"
    return f'{arcsec:g}"'


@matter_kind("cutout", positional=("image",), example=_example_cutout, expand=_expand_fits, spec=_cutout_spec)
def cutout(
    image: Any,
    *,
    stretch: str = "asinh",
    percentile: tuple[float, float] = (1.0, 99.5),
    pixel_scale_arcsec: float | None = None,
    beam_arcsec: tuple[float, float, float] | None = None,
    compass: bool = True,
    contours: Sequence[float] | int | None = None,
    cmap: str = "magma",
    unit: str | None = None,
    title: str | None = None,
    height_mm: float = 68.0,
    contour_smooth: float | str | None = "beam",
) -> Any:
    """Astronomical 2-D image cutout with non-linear stretch, angular scale bar, beam & compass.

    Contours are drawn on a Gaussian-smoothed copy of the image so low levels follow the
    source rather than pixel noise: ``contour_smooth="beam"`` (default) smooths with
    σ = beam minor axis / 2.355 (1 px when no beam is known), a number is σ in pixels,
    and ``None`` or ``0`` contours the raw pixels.

    Accepts a 2-D NumPy array, an :class:`~mintmatter.io.fits.AstroImage`, or a path to a
    FITS file. Applies ``stretch`` (``"asinh"``, ``"log"``, ``"sqrt"``, or ``"linear"``)
    between ``percentile`` limits, renders an angular scale bar when ``pixel_scale_arcsec``
    is known, optional restoring beam ellipse (``(bmaj, bmin, bpa_deg)``), North/East
    compass, optional contours, and a calibrated colour bar. Computes ``peak_snr``,
    ``dynamic_range``, and (when calibrated) ``fov_arcsec`` facts.
    """
    cm = _check_cmap(cmap)
    st = one_of(stretch.lower().strip() if isinstance(stretch, str) else stretch, "stretch", ("asinh", "log", "sqrt", "linear"))
    p_lo, p_hi = as_range(percentile, "percentile")
    if p_lo < 0.0 or p_hi > 100.0:
        fail(f"percentile=({p_lo:g}, {p_hi:g}) must lie in [0, 100].", "Pass percentile=(1.0, 99.5).")
    if not isinstance(compass, (bool, np.bool_)):
        fail("compass must be True or False.", "Pass compass=True or False.")
    show_compass = bool(compass)

    if isinstance(image, AstroImage):
        raw_arr = image.data
        if pixel_scale_arcsec is None:
            pixel_scale_arcsec = image.pixel_scale_arcsec
        if beam_arcsec is None:
            beam_arcsec = image.beam_arcsec
        if unit is None:
            unit = image.unit
        if title is None and image.object_name:
            title = image.object_name
    elif isinstance(image, (str, os.PathLike)):
        astro_img = read_fits(image)
        raw_arr = astro_img.data
        if pixel_scale_arcsec is None:
            pixel_scale_arcsec = astro_img.pixel_scale_arcsec
        if beam_arcsec is None:
            beam_arcsec = astro_img.beam_arcsec
        if unit is None:
            unit = astro_img.unit
        if title is None and astro_img.object_name:
            title = astro_img.object_name
    else:
        raw_arr = image

    arr = as_2d(raw_arr, "image", min_shape=(8, 8), allow_nan=True)
    px_arcsec = as_float(pixel_scale_arcsec, "pixel_scale_arcsec", positive=True) if pixel_scale_arcsec is not None else None
    beam: tuple[float, float, float] | None = None
    if beam_arcsec is not None:
        if isinstance(beam_arcsec, (str, bytes)) or not isinstance(beam_arcsec, Sequence) or len(beam_arcsec) != 3:
            fail("beam_arcsec must be (bmaj, bmin, bpa_deg).", "Pass beam_arcsec=(1.2, 0.9, 30.0) in arcsec and deg.")
        bmaj = as_float(beam_arcsec[0], "beam_arcsec bmaj", positive=True)
        bmin = as_float(beam_arcsec[1], "beam_arcsec bmin", positive=True)
        bpa = as_float(beam_arcsec[2], "beam_arcsec bpa")
        beam = (bmaj, bmin, bpa)

    contour_levels: list[float] | None = None
    if contours is not None:
        if isinstance(contours, (int, np.integer)) and not isinstance(contours, bool):
            n_lev = int(contours)
            if n_lev < 1 or n_lev > 20:
                fail(f"contours={n_lev} must be between 1 and 20.", "Pass a small integer or explicit flux levels.")
            fin = arr[np.isfinite(arr)]
            contour_levels = np.linspace(float(np.percentile(fin, 70)), float(np.percentile(fin, 99)), n_lev).tolist()
        elif isinstance(contours, Sequence) and not isinstance(contours, (str, bytes)):
            lv = as_1d(contours, "contours", min_len=1)
            contour_levels = sorted(set(float(v) for v in lv))
        else:
            fail("contours must be an integer count or a sequence of flux levels.", "Pass contours=[5.0, 20.0, 80.0] or contours=4.")

    if unit is not None:
        unit = text_arg(unit, "unit")
    if title is not None:
        text_arg(title, "title")
    height = as_float(height_mm, "height_mm", positive=True)
    if contour_smooth == "beam":
        smooth_px = (beam[1] / px_arcsec / 2.355) if (beam is not None and px_arcsec is not None) else 1.0
    elif contour_smooth is None:
        smooth_px = 0.0
    elif isinstance(contour_smooth, str):
        fail(f"contour_smooth={contour_smooth!r} is not an option.", 'Pass "beam", a σ in pixels, or None.')
    else:
        smooth_px = as_float(contour_smooth, "contour_smooth", minimum=0.0)

    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        fail("image contains no finite pixels.", "Pass an image with finite pixel values.")

    vmin, vmax = (float(v) for v in np.percentile(finite, [p_lo, p_hi]))
    if vmax <= vmin:
        vmin, vmax = float(np.min(finite)), float(np.max(finite))
    if vmax <= vmin:
        vmax = vmin + 1.0

    # Robust sky background & noise estimate (MAD)
    med = float(np.median(finite))
    mad = float(np.median(np.abs(finite - med)))
    sigma_bg = 1.4826 * mad
    if sigma_bg <= 0.0:
        lower_half = finite[finite <= med]
        sigma_bg = float(np.std(lower_half)) if lower_half.size > 1 else float(np.std(finite))
    peak_val = float(np.max(finite))
    peak_snr = (peak_val - med) / sigma_bg if sigma_bg > 0.0 else float("nan")
    # Dynamic range relative to background RMS (invariant to additive sky pedestal)
    dr_floor = max(sigma_bg, 1e-30)
    dynamic_range = max((peak_val - med) / dr_floor, 1.0) if sigma_bg > 0.0 else 1.0

    h, w = arr.shape
    fov_w = w * px_arcsec if px_arcsec is not None else None
    fov_h = h * px_arcsec if px_arcsec is not None else None
    bar_arcsec = nice_number(0.22 * fov_w) if fov_w is not None else None
    bar_px = (bar_arcsec / px_arcsec) if (bar_arcsec is not None and px_arcsec is not None) else None
    bar_text = _format_arcsec_bar(bar_arcsec) if bar_arcsec is not None else None

    fact_list: list[Fact] = []
    if math.isfinite(peak_snr):
        fact_list.append(Fact("peak_snr", round(peak_snr, 1), method="(peak − median) / (1.4826 × MAD)"))
    fact_list.append(Fact("dynamic_range", round(dynamic_range, 1), method="peak above median / background RMS"))
    if fov_w is not None and fov_h is not None and px_arcsec is not None:
        fact_list.append(
            Fact(
                "fov_arcsec",
                round(fov_w, 2),
                "arcsec",
                text=f"Field of view: {fov_w:.3g} × {fov_h:.3g} arcsec ({w} × {h} px at {px_arcsec:.3g} arcsec/px)",
            )
        )

    stretched = _apply_stretch(arr, vmin, vmax, st)
    cb_label = unit or "Intensity (a.u.)"

    def _draw(ax: Axes, m: MatterCtx) -> None:
        ax.set_facecolor(m.theme.background)
        im = ax.imshow(
            stretched,
            origin="lower",
            cmap=cm,
            vmin=0.0,
            vmax=1.0,
            aspect="equal",
            interpolation="nearest",
        )
        if contour_levels is not None:
            ax.contour(
                _gauss_smooth(arr, smooth_px),
                levels=contour_levels,
                colors="#FFFFFF",
                linewidths=m.lw(0.65),
                alpha=0.72,
                origin="lower",
                zorder=4,
            )
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(m.theme.axis)
            sp.set_linewidth(max(m.theme.axis_lw, m.min_lw))

        # Calibrated colorbar placed beside the cutout and refitted cleanly inside the cell
        cax = ax.inset_axes([1.03, 0.08, 0.045, 0.84])
        cbar = ax.figure.colorbar(im, cax=cax)
        cbar.outline.set_edgecolor(m.theme.axis)
        cbar.outline.set_linewidth(max(m.theme.axis_lw, m.min_lw))
        cbar.dividers.set_visible(False)
        tick_pos = [0.0, 0.35, 0.7, 1.0] if m.width_em >= NARROW_EM else [0.0, 0.5, 1.0]
        cbar.set_ticks(tick_pos)
        cbar.set_ticklabels([_fmt_num(_inverse_stretch(tp, vmin, vmax, st)) for tp in tick_pos])
        cbar.ax.tick_params(
            labelsize=m.tick_pt,
            length=m.lw(2.0),
            width=max(m.theme.axis_lw, m.min_lw),
            colors=m.theme.ink,
        )
        cbar.set_label(_astro_text(cb_label), fontsize=m.tick_pt, color=m.theme.ink, labelpad=m.lw(2.0))

        m.refit(ax)
        ax.apply_aspect()
        w_mm, _h_mm = m.axes_mm(ax)
        px_per_mm = w / max(w_mm, 1e-6)
        line_mm = m.annot_pt * PT_TO_MM * 1.2

        # Angular scale bar (bottom-left, origin="lower" -> y near 0)
        if bar_px is not None and bar_text is not None and 0.04 * w <= bar_px <= 0.65 * w:
            pad = 1.4 * px_per_mm
            bar_lw = m.lw(2.2)
            txt_w = m.text_mm(bar_text, m.annot_pt, "bold") * px_per_mm
            back_w = max(bar_px, txt_w) + 2.0 * 0.8 * px_per_mm
            back_h = (line_mm + 0.6 + bar_lw * PT_TO_MM + 1.5) * px_per_mm
            x_b, y_b = pad, pad
            ax.add_patch(
                Rectangle(
                    (x_b, y_b),
                    back_w,
                    back_h,
                    facecolor="#000000",
                    edgecolor="none",
                    alpha=0.58,
                    zorder=5,
                )
            )
            cx_bar = x_b + back_w / 2.0
            y_bar = y_b + 0.8 * px_per_mm + bar_lw * PT_TO_MM * px_per_mm / 2.0
            ax.plot(
                [cx_bar - bar_px / 2.0, cx_bar + bar_px / 2.0],
                [y_bar, y_bar],
                color="#FFFFFF",
                lw=bar_lw,
                solid_capstyle="butt",
                zorder=6,
            )
            ax.text(
                cx_bar,
                y_bar + (bar_lw * PT_TO_MM / 2.0 + 0.5) * px_per_mm,
                bar_text,
                ha="center",
                va="bottom",
                fontsize=m.annot_pt,
                fontweight="bold",
                color="#FFFFFF",
                zorder=7,
            )

        # Restoring beam ellipse (bottom-right)
        if beam is not None and px_arcsec is not None:
            bmaj_px = beam[0] / px_arcsec
            bmin_px = beam[1] / px_arcsec
            bpa_deg = beam[2]
            if 1.5 <= bmaj_px <= 0.35 * min(w, h):
                margin = max(2.2 * px_per_mm, 0.7 * bmaj_px)
                bx, by = w - margin, margin
                ax.add_patch(
                    Ellipse(
                        (bx, by),
                        width=bmin_px,
                        height=bmaj_px,
                        angle=bpa_deg,
                        facecolor="#FFFFFF",
                        edgecolor="#FFFFFF",
                        linewidth=m.lw(0.8),
                        alpha=0.35,
                        zorder=6,
                    )
                )
                ax.add_patch(
                    Ellipse(
                        (bx, by),
                        width=bmin_px,
                        height=bmaj_px,
                        angle=bpa_deg,
                        facecolor="none",
                        edgecolor="#FFFFFF",
                        linewidth=m.lw(0.9),
                        zorder=7,
                    )
                )

        # North-up / East-left compass (top-right, dropped only on very small thumbnails)
        if show_compass and w_mm >= 26.0:
            arm_mm = min(4.0, 0.105 * w_mm)
            arm_px = arm_mm * px_per_mm
            lbl_gap = 0.7 * px_per_mm
            lbl_h_px = m.fine_pt * PT_TO_MM * 1.45 * px_per_mm
            pad_right = 2.4 * px_per_mm
            pad_top = 1.6 * px_per_mm + lbl_h_px + lbl_gap
            # Origin of the L-shaped compass in top-right corner with full margin for 'N'
            ox = w - pad_right
            oy = h - pad_top - arm_px
            ax.annotate(
                "",
                xy=(ox, oy + arm_px),
                xytext=(ox, oy),
                arrowprops={"arrowstyle": "->", "color": "#FFFFFF", "lw": m.lw(0.9), "shrinkA": 0, "shrinkB": 0},
                zorder=7,
            )
            ax.annotate(
                "",
                xy=(ox - arm_px, oy),
                xytext=(ox, oy),
                arrowprops={"arrowstyle": "->", "color": "#FFFFFF", "lw": m.lw(0.9), "shrinkA": 0, "shrinkB": 0},
                zorder=7,
            )
            ax.text(
                ox,
                oy + arm_px + lbl_gap,
                "N",
                ha="center",
                va="bottom",
                fontsize=m.fine_pt,
                fontweight="bold",
                color="#FFFFFF",
                zorder=8,
            )
            ax.text(
                ox - arm_px - lbl_gap,
                oy,
                "E",
                ha="right",
                va="center",
                fontsize=m.fine_pt,
                fontweight="bold",
                color="#FFFFFF",
                zorder=8,
            )

    note_parts = [f"{st} stretch"]
    if beam is not None:
        note_parts.append("ellipse: beam")
    if contour_levels is not None:
        note_parts.append("contours " + ", ".join(_fmt_num(v) for v in contour_levels))
    note = "; ".join(note_parts)

    data = {
        "image": arr,
        "stretch": st,
        "percentile": (p_lo, p_hi),
        "pixel_scale_arcsec": px_arcsec,
        "beam_arcsec": beam,
        "compass": show_compass,
        "cmap": cmap,
        "unit": unit,
        "peak_snr": peak_snr if math.isfinite(peak_snr) else None,
        "dynamic_range": dynamic_range,
        "fov_arcsec": (fov_w, fov_h) if fov_w is not None and fov_h is not None else None,
        "vmin": vmin,
        "vmax": vmax,
        "contour_smooth_px": smooth_px,
    }
    return matter_panel(
        "cutout",
        _draw,
        title=title or "Astronomical cutout",
        label=cb_label,
        height_mm=height,
        describe=f"Astronomical cutout ({w} × {h} px, {st} stretch)",
        facts=fact_list,
        measure_note=note,
        data=data,
    )


# --------------------------------------------------------------------------- #
# 5. sky_map
# --------------------------------------------------------------------------- #


def _example_sky_map() -> dict[str, Any]:
    """Synthetic all-sky equatorial catalog (160 sources with galactic-plane concentration)."""
    rng = np.random.default_rng(101)
    # 110 isotropic all-sky sources + 50 along a tilted band
    ra_iso = rng.uniform(0.0, 360.0, 110)
    dec_iso = np.degrees(np.arcsin(rng.uniform(-0.92, 0.92, 110)))
    ra_band = rng.uniform(40.0, 320.0, 50)
    dec_band = np.clip(28.0 * np.sin(np.radians(ra_band - 90.0)) + rng.normal(0.0, 9.0, 50), -80.0, 80.0)
    ra = np.concatenate([ra_iso, ra_band])
    dec = np.concatenate([dec_iso, dec_band])
    redshift = np.clip(rng.lognormal(-0.8, 0.65, len(ra)), 0.02, 3.5)
    return {
        "ra_deg": np.round(ra, 3).tolist(),
        "dec_deg": np.round(dec, 3).tolist(),
        "values": np.round(redshift, 3).tolist(),
        "frame": "equatorial",
        "projection": "mollweide",
        "density": False,
        "labels": [(187.7, 12.4, "M87"), (10.7, 41.3, "M31")],
        "cmap": "viridis",
        "value_label": "Redshift z",
        "title": "All-sky equatorial source distribution",
    }


def _project_sky(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    *,
    projection: str,
    lon_center_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Project spherical ``(ra_deg, dec_deg)`` to Cartesian ``(x, y)`` with longitude
    increasing to the LEFT (East-left astronomical convention)."""
    lon = np.deg2rad(((np.asarray(ra_deg, float) - lon_center_deg + 180.0) % 360.0) - 180.0)
    lat = np.deg2rad(np.clip(np.asarray(dec_deg, float), -90.0, 90.0))

    if projection == "mollweide":
        # Solve 2*theta + sin(2*theta) = pi * sin(lat) via Newton-Raphson
        theta = lat.copy()
        target = math.pi * np.sin(lat)
        for _ in range(8):
            f_val = 2.0 * theta + np.sin(2.0 * theta) - target
            df = 2.0 + 2.0 * np.cos(2.0 * theta)
            step = np.where(np.abs(df) > 1e-12, f_val / np.where(np.abs(df) > 1e-12, df, 1.0), 0.0)
            theta = np.clip(theta - step, -0.5 * math.pi, 0.5 * math.pi)
        x = -(2.0 * math.sqrt(2.0) / math.pi) * lon * np.cos(theta)
        y = math.sqrt(2.0) * np.sin(theta)
        return x, y

    # Aitoff projection
    half_lon = 0.5 * lon
    cos_lat = np.cos(lat)
    alpha = np.arccos(np.clip(cos_lat * np.cos(half_lon), -1.0, 1.0))
    # np.sinc(u) computes sin(pi*u)/(pi*u), so sinc(alpha/pi) = sin(alpha)/alpha
    sinc_a = np.sinc(alpha / math.pi)
    x = -2.0 * cos_lat * np.sin(half_lon) / sinc_a
    y = np.sin(lat) / sinc_a
    return x, y


def _sky_fraction(ra_deg: np.ndarray, dec_deg: np.ndarray, n_lon: int = 24, n_lat: int = 12) -> float:
    """Fraction of the full 4π sky covered, on an equal-area ``(RA, sin Dec)`` grid."""
    lon = np.mod(ra_deg, 360.0)
    sdec = np.sin(np.deg2rad(dec_deg))
    h, _, _ = np.histogram2d(lon, sdec, bins=(n_lon, n_lat), range=((0.0, 360.0), (-1.0, 1.0)))
    return float(np.count_nonzero(h > 0)) / float(n_lon * n_lat)


@matter_kind("sky_map", positional=("ra_deg", "dec_deg"), example=_example_sky_map)
def sky_map(
    ra_deg: Sequence[float],
    dec_deg: Sequence[float],
    *,
    values: Sequence[float] | None = None,
    frame: str = "equatorial",
    projection: str = "mollweide",
    density: bool = False,
    labels: Sequence[tuple[float, float, str]] | None = None,
    cmap: str = "viridis",
    value_label: str | None = None,
    title: str | None = None,
    height_mm: float = 68.0,
    density_bins: int = 36,
    density_scale: str = "linear",
    meridian_labels: str = "equator",
    colorbar: str = "below",
) -> Any:
    """All-sky Mollweide or Aitoff map with RA increasing to the left (East-left).

    Draws an analytical Mollweide or Aitoff projection with a clean coordinate graticule,
    optional source colour-coding (``values``) or equal-area surface density map
    (``density=True``: ``density_bins`` cells in longitude, half as many bands equal in
    sin(latitude), so every cell covers the same solid angle; ``density_scale="log"`` for
    densities spanning decades), and non-overlapping source labels.
    ``meridian_labels="below"`` sets the longitude labels in a row under the map instead
    of on the equator, so they never sit on data. ``colorbar="right"`` stands the colour
    bar beside the map (wide slides), ``"below"`` lays it under. Computes ``n_sources`` and
    ``sky_fraction`` facts, and in the Galactic frame ``median_abs_lat`` (half of the
    sources lie within that many degrees of the plane).
    """
    ra = as_1d(ra_deg, "ra_deg", min_len=2, allow_nan=True)
    dec = as_1d(dec_deg, "dec_deg", min_len=2, allow_nan=True)
    vals = as_1d(values, "values", min_len=2, allow_nan=True) if values is not None else None
    same_length(ra_deg=ra, dec_deg=dec, values=vals)
    fr = one_of(frame.lower().strip() if isinstance(frame, str) else frame, "frame", ("equatorial", "galactic"))
    proj = one_of(
        projection.lower().strip() if isinstance(projection, str) else projection,
        "projection",
        ("mollweide", "aitoff"),
    )
    if not isinstance(density, (bool, np.bool_)):
        fail("density must be True or False.", "Pass density=True for a binned sky density map or False for scatter.")
    is_density = bool(density)
    cm = _check_cmap(cmap)
    if value_label is not None:
        value_label = text_arg(value_label, "value_label")
    if title is not None:
        text_arg(title, "title")
    height = as_float(height_mm, "height_mm", positive=True)
    lbl_list = _parse_xy_labels(labels, "labels")
    if isinstance(density_bins, bool) or not isinstance(density_bins, (int, np.integer)) or not 4 <= int(density_bins) <= 360:
        fail(f"density_bins={density_bins!r} must be an integer from 4 to 360.", "Pass density_bins=36 (10° cells) or 72.")
    n_lon_bins = int(density_bins)
    d_scale = one_of(density_scale.lower().strip() if isinstance(density_scale, str) else density_scale, "density_scale", ("linear", "log"))
    cbar_pos = one_of(colorbar.lower().strip() if isinstance(colorbar, str) else colorbar, "colorbar", ("below", "right"))
    mer_pos = one_of(meridian_labels.lower().strip() if isinstance(meridian_labels, str) else meridian_labels, "meridian_labels", ("equator", "below"))

    ok = np.isfinite(ra) & np.isfinite(dec)
    if vals is not None:
        ok &= np.isfinite(vals)
    if not ok.any():
        fail("ra_deg and dec_deg contain no finite sky coordinates.", "Pass finite coordinates in degrees.")
    ra_ok = np.mod(ra[ok], 360.0)
    dec_ok = dec[ok]
    if np.any((dec_ok < -90.0) | (dec_ok > 90.0)):
        fail("dec_deg must lie between -90° and +90°.", "Pass declination / latitude in degrees within [-90, 90].")
    vals_ok = vals[ok] if vals is not None else None

    lon_center = 180.0 if fr == "equatorial" else 0.0
    n_sources = int(ok.sum())
    sky_frac = _sky_fraction(ra_ok, dec_ok)

    fact_list: list[Fact] = [
        Fact("n_sources", n_sources, method="finite catalog sky positions"),
        Fact(
            "sky_fraction",
            round(100.0 * sky_frac, 1),
            "%",
            method="occupied equal-area sky cells (24 × 12 grid)",
        ),
    ]
    median_abs_lat = float(np.median(np.abs(dec_ok))) if fr == "galactic" else None
    if median_abs_lat is not None:
        fact_list.append(
            Fact("median_abs_lat", round(median_abs_lat, 1), "°", method="median |b|: half of the sources lie closer to the plane")
        )

    x_pts, y_pts = _project_sky(ra_ok, dec_ok, projection=proj, lon_center_deg=lon_center)
    x_bound_max = 2.0 * math.sqrt(2.0) if proj == "mollweide" else math.pi
    y_bound_max = math.sqrt(2.0) if proj == "mollweide" else 0.5 * math.pi

    def _draw(ax: Axes, m: MatterCtx) -> None:
        narrow = m.width_em < NARROW_EM
        ax.set_facecolor(m.theme.background)
        ax.set_aspect("equal", adjustable="box")
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])

        # Ellipse boundary
        lat_edge = np.linspace(-89.9, 89.9, 181)
        lon_l = np.full_like(lat_edge, lon_center + 179.999)
        lon_r = np.full_like(lat_edge, lon_center - 179.999)
        xl, yl = _project_sky(lon_l, lat_edge, projection=proj, lon_center_deg=lon_center)
        xr, yr = _project_sky(lon_r, lat_edge[::-1], projection=proj, lon_center_deg=lon_center)
        bx = np.concatenate([xl, xr, xl[:1]])
        by = np.concatenate([yl, yr, yl[:1]])
        ax.fill(bx, by, facecolor=m.theme.background, edgecolor="none", zorder=0)

        # Graticule parallels (equator pauses cleanly around meridian labels after refit)
        grat_curves: list[tuple[np.ndarray, np.ndarray]] = []
        lon_grid_vals = np.linspace(lon_center - 179.99, lon_center + 179.99, 161)
        for dec_g in (-60.0, -30.0, 30.0, 60.0):
            gx, gy = _project_sky(lon_grid_vals, np.full_like(lon_grid_vals, dec_g), projection=proj, lon_center_deg=lon_center)
            ax.plot(gx, gy, color=m.theme.grid, lw=m.lw(0.55), ls=":", zorder=1)
            grat_curves.append((gx, gy))

        meridians = (60.0, 120.0, 180.0, 240.0, 300.0) if fr == "equatorial" else (-120.0, -60.0, 0.0, 60.0, 120.0)
        shown_meridians = (240.0, 180.0, 120.0) if (narrow and fr == "equatorial") else meridians
        if narrow and fr == "galactic":
            shown_meridians = (60.0, 0.0, -60.0)

        # Pad limits cleanly to hold parallel labels (extra left margin for large slide fonts)
        left_pad = 1.36 if m.scale > 1.2 else 1.26
        ax.set_xlim(-left_pad * x_bound_max, 1.08 * x_bound_max)
        below = mer_pos == "below"
        ax.set_ylim(-(1.30 if below else 1.08) * y_bound_max, 1.08 * y_bound_max)

        # Data layer: density heatmap or scatter
        mappable = None
        if is_density:
            n_lon_b, n_lat_b = n_lon_bins, max(n_lon_bins // 2, 2)
            lon_edges = np.linspace(lon_center - 179.99, lon_center + 179.99, n_lon_b + 1)
            # Bands equal in sin(latitude): every cell covers the same solid angle.
            lat_edges = np.degrees(np.arcsin(np.linspace(-1.0, 1.0, n_lat_b + 1)))
            lat_edges = np.clip(lat_edges, -89.9, 89.9)
            shifted_ra = ((ra_ok - lon_center + 180.0) % 360.0) - 180.0 + lon_center
            hist, _, _ = np.histogram2d(shifted_ra, dec_ok, bins=(lon_edges, lat_edges))
            # Subdivide each cell edge so cells follow the projection's curved boundary.
            sub = 4
            lon_f = np.linspace(lon_edges[0], lon_edges[-1], n_lon_b * sub + 1)
            lat_f = np.concatenate([np.linspace(lat_edges[i], lat_edges[i + 1], sub + 1)[:-1] for i in range(n_lat_b)] + [lat_edges[-1:]])
            hist_f = np.repeat(np.repeat(hist, sub, axis=0), sub, axis=1)
            llon, llat = np.meshgrid(lon_f, lat_f, indexing="ij")
            mx, my = _project_sky(llon, llat, projection=proj, lon_center_deg=lon_center)
            if d_scale == "log":
                norm = LogNorm(vmin=1.0, vmax=max(float(hist.max()), 2.0))
                shown = np.ma.masked_less(hist_f, 1.0)
            else:
                norm = Normalize(vmin=0.0, vmax=max(float(hist.max()), 1.0))
                shown = hist_f
            mappable = ax.pcolormesh(mx, my, shown, cmap=cm, norm=norm, shading="flat", edgecolors="none",
                                     zorder=2, rasterized=True)
            cb_lbl = value_label or "Source count"
        elif vals_ok is not None:
            mappable = ax.scatter(
                x_pts,
                y_pts,
                c=vals_ok,
                cmap=cm,
                s=m.area(12.0 if n_sources <= 300 else 7.0),
                edgecolors="none",
                alpha=0.88,
                zorder=3,
            )
            cb_lbl = value_label or "Value (a.u.)"
        else:
            ax.scatter(
                x_pts,
                y_pts,
                color=m.accent(0),
                s=m.area(12.0 if n_sources <= 300 else 7.0),
                edgecolors="none",
                alpha=0.82,
                zorder=3,
            )
            cb_lbl = ""

        # Optional horizontal colorbar below the ellipse
        if mappable is not None:
            if cbar_pos == "right":
                cax = ax.inset_axes([1.0, 0.14, 0.022, 0.72])
                cbar = ax.figure.colorbar(mappable, cax=cax, orientation="vertical")
            else:
                cax = ax.inset_axes([0.10, -0.17, 0.80, 0.055])
                cbar = ax.figure.colorbar(mappable, cax=cax, orientation="horizontal")
            cbar.outline.set_edgecolor(m.theme.axis)
            cbar.outline.set_linewidth(max(m.theme.axis_lw, m.min_lw))
            cbar.dividers.set_visible(False)
            v_lo, v_hi = float(mappable.norm.vmin), float(mappable.norm.vmax)
            if isinstance(mappable.norm, LogNorm):
                inner = [10.0**k for k in range(int(math.floor(math.log10(v_lo))), int(math.ceil(math.log10(v_hi))) + 1)]
                inner = [v for v in inner if v_lo < v < v_hi and math.log10(v_hi / v) > 0.3]
            else:
                inner = [float(v) for v in MaxNLocator(3 if (narrow or m.scale > 1.2) else 5).tick_values(v_lo, v_hi)]
                inner = [v for v in inner if v_lo < v < v_hi and min(v - v_lo, v_hi - v) > 0.12 * (v_hi - v_lo)]
            # Both ends of the scale are always labelled.
            ends = [v_lo, *inner, v_hi]
            cbar.set_ticks(ends)
            cbar.set_ticklabels([_fmt_num(round(v)) if abs(v) >= 10 else _fmt_num(v) for v in ends])
            cbar.minorticks_off()
            cbar.ax.tick_params(
                labelsize=m.tick_pt,
                length=m.lw(2.0),
                width=max(m.theme.axis_lw, m.min_lw),
                colors=m.theme.ink,
            )
            cbar.set_label(_astro_text(cb_lbl), fontsize=m.tick_pt, color=m.theme.ink, labelpad=m.lw(1.5))

        # Outer sky boundary drawn cleanly above data
        ax.plot(bx, by, color=m.theme.axis, lw=max(m.theme.axis_lw, m.min_lw), zorder=4)
        m.refit(ax)
        ax.apply_aspect()

        # Measure label dimensions in data units so equator & meridians pause cleanly around labels
        w_mm, h_mm = m.axes_mm(ax)
        x_per_mm = (2.34 * x_bound_max) / max(w_mm, 1e-6)
        y_per_mm = ((2.38 if below else 2.16) * y_bound_max) / max(h_mm, 1e-6)
        half_h_data = 0.5 * m.fine_pt * PT_TO_MM * 1.9 * y_per_mm

        meridian_lbl_specs: list[tuple[float, float, str, float]] = []
        for lon_g in shown_meridians:
            tx, _ty = _project_sky(np.array([lon_g]), np.array([0.0]), projection=proj, lon_center_deg=lon_center)
            if fr == "equatorial":
                lbl_txt = f"{int(round(lon_g / 15.0))}h"
            else:
                lon_i = int(lon_g)
                lbl_txt = f"\N{MINUS SIGN}{abs(lon_i)}°" if lon_i < 0 else f"{lon_i}°"
            half_w_data = 0.5 * (m.text_mm(lbl_txt, m.fine_pt) + 1.8) * x_per_mm
            meridian_lbl_specs.append((float(tx[0]), -1.04 * y_bound_max if below else 0.0, lbl_txt, half_w_data))

        # Draw equator in clean segments between meridian label boxes (whole when labels sit below)
        eq_gaps = [] if below else sorted((cx - hw, cx + hw) for cx, _, _, hw in meridian_lbl_specs)
        eq_cur = -x_bound_max
        for g_lo, g_hi in eq_gaps:
            if g_lo > eq_cur + 0.01 * x_bound_max:
                ax.plot([eq_cur, g_lo], [0.0, 0.0], color=m.theme.grid, lw=m.lw(0.75), ls="--", zorder=1)
                grat_curves.append((np.array([eq_cur, g_lo]), np.array([0.0, 0.0])))
            eq_cur = max(eq_cur, g_hi)
        if x_bound_max > eq_cur + 0.01 * x_bound_max:
            ax.plot([eq_cur, x_bound_max], [0.0, 0.0], color=m.theme.grid, lw=m.lw(0.75), ls="--", zorder=1)
            grat_curves.append((np.array([eq_cur, x_bound_max]), np.array([0.0, 0.0])))

        # Draw meridians pausing cleanly above & below equator labels
        lat_grid_vals = np.linspace(-89.9, 89.9, 161)
        for lon_g in meridians:
            gx, gy = _project_sky(np.full_like(lat_grid_vals, lon_g), lat_grid_vals, projection=proj, lon_center_deg=lon_center)
            if lon_g in shown_meridians and not below:
                low_mask = gy <= -half_h_data
                hi_mask = gy >= half_h_data
                if low_mask.sum() >= 2:
                    ax.plot(gx[low_mask], gy[low_mask], color=m.theme.grid, lw=m.lw(0.55), ls=":", zorder=1)
                    grat_curves.append((gx[low_mask], gy[low_mask]))
                if hi_mask.sum() >= 2:
                    ax.plot(gx[hi_mask], gy[hi_mask], color=m.theme.grid, lw=m.lw(0.55), ls=":", zorder=1)
                    grat_curves.append((gx[hi_mask], gy[hi_mask]))
            else:
                ax.plot(gx, gy, color=m.theme.grid, lw=m.lw(0.55), ls=":", zorder=1)
                grat_curves.append((gx, gy))

        # Meridian labels centred cleanly on equator (East-left: larger RA on left)
        for cx, cy, lbl_txt, _hw in meridian_lbl_specs:
            ax.text(
                cx,
                cy,
                lbl_txt,
                ha="center",
                va="top" if below else "center",
                fontsize=m.fine_pt,
                color=m.theme.muted,
                bbox={"boxstyle": "square,pad=0.08", "facecolor": m.theme.background, "edgecolor": "none", "alpha": 0.90},
                zorder=5,
            )

        # Parallel labels on outer left rim (aligned away from convex rim so corners never touch)
        dec_labels = (-60.0, 0.0, 60.0) if (narrow or m.scale > 1.2) else (-60.0, -30.0, 0.0, 30.0, 60.0)
        dec_offset = max(0.085 * x_bound_max, 0.85 * m.fine_pt * PT_TO_MM * x_per_mm)
        for dec_g in dec_labels:
            tx, ty = _project_sky(np.array([lon_center + 179.99]), np.array([dec_g]), projection=proj, lon_center_deg=lon_center)
            sign_str = "+" if dec_g > 0 else ("\N{MINUS SIGN}" if dec_g < 0 else "")
            va_dec = "bottom" if dec_g > 0 else ("top" if dec_g < 0 else "center")
            ax.text(
                float(tx[0]) - dec_offset,
                float(ty[0]),
                f"{sign_str}{abs(int(dec_g))}°",
                ha="right",
                va=va_dec,
                fontsize=m.fine_pt,
                color=m.theme.muted,
                zorder=5,
            )

        if lbl_list:
            placer = LabelPlacer(ax, m, pt=m.annot_pt, apply_aspect=True)
            placer.add_points(x_pts, y_pts, r_mm=0.8)
            for gx, gy in grat_curves:
                placer.add_line(gx, gy, r_mm=0.6)
            placer.add_line(bx, by, r_mm=0.8)
            for mx_l, my_l, mtxt, _hw in meridian_lbl_specs:
                (cx_mm, cy_mm), = placer.mm([mx_l], [my_l])
                mw = m.text_mm(mtxt, m.fine_pt) + 1.0
                mh = m.fine_pt * PT_TO_MM * 1.5 + 0.8
                placer.add_box_mm((cx_mm - mw / 2.0, cy_mm - mh / 2.0, cx_mm + mw / 2.0, cy_mm + mh / 2.0))
            lbl_col = m.theme.ink
            lbl_xy = [
                (_project_sky(np.array([lra]), np.array([ldec]), projection=proj, lon_center_deg=lon_center), ltxt)
                for lra, ldec, ltxt in lbl_list
            ]
            for (px_l, py_l), _ in lbl_xy:
                placer.add_points(px_l, py_l, r_mm=1.1)
            for (px_l, py_l), ltxt in lbl_xy:
                ax.scatter(px_l, py_l, s=m.area(22.0), color=lbl_col, marker="*", edgecolors="none", zorder=7)
                spot = placer.place(Label(float(px_l[0]), float(py_l[0]), _astro_text(ltxt), lbl_col, weight="bold", gap_mm=1.3))
                if spot is not None:
                    draw_label(ax, m, spot, m.annot_pt, zorder=8)

    coord_name = "equatorial, RA increases left (East)" if fr == "equatorial" else "Galactic, l increases left"
    note = f"{proj.capitalize()}; {coord_name}; {n_sources:,} sources"

    data = {
        "ra_deg": ra_ok,
        "dec_deg": dec_ok,
        "values": vals_ok,
        "frame": fr,
        "projection": proj,
        "density": is_density,
        "lon_center_deg": lon_center,
        "x_sign": -1.0,
        "cmap": cmap,
        "n_sources": n_sources,
        "sky_fraction": sky_frac,
    }
    return matter_panel(
        "sky_map",
        _draw,
        title=title or f"All-sky {fr} map",
        label=value_label or ("Source density" if is_density else "Sky position"),
        height_mm=height,
        describe=f"All-sky {proj} {fr} map ({n_sources} sources, RA increasing left)",
        facts=fact_list,
        measure_note=note,
        data=data,
    )
