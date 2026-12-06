"""Astronomy and astrophysics audit rules: magnitude axis inversion, high-dynamic-range
cutout stretch, redshift frame disclosure, angular pixel scale, and RA East-left direction."""

from __future__ import annotations

import re

import numpy as np
from matplotlib.colors import AsinhNorm, FuncNorm, LogNorm, PowerNorm, SymLogNorm

from ._base import AxesView, as_float_or_none, fmt, plain, rule

# Match magnitude labels while excluding magnetism ("magnetic", "magnetization").
_MAG_LABEL_RE = re.compile(
    r"\bmag\b|\bmagnitudes?\b|\bAB\s*mag\b|\bM[GVUBRIJHK]\b|\bM_\{?[A-Za-z0-9]+\}?|\bm_\{?[GVUBRIJHKgriz]+\}?",
    re.IGNORECASE,
)
_MAG_CASE_SENSITIVE_RE = re.compile(r"\bM[GVUBRIJHK]\b|\bM_\{?[A-Za-z0-9]+\}?")
_MAGNETIC_RE = re.compile(r"\bmagnet", re.IGNORECASE)

_FRAME_RE = re.compile(r"\b(?:rest(?:[- ]frame)?|observed(?:[- ]frame)?|obs\.?\s*frame)\b", re.IGNORECASE)
_WAVELENGTH_RE = re.compile(r"\bwavelength\b|λ|\bÅ\b|\bangstrom|\bmicron|\bµm\b|\bμm\b", re.IGNORECASE)
_REDSHIFT_VAL_RE = re.compile(r"\bz\s*=\s*(\d+(?:\.\d+)?)", re.IGNORECASE)

_ASTRO_IMG_RE = re.compile(
    r"\barcsec\b|\barcmin\b|\bbeam\b|\bJy\b|\bFITS\b|\bgalaxy\b|\bnebula\b|\bcutout\b|\bR\.?A\.?\b|\bDec\.?\b",
    re.IGNORECASE,
)
_RA_AXIS_RE = re.compile(r"\bR\.?A\.?\b|\bright\s+ascension\b|\bα\s*[\(\[]", re.IGNORECASE)
_NONLINEAR_NORMS = (LogNorm, SymLogNorm, PowerNorm, AsinhNorm, FuncNorm)


def _is_magnitude_label(raw_label: str) -> bool:
    if not raw_label or _MAGNETIC_RE.search(plain(raw_label)):
        return False
    p = plain(raw_label)
    if re.search(r"\bmag\b|\bmagnitudes?\b|\bAB\s*mag\b", p, re.IGNORECASE):
        return True
    if _MAG_CASE_SENSITIVE_RE.search(raw_label) or _MAG_CASE_SENSITIVE_RE.search(p):
        return True
    return False


def _image_dynamic_range(arr: np.ndarray) -> float | None:
    fin = np.asarray(arr, dtype=float)
    fin = fin[np.isfinite(fin)]
    if fin.size < 4:
        return None
    med = float(np.median(fin))
    mad = float(np.median(np.abs(fin - med)))
    sigma = 1.4826 * mad
    if sigma <= 0.0:
        sigma = float(np.std(fin))
    if sigma <= 0.0:
        return None
    return max((float(np.max(fin)) - med) / sigma, 1.0)


@rule(
    "astro_mag_axis_upright",
    part="yaxis",
    tier=("data", "heuristic"),
    family="astro",
    severity="error",
    blocks_ship=True,
    basis="IAU/AAS convention: astronomical magnitudes decrease upward so brighter objects sit at the top",
    fix_hint="Invert the y axis (ax.invert_yaxis(), or pass is_mag=True / mode='cmd').",
)
def mag_axis_upright(v: AxesView) -> list[str] | None:
    y0, y1 = v.ax.get_ylim()
    if v.info is not None:
        if v.kind == "light_curve":
            if not v.data.get("is_mag"):
                return None
        elif v.kind == "hr_diagram":
            if not v.data.get("is_mag", True):
                return None
        else:
            return None
    else:
        if not v.ax.axison or not _is_magnitude_label(v.ylabel):
            return None
    if y1 > y0:
        return [
            f"{v.name} plots its magnitude y axis increasing upward ({fmt(y0)} to {fmt(y1)}); "
            "magnitudes must decrease upward (brighter at top)."
        ]
    return []


@rule(
    "astro_linear_stretch_clip",
    part="image",
    tier=("data", "heuristic"),
    family="astro",
    severity="warning",
    blocks_ship=False,
    basis="astronomical imaging: linear stretches clip faint extended structure on high-dynamic-range (>50×) images",
    fix_hint="Use stretch='asinh' or stretch='log' (e.g. AsinhNorm / LogNorm) instead of a linear stretch.",
)
def linear_stretch_clip(v: AxesView) -> list[str] | None:
    if v.info is not None:
        if v.kind != "cutout":
            return None
        stretch = str(v.data.get("stretch") or "").lower()
        dr = as_float_or_none(v.data.get("dynamic_range"))
        if dr is None and v.data.get("image") is not None:
            dr = _image_dynamic_range(np.asarray(v.data["image"]))
        if stretch == "linear" and dr is not None and dr > 50.0:
            return [
                f"{v.name} uses a linear stretch on a high-dynamic-range astronomical image "
                f"({fmt(dr)}× > 50×), which clips faint extended emission."
            ]
        return []

    if not v.ax.images or not _ASTRO_IMG_RE.search(plain(v.all_text)):
        return None
    out: list[str] = []
    for im in v.ax.images:
        if isinstance(im.norm, _NONLINEAR_NORMS):
            continue
        arr = im.get_array()
        if arr is None:
            continue
        dr = _image_dynamic_range(np.ma.filled(np.ma.asarray(arr), np.nan))
        if dr is not None and dr > 50.0:
            out.append(
                f"{v.name} displays a high-dynamic-range astronomical image ({fmt(dr)}× > 50×) "
                "with a linear stretch."
            )
    return out


@rule(
    "astro_missing_redshift_frame",
    part="xaxis",
    tier=("data", "heuristic"),
    family="astro",
    severity="warning",
    blocks_ship=False,
    basis="AAS/MNRAS convention: spectra with z > 0 must state whether wavelengths are rest-frame or observed-frame",
    fix_hint="Pass frame='observed' or frame='rest' (and state it in the wavelength axis label).",
)
def missing_redshift_frame(v: AxesView) -> list[str] | None:
    if v.info is not None:
        if v.kind != "astro_spectrum":
            return None
        z = as_float_or_none(v.data.get("redshift"))
        if z is None or z <= 0.0:
            return None
        frame = v.data.get("frame")
        if frame in ("rest", "observed") and _FRAME_RE.search(plain(v.all_text)):
            return []
        return [
            f"{v.name} plots a redshifted spectrum (z = {fmt(z)}) without stating whether "
            "the wavelength axis is in the rest or observed frame."
        ]

    if not v.ax.axison or not _WAVELENGTH_RE.search(plain(v.xlabel)):
        return None
    z_matches = [float(m.group(1)) for m in _REDSHIFT_VAL_RE.finditer(plain(v.all_text))]
    pos_z = [z for z in z_matches if z > 0.0]
    if not pos_z:
        return None
    if _FRAME_RE.search(plain(v.all_text)):
        return []
    return [
        f"{v.name} shows a redshifted wavelength spectrum (z = {fmt(pos_z[0])}) without stating "
        "rest-frame vs observed-frame wavelengths."
    ]


@rule(
    "astro_missing_angular_scale",
    part="image",
    tier="data",
    family="astro",
    severity="warning",
    blocks_ship=False,
    basis="AAS/MNRAS convention: astronomical cutouts must state their angular scale (scale bar or WCS pixel scale)",
    fix_hint="Pass pixel_scale_arcsec= (in arcsec/pixel) or a FITS image with WCS CD/CDELT keywords.",
)
def missing_angular_scale(v: AxesView) -> list[str] | None:
    if v.kind != "cutout":
        return None
    px = as_float_or_none(v.data.get("pixel_scale_arcsec"))
    if px is None or px <= 0.0:
        return [
            f"{v.name} renders an astronomical cutout without an angular pixel scale "
            "(pixel_scale_arcsec is missing), so no angular scale bar is drawn."
        ]
    return []


@rule(
    "astro_ra_direction",
    part="xaxis",
    tier=("data", "heuristic"),
    family="astro",
    severity="error",
    blocks_ship=True,
    basis="IAU astronomical convention: Right Ascension increases right-to-left (East to the left on the sky)",
    fix_hint="Plot Right Ascension increasing right-to-left (ax.invert_xaxis() on Cartesian RA plots, or keep East left on sky_map).",
)
def ra_direction(v: AxesView) -> list[str] | None:
    x0, x1 = v.ax.get_xlim()
    if v.info is not None:
        if v.kind != "sky_map":
            return None
        if str(v.data.get("frame", "equatorial")).lower() != "equatorial":
            return None
        ra = v.data.get("ra_deg")
        lon_center = as_float_or_none(v.data.get("lon_center_deg")) or 180.0
        xlim_sign = 1.0 if x1 >= x0 else -1.0
        # Verify actual plotted scatter coordinates when available (rather than trusting a flag alone).
        if ra is not None:
            ra_arr = np.asarray(ra, dtype=float)
            dra = ((ra_arr - lon_center + 180.0) % 360.0) - 180.0
            for coll in v.ax.collections:
                offs = np.asarray(coll.get_offsets(), dtype=float)
                if offs.ndim == 2 and offs.shape[0] == len(dra) and len(dra) >= 3:
                    x_drawn = offs[:, 0]
                    if np.std(x_drawn) > 0 and np.std(dra) > 0:
                        corr = float(np.corrcoef(x_drawn, dra)[0, 1])
                        if xlim_sign * corr > 0.0:
                            return [
                                f"{v.name} plots Right Ascension increasing left-to-right; "
                                "equatorial sky maps must increase RA right-to-left (East left)."
                            ]
                        return []
        # Fallback for density maps (pcolormesh): verify x_sign * xlim_sign < 0
        x_sign = as_float_or_none(v.data.get("x_sign"))
        if x_sign is not None and xlim_sign * x_sign > 0.0:
            return [
                f"{v.name} plots Right Ascension increasing left-to-right (x axis inverted); "
                "equatorial sky maps must increase RA right-to-left (East left)."
            ]
        return []

    if not v.ax.axison or not _RA_AXIS_RE.search(plain(v.xlabel)):
        return None
    if x1 > x0:
        return [
            f"{v.name} plots Right Ascension increasing left-to-right ({fmt(x0)} to {fmt(x1)}); "
            "Right Ascension must increase right-to-left (East left)."
        ]
    return []
