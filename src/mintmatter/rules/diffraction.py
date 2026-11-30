"""Diffraction rules: radiation stated, Rietveld difference and R-factors, indexing consistency.

Also the crystallography the cross-panel rules share: wavelength from a radiation string,
(hkl) from a label, d-spacings of a cell, and Bragg's law.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any

import numpy as np

from .._text import parse_space_group
from ._base import AxesView, plain, rule

_XRD_AXIS_RE = re.compile(r"2\s*(?:θ|\\theta|theta)", re.IGNORECASE)
_RADIATION_RE = re.compile(
    r"\b(?:Cu|Mo|Co|Cr|Fe|Ag|W|Ga|In)\s*K|λ\s*=|lambda\s*=|wavelength|synchrotron|\d\s*(?:Å|nm|keV)\b", re.IGNORECASE
)
_RIETVELD_DIFF_RE = re.compile(r"Y_?\{?obs\}?\s*[−\-]\s*Y_?\{?calc\}?|obs\w*\s*[−\-]\s*calc|diff|residual", re.IGNORECASE)
_R_FACTOR_RE = re.compile(r"R_?\{?wp\}?|Rwp|R_?\{?p\}?\b|χ\^?2|χ²|chi\^?2|GOF|R_?\{?Bragg\}?", re.IGNORECASE)

#: Characteristic wavelengths (Å) of the common anodes (Kα1 where a source says Kα1, else
#: the weighted Kα average used for laboratory patterns).
WAVELENGTHS = {
    "Cu Kα1": 1.540562, "Cu Kα": 1.5418, "Mo Kα1": 0.709300, "Mo Kα": 0.7107, "Co Kα1": 1.788965,
    "Co Kα": 1.7902, "Cr Kα1": 2.289700, "Cr Kα": 2.2909, "Fe Kα1": 1.936042, "Fe Kα": 1.9373,
    "Ag Kα1": 0.559421, "Ag Kα": 0.5608,
}  # fmt: skip


def panel_wavelength(v: Any) -> float | None:
    """The X-ray wavelength (Å) of an xrd panel: the number it was built with
    (``data["wavelength"]``), else the one its radiation text states or names."""
    lam = v.data.get("wavelength")
    try:
        if lam is not None and float(lam) > 0:
            return float(lam)
    except (TypeError, ValueError):
        pass
    return wavelength(v.data.get("radiation"))


def wavelength(radiation: Any) -> float | None:
    """The X-ray wavelength (Å) a radiation string states: "λ = 1.5406 Å", "Cu Kα", "0.1 nm"."""
    text = plain(str(radiation or ""))
    m = re.search(r"(?:λ|lambda|wavelength)\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(Å|A\b|nm|pm)?", text, re.IGNORECASE)
    if m:
        v = float(m.group(1))
        unit = (m.group(2) or "Å").lower()
        return v * {"nm": 10.0, "pm": 0.01}.get(unit, 1.0)
    m = re.search(r"\b(Cu|Mo|Co|Cr|Fe|Ag)\s*K\s*(?:α|alpha|a)\s*(1)?", text, re.IGNORECASE)
    if m:
        key = f"{m.group(1).capitalize()} Kα{m.group(2) or ''}"
        return WAVELENGTHS.get(key)
    m = re.search(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(Å|nm)(?!\w)", text)  # "synchrotron, 0.4959 Å"
    if m:
        return float(m.group(1)) * (10.0 if m.group(2) == "nm" else 1.0)
    return None


_HKL_RE = re.compile(r"^\(?\s*(-?\d)\s*(-?\d)\s*(-?\d)\s*\)?$|^\(?\s*(-?\d+)[\s,]+(-?\d+)[\s,]+(-?\d+)\s*\)?$")


def hkl(label: Any) -> tuple[int, int, int] | None:
    """Miller indices from a reflection label: "(110)", "(1 -1 0)", "(1̄10)"."""
    text = str(label or "").strip().replace("\N{MINUS SIGN}", "-")
    text = re.sub(r"(\d)\N{COMBINING OVERLINE}|(\d)\N{COMBINING MACRON}", lambda m: "-" + (m.group(1) or m.group(2)), text)
    m = _HKL_RE.match(text)
    if not m:
        return None
    g = [x for x in m.groups() if x is not None]
    out = tuple(int(x) for x in g)
    return out if any(out) else None  # type: ignore[return-value]


def d_spacing(cell: Any, h: Sequence[int]) -> float | None:
    """d (Å) of plane (hkl) in a cell whose rows are the lattice vectors (Å)."""
    try:
        c = np.asarray(cell, dtype=float)
        if c.shape != (3, 3) or abs(np.linalg.det(c)) < 1e-9:
            return None
        g = np.asarray(h, dtype=float) @ np.linalg.inv(c).T
    except (TypeError, ValueError, np.linalg.LinAlgError):
        return None
    n = float(np.linalg.norm(g))
    return 1.0 / n if n > 0 else None


def two_theta(d: float, lam: float) -> float | None:
    """Bragg angle 2θ (degrees) of spacing ``d`` at wavelength ``lam`` (both Å)."""
    s = lam / (2.0 * d)
    return math.degrees(2.0 * math.asin(s)) if 0 < s < 1 else None


def bragg_d(tt: float, lam: float) -> float:
    return lam / (2.0 * math.sin(math.radians(tt / 2.0)))


def is_cubic(text: Any) -> bool:
    """True when ``text`` names a cubic space group ("α-CsPbI3 (Pm-3m)")."""
    for tok in re.findall(r"[PIFCABR][0-9mnabcde/\-_\N{COMBINING MACRON}]+", plain(str(text or ""))):
        parsed = parse_space_group(tok)
        if parsed is not None and parsed[2] == "cubic":
            return True
    return False


@rule(
    "matter_xrd_missing_radiation",
    part="xaxis",
    tier=("data", "heuristic"),
    family="diffraction",
    severity="warning",
    blocks_ship=False,
    basis="convention: a 2θ axis means nothing without the wavelength (Bragg's law)",
    fix_hint="State the source and wavelength: 'Cu Kα (λ = 1.5406 Å)' in radiation= or the axis label.",
)
def xrd_missing_radiation(v: AxesView) -> list[str] | None:
    if v.info is not None:
        if v.kind != "xrd":
            return None
        rad = str(v.data.get("radiation") or "")
        return [] if (wavelength(rad) is not None or _RADIATION_RE.search(plain(rad))) else [
            f"{v.name} states no X-ray source or wavelength (radiation={rad!r})."
        ]
    if not v.ax.axison or not _XRD_AXIS_RE.search(plain(v.xlabel)):
        return None
    if _RADIATION_RE.search(plain(v.all_text)):
        return []
    return [f"{v.name} plots 2θ without the radiation source or wavelength."]


def _rietveld_heuristic(v: AxesView) -> bool:
    return v.info is None and v.ax.axison and "rietveld" in plain(v.ax_text + " " + v.fig_text).lower()


@rule(
    "matter_rietveld_missing_diff",
    tier=("data", "heuristic"),
    family="diffraction",
    severity="warning",
    blocks_ship=False,
    basis="IUCr Commission on Powder Diffraction Rietveld refinement guidelines: show observed, "
    "calculated and difference profiles",
    fix_hint="Plot Y_obs − Y_calc below the Bragg ticks (mm.xrd(..., calculated=...) draws it).",
)
def rietveld_missing_diff(v: AxesView) -> list[str] | None:
    if v.info is not None:
        if v.kind != "xrd" or v.data.get("calculated") is None:
            return None
        diff = v.data.get("difference")
        ok = diff is not None and np.isfinite(np.asarray(diff, dtype=float)).any()
        return [] if ok else [f"{v.name} is a Rietveld fit with no difference curve."]
    if not _rietveld_heuristic(v):
        return None
    lines = [ln for ln in v.ax.get_lines() if len(ln.get_xdata()) > 10]
    if _RIETVELD_DIFF_RE.search(plain(v.all_text)) or len(lines) >= 3:
        return []
    return [f"{v.name} shows a Rietveld refinement without a difference curve (Y_obs − Y_calc)."]


@rule(
    "matter_rietveld_missing_rfactors",
    tier=("data", "heuristic"),
    family="diffraction",
    severity="warning",
    blocks_ship=False,
    basis="IUCr Commission on Powder Diffraction Rietveld refinement guidelines: report agreement indices",
    fix_hint="State Rwp and χ² (computed from the observed and calculated profiles; mm.xrd computes them).",
)
def rietveld_missing_rfactors(v: AxesView) -> list[str] | None:
    if v.info is not None:
        if v.kind != "xrd" or v.data.get("calculated") is None:
            return None
        r = v.data.get("r_wp")
        ok = r is not None and math.isfinite(float(r))
        return [] if ok else [f"{v.name} is a Rietveld fit whose Rwp could not be computed from the profiles."]
    if not _rietveld_heuristic(v):
        return None
    if _R_FACTOR_RE.search(v.all_text):
        return []
    return [f"{v.name} shows a Rietveld refinement with no agreement index (Rwp, χ²) stated."]


@rule(
    "matter_xrd_index_inconsistent",
    tier="data",
    family="diffraction",
    severity="warning",
    blocks_ship=False,
    basis="Bragg's law: in a cubic phase every indexed reflection gives the same a = d·√(h²+k²+l²)",
    fix_hint="Check the (hkl) labels and their 2θ positions; one is mislabelled or misplaced.",
)
def xrd_index_inconsistent(v: AxesView) -> list[str] | None:
    if v.kind != "xrd":
        return None
    lam = panel_wavelength(v)
    if lam is None or not is_cubic(v.data.get("reference_label")):
        return None
    rows = []
    for pos, label in v.data.get("peaks") or ():
        h = hkl(label)
        if h is None:
            continue
        a = bragg_d(float(pos), lam) * math.sqrt(sum(i * i for i in h))
        rows.append((a, pos, label))
    if len(rows) < 3:
        return None
    med = float(np.median([a for a, _, _ in rows]))
    return [
        f"{v.name}: reflection {lbl} at 2θ = {float(pos):.2f}° gives a = {a:.4g} Å, the others give {med:.4g} Å "
        f"(λ = {lam:.4f} Å)."
        for a, pos, lbl in rows
        if abs(a - med) > 0.005 * med
    ]
