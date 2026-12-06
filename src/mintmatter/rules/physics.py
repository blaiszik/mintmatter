"""Physics audit rules: Bloch sphere physicality, ARPES Fermi level, HEP histogram
uncertainties, Bayesian corner quantiles, and hysteresis loop units.
"""

from __future__ import annotations

import math
import re

import numpy as np
from matplotlib.collections import LineCollection

from ._base import AxesView, figure_texts, finding, label_has_unit, plain, rule

_BLOCH_CTX_RE = re.compile(r"\bbloch\b|\|0\s*[⟩>]|purity|Tr\s*\(\s*ρ", re.IGNORECASE)
_BLOCH_RADIUS_RE = re.compile(r"(?:\|r\||bloch\s+radius)\s*(?:=|:)\s*(\d+(?:\.\d+)?)", re.IGNORECASE)
_BLOCH_PURITY_RE = re.compile(r"(?:purity|Tr\s*\(\s*ρ\s*[²2]\s*\))\s*(?:=|:)\s*(\d+(?:\.\d+)?)", re.IGNORECASE)

_ARPES_CTX_RE = re.compile(r"\barpes\b|photoemission|k_?∥|k_?parallel", re.IGNORECASE)
_FERMI_RE = re.compile(r"E\s*[−\-]\s*E_?\{?F\}?|\bE_?F\b|Fermi", re.IGNORECASE)

_HIST_CTX_RE = re.compile(
    r"invariant\s+mass|\bpull\b|\(\s*D(?:ata)?\s*[−\-]\s*M(?:odel)?\s*\)|data\s*/\s*model|events\s*/\s*bin",
    re.IGNORECASE,
)

_CORNER_CTX_RE = re.compile(r"\bcorner\b|\bposterior\b|\bmcmc\b|credible\s+interval", re.IGNORECASE)
_QUANTILE_RE = re.compile(r"quantile|credible|68%|95%|1σ|±|\+\s*\d+(?:\.\d+)?\s*/\s*[−\-]", re.IGNORECASE)

_HYST_CTX_RE = re.compile(r"hysteresis|coerciv|remanen|\bM\s*\(\s*H\s*\)|\bP\s*\(\s*E\s*\)", re.IGNORECASE)


@rule(
    "physics_bloch_unphysical_state",
    part="axes",
    tier=("data", "heuristic"),
    family="physics",
    severity="error",
    blocks_ship=True,
    basis="quantum mechanics: a physical single-qubit density matrix ρ = (I + r·σ)/2 satisfies |r| ≤ 1 and Tr(ρ²) ≤ 1",
    fix_hint="Normalise or project Bloch vectors inside the unit sphere (|r| ≤ 1) before plotting.",
)
def bloch_unphysical_state(v: AxesView) -> list[str] | None:
    if v.info is not None:
        if v.kind != "bloch":
            return None
        radii: list[float] = []
        raw_r = v.data.get("all_radii")
        if raw_r is not None:
            arr = np.asarray(raw_r, dtype=float).ravel()
            radii.extend(float(x) for x in arr if math.isfinite(x))
        for key in ("trajectory", "states"):
            pts = v.data.get(key)
            if pts is not None:
                a = np.asarray(pts, dtype=float)
                if a.ndim == 2 and a.shape[1] == 3:
                    radii.extend(float(x) for x in np.linalg.norm(a, axis=1) if math.isfinite(x))
        max_r = max(radii, default=float(v.data.get("max_radius") or 0.0))
        if max_r > 1.001:
            purity = 0.5 * (1.0 + max_r**2)
            return [
                finding(
                    f"{v.name}: Bloch vector radius |r| = {max_r:.4f} > 1 (unphysical density matrix with Tr(ρ²) = {purity:.4f} > 1).",
                    part="axes",
                )
            ]
        return []

    text = plain(v.all_text)
    if not _BLOCH_CTX_RE.search(text):
        return None
    out: list[str] = []
    for mt in _BLOCH_RADIUS_RE.finditer(text):
        r_val = float(mt.group(1))
        if r_val > 1.001:
            out.append(finding(f"{v.name} reports Bloch radius |r| = {r_val:.4f} > 1 (unphysical state).", part="axes"))
    for mt in _BLOCH_PURITY_RE.finditer(text):
        p_val = float(mt.group(1))
        if p_val > 1.001:
            out.append(finding(f"{v.name} reports state purity {p_val:.4f} > 1 (unphysical density matrix).", part="axes"))
    return out


@rule(
    "physics_arpes_missing_fermi",
    part="yaxis",
    tier=("data", "heuristic"),
    family="physics",
    severity="warning",
    blocks_ship=False,
    basis="spectroscopy convention: ARPES dispersion maps mark the Fermi level E_F inside the energy window",
    fix_hint="Pass fermi_energy= within the energy range so the E_F reference line and E − E_F axis are drawn.",
)
def arpes_missing_fermi(v: AxesView) -> list[str] | None:
    if v.info is not None:
        if v.kind != "arpes":
            return None
        ef = v.data.get("fermi_energy")
        in_range = bool(v.data.get("fermi_in_range"))
        marked = bool(v.data.get("fermi_marked"))
        if ef is None:
            return [finding(f"{v.name} draws an ARPES map without stating fermi_energy (E_F).", part="yaxis")]
        if not in_range or not marked:
            return [
                finding(
                    f"{v.name} draws an ARPES map whose energy window omits the Fermi level E_F = {float(ef):.3g}.",
                    part="yaxis",
                )
            ]
        return []

    if not v.ax.axison:
        return None
    text = plain(v.title + " " + v.xlabel + " " + v.ylabel + " " + " ".join(figure_texts(v.fig)))
    if not _ARPES_CTX_RE.search(text):
        return None
    if _FERMI_RE.search(plain(v.all_text)):
        return []
    return [finding(f"{v.name} plots an ARPES dispersion map without marking the Fermi level (E_F).", part="yaxis")]


@rule(
    "physics_hist_missing_uncertainty",
    part="axes",
    tier=("data", "heuristic"),
    family="physics",
    severity="warning",
    blocks_ship=False,
    basis="experimental physics convention: data vs model histogram comparisons show counting/statistical error bars and finite pull variance",
    fix_hint="Omit data_errors= to draw Garwood Poisson 68% error bars, or supply positive per-bin uncertainties.",
)
def hist_missing_uncertainty(v: AxesView) -> list[str] | None:
    if v.info is not None:
        if v.kind != "hist_ratio":
            return None
        has_unc = bool(v.data.get("has_uncertainty"))
        ndf = int(v.data.get("ndf") or 0)
        pulls = v.data.get("pulls")
        out: list[str] = []
        if not has_unc:
            out.append(finding(f"{v.name} compares observed counts against a model without data error bars.", part="axes"))
        if ndf == 0 or pulls is None or not np.isfinite(np.asarray(pulls, dtype=float)).any():
            out.append(finding(f"{v.name} has zero-variance or undefined pulls (no bin has positive σ).", part="axes"))
        return out

    if not v.ax.axison:
        return None
    text = plain(v.ax_text + " " + " ".join(figure_texts(v.fig)))
    if not _HIST_CTX_RE.search(text):
        return None
    has_eb = bool(v.ax.containers) or any(isinstance(c, LineCollection) for c in v.ax.collections)
    for child in getattr(v.ax, "child_axes", ()):
        if child.containers or any(isinstance(c, LineCollection) for c in child.collections):
            has_eb = True
    if has_eb:
        return []
    return [finding(f"{v.name} plots a data-vs-model histogram comparison without visible error bars.", part="axes")]


@rule(
    "physics_corner_missing_quantiles",
    part="axes",
    tier=("data", "heuristic"),
    family="physics",
    severity="warning",
    blocks_ship=False,
    basis="Bayesian reporting convention: posterior corner plots state credible-interval quantiles on 1D marginals",
    fix_hint="Pass quantiles=(0.16, 0.5, 0.84) to display 68% credible intervals on each parameter diagonal.",
)
def corner_missing_quantiles(v: AxesView) -> list[str] | None:
    if v.info is not None:
        if v.kind != "corner":
            return None
        q = v.data.get("quantiles")
        if not q or len(q) < 2:
            return [
                finding(
                    f"{v.name} draws a posterior corner plot without credible-interval quantiles.",
                    part="axes",
                )
            ]
        return []

    text = plain(v.all_text)
    if not _CORNER_CTX_RE.search(text):
        return None
    if _QUANTILE_RE.search(text):
        return []
    return [finding(f"{v.name} plots posterior distributions without stating credible-interval quantiles.", part="axes")]


@rule(
    "physics_hysteresis_missing_units",
    part="axes",
    tier=("data", "heuristic"),
    family="physics",
    severity="warning",
    blocks_ship=False,
    basis="condensed matter convention: M(H) and P(E) hysteresis loops must state units for both field and response axes",
    fix_hint="Pass field_unit= (e.g. 'T', 'Oe', 'kV cm⁻¹') and y_unit= (e.g. 'μB f.u.⁻¹', 'μC cm⁻²').",
)
def hysteresis_missing_units(v: AxesView) -> list[str] | None:
    if v.info is not None:
        if v.kind != "hysteresis":
            return None
        f_u = str(v.data.get("field_unit") or "").strip()
        y_u = str(v.data.get("y_unit") or "").strip()
        out: list[str] = []
        if not f_u:
            out.append(finding(f"{v.name} hysteresis loop omits units on the field axis.", part="xaxis"))
        if not y_u:
            out.append(finding(f"{v.name} hysteresis loop omits units on the magnetization/polarization axis.", part="yaxis"))
        return out

    if not v.ax.axison:
        return None
    text = plain(v.title + " " + v.xlabel + " " + v.ylabel + " " + " ".join(figure_texts(v.fig)))
    if not _HYST_CTX_RE.search(text):
        return None
    out = []
    if v.xlabel.strip() and not label_has_unit(v.xlabel):
        out.append(finding(f"{v.name} hysteresis field axis {v.xlabel.strip()!r} has no unit.", part="xaxis"))
    if v.ylabel.strip() and not label_has_unit(v.ylabel):
        out.append(finding(f"{v.name} hysteresis response axis {v.ylabel.strip()!r} has no unit.", part="yaxis"))
    return out
