"""Electrochemistry rules: CV reference electrode, scan rate and electrolyte; Nyquist on
equal axes with its frequency range and fit method stated."""

from __future__ import annotations

import re

from ._base import AxesView, aspect_equal, plain, rule

_CV_X_RE = re.compile(r"\bpotential\b|\bE\s*/\s*V\b|\bE\s*\(V|\(V\b|\bV\s+vs", re.IGNORECASE)
_CV_Y_RE = re.compile(r"\bcurrent\b|\bj\s*[/(]|\bi\s*[/(]|mA\s*cm|µA|μA|\bmA\b", re.IGNORECASE)
_REF_ELECTRODE_RE = re.compile(
    r"\bvs\.?\s*(?:RHE|SHE|NHE|SCE|SSCE|Ag/AgCl|Ag/Ag\+|Hg/HgO|Hg/Hg2SO4|MSE|Li/Li|Li\+/Li|Na/Na|Na\+/Na|K/K|"
    r"Zn/Zn|Mg/Mg|Fc|Fc\+?/Fc|Pt|Ag)",
    re.IGNORECASE,
)
_SCAN_RATE_RE = re.compile(r"\d\s*(?:mV|V|µV|μV)\s*(?:s\s*[⁻^-]\s*¹?1?|/\s*s|per\s+s|s-1)", re.IGNORECASE)
_ELECTROLYTE_RE = re.compile(
    r"\d\s*(?:M|mM|µM|μM|mol\s*(?:L|dm)|mol/L|wt\s*%|m(?=\s+[A-Z]))(?![A-Za-z])|\b(?:KOH|NaOH|LiOH|H2SO4|HClO4|HCl|H3PO4|PBS|KCl|NaCl|"
    r"LiPF6|LiTFSI|NaPF6|KPF6|LiClO4|TBAPF6|ionic liquid|electrolyte|buffer|EC|DMC|DEC|DME)\b",
)
_NYQUIST_X_RE = re.compile(r"Z'(?!')|Z_?\{?re|Z\s*real|Re\s*\(?Z", re.IGNORECASE)
_NYQUIST_Y_RE = re.compile(r"Z''|Z_?\{?im|Z\s*imag|Im\s*\(?Z", re.IGNORECASE)
_FREQ_RE = re.compile(r"\d\s*(?:m|k|M)?Hz\b")
_FIT_METHOD_RE = re.compile(r"circuit|Randles|CPE|R\s*\(\s*[RQC]|R_?s\s*\(|Warburg|\bmodel\b|DRT", re.IGNORECASE)
_CV_BASIS = "IUPAC: an electrode potential is quoted against a stated reference electrode"


def _cv_heuristic(v: AxesView) -> bool:
    return v.info is None and v.ax.axison and bool(
        _CV_X_RE.search(plain(v.xlabel)) and _CV_Y_RE.search(plain(v.ylabel))
    )


@rule(
    "matter_cv_missing_reference",
    part="xaxis",
    tier=("data", "heuristic"),
    family="electrochem",
    severity="warning",
    blocks_ship=False,
    basis=_CV_BASIS,
    fix_hint="State the reference on the potential axis: 'E (V vs. RHE)', 'vs. Ag/AgCl', 'vs. Fc/Fc⁺'.",
)
def cv_missing_reference(v: AxesView) -> list[str] | None:
    if v.info is not None:
        if v.kind != "cv":
            return None
        ref = str(v.data.get("reference_electrode") or "")
        return [] if _REF_ELECTRODE_RE.search(plain(ref)) else [
            f"{v.name} states no recognised reference electrode (reference_electrode={ref!r})."
        ]
    if not _cv_heuristic(v):
        return None
    return [] if _REF_ELECTRODE_RE.search(plain(v.all_text)) else [
        f"{v.name} plots a voltammogram without the reference electrode its potentials are measured against."
    ]


@rule(
    "matter_cv_missing_scan_rate",
    tier=("data", "heuristic"),
    family="electrochem",
    severity="warning",
    blocks_ship=False,
    basis="convention: a voltammogram's peak currents and separations depend on the scan rate, so it is stated",
    fix_hint="State the scan rate: scan_rate='50 mV s⁻¹' (or in the caption or axis note).",
)
def cv_missing_scan_rate(v: AxesView) -> list[str] | None:
    if v.info is not None:
        if v.kind != "cv":
            return None
        rate = str(v.data.get("scan_rate") or "")
        return [] if _SCAN_RATE_RE.search(plain(rate)) else [f"{v.name} states no scan rate (scan_rate={rate!r})."]
    if not _cv_heuristic(v):
        return None
    return [] if _SCAN_RATE_RE.search(plain(v.all_text)) else [f"{v.name} plots a voltammogram without its scan rate."]


@rule(
    "matter_cv_missing_electrolyte",
    tier=("data", "heuristic"),
    family="electrochem",
    severity="warning",
    blocks_ship=False,
    basis="convention: potentials and currents depend on the electrolyte, so it is stated",
    fix_hint="State the electrolyte and its concentration: electrolyte='1.0 M KOH'.",
)
def cv_missing_electrolyte(v: AxesView) -> list[str] | None:
    if v.info is not None:
        if v.kind != "cv":
            return None
        el = str(v.data.get("electrolyte") or "")
        return [] if el.strip() and _ELECTROLYTE_RE.search(plain(el)) else [
            f"{v.name} states no electrolyte (electrolyte={el!r})."
        ]
    if not _cv_heuristic(v):
        return None
    return [] if _ELECTROLYTE_RE.search(plain(v.all_text)) else [f"{v.name} plots a voltammogram without its electrolyte."]


def _nyquist_heuristic(v: AxesView) -> bool:
    return v.info is None and v.ax.axison and bool(
        _NYQUIST_X_RE.search(plain(v.xlabel)) and _NYQUIST_Y_RE.search(plain(v.ylabel))
    )


@rule(
    "matter_nyquist_not_equal",
    tier=("data", "heuristic"),
    family="electrochem",
    severity="error",
    blocks_ship=True,
    basis="convention: a Nyquist plot uses equal scales on Z' and −Z'' so arcs keep their shape",
    fix_hint="ax.set_aspect('equal', adjustable='box') (mm.fix() does it).",
)
def nyquist_not_equal(v: AxesView) -> list[str] | None:
    if (v.kind != "nyquist") if v.info is not None else not _nyquist_heuristic(v):
        return None
    if aspect_equal(v.ax):
        return []
    return [f"{v.name} draws a Nyquist plot with unequal Z' and −Z'' scales, which distorts the arcs."]


@rule(
    "matter_nyquist_missing_freq",
    tier=("data", "heuristic"),
    family="electrochem",
    severity="warning",
    blocks_ship=False,
    basis="convention: an impedance spectrum states its frequency range (or marks frequencies on the arc)",
    fix_hint="Pass frequencies= (Hz, per series) or label points with freq_markers=, or state the range.",
)
def nyquist_missing_freq(v: AxesView) -> list[str] | None:
    if v.info is not None:
        if v.kind != "nyquist":
            return None
        has = any(len(f) for f in (v.data.get("frequencies") or {}).values()) or any(
            len(m) for m in (v.data.get("freq_markers") or {}).values()
        )
        return [] if has else [f"{v.name} gives no frequencies for its impedance data."]
    if not _nyquist_heuristic(v):
        return None
    return [] if _FREQ_RE.search(plain(v.all_text)) else [f"{v.name} plots impedance without a frequency range."]


@rule(
    "matter_nyquist_fit_method",
    tier=("data", "heuristic"),
    family="electrochem",
    severity="warning",
    blocks_ship=False,
    basis="convention: a fitted impedance arc is reported with its equivalent circuit",
    fix_hint="Name the equivalent circuit (e.g. 'Rs(Rct‖CPE)W') in the panel note or caption.",
)
def nyquist_fit_method(v: AxesView) -> list[str] | None:
    if v.info is not None:
        if v.kind != "nyquist" or not v.data.get("fits"):
            return None
        return [] if _FIT_METHOD_RE.search(plain(v.all_text)) else [
            f"{v.name} draws supplied fits for {', '.join(v.data['fits'])} without the circuit they come from."
        ]
    if not _nyquist_heuristic(v) or not re.search(r"\bfit", plain(v.all_text), re.IGNORECASE):
        return None
    return [] if _FIT_METHOD_RE.search(plain(v.all_text)) else [
        f"{v.name} shows a fitted impedance arc without the equivalent circuit."
    ]
