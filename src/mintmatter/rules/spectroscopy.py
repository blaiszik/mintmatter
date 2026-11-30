"""Spectroscopy rules: reversed axes (IR, NMR, XPS), XPS calibration and spin-orbit doublets."""

from __future__ import annotations

import re

import numpy as np

from ._base import AxesView, fmt, plain, rule

_REVERSED_AXIS_HINTS = (
    ("FTIR", re.compile(r"\bwavenumber\b|cm\^?-?1|cm⁻¹", re.IGNORECASE)),
    ("XPS", re.compile(r"\bbinding\s+energy\b", re.IGNORECASE)),
    ("NMR", re.compile(r"\bchemical\s+shift\b|\bppm\b", re.IGNORECASE)),
)
_REVERSED_MODALITIES = {"ftir": "FTIR", "ir": "IR", "xps": "XPS", "nmr": "NMR"}
_RAMAN = re.compile(r"raman", re.IGNORECASE)
_XPS_CALIB_RE = re.compile(
    r"C\s*1s|Au\s*4f|Ag\s*3d|Cu\s*2p|284\.\d|285\.\d|84\.0|calibrat|referenc|charge[- ]correct|Fermi|E_?F\b",
    re.IGNORECASE,
)

#: Spin-orbit splittings (eV) as tabulated in standard XPS reference data, as (low, high)
#: across common chemical states. Used with a tolerance of max(0.15 eV, 3%) outside the range.
SPIN_ORBIT_SPLITTING: dict[str, tuple[float, float]] = {
    "Al 2p": (0.40, 0.46), "Si 2p": (0.58, 0.65), "P 2p": (0.82, 0.90), "S 2p": (1.15, 1.20),
    "Cl 2p": (1.58, 1.62), "Ti 2p": (5.5, 6.2), "V 2p": (7.3, 7.7), "Cr 2p": (9.2, 9.9),
    "Mn 2p": (11.2, 11.9), "Fe 2p": (12.9, 13.8), "Co 2p": (14.9, 16.1), "Ni 2p": (17.2, 18.4),
    "Cu 2p": (19.7, 20.0), "Zn 2p": (22.9, 23.2), "Ga 2p": (26.8, 27.0), "Ge 3d": (0.55, 0.60),
    "As 3d": (0.68, 0.71), "Se 3d": (0.84, 0.88), "Y 3d": (2.0, 2.1), "Zr 3d": (2.38, 2.43),
    "Nb 3d": (2.7, 2.8), "Mo 3d": (3.10, 3.17), "Ru 3d": (4.10, 4.20), "Pd 3d": (5.24, 5.30),
    "Ag 3d": (5.98, 6.02), "Cd 3d": (6.70, 6.76), "In 3d": (7.52, 7.60), "Sn 3d": (8.40, 8.46),
    "Sb 3d": (9.3, 9.4), "Te 3d": (10.35, 10.45), "I 3d": (11.45, 11.55), "Cs 3d": (13.9, 14.0),
    "Ba 3d": (15.3, 15.35), "La 3d": (16.7, 16.9), "Ce 3d": (18.4, 18.7), "Hf 4f": (1.6, 1.7),
    "Ta 4f": (1.85, 1.95), "W 4f": (2.13, 2.20), "Ir 4f": (2.95, 3.0), "Pt 4f": (3.30, 3.36),
    "Au 4f": (3.65, 3.70), "Pb 4f": (4.84, 4.88), "Bi 4f": (5.28, 5.34),
}  # fmt: skip
#: (2j+1) degeneracy ratio of the j = l + 1/2 and j = l - 1/2 components.
DOUBLET_RATIO = {"p": 2.0, "d": 1.5, "f": 4.0 / 3.0}


@rule(
    "matter_axis_not_reversed",
    part="xaxis",
    tier=("data", "heuristic"),
    family="spectroscopy",
    severity="error",
    blocks_ship=True,
    basis="IUPAC: NMR chemical shift increases to the left; convention: IR wavenumber and XPS "
    "binding energy are plotted high to low",
    fix_hint="Reverse the x axis (ax.invert_xaxis(); mm.fix() does it), or rebuild with the right modality=.",
)
def axis_not_reversed(v: AxesView) -> list[str] | None:
    x0, x1 = v.ax.get_xlim()
    if v.info is not None:
        if v.kind == "xps":
            mod = "XPS"
        elif v.kind == "spectrum":
            m = str(v.data.get("modality") or "").lower()
            mod = _REVERSED_MODALITIES.get(m)
            if mod is None and m != "raman":
                # the data's own unit or label says IR / NMR / XPS whatever modality= said
                text = f"{v.data.get('unit') or ''} {v.data.get('xlabel') or ''}"
                if not _RAMAN.search(text):
                    mod = next((name for name, pat in _REVERSED_AXIS_HINTS if pat.search(plain(text))), None)
        else:
            return None
        if mod is None:
            return None
    else:
        if not v.ax.axison:
            return None
        mod = next((name for name, pat in _REVERSED_AXIS_HINTS if pat.search(plain(v.xlabel))), None)
        if mod is None or _RAMAN.search(v.all_text):
            return None
    if x1 > x0:
        return [f"{v.name} plots its {mod} x axis ascending ({fmt(x0)} to {fmt(x1)}); {mod} is drawn high to low."]
    return []


@rule(
    "matter_xps_missing_calibration",
    part="xaxis",
    tier=("data", "heuristic"),
    family="spectroscopy",
    severity="warning",
    blocks_ship=False,
    basis="convention: XPS binding energies state their charge reference (adventitious C 1s, Au 4f, Fermi edge)",
    fix_hint="State the reference: calibration='C 1s = 284.8 eV' (or Au 4f7/2 = 84.0 eV).",
)
def xps_missing_calibration(v: AxesView) -> list[str] | None:
    if v.info is not None:
        if v.kind != "xps":
            return None
        cal = str(v.data.get("calibration") or "")
        if _XPS_CALIB_RE.search(plain(cal)):
            return []
        return [f"{v.name} states no binding-energy reference (calibration={cal!r})."]
    if not v.ax.axison or not re.search(r"\bbinding\s+energy\b", plain(v.xlabel), re.IGNORECASE):
        return None
    if _XPS_CALIB_RE.search(plain(v.all_text)):
        return []
    return [f"{v.name} plots XPS binding energy without stating the charge reference."]


def _doublets(v: AxesView) -> list[dict]:
    out = []
    measures = v.data.get("component_measures") or {}
    for d in v.data.get("doublets") or ():
        if not isinstance(d, dict):
            continue
        major, minor = measures.get(d.get("major")), measures.get(d.get("minor"))
        if not isinstance(major, dict) or not isinstance(minor, dict):
            continue
        out.append({**d, "major_m": major, "minor_m": minor})
    return out


def _orbital_key(text: str) -> str | None:
    m = re.search(r"([A-Z][a-z]?)\S*\s+(\d)([spdf])", plain(text))
    return f"{m.group(1)} {m.group(2)}{m.group(3)}" if m else None


@rule(
    "matter_xps_doublet_ratio",
    tier="data",
    family="spectroscopy",
    severity="warning",
    blocks_ship=False,
    basis="physics: (2j+1) degeneracy fixes doublet areas at 2:1 (p), 3:2 (d), 4:3 (f)",
    fix_hint="Constrain the doublet's area ratio in the fit to the degeneracy ratio, or explain the deviation.",
)
def xps_doublet_ratio(v: AxesView) -> list[str] | None:
    if v.kind != "xps":
        return None
    ds = _doublets(v)
    if not ds:
        return None
    out = []
    for d in ds:
        orb = str(d.get("orbital") or "")
        want = DOUBLET_RATIO.get(orb)
        a1, a2 = float(d["major_m"].get("area") or 0.0), float(d["minor_m"].get("area") or 0.0)
        if want is None or a2 <= 0:
            continue
        got = a1 / a2
        if abs(got - want) > 0.15 * want:
            out.append(
                f"{v.name}: the {plain(str(d.get('state', '')))} doublet has an area ratio of {got:.2f}; "
                f"a {orb} doublet is {want:.2f} ({d.get('expected_text', '')})."
            )
    return out


@rule(
    "matter_xps_doublet_splitting",
    tier="data",
    family="spectroscopy",
    severity="warning",
    blocks_ship=False,
    basis="reference data: tabulated spin-orbit splittings of each core level",
    fix_hint="Fix the doublet separation in the fit to the core level's tabulated splitting.",
)
def xps_doublet_splitting(v: AxesView) -> list[str] | None:
    if v.kind != "xps":
        return None
    out: list[str] | None = None
    for d in _doublets(v):
        key = _orbital_key(str(d.get("state") or "")) or _orbital_key(str(v.data.get("core_level") or ""))
        if key not in SPIN_ORBIT_SPLITTING:
            continue
        out = out if out is not None else []
        lo, hi = SPIN_ORBIT_SPLITTING[key]
        split = abs(float(d["minor_m"].get("position", np.nan)) - float(d["major_m"].get("position", np.nan)))
        tol = max(0.15, 0.03 * hi)
        if not (lo - tol <= split <= hi + tol):
            ref = f"{lo:g}" if lo == hi else f"{lo:g} to {hi:g}"
            out.append(
                f"{v.name}: the {plain(str(d.get('state', '')))} doublet is split by {split:.2f} eV; "
                f"{key} is split by {ref} eV."
            )
    return out
