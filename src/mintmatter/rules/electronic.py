"""Electronic-structure rules: energies referenced to E_F; a gap stated in text matches the bands."""

from __future__ import annotations

import math
import re

from ._base import AxesView, figure_texts, plain, rule

_FERMI_RE = re.compile(r"E\s*[−\-]\s*E_?\{?F\}?|\bE_?F\b|Fermi|E\s*[−\-]\s*E_?\{?VBM|\bVBM\b", re.IGNORECASE)
#: "Eg = 1.5 eV", "band gap of 1.5 eV", "gap 1.5 eV"; an "optical" gap is another quantity.
GAP_TEXT_RE = re.compile(
    r"(?<!optical )(?<!Tauc )(?:\bE_?\{?g\}?|band\s*gap|\bgap)\s*(?:=|:|≈|~|of|is|at)?\s*(?:about\s+|~\s*)?"
    r"(\d+(?:\.\d+)?)\s*eV",
    re.IGNORECASE,
)


def band_gap(v: AxesView) -> float | None:
    """The gap the panel computed from its bands (None for a metal)."""
    if v.data.get("metallic"):
        return None
    g = v.data.get("band_gap")
    try:
        g = float(g)
    except (TypeError, ValueError):
        return None
    return g if math.isfinite(g) and g > 0 else None


@rule(
    "matter_band_missing_fermi",
    part="yaxis",
    tier=("data", "heuristic"),
    family="electronic",
    severity="warning",
    blocks_ship=False,
    basis="convention: band energies are referenced to E_F (or the VBM), the zero drawn and the axis "
    "labelled E − E_F",
    fix_hint="Shift energies by E_F, label the axis 'E − E_F (eV)' and draw a dashed line at 0.",
)
def band_missing_fermi(v: AxesView) -> list[str] | None:
    if v.info is not None:
        if v.kind != "band_dos":
            return None
        window = v.data.get("ylim")
        lo, hi = sorted(window if window is not None and len(window) == 2 else v.ax.get_ylim())
        if not lo < 0 < hi:
            return [f"{v.name} draws bands from {lo:.3g} to {hi:.3g} eV, a window that leaves out E_F (0)."]
        return [] if _FERMI_RE.search(plain(v.all_text)) else [f"{v.name} never says its energies are E − E_F."]
    if not v.ax.axison:
        return None
    text = plain(v.title + " " + v.ylabel + " " + " ".join(figure_texts(v.fig)))
    if not (re.search(r"\bband", text, re.IGNORECASE) and re.search(r"\beV\b|energy", plain(v.ylabel), re.IGNORECASE)):
        return None
    return [] if _FERMI_RE.search(plain(v.all_text)) else [
        f"{v.name} plots electronic bands without referencing the Fermi level (E − E_F)."
    ]


@rule(
    "matter_band_gap_text",
    tier="data",
    family="electronic",
    severity="error",
    blocks_ship=True,
    basis="consistency: a gap written on the figure must be the gap of the plotted bands",
    fix_hint="Write the gap the bands give (mm.facts(exp) lists it), or say which other gap the text means.",
)
def band_gap_text(v: AxesView) -> list[str] | None:
    if v.kind != "band_dos":
        return None
    gap = band_gap(v)
    if gap is None:
        return None
    stated = []
    for t in [v.title, *v.texts(), *figure_texts(v.fig)]:
        for m in GAP_TEXT_RE.finditer(plain(t)):
            stated.append((float(m.group(1)), m.group(0).strip()))
    if not stated:
        return None
    out = []
    for val, text in dict.fromkeys(stated):
        if abs(val - gap) > max(0.05, 0.03 * gap):
            out.append(f"{v.name}: the figure says {text!r}, but the plotted bands give a {gap:.3g} eV gap.")
    return out
