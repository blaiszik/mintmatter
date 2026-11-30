"""Battery and electrocatalysis kinetics rules: coulombic efficiency above 100%, Tafel
slopes fitted over too few decades, imaginary phonon modes clipped off the axis."""

from __future__ import annotations

import math

import numpy as np

from ._base import AxesView, rule

#: A cycle's coulombic efficiency above this (%) is not noise: the branches are swapped.
CE_LIMIT = 100.5


@rule(
    "matter_ce_above_100",
    tier="data",
    family="battery",
    severity="warning",
    blocks_ship=False,
    basis="definition: coulombic efficiency is discharge over charge capacity and cannot exceed 100% in a "
    "steady half cell; above it, charge and discharge are usually swapped",
    fix_hint="Check first_branch= (which half-cycle comes first) and which column is charge; report CE ≤ 100%.",
)
def ce_above_100(v: AxesView) -> list[str] | None:
    if v.kind == "gcd":
        ce = v.data.get("coulombic_efficiency_first")
        if ce is None:
            return None
        return [f"{v.name}: the first-cycle coulombic efficiency is {float(ce):.1f}%."] if float(ce) > CE_LIMIT else []
    if v.kind == "cycling":
        out = []
        for name, cell in (v.data.get("cells") or {}).items():
            ce = np.asarray(cell.get("ce", []), dtype=float)
            ce = ce[np.isfinite(ce)]
            if not ce.size:
                continue
            if ce[0] > CE_LIMIT:  # a first cycle above 100%: the formation loss sits on the wrong branch
                out.append(f"{v.name}: {name} starts at a coulombic efficiency of {float(ce[0]):.1f}%.")
            elif float(np.median(ce)) > CE_LIMIT:
                out.append(f"{v.name}: {name} runs at a median coulombic efficiency of {float(np.median(ce)):.1f}%.")
        return out
    return None


@rule(
    "matter_tafel_narrow_window",
    tier="data",
    family="battery",
    severity="warning",
    blocks_ship=False,
    basis="convention: a Tafel slope is fitted over a linear region spanning at least the stated decades of "
    "current (commonly one)",
    fix_hint="Widen fit_range= to span at least fit_decades decades of current, or report the slope as approximate.",
)
def tafel_narrow_window(v: AxesView) -> list[str] | None:
    if v.kind != "tafel":
        return None
    need = float(v.data.get("fit_decades") or 1.0)
    out: list[str] | None = None
    for name, fit in (v.data.get("fits") or {}).items():
        lo, hi = (fit or {}).get("fit_j_range", (None, None))
        if not lo or not hi or lo <= 0 or hi <= 0:
            continue
        out = out if out is not None else []
        decades = math.log10(float(hi) / float(lo))
        if decades < 0.9 * need:  # sampling may trim a stated window slightly; half a decade is not that
            out.append(f"{v.name}: the {name} Tafel slope is fitted over {decades:.2f} decades of current; "
                       f"the stated minimum is {need:g}.")  # fmt: skip
    return out


@rule(
    "matter_phonon_imaginary_clipped",
    tier="data",
    family="battery",
    severity="error",
    blocks_ship=True,
    basis="convention: imaginary (negative) phonon frequencies mark an instability and are shown, not cropped",
    fix_hint="Extend the frequency axis below zero (drop ylim=, or start it below the lowest mode).",
)
def phonon_imaginary_clipped(v: AxesView) -> list[str] | None:
    if v.kind != "phonon":
        return None
    sets = [np.asarray(v.data.get(k), dtype=float) for k in ("frequencies", "overlay") if v.data.get(k) is not None]
    if not sets:
        return None
    low = min(float(np.nanmin(s)) for s in sets)
    tol = float(v.data.get("imaginary_tol") or 0.05)
    ylim = v.data.get("ylim") or v.ax.get_ylim()
    bottom = min(float(ylim[0]), float(ylim[1]))
    if low < -tol and low < bottom:
        unit = v.data.get("unit", "")
        return [f"{v.name}: modes reach {low:.3g} {unit} but the axis starts at {bottom:.3g}, so the imaginary modes are cut off."]
    return []
