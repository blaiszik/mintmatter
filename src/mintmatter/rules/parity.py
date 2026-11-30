"""Parity-plot rules (ML potentials, predicted vs reference): square, n, units, an error metric."""

from __future__ import annotations

import re

from ._base import AxesView, aspect_equal, finding, fmt, label_has_unit, plain, rule

_PARITY_RE = re.compile(
    r"\b(?:dft|predicted|prediction|pred|mlip|ml|true|reference|ref|calculated|computed|experiment(?:al)?|"
    r"measured)\b",
    re.IGNORECASE,
)
_N_RE = re.compile(r"\b[nN]\s*=\s*\d")
_R2_RE = re.compile(r"\bR\s*(?:²|\^?\{?2\}?)|\br²|\bR2\b|coefficient of determination", re.IGNORECASE)
_ERROR_RE = re.compile(r"\b(?:MAE|RMSE|RMS|MAD|MSE|MAPE|error)\b", re.IGNORECASE)


def parity_like(v: AxesView) -> bool:
    if v.info is not None:
        return v.kind in {"parity", "parity_density"}
    xl, yl = plain(v.xlabel), plain(v.ylabel)
    return bool(v.ax.axison and xl != yl and _PARITY_RE.search(xl) and _PARITY_RE.search(yl))


@rule(
    "matter_parity_not_square",
    tier=("data", "heuristic"),
    family="parity",
    severity="error",
    blocks_ship=True,
    basis="convention: a parity plot has equal limits and equal scales, so y = x is the diagonal",
    fix_hint="Set identical xlim and ylim and ax.set_aspect('equal', adjustable='box') (mm.fix() does both).",
)
def parity_not_square(v: AxesView) -> list[str] | None:
    if not parity_like(v):
        return None
    (x0, x1), (y0, y1) = v.ax.get_xlim(), v.ax.get_ylim()
    span = max(abs(x1 - x0), abs(y1 - y0), 1e-12)
    out = []
    if abs(x0 - y0) > 0.02 * span or abs(x1 - y1) > 0.02 * span:
        out.append(f"{v.name} is a parity plot with x {fmt(x0)} to {fmt(x1)} but y {fmt(y0)} to {fmt(y1)}.")
    elif not aspect_equal(v.ax):
        out.append(f"{v.name} is a parity plot drawn with unequal x and y scales.")
    return out


@rule(
    "matter_parity_missing_n",
    tier=("data", "heuristic"),
    family="parity",
    severity="warning",
    blocks_ship=False,
    basis="convention: an error metric is read with the number of points behind it",
    fix_hint="Print 'n = <count>' with the metrics (and the split, e.g. test set).",
)
def parity_missing_n(v: AxesView) -> list[str] | None:
    if not parity_like(v):
        return None
    return [] if _N_RE.search(plain(v.all_text)) else [f"{v.name} is a parity plot that never states n."]


@rule(
    "matter_parity_missing_units",
    tier=("data", "heuristic"),
    family="parity",
    severity="warning",
    blocks_ship=False,
    basis="IUPAC Green Book: both axes of a parity plot carry the quantity's unit",
    fix_hint="Label both axes with the unit: 'DFT force (eV/Å)', 'MLIP force (eV/Å)'.",
)
def parity_missing_units(v: AxesView) -> list[str] | None:
    if not parity_like(v):
        return None
    return [
        finding(f"{v.name} labels its {axis} axis {label.strip()!r} without a unit.",
                part="xaxis" if axis == "x" else "yaxis", text=label.strip())
        for axis, label in (("x", v.xlabel), ("y", v.ylabel))
        if not label.strip() or not label_has_unit(label)
    ]


@rule(
    "matter_parity_r2_only",
    tier=("data", "heuristic"),
    family="parity",
    severity="warning",
    blocks_ship=False,
    basis="convention: R² rewards range, not accuracy; it is reported with an error metric in the data's unit",
    fix_hint="Report MAE or RMSE (with its unit) beside R².",
)
def parity_r2_only(v: AxesView) -> list[str] | None:
    if not parity_like(v):
        return None
    text = plain(v.ax_text if v.info is not None else v.all_text)
    if not _R2_RE.search(text):
        return None
    return [] if _ERROR_RE.search(text) else [f"{v.name} reports R² with no error metric (MAE, RMSE)."]
