"""Reflection positions from a cell and a wavelength.

``d_spacing(cell, hkl)`` works for any cell through the reciprocal metric tensor;
``bragg_positions(cell, wavelength, two_theta_range, centering=...)`` lists the reflections
that fall in a 2θ window, removes those a lattice centring forbids (P, I, F, A, B, C, R),
and merges reflections that land on the same position (symmetry-equivalent planes, and any
accidental coincidence of d) into one entry with its multiplicity.

Only lattice-centring extinctions are applied. Screw axes and glide planes forbid further
reflections (rutile's (100), diamond's (200)); those still appear here, so treat the list as
the positions a phase *can* diffract at, not as a simulated pattern.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ._core import fail

__all__ = ["Reflection", "allowed", "bragg_positions", "cell_matrix", "centering_of", "d_spacing", "hkl_label"]

_CENTERINGS = ("P", "I", "F", "A", "B", "C", "R")


def cell_matrix(cell: Any) -> np.ndarray:
    """The cell as a 3 × 3 matrix whose rows are the lattice vectors (Å).

    Accepts that matrix, six numbers ``(a, b, c, alpha, beta, gamma)`` (Å, °) or a mapping
    with those keys (angles default to 90°).
    """
    if isinstance(cell, Mapping):
        if not all(k in cell for k in ("a", "b", "c")):
            fail(f"cell has keys {sorted(map(str, cell))}; it needs a, b, c (and optionally alpha, beta, gamma).",
                 "Pass cell={'a': 5.64, 'b': 5.64, 'c': 5.64, 'alpha': 90, 'beta': 90, 'gamma': 90}.")  # fmt: skip
        cell = [cell["a"], cell["b"], cell["c"], cell.get("alpha", 90.0), cell.get("beta", 90.0), cell.get("gamma", 90.0)]
    try:
        arr = np.asarray(cell, dtype=float)
    except (TypeError, ValueError):
        fail("cell must be a 3 × 3 matrix of lattice vectors or six numbers (a, b, c, α, β, γ).",
             "Pass the Structure's cell (mm.read('x.cif').cell) or (a, b, c, alpha, beta, gamma).")  # fmt: skip
    if arr.shape == (6,):
        a, b, c, al, be, ga = arr
        if min(a, b, c) <= 0 or not all(0.0 < x < 180.0 for x in (al, be, ga)):
            fail("cell lengths must be positive and angles between 0 and 180°.", "Pass (a, b, c) in Å and angles in °.")
        ca, cb, cg = (math.cos(math.radians(x)) for x in (al, be, ga))
        sg = math.sin(math.radians(ga))
        cz2 = 1.0 - ca**2 - cb**2 - cg**2 + 2.0 * ca * cb * cg
        if cz2 <= 0:
            fail("These cell angles do not form a cell (zero or negative volume).", "Check alpha, beta and gamma.")
        arr = np.array([
            [a, 0.0, 0.0],
            [b * cg, b * sg, 0.0],
            [c * cb, c * (ca - cb * cg) / sg, c * math.sqrt(cz2) / sg],
        ])  # fmt: skip
    if arr.shape != (3, 3) or not np.all(np.isfinite(arr)):
        fail(f"cell has shape {arr.shape}; it must be 3 × 3 (rows are lattice vectors) or six numbers.",
             "Pass the Structure's cell (mm.read('x.cif').cell) or (a, b, c, alpha, beta, gamma).")  # fmt: skip
    if abs(float(np.linalg.det(arr))) < 1e-9:
        fail("The cell vectors are coplanar (zero volume).", "Pass three independent lattice vectors.")
    return arr


def _reciprocal_metric(cell: np.ndarray) -> np.ndarray:
    return np.linalg.inv(cell @ cell.T)


def d_spacing(cell: Any, hkl: Sequence[int]) -> float:
    """Interplanar spacing d (Å) of plane (hkl): ``1 / sqrt(hᵀ G* h)``, G* the reciprocal metric."""
    h = np.asarray(hkl, dtype=float)
    if h.shape != (3,) or not np.any(h):
        fail(f"hkl must be three integers, not all zero; got {hkl!r}.", "Pass e.g. (1, 1, 1).")
    q2 = float(h @ _reciprocal_metric(cell_matrix(cell)) @ h)
    return 1.0 / math.sqrt(q2)


def centering_of(spacegroup: Any) -> str:
    """The lattice-centring letter of a Hermann–Mauguin symbol ("Fm-3m" -> "F", "R-3m" -> "R")."""
    text = str(getattr(spacegroup, "symbol", spacegroup) or "").strip()
    if not text or text[0].upper() not in _CENTERINGS:
        fail(f"Cannot read a lattice centring from {spacegroup!r}.",
             "Pass centering= one of P, I, F, A, B, C, R, or a space-group symbol such as 'Fm-3m'.")  # fmt: skip
    return text[0].upper()


def _hexagonal_axes(cell: np.ndarray) -> bool:
    a, b = np.linalg.norm(cell[0]), np.linalg.norm(cell[1])
    gamma = math.degrees(math.acos(float(cell[0] @ cell[1]) / (a * b)))
    return abs(a - b) < 1e-3 * a and abs(gamma - 120.0) < 0.05


def allowed(hkl: Sequence[int], centering: str | None, *, hexagonal_axes: bool = True) -> bool:
    """True when the lattice centring does not extinguish (hkl).

    P: none. I: h+k+l even. F: h, k, l all even or all odd. A: k+l even. B: h+l even.
    C: h+k even. R on hexagonal axes (obverse): −h+k+l = 3n; on rhombohedral axes the cell
    is primitive (``hexagonal_axes=False``).
    """
    h, k, l = (int(x) for x in hkl)
    c = (centering or "P").upper()
    if c == "P":
        return True
    if c == "I":
        return (h + k + l) % 2 == 0
    if c == "F":
        return len({h % 2, k % 2, l % 2}) == 1
    if c == "A":
        return (k + l) % 2 == 0
    if c == "B":
        return (h + l) % 2 == 0
    if c == "C":
        return (h + k) % 2 == 0
    if c == "R":
        return (-h + k + l) % 3 == 0 if hexagonal_axes else True
    fail(f"centering={centering!r} is not a lattice centring.", f"Use one of {', '.join(_CENTERINGS)}.")


def hkl_label(hkl: Sequence[int]) -> str:
    """"(111)", "(1-10)"; indices of two digits are spaced: "(10 0 2)"."""
    idx = [int(x) for x in hkl]
    sep = " " if any(abs(i) > 9 for i in idx) else ""
    return "(" + sep.join(str(i) for i in idx) + ")"


@dataclass(frozen=True)
class Reflection:
    """One position in a pattern: 2θ (°), d (Å), a representative (hkl), and every (hkl) there."""

    two_theta: float
    d: float
    hkl: tuple[int, int, int]
    multiplicity: int
    hkls: tuple[tuple[int, int, int], ...] = field(repr=False)

    @property
    def label(self) -> str:
        return hkl_label(self.hkl)


def _representative(hkls: Sequence[tuple[int, int, int]]) -> tuple[int, int, int]:
    """The conventional name of a set of planes: fewest negative indices, then the largest
    indices first ((200) over (020) over (002); (101) over (0-11))."""
    return max(hkls, key=lambda h: (sum(i >= 0 for i in h), h))


def bragg_positions(
    cell: Any,
    wavelength: float,
    two_theta_range: Sequence[float],
    *,
    centering: str | None = None,
    max_index: int | None = None,
    merge_tol: float = 1e-4,
) -> list[Reflection]:
    """The reflections of ``cell`` that fall in ``two_theta_range`` at ``wavelength`` (Å).

    ``centering`` is a centring letter (P, I, F, A, B, C, R) or a space-group symbol whose
    first letter is one (``"Fm-3m"``); ``None`` applies no extinctions. Indices run to the
    bound the 2θ window implies on each axis (``|h| <= |a| / d_min``), capped at
    ``max_index`` when given. Reflections whose 2θ agree within ``merge_tol`` degrees are
    merged into one :class:`Reflection` (its ``multiplicity`` counts the merged hkl), sorted
    by 2θ. Only centring extinctions are applied (see the module docstring).
    """
    mat = cell_matrix(cell)
    try:
        lam = float(wavelength)
    except (TypeError, ValueError):
        fail(f"wavelength must be a number in Å, got {wavelength!r}.", "Pass e.g. wavelength=1.540562 (Cu Kα1).")
    if not (math.isfinite(lam) and lam > 0):
        fail(f"wavelength must be positive, got {wavelength!r}.", "Pass the X-ray wavelength in Å.")
    try:
        lo, hi = (float(x) for x in two_theta_range)
    except (TypeError, ValueError):
        fail("two_theta_range must be two angles (°).", "Pass e.g. (20, 80).")
    if not (0.0 <= lo < hi <= 180.0):
        fail(f"two_theta_range {two_theta_range!r} must rise within 0 to 180°.", "Pass e.g. (20, 80).")
    cent = centering_of(centering) if centering is not None else "P"
    hex_axes = _hexagonal_axes(mat)
    d_min = lam / (2.0 * math.sin(math.radians(hi / 2.0)))
    bounds = [math.floor(float(np.linalg.norm(v)) / d_min + 1e-9) for v in mat]
    if max_index is not None:
        cap = int(max_index)
        if cap < 1:
            fail(f"max_index must be at least 1, got {max_index!r}.", "Pass a positive integer or leave it out.")
        bounds = [min(b, cap) for b in bounds]
    gstar = _reciprocal_metric(mat)
    found: list[tuple[float, float, tuple[int, int, int]]] = []
    ranges = [range(-b, b + 1) for b in bounds]
    for h in itertools.product(*ranges):
        if not any(h) or not allowed(h, cent, hexagonal_axes=hex_axes):
            continue
        hv = np.asarray(h, dtype=float)
        d = 1.0 / math.sqrt(float(hv @ gstar @ hv))
        s = lam / (2.0 * d)
        if s >= 1.0:
            continue
        tt = math.degrees(2.0 * math.asin(s))
        if lo <= tt <= hi:
            found.append((tt, d, h))  # type: ignore[arg-type]
    found.sort()
    out: list[Reflection] = []
    group: list[tuple[float, float, tuple[int, int, int]]] = []

    def close() -> None:
        if group:
            hkls = tuple(g[2] for g in group)
            out.append(Reflection(group[0][0], group[0][1], _representative(hkls), len(hkls), hkls))

    for item in found:
        if group and item[0] - group[0][0] > merge_tol:
            close()
            group = []
        group.append(item)
    close()
    return out
