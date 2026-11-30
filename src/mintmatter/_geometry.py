"""Structure geometry: bonds, coordination polyhedra, boundary completion, supercells, views.

Pure NumPy, operating on :class:`mintmatter.io.Structure`. Distances are in Å; image offsets
are integer lattice translations, so atom ``j`` with image ``n`` sits at ``frac[j] + n``.

Bonding rule: atoms i and j are bonded when ``d <= tolerance * (r_i + r_j)`` with Cordero
covalent radii (table in ``mintmatter.io._elements``) and ``d >= 0.4`` Å. In a periodic
structure that contains anions (N O F S Cl Se Br Te I), contacts between a metal and any
non-anion (Sr-Ti, Li-Co, Fe-P) are cation-cation contacts, not bonds, and are dropped. Each
bond is labelled ``metallic`` (two metals), ``ionic`` (Pauling electronegativity difference
>= 1.7, Pauling's 50 % ionic-character point) or ``covalent``.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from .io._elements import ALKALI, ANIONS, NONMETALS, Z, chi, radius
from .io._errors import fail
from .io.datasets import Structure

DEFAULT_TOLERANCE = 1.15
MIN_DISTANCE = 0.4
IONIC_DELTA_CHI = 1.7


# --------------------------------------------------------------------------- #
# Result types
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, eq=False)
class Bonds:
    """Bonds as index pairs ``(i, j)`` with ``i <= j``; atom j is taken at image ``images[k]``."""

    pairs: np.ndarray        # (M, 2) int
    images: np.ndarray       # (M, 3) int; nonzero where the bond crosses a cell face
    lengths: np.ndarray      # (M,) Å
    kinds: tuple[str, ...]   # "covalent" | "ionic" | "metallic"

    def __len__(self) -> int:
        return len(self.pairs)

    @property
    def crossing(self) -> np.ndarray:
        """Bool mask of bonds whose second atom is a periodic image."""
        return np.any(self.images != 0, axis=1)


@dataclass(frozen=True, eq=False)
class Polyhedron:
    """A coordination polyhedron. ``images`` are ligand offsets relative to the centre's cell."""

    center: int
    ligands: tuple[int, ...]
    images: np.ndarray       # (k, 3) int
    coordination: int
    shape: str               # "octahedron", "tetrahedron", "square planar", ...
    distortion: float        # RMS angle deviation from the ideal shape, degrees
    distances: np.ndarray    # (k,) centre-ligand distances, Å
    vertices: np.ndarray     # (k, 3) Cartesian ligand positions, Å


@dataclass(frozen=True, eq=False)
class DrawingSet:
    """A finite set of atoms to draw, built from a periodic structure.

    ``structure`` is non-periodic (``cell`` None) and keeps the parent's formula; ``site[k]``
    and ``image[k]`` say which original site atom k is and which cell it sits in. ``cell`` is
    the parent cell, for drawing the outline. ``bonds`` and ``polyhedra`` index the drawing set.
    """

    structure: Structure
    site: np.ndarray            # (M,) int
    image: np.ndarray           # (M, 3) int
    cell: np.ndarray | None
    bonds: np.ndarray           # (B, 2) int
    bond_kinds: tuple[str, ...]
    polyhedra: tuple[Polyhedron, ...]


# --------------------------------------------------------------------------- #
# Neighbour search
# --------------------------------------------------------------------------- #


def _is_metal(sym: str) -> bool:
    return sym not in NONMETALS


def _check(structure: Structure) -> None:
    if not isinstance(structure, Structure):
        fail(f"Expected a mintmatter Structure, got {type(structure).__name__}.",
             fix_hint="Read a file with mintmatter.io.read(path) or build a Structure first.")


def _neighbors(structure: Structure, rmax: float, pbc: bool = True
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Directed pairs (i, j, image, d) with MIN_DISTANCE <= d <= rmax, every image included."""
    cart = structure.cart
    if structure.cell is None or not pbc:
        diff = cart[None, :, :] - cart[:, None, :]
        d = np.linalg.norm(diff, axis=2)
        i, j = np.nonzero((d <= rmax) & (d >= MIN_DISTANCE))
        return i, j, np.zeros((len(i), 3), dtype=int), d[i, j]
    cell = structure.cell
    recip = np.linalg.inv(cell)  # columns are reciprocal vectors (no 2π)
    reach = np.ceil(rmax * np.linalg.norm(recip, axis=0) + 1e-9).astype(int)
    # Positions relative to the wrapped cell keep the image search symmetric.
    frac = structure.frac
    shift = -np.floor(frac + 1e-9)
    base = (frac + shift) @ cell
    out_i, out_j, out_n, out_d = [], [], [], []
    for img in itertools.product(*(range(-r - 1, r + 2) for r in reach)):
        t = np.asarray(img, dtype=float) @ cell
        diff = base[None, :, :] + t - base[:, None, :]
        d = np.linalg.norm(diff, axis=2)
        i, j = np.nonzero((d <= rmax) & (d >= MIN_DISTANCE))
        if len(i):
            out_i.append(i)
            out_j.append(j)
            out_n.append(np.tile(img, (len(i), 1)))
            out_d.append(d[i, j])
    if not out_i:
        e = np.zeros(0, dtype=int)
        return e, e, np.zeros((0, 3), dtype=int), np.zeros(0)
    i = np.concatenate(out_i)
    j = np.concatenate(out_j)
    # Undo the wrapping so images are relative to the structure's own frac coordinates.
    nimg = np.concatenate(out_n) + (shift[j] - shift[i]).astype(int)
    return i, j, nimg, np.concatenate(out_d)


def _has_anions(symbols: Iterable[str]) -> bool:
    return any(s in ANIONS for s in symbols)


def guess_bonds(structure: Structure, *, tolerance: float = DEFAULT_TOLERANCE, pbc: bool = True,
                cation_cation: bool | None = None) -> Bonds:
    """Bonds from covalent radii, with every periodic image a bond can reach.

    ``tolerance`` multiplies the sum of covalent radii. ``cation_cation`` keeps (True) or drops
    (False) metal-metal and metal-non-anion contacts; None drops them in periodic structures
    that contain anions and keeps them otherwise (metal clusters, molecules, alloys).
    """
    _check(structure)
    if not 0.5 < tolerance < 2.0:
        fail(f"guess_bonds: tolerance {tolerance} is outside 0.5-2.0.",
             fix_hint="Use a factor near 1.1-1.25 on the sum of covalent radii.")
    syms = structure.symbols
    r = np.array([radius(s) for s in syms])
    periodic = structure.cell is not None and pbc
    if cation_cation is None:
        cation_cation = not (periodic and _has_anions(syms))
    i, j, img, d = _neighbors(structure, tolerance * 2 * float(r.max()), pbc)
    keep = d <= tolerance * (r[i] + r[j])
    # One record per bond: i < j, or i == j with the image pointing "forward".
    forward = img[np.arange(len(img)), np.argmax(img != 0, axis=1)] > 0 if len(img) else keep
    keep &= (i < j) | ((i == j) & forward)
    metal = np.array([_is_metal(s) for s in syms])
    anion = np.array([s in ANIONS for s in syms])
    if not cation_cation:
        keep &= ~((metal[i] & ~anion[j]) | (metal[j] & ~anion[i]))
    i, j, img, d = i[keep], j[keep], img[keep], d[keep]
    order = np.lexsort((d, j, i))
    i, j, img, d = i[order], j[order], img[order], d[order]
    kinds = []
    for a, b in zip(i, j):
        if metal[a] and metal[b]:
            kinds.append("metallic")
        elif abs(chi(syms[a]) - chi(syms[b])) >= IONIC_DELTA_CHI:
            kinds.append("ionic")
        else:
            kinds.append("covalent")
    return Bonds(pairs=np.stack([i, j], axis=1).astype(int) if len(i) else np.zeros((0, 2), int),
                 images=img.astype(int), lengths=d, kinds=tuple(kinds))


# --------------------------------------------------------------------------- #
# Polyhedra
# --------------------------------------------------------------------------- #


def _unit(v: Sequence[Sequence[float]]) -> np.ndarray:
    a = np.asarray(v, dtype=float)
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def _ring(k: int, z: float = 0.0, phase: float = 0.0, r: float = 1.0) -> list[list[float]]:
    return [[r * math.cos(phase + 2 * math.pi * m / k), r * math.sin(phase + 2 * math.pi * m / k),
             z] for m in range(k)]


def _ideal_shapes() -> dict[int, list[tuple[str, np.ndarray]]]:
    tet = [[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]
    octa = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]
    prism = _ring(3, 0.5, 0, 1 / math.sqrt(3)) + _ring(3, -0.5, 0, 1 / math.sqrt(3))
    h = 0.4204  # square antiprism with all edges equal (square side 1)
    sap = _ring(4, h, 0, 1 / math.sqrt(2)) + _ring(4, -h, math.pi / 4, 1 / math.sqrt(2))
    ta, tb = math.radians(35.2), math.radians(73.5)  # Hoard-Silverton D2d dodecahedron
    dod = [[math.sin(ta), 0, math.cos(ta)], [-math.sin(ta), 0, math.cos(ta)],
           [0, math.sin(ta), -math.cos(ta)], [0, -math.sin(ta), -math.cos(ta)],
           [math.sin(tb), 0, -math.cos(tb)], [-math.sin(tb), 0, -math.cos(tb)],
           [0, math.sin(tb), math.cos(tb)], [0, -math.sin(tb), math.cos(tb)]]
    phi = (1 + math.sqrt(5)) / 2
    ico = [p for a in (1, -1) for b in (phi, -phi)
           for p in ([0, a, b], [a, b, 0], [b, 0, a])]
    cubo = [p for a in (1, -1) for b in (1, -1) for p in ([a, b, 0], [a, 0, b], [0, a, b])]
    shapes = {
        3: [("trigonal planar", _ring(3)), ("trigonal pyramid", tet[1:]),
            ("T-shaped", [[1, 0, 0], [-1, 0, 0], [0, 1, 0]])],
        4: [("tetrahedron", tet), ("square planar", _ring(4)),
            ("seesaw", [[0, 0, 1], [0, 0, -1], *_ring(3)[:2]])],
        5: [("trigonal bipyramid", [[0, 0, 1], [0, 0, -1], *_ring(3)]),
            ("square pyramid", octa[:5])],
        6: [("octahedron", octa), ("trigonal prism", prism), ("hexagonal planar", _ring(6))],
        7: [("pentagonal bipyramid", [[0, 0, 1], [0, 0, -1], *_ring(5)]),
            ("capped octahedron", [*octa, list(np.ones(3) / math.sqrt(3))]),
            ("capped trigonal prism", [*prism, [0.5, math.sqrt(3) / 2, 0]])],
        8: [("cube", [[a, b, c] for a in (1, -1) for b in (1, -1) for c in (1, -1)]),
            ("square antiprism", sap), ("dodecahedron", dod),
            ("hexagonal bipyramid", [[0, 0, 1], [0, 0, -1], *_ring(6)])],
        12: [("cuboctahedron", cubo), ("icosahedron", ico)],
    }
    return {k: [(name, np.sort(_angles(_unit(v)))) for name, v in lst] for k, lst in shapes.items()}


def _angles(u: np.ndarray) -> np.ndarray:
    iu = np.triu_indices(len(u), 1)
    cos = np.clip(u @ u.T, -1.0, 1.0)[iu]
    return np.degrees(np.arccos(cos))


_SHAPES: dict[int, list[tuple[str, np.ndarray]]] = {}


def classify_shape(vectors: np.ndarray) -> tuple[str, float]:
    """Shape label and RMS angular deviation (degrees) for centre-to-ligand ``vectors``.

    Compares the sorted ligand-centre-ligand angles with those of ideal polyhedra of the same
    coordination number, which is independent of how the ligands are ordered.
    """
    if not _SHAPES:
        _SHAPES.update(_ideal_shapes())
    k = len(vectors)
    refs = _SHAPES.get(k)
    if not refs:
        return f"{k}-coordinate", float("nan")
    ang = np.sort(_angles(_unit(vectors)))
    best = min(((name, float(np.sqrt(np.mean((ang - ref) ** 2)))) for name, ref in refs),
               key=lambda t: t[1])
    return best


def _as_set(value: str | Iterable[str] | None) -> set[str] | None:
    if value is None:
        return None
    return {value} if isinstance(value, str) else set(value)


def find_polyhedra(structure: Structure, *, centers: str | Iterable[str | int] | None = None,
                   ligands: str | Iterable[str] | None = None, cutoff: float | None = None,
                   tolerance: float = DEFAULT_TOLERANCE) -> tuple[Polyhedron, ...]:
    """Coordination polyhedra around cations.

    ``ligands``: species at the vertices (default: the anions present, N O F S Cl Se Br Te I).
    ``centers``: element symbols or site indices. By default every site less electronegative
    than the ligands with 4-8 ligand neighbours, except that alkali-metal centres are left out
    when another cation also qualifies (Li in LiCoO2 is drawn as a sphere between CoO6 layers).
    ``cutoff``: maximum centre-ligand distance in Å. By default ``tolerance`` times the sum of
    covalent radii, keeping only ligands within 1.3 times the nearest one, so a second shell
    of long contacts does not inflate the coordination number.
    """
    _check(structure)
    syms = structure.symbols
    present = set(syms)
    lig = _as_set(ligands)
    lig = (lig if lig is not None else ANIONS) & present
    if cutoff is not None and cutoff <= MIN_DISTANCE:
        fail(f"find_polyhedra: cutoff {cutoff} Å is too short.", fix_hint="Use a cutoff in Å, "
             "a little beyond the longest centre-ligand bond (e.g. 2.6 for most oxides).")
    explicit_sites: set[int] | None = None
    if centers is None:
        chi_lig = min((chi(s) for s in lig), default=0.0)
        cand = {k for k, s in enumerate(syms) if s not in lig and chi(s) < chi_lig}
    else:
        items = [centers] if isinstance(centers, (str, int)) else list(centers)
        explicit_sites = set()
        for c in items:
            if isinstance(c, (int, np.integer)):
                if not 0 <= int(c) < len(syms):
                    fail(f"find_polyhedra: centre index {c} out of range.",
                         fix_hint=f"Use site indices 0-{len(syms) - 1}, or element symbols.")
                explicit_sites.add(int(c))
            else:
                explicit_sites |= {k for k, s in enumerate(syms) if s == c}
        cand = explicit_sites
    if not cand or not lig:
        return ()
    rc = max(radius(syms[k]) for k in cand)
    rl = max(radius(s) for s in lig)
    rmax = cutoff if cutoff is not None else tolerance * (rc + rl)
    i, j, img, d = _neighbors(structure, rmax)
    lig_mask = np.array([s in lig for s in syms])
    r = np.array([radius(s) for s in syms])
    found: list[Polyhedron] = []
    for c in sorted(cand):
        sel = (i == c) & lig_mask[j]
        if cutoff is None:
            sel &= d <= tolerance * (r[c] + r[j])
        if not sel.any():
            continue
        dj, jj, nn = d[sel], j[sel], img[sel]
        if cutoff is None:
            near = dj <= 1.3 * dj.min()
            dj, jj, nn = dj[near], jj[near], nn[near]
        order = np.lexsort((jj, dj))
        dj, jj, nn = dj[order], jj[order], nn[order]
        cn = len(jj)
        lo = 3 if explicit_sites is not None else 4
        hi = 12 if explicit_sites is not None else 8
        if not lo <= cn <= hi:
            continue
        if structure.cell is not None:
            verts = (structure.frac[jj] + nn) @ structure.cell
        else:
            verts = structure.cart[jj]
        shape, dist = classify_shape(verts - structure.cart[c])
        found.append(Polyhedron(center=c, ligands=tuple(int(x) for x in jj),
                                images=nn.astype(int), coordination=cn, shape=shape,
                                distortion=dist, distances=dj, vertices=verts))
    if centers is None:
        species = {syms[p.center] for p in found}
        if species & ALKALI and species - ALKALI:
            found = [p for p in found if syms[p.center] not in ALKALI]
    return tuple(found)


# --------------------------------------------------------------------------- #
# Boundary completion
# --------------------------------------------------------------------------- #


def _boundary_atoms(structure: Structure, tol: float) -> list[tuple[int, tuple[int, int, int]]]:
    """(site, image) for every atom in the closed unit cell [0, 1]^3, faces/edges/corners
    repeated. Images are relative to the structure's own fractional coordinates."""
    cell, frac = structure.cell, structure.frac
    tol_f = tol * np.linalg.norm(np.linalg.inv(cell), axis=0)
    out = []
    for s in range(len(frac)):
        f = frac[s]
        base = -np.floor(f + tol_f)
        wrapped = f + base
        options = [[0, 1] if wrapped[k] < tol_f[k] else [0] for k in range(3)]
        for extra in itertools.product(*options):
            out.append((s, tuple(int(v) for v in base + np.array(extra))))
    return out


def complete_boundary(structure: Structure, *, tol: float = 0.05,
                      polyhedra: Sequence[Polyhedron] | None = None,
                      bonds: Bonds | None = None,
                      polyhedron_images: Literal["all", "one"] = "all") -> DrawingSet:
    """Atoms of one closed unit cell plus the ligands that close its polyhedra.

    Atoms within ``tol`` Å of a cell face are repeated on the opposite face (edges and corners
    likewise). With ``polyhedron_images="all"`` (default, the crystallographic convention)
    every drawn image of a centre gets its polyhedron (rock salt: 14 edge-sharing octahedra).
    ``"one"`` deduplicates periodic images: one polyhedron per site, on the image nearest the
    cell centre, then the one with fewest ligands outside the cell (rock salt: 4); the other
    images stay as bare atoms. A polyhedron gets all its ligands, adding atoms outside the
    cell where it straddles the boundary.
    ``polyhedra`` and ``bonds`` default to :func:`find_polyhedra` and :func:`guess_bonds`.
    """
    if polyhedron_images not in ("one", "all"):
        fail(f"polyhedron_images={polyhedron_images!r} is not 'one' or 'all'.",
             fix_hint="Pass polyhedron_images='all' (every drawn image) or 'one' (one per site).")
    _check(structure)
    if structure.cell is None:
        fail("complete_boundary needs a periodic structure (cell is None).",
             fix_hint="Molecules need no boundary completion; draw structure.cart directly.")
    polys = find_polyhedra(structure) if polyhedra is None else tuple(polyhedra)
    bnds = guess_bonds(structure) if bonds is None else bonds
    keys: list[tuple[int, tuple[int, int, int]]] = []
    index: dict[tuple[int, tuple[int, int, int]], int] = {}

    def add(site: int, img: tuple[int, int, int]) -> int:
        key = (site, img)
        if key not in index:
            index[key] = len(keys)
            keys.append(key)
        return index[key]

    for site, img in _boundary_atoms(structure, tol):
        add(site, img)
    by_center = {p.center: p for p in polys}
    drawn_polys: list[tuple[int, list[int], Polyhedron]] = []
    n_cell_atoms = len(keys)  # snapshot: ligands added below are not new centres
    chosen: dict[int, tuple[int, int, int]] | None = None
    if polyhedron_images == "one":
        mid = np.full(3, 0.5) @ structure.cell
        ranked: dict[int, tuple[float, int, int, tuple[int, int, int]]] = {}
        for order, (site, img) in enumerate(keys[:n_cell_atoms]):
            p = by_center.get(site)
            if p is None:
                continue
            centre = (structure.frac[site] + np.asarray(img)) @ structure.cell
            lig_frac = structure.frac[np.asarray(p.ligands, int)] + np.asarray(p.images) + np.asarray(img)
            outside = int(np.sum(np.any((lig_frac < -1e-6) | (lig_frac > 1 + 1e-6), axis=1)))
            key = (round(float(np.linalg.norm(centre - mid)), 6), outside, order, img)
            if site not in ranked or key < ranked[site]:
                ranked[site] = key
        chosen = {site: k[3] for site, k in ranked.items()}
    for site, img in keys[:n_cell_atoms]:
        p = by_center.get(site)
        if p is None or (chosen is not None and chosen.get(site) != img):
            continue
        c_idx = index[(site, img)]
        lig_idx = [add(int(j), tuple(int(a + b) for a, b in zip(img, m)))
                   for j, m in zip(p.ligands, p.images)]
        drawn_polys.append((c_idx, lig_idx, p))

    site_arr = np.array([k[0] for k in keys], dtype=int)
    img_arr = np.array([k[1] for k in keys], dtype=int).reshape(-1, 3)
    cart = (structure.frac[site_arr] + img_arr) @ structure.cell

    adjacency: dict[int, list[tuple[int, tuple[int, int, int], str]]] = {}
    for (a, b), m, kind in zip(bnds.pairs, bnds.images, bnds.kinds):
        mt = tuple(int(v) for v in m)
        adjacency.setdefault(int(a), []).append((int(b), mt, kind))
        adjacency.setdefault(int(b), []).append((int(a), tuple(-v for v in mt), kind))
    bond_list: list[tuple[int, int]] = []
    bond_kinds: list[str] = []
    for a_idx, (site, img) in enumerate(keys):
        for other, m, kind in adjacency.get(site, ()):
            b_idx = index.get((other, tuple(x + y for x, y in zip(img, m))))
            if b_idx is not None and a_idx < b_idx:
                bond_list.append((a_idx, b_idx))
                bond_kinds.append(kind)

    polys_out = tuple(
        replace(p, center=c_idx, ligands=tuple(lig_idx), images=np.zeros((len(lig_idx), 3), int),
                vertices=cart[lig_idx])
        for c_idx, lig_idx, p in drawn_polys
    )
    occ = structure.occupancy[site_arr] if structure.occupancy is not None else None
    labels = tuple(structure.labels[s] for s in site_arr) if structure.labels else None
    drawn = Structure(
        symbols=tuple(structure.symbols[s] for s in site_arr), cart=cart, cell=None,
        spacegroup=structure.spacegroup, formula=structure.formula,
        source={**structure.source, "drawing": "complete_boundary"},
        occupancy=occ, labels=labels,
    )
    return DrawingSet(structure=drawn, site=site_arr, image=img_arr, cell=structure.cell,
                      bonds=np.array(bond_list, dtype=int).reshape(-1, 2),
                      bond_kinds=tuple(bond_kinds), polyhedra=polys_out)


# --------------------------------------------------------------------------- #
# Supercell, formula, view
# --------------------------------------------------------------------------- #


def supercell(structure: Structure, reps: Sequence[int]) -> Structure:
    """Repeat a periodic structure ``(na, nb, nc)`` times along a, b, c."""
    _check(structure)
    if structure.cell is None:
        fail("supercell needs a periodic structure (cell is None).",
             fix_hint="Only crystals can be repeated.")
    try:
        na, nb, nc = (int(v) for v in reps)
    except (TypeError, ValueError):
        fail(f"supercell: {reps!r} is not three integers.", fix_hint="Pass e.g. (2, 2, 1).")
    if min(na, nb, nc) < 1 or [na, nb, nc] != [float(v) for v in reps]:
        fail(f"supercell: repetitions {tuple(reps)} must be positive integers.",
             fix_hint="Pass e.g. (2, 2, 1).")
    n = np.array([na, nb, nc])
    shifts = np.array(list(itertools.product(range(na), range(nb), range(nc))))
    frac = ((structure.frac[None, :, :] + shifts[:, None, :]) / n).reshape(-1, 3)
    cell = structure.cell * n[:, None]
    m = len(shifts)
    return Structure(
        symbols=structure.symbols * m, cart=frac @ cell, cell=cell, frac=frac,
        spacegroup=structure.spacegroup, formula=structure.formula,
        source={**structure.source, "supercell": [na, nb, nc]},
        occupancy=None if structure.occupancy is None else np.tile(structure.occupancy, m),
        labels=None if structure.labels is None else structure.labels * m,
    )


_SUB = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


def _fmt_count(v: float) -> str:
    if abs(v - 1.0) < 1e-3:
        return ""
    if abs(v - round(v)) < 1e-3:
        return str(round(v))
    return f"{v:.3f}".rstrip("0").rstrip(".")


def _formula(symbols: Sequence[str], occupancy: np.ndarray | None = None, *,
             reduce: bool = True, form: str = "plain") -> str:
    counts: dict[str, float] = {}
    occ = np.ones(len(symbols)) if occupancy is None else np.asarray(occupancy, dtype=float)
    for s, o in zip(symbols, occ):
        counts[s] = counts.get(s, 0.0) + float(o)
    if not counts:
        return ""
    if reduce:
        ints = [round(v) for v in counts.values() if abs(v - round(v)) < 1e-3 and round(v) > 0]
        g = math.gcd(*ints) if ints else 1
        if g > 1:
            counts = {s: v / g for s, v in counts.items()}
    if "C" in counts and "H" in counts:  # Hill order for organics
        order = ["C", "H", *sorted(s for s in counts if s not in ("C", "H"))]
    else:
        order = sorted(counts, key=lambda s: (chi(s), Z[s]))
    text = "".join(s + _fmt_count(counts[s]) for s in order)
    return text.translate(_SUB) if form == "unicode" else text


def reduced_formula(structure: Structure, form: Literal["plain", "unicode"] = "plain") -> str:
    """Formula ordered cation-first by electronegativity (Hill order when C and H are present).

    Periodic structures are reduced to the smallest whole-number ratio (Li3Co3O6 -> LiCoO2);
    molecules keep their full molecular formula (C6H6, not CH). Occupancies weight the counts.
    """
    _check(structure)
    if form not in ("plain", "unicode"):
        fail(f"reduced_formula: form {form!r} is not 'plain' or 'unicode'.",
             fix_hint="Use form='plain' (LiCoO2) or form='unicode' (LiCoO₂).")
    return _formula(structure.symbols, structure.occupancy, reduce=structure.cell is not None,
                    form=form)


def view_direction(azim: float, elev: float) -> np.ndarray:
    """World direction pointing at the viewer for ``_render3d.rotation_matrix(azim, elev)``."""
    a, e = math.radians(azim), math.radians(elev)
    return np.array([math.sin(a) * math.sin(e), math.cos(a) * math.sin(e), math.cos(e)])


def _angles_for(v: np.ndarray) -> tuple[float, float]:
    v = v / np.linalg.norm(v)
    elev = math.degrees(math.acos(float(np.clip(v[2], -1.0, 1.0))))
    azim = math.degrees(math.atan2(float(v[0]), float(v[1]))) if abs(v[2]) < 1 - 1e-12 else 0.0
    return round(azim % 360.0, 1), round(elev, 1)


def _perp_basis(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ref = np.array([0.0, 0.0, 1.0]) if abs(v[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    p1 = ref - v * float(ref @ v)
    p1 /= np.linalg.norm(p1)
    return p1, np.cross(v, p1)


def _occlusion(cart: np.ndarray, radii: np.ndarray, v: np.ndarray, weights: np.ndarray | None = None,
               cover: tuple[float, float] = (0.5, 0.5)) -> float:
    """Weighted fraction of atoms hidden in projection along ``v``: atom i is hidden when a
    nearer atom j lies within ``cover[0] * r_j + cover[1] * r_i`` of it on the image plane."""
    p1, p2 = _perp_basis(v)
    xy = np.stack([cart @ p1, cart @ p2], axis=1)
    depth = cart @ v
    dist = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=2)
    nearer = depth[None, :] > depth[:, None] + 1e-6
    hidden = (nearer & (dist < cover[0] * radii[None, :] + cover[1] * radii[:, None])).any(axis=1)
    if weights is None:
        return float(hidden.mean())
    return float((weights * hidden).sum() / weights.sum())


TILT_DEG = (7.0, 4.0)
#: Tilts (degrees, about two axes perpendicular to the zone axis) tried for a view chosen
#: with drawn radii, smallest first: the first separates atom columns, the second opens a
#: stacked projection.
VIEW_TILTS = ((7.0, 4.0), (17.0, 10.0))


@dataclass(frozen=True)
class View:
    """A chosen viewing direction: ``(azim, elev)`` for ``_render3d.rotation_matrix``, the
    low-index ``zone_axis`` [uvw] it was tilted from, the angle between them, and the
    (weighted) fraction of atoms the view hides."""

    azim: float
    elev: float
    zone_axis: tuple[int, int, int] | None
    offset_deg: float
    occlusion: float


def _angles_toward(v: np.ndarray) -> tuple[float, float]:
    """``(azim, elev)`` whose view direction (toward the viewer) is ``v`` (unrounded)."""
    v = v / np.linalg.norm(v)
    elev = math.degrees(math.acos(float(np.clip(v[2], -1.0, 1.0))))
    azim = math.degrees(math.atan2(float(v[0]), float(v[1]))) if abs(v[2]) < 1 - 1e-12 else 0.0
    return azim % 360.0, elev


def zone_axis_view(cell: np.ndarray, coords: np.ndarray, radii: np.ndarray, *,
                   weights: np.ndarray | None = None, tilts: Sequence[tuple[float, float]] = VIEW_TILTS,
                   cover: tuple[float, float] = (1.0, 0.2), quantum: float = 0.04) -> View:
    """The least-occluded tilted low-index zone axis for the atoms at ``coords`` (Å, as drawn).

    Each [uvw] with u, v, w in {-1, 0, 1} is tilted by each of ``tilts`` in turn, the atoms
    are projected along it, and the view hiding the smallest ``weights``-weighted share of
    atoms wins (scores within ``quantum`` count as equal); ties go to the smaller tilt, then
    the lower index. ``radii`` are the radii the spheres are drawn at; an atom is hidden when
    a nearer sphere covers its centre, or nearly (``cover``: within r_near + 0.2 r_own).
    """
    coords = np.asarray(coords, float)
    radii = np.asarray(radii, float)
    best: tuple[tuple[float, int, int], np.ndarray, tuple[int, int, int], float, float] | None = None
    seen: set[tuple[int, ...]] = set()
    for uvw in itertools.product((0, 1, -1), repeat=3):
        if uvw == (0, 0, 0) or tuple(-c for c in uvw) in seen:
            continue
        seen.add(uvw)
        d = np.asarray(uvw, dtype=float) @ cell
        d /= np.linalg.norm(d)
        p1, p2 = _perp_basis(d)
        for rank, (ta, tb) in enumerate(tilts):
            v = d + math.tan(math.radians(ta)) * p1 + math.tan(math.radians(tb)) * p2
            v /= np.linalg.norm(v)
            score = _occlusion(coords, radii, v, weights, cover)
            key = (round(score / quantum) * quantum, rank, sum(map(abs, uvw)))
            if best is None or key < best[0]:
                offset = math.degrees(math.acos(float(np.clip(v @ d, -1.0, 1.0))))
                best = (key, v, uvw, offset, score)  # type: ignore[assignment]
    assert best is not None
    az, el = _angles_toward(best[1])
    return View(az, el, best[2], best[3], best[4])


def nearest_zone_axis(cell: np.ndarray, azim: float, elev: float, tol_deg: float = 20.0
                      ) -> tuple[tuple[int, int, int], float] | None:
    """The low-index [uvw] (indices up to 2, coprime) closest to the viewing direction, and
    its angle from it, if within ``tol_deg``."""
    toward = view_direction(azim, elev)
    best: tuple[float, int, tuple[int, int, int]] | None = None
    for uvw in itertools.product((0, 1, -1, 2, -2), repeat=3):
        if uvw == (0, 0, 0) or math.gcd(*uvw) != 1:
            continue
        d = np.asarray(uvw, dtype=float) @ cell
        cos = float(d @ toward / np.linalg.norm(d))
        if cos <= 0:
            continue
        ang = math.degrees(math.acos(min(cos, 1.0)))
        key = (round(ang, 1), sum(map(abs, uvw)), uvw)
        if best is None or key[:2] < best[:2]:
            best = key
    if best is None or best[0] > tol_deg:
        return None
    return best[2], best[0]


def best_view(structure: Structure, *, radii: Sequence[float] | None = None,
              coords: np.ndarray | None = None, weights: Sequence[float] | None = None,
              detail: bool = False) -> tuple[float, float] | View:
    """A low-occlusion ``(azim, elev)`` for ``_render3d.rotation_matrix``.

    Crystal: each zone axis [uvw] with u, v, w in {-1, 0, 1} is tilted by ``TILT_DEG`` so atom
    columns separate, the unit cell (with boundary atoms) is projected along it, and the axis
    hiding the fewest atoms wins; ties go to the lower index. Atoms are scored at half their
    covalent radius unless ``radii`` (the radii they are drawn at, one per atom of ``coords``,
    which default to the boundary-completed cell) are given: then :func:`zone_axis_view`
    scores them as drawn (``weights`` counts some atoms more, e.g. polyhedron centres).
    Molecule: the normal of the best-fit plane, so a planar molecule is seen face-on.

    ``detail=True`` returns the :class:`View` (with the zone axis and its offset) instead.
    """
    _check(structure)
    if structure.cell is None:
        x = structure.cart - structure.cart.mean(axis=0)
        if len(x) < 3:
            ax = x[-1] if len(x) == 2 and np.linalg.norm(x[-1]) > 0 else np.array([1.0, 0, 0])
            normal = _perp_basis(ax / np.linalg.norm(ax))[0]
        else:
            normal = np.linalg.svd(x, full_matrices=False)[2][-1]
        if normal[int(np.argmax(np.abs(normal)))] < 0:
            normal = -normal
        az, el = _angles_for(normal)
        return View(az, el, None, 0.0, 0.0) if detail else (az, el)
    legacy = coords is None and radii is None and weights is None
    if coords is None:
        atoms = _boundary_atoms(structure, 0.05)
        sites = np.array([s for s, _ in atoms])
        imgs = np.array([m for _, m in atoms])
        cart = (structure.frac[sites] + imgs) @ structure.cell
        if radii is None:
            radii = [0.5 * radius(structure.symbols[s]) for s in sites]
    else:
        cart = np.asarray(coords, float)
        if radii is None:
            fail("best_view(coords=...) needs radii=, one per atom.", fix_hint="Pass the radii the atoms are drawn at.")
    r = np.asarray(radii, float)
    if r.shape != (len(cart),):
        fail(f"best_view: {len(r)} radii for {len(cart)} atoms.", fix_hint="Pass one radius per atom of coords.")
    w = np.asarray(weights, float) if weights is not None else None
    if legacy:  # half covalent radii, one tilt: the original scoring
        view = zone_axis_view(structure.cell, cart, r, tilts=(TILT_DEG,), cover=(0.5, 0.5), quantum=1e-6)
    else:
        view = zone_axis_view(structure.cell, cart, r, weights=w)
    if detail:
        return view
    return round(view.azim, 1), round(view.elev, 1)


__all__ = [
    "VIEW_TILTS",
    "Bonds",
    "DrawingSet",
    "Polyhedron",
    "View",
    "best_view",
    "classify_shape",
    "complete_boundary",
    "find_polyhedra",
    "guess_bonds",
    "nearest_zone_axis",
    "reduced_formula",
    "supercell",
    "view_direction",
    "zone_axis_view",
]
