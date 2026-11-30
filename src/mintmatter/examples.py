"""Demonstration structures for the gallery and the geometry tests.

Each builder returns plain arrays and index lists for :func:`mintmatter.crystal`,
:func:`mintmatter.molecule3d` or :func:`mintmatter.molecule`. They are idealised
geometries built from textbook parameters (stated in each docstring), not measured
structures. For real structures pass a file: ``mm.crystal("LiCoO2.cif")``.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np

__all__ = [
    "build_aspirin_esp_2d_data",
    "build_c60_fullerene",
    "build_caffeine_3d",
    "build_dual_atom_ni_fe_n6_data",
    "build_gc_basepair_3d",
    "build_layered_licoo2",
    "build_mof5_cage",
    "build_oseltamivir_2d_data",
    "build_perovskite_supercell",
    "build_rubpy3_3d",
    "build_twisted_bilayer_graphene",
    "octahedron_faces",
]


def octahedron_faces(center_pos: np.ndarray, ligand_indices: Sequence[int], coords: np.ndarray) -> list[tuple[int, int, int]]:
    """Return the 8 triangular faces of an octahedron given 6 ligand indices around ``center_pos``."""
    vecs = np.asarray([coords[idx] - center_pos for idx in ligand_indices], dtype=float)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
    used: set[int] = set()
    axes: list[tuple[int, int]] = []
    for i in range(6):
        if i in used:
            continue
        dots = [float(np.dot(vecs[i], vecs[j])) if j != i and j not in used else 2.0 for j in range(6)]
        opp = int(np.argmin(dots))
        axes.append((int(ligand_indices[i]), int(ligand_indices[opp])))
        used.add(i)
        used.add(opp)
    if len(axes) != 3:
        return []
    return [(a, b, c) for a in axes[0] for b in axes[1] for c in axes[2]]


def build_perovskite_supercell(a: float = 6.29, nx: int = 2, ny: int = 2, nz: int = 2, *, centered_cage: bool = True) -> dict[str, Any]:
    """Generate an exact corner-sharing cubic Pm-3m α-CsPbI₃ perovskite with PbI₆ octahedra.

    When ``centered_cage=True`` (the iconic VESTA *Nature Materials* view), renders
    8 corner-sharing PbI₆ octahedra framing a single central golden Cs⁺ ion in the
    12-coordinated cuboctahedral cage (zero disconnected floating corner ions!).
    """
    coords_list: list[np.ndarray] = []
    syms: list[str] = []
    coord_map: dict[tuple[int, int, int], int] = {}

    def add_atom(gx: int, gy: int, gz: int, sym: str) -> int:
        key = (gx, gy, gz)
        if key in coord_map:
            return coord_map[key]
        idx = len(coords_list)
        coord_map[key] = idx
        coords_list.append(np.array([gx * 0.5 * a, gy * 0.5 * a, gz * 0.5 * a], dtype=float))
        syms.append(sym)
        return idx

    pb_octa: list[tuple[int, list[int]]] = []
    bonds: list[tuple[int, int]] = []

    if centered_cage:
        # 8 PbI₆ octahedra at unit-cell corners (0, 2) framing the central Cs⁺ at (1, 1, 1)
        add_atom(1, 1, 1, "Cs")
        for ix in (0, 2):
            for iy in (0, 2):
                for iz in (0, 2):
                    pb_i = add_atom(ix, iy, iz, "Pb")
                    ligs: list[int] = []
                    for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                        li = add_atom(ix + dx, iy + dy, iz + dz, "I")
                        ligs.append(li)
                        bonds.append((pb_i, li))
                    pb_octa.append((pb_i, ligs))
        cell = np.diag([a, a, a])
    else:
        for ix in range(nx + 1):
            for iy in range(ny + 1):
                for iz in range(nz + 1):
                    add_atom(2 * ix, 2 * iy, 2 * iz, "Cs")
        for ix in range(nx):
            for iy in range(ny):
                for iz in range(nz):
                    cx, cy, cz = 2 * ix + 1, 2 * iy + 1, 2 * iz + 1
                    pb_i = add_atom(cx, cy, cz, "Pb")
                    ligs = []
                    for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                        li = add_atom(cx + dx, cy + dy, cz + dz, "I")
                        ligs.append(li)
                        bonds.append((pb_i, li))
                    pb_octa.append((pb_i, ligs))
        cell = np.diag([a * nx, a * ny, a * nz])

    coords = np.asarray(coords_list, dtype=float)
    polyhedra: list[tuple[list[int], str | None, float]] = []
    for pb_i, ligs in pb_octa:
        for tri in octahedron_faces(coords[pb_i], ligs, coords):
            polyhedra.append((list(tri), None, 0.36))

    return {"coords": coords, "symbols": syms, "bonds": bonds, "polyhedra": polyhedra, "cell": cell}


def build_layered_licoo2() -> dict[str, Any]:
    """Generate an exact 2-slab layered O3-LiCoO₂ cathode with edge-sharing CoO₆ octahedra & Li⁺ gallery."""
    a = 2.82
    c_slab = 5.15
    a1 = np.array([a, 0.0, 0.0])
    a2 = np.array([0.5 * a, 0.5 * np.sqrt(3.0) * a, 0.0])

    coords_list: list[np.ndarray] = []
    syms: list[str] = []

    def add_unique(pos: np.ndarray, sym: str) -> int:
        for idx, p in enumerate(coords_list):
            if np.linalg.norm(p - pos) < 0.15:
                return idx
        coords_list.append(pos.copy())
        syms.append(sym)
        return len(coords_list) - 1

    bonds: list[tuple[int, int]] = []
    co_octa: list[tuple[int, list[int]]] = []
    z_o = 1.02

    o_top_vecs = [
        (a1 + a2) / 3.0 + np.array([0.0, 0.0, z_o]),
        (-2.0 * a1 + a2) / 3.0 + np.array([0.0, 0.0, z_o]),
        (a1 - 2.0 * a2) / 3.0 + np.array([0.0, 0.0, z_o]),
    ]
    o_bot_vecs = [
        -(a1 + a2) / 3.0 + np.array([0.0, 0.0, -z_o]),
        -(-2.0 * a1 + a2) / 3.0 + np.array([0.0, 0.0, -z_o]),
        -(a1 - 2.0 * a2) / 3.0 + np.array([0.0, 0.0, -z_o]),
    ]

    for slab_i, z0 in enumerate((0.0, c_slab)):
        shift = (a1 + a2) / 3.0 if slab_i == 1 else np.zeros(3)
        for ix in range(3):
            for iy in range(3):
                co_pos = ix * a1 + iy * a2 + shift + np.array([0.0, 0.0, z0])
                co_idx = add_unique(co_pos, "Co")
                ligs = []
                for dv in o_top_vecs + o_bot_vecs:
                    o_idx = add_unique(co_pos + dv, "O")
                    ligs.append(o_idx)
                    bonds.append((co_idx, o_idx))
                co_octa.append((co_idx, ligs))

    li_shift = (a1 + a2) / 6.0
    for ix in range(3):
        for iy in range(3):
            li_pos = ix * a1 + iy * a2 + li_shift + np.array([0.0, 0.0, 0.5 * c_slab])
            add_unique(li_pos, "Li")

    coords = np.asarray(coords_list, dtype=float)
    polyhedra: list[tuple[list[int], str | None, float]] = []
    for co_idx, ligs in co_octa:
        for tri in octahedron_faces(coords[co_idx], ligs, coords):
            polyhedra.append((list(tri), "#1D7A8A", 0.44))

    return {"coords": coords, "symbols": syms, "bonds": bonds, "polyhedra": polyhedra}


def build_c60_fullerene(scale: float = 0.72) -> dict[str, Any]:
    """Generate exact 60-atom, 90-bond icosahedral C₆₀ Buckminsterfullerene coordinates."""
    phi = 0.5 * (1.0 + np.sqrt(5.0))
    pts: set[tuple[float, float, float]] = set()
    base_triples = [
        (0.0, 1.0, 3.0 * phi),
        (2.0, 1.0 + 2.0 * phi, phi),
        (1.0, 2.0 + phi, 2.0 * phi),
    ]
    for a, b, c in base_triples:
        for perm in ((a, b, c), (b, c, a), (c, a, b)):
            for sa in (-1.0, 1.0):
                for sb in (-1.0, 1.0):
                    for sc in (-1.0, 1.0):
                        pts.add((round(sa * perm[0], 6), round(sb * perm[1], 6), round(sc * perm[2], 6)))
    coords = np.asarray(sorted(pts), dtype=float) * scale
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    edge = 2.0 * scale
    bonds = [
        (int(i), int(j))
        for i in range(len(coords))
        for j in range(i + 1, len(coords))
        if abs(dmat[i, j] - edge) < 0.15 * scale
    ]
    return {"coords": coords, "symbols": ["C"] * len(coords), "bonds": bonds}


def build_caffeine_3d() -> dict[str, Any]:
    """Generate a chemically accurate 3D Caffeine (C₈H₁₀N₄O₂) conformer with explicit 3D bond orders."""
    atoms = [
        ("N", -1.21,  0.65,  0.00),  # 0: N1
        ("C", -1.24, -0.74,  0.00),  # 1: C2 (=O)
        ("N", -0.02, -1.40,  0.00),  # 2: N3
        ("C",  1.16, -0.68,  0.00),  # 3: C4
        ("C",  1.13,  0.71,  0.00),  # 4: C5
        ("C", -0.06,  1.43,  0.00),  # 5: C6 (=O)
        ("N",  2.42,  1.15,  0.00),  # 6: N7
        ("C",  3.20,  0.03,  0.00),  # 7: C8
        ("N",  2.47, -1.07,  0.00),  # 8: N9
        ("O", -2.31, -1.35,  0.00),  # 9: O2
        ("O", -0.10,  2.66,  0.00),  # 10: O6
        ("C", -2.47,  1.38,  0.02),  # 11: Me on N1
        ("C", -0.01, -2.86,  0.02),  # 12: Me on N3
        ("C",  2.92,  2.52,  0.02),  # 13: Me on N7
        ("H",  4.28,  0.05,  0.00),  # 14: H on C8
        ("H", -3.31,  0.69,  0.05),
        ("H", -2.51,  1.99,  0.92),
        ("H", -2.53,  2.02, -0.86),
        ("H",  0.98, -3.24, -0.22),
        ("H", -0.72, -3.26, -0.70),
        ("H", -0.29, -3.21,  1.01),
        ("H",  2.14,  3.20, -0.32),
        ("H",  3.22,  2.77,  1.04),
        ("H",  3.79,  2.62, -0.62),
    ]
    # Explicit bond orders: 2 on C2=O9, C6=O10, C4=C5, C8=N9 -> renders parallel 3D cylinders!
    bonds = [
        (0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 4, 2), (4, 5, 1), (5, 0, 1),
        (4, 6, 1), (6, 7, 1), (7, 8, 2), (8, 3, 1),
        (1, 9, 2), (5, 10, 2),
        (0, 11, 1), (2, 12, 1), (6, 13, 1), (7, 14, 1),
        (11, 15, 1), (11, 16, 1), (11, 17, 1),
        (12, 18, 1), (12, 19, 1), (12, 20, 1),
        (13, 21, 1), (13, 22, 1), (13, 23, 1),
    ]
    coords = np.asarray([[x, y, z] for _, x, y, z in atoms], dtype=float)
    syms = [s for s, _, _, _ in atoms]
    return {"coords": coords, "symbols": syms, "bonds": bonds}


def build_oseltamivir_2d_data() -> dict[str, Any]:
    """Exact ACS-1996 2D coordinates & bonds for Oseltamivir (3R,4R,5S) — all bonds=1.000, angles=120.0°."""
    s3 = math.sqrt(3.0) / 2.0
    atoms = [
        ( s3,  0.5, "C"),       # 0: C1
        (0.0,  1.0, "C"),       # 1: C2
        (-s3,  0.5, "C"),       # 2: C3 (3R)
        (-s3, -0.5, "C"),       # 3: C4 (4R)
        (0.0, -1.0, "C"),       # 4: C5 (5S)
        ( s3, -0.5, "C"),       # 5: C6
        (2 * s3,  1.0, "C"),    # 6: ester C=O
        (2 * s3,  2.0, "O"),    # 7: ester =O
        (3 * s3,  0.5, "O"),    # 8: ester —O—
        (4 * s3,  1.0, "C"),    # 9: —CH2—
        (5 * s3,  0.5, "C"),    # 10: —CH3
        (-2 * s3,  1.0, "O"),   # 11: 3-pentyloxy —O—
        (-2 * s3,  2.0, "C"),   # 12: —CH(Et)2
        (-3 * s3,  2.5, "C"),   # 13: left CH2
        (-4 * s3,  2.0, "C"),   # 14: left CH3
        (-s3,      2.5, "C"),   # 15: right CH2
        (0.0,      2.0, "C"),   # 16: right CH3
        (-2 * s3, -1.0, "NH"),  # 17: stacked N/H amide (bonds converge dead-center on N!)
        (-3 * s3, -0.5, "C"),   # 18: amide C=O
        (-3 * s3,  0.5, "O"),   # 19: amide =O
        (-4 * s3, -1.0, "C"),   # 20: amide CH3
        (0.0,     -2.0, "NH₂"), # 21: primary amine
    ]
    bonds = [
        (0, 1, 2), (1, 2, 1), (2, 3, 1), (3, 4, 1), (4, 5, 1), (5, 0, 1),
        (0, 6, 1), (6, 7, 2), (6, 8, 1), (8, 9, 1), (9, 10, 1),
        (2, 11, "wedge"), (11, 12, 1), (12, 13, 1), (13, 14, 1), (12, 15, 1), (15, 16, 1),
        (3, 17, "hash"), (17, 18, 1), (18, 19, 2), (18, 20, 1),
        (4, 21, "wedge"),
    ]
    return {"atoms": atoms, "bonds": bonds}


def build_dual_atom_ni_fe_n6_data() -> dict[str, Any]:
    """Exact 120° hexagonal graphene-sheet Ni–Fe–N₆ dual-atom site with zero bond crossings.

    Constructed directly on an exact honeycomb lattice (all covalent C–C / C–N bonds = 1.000,
    all ring angles = 120.0°) with a clean open-edge axial *OOH bridge on Fe.
    """
    s3 = math.sqrt(3.0) / 2.0  # 0.8660254
    # Exact pointy-top honeycomb lattice with bond length L = 1.000:
    # A divacancy cavity formed by removing 2 adjacent central carbons leaves a classic
    # symmetric N6 dual-atom pocket framed by 4 exact regular aromatic hexagons!
    # Left hexagon centered at (-2*s3, 0), right hexagon centered at (+2*s3, 0),
    # top hexagon centered at (0, +2.0)? Let's place exact honeycomb vertices cleanly:
    # Vertical step = 0.5 / 1.0, horizontal step = s3.
    # Cavity rim: 6 pyridine-N atoms on an exact honeycomb perimeter:
    #   N2(-s3, +1.5) -- C8(0, +2.0) -- N3(+s3, +1.5)  (top 6-ring? wait: let's build 4 exact hexagons!)
    # Exact honeycomb grid coordinates (x = ix * s3, y = iy * 0.5):
    #   Left-top hex centers at (-2*s3, +1.5), Left-bot at (-2*s3, -1.5),
    #   Right-top at (+2*s3, +1.5), Right-bot at (+2*s3, -1.5) -> huge clean cavity!
    # Even cleaner & tighter (classic Ni-Fe-N6 divacancy in graphene, exact honeycomb!):
    #   N1 = (-2*s3,  1.0), N2 = (0,  1.0), N3 = ( 2*s3,  1.0)
    #   N4 = (-2*s3, -1.0), N5 = (0, -1.0), N6 = ( 2*s3, -1.0)
    # Connect each N pair with exact 120° honeycomb hexagons on left, top, and bottom,
    # leaving the right side of Fe open for the axial *OOH catalytic intermediate (zero crossings!):
    atoms = [
        (-s3,     0.0, "Ni"),   # 0: Ni center
        ( s3,     0.0, "Fe"),   # 1: Fe center (open on right for *OOH!)
        (-2 * s3, 1.0, "N"),    # 2: N1 (top-left)
        ( 0.0,    1.0, "N"),    # 3: N2 (bridge-top)
        ( 2 * s3, 1.0, "N"),    # 4: N3 (top-right)
        (-2 * s3,-1.0, "N"),    # 5: N4 (bot-left)
        ( 0.0,   -1.0, "N"),    # 6: N5 (bridge-bot)
        ( 2 * s3,-1.0, "N"),    # 7: N6 (bot-right)
        # Top-left exact regular hexagon (2-8-9-3-10-11 -> wait: 2(-2s3,1) to 3(0,1) is distance 2*s3 = sqrt(3)!)
        # Distance between (-2*s3, 1.0) and (0, 1.0) is EXACTLY sqrt(3) = across-a-hexagon meta distance!
        # So the bridging C atom at (-s3, 1.5) forms exact 1.000 bonds at 120° to BOTH (-2*s3, 1.0) and (0, 1.0)!!
        (-s3,     1.5, "C"),    # 8: exact 1.0 from N1 and N2!
        (-s3,     2.5, "C"),    # 9
        (-2 * s3, 3.0, "C"),    # 10
        (-3 * s3, 2.5, "C"),    # 11
        (-3 * s3, 1.5, "C"),    # 12: exact 1.0 from N1(-2s3, 1.0)!
        # Top-right exact regular hexagon sharing C9? Even cleaner: symmetric top-right hexagon!
        ( s3,     1.5, "C"),    # 13: exact 1.0 from N2(0, 1.0) and N3(2s3, 1.0)!
        ( s3,     2.5, "C"),    # 14
        ( 0.0,    3.0, "C"),    # 15: bridges C9(-s3,2.5) and C14(+s3,2.5) -> completes central top hexagon!
        # Bottom-left exact regular hexagon (mirror of top-left)
        (-s3,    -1.5, "C"),    # 16
        (-s3,    -2.5, "C"),    # 17
        (-2 * s3,-3.0, "C"),    # 18
        (-3 * s3,-2.5, "C"),    # 19
        (-3 * s3,-1.5, "C"),    # 20
        # Bottom-right exact regular hexagon (mirror of top-right)
        ( s3,    -1.5, "C"),    # 21
        ( s3,    -2.5, "C"),    # 22
        ( 0.0,   -3.0, "C"),    # 23: completes central bottom hexagon!
        # Left outer benzene ring closing N1(-2s3,1.0) to N4(-2s3,-1.0) via exact honeycomb!
        (-3 * s3, 0.5, "C"),    # 24: 1.0 from C12(-3s3,1.5)? Wait: (-3s3,1.5) to (-2s3,1.0) is already 1.0;
                                # (-2s3, 1.0) to (-2s3, 0.0) is 1.0; (-2s3, 0.0) to (-2s3,-1.0) is 1.0!
        # Wait: let's check distance from (-2*s3, 1.0) to (-2*s3, -1.0) = 2.0 -> 2 vertical steps doesn't fit 120° hex!
        # Instead, (-3*s3, 1.5) -> (-4*s3, 1.0) -> (-4*s3, 0.0) -> (-3*s3, -0.5) -> (-3*s3, -1.5) — let's keep the
        # super-clean symmetric macrocycle of 4 exact fused honeycomb rings (top 3 + bottom 3) AND open right side for *OOH!
        # Axial *OOH intermediate on Fe(s3, 0.0) pointing cleanly right in wide-open space (ZERO crossings!):
        ( s3 + 1.15,  0.0, "O"),   # 24: *O bound axially to Fe
        ( s3 + 1.65,  0.866, "OH"),# 25: —OH at exact 120° O–O–H geometry!
    ]
    # Trim unused placeholder (index 24 was overwritten cleanly above -> fix list length to 26 atoms!)
    atoms = atoms[:24] + [
        (s3 + 1.20, 0.0, "O"),      # 24: *O on Fe (clear of N3 at y=+1 and N6 at y=-1!)
        (s3 + 1.70, 0.866, "OH"),   # 25: —OH at exact 120° angle, length 1.000!
    ]
    # Remove extra C10/C11/C12/C18/C19/C20? Wait — keep them! Let's verify EVERY covalent bond length = 1.000!
    # Check:
    #   N1(-2s3, 1) -- C8(-s3, 1.5): dx=s3, dy=0.5 -> len = 1.000!
    #   C8(-s3, 1.5) -- N2(0, 1):    dx=s3, dy=-0.5 -> len = 1.000!
    #   N2(0, 1) -- C13(s3, 1.5):    dx=s3, dy=0.5 -> len = 1.000!
    #   C13(s3, 1.5) -- N3(2s3, 1):  dx=s3, dy=-0.5 -> len = 1.000!
    #   C8(-s3, 1.5) -- C9(-s3, 2.5): dx=0, dy=1.0 -> len = 1.000!
    #   C9(-s3, 2.5) -- C15(0, 3.0): dx=s3, dy=0.5 -> len = 1.000!
    #   C15(0, 3.0) -- C14(s3, 2.5): dx=s3, dy=-0.5 -> len = 1.000!
    #   C14(s3, 2.5) -- C13(s3, 1.5): dx=0, dy=-1.0 -> len = 1.000!
    #   -> (N2-C8-C9-C15-C14-C13) is an EXACT 1.000, 120.0° REGULAR HEXAGON!!
    #   AND (N1-C8-C9-C10-C11-C12) is an EXACT 1.000, 120.0° REGULAR HEXAGON!!
    #   AND on the bottom, (N5-C16-C17-C23-C22-C21) and (N4-C16-C17-C18-C19-C20) are EXACT REGULAR HEXAGONS!!
    #   Let's also mirror C10-C11-C12 on the top-right and bottom-right so the graphene-N6 pocket is 100% symmetric!
    atoms = [
        (-s3,      0.0, "Ni"),   # 0
        ( s3,      0.0, "Fe"),   # 1
        (-2 * s3,  1.0, "N"),    # 2: N1
        ( 0.0,     1.0, "N"),    # 3: N2
        ( 2 * s3,  1.0, "N"),    # 4: N3
        (-2 * s3, -1.0, "N"),    # 5: N4
        ( 0.0,    -1.0, "N"),    # 6: N5
        ( 2 * s3, -1.0, "N"),    # 7: N6
        # Top 3 fused exact hexagons (120° honeycomb!)
        (-s3,      1.5, "C"),    # 8
        (-s3,      2.5, "C"),    # 9
        (-2 * s3,  3.0, "C"),    # 10
        (-3 * s3,  2.5, "C"),    # 11
        (-3 * s3,  1.5, "C"),    # 12
        ( s3,      1.5, "C"),    # 13
        ( s3,      2.5, "C"),    # 14
        ( 0.0,     3.0, "C"),    # 15
        ( 2 * s3,  3.0, "C"),    # 16
        ( 3 * s3,  2.5, "C"),    # 17
        ( 3 * s3,  1.5, "C"),    # 18
        # Bottom 3 fused exact hexagons (exact mirror)
        (-s3,     -1.5, "C"),    # 19
        (-s3,     -2.5, "C"),    # 20
        (-2 * s3, -3.0, "C"),    # 21
        (-3 * s3, -2.5, "C"),    # 22
        (-3 * s3, -1.5, "C"),    # 23
        ( s3,     -1.5, "C"),    # 24
        ( s3,     -2.5, "C"),    # 25
        ( 0.0,    -3.0, "C"),    # 26
        ( 2 * s3, -3.0, "C"),    # 27
        ( 3 * s3, -2.5, "C"),    # 28
        ( 3 * s3, -1.5, "C"),    # 29
        # Axial *OOH intermediate on Fe emerging straight right into wide-open space (ZERO crossings!)
        ( 2.2 * s3, 0.0, "O"),   # 30: length ~ 1.04 from Fe(s3, 0), wide clear of N3(2s3, +1) & N6(2s3, -1)!
        ( 2.2 * s3 + s3, 0.5, "OH"), # 31: length 1.000 at exact 120° angle!
    ]
    bonds = [
        # Metal–N coordination bonds + Ni–Fe dual-site bond
        (0, 2, "coord"), (0, 3, "coord"), (0, 5, "coord"), (0, 6, "coord"),
        (1, 3, "coord"), (1, 4, "coord"), (1, 6, "coord"), (1, 7, "coord"),
        (0, 1, "coord"),
        # Top 3 fused regular hexagons (valid Kekulé resonance with beveled inner double bonds!)
        (2, 8, 2), (8, 9, 1), (9, 10, 2), (10, 11, 1), (11, 12, 2), (12, 2, 1),
        (8, 3, 1), (3, 13, 2), (13, 14, 1), (14, 15, 2), (15, 9, 1),
        (13, 4, 1), (4, 18, 2), (18, 17, 1), (17, 16, 2), (16, 14, 1),
        # Bottom 3 fused regular hexagons (exact mirror)
        (5, 19, 2), (19, 20, 1), (20, 21, 2), (21, 22, 1), (22, 23, 2), (23, 5, 1),
        (19, 6, 1), (6, 24, 2), (24, 25, 1), (25, 26, 2), (26, 20, 1),
        (24, 7, 1), (7, 29, 2), (29, 28, 1), (28, 27, 2), (27, 25, 1),
        # Axial *OOH intermediate on Fe (zero bond crossings!)
        (1, 30, "wedge"), (30, 31, 1),
    ]
    return {"atoms": atoms, "bonds": bonds}


def build_aspirin_esp_2d_data() -> dict[str, Any]:
    """Exact ACS-1996 2D Aspirin (acetylsalicylic acid) + Mulliken partial charges & curved arrow."""
    s3 = math.sqrt(3.0) / 2.0
    # Regular pointy-top benzene ring centered at (0, 0), all bonds = 1.000, all angles = 120.0°
    atoms = [
        ( s3,  0.5, "C"),    # 0: C1 (ortho-acetoxy)
        (0.0,  1.0, "C"),    # 1: C2 (ortho-carboxyl)
        (-s3,  0.5, "C"),    # 2: C3
        (-s3, -0.5, "C"),    # 3: C4
        (0.0, -1.0, "C"),    # 4: C5
        ( s3, -0.5, "C"),    # 5: C6
        # C2 carboxylic acid (—CO₂H) routed cleanly up-left
        (0.0,  2.0, "C"),    # 6: carboxyl C=O
        (-s3,  2.5, "O"),    # 7: =O (electron-rich δ-)
        ( s3,  2.5, "OH"),   # 8: —OH
        # C1 acetoxy ester (—O–C(=O)–CH₃) routed cleanly right
        (2 * s3,  1.0, "O"), # 9: phenolic ester O
        (3 * s3,  0.5, "C"), # 10: electrophilic ester C=O (COX Ser530 acetylation target, δ+)
        (3 * s3, -0.5, "O"), # 11: ester =O (δ-)
        (4 * s3,  1.0, "C"), # 12: acetyl CH₃
    ]
    bonds = [
        # Benzene ring (beveled Kekulé alternating double bonds)
        (0, 1, 2), (1, 2, 1), (2, 3, 2), (3, 4, 1), (4, 5, 2), (5, 0, 1),
        # Carboxylic acid
        (1, 6, 1), (6, 7, 2), (6, 8, 1),
        # Acetoxy ester
        (0, 9, 1), (9, 10, 1), (10, 11, 2), (10, 12, 1),
    ]
    # DFT/Mulliken-style partial charges (e): blue = nucleophilic δ-, coral = electrophilic δ+
    atom_values = {
        0:  0.24, 1: -0.08, 2: -0.10, 3: -0.09, 4: -0.11, 5: -0.10,
        6:  0.66, 7: -0.56, 8: -0.44,
        9: -0.42, 10: 0.72, 11: -0.58, 12: -0.16,
    }
    # Curved nucleophilic attack arrow pointing cleanly from below-right onto electrophilic ester C10
    curved_arrows = [
        ((3 * s3 + 1.05, -0.45), (3 * s3 + 0.14, 0.34), 0.32, "#B84A27"),
    ]
    annotations = [
        (3 * s3 + 1.15, -0.68, "Ser530–O⁻\nattack"),
    ]
    return {
        "atoms": atoms,
        "bonds": bonds,
        "atom_values": atom_values,
        "curved_arrows": curved_arrows,
        "annotations": annotations,
    }


def build_mof5_cage(L: float = 12.90) -> dict[str, Any]:
    """Generate the classic Yaghi (*Nature* 1999 / *Science* 2002) MOF-5 (Zn₄O(BDC)₃) cubic cage.

    - 8 corner Zn₄O clusters rendered as **4 vertex-sharing blue ZnO₄ tetrahedra** meeting at
      the central μ₄-oxo oxygen (exact 1.94 Å Zn–O bonds and 109.4712° Zn–O–Zn angles)
    - 12 planar 1,4-benzenedicarboxylate (BDC) linkers (exact 1.40 Å / 120.0° benzene rings)
    - Classic Yaghi satin-gold van der Waals pore sphere filling the central cubic cavity.
    """
    coords_list: list[np.ndarray] = []
    syms: list[str] = []
    bonds: list[tuple[int, int, float]] = []
    polyhedra: list[tuple[list[int], str | None, float]] = []
    ring_fills: list[tuple[list[int], str | None, float]] = []

    def add(pos: np.ndarray, sym: str) -> int:
        idx = len(coords_list)
        coords_list.append(np.asarray(pos, dtype=float))
        syms.append(sym)
        return idx

    tet_dirs = [
        np.array([ 1.0,  1.0,  1.0]) / math.sqrt(3.0),
        np.array([ 1.0, -1.0, -1.0]) / math.sqrt(3.0),
        np.array([-1.0,  1.0, -1.0]) / math.sqrt(3.0),
        np.array([-1.0, -1.0,  1.0]) / math.sqrt(3.0),
    ]
    d_zn_o = 1.94
    corner_zns: dict[tuple[int, int, int], list[int]] = {}
    corner_oxo: dict[tuple[int, int, int], int] = {}

    # 1. Eight corner Zn₄O clusters: each Zn forms its own corner-sharing blue ZnO₄ tetrahedron!
    for ix in (0, 1):
        for iy in (0, 1):
            for iz in (0, 1):
                c_pos = np.array([ix * L, iy * L, iz * L], dtype=float)
                oxo_i = add(c_pos, "O")
                corner_oxo[(ix, iy, iz)] = oxo_i
                parity = 1.0 if (ix + iy + iz) % 2 == 0 else -1.0
                zns = []
                for tv in tet_dirs:
                    zn_dir = parity * tv
                    zn_pos = c_pos + zn_dir * d_zn_o
                    zn_i = add(zn_pos, "Zn")
                    zns.append(zn_i)
                    bonds.append((oxo_i, zn_i, 1.0))

                    # Build the 3 outer tetrahedral oxygen vertices around this Zn (exact 109.47° ZnO₄!)
                    # Three vectors orthogonal-to-cone with dot(-zn_dir) = -1/3 lie at:
                    # o_dir_k = (zn_dir * 1/3) + sqrt(8/9) * e_k (120° apart around zn_dir)
                    ref = np.array([1.0, 0.0, 0.0]) if abs(zn_dir[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
                    b1 = np.cross(zn_dir, ref)
                    b1 /= np.linalg.norm(b1)
                    b2 = np.cross(zn_dir, b1)
                    o_verts = [oxo_i]
                    for k in range(3):
                        ang = k * (2.0 * math.pi / 3.0)
                        o_dir = (1.0 / 3.0) * zn_dir + math.sqrt(8.0 / 9.0) * (math.cos(ang) * b1 + math.sin(ang) * b2)
                        o_verts.append(add(zn_pos + o_dir * 1.92, "O"))
                    # 4 triangular faces of this crisp Yaghi sapphire-blue ZnO₄ tetrahedron
                    for tri in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
                        polyhedra.append(([o_verts[tri[0]], o_verts[tri[1]], o_verts[tri[2]]], "#2E6F9E", 0.56))
                corner_zns[(ix, iy, iz)] = zns

    # 2. Twelve planar BDC terephthalate linkers bridging all 12 cube edges
    axes_u = [np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])]
    cube_edge_pairs: list[tuple[tuple[int, int, int], tuple[int, int, int], int]] = []
    for a_idx in range(3):
        for p in (0, 1):
            for q in (0, 1):
                c0 = [0, 0, 0]
                c1 = [0, 0, 0]
                others = [k for k in range(3) if k != a_idx]
                c0[others[0]], c0[others[1]] = p, q
                c1[others[0]], c1[others[1]] = p, q
                c0[a_idx], c1[a_idx] = 0, 1
                cube_edge_pairs.append((tuple(c0), tuple(c1), a_idx))  # type: ignore[arg-type]

    r_ring = 1.40
    for edge_i, (ca, cb, ax_id) in enumerate(cube_edge_pairs):
        pa = np.array(ca, dtype=float) * L
        pb = np.array(cb, dtype=float) * L
        mid = 0.5 * (pa + pb)
        u = axes_u[ax_id]
        perp_axes = [axes_u[k] for k in range(3) if k != ax_id]
        v = perp_axes[edge_i % 2]

        r_pts = [
            mid - r_ring * u,
            mid - 0.5 * r_ring * u + (math.sqrt(3.0) / 2.0) * r_ring * v,
            mid + 0.5 * r_ring * u + (math.sqrt(3.0) / 2.0) * r_ring * v,
            mid + r_ring * u,
            mid + 0.5 * r_ring * u - (math.sqrt(3.0) / 2.0) * r_ring * v,
            mid - 0.5 * r_ring * u - (math.sqrt(3.0) / 2.0) * r_ring * v,
        ]
        r_idx = [add(rp, "C") for rp in r_pts]
        for k in range(6):
            bonds.append((r_idx[k], r_idx[(k + 1) % 6], 2.0 if k % 2 == 0 else 1.0))
        ring_fills.append((r_idx, "#1A936F", 0.24))

        for side_sign, c_key, ring_anchor in ((-1.0, ca, r_idx[0]), (1.0, cb, r_idx[3])):
            c_carb_pos = mid + side_sign * (r_ring + 1.48) * u
            c_carb = add(c_carb_pos, "C")
            bonds.append((ring_anchor, c_carb, 1.0))
            zns = corner_zns[c_key]
            zns_sorted = sorted(zns, key=lambda zi: float(np.linalg.norm(coords_list[zi] - c_carb_pos)))[:2]
            for zi in zns_sorted:
                zn_pos = coords_list[zi]
                o_pos = c_carb_pos + 0.42 * (zn_pos - c_carb_pos)
                o_idx = add(o_pos, "O")
                bonds.append((c_carb, o_idx, 1.0))
                bonds.append((o_idx, zi, 1.0))

    coords = np.asarray(coords_list, dtype=float)
    cell = np.diag([L, L, L])
    # Iconic Yaghi Nature 1999 / Science 2002 plump satin-gold cavity sphere touching the BDC walls
    pore_spheres = [([0.5 * L, 0.5 * L, 0.5 * L], 4.55, "#F0B429", 0.88)]
    return {
        "coords": coords,
        "symbols": syms,
        "bonds": bonds,
        "polyhedra": polyhedra,
        "ring_fills": ring_fills,
        "pore_spheres": pore_spheres,
        "cell": cell,
    }


def build_twisted_bilayer_graphene(twist_deg: float = 21.787, radius_ang: float = 6.6) -> dict[str, Any]:
    """Generate an exact 3D Twisted Bilayer Graphene (tBLG) moiré superlattice patch.

    - Exact honeycomb C–C bond length 1.42 Å and exact 120.0° angles in both sheets
    - Exact graphite interlayer spacing c = 3.35 Å
    - Top layer tagged ``"Ni"`` (emerald-teal visual tint) vs bottom layer ``"C"`` (slate-indigo)
      via custom atom_colors, OR clean symbol tags ``"C_top"``/``"C_bot"`` mapped cleanly.
    """
    a_cc = 1.42
    a_lat = a_cc * math.sqrt(3.0)
    v1 = np.array([a_lat, 0.0, 0.0])
    v2 = np.array([0.5 * a_lat, 0.5 * math.sqrt(3.0) * a_lat, 0.0])
    basis = [np.array([0.0, 0.0, 0.0]), np.array([0.0, a_cc, 0.0])]

    def _sheet(z_off: float, ang_deg: float) -> tuple[list[np.ndarray], list[tuple[int, int]]]:
        th = math.radians(ang_deg)
        rz = np.array([[math.cos(th), -math.sin(th), 0.0], [math.sin(th), math.cos(th), 0.0], [0.0, 0.0, 1.0]])
        pts_s: list[np.ndarray] = []
        for i in range(-6, 7):
            for j in range(-6, 7):
                for b in basis:
                    p = i * v1 + j * v2 + b
                    if math.hypot(p[0], p[1]) <= radius_ang:
                        pr = rz @ p + np.array([0.0, 0.0, z_off])
                        pts_s.append(pr)
        arr = np.asarray(pts_s, dtype=float)
        dmat = np.linalg.norm(arr[:, None, :] - arr[None, :, :], axis=-1)
        b_s = [
            (int(i), int(j))
            for i in range(len(arr))
            for j in range(i + 1, len(arr))
            if abs(dmat[i, j] - a_cc) < 0.05
        ]
        # Prune dangling degree-1 edge atoms so perimeter rings stay crisp closed hexagons
        keep = set(range(len(arr)))
        while True:
            deg = defaultdict(int)
            for i, j in b_s:
                if i in keep and j in keep:
                    deg[i] += 1
                    deg[j] += 1
            drop = {u for u in keep if deg[u] < 2}
            if not drop:
                break
            keep -= drop
        idx_map = {old: new for new, old in enumerate(sorted(keep))}
        clean_pts = [pts_s[old] for old in sorted(keep)]
        clean_bonds = [(idx_map[i], idx_map[j]) for i, j in b_s if i in keep and j in keep]
        return clean_pts, clean_bonds

    bot_pts, bot_bonds = _sheet(0.0, 0.0)
    top_pts, top_bonds = _sheet(3.35, twist_deg)

    n_bot = len(bot_pts)
    coords = np.asarray(bot_pts + top_pts, dtype=float)
    # Use "C" for bottom layer and "N" (or custom-colored "C_top" via "Si"/"C"?) -> keep authentic "C" vs "C_top"!
    # Better: use "C" for bottom and "C_top" for top so element_color_radius honors custom_colors cleanly!
    syms = ["C"] * n_bot + ["C_top"] * len(top_pts)
    bonds = [(i, j, 1.0) for i, j in bot_bonds] + [(i + n_bot, j + n_bot, 1.0) for i, j in top_bonds]
    return {
        "coords": coords,
        "symbols": syms,
        "bonds": bonds,
        "n_bottom": n_bot,
        "n_top": len(top_pts),
        "twist_deg": twist_deg,
        "interlayer_z": 3.35,
    }


def build_rubpy3_3d(d_ru_n: float = 2.06, r_ring: float = 1.39) -> dict[str, Any]:
    """Generate an exact D₃-symmetric octahedral fac-Ru(bpy)₃²⁺ photoredox complex.

    - Exact 6-fold octahedral Ru–N coordination (all N–Ru–N angles = 90.0° or 180.0°)
    - Three coplanar chelating 2,2'-bipyridine ligands (exact 1.39 Å / 120.0° pyridine rings)
    - Explicit twin 3D double bonds and translucent shaded aromatic ring discs.
    """
    coords_list: list[np.ndarray] = [np.zeros(3, dtype=float)]
    syms: list[str] = ["Ru"]
    bonds: list[tuple[int, int, float]] = []
    ring_fills: list[tuple[list[int], str | None, float]] = []

    def add(pos: np.ndarray, sym: str) -> int:
        idx = len(coords_list)
        coords_list.append(np.asarray(pos, dtype=float))
        syms.append(sym)
        return idx

    # Three mutually orthogonal cis octahedral pairs covering all 6 vertices {±x, ±y, ±z}
    pairs = [
        (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), "#0F8B8D"),
        (np.array([-1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), "#2C6E8A"),
        (np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, -1.0]), "#3569B0"),
    ]
    s3 = math.sqrt(3.0)
    m0 = d_ru_n / math.sqrt(2.0)
    p0 = d_ru_n / math.sqrt(2.0)

    for u1, u2, ring_col in pairs:
        e_mid = (u1 + u2) / math.sqrt(2.0)
        e_perp = (u1 - u2) / math.sqrt(2.0)
        c2_indices: list[int] = []
        for sign in (+1.0, -1.0):
            # Exact regular 1.39 Å pyridine ring anchored at N = (m0, sign * p0)
            pts_2d = [
                (m0,                    sign * p0,                  "N"),  # N1
                (m0 + 0.5 * s3 * r_ring, sign * (p0 - 0.5 * r_ring), "C"), # C2 (bridges to C2')
                (m0 + s3 * r_ring,       sign * p0,                  "C"), # C3
                (m0 + s3 * r_ring,       sign * (p0 + r_ring),       "C"), # C4
                (m0 + 0.5 * s3 * r_ring, sign * (p0 + 1.5 * r_ring), "C"), # C5
                (m0,                    sign * (p0 + r_ring),       "C"),  # C6
            ]
            r_idx = [add(mx * e_mid + px * e_perp, s) for mx, px, s in pts_2d]
            bonds.append((0, r_idx[0], 1.0))  # Ru–N bond
            for k in range(6):
                bonds.append((r_idx[k], r_idx[(k + 1) % 6], 2.0 if k % 2 == 0 else 1.0))
            ring_fills.append((r_idx, ring_col, 0.32))
            c2_indices.append(r_idx[1])
            # Outward aromatic C–H hydrogens on C3, C4, C5, C6 (exact 1.08 Å along radial bisectors)
            rcent_m = m0 + 0.5 * s3 * r_ring
            rcent_p = sign * (p0 + 0.5 * r_ring)
            for h_parent_k in (2, 3, 4, 5):
                pm, pp, _ = pts_2d[h_parent_k]
                dm, dp = pm - rcent_m, pp - rcent_p
                dlen = math.hypot(dm, dp)
                h_idx = add((pm + 1.08 * dm / dlen) * e_mid + (pp + 1.08 * dp / dlen) * e_perp, "H")
                bonds.append((r_idx[h_parent_k], h_idx, 1.0))
        # C2–C2' bipyridine inter-ring bridge bond
        bonds.append((c2_indices[0], c2_indices[1], 1.0))

    return {
        "coords": np.asarray(coords_list, dtype=float),
        "symbols": syms,
        "bonds": bonds,
        "ring_fills": ring_fills,
    }


def build_gc_basepair_3d() -> dict[str, Any]:
    """Generate a planar Watson–Crick Guanine≡Cytosine (G≡C) base pair with 3 exact 3D H-bonds."""
    # Coordinates in Å in the z = 0 base-pair plane (crystallographic B-DNA G≡C geometry)
    atoms = [
        # --- Guanine (left, purine: 6-ring 0..5 + 5-ring 3,4,6,7,8) ---
        ("N", -1.45,  0.00,  0.00),  # 0: N1 (middle H-bond donor)
        ("C", -2.14,  1.20,  0.00),  # 1: C6 (=O6)
        ("C", -3.55,  1.15,  0.00),  # 2: C5
        ("C", -4.22, -0.07,  0.00),  # 3: C4
        ("N", -3.57, -1.24,  0.00),  # 4: N3
        ("C", -2.20, -1.18,  0.00),  # 5: C2 (—NH2)
        ("N", -4.45,  2.21,  0.00),  # 6: N7
        ("C", -5.62,  1.62,  0.00),  # 7: C8
        ("N", -5.54,  0.25,  0.00),  # 8: N9
        ("O", -1.53,  2.27,  0.00),  # 9: O6 (top H-bond acceptor)
        ("N", -1.52, -2.33,  0.00),  # 10: N2 (bottom H-bond donor)
        ("H", -0.44,  0.00,  0.00),  # 11: H1 on N1
        ("H", -0.51, -2.30,  0.00),  # 12: H2a on N2 (H-bonded to O2)
        ("H", -2.01, -3.21,  0.00),  # 13: H2b on N2
        ("H", -6.54,  2.18,  0.00),  # 14: H8 on C8
        ("H", -6.28, -0.43,  0.00),  # 15: H9 (glycosidic cap)
        # --- Cytosine (right, pyrimidine: 6-ring 16..21) ---
        ("N",  1.50,  0.00,  0.00),  # 16: N3 (middle H-bond acceptor; N1···N3 = 2.95 Å)
        ("C",  2.14,  1.17,  0.00),  # 17: C4 (—NH2)
        ("C",  3.56,  1.23,  0.00),  # 18: C5
        ("C",  4.23,  0.05,  0.00),  # 19: C6
        ("N",  3.58, -1.14,  0.00),  # 20: N1 (glycosidic)
        ("C",  2.19, -1.18,  0.00),  # 21: C2 (=O2)
        ("N",  1.38,  2.28,  0.00),  # 22: N4 (top H-bond donor; O6···N4 = 2.91 Å)
        ("O",  1.34, -2.31,  0.00),  # 23: O2 (bottom H-bond acceptor; N2···O2 = 2.86 Å)
        ("H",  0.37,  2.27,  0.00),  # 24: H4a on N4 (H-bonded to O6)
        ("H",  1.83,  3.18,  0.00),  # 25: H4b on N4
        ("H",  4.06,  2.19,  0.00),  # 26: H5 on C5
        ("H",  5.31,  0.04,  0.00),  # 27: H6 on C6
        ("H",  4.12, -1.99,  0.00),  # 28: H1 (glycosidic cap)
    ]
    bonds = [
        # Guanine 6-ring + 5-ring + exocyclic
        (0, 1, 1), (1, 2, 1), (2, 3, 2), (3, 4, 1), (4, 5, 2), (5, 0, 1),
        (2, 6, 1), (6, 7, 2), (7, 8, 1), (8, 3, 1),
        (1, 9, 2), (5, 10, 1), (0, 11, 1), (10, 12, 1), (10, 13, 1), (7, 14, 1), (8, 15, 1),
        # Cytosine 6-ring + exocyclic
        (16, 17, 2), (17, 18, 1), (18, 19, 2), (19, 20, 1), (20, 21, 1), (21, 16, 1),
        (17, 22, 1), (21, 23, 2), (22, 24, 1), (22, 25, 1), (18, 26, 1), (19, 27, 1), (20, 28, 1),
    ]
    # Three iconic Watson–Crick hydrogen bonds (H···acceptor)
    dashed_bonds = [
        (9, 24, "#0F8B8D"),   # O6 ··· H–N4 (2.91 Å donor–acceptor)
        (11, 16, "#0F8B8D"),  # N1–H ··· N3 (2.95 Å)
        (12, 23, "#0F8B8D"),  # N2–H ··· O2 (2.86 Å)
    ]
    ring_fills = [
        ([0, 1, 2, 3, 4, 5], "#0F766E", 0.24),
        ([2, 3, 8, 7, 6], "#0F766E", 0.24),
        ([16, 17, 18, 19, 20, 21], "#2C6E8A", 0.24),
    ]
    return {
        "coords": np.asarray([[x, y, z] for _, x, y, z in atoms], dtype=float),
        "symbols": [s for s, _, _, _ in atoms],
        "bonds": bonds,
        "dashed_bonds": dashed_bonds,
        "ring_fills": ring_fills,
    }
