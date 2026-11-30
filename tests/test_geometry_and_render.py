"""Geometry, bond-angle, crossing, mitering, and rendering QA tests for mintmatter."""

from __future__ import annotations

import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

PROTO_ROOT = Path(__file__).resolve().parents[1]
if str(PROTO_ROOT) not in sys.path:
    sys.path.insert(0, str(PROTO_ROOT))

import mintmatter as mm
from mintmatter.examples import (
    build_aspirin_esp_2d_data,
    build_c60_fullerene,
    build_caffeine_3d,
    build_dual_atom_ni_fe_n6_data,
    build_gc_basepair_3d,
    build_layered_licoo2,
    build_mof5_cage,
    build_oseltamivir_2d_data,
    build_perovskite_supercell,
    build_rubpy3_3d,
    build_twisted_bilayer_graphene,
)
from mintmatter.structures import _miter_extension


# --------------------------------------------------------------------------- #
# 1. 2D Molecular Geometry Tests (Bond Lengths, Angles, Crossings, Mitering)
# --------------------------------------------------------------------------- #
def test_oseltamivir_exact_acs1996_bond_lengths_and_angles() -> None:
    data = build_oseltamivir_2d_data()
    rep = mm.validate_molecule_2d(data["atoms"], data["bonds"])

    # All 22 covalent bonds must have exact canonical length 1.000
    assert len(rep["covalent_lengths"]) == 22
    assert rep["length_cv"] < 1e-6, f"Non-uniform bond lengths: CV={rep['length_cv']}"
    assert all(abs(L - 1.0) < 1e-6 for L in rep["covalent_lengths"])

    # Every 2-bonded / 3-bonded vertex must have exact 120° or 240° (complement of 120°) angles
    for atom_idx, ang in rep["vertex_angles_deg"]:
        assert min(abs(ang - 120.0), abs(ang - 240.0)) < 1e-4, (
            f"Atom {atom_idx} has non-ACS1996 angle {ang:.3f}°"
        )

    # Strictly zero unintended bond crossings and clean non-bonded clearance
    assert rep["crossings"] == [], f"Unexpected bond crossings: {rep['crossings']}"
    assert rep["min_nonbonded_dist"] >= 0.99


def test_dual_atom_ni_fe_n6_exact_honeycomb_angles_and_zero_crossings() -> None:
    data = build_dual_atom_ni_fe_n6_data()
    rep = mm.validate_molecule_2d(data["atoms"], data["bonds"])

    # Zero crossings across ALL bonds (including coordination bonds & axial *OOH wedge!)
    assert rep["crossings"] == [], f"Unexpected bond crossings: {rep['crossings']}"

    # Every ring bond in the 6 fused hexagons must be exact length 1.000
    # (only the axial Fe–O wedge bond has length 1.2 * sqrt(3)/2 = 1.039)
    for L in rep["covalent_lengths"]:
        assert 0.99 <= L <= 1.05, f"Unexpected covalent bond length {L:.3f}"

    # All hexagonal scaffold ring vertices must have exact 120° / 240° angles
    # (exclude Fe index 1 which only has 1 covalent bond to O30, and O30 which has 150°/210° to OH)
    for atom_idx, ang in rep["vertex_angles_deg"]:
        if atom_idx in (1, 30):
            assert min(abs(ang - 150.0), abs(ang - 210.0)) < 0.5
        else:
            assert min(abs(ang - 120.0), abs(ang - 240.0)) < 1e-4, (
                f"Scaffold atom {atom_idx} has crooked angle {ang:.3f}°"
            )


def test_acyclic_double_bond_miter_lands_dead_on_adjacent_120_bond() -> None:
    """Verify exact geometric line–line intersection for a trigonal sp² C=O carbonyl."""
    # C=O pointing straight up (0, 1); adjacent single bond leaving at -30° (cos(-30), sin(-30))
    u_vec = (0.0, 1.0)
    n_vec = (-1.0, 0.0)
    off = 0.08
    # Right side of C=O is -n_vec = (+1, 0), adjacent bond at -30° is (+sqrt(3)/2, -0.5)
    adj = [(math.sqrt(3.0) / 2.0, -0.5), (-math.sqrt(3.0) / 2.0, -0.5)]
    t_right = _miter_extension(u_vec, n_vec, -1.0, off, adj)
    t_left = _miter_extension(u_vec, n_vec, +1.0, off, adj)

    # Analytically: at x = +off, the -30° ray has y = -off / sqrt(3)
    expected = -off / math.sqrt(3.0)
    assert abs(t_right - expected) < 1e-9
    assert abs(t_left - expected) < 1e-9


# --------------------------------------------------------------------------- #
# 2. 3D Crystal & Molecular Geometry Invariant Tests
# --------------------------------------------------------------------------- #
def test_perovskite_cage_exact_octahedral_coordination_and_90deg_angles() -> None:
    a = 6.29
    sup = build_perovskite_supercell(a=a, centered_cage=True)
    coords = sup["coords"]
    syms = sup["symbols"]
    bonds = sup["bonds"]

    assert syms.count("Cs") == 1
    assert syms.count("Pb") == 8
    assert len(sup["polyhedra"]) == 8 * 8  # 8 octahedra × 8 triangular faces each

    pb_ligs: dict[int, list[int]] = defaultdict(list)
    for i, j in bonds:
        if syms[i] == "Pb" and syms[j] == "I":
            pb_ligs[i].append(j)
            d = float(np.linalg.norm(coords[j] - coords[i]))
            assert abs(d - 0.5 * a) < 1e-9

    assert len(pb_ligs) == 8
    for pb_i, ligs in pb_ligs.items():
        assert len(ligs) == 6
        vecs = [coords[k] - coords[pb_i] for k in ligs]
        vecs = [v / np.linalg.norm(v) for v in vecs]
        for u_idx in range(6):
            for v_idx in range(u_idx + 1, 6):
                ang = math.degrees(math.acos(float(np.clip(np.dot(vecs[u_idx], vecs[v_idx]), -1.0, 1.0))))
                assert min(abs(ang - 90.0), abs(ang - 180.0)) < 1e-6


def test_layered_licoo2_exact_6_coordination_and_gallery_clearance() -> None:
    lco = build_layered_licoo2()
    coords = lco["coords"]
    syms = lco["symbols"]

    co_ligs: dict[int, list[int]] = defaultdict(list)
    for i, j in lco["bonds"]:
        co_ligs[i].append(j)
    assert len(co_ligs) == 18  # 2 slabs × 3×3 Co
    for co_i, ligs in co_ligs.items():
        assert len(ligs) == 6
        lens = [float(np.linalg.norm(coords[k] - coords[co_i])) for k in ligs]
        assert max(lens) - min(lens) < 1e-6

    # All Li+ ions sit squarely in the interlayer gallery between the two CoO2 slabs
    li_zs = [coords[i, 2] for i, s in enumerate(syms) if s == "Li"]
    co_zs = sorted({round(float(coords[i, 2]), 2) for i, s in enumerate(syms) if s == "Co"})
    assert len(co_zs) == 2
    mid_z = 0.5 * (co_zs[0] + co_zs[1])
    assert all(abs(z - mid_z) < 1e-6 for z in li_zs)


def test_c60_fullerene_exact_icosahedral_angles_and_degree() -> None:
    c60 = build_c60_fullerene()
    coords = c60["coords"]
    bonds = c60["bonds"]

    assert len(coords) == 60
    assert len(bonds) == 90

    adj: dict[int, list[int]] = defaultdict(list)
    lens = []
    for i, j in bonds:
        adj[i].append(j)
        adj[j].append(i)
        lens.append(float(np.linalg.norm(coords[j] - coords[i])))

    # Uniform edge length and exact degree-3 at every carbon
    assert max(lens) - min(lens) < 1e-5
    assert all(len(nbs) == 3 for nbs in adj.values())

    # Every C–C–C bond angle on a truncated icosahedron is exactly 108° (pentagon) or 120° (hexagon)
    pent_count = 0
    hex_count = 0
    for u, nbs in adj.items():
        for a_i in range(3):
            for b_i in range(a_i + 1, 3):
                v1 = coords[nbs[a_i]] - coords[u]
                v2 = coords[nbs[b_i]] - coords[u]
                ang = math.degrees(math.acos(float(np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1.0, 1.0))))
                if abs(ang - 108.0) < 0.05:
                    pent_count += 1
                elif abs(ang - 120.0) < 0.05:
                    hex_count += 1
                else:
                    pytest.fail(f"Invalid C60 vertex angle {ang:.3f}° at atom {u}")
    assert pent_count == 60  # 12 pentagons × 5 corners
    assert hex_count == 120  # 20 hexagons × 6 corners


def test_caffeine_3d_bond_lengths_and_double_bonds() -> None:
    caf = build_caffeine_3d()
    coords = caf["coords"]
    syms = caf["symbols"]
    bonds = caf["bonds"]

    assert len(coords) == 24
    assert len(bonds) == 25
    double_bonds = [(i, j) for i, j, o in bonds if o == 2]
    assert len(double_bonds) == 4  # 2 C=O carbonyls + C4=C5 + C8=N9

    for i, j, _ in bonds:
        d = float(np.linalg.norm(coords[j] - coords[i]))
        if "H" in (syms[i], syms[j]):
            assert 0.95 <= d <= 1.20, f"Invalid X–H bond length {d:.3f} Å"
        else:
            assert 1.15 <= d <= 1.55, f"Invalid heavy-atom bond length {d:.3f} Å"


def test_aspirin_esp_2d_exact_120deg_and_zero_crossings() -> None:
    data = build_aspirin_esp_2d_data()
    rep = mm.validate_molecule_2d(data["atoms"], data["bonds"])

    assert rep["length_cv"] < 1e-6
    assert all(abs(L - 1.0) < 1e-6 for L in rep["covalent_lengths"])
    for atom_idx, ang in rep["vertex_angles_deg"]:
        assert min(abs(ang - 120.0), abs(ang - 240.0)) < 1e-4, f"Atom {atom_idx} angle={ang:.3f}°"
    assert rep["crossings"] == []
    assert rep["min_nonbonded_dist"] >= 0.99


def test_mof5_cage_exact_tetrahedral_clusters_and_benzene_rings() -> None:
    mof = build_mof5_cage(L=12.90)
    coords = mof["coords"]
    syms = mof["symbols"]

    # 8 corner Zn₄O clusters -> 32 corner-sharing blue ZnO₄ tetrahedra (32 × 4 = 128 triangular faces!)
    assert syms.count("Zn") == 32
    assert len(mof["polyhedra"]) == 32 * 4
    assert len(mof["ring_fills"]) == 12
    assert len(mof["pore_spheres"]) == 1

    # Verify exact 1.94 Å Zn–O bond length & exact 109.4712° Zn–O–Zn tetrahedral angle at all 8 corners
    oxo_zns: dict[int, list[int]] = defaultdict(list)
    for i, j, _ in mof["bonds"]:
        if syms[i] == "O" and syms[j] == "Zn":
            oxo_zns[i].append(j)
    # Only the 8 central corner oxos bond to 4 Zn atoms
    corner_oxos = {o: zns for o, zns in oxo_zns.items() if len(zns) == 4}
    assert len(corner_oxos) == 8
    tet_angle = math.degrees(math.acos(-1.0 / 3.0))  # 109.47122°
    for o_i, zns in corner_oxos.items():
        vecs = []
        for zi in zns:
            v = coords[zi] - coords[o_i]
            assert abs(float(np.linalg.norm(v)) - 1.94) < 1e-6
            vecs.append(v / np.linalg.norm(v))
        for a in range(4):
            for b in range(a + 1, 4):
                ang = math.degrees(math.acos(float(np.clip(np.dot(vecs[a], vecs[b]), -1.0, 1.0))))
                assert abs(ang - tet_angle) < 1e-4

    # Verify all 12 BDC aromatic rings are exact 1.40 Å / 120° regular hexagons
    for ring_idx, _, _ in mof["ring_fills"]:
        assert len(ring_idx) == 6
        for k in range(6):
            p_prev = coords[ring_idx[(k - 1) % 6]]
            p_cur = coords[ring_idx[k]]
            p_next = coords[ring_idx[(k + 1) % 6]]
            v1 = p_prev - p_cur
            v2 = p_next - p_cur
            assert abs(float(np.linalg.norm(v2)) - 1.40) < 1e-5
            ang = math.degrees(math.acos(float(np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1.0, 1.0))))
            assert abs(ang - 120.0) < 1e-4


def test_rubpy3_exact_octahedral_ru_and_planar_bipyridines() -> None:
    ru = build_rubpy3_3d()
    coords = ru["coords"]
    syms = ru["symbols"]

    assert syms[0] == "Ru"
    assert syms.count("N") == 6
    assert len(ru["ring_fills"]) == 6

    # Verify exact 2.06 Å Ru–N bond length and exact 90° / 180° octahedral coordination
    n_indices = [j for i, j, _ in ru["bonds"] if i == 0 and syms[j] == "N"]
    assert len(n_indices) == 6
    vecs = []
    for ni in n_indices:
        v = coords[ni] - coords[0]
        assert abs(float(np.linalg.norm(v)) - 2.06) < 1e-6
        vecs.append(v / np.linalg.norm(v))
    for a in range(6):
        for b in range(a + 1, 6):
            ang = math.degrees(math.acos(float(np.clip(np.dot(vecs[a], vecs[b]), -1.0, 1.0))))
            assert min(abs(ang - 90.0), abs(ang - 180.0)) < 1e-5

    # Verify all 6 pyridine rings have exact 1.39 Å edges & 120.0° interior angles
    for ring_idx, _, _ in ru["ring_fills"]:
        assert len(ring_idx) == 6
        for k in range(6):
            v1 = coords[ring_idx[(k - 1) % 6]] - coords[ring_idx[k]]
            v2 = coords[ring_idx[(k + 1) % 6]] - coords[ring_idx[k]]
            assert abs(float(np.linalg.norm(v2)) - 1.39) < 1e-5
            ang = math.degrees(math.acos(float(np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1.0, 1.0))))
            assert abs(ang - 120.0) < 1e-4


def test_gc_basepair_three_watson_crick_hbond_distances() -> None:
    gc = build_gc_basepair_3d()
    coords = gc["coords"]
    syms = gc["symbols"]

    assert len(gc["dashed_bonds"]) == 3
    # Verify crystallographic donor–acceptor distances (O6···N4 = 2.91 Å, N1···N3 = 2.95 Å, N2···O2 = 2.86 Å)
    d_top = float(np.linalg.norm(coords[9] - coords[22]))   # O6···N4
    d_mid = float(np.linalg.norm(coords[0] - coords[16]))   # N1···N3
    d_bot = float(np.linalg.norm(coords[10] - coords[23]))  # N2···O2
    assert 2.80 <= d_top <= 3.00
    assert 2.80 <= d_mid <= 3.00
    assert 2.80 <= d_bot <= 3.00

    # All covalent bonds in reasonable chemical ranges
    for i, j, _ in gc["bonds"]:
        d = float(np.linalg.norm(coords[j] - coords[i]))
        if "H" in (syms[i], syms[j]):
            assert 0.95 <= d <= 1.15
        else:
            assert 1.18 <= d <= 1.52


def test_twisted_bilayer_graphene_exact_honeycomb_and_spacing() -> None:
    tblg = build_twisted_bilayer_graphene(twist_deg=21.787)
    coords = tblg["coords"]
    syms = tblg["symbols"]
    bonds = tblg["bonds"]

    assert tblg["n_bottom"] > 20 and tblg["n_top"] > 20
    # Verify exact 3.35 Å graphite interlayer spacing between bottom and top sheets
    z_bot = {round(float(coords[i, 2]), 4) for i, s in enumerate(syms) if s == "C"}
    z_top = {round(float(coords[i, 2]), 4) for i, s in enumerate(syms) if s == "C_top"}
    assert z_bot == {0.0}
    assert z_top == {3.35}

    # Verify exact 1.42 Å C–C honeycomb bond lengths and exact 120.0° ring angles
    adj: dict[int, list[int]] = defaultdict(list)
    for i, j, _ in bonds:
        d = float(np.linalg.norm(coords[j] - coords[i]))
        assert abs(d - 1.42) < 1e-5
        adj[i].append(j)
        adj[j].append(i)
    for u, nbs in adj.items():
        if len(nbs) >= 2:
            for a in range(len(nbs)):
                for b in range(a + 1, len(nbs)):
                    v1 = coords[nbs[a]] - coords[u]
                    v2 = coords[nbs[b]] - coords[u]
                    ang = math.degrees(math.acos(float(np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1.0, 1.0))))
                    assert abs(ang - 120.0) < 1e-4


# --------------------------------------------------------------------------- #
# 3. End-to-End Rendering & Preflight Ship Gate Tests (Light & Dark Themes)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("style", ["prism", "obsidian"])
def test_molecule_and_crystal_panels_render_and_pass_ship_gate(style: str) -> None:
    asp = build_aspirin_esp_2d_data()
    p_2d = mm.molecule(
        asp["atoms"],
        asp["bonds"],
        atom_values=asp["atom_values"],
        curved_arrows=asp["curved_arrows"],
        annotations=asp["annotations"],
        formula_box="Aspirin",
        title="2D ACS-1996 molecule with ESP contour",
        height_mm=64.0,
    )
    mof = build_mof5_cage()
    p_3d = mm.crystal(
        mof["coords"],
        mof["symbols"],
        cell=mof["cell"],
        bonds=mof["bonds"],
        polyhedra=mof["polyhedra"],
        ring_fills=mof["ring_fills"],
        pore_spheres=mof["pore_spheres"],
        render_style="vesta",
        formula_box="MOF-5",
        legend_items=[("Zn", "Zn₄O"), ("C", "BDC")],
        title="3D MOF-5 cage with pore sphere",
        height_mm=64.0,
    )
    exp = mm.render("Geometry-verified 2D ESP and 3D MOF-5 structures", p_2d, p_3d, style=style)
    rep = mm.check_matter(exp, width="slide")
    plt.close(exp.fig)
    assert rep["ship"] is True, f"Ship gate failed in style={style}: {rep['issues']}"
