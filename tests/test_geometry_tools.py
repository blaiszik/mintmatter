"""Structure geometry on published crystal structures: bonds, polyhedra, boundary completion,
supercells, formulae and view selection."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from mintfig import ExplainError

from mintmatter._geometry import (
    best_view,
    classify_shape,
    complete_boundary,
    find_polyhedra,
    guess_bonds,
    reduced_formula,
    supercell,
    view_direction,
)
from mintmatter.io import Structure, read

FIX = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture(scope="module")
def nacl() -> Structure:
    return read(FIX / "NaCl.cif")


@pytest.fixture(scope="module")
def srtio3() -> Structure:
    return read(FIX / "SrTiO3.cif")


@pytest.fixture(scope="module")
def licoo2() -> Structure:
    return read(FIX / "LiCoO2.cif")


@pytest.fixture(scope="module")
def rutile() -> Structure:
    return read(FIX / "TiO2_rutile.cif")


@pytest.fixture(scope="module")
def si() -> Structure:
    return read(FIX / "Si_diamond.cif")


def _coordination(s: Structure, element: str) -> set[int]:
    b = guess_bonds(s)
    cn = Counter()
    for i, j in b.pairs:
        cn[i] += 1
        cn[j] += 1
    return {cn[k] for k, sym in enumerate(s.symbols) if sym == element}


# --------------------------------------------------------------------------- #
# Bonds
# --------------------------------------------------------------------------- #


def test_coordination_numbers(nacl, srtio3, licoo2, rutile, si) -> None:
    assert _coordination(nacl, "Na") == {6}
    assert _coordination(nacl, "Cl") == {6}
    assert _coordination(srtio3, "Ti") == {6}
    assert _coordination(srtio3, "Sr") == {12}
    assert _coordination(licoo2, "Co") == {6}
    assert _coordination(licoo2, "Li") == {6}
    assert _coordination(rutile, "Ti") == {6}
    assert _coordination(rutile, "O") == {3}
    assert _coordination(si, "Si") == {4}


def test_bond_lengths_match_published_geometry(nacl, srtio3, si) -> None:
    assert np.allclose(guess_bonds(nacl).lengths, 5.6402 / 2, atol=1e-4)
    b = guess_bonds(srtio3)
    ti_o = [d for (i, j), d in zip(b.pairs, b.lengths) if {srtio3.symbols[i], srtio3.symbols[j]}
            == {"Ti", "O"}]
    assert np.allclose(ti_o, 3.9051 / 2, atol=1e-4)
    assert np.allclose(guess_bonds(si).lengths, 5.431020511 * np.sqrt(3) / 4, atol=1e-6)


def test_cation_contacts_are_not_bonds(srtio3, licoo2) -> None:
    for s in (srtio3, licoo2):
        b = guess_bonds(s)
        assert all("O" in (s.symbols[i], s.symbols[j]) for i, j in b.pairs)
    # Co-Co at a = 2.816 A is within 1.15 x 2 x 1.26 A, so it appears only when asked for.
    forced = guess_bonds(licoo2, cation_cation=True)
    assert any(licoo2.symbols[i] == licoo2.symbols[j] == "Co" for i, j in forced.pairs)
    assert "metallic" in forced.kinds


def test_bond_kinds(nacl, licoo2, si) -> None:
    assert set(guess_bonds(nacl).kinds) == {"ionic"}
    assert set(guess_bonds(si).kinds) == {"covalent"}
    b = guess_bonds(licoo2)
    kinds = {frozenset((licoo2.symbols[i], licoo2.symbols[j])): k
             for (i, j), k in zip(b.pairs, b.kinds)}
    assert kinds[frozenset(("Co", "O"))] == "covalent"  # Δχ = 1.56
    assert kinds[frozenset(("Li", "O"))] == "ionic"  # Δχ = 2.46


def test_bond_images_cross_cell_faces(nacl) -> None:
    b = guess_bonds(nacl)
    assert b.crossing.any() and not b.crossing.all()
    # Rebuilding every bond from (i, j, image) reproduces its length.
    vec = (nacl.frac[b.pairs[:, 1]] + b.images - nacl.frac[b.pairs[:, 0]]) @ nacl.cell
    assert np.allclose(np.linalg.norm(vec, axis=1), b.lengths)


def test_bonds_scale_with_supercell(licoo2) -> None:
    sc = supercell(licoo2, (2, 2, 1))
    assert len(guess_bonds(sc)) == 4 * len(guess_bonds(licoo2))


def test_molecule_bonds_without_cell() -> None:
    s = read(FIX / "benzene.xyz")
    b = guess_bonds(s)
    assert len(b) == 12 and not b.crossing.any()
    assert np.allclose(np.sort(b.lengths), [1.09] * 6 + [1.39] * 6, atol=1e-4)


def test_guess_bonds_validates_input(nacl) -> None:
    with pytest.raises(ExplainError):
        guess_bonds("NaCl.cif")  # type: ignore[arg-type]
    with pytest.raises(ExplainError, match="tolerance"):
        guess_bonds(nacl, tolerance=3.0)


# --------------------------------------------------------------------------- #
# Polyhedra
# --------------------------------------------------------------------------- #


def test_default_polyhedra(nacl, srtio3, licoo2, rutile) -> None:
    for s, centre in ((nacl, "Na"), (srtio3, "Ti"), (licoo2, "Co"), (rutile, "Ti")):
        polys = find_polyhedra(s)
        assert {s.symbols[p.center] for p in polys} == {centre}
        assert len(polys) == s.symbols.count(centre)
        assert all(p.coordination == 6 and p.shape == "octahedron" for p in polys)
    # LiCoO2's octahedra are trigonally compressed, NaCl's are ideal.
    assert find_polyhedra(nacl)[0].distortion < 0.1
    assert 1.0 < find_polyhedra(licoo2)[0].distortion < 10.0


def test_explicit_centres_and_ligands(srtio3, licoo2, si) -> None:
    (sr,) = find_polyhedra(srtio3, centers="Sr")
    assert sr.coordination == 12 and sr.shape == "cuboctahedron"
    li = find_polyhedra(licoo2, centers=["Li"])
    assert len(li) == 3 and all(p.shape == "octahedron" for p in li)
    tet = find_polyhedra(si, centers="Si", ligands="Si")
    assert len(tet) == 8 and all(p.shape == "tetrahedron" for p in tet)
    assert all(p.distortion < 0.1 for p in tet)
    assert find_polyhedra(si) == ()  # no anions, no default polyhedra
    with pytest.raises(ExplainError, match="out of range"):
        find_polyhedra(si, centers=[99])


def test_polyhedron_vertices_are_ligand_images(licoo2) -> None:
    for p in find_polyhedra(licoo2):
        expect = (licoo2.frac[list(p.ligands)] + p.images) @ licoo2.cell
        assert np.allclose(p.vertices, expect)
        d = np.linalg.norm(p.vertices - licoo2.cart[p.center], axis=1)
        assert np.allclose(d, p.distances)


@pytest.mark.parametrize(
    ("vectors", "shape"),
    [
        ([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], "tetrahedron"),
        ([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]], "square planar"),
        ([[1, 0, 0.6], [-0.5, 0.87, 0.6], [-0.5, -0.87, 0.6],
          [1, 0, -0.6], [-0.5, 0.87, -0.6], [-0.5, -0.87, -0.6]], "trigonal prism"),
        ([[0, 0, 1], [0, 0, -1], [1, 0, 0], [-0.5, 0.87, 0], [-0.5, -0.87, 0]],
         "trigonal bipyramid"),
        ([[0, 0, -1], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]], "square pyramid"),
        ([[a, b, c] for a in (1, -1) for b in (1, -1) for c in (1, -1)], "cube"),
    ],
)
def test_shape_labels_from_geometry(vectors, shape) -> None:
    rng = np.random.default_rng(0)
    v = np.asarray(vectors, dtype=float)[rng.permutation(len(vectors))]  # order-independent
    assert classify_shape(v * 2.0)[0] == shape


# --------------------------------------------------------------------------- #
# Boundary completion
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("name", ["NaCl.cif", "LiCoO2.cif", "TiO2_rutile.cif"])
def test_boundary_completion_closes_every_polyhedron(name: str) -> None:
    s = read(FIX / name)
    ds = complete_boundary(s)
    drawn = ds.structure
    assert drawn.cell is None and drawn.formula == s.formula
    assert np.allclose(drawn.cart, (s.frac[ds.site] + ds.image) @ s.cell)
    assert len(set(zip(ds.site, map(tuple, ds.image)))) == len(drawn)  # no duplicates
    parent = {p.center: p for p in find_polyhedra(s)}
    centres = [k for k in range(len(drawn)) if ds.site[k] in parent]
    assert sorted(p.center for p in ds.polyhedra) == centres
    straddling = 0
    for p in ds.polyhedra:
        ref = parent[ds.site[p.center]]
        assert p.coordination == ref.coordination == len(p.ligands)
        d = np.linalg.norm(drawn.cart[list(p.ligands)] - drawn.cart[p.center], axis=1)
        assert np.allclose(np.sort(d), np.sort(ref.distances))
        frac = s.frac[ds.site[list(p.ligands)]] + ds.image[list(p.ligands)]
        straddling += bool(np.any((frac < -1e-6) | (frac > 1 + 1e-6)))
    assert straddling > 0  # the test exercises polyhedra that cross the cell boundary


def test_boundary_atoms_nacl(nacl) -> None:
    ds = complete_boundary(nacl)
    counts = Counter(ds.structure.symbols)
    assert counts["Na"] == 14  # 8 corners + 6 face centres
    inside = np.all((ds.structure.cart > -1e-6) & (ds.structure.cart < 5.6402 + 1e-6), axis=1)
    assert Counter(np.array(ds.structure.symbols)[inside]) == {"Na": 14, "Cl": 13}
    deg = Counter()
    for a, b in ds.bonds:
        deg[a] += 1
        deg[b] += 1
    assert all(deg[k] == 6 for k, sym in enumerate(ds.structure.symbols) if sym == "Na")
    assert len(ds.bond_kinds) == len(ds.bonds)


def test_boundary_completion_rutile_and_molecule(rutile) -> None:
    ds = complete_boundary(rutile)
    assert Counter(ds.structure.symbols)["Ti"] == 9  # 8 corners + body centre
    with pytest.raises(ExplainError, match="periodic"):
        complete_boundary(read(FIX / "benzene.xyz"))


# --------------------------------------------------------------------------- #
# Supercell and formula
# --------------------------------------------------------------------------- #


def test_supercell(licoo2) -> None:
    sc = supercell(licoo2, (2, 2, 1))
    assert len(sc) == 48 and sc.formula == "LiCoO2"
    assert np.allclose(sc.cell[:2], 2 * licoo2.cell[:2]) and np.allclose(sc.cell[2], licoo2.cell[2])
    assert sc.frac.min() >= 0 and sc.frac.max() < 1
    for bad in [(0, 1, 1), (1.5, 1, 1), (1, 1)]:
        with pytest.raises(ExplainError):
            supercell(licoo2, bad)
    with pytest.raises(ExplainError):
        supercell(read(FIX / "benzene.xyz"), (2, 2, 2))


def test_reduced_formula(licoo2, rutile, srtio3) -> None:
    assert reduced_formula(licoo2) == "LiCoO2"
    assert reduced_formula(licoo2, form="unicode") == "LiCoO₂"
    assert reduced_formula(rutile) == "TiO2"
    assert reduced_formula(srtio3, "unicode") == "SrTiO₃"
    assert reduced_formula(read(FIX / "benzene.xyz")) == "C6H6"  # molecules are not reduced
    with pytest.raises(ExplainError, match="form"):
        reduced_formula(licoo2, form="latex")  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# View selection
# --------------------------------------------------------------------------- #


def test_view_direction_matches_renderer() -> None:
    try:
        from mintmatter._render3d import rotation_matrix
    except (ImportError, AttributeError):
        pytest.skip("renderer not importable")
    for az, el in [(26.0, 18.0), (124.0, 83.0), (300.0, 120.0)]:
        toward_viewer = rotation_matrix(az, el).T @ np.array([0.0, 0.0, 1.0])
        assert np.allclose(toward_viewer, view_direction(az, el))


def test_best_view_layered_crystal_shows_layers_edge_on(licoo2) -> None:
    az, el = best_view(licoo2)
    v = view_direction(az, el)
    c_hat = licoo2.cell[2] / np.linalg.norm(licoo2.cell[2])
    assert abs(v @ c_hat) < 0.35  # stacking axis lies close to the image plane
    assert best_view(licoo2) == (az, el)  # deterministic


def test_best_view_is_a_tilted_zone_axis(nacl) -> None:
    v = view_direction(*best_view(nacl))
    axes = [np.array(u, float) / np.linalg.norm(u) for u in
            ([1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1], [1, -1, 0],
             [1, 0, -1], [0, 1, -1], [1, 1, 1], [1, 1, -1], [1, -1, 1], [-1, 1, 1])]
    tilt = min(np.degrees(np.arccos(min(1.0, abs(v @ a)))) for a in axes)
    assert 3.0 < tilt < 12.0  # a few degrees off a low-index zone axis


def test_best_view_molecule_faces_the_ring() -> None:
    s = read(FIX / "benzene.xyz")
    x = s.cart - s.cart.mean(axis=0)
    normal = np.cross(x[0], x[1])
    normal /= np.linalg.norm(normal)
    assert abs(view_direction(*best_view(s)) @ normal) > 0.999


def test_boundary_completion_can_draw_one_polyhedron_per_site(nacl) -> None:
    ds = complete_boundary(nacl, polyhedron_images="one")
    sites = sorted(int(ds.site[p.center]) for p in ds.polyhedra)
    assert sites == sorted(p.center for p in find_polyhedra(nacl))  # each Na site once: 4, not 14
    assert Counter(ds.structure.symbols)["Na"] == 14  # the closed cell's atoms are all still drawn
    with pytest.raises(ExplainError):
        complete_boundary(nacl, polyhedron_images="some")


def test_best_view_with_drawn_radii_reports_its_zone_axis(nacl) -> None:
    view = best_view(nacl, detail=True)
    assert (view.azim, view.elev) == pytest.approx(best_view(nacl), abs=0.051)
    assert view.zone_axis is not None and 3.0 < view.offset_deg < 12.0
    drawn = complete_boundary(nacl).structure
    radii = np.full(len(drawn), 0.6)
    v2 = best_view(nacl, coords=drawn.cart, radii=radii, detail=True)
    d = np.asarray(v2.zone_axis, float) @ nacl.cell
    ang = np.degrees(np.arccos(abs(view_direction(v2.azim, v2.elev) @ d) / np.linalg.norm(d)))
    assert ang == pytest.approx(v2.offset_deg, abs=1e-6)
