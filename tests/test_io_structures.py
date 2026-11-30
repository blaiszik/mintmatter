"""Structure readers: CIF, POSCAR/CONTCAR, XYZ/extXYZ, and the duck-typed adapters.

Fixtures are authored from published parameters (cited inside each file) or are synthetic.
"""

from __future__ import annotations

import dataclasses
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from mintfig import ExplainError

from mintmatter._geometry import find_polyhedra, guess_bonds
from mintmatter.io import (
    SpaceGroup,
    Structure,
    detect_kind,
    from_ase,
    from_pymatgen,
    read,
    read_cif,
)
from mintmatter.io.cif import parse_blocks, parse_symop

FIX = Path(__file__).resolve().parent / "fixtures"


def _write(tmp_path: Path, name: str, text: str) -> Path:
    p = tmp_path / name
    p.write_text(text)
    return p


def _counts(s: Structure) -> dict[str, int]:
    out: dict[str, int] = {}
    for sym in s.symbols:
        out[sym] = out.get(sym, 0) + 1
    return out


# --------------------------------------------------------------------------- #
# CIF: symmetry expansion and physics
# --------------------------------------------------------------------------- #


def test_nacl_cif_expands_to_conventional_cell() -> None:
    s = read(FIX / "NaCl.cif")
    assert _counts(s) == {"Na": 4, "Cl": 4}
    assert s.formula == "NaCl"
    assert s.spacegroup == SpaceGroup("Fm-3m", 225)
    assert np.allclose(np.diag(s.cell), 5.6402)  # "5.6402(3)": uncertainty stripped
    assert s.source["format"] == "cif" and s.source["n_symops"] == 192
    na = s.symbols.index("Na")
    (poly,) = [p for p in find_polyhedra(s) if p.center == na]
    assert poly.coordination == 6 and poly.shape == "octahedron"
    assert np.allclose(poly.distances, 5.6402 / 2, atol=1e-4)


def test_srtio3_cif_new_style_tags_and_text_fields() -> None:
    s = read(FIX / "SrTiO3.cif")
    assert _counts(s) == {"Sr": 1, "Ti": 1, "O": 3}
    assert s.formula == "SrTiO3"
    assert s.spacegroup == SpaceGroup("Pm-3m", 221)
    (blk,) = parse_blocks((FIX / "SrTiO3.cif").read_text())
    assert "authored as a reader fixture" in blk.items["_publ_section_title"]
    assert blk.items["_chemical_name_common"] == "strontium titanate"


def test_licoo2_cif_skips_block_without_atoms_and_has_published_bonds() -> None:
    s = read(FIX / "LiCoO2.cif")
    assert s.source["block"] == "LiCoO2"
    assert _counts(s) == {"Li": 3, "Co": 3, "O": 6}
    assert s.formula == "LiCoO2"
    assert s.spacegroup == SpaceGroup("R-3m", 166)
    assert s.cell[0, 0] == pytest.approx(2.8161)
    assert np.linalg.norm(s.cell[2]) == pytest.approx(14.0536)
    b = guess_bonds(s)
    pairs = {tuple(sorted((s.symbols[i], s.symbols[j]))) for i, j in b.pairs}
    assert pairs == {("Co", "O"), ("Li", "O")}
    co_o = b.lengths[[{s.symbols[i], s.symbols[j]} == {"Co", "O"} for i, j in b.pairs]]
    li_o = b.lengths[[{s.symbols[i], s.symbols[j]} == {"Li", "O"} for i, j in b.pairs]]
    assert np.allclose(co_o, 1.92, atol=0.005)  # Akimoto et al. (1998): Co-O 1.92 A
    assert np.allclose(li_o, 2.09, atol=0.01)


def test_cif_block_option(tmp_path: Path) -> None:
    assert read(FIX / "LiCoO2.cif", block="licoo2").formula == "LiCoO2"
    assert read(FIX / "LiCoO2.cif", block=1).formula == "LiCoO2"
    with pytest.raises(ExplainError, match="no atom sites"):
        read(FIX / "LiCoO2.cif", block="global")
    with pytest.raises(ExplainError, match="no data block named"):
        read(FIX / "LiCoO2.cif", block="nope")
    with pytest.raises(ExplainError, match="out of range"):
        read(FIX / "LiCoO2.cif", block=7)


def test_rutile_cif_bond_lengths() -> None:
    s = read(FIX / "TiO2_rutile.cif")
    assert _counts(s) == {"Ti": 2, "O": 4}
    assert s.formula == "TiO2"
    assert s.spacegroup == SpaceGroup("P42/mnm", 136)
    for p in find_polyhedra(s):
        # Burdett et al. (1987) at 295 K: 4 equatorial 1.949 A, 2 apical 1.980 A.
        assert np.allclose(p.distances, [1.949] * 4 + [1.980] * 2, atol=0.002)
        assert p.shape == "octahedron"


def test_diamond_si_cif() -> None:
    s = read(FIX / "Si_diamond.cif")
    assert len(s) == 8 and s.formula == "Si"
    b = guess_bonds(s)
    assert len(b) == 16  # 8 atoms x 4 bonds / 2
    assert np.allclose(b.lengths, 5.431020511 * np.sqrt(3) / 4, atol=1e-6)


def test_partial_occupancy_and_duplicate_sites_merged(tmp_path: Path) -> None:
    p = _write(tmp_path, "mixed.cif", """\
data_mixed
_cell_length_a 4.2
_cell_length_b 4.2
_cell_length_c 4.2
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Fe1 Fe2+ 0 0 0 0.5
Co1 Co2+ 0 0 0 0.5
Fe1b Fe2+ 1.0 0 0 0.5
O1 O2- 1/2 1/2 1/2 1
""")
    s = read(p)
    assert s.symbols == ("Fe", "Co", "O")  # Fe1b is Fe1 one lattice vector away
    assert np.allclose(s.occupancy, [0.5, 0.5, 1.0])
    assert s.labels == ("Fe1", "Co1", "O1")
    assert s.formula == "Fe0.5Co0.5O"
    assert s.spacegroup is None


def test_cif_space_group_without_operations_refuses_to_guess() -> None:
    if importlib.util.find_spec("pymatgen") is not None:
        pytest.skip("pymatgen installed: the reader falls back to it")
    with pytest.raises(ExplainError) as err:
        read(FIX / "NaCl_no_symops.cif")
    assert "symmetry operations" in err.value.fix_hint
    assert "pymatgen" in err.value.fix_hint
    assert err.value.rule == "matter_cif_no_symops"


def test_parse_symop_forms() -> None:
    rot, t = parse_symop("-x+1/2, y-x, 1/2+z")
    assert np.allclose(rot, [[-1, 0, 0], [-1, 1, 0], [0, 0, 1]])
    assert np.allclose(t, [0.5, 0, 0.5])
    with pytest.raises(ValueError):
        parse_symop("x, y")


CIF_HEAD = """\
data_bad
_cell_length_a 4.0
_cell_length_b 4.0
_cell_length_c 4.0
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
"""
SITES = """\
loop_
_atom_site_label
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Na1 0 0 0
"""


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("_cell_length_a 4.0\n", "before the first data_"),
        (CIF_HEAD + "_title 'unclosed\n" + SITES, "line 8: quoted value"),
        (CIF_HEAD + "loop_\n_atom_site_label\n_atom_site_fract_x\n_atom_site_fract_y\n"
         "_atom_site_fract_z\nNa1 0 0\n", "not a whole number of rows"),
        (CIF_HEAD.replace("_cell_length_b 4.0\n", "") + SITES, "_cell_length_b is missing"),
        (CIF_HEAD + "loop_\n_space_group_symop_operation_xyz\n'x, y, w'\n" + SITES,
         "cannot read symmetry operation"),
        (CIF_HEAD + "stray\n" + SITES, "has no tag"),
        (CIF_HEAD + "_note\n;\nnever closed\n", "never closed"),
        (CIF_HEAD + SITES.replace("Na1", "Qq1"), "cannot tell the element"),
        (CIF_HEAD + SITES.replace("Na1 0 0 0", "Na1 0 zero 0"), "not a number"),
        (CIF_HEAD + "loop_\n_atom_site_label\n_atom_site_Cartn_x\n_atom_site_Cartn_y\n"
         "_atom_site_Cartn_z\nNa1 0 0 0\n", "Cartesian"),
    ],
)
def test_malformed_cif_raises_explain_error(tmp_path: Path, text: str, match: str) -> None:
    with pytest.raises(ExplainError, match=match) as err:
        read_cif(_write(tmp_path, "bad.cif", text))
    assert err.value.fix_hint


# --------------------------------------------------------------------------- #
# POSCAR / CONTCAR
# --------------------------------------------------------------------------- #


def test_poscar_direct() -> None:
    assert detect_kind(FIX / "POSCAR_SrTiO3") == "poscar"
    s = read(FIX / "POSCAR_SrTiO3")
    assert s.formula == "SrTiO3" and len(s) == 5
    assert np.allclose(s.cell, np.eye(3) * 3.9051)
    assert s.source["comment"].startswith("SrTiO3")


def test_poscar_cartesian_volume_scale_selective_dynamics() -> None:
    s = read(FIX / "NaCl_cart.vasp")
    assert np.allclose(s.cell, np.eye(3) * 5.6402, atol=1e-5)  # from a -V scale factor
    assert s.symbols == ("Na",) * 4 + ("Cl",) * 4  # 'Na_pv' POTCAR label read as Na
    assert np.allclose(s.frac[1], [0, 0.5, 0.5], atol=1e-6)
    flags = s.source["selective_dynamics"]
    assert flags[0] == [False, False, False] and flags[-1] == [True, True, False]
    assert np.allclose(guess_bonds(s).lengths, 2.8201, atol=1e-4)


POSCAR = """\
test
1.0
4.0 0 0
0 4.0 0
0 0 4.0
Na Cl
1 1
Direct
0 0 0
0.5 0.5 0.5
"""


@pytest.mark.parametrize(
    ("text", "match"),
    [
        (POSCAR.replace("Na Cl\n", ""), "line 6: no species line"),
        (POSCAR.replace("1 1\n", "1\n"), "2 species but 1 counts"),
        (POSCAR.replace("0.5 0.5 0.5\n", ""), "expected 2 coordinate lines"),
        (POSCAR.replace("1.0\n", "abc\n", 1), "line 2: the scale factor"),
        (POSCAR.replace("0 4.0 0\n", "0 4.0\n"), "line 4: expected 3 numbers"),
        (POSCAR.replace("Na Cl", "Na Xq"), "not an element symbol"),
        (POSCAR.replace("Direct", "Selective dynamics\nDirect"), "three T/F flags"),
        ("short\n1.0\n", "only 2 lines"),
    ],
)
def test_malformed_poscar(tmp_path: Path, text: str, match: str) -> None:
    with pytest.raises(ExplainError, match=match):
        read(_write(tmp_path, "POSCAR", text))


# --------------------------------------------------------------------------- #
# XYZ / extended XYZ
# --------------------------------------------------------------------------- #


def test_extxyz_lattice_and_properties() -> None:
    s = read(FIX / "NaCl.extxyz")
    assert s.periodic and np.allclose(s.cell, np.eye(3) * 5.6402)
    assert s.source["format"] == "extxyz"
    assert s.source["properties"] == ["species", "pos", "forces"]
    assert s.source["info"]["energy"] == "-27.1"
    assert len(guess_bonds(s)) == len(guess_bonds(read(FIX / "NaCl.cif")))


def test_plain_xyz_molecule() -> None:
    s = read(FIX / "benzene.xyz")
    assert not s.periodic and s.formula == "C6H6"
    b = guess_bonds(s)
    assert len(b) == 12
    assert np.allclose(np.sort(b.lengths), [1.09] * 6 + [1.39] * 6, atol=1e-4)


def test_xyz_atomic_numbers_frames_and_pbc_off(tmp_path: Path) -> None:
    water = "3\nwater\n8 0 0 0\n1 0.757 0.586 0\n1 -0.757 0.586 0\n"
    p = _write(tmp_path, "w.xyz", water + water.replace("water", "frame 2"))
    assert read(p).formula == "H2O"
    assert read(p, frame=1).source["comment"] == "frame 2"
    q = _write(tmp_path, "m.xyz", '1\nLattice="5 0 0 0 5 0 0 0 5" pbc="F F F"\nAr 0 0 0\n')
    assert read(q).cell is None


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("two\nx\nH 0 0 0\n", "line 1: first line of an XYZ frame"),
        ("3\nx\nH 0 0 0\n", "declares 3 atoms"),
        ("1\nx\nH 0 zero 0\n", "line 3: coordinate"),
        ("1\nx\nQq 0 0 0\n", "not an element symbol"),
        ('1\nLattice="1 0 0 0 1 0"\nH 0 0 0\n', "Lattice needs 9 numbers"),
        ("1\nProperties=species:S:1\nH 0 0 0\n", "lacks species or pos"),
    ],
)
def test_malformed_xyz(tmp_path: Path, text: str, match: str) -> None:
    with pytest.raises(ExplainError, match=match):
        read(_write(tmp_path, "bad.xyz", text))


def test_xyz_missing_frame(tmp_path: Path) -> None:
    with pytest.raises(ExplainError, match="frame 3 not found"):
        read(_write(tmp_path, "one.xyz", "1\nx\nH 0 0 0\n"), frame=3)


# --------------------------------------------------------------------------- #
# Dataclass behaviour and adapters
# --------------------------------------------------------------------------- #


def test_structure_is_frozen_and_validated() -> None:
    s = read(FIX / "NaCl.cif")
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.formula = "x"  # type: ignore[misc]
    with pytest.raises(ValueError):
        s.cart[0, 0] = 1.0
    with pytest.raises(ExplainError, match="unknown element"):
        Structure(symbols=("Xx",), cart=[[0, 0, 0]])
    with pytest.raises(ExplainError, match="expected \\(2, 3\\)"):
        Structure(symbols=("H", "H"), cart=[[0, 0, 0]])
    with pytest.raises(ExplainError, match="non-coplanar"):
        Structure(symbols=("H",), cart=[[0, 0, 0]], cell=np.zeros((3, 3)))


def test_adapters_are_duck_typed() -> None:
    site = SimpleNamespace(species={"Fe": 0.5, "Co": 0.5}, coords=[0.0, 0.0, 0.0])
    o = SimpleNamespace(species={"O": 1.0}, coords=[2.1, 2.1, 2.1])
    pmg = SimpleNamespace(sites=[site, o], lattice=SimpleNamespace(matrix=np.eye(3) * 4.2))
    s = from_pymatgen(pmg)
    assert s.symbols == ("Fe", "Co", "O") and np.allclose(s.occupancy, [0.5, 0.5, 1])
    assert s.source["format"] == "pymatgen" and s.periodic

    class FakeAtoms:
        pbc = (False, False, False)

        def get_chemical_symbols(self) -> list[str]:
            return ["O", "H", "H"]

        def get_positions(self) -> np.ndarray:
            return np.array([[0, 0, 0], [0.757, 0.586, 0], [-0.757, 0.586, 0]])

        def get_cell(self) -> np.ndarray:
            return np.zeros((3, 3))

    m = from_ase(FakeAtoms())
    assert m.cell is None and m.formula == "H2O"
    with pytest.raises(ExplainError):
        from_ase(object())
    with pytest.raises(ExplainError):
        from_pymatgen(object())
