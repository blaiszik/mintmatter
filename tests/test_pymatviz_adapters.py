"""Unit tests for duck-typed ecosystem adapters and bidirectional pymatviz bridges.

All fixtures are synthetic or published standard crystal parameters, duck-typed so the suite
runs with zero optional dependencies (no pymatgen, ase, phonopy, pymatviz, or plotly needed).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mintfig as mint
import numpy as np
import pytest
from mintfig import ExplainError

import mintmatter as mm
from mintmatter.io import (
    Pattern,
    Structure,
    from_ase,
    from_pymatgen,
    from_pymatgen_bands_dos,
    from_pymatgen_chem_pot,
    from_pymatgen_phase_diagram,
    from_pymatgen_phonon,
    from_pymatgen_pourbaix,
    from_pymatgen_xrd,
    from_pymatviz_elements,
    from_pymatviz_spacegroups,
    from_pymatviz_trajectory_msd,
    from_pymatviz_trajectory_rdf,
)

# --------------------------------------------------------------------------- #
# Realistic duck-typed fixtures (synthetic / textbook parameters)
# --------------------------------------------------------------------------- #


def _fake_pmg_structure() -> Any:
    """Synthetic cubic perovskite CsPbI3 (a = 6.29 Å, Pm-3m) in pymatgen Structure shape."""
    a = 6.29
    lattice = SimpleNamespace(matrix=np.eye(3) * a)
    sites = [
        SimpleNamespace(species={"Cs": 1.0}, coords=[0.0, 0.0, 0.0]),
        SimpleNamespace(species={"Pb": 1.0}, coords=[0.5 * a, 0.5 * a, 0.5 * a]),
        SimpleNamespace(species={"I": 1.0}, coords=[0.5 * a, 0.5 * a, 0.0]),
        SimpleNamespace(species={"I": 1.0}, coords=[0.5 * a, 0.0, 0.5 * a]),
        SimpleNamespace(species={"I": 1.0}, coords=[0.0, 0.5 * a, 0.5 * a]),
    ]
    return SimpleNamespace(
        sites=sites,
        lattice=lattice,
        get_space_group_info=lambda: ("Pm-3m", 221),
    )


def _fake_pmg_molecule() -> Any:
    """Synthetic H2O molecule in pymatgen Molecule shape (lattice=None)."""
    sites = [
        SimpleNamespace(species={"O": 1.0}, coords=[0.0, 0.0, 0.0]),
        SimpleNamespace(species={"H": 1.0}, coords=[0.757, 0.586, 0.0]),
        SimpleNamespace(species={"H": 1.0}, coords=[-0.757, 0.586, 0.0]),
    ]
    return SimpleNamespace(sites=sites, lattice=None)


def _fake_ase_atoms(periodic: bool = True) -> Any:
    class FakeAtoms:
        def __init__(self) -> None:
            self.pbc = (True, True, True) if periodic else (False, False, False)

        def get_chemical_symbols(self) -> list[str]:
            return ["Na", "Cl"] if periodic else ["O", "H", "H"]

        def get_positions(self) -> np.ndarray:
            if periodic:
                return np.array([[0.0, 0.0, 0.0], [2.82, 2.82, 2.82]])
            return np.array([[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]])

        def get_cell(self) -> np.ndarray:
            return np.eye(3) * 5.64 if periodic else np.zeros((3, 3))

    return FakeAtoms()


def _fake_xrd_pattern(*, with_wavelength: bool = True, with_d_hkls: bool = True) -> Any:
    """Synthetic cubic perovskite Bragg stick pattern (Cu Kα1, λ = 1.54056 Å)."""
    lam = 1.54056
    tt = np.array([14.08, 19.96, 24.52, 28.38, 31.82, 34.96, 40.62, 43.22])
    inten = np.array([96.0, 49.0, 26.0, 84.0, 34.0, 44.0, 22.0, 31.0])
    hkls = [
        [{"hkl": (1, 0, 0), "multiplicity": 6}],
        [{"hkl": (1, 1, 0), "multiplicity": 12}],
        [{"hkl": (1, 1, 1), "multiplicity": 8}],
        [{"hkl": (2, 0, 0), "multiplicity": 6}],
        [{"hkl": (2, 1, 0), "multiplicity": 24}],
        [{"hkl": (2, 1, 1), "multiplicity": 24}],
        [{"hkl": (2, 2, 0), "multiplicity": 12}],
        [{"hkl": (3, 0, 0), "multiplicity": 6}],
    ]
    d_hkls = lam / (2.0 * np.sin(np.radians(tt / 2.0))) if with_d_hkls else None
    return SimpleNamespace(
        x=tt,
        y=inten,
        hkls=hkls,
        d_hkls=d_hkls,
        wavelength=lam if with_wavelength else None,
    )


def _fake_composition(counts: dict[str, float], formula: str) -> Any:
    total = sum(counts.values())
    return SimpleNamespace(
        reduced_formula=formula,
        num_atoms=total,
        get_el_amt_dict=lambda: dict(counts),
        elements=[SimpleNamespace(symbol=k) for k in counts],
        get_atomic_fraction=lambda el: counts.get(getattr(el, "symbol", str(el)), 0.0) / total,
    )


def _fake_binary_pd() -> Any:
    """Synthetic Li–Si binary PhaseDiagram (values shaped like 0 K DFT hull)."""
    raw = [
        ({"Si": 1}, "Si", -5.42),
        ({"Li": 1, "Si": 3}, "LiSi3", -4.585),
        ({"Li": 1, "Si": 1}, "LiSi", -3.87),
        ({"Li": 12, "Si": 7}, "Li12Si7", -3.44),
        ({"Li": 13, "Si": 8}, "Li13Si8", -3.37),
        ({"Li": 15, "Si": 4}, "Li15Si4", -3.02),
        ({"Li": 1}, "Li", -1.90),
    ]
    entries = []
    for counts, form, e_pa in raw:
        comp = _fake_composition(counts, form)
        entries.append(
            SimpleNamespace(
                composition=comp,
                name=form,
                energy=e_pa * comp.num_atoms,
                energy_per_atom=e_pa,
            )
        )
    refs = {"Si": -5.42, "Li": -1.90}

    def get_form(e: Any) -> float:
        d = e.composition.get_el_amt_dict()
        tot = sum(d.values())
        return e.energy_per_atom - sum((v / tot) * refs[k] for k, v in d.items())

    return SimpleNamespace(
        all_entries=entries,
        elements=[SimpleNamespace(symbol="Si"), SimpleNamespace(symbol="Li")],
        get_form_energy_per_atom=get_form,
    )


def _fake_ternary_entries() -> list[dict[str, Any]]:
    """Synthetic Li–P–S ternary entries for ConvexHullWidget / PhaseDiagram."""
    return [
        {"composition": {"Li": 1}, "e_form_per_atom": 0.0, "name": "Li"},
        {"composition": {"P": 1}, "e_form_per_atom": 0.0, "name": "P"},
        {"composition": {"S": 1}, "e_form_per_atom": 0.0, "name": "S"},
        {"composition": {"Li": 2, "S": 1}, "e_form_per_atom": -1.45, "name": "Li2S"},
        {"composition": {"Li": 3, "P": 1}, "e_form_per_atom": -0.78, "name": "Li3P"},
        {"composition": {"P": 2, "S": 5}, "e_form_per_atom": -0.52, "name": "P2S5"},
        {"composition": {"Li": 3, "P": 1, "S": 4}, "e_form_per_atom": -1.32, "name": "Li3PS4"},
        {"composition": {"Li": 7, "P": 3, "S": 11}, "e_form_per_atom": -1.05, "name": "Li7P3S11"},
    ]


@dataclass(frozen=True)
class _FakeElement:
    symbol: str


@dataclass(frozen=True)
class _FakePourbaixEntry:
    name: str


def _fake_band_structure_and_dos() -> tuple[Any, Any]:
    """Synthetic BandStructureSymmLine + CompleteDos with direct gap 1.60 eV at Γ."""
    k = np.linspace(0.0, 3.0, 121)
    ef = 2.5
    vb1 = ef - 0.1 - 1.2 * np.sin(0.5 * np.pi * k / 3.0) ** 2
    vb2 = ef - 0.8 - 0.5 * np.cos(np.pi * k) ** 2
    cb1 = ef + 1.5 + 1.1 * np.sin(0.5 * np.pi * k / 3.0) ** 2
    cb2 = ef + 2.4 + 0.4 * np.cos(np.pi * k) ** 2
    labels = {0: "\\Gamma", 40: "X", 80: "M", 120: "\\Gamma"}
    kpoints = [SimpleNamespace(label=labels.get(i), frac_coords=[float(k[i]), 0.0, 0.0]) for i in range(len(k))]
    bs = SimpleNamespace(
        distance=k,
        bands={"1": np.vstack([vb2, vb1, cb1, cb2])},
        efermi=ef,
        kpoints=kpoints,
    )
    e_grid = np.linspace(ef - 3.0, ef + 4.0, 121)
    el_a = np.where(e_grid < ef, np.exp(-0.5 * ((e_grid - (ef - 1.2)) / 0.6) ** 2), 0.0)
    el_b = np.where(e_grid > ef + 1.4, np.exp(-0.5 * ((e_grid - (ef + 2.5)) / 0.6) ** 2), 0.0)
    dos = SimpleNamespace(
        energies=e_grid,
        efermi=ef,
        densities={"1": el_a + el_b},
        get_element_dos=lambda: {
            _FakeElement("I"): SimpleNamespace(densities={"1": el_a}),
            _FakeElement("Pb"): SimpleNamespace(densities={"1": el_b}),
        },
    )
    return bs, dos


def _fake_phonon_pmg_and_dos() -> tuple[Any, Any]:
    """Synthetic pymatgen PhononBandStructureSymmLine + PhononDos (6 branches, THz)."""
    q = np.linspace(0.0, 3.0, 121)
    ac1 = 3.0 * np.abs(np.sin(0.5 * np.pi * q))
    ac2 = 3.6 * np.abs(np.sin(0.5 * np.pi * q))
    ac3 = 5.0 * np.abs(np.sin(0.5 * np.pi * q))
    op1 = 8.4 - 0.6 * np.sin(0.5 * np.pi * q) ** 2
    op2 = 9.2 - 0.4 * np.sin(0.5 * np.pi * q) ** 2
    op3 = 10.5 - 0.8 * np.sin(0.5 * np.pi * q) ** 2
    bands = np.vstack([ac1, ac2, ac3, op1, op2, op3])
    labels = {0: "\\Gamma", 40: "X", 80: "M", 120: "\\Gamma"}
    qpoints = [SimpleNamespace(label=labels.get(i), frac_coords=[float(q[i]), 0.0, 0.0]) for i in range(len(q))]
    bs = SimpleNamespace(distance=q, bands=bands, qpoints=qpoints)
    f = np.linspace(0.0, 11.5, 100)
    dens = np.exp(-0.5 * ((f[:, None] - bands.ravel()[None, :]) / 0.25) ** 2).sum(axis=1)
    dos = SimpleNamespace(frequencies=f, densities=dens / dens.max())
    return bs, dos


def _fake_phonopy_dicts() -> tuple[dict[str, Any], dict[str, Any]]:
    """Synthetic phonopy.get_band_structure_dict() and get_total_dos_dict()."""
    d1 = np.linspace(0.0, 1.0, 41)
    d2 = np.linspace(1.0, 2.0, 41)
    f1 = np.column_stack([3.0 * d1, 4.0 * d1, 8.5 - 0.5 * d1])
    f2 = np.column_stack([3.0 - 0.5 * (d2 - 1), 4.0 - 0.3 * (d2 - 1), 8.0 + 0.4 * (d2 - 1)])
    band_dict = {
        "qpoints": [np.zeros((41, 3)), np.zeros((41, 3))],
        "distances": [d1, d2],
        "frequencies": [f1, f2],
        "labels": [["Gamma", "X"], ["X", "M"]],
    }
    f_grid = np.linspace(0.0, 10.0, 81)
    dos_dict = {
        "frequency_points": f_grid,
        "total_dos": np.exp(-0.5 * ((f_grid - 3.5) / 1.0) ** 2) + np.exp(-0.5 * ((f_grid - 8.2) / 0.6) ** 2),
    }
    return band_dict, dos_dict


def _fake_pourbaix() -> Any:
    """Synthetic simplified Fe–H2O PourbaixDiagram with stable domains."""
    domains = {
        _FakePourbaixEntry("Fe[3+]"): np.array([[0.0, 0.77], [2.0, 1.6], [0.0, 1.6], [2.0, 0.77]]),
        _FakePourbaixEntry("Fe[2+]"): np.array([[0.0, -0.62], [8.0, -0.62], [7.0, -0.2], [2.0, 0.77], [0.0, 0.77]]),
        _FakePourbaixEntry("Fe2O3(s)"): np.array([[2.0, 0.77], [7.0, -0.2], [14.0, -0.6], [14.0, 1.6], [2.0, 1.6]]),
        _FakePourbaixEntry("Fe(s)"): np.array([[0.0, -1.2], [14.0, -1.2], [14.0, -0.6], [8.0, -0.62], [0.0, -0.62]]),
    }
    return SimpleNamespace(
        stable_entries=list(domains.keys()),
        _stable_domain_vertices=domains,
        _limits=[[0.0, 14.0], [-1.2, 1.6]],
        conc_dict={"Fe": 1e-6},
    )


def _assert_roundtrip_and_nature_ship(panel: Any, takeaway: str) -> None:
    """Verify C7 JSON spec round-trip via mint.load AND Nature single-column ship=True."""
    exp = mint.explain(takeaway, panel)
    spec = exp.to_spec()
    # Must be pure JSON round-trippable
    dumped = json.dumps(spec)
    reloaded = mint.load(json.loads(dumped))
    assert reloaded.to_spec()["panels"] == spec["panels"]

    # Render at Nature single-column width (89 mm) and assert ship=True
    rendered = mm.render(takeaway, panel, journal="nature", columns="single")
    audit = mm.check_matter(rendered)
    blocking = [i for i in audit["issues"] if i.get("blocks_ship")]
    assert audit["ship"] is True, f"Expected ship=True at Nature single column; blocking issues: {blocking}"


# --------------------------------------------------------------------------- #
# 1. Ecosystem adapters in mintmatter.io.adapters
# --------------------------------------------------------------------------- #


def test_from_pymatgen_and_ase_preserved() -> None:
    s = from_pymatgen(_fake_pmg_structure())
    assert isinstance(s, Structure) and s.periodic and s.formula == "CsPbI3"
    assert s.spacegroup is not None and s.spacegroup.number == 221

    m = from_pymatgen(_fake_pmg_molecule())
    assert isinstance(m, Structure) and not m.periodic and m.formula == "H2O"

    a = from_ase(_fake_ase_atoms(periodic=True))
    assert a.periodic and a.formula == "NaCl"
    am = from_ase(_fake_ase_atoms(periodic=False))
    assert not am.periodic and am.formula == "H2O"


def test_from_pymatgen_xrd_explicit_and_bragg_derived_wavelength() -> None:
    pat = from_pymatgen_xrd(_fake_xrd_pattern(with_wavelength=True))
    assert isinstance(pat, Pattern)
    assert pat.x_kind == "two_theta"
    assert pat.wavelength == pytest.approx(1.54056, abs=1e-4)
    assert len(pat.source["peaks"]) == 8
    assert pat.source["peaks"][0][1] == "(100)"

    # Without explicit wavelength, Bragg law recovers exact wavelength from d_hkls.
    pat_bragg = from_pymatgen_xrd(_fake_xrd_pattern(with_wavelength=False, with_d_hkls=True))
    assert pat_bragg.wavelength == pytest.approx(1.54056, abs=1e-3)
    assert pat_bragg.source["wavelength_source"] == "bragg_from_d_hkls"

    # Without wavelength or d_hkls, never guess wavelength!
    pat_none = from_pymatgen_xrd(_fake_xrd_pattern(with_wavelength=False, with_d_hkls=False))
    assert pat_none.wavelength is None


def test_from_pymatgen_phase_diagram_binary_and_ternary() -> None:
    bin_kw = from_pymatgen_phase_diagram(_fake_binary_pd())
    assert bin_kw["kind"] == "convex_hull"
    assert bin_kw["endmembers"] == ("Si", "Li")
    assert bin_kw["x"][0] == pytest.approx(0.0)
    assert bin_kw["x"][-1] == pytest.approx(1.0)
    assert min(bin_kw["formation_energy"]) < -0.3

    tern_kw = from_pymatgen_phase_diagram(_fake_ternary_entries())
    assert tern_kw["kind"] == "ternary"
    assert set(tern_kw["corners"]) == {"Li", "P", "S"}
    by_name = {p[3]: p[4] for p in tern_kw["points"]}
    assert by_name["Li3PS4"] is True
    assert by_name["Li7P3S11"] is False
    assert len(tern_kw["tie_lines"]) >= 5


def test_from_pymatgen_bands_dos() -> None:
    bs, dos = _fake_band_structure_and_dos()
    kw = from_pymatgen_bands_dos(bs, dos=dos)
    assert kw["fermi"] == pytest.approx(2.5)
    assert kw["k_ticks"][0] == (0.0, "Γ")
    assert set(kw["pdos"]) == {"I", "Pb"}
    panel = mm.band_dos(**kw)
    _assert_roundtrip_and_nature_ship(panel, "Synthetic bands show a direct gap at Γ")


def test_from_pymatgen_phonon_pymatgen_and_phonopy() -> None:
    bs, dos = _fake_phonon_pmg_and_dos()
    kw_pmg = from_pymatgen_phonon(bs, dos=dos)
    assert kw_pmg["q_ticks"][0] == (0.0, "Γ")
    assert len(kw_pmg["frequencies"]) == 6
    panel_pmg = mm.phonon(**kw_pmg)
    _assert_roundtrip_and_nature_ship(panel_pmg, "Synthetic phonon dispersion has an acoustic-optical gap")

    band_dict, dos_dict = _fake_phonopy_dicts()
    kw_ph = from_pymatgen_phonon(band_dict, dos=dos_dict)
    assert kw_ph["q_ticks"] == [(0.0, "Γ"), (1.0, "X"), (2.0, "M")]
    assert len(kw_ph["frequencies"]) == 3
    panel_ph = mm.phonon(**kw_ph)
    _assert_roundtrip_and_nature_ship(panel_ph, "Synthetic phonopy dispersion along Γ–X–M")


def test_from_pymatgen_pourbaix() -> None:
    kw = from_pymatgen_pourbaix(_fake_pourbaix())
    assert set(kw["regions"]) == {"Fe^{3+}", "Fe^{2+}", "Fe2O3", "Fe"}
    assert kw["activity"] == pytest.approx(1e-6)
    panel = mm.pourbaix(**kw)
    _assert_roundtrip_and_nature_ship(panel, "Fe2O3 is the stable phase at neutral pH")


def test_from_pymatviz_elements_normalizes_symbols_z_and_series() -> None:
    # Atomic numbers, mixed case, Element objects, and NaN/None skipped
    el_obj = _FakeElement("Os")
    raw = {26: 170, "li": 11, "C": 442.0, el_obj: 462, "Ne": float("nan"), "Ar": None, "118": 5}
    cleaned = from_pymatviz_elements(raw)
    assert cleaned == {"Fe": 170.0, "Li": 11.0, "C": 442.0, "Os": 462.0, "Og": 5.0}

    # Duck-typed pandas.Series from pymatviz.count_elements()
    class FakeSeries:
        def items(self) -> list[tuple[str, int]]:
            return [("O", 120), ("Li", 64), ("Co", 32)]

    assert from_pymatviz_elements(FakeSeries()) == {"O": 120.0, "Li": 64.0, "Co": 32.0}


# --------------------------------------------------------------------------- #
# 2. from_pymatviz: MatterViz widgets
# --------------------------------------------------------------------------- #


def test_from_pymatviz_structure_and_trajectory_widgets() -> None:
    class StructureWidget:
        def __init__(self, structure: Any) -> None:
            self.structure = structure

    p_crys = mm.from_pymatviz(StructureWidget(_fake_pmg_structure()))
    assert p_crys.kind == "matter.crystal"
    _assert_roundtrip_and_nature_ship(p_crys, "Cubic perovskite CsPbI3 structure")

    p_mol = mm.from_pymatviz(StructureWidget(_fake_pmg_molecule()))
    assert p_mol.kind == "matter.molecule3d"
    _assert_roundtrip_and_nature_ship(p_mol, "Water molecule structure")

    # TrajectoryWidget selecting step 1 by default and step 0 via frame= override
    class TrajectoryWidget:
        def __init__(self) -> None:
            self.trajectory = [_fake_pmg_molecule(), _fake_pmg_structure()]
            self.current_step_idx = 1

    p_t1 = mm.from_pymatviz(TrajectoryWidget())
    assert p_t1.kind == "matter.crystal"
    p_t0 = mm.from_pymatviz(TrajectoryWidget(), frame=0)
    assert p_t0.kind == "matter.molecule3d"


def test_from_pymatviz_convex_hull_and_ternary_widgets() -> None:
    class ConvexHullWidget:
        def __init__(self, entries: Any) -> None:
            self.entries = entries

    bin_entries = [
        {"composition": "Si", "e_form_per_atom": 0.0, "name": "Si"},
        {"composition": "LiSi", "e_form_per_atom": -0.21, "name": "LiSi"},
        {"composition": "Li15Si4", "e_form_per_atom": -0.38, "name": "Li15Si4"},
        {"composition": "Li13Si8", "e_form_per_atom": -0.19, "name": "Li13Si8"},
        {"composition": "Li", "e_form_per_atom": 0.0, "name": "Li"},
    ]
    p_bin = mm.from_pymatviz(ConvexHullWidget(bin_entries))
    assert p_bin.kind == "matter.convex_hull"
    _assert_roundtrip_and_nature_ship(p_bin, "Li15Si4 is the deepest phase on the Li–Si hull")

    p_tern = mm.from_pymatviz(ConvexHullWidget(_fake_ternary_entries()))
    assert p_tern.kind == "matter.ternary"
    _assert_roundtrip_and_nature_ship(p_tern, "Li3PS4 is stable in the Li–P–S ternary system")


def test_from_pymatviz_xrd_bands_phonon_dos_and_ptable_widgets() -> None:
    class XrdWidget:
        def __init__(self, patterns: Any) -> None:
            self.patterns = patterns

    p_xrd = mm.from_pymatviz(XrdWidget({"CsPbI3": _fake_xrd_pattern()}))
    assert p_xrd.kind == "matter.xrd"
    _assert_roundtrip_and_nature_ship(p_xrd, "Powder XRD pattern of cubic CsPbI3")

    class BandsAndDosWidget:
        def __init__(self, band_structs: Any, dos: Any) -> None:
            self.band_structs = band_structs
            self.dos = dos

    bs, dos = _fake_band_structure_and_dos()
    p_bd = mm.from_pymatviz(BandsAndDosWidget({"PBE": bs}, dos))
    assert p_bd.kind == "matter.band_dos"
    _assert_roundtrip_and_nature_ship(p_bd, "Electronic band structure and projected DOS")

    ph_bs, ph_dos = _fake_phonon_pmg_and_dos()
    p_ph = mm.from_pymatviz(BandsAndDosWidget({"DFT": ph_bs}, ph_dos))
    assert p_ph.kind == "matter.phonon"
    _assert_roundtrip_and_nature_ship(p_ph, "Phonon dispersion and DOS from MatterViz")

    class DosWidget:
        def __init__(self, dos_obj: Any) -> None:
            self.dos = dos_obj

    p_dos = mm.from_pymatviz(DosWidget(dos))
    assert p_dos.kind == "matter.spectrum"
    _assert_roundtrip_and_nature_ship(p_dos, "Electronic density of states")

    class PeriodicTableWidget:
        def __init__(self) -> None:
            self.heatmap_values = {"Li": 11, "C": 442, "Si": 100, "Fe": 170, "Os": 462}
            self.color_scale_title = "Bulk modulus"

    p_pt = mm.from_pymatviz(PeriodicTableWidget())
    assert p_pt.kind == "matter.periodic_table"
    _assert_roundtrip_and_nature_ship(p_pt, "Osmium is the stiffest mapped element")


# --------------------------------------------------------------------------- #
# 3. from_pymatviz: Direct domain objects & Plotly figures
# --------------------------------------------------------------------------- #


def test_from_pymatviz_direct_domain_objects() -> None:
    assert mm.from_pymatviz(_fake_pmg_structure()).kind == "matter.crystal"
    assert mm.from_pymatviz(_fake_pmg_molecule()).kind == "matter.molecule3d"
    assert mm.from_pymatviz(_fake_ase_atoms(periodic=True)).kind == "matter.crystal"
    assert mm.from_pymatviz(_fake_ase_atoms(periodic=False)).kind == "matter.molecule3d"
    assert mm.from_pymatviz(_fake_binary_pd()).kind == "matter.convex_hull"
    assert mm.from_pymatviz(_fake_xrd_pattern()).kind == "matter.xrd"
    bs, dos = _fake_band_structure_and_dos()
    assert mm.from_pymatviz(bs, dos=dos).kind == "matter.band_dos"
    ph_bs, ph_dos = _fake_phonon_pmg_and_dos()
    assert mm.from_pymatviz(ph_bs, dos=ph_dos).kind == "matter.phonon"
    assert mm.from_pymatviz(_fake_pourbaix()).kind == "matter.pourbaix"


def test_from_pymatviz_plotly_figures() -> None:
    class FakePlotlyFigure:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._payload = payload

        def to_plotly_json(self) -> dict[str, Any]:
            return self._payload

    # Parity Plotly figure
    rng = np.random.default_rng(7)
    yt = np.linspace(-2.0, 2.0, 80)
    yp = yt + rng.normal(0.0, 0.03, 80)
    fig_parity = FakePlotlyFigure(
        {
            "data": [
                {"type": "scatter", "mode": "markers", "x": yt.tolist(), "y": yp.tolist()},
                {"type": "scatter", "mode": "lines", "x": [-2.0, 2.0], "y": [-2.0, 2.0]},
            ],
            "layout": {
                "title": {"text": "MLIP parity"},
                "xaxis": {"title": {"text": "DFT force (eV/Å)"}},
                "yaxis": {"title": {"text": "MLIP force (eV/Å)"}},
            },
        }
    )
    p_par = mm.from_pymatviz(fig_parity)
    assert p_par.kind == "matter.parity"
    _assert_roundtrip_and_nature_ship(p_par, "MLIP forces track DFT reference")

    # XRD Plotly figure (bar sticks)
    fig_xrd = {
        "data": [
            {
                "type": "bar",
                "name": "CsPbI3",
                "x": [14.08, 19.96, 24.52, 28.38, 34.96],
                "y": [96.0, 49.0, 26.0, 84.0, 44.0],
                "text": ["(100)", "(110)", "(111)", "(200)", "(211)"],
            }
        ],
        "layout": {
            "xaxis": {"title": {"text": "2θ (°), Cu Kα (λ = 1.5406 Å)"}},
            "yaxis": {"title": {"text": "Intensity (%)"}},
        },
    }
    p_xrd = mm.from_pymatviz(fig_xrd)
    assert p_xrd.kind == "matter.xrd"
    _assert_roundtrip_and_nature_ship(p_xrd, "CsPbI3 powder XRD from Plotly bar trace")

    # Convex hull Plotly figure
    fig_hull = {
        "data": [
            {
                "type": "scatter",
                "mode": "lines+markers",
                "x": [0.0, 0.5, 0.789, 1.0],
                "y": [0.0, -0.21, -0.38, 0.0],
                "text": ["Si", "LiSi", "Li15Si4", "Li"],
            },
            {
                "type": "scatter",
                "mode": "markers",
                "x": [0.619],
                "y": [-0.19],
                "text": ["Li13Si8"],
            },
        ],
        "layout": {
            "xaxis": {"title": {"text": "Composition fraction x_Li"}},
            "yaxis": {"title": {"text": "Formation energy (eV/atom)"}},
        },
    }
    p_hull = mm.from_pymatviz(fig_hull)
    assert p_hull.kind == "matter.convex_hull"
    _assert_roundtrip_and_nature_ship(p_hull, "Li–Si hull converted from Plotly")

    # Periodic table heatmap Plotly figure
    fig_pt = {
        "data": [
            {
                "type": "heatmap",
                "z": [[10.0, 462.0], [170.0, 442.0]],
                "text": [["<b>Li</b><br>10", "<b>Os</b><br>462"], ["Fe<br>170", "C<br>442"]],
                "colorbar": {"title": {"text": "Bulk modulus"}},
            }
        ],
        "layout": {"title": {"text": "Stiffness by element"}},
    }
    p_pt = mm.from_pymatviz(fig_pt)
    assert p_pt.kind == "matter.periodic_table"
    _assert_roundtrip_and_nature_ship(p_pt, "Elemental stiffness heatmap from Plotly")


# --------------------------------------------------------------------------- #
# 4. to_pymatviz_payload & to_pymatviz (round-trip + optional dependency gate)
# --------------------------------------------------------------------------- #


def test_to_pymatviz_payload_datasets_panels_and_explanations() -> None:
    # Datasets
    s = from_pymatgen(_fake_pmg_structure())
    pay_s = mm.to_pymatviz_payload(s)
    assert pay_s["widget"] == "StructureWidget"
    assert len(pay_s["kwargs"]["structure"]["sites"]) == 5
    assert "lattice" in pay_s["kwargs"]["structure"]
    # Round-trip StructureWidget payload back into mintmatter
    p_back = mm.from_pymatviz(SimpleNamespace(**pay_s["kwargs"]))
    assert p_back.kind == "matter.crystal"

    pat = from_pymatgen_xrd(_fake_xrd_pattern())
    pay_pat = mm.to_pymatviz_payload(pat)
    assert pay_pat["widget"] == "XrdWidget"
    assert "patterns" in pay_pat["kwargs"]

    # Panels
    p_crys = mm.crystal(s)
    assert mm.to_pymatviz_payload(p_crys)["widget"] == "StructureWidget"
    p_mol = mm.molecule3d(from_pymatgen(_fake_pmg_molecule()))
    pay_mol = mm.to_pymatviz_payload(p_mol)
    assert pay_mol["widget"] == "StructureWidget"
    assert "lattice" not in pay_mol["kwargs"]["structure"]

    p_xrd = mm.xrd(**mm.xrd.example())
    assert mm.to_pymatviz_payload(p_xrd)["widget"] == "XrdWidget"

    p_hull = mm.convex_hull(**mm.convex_hull.example())
    pay_hull = mm.to_pymatviz_payload(p_hull)
    assert pay_hull["widget"] == "ConvexHullWidget"
    assert len(pay_hull["kwargs"]["entries"]) == len(mm.convex_hull.example()["x"])

    p_bd = mm.band_dos(**mm.band_dos.example())
    assert mm.to_pymatviz_payload(p_bd)["widget"] == "BandsAndDosWidget"

    p_ph = mm.phonon(**mm.phonon.example())
    pay_ph = mm.to_pymatviz_payload(p_ph)
    assert pay_ph["widget"] == "BandsAndDosWidget"
    assert pay_ph["kwargs"]["units"] == "THz"

    p_pt = mm.periodic_table(**mm.periodic_table.example())
    pay_pt = mm.to_pymatviz_payload(p_pt, color_scale="plasma")
    assert pay_pt["widget"] == "PeriodicTableWidget"
    assert pay_pt["kwargs"]["color_scale"] == "plasma"
    assert "Os" in pay_pt["kwargs"]["heatmap_values"]

    # Every payload must be JSON-serializable
    json.dumps([pay_s, pay_pat, pay_mol, pay_hull, pay_ph, pay_pt])

    # Single-panel Explanation returns one payload dict; multi-panel returns dict per panel
    exp_one = mint.explain("Single panel", p_pt)
    assert mm.to_pymatviz_payload(exp_one)["widget"] == "PeriodicTableWidget"

    exp_two = mint.explain("Two panels", p_crys, p_hull)
    pay_two = mm.to_pymatviz_payload(exp_two)
    assert set(pay_two) == {"a", "b"}
    assert pay_two["a"]["widget"] == "StructureWidget"
    assert pay_two["b"]["widget"] == "ConvexHullWidget"


def test_to_pymatviz_install_hint_and_mock_instantiation(monkeypatch: pytest.MonkeyPatch) -> None:
    p_pt = mm.periodic_table({"Fe": 170, "Os": 462})

    # When pymatviz is not installed, raise ExplainError with actionable fix_hint
    monkeypatch.setitem(sys.modules, "pymatviz", None)
    monkeypatch.setitem(sys.modules, "pymatviz.widgets", None)
    with pytest.raises(ExplainError) as exc_info:
        mm.to_pymatviz(p_pt)
    assert "mintmatter[pymatviz]" in exc_info.value.fix_hint
    assert "to_pymatviz_payload" in exc_info.value.fix_hint

    # When pymatviz.widgets IS available, instantiate the widget class cleanly
    fake_pmv = types.ModuleType("pymatviz")
    fake_widgets = types.ModuleType("pymatviz.widgets")

    class MockPeriodicTableWidget:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    fake_widgets.PeriodicTableWidget = MockPeriodicTableWidget  # type: ignore[attr-defined]
    fake_pmv.widgets = fake_widgets  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pymatviz", fake_pmv)
    monkeypatch.setitem(sys.modules, "pymatviz.widgets", fake_widgets)

    widget = mm.to_pymatviz(p_pt)
    assert isinstance(widget, MockPeriodicTableWidget)
    assert widget.kwargs["heatmap_values"] == {"Fe": 170.0, "Os": 462.0}


# --------------------------------------------------------------------------- #
# 5. Error handling & zero-hard-dependency hygiene
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("fn", "bad_input"),
    [
        (from_pymatgen_xrd, object()),
        (from_pymatgen_xrd, {"x": [10.0, 20.0], "y": [1.0]}),
        (from_pymatgen_phase_diagram, object()),
        (from_pymatgen_phase_diagram, [{"composition": "Li", "e_form_per_atom": 0.0}]),
        (from_pymatgen_phase_diagram, [{"composition": "LiFeMnO4", "e_form_per_atom": -1.0}, {"composition": "Li", "e_form_per_atom": 0.0}]),
        (from_pymatgen_bands_dos, object()),
        (from_pymatgen_phonon, object()),
        (from_pymatgen_pourbaix, object()),
        (from_pymatviz_elements, {}),
        (from_pymatviz_elements, {"NotAnElement": 1.0}),
        (from_pymatviz_elements, {999: 1.0}),
        (from_pymatviz_elements, {"Fe": "not-a-number"}),
        (mm.from_pymatviz, None),
        (mm.from_pymatviz, object()),
        (mm.from_pymatviz, {"data": [{"type": "pie", "values": [1, 2, 3]}], "layout": {}}),
        (mm.to_pymatviz_payload, object()),
    ],
)
def test_bad_inputs_raise_explain_error_with_fix_hint(fn: Any, bad_input: Any) -> None:
    with pytest.raises(ExplainError) as exc_info:
        fn(bad_input)
    assert exc_info.value.fix_hint and len(exc_info.value.fix_hint.strip()) > 5


def test_zero_optional_imports_loaded() -> None:
    for mod in ("pymatgen", "ase", "phonopy", "pymatviz", "plotly"):
        assert mod not in sys.modules, f"Optional dependency {mod!r} should not be imported"


# --------------------------------------------------------------------------- #
# 6. Turn 2: ChemPotDiagramWidget, BrillouinZoneWidget, split/hist ptable,
#    3D camera handoff, and spacegroup_bar
# --------------------------------------------------------------------------- #


def test_chem_pot_widget_domains_entries_and_roundtrip() -> None:
    # (a) Direct .domains widget
    class ChemPotDiagramWidget:
        def __init__(self, **kw: Any) -> None:
            for k, v in kw.items():
                setattr(self, k, v)

    ex = mm.chem_pot.example()
    w_dom = ChemPotDiagramWidget(
        domains=ex["domains"],
        elements=["Li", "O"],
        limits=ex["limits"],
        highlight="LiCoO2",
    )
    p_cp = mm.from_pymatviz(w_dom)
    assert p_cp.kind == "matter.chem_pot"
    _assert_roundtrip_and_nature_ship(p_cp, "LiCoO2 has a stable chemical potential window")

    # Bidirectional payload round-trip
    payload = mm.to_pymatviz_payload(p_cp)
    assert payload["widget"] == "ChemPotDiagramWidget"
    assert set(payload["kwargs"]["domains"]) == set(ex["domains"])
    assert payload["kwargs"]["elements"] == ["Li", "O"]
    json.dumps(payload)
    p_back = mm.from_pymatviz(ChemPotDiagramWidget(**payload["kwargs"]))
    assert p_back.kind == "matter.chem_pot"

    # (b) Raw .entries + element axes (pure-NumPy grand-potential half-space clipping)
    entries = [
        {"composition": "Co", "e_form_per_atom": 0.0, "name": "Co"},
        {"composition": "Li", "e_form_per_atom": 0.0, "name": "Li"},
        {"composition": "O", "e_form_per_atom": 0.0, "name": "O"},
        {"composition": "CoO", "e_form_per_atom": -1.25, "name": "CoO"},
        {"composition": "Li2O", "e_form_per_atom": -2.05, "name": "Li2O"},
        {"composition": "LiCoO2", "e_form_per_atom": -1.95, "name": "LiCoO2"},
    ]
    w_ent = ChemPotDiagramWidget(entries=entries, elements=["Li", "O"], limits=[[-4.5, 0.0], [-4.0, 0.0]])
    p_ent = mm.from_pymatviz(w_ent)
    assert p_ent.kind == "matter.chem_pot"
    assert "LiCoO2" in mm.data(p_ent)["domains"]
    _assert_roundtrip_and_nature_ship(p_ent, "Li–Co–O chemical potential domains computed from entries")

    with pytest.raises(ExplainError) as err:
        from_pymatgen_chem_pot(object())
    assert err.value.fix_hint


def test_brillouin_zone_widget_and_roundtrip() -> None:
    class BrillouinZoneWidget:
        def __init__(self, **kw: Any) -> None:
            for k, v in kw.items():
                setattr(self, k, v)

    # FCC Si primitive cell + HighSymmKpath-style k_path dict
    a = 5.431
    fcc = [[0.0, a / 2, a / 2], [a / 2, 0.0, a / 2], [a / 2, a / 2, 0.0]]
    kpath_pmg = {
        "kpoints": {
            "\\Gamma": [0.0, 0.0, 0.0],
            "X": [0.5, 0.0, 0.5],
            "W": [0.5, 0.25, 0.75],
            "L": [0.5, 0.5, 0.5],
        },
        "path": [["\\Gamma", "X", "W"], ["L", "\\Gamma"]],
    }
    w_bz = BrillouinZoneWidget(cell=fcc, k_path=kpath_pmg)
    p_bz = mm.from_pymatviz(w_bz)
    assert p_bz.kind == "matter.brillouin_zone"
    assert mm.data(p_bz)["segments"] == [[0, 1, 2], [3, 4]]
    _assert_roundtrip_and_nature_ship(p_bz, "First Brillouin zone of FCC silicon")

    # Also accepts .structure (pymatgen Structure)
    w_bz_struct = BrillouinZoneWidget(structure=_fake_pmg_structure())
    p_bz_s = mm.from_pymatviz(w_bz_struct)
    assert p_bz_s.kind == "matter.brillouin_zone"

    # Bidirectional payload round-trip
    payload = mm.to_pymatviz_payload(p_bz)
    assert payload["widget"] == "BrillouinZoneWidget"
    assert "cell" in payload["kwargs"] and "k_path" in payload["kwargs"]
    assert "camera_position" in payload["kwargs"]
    json.dumps(payload)
    p_back = mm.from_pymatviz(BrillouinZoneWidget(**payload["kwargs"]))
    assert p_back.kind == "matter.brillouin_zone"
    assert len(mm.data(p_back)["bz_faces"]) == 14


def test_periodic_table_widget_split_and_histogram_modes() -> None:
    class PeriodicTableWidget:
        def __init__(self, **kw: Any) -> None:
            for k, v in kw.items():
                setattr(self, k, v)

    # 2-way split tiles
    w_split2 = PeriodicTableWidget(
        heatmap_values={"Li": [11.0, 12.0], "C": [442.0, 430.0], "Fe": [170.0, 165.0], "Os": [462.0, 455.0]},
        split_labels=["DFT", "MLIP"],
        color_scale_title="Bulk modulus",
    )
    p_s2 = mm.from_pymatviz(w_split2)
    assert p_s2.kind == "matter.periodic_table"
    assert mm.data(p_s2)["split_mode"] == 2
    assert mm.data(p_s2)["split_labels"] == ["DFT", "MLIP"]
    _assert_roundtrip_and_nature_ship(p_s2, "DFT and MLIP bulk moduli agree across elements")

    pay_s2 = mm.to_pymatviz_payload(p_s2)
    assert pay_s2["widget"] == "PeriodicTableWidget"
    assert pay_s2["kwargs"]["split_labels"] == ["DFT", "MLIP"]
    assert pay_s2["kwargs"]["heatmap_values"]["Os"] == [462.0, 455.0]
    json.dumps(pay_s2)
    assert mm.data(mm.from_pymatviz(PeriodicTableWidget(**pay_s2["kwargs"])))["split_mode"] == 2

    # Multi-series dict-of-dicts (4-way split)
    w_split4 = PeriodicTableWidget(
        heatmap_values={
            "MACE": {"Fe": 0.02, "Co": 0.03, "Ni": 0.025},
            "CHGNet": {"Fe": 0.04, "Co": 0.05, "Ni": 0.045},
            "M3GNet": {"Fe": 0.06, "Co": 0.07, "Ni": 0.055},
            "SevenNet": {"Fe": 0.025, "Co": 0.032, "Ni": 0.028},
        },
        color_scale_title="Force MAE",
    )
    p_s4 = mm.from_pymatviz(w_split4)
    assert mm.data(p_s4)["split_mode"] == 4
    assert mm.data(p_s4)["split_labels"] == ["MACE", "CHGNet", "M3GNet", "SevenNet"]

    # Histogram-in-tile mode (ptable_hists: length >= 5 arrays per element)
    rng = np.random.default_rng(13)
    hist_vals = {
        "Li": rng.normal(-0.5, 0.2, 24).round(3).tolist(),
        "Fe": rng.normal(-1.2, 0.35, 30).round(3).tolist(),
        "Co": rng.normal(-1.0, 0.25, 25).round(3).tolist(),
        "Ni": rng.normal(-0.8, 0.30, 28).round(3).tolist(),
        "O": rng.normal(-2.1, 0.40, 32).round(3).tolist(),
    }
    w_hist = PeriodicTableWidget(
        heatmap_values=hist_vals,
        color_scale_title="Formation energy",
        bins=8,
    )
    p_hist = mm.from_pymatviz(w_hist)
    assert p_hist.kind == "matter.periodic_table"
    assert mm.data(p_hist)["tile_mode"] == "hist"
    _assert_roundtrip_and_nature_ship(p_hist, "Elemental formation-energy distributions across the periodic table")

    pay_hist = mm.to_pymatviz_payload(p_hist)
    assert pay_hist["widget"] == "PeriodicTableWidget"
    assert pay_hist["kwargs"]["tile_mode"] == "hist"
    assert pay_hist["kwargs"]["bins"] == 8
    assert len(pay_hist["kwargs"]["heatmap_values"]["Fe"]) == 30
    json.dumps(pay_hist)
    p_hist_back = mm.from_pymatviz(PeriodicTableWidget(**pay_hist["kwargs"]))
    assert mm.data(p_hist_back)["tile_mode"] == "hist"


def test_structure_widget_3d_camera_handoff_and_roundtrip() -> None:
    class StructureWidget:
        def __init__(self, **kw: Any) -> None:
            for k, v in kw.items():
                setattr(self, k, v)

    struct = _fake_pmg_structure()

    # 1. Explicit camera_position 3-vector -> exact (azim, elev) preserved across round-trip
    w_cam = StructureWidget(structure=struct, camera_position=[8.0, 6.0, 10.0])
    p_cam = mm.from_pymatviz(w_cam)
    assert p_cam.kind == "matter.crystal"
    view_cam = mm.data(p_cam)["view"]
    assert view_cam["method"] == "given"
    assert view_cam["azim"] == pytest.approx(53.13, abs=0.05)
    assert view_cam["elev"] == pytest.approx(45.0, abs=0.05)
    _assert_roundtrip_and_nature_ship(p_cam, "CsPbI3 viewed from StructureWidget camera")

    pay_cam = mm.to_pymatviz_payload(p_cam)
    assert "camera_position" in pay_cam["kwargs"]
    cam_vec = np.asarray(pay_cam["kwargs"]["camera_position"], dtype=float)
    orig_dir = np.array([8.0, 6.0, 10.0]) / np.linalg.norm([8.0, 6.0, 10.0])
    assert np.allclose(cam_vec / np.linalg.norm(cam_vec), orig_dir, atol=1e-3)
    # Round-trip payload back to crystal keeps the same angles
    p_cam_back = mm.from_pymatviz(StructureWidget(**pay_cam["kwargs"]))
    assert mm.data(p_cam_back)["view"]["azim"] == pytest.approx(view_cam["azim"], abs=0.05)
    assert mm.data(p_cam_back)["view"]["elev"] == pytest.approx(view_cam["elev"], abs=0.05)

    # 2. Explicit zone_axis 3-vector -> crystal zone_axis
    w_zone = StructureWidget(structure=struct, zone_axis=[1, 1, 0])
    p_zone = mm.from_pymatviz(w_zone)
    assert mm.data(p_zone)["view"]["zone_axis"] == [1, 1, 0]
    pay_zone = mm.to_pymatviz_payload(p_zone)
    assert pay_zone["kwargs"]["zone_axis"] == [1, 1, 0]

    # 3. Explicit rotation dict and (elev, azim) tuple
    w_rot = StructureWidget(structure=struct, rotation={"elev": 25.0, "azim": 42.0})
    p_rot = mm.from_pymatviz(w_rot)
    assert mm.data(p_rot)["view"]["elev"] == pytest.approx(25.0)
    assert mm.data(p_rot)["view"]["azim"] == pytest.approx(42.0)

    w_rot_tup = StructureWidget(structure=struct, rotation=(30.0, 60.0))
    p_rot_tup = mm.from_pymatviz(w_rot_tup)
    assert mm.data(p_rot_tup)["view"]["elev"] == pytest.approx(30.0)
    assert mm.data(p_rot_tup)["view"]["azim"] == pytest.approx(60.0)


def test_spacegroup_bar_from_plotly_sequence_and_structures() -> None:
    # 1. Sequence of spacegroup numbers -> matter.spacegroup_bar
    spg_seq = [225, 225, 225, 221, 166, 166, 62, 62, 14, 2]
    p_seq = mm.from_pymatviz(spg_seq)
    assert p_seq.kind == "matter.spacegroup_bar"
    _assert_roundtrip_and_nature_ship(p_seq, "Cubic space groups dominate the sample")

    # 2. List of structures (pymatgen + mintmatter Structure) -> matter.spacegroup_bar
    s_cubic = _fake_pmg_structure()  # spg 221
    s_mm = from_pymatgen(s_cubic)
    p_structs = mm.from_pymatviz([s_cubic, s_mm, {"spacegroup_number": 62}, {"spacegroup": {"number": 14}}])
    assert p_structs.kind == "matter.spacegroup_bar"
    assert from_pymatviz_spacegroups([s_cubic, s_mm]) == [221, 221]

    # 3. pymatviz Plotly spacegroup_bar figure -> matter.spacegroup_bar
    fig_spg = {
        "data": [
            {"type": "bar", "name": "Monoclinic", "x": [12, 14], "y": [18, 42]},
            {"type": "bar", "name": "Orthorhombic", "x": [62], "y": [55]},
            {"type": "bar", "name": "Cubic", "x": [221, 225], "y": [30, 80]},
        ],
        "layout": {
            "title": {"text": "Space group distribution"},
            "xaxis": {"title": {"text": "International Space Group Number"}},
            "yaxis": {"title": {"text": "Structures"}},
        },
    }
    p_plotly = mm.from_pymatviz(fig_spg)
    assert p_plotly.kind == "matter.spacegroup_bar"
    _assert_roundtrip_and_nature_ship(p_plotly, "Cubic crystals dominate the 225 structures converted from Plotly")

    # Bad spacegroup inputs raise ExplainError with fix_hint
    with pytest.raises(ExplainError) as err:
        from_pymatviz_spacegroups([0, 999])
    assert err.value.fix_hint


# --------------------------------------------------------------------------- #
# 7. Turn 3: MD Trajectory -> RDF & MSD, ptable_scatter, cumulative_error,
#    and cross-panel StructureWidget + XrdWidget consistency
# --------------------------------------------------------------------------- #


def _fake_md_trajectory() -> Any:
    """Synthetic periodic Li-O MD trajectory (2x2x2 box, 24 frames) with thermal Li-O ~2.0 Å
    coordination and diffusive Li hopping across periodic boundaries."""
    rng = np.random.default_rng(2025)
    box = 8.0
    cell = np.eye(3) * box
    # 8 O atoms on a 2x2x2 grid (spacing 4.0 Å) + 8 Li atoms offset by 2.0 Å along x
    o_base = np.array(
        [[i * 4.0 + 1.0, j * 4.0 + 1.0, k * 4.0 + 1.0] for i in range(2) for j in range(2) for k in range(2)],
        dtype=float,
    )
    li_unwrapped = (o_base + np.array([2.0, 0.0, 0.0])) % box
    symbols = ("O",) * 8 + ("Li",) * 8

    frames: list[Structure] = []
    for _step in range(24):
        o_pos = (o_base + rng.normal(0.0, 0.06, o_base.shape)) % box
        # Diffusive Li steps (sigma = 0.45 Å/step) wrapped into the periodic box
        li_unwrapped = li_unwrapped + rng.normal(0.0, 0.45, li_unwrapped.shape)
        li_wrapped = li_unwrapped % box
        cart = np.vstack([o_pos, li_wrapped])
        frames.append(Structure(symbols=symbols, cart=cart, cell=cell))

    class TrajectoryWidget:
        def __init__(self, traj: list[Structure]) -> None:
            self.trajectory = traj
            self.current_step_idx = 0

    return TrajectoryWidget(frames)


def test_trajectory_widget_md_plate_crystal_rdf_and_msd() -> None:
    traj = _fake_md_trajectory()

    # 1. Default mode="structure" stays backward compatible
    p_crys = mm.from_pymatviz(traj)
    assert p_crys.kind == "matter.crystal"

    # 2. mode="rdf" computes periodic MIC g(r) with Li-O first shell near ~2 Å
    rdf_kw = from_pymatviz_trajectory_rdf(traj, r_max=5.5, n_bins=110, pair=("Li", "O"))
    assert rdf_kw["pair"] == "Li–O"
    assert rdf_kw["number_density"] == pytest.approx(8.0 / 512.0, rel=1e-3)
    p_rdf = mm.from_pymatviz(traj, mode="rdf", pair=("Li", "O"), r_max=5.5, n_bins=110)
    assert p_rdf.kind == "matter.rdf"
    _assert_roundtrip_and_nature_ship(p_rdf, "Periodic Li–O radial distribution from MD trajectory")

    # 3. mode="msd" unwraps PBC crossings and computes diffusive slope + D Fact
    msd_kw = from_pymatviz_trajectory_msd(traj, dt_ps=0.05, species="Li", unwrap=True)
    assert msd_kw["species"] == "Li"
    assert msd_kw["msd"][0] == 0.0
    assert msd_kw["msd"][-1] > 1.0  # diffusive growth across frames
    p_msd = mm.from_pymatviz(traj, mode="msd", species="Li", dt_ps=0.05)
    assert p_msd.kind == "matter.msd"
    _assert_roundtrip_and_nature_ship(p_msd, "Unwrapped Li mean-squared displacement grows diffusively")

    # 4. Combined 3-panel MD publication plate ships cleanly at Nature double width
    plate = mm.render(
        "Synthetic Li–O trajectory combines structure, radial distribution, and Li diffusion",
        p_crys,
        p_rdf,
        p_msd,
        journal="nature",
        columns="double",
    )
    audit = mm.check_matter(plate)
    blocking = [i for i in audit["issues"] if i.get("blocks_ship")]
    assert audit["ship"] is True, f"3-panel MD plate blocking issues: {blocking}"

    # Error handling for bad trajectory mode / short trajectory / missing species
    with pytest.raises(ExplainError) as err1:
        mm.from_pymatviz(traj, mode="unknown")
    assert err1.value.fix_hint
    with pytest.raises(ExplainError) as err2:
        from_pymatviz_trajectory_msd(traj.trajectory[:2])
    assert err2.value.fix_hint
    with pytest.raises(ExplainError) as err3:
        from_pymatviz_trajectory_rdf(traj, pair=("Cs", "I"))
    assert err3.value.fix_hint


def test_periodic_table_widget_scatter_mode() -> None:
    class PeriodicTableWidget:
        def __init__(self, **kw: Any) -> None:
            for k, v in kw.items():
                setattr(self, k, v)

    rng = np.random.default_rng(17)
    # Format A: {el: (x_seq, y_seq)}
    scatter_xy = {}
    for sym in ("Li", "C", "O", "Si", "Fe", "Co", "Ni", "Cu"):
        xs = np.linspace(-2.0, 0.0, 12)
        ys = xs + rng.normal(0.0, 0.08, 12)
        scatter_xy[sym] = (np.round(xs, 3).tolist(), np.round(ys, 3).tolist())

    w_sc = PeriodicTableWidget(
        heatmap_values=scatter_xy,
        x_label="DFT (eV/atom)",
        y_label="MLIP (eV/atom)",
        parity_line=True,
        color_scale_title="Formation energy",
    )
    p_sc = mm.from_pymatviz(w_sc)
    assert p_sc.kind == "matter.periodic_table"
    assert mm.data(p_sc)["tile_mode"] == "scatter"
    _assert_roundtrip_and_nature_ship(p_sc, "MLIP formation energies track DFT across mapped elements")

    # Bidirectional payload round-trip
    pay_sc = mm.to_pymatviz_payload(p_sc)
    assert pay_sc["widget"] == "PeriodicTableWidget"
    assert pay_sc["kwargs"]["tile_mode"] == "scatter"
    assert pay_sc["kwargs"]["parity_line"] is True
    json.dumps(pay_sc)
    p_sc_back = mm.from_pymatviz(PeriodicTableWidget(**pay_sc["kwargs"]))
    assert mm.data(p_sc_back)["tile_mode"] == "scatter"

    # Format B: {el: [(x, y), ...]} pair lists
    pair_list_vals = {
        sym: list(zip(xs, ys, strict=True)) for sym, (xs, ys) in scatter_xy.items()
    }
    p_pairs = mm.from_pymatviz(PeriodicTableWidget(heatmap_values=pair_list_vals, parity_line=True))
    assert mm.data(p_pairs)["tile_mode"] == "scatter"


def test_cumulative_error_from_plotly_and_mapping() -> None:
    rng = np.random.default_rng(99)
    e_mace = np.sort(np.abs(rng.normal(0.0, 0.025, 120)))
    e_chgnet = np.sort(np.abs(rng.normal(0.0, 0.048, 120)))
    e_m3gnet = np.sort(np.abs(rng.normal(0.0, 0.072, 120)))
    frac = np.linspace(1.0 / 120, 1.0, 120)

    fig_ce = {
        "data": [
            {"type": "scatter", "mode": "lines", "name": "MACE", "x": e_mace.tolist(), "y": frac.tolist()},
            {"type": "scatter", "mode": "lines", "name": "CHGNet", "x": e_chgnet.tolist(), "y": frac.tolist()},
            {"type": "scatter", "mode": "lines", "name": "M3GNet", "x": e_m3gnet.tolist(), "y": frac.tolist()},
        ],
        "layout": {
            "title": {"text": "Cumulative error distribution"},
            "xaxis": {"title": {"text": "Absolute error (eV/atom)"}},
            "yaxis": {"title": {"text": "Cumulative fraction"}},
            "shapes": [{"type": "line", "x0": 0.043, "x1": 0.043, "y0": 0.0, "y1": 1.0}],
        },
    }
    p_ce = mm.from_pymatviz(fig_ce)
    assert p_ce.kind == "matter.cumulative_error"
    assert mm.data(p_ce)["threshold"] == pytest.approx(0.043)
    _assert_roundtrip_and_nature_ship(p_ce, "MACE achieves the lowest cumulative energy error")

    # Direct mapping via kind="cumulative_error"
    p_map = mm.from_pymatviz(
        {"MACE": e_mace.tolist(), "CHGNet": e_chgnet.tolist()},
        kind="cumulative_error",
        threshold=0.05,
    )
    assert p_map.kind == "matter.cumulative_error"

    # Payload export
    pay_ce = mm.to_pymatviz_payload(p_ce)
    assert pay_ce["widget"] == "CumulativeErrorPlot"
    assert set(pay_ce["kwargs"]["errors"]) == {"MACE", "CHGNet", "M3GNet"}
    json.dumps(pay_ce)


def test_cross_panel_structure_and_xrd_widget_consistency() -> None:
    """Theory StructureWidget + experimental XrdWidget trigger mintmatter cross-panel Bragg checks."""
    class StructureWidget:
        def __init__(self, structure: Any) -> None:
            self.structure = structure

    class XrdWidget:
        def __init__(self, patterns: Any) -> None:
            self.patterns = patterns

    a_true = 6.29
    lam = 1.54056
    hkls_tup = [(1, 0, 0), (1, 1, 0), (1, 1, 1), (2, 0, 0), (2, 1, 0), (2, 1, 1)]
    hkls_pmg = [[{"hkl": h, "multiplicity": 6}] for h in hkls_tup]
    inten = [96.0, 52.0, 28.0, 84.0, 36.0, 44.0]

    def _bragg_tt(a_val: float) -> list[float]:
        out = []
        for h, k, l_idx in hkls_tup:
            d = a_val / np.sqrt(h * h + k * k + l_idx * l_idx)
            out.append(float(2.0 * np.degrees(np.arcsin(lam / (2.0 * d)))))
        return out

    p_crys = mm.from_pymatviz(StructureWidget(_fake_pmg_structure()))

    # 1. Consistent XRD pattern (matches a = 6.29 Å) -> matter_cross_cell_xrd runs and passes
    pat_ok = SimpleNamespace(x=_bragg_tt(a_true), y=inten, hkls=hkls_pmg, wavelength=lam)
    p_xrd_ok = mm.from_pymatviz(XrdWidget({"CsPbI3": pat_ok}))
    fig_ok = mm.render("Cubic CsPbI3 structure matches its indexed powder XRD", p_crys, p_xrd_ok, journal="nature", columns="double")
    res_ok = mm.check_matter(fig_ok)
    assert any(r["id"] == "matter_cross_cell_xrd" and r["applied"] > 0 for r in res_ok["matter_rules_checked"])
    assert not any(i["rule"] == "matter_cross_cell_xrd" for i in res_ok["issues"])
    assert res_ok["ship"] is True

    # 2. Mismatched XRD pattern (wrong lattice constant a = 5.40 Å) -> matter_cross_cell_xrd blocks ship
    pat_bad = SimpleNamespace(x=_bragg_tt(5.40), y=inten, hkls=hkls_pmg, wavelength=lam)
    p_xrd_bad = mm.from_pymatviz(XrdWidget({"CsPbI3": pat_bad}))
    fig_bad = mm.render("Cubic CsPbI3 structure compared against mismatched XRD", p_crys, p_xrd_bad, journal="nature", columns="double")
    res_bad = mm.check_matter(fig_bad)
    cross_issues = [i for i in res_bad["issues"] if i["rule"] == "matter_cross_cell_xrd"]
    assert cross_issues and cross_issues[0]["blocks_ship"] is True
    assert res_bad["ship"] is False


# --------------------------------------------------------------------------- #
# 8. Turn 4: Cold-import dependency hygiene & version-drift resilience
# --------------------------------------------------------------------------- #


def test_cold_import_subprocess_has_zero_optional_deps_and_lazy_pymatviz() -> None:
    """Subprocess cold import of mintmatter must load zero optional deps and keep pymatviz lazy."""
    forbidden = (
        "plotly",
        "pymatviz",
        "pymatgen",
        "ase",
        "phonopy",
        "scipy",
        "pandas",
        "kaleido",
        "playwright",
    )
    code = (
        "import json, sys, mintmatter; "
        f"bad = [m for m in {forbidden!r} if m in sys.modules]; "
        "lazy_before = 'mintmatter.pymatviz' in sys.modules; "
        "_ = mintmatter.from_pymatviz; "
        "lazy_after = 'mintmatter.pymatviz' in sys.modules; "
        "print(json.dumps({'bad': bad, 'lazy_before': lazy_before, 'lazy_after': lazy_after}))"
    )
    env = dict(os.environ)
    src_root = str(Path(mm.__file__).resolve().parent.parent)
    mint_root = str(Path(mint.__file__).resolve().parent.parent)
    env["PYTHONPATH"] = f"{src_root}{os.pathsep}{mint_root}"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(proc.stdout.strip().splitlines()[-1])
    assert info["bad"] == [], f"Forbidden optional modules loaded on cold import: {info['bad']}"
    assert info["lazy_before"] is False, "mintmatter.pymatviz should stay lazy on cold import"
    assert info["lazy_after"] is True, "mintmatter.pymatviz should load lazily on first attribute access"


def test_pyproject_optional_dependencies_prevent_dependency_hell() -> None:
    tomllib = pytest.importorskip("tomllib", reason="standard library from Python 3.11")

    pyproject = Path(mm.__file__).resolve().parents[2] / "pyproject.toml"
    cfg = tomllib.loads(pyproject.read_text("utf-8"))
    core_deps = [d.split(">=")[0].split("<")[0].strip().lower() for d in cfg["project"]["dependencies"]]
    assert set(core_deps) == {"mintfig", "matplotlib", "numpy", "pillow"}

    opt = cfg["project"]["optional-dependencies"]
    pmv_deps = opt["pymatviz"]
    assert "pymatviz>=0.10" in pmv_deps
    assert "plotly>=5.0" in pmv_deps
    assert not any("<" in d or "kaleido" in d or "playwright" in d or "anywidget" in d for d in pmv_deps)
    assert not any("pymatviz" in d or "plotly" in d for d in opt["all"])


def test_to_pymatviz_version_drift_resilience(monkeypatch: pytest.MonkeyPatch) -> None:
    p_cp = mm.chem_pot(**mm.chem_pot.example())
    p_bz = mm.brillouin_zone(**mm.brillouin_zone.example())
    p_crys = mm.crystal(from_pymatgen(_fake_pmg_structure()))

    # 1. Older pymatviz installed without pymatviz.widgets submodule
    old_pmv = types.ModuleType("pymatviz")
    monkeypatch.setitem(sys.modules, "pymatviz", old_pmv)
    monkeypatch.setitem(sys.modules, "pymatviz.widgets", None)
    with pytest.raises(ExplainError) as exc1:
        mm.to_pymatviz(p_cp)
    assert "to_pymatviz_payload" in exc1.value.fix_hint
    assert "mintmatter[pymatviz]" in exc1.value.fix_hint

    # 2. Partial pymatviz.widgets missing newer widget classes (ChemPotDiagramWidget, BrillouinZoneWidget)
    partial_widgets = types.ModuleType("pymatviz.widgets")

    class NarrowStructureWidget:
        def __init__(self, structure: Any) -> None:
            self.structure = structure

    partial_widgets.StructureWidget = NarrowStructureWidget  # type: ignore[attr-defined]
    old_pmv.widgets = partial_widgets  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pymatviz.widgets", partial_widgets)

    for panel, expected_widget in ((p_cp, "ChemPotDiagramWidget"), (p_bz, "BrillouinZoneWidget")):
        with pytest.raises(ExplainError) as exc_miss:
            mm.to_pymatviz(panel)
        assert expected_widget in str(exc_miss.value)
        assert expected_widget in exc_miss.value.fix_hint
        assert "to_pymatviz_payload" in exc_miss.value.fix_hint

    # 3. Older widget class whose __init__ rejects newer kwargs (e.g. camera_position)
    with pytest.raises(ExplainError) as exc_sig:
        mm.to_pymatviz(p_crys)
    assert "StructureWidget" in str(exc_sig.value)
    assert "to_pymatviz_payload" in exc_sig.value.fix_hint


def test_from_pymatviz_widget_trait_version_drift() -> None:
    # .structures instead of .structure
    class MultiStructureWidget:
        def __init__(self) -> None:
            self.structures = [_fake_pmg_structure()]

    assert mm.from_pymatviz(MultiStructureWidget()).kind == "matter.crystal"

    # .pd_entries instead of .entries
    class OldConvexHullWidget:
        def __init__(self) -> None:
            self.pd_entries = [
                {"composition": "Si", "e_form_per_atom": 0.0, "name": "Si"},
                {"composition": "LiSi", "e_form_per_atom": -0.21, "name": "LiSi"},
                {"composition": "Li", "e_form_per_atom": 0.0, "name": "Li"},
            ]

    assert mm.from_pymatviz(OldConvexHullWidget()).kind == "matter.convex_hull"

    # PtableWidget with .values and generic widget with .element_values
    class PtableWidget:
        def __init__(self) -> None:
            self.values = {"Fe": 170.0, "Os": 462.0}

    class ElementValuesWidget:
        def __init__(self) -> None:
            self.element_values = {"Li": 11.0, "C": 442.0}

    assert mm.from_pymatviz(PtableWidget()).kind == "matter.periodic_table"
    assert mm.from_pymatviz(ElementValuesWidget()).kind == "matter.periodic_table"

    # Singular .pattern on XrdWidget
    class OldXrdWidget:
        def __init__(self) -> None:
            self.pattern = _fake_xrd_pattern()

    assert mm.from_pymatviz(OldXrdWidget()).kind == "matter.xrd"

    # Singular .band_struct and plural .doses
    bs, dos = _fake_band_structure_and_dos()

    class OldBandWidget:
        def __init__(self) -> None:
            self.band_struct = bs
            self.doses = {"Total": dos}

    assert mm.from_pymatviz(OldBandWidget()).kind == "matter.band_dos"

    # .frames instead of .trajectory on TrajectoryWidget
    traj_orig = _fake_md_trajectory()

    class OldTrajectoryWidget:
        def __init__(self) -> None:
            self.frames = traj_orig.trajectory

    assert mm.from_pymatviz(OldTrajectoryWidget()).kind == "matter.crystal"
    assert mm.from_pymatviz(OldTrajectoryWidget(), mode="msd", species="Li").kind == "matter.msd"



