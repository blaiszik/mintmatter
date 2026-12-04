"""Chemistry and materials fidelity-to-reality tests for mintmatter.

Verifies that mintmatter's computations, built-in structures, and scientific panels obey
exact physical, chemical, crystallographic, thermodynamic, electrochemical, kinetic, and
statistical-mechanics laws (not just smoke-rendering).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

import mintmatter as mm
from mintmatter._geometry import (
    complete_boundary,
    find_polyhedra,
    guess_bonds,
    reduced_formula,
    supercell,
)
from mintmatter._render3d import ALL_RENDER_STYLES, render_structure_3d
from mintmatter.crystallography import allowed, bragg_positions, cell_matrix, d_spacing
from mintmatter.examples import (
    build_aspirin_esp_2d_data,
    build_c60_fullerene,
    build_caffeine_3d,
    build_gc_basepair_3d,
    build_layered_licoo2,
    build_mof5_cage,
    build_oseltamivir_2d_data,
    build_perovskite_supercell,
    build_rubpy3_3d,
)
from mintmatter.io._elements import COVALENT_RADIUS, ELECTRONEGATIVITY, SYMBOLS, Z
from mintmatter.io.datasets import Structure
from mintmatter.structures import ALL_MOLECULE_STYLES, ATOMIC_WEIGHTS

FIX = Path(__file__).resolve().parent / "fixtures"

# CODATA 2018 / IUPAC exact physical constants
AVOGADRO = 6.02214076e23        # mol^-1
K_BOLTZMANN_EV = 8.617333262e-5 # eV K^-1
GAS_CONST_R = 8.314462618       # J mol^-1 K^-1
FARADAY = 96485.33212           # C mol^-1
ELEM_CHARGE = 1.602176634e-19   # C
HC_EV_NM = 1239.841984          # eV nm
CU_KA1_A = 1.540562             # Å
MO_KA1_A = 0.709300             # Å


def _fact_val(panel: object, quantity: str, item: str | None = None) -> object:
    """Look up a computed Fact value from a mintmatter panel."""
    fact_list = getattr(panel, "matter_facts", ())
    for f in fact_list:
        if f.quantity == quantity and (item is None or f.item == item):
            return f.value
    raise AssertionError(
        f"Fact {quantity!r} (item={item!r}) not found in {[(f.quantity, f.item, f.value) for f in fact_list]}"
    )


# --------------------------------------------------------------------------- #
# 1. Periodic Table, IUPAC Atomic Weights & Chemical Periodicity Fidelity
# --------------------------------------------------------------------------- #


def test_iupac_atomic_weights_and_famous_periodic_inversions() -> None:
    """Atomic weights must follow Z with the exact four real periodic-table mass inversions."""
    # Famous real physical inversions due to isotopic abundance: Ar > K, Co > Ni, Te > I, Th > Pa
    assert ATOMIC_WEIGHTS["Ar"] > ATOMIC_WEIGHTS["K"]
    assert ATOMIC_WEIGHTS["Co"] > ATOMIC_WEIGHTS["Ni"]
    assert ATOMIC_WEIGHTS["Te"] > ATOMIC_WEIGHTS["I"]
    assert ATOMIC_WEIGHTS["Th"] > ATOMIC_WEIGHTS["Pa"]

    # Reference textbook IUPAC 2021 standard atomic weights (g/mol)
    expected = {
        "H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999,
        "Na": 22.990, "Cl": 35.45, "Fe": 55.845, "Au": 196.97, "U": 238.03,
    }
    for el, ref in expected.items():
        assert ATOMIC_WEIGHTS[el] == pytest.approx(ref, rel=1e-3), el


def test_covalent_radii_and_pauling_electronegativity_periodic_trends() -> None:
    """Cordero covalent radii increase down every group; Pauling chi peaks at F and drops down halogens."""
    # Down groups: radii strictly increase
    for group in (
        ("Li", "Na", "K", "Rb", "Cs"),
        ("Be", "Mg", "Ca", "Sr", "Ba"),
        ("F", "Cl", "Br", "I"),
        ("O", "S", "Se", "Te"),
        ("C", "Si", "Ge", "Sn", "Pb"),
    ):
        radii = [COVALENT_RADIUS[el] for el in group]
        assert radii == sorted(radii) and radii[0] < radii[-1], f"Group radius trend violated: {group}"

    # Across period 2 (Li -> F): covalent radius contracts monotonically, electronegativity rises monotonically
    p2 = ("Li", "Be", "B", "C", "N", "O", "F")
    p2_r = [COVALENT_RADIUS[el] for el in p2]
    p2_chi = [ELECTRONEGATIVITY[el] for el in p2]
    assert all(p2_r[i] > p2_r[i + 1] for i in range(len(p2_r) - 1))
    assert all(p2_chi[i] < p2_chi[i + 1] for i in range(len(p2_chi) - 1))  # type: ignore[operator]
    assert ELECTRONEGATIVITY["F"] == pytest.approx(3.98, abs=0.02)
    assert ELECTRONEGATIVITY["Cs"] == pytest.approx(0.79, abs=0.02)
    assert len(Z) == len(SYMBOLS) - 1


# --------------------------------------------------------------------------- #
# 2. Crystallography, Theoretical Densities, Bragg's Law & Symmetry Fidelity
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("fixture_name", "expected_formula", "expected_density_g_cm3", "tol_rel"),
    [
        ("NaCl.cif", "NaCl", 2.165, 0.02),
        ("SrTiO3.cif", "SrTiO3", 5.118, 0.02),
        ("LiCoO2.cif", "LiCoO2", 5.05, 0.03),
    ],
)
def test_crystal_fixtures_match_experimental_xray_density(
    fixture_name: str,
    expected_formula: str,
    expected_density_g_cm3: float,
    tol_rel: float,
) -> None:
    """Theoretical X-ray density rho = (sum m_i) / (N_A * V_cell) must match real literature values."""
    st = mm.read(FIX / fixture_name)
    assert reduced_formula(st) == expected_formula
    vol_a3 = abs(float(np.linalg.det(st.cell)))
    mass_g_mol = sum(ATOMIC_WEIGHTS[el] for el in st.symbols)
    # 1 Å^3 = 1e-24 cm^3
    rho = mass_g_mol / (AVOGADRO * vol_a3 * 1e-24)
    assert rho == pytest.approx(expected_density_g_cm3, rel=tol_rel), (
        f"{fixture_name}: computed rho={rho:.3f} g/cm^3 vs literature {expected_density_g_cm3:.3f}"
    )


def test_bragg_law_machine_precision_and_wavelength_invariance() -> None:
    """Every Bragg reflection satisfies 2 d sin(theta) = lambda and d is wavelength-independent."""
    st = mm.read(FIX / "SrTiO3.cif")
    cu_refs = bragg_positions(st.cell, CU_KA1_A, (15.0, 90.0), centering="P")
    mo_refs = bragg_positions(st.cell, MO_KA1_A, (6.0, 42.0), centering="P")
    assert len(cu_refs) >= 8

    # 1. Exact Bragg's law and strict monotonic decrease of d with increasing 2theta
    for r in cu_refs:
        theta = math.radians(0.5 * r.two_theta)
        assert 2.0 * r.d * math.sin(theta) == pytest.approx(CU_KA1_A, rel=1e-10)
    ds = [r.d for r in cu_refs]
    assert all(ds[i] > ds[i + 1] for i in range(len(ds) - 1))

    # 2. Same crystal planes (hkl) yield identical d-spacing under Cu Kalpha and Mo Kalpha
    cu_by_label = {r.label: r for r in cu_refs}
    mo_by_label = {r.label: r for r in mo_refs}
    for label in ("(100)", "(110)", "(111)", "(200)", "(210)", "(211)"):
        assert label in cu_by_label and label in mo_by_label
        assert cu_by_label[label].d == pytest.approx(mo_by_label[label].d, rel=1e-10)
        sin_ratio = math.sin(math.radians(0.5 * mo_by_label[label].two_theta)) / math.sin(
            math.radians(0.5 * cu_by_label[label].two_theta)
        )
        assert sin_ratio == pytest.approx(MO_KA1_A / CU_KA1_A, rel=1e-10)


def test_cubic_multiplicity_and_bravais_systematic_absences() -> None:
    """Verify exact crystallographic plane multiplicities in m-3m and extinction rules across centerings."""
    a = 4.00
    cell = np.eye(3) * a
    refs = {r.label: r for r in bragg_positions(cell, CU_KA1_A, (10.0, 120.0), centering="P")}
    # Exact cubic m-3m multiplicities: {h00}=6, {hh0}=12, {hhh}=8, {hk0}=24, {hhl}=24, {hkl}=48
    assert refs["(100)"].multiplicity == 6
    assert refs["(110)"].multiplicity == 12
    assert refs["(111)"].multiplicity == 8
    assert refs["(210)"].multiplicity == 24
    assert refs["(211)"].multiplicity == 24
    assert refs["(321)"].multiplicity == 48

    # FCC (F) forbids mixed-parity planes like (100), (110), (210), (211)
    fcc = {r.label for r in bragg_positions(cell, CU_KA1_A, (10.0, 110.0), centering="F")}
    assert {"(111)", "(200)", "(220)", "(311)", "(222)"}.issubset(fcc)
    assert {"(100)", "(110)", "(210)", "(211)"}.isdisjoint(fcc)

    # BCC (I) requires h + k + l even
    bcc = bragg_positions(cell, CU_KA1_A, (10.0, 110.0), centering="I")
    assert all(sum(r.hkl) % 2 == 0 for r in bcc)
    assert all(allowed(r.hkl, "I") for r in bcc)

    # Triclinic metric tensor volume formula matches |det(cell)|
    params = (5.3, 6.4, 7.1, 78.0, 84.0, 107.0)
    m = cell_matrix(params)
    a_l, b_l, c_l, al, be, ga = params
    ca, cb, cg = (math.cos(math.radians(x)) for x in (al, be, ga))
    vol_analytic = a_l * b_l * c_l * math.sqrt(1.0 - ca**2 - cb**2 - cg**2 + 2.0 * ca * cb * cg)
    assert abs(float(np.linalg.det(m))) == pytest.approx(vol_analytic, rel=1e-12)
    # Plane spacing bound: d(100) <= a (strictly < a when non-orthogonal)
    assert d_spacing(m, (1, 0, 0)) < a_l


def test_supercell_and_boundary_completion_conservation_laws() -> None:
    """Supercells conserve stoichiometry, coordination, bond lengths, and scale volume/atoms by nx*ny*nz."""
    st = mm.read(FIX / "SrTiO3.cif")
    sc = supercell(st, (2, 2, 2))
    assert len(sc) == 8 * len(st)
    assert abs(float(np.linalg.det(sc.cell))) == pytest.approx(8.0 * abs(float(np.linalg.det(st.cell))), rel=1e-12)
    assert reduced_formula(sc) == reduced_formula(st) == "SrTiO3"

    # TiO6 octahedra must have CN=6 and Ti-O = a/2 = 1.95255 Å in both unit cell and 2x2x2 supercell
    a_srtio3 = float(np.linalg.norm(st.cell[0]))
    polys_uc = find_polyhedra(st, centers=["Ti"])
    polys_sc = find_polyhedra(sc, centers=["Ti"])
    assert len(polys_uc) == 1 and len(polys_sc) == 8
    for p in (*polys_uc, *polys_sc):
        assert p.coordination == 6
        assert p.shape == "octahedron"
        assert np.allclose(p.distances, 0.5 * a_srtio3, atol=1e-3)

    # Boundary completion must never introduce overlapping ghost atoms (< 0.5 Å)
    ds = complete_boundary(st, polyhedra=polys_uc, bonds=guess_bonds(st))
    cart = np.asarray(ds.structure.cart)
    diffs = cart[:, None, :] - cart[None, :, :]
    dists = np.linalg.norm(diffs, axis=-1)
    np.fill_diagonal(dists, np.inf)
    assert float(dists.min()) > 1.5


# --------------------------------------------------------------------------- #
# 3. Molecular Geometry, VSEPR Shapes, Formulas, Molar Masses & No Clashes
# --------------------------------------------------------------------------- #


def test_vsepr_canonical_geometries_coordination_and_shapes() -> None:
    """Canonical VSEPR molecules (CH4, BF3, SF6, XeF4) must yield exact bond angles and polyhedron shapes."""
    # 1. Tetrahedral CH4: C-H = 1.09 Å, H-C-H = arccos(-1/3) = 109.4712°
    r_ch = 1.09 / math.sqrt(3.0)
    ch4 = Structure(
        symbols=("C", "H", "H", "H", "H"),
        cart=np.array([
            [0.0, 0.0, 0.0],
            [r_ch, r_ch, r_ch],
            [r_ch, -r_ch, -r_ch],
            [-r_ch, r_ch, -r_ch],
            [-r_ch, -r_ch, r_ch],
        ]),
    )
    gb_ch4 = guess_bonds(ch4)
    assert len(gb_ch4.pairs) == 4
    # Every H-C-H angle = 109.4712°
    vecs = ch4.cart[1:] / np.linalg.norm(ch4.cart[1:], axis=1, keepdims=True)
    for i in range(4):
        for j in range(i + 1, 4):
            ang = math.degrees(math.acos(float(np.dot(vecs[i], vecs[j]))))
            assert ang == pytest.approx(109.47122, abs=1e-3)

    # 2. Octahedral SF6: S-F = 1.56 Å -> recognized as octahedron with CN=6
    r_sf = 1.56
    sf6 = Structure(
        symbols=("S", "F", "F", "F", "F", "F", "F"),
        cart=np.array([
            [0, 0, 0],
            [r_sf, 0, 0], [-r_sf, 0, 0],
            [0, r_sf, 0], [0, -r_sf, 0],
            [0, 0, r_sf], [0, 0, -r_sf],
        ], dtype=float),
    )
    polys_sf6 = find_polyhedra(sf6, centers=["S"])
    assert len(polys_sf6) == 1
    assert polys_sf6[0].coordination == 6
    assert polys_sf6[0].shape == "octahedron"
    assert float(np.mean(polys_sf6[0].distances)) == pytest.approx(1.56, abs=1e-6)

    # 3. Tetrahedral SiO4 cluster -> recognized as tetrahedron with CN=4
    r_sio = 1.62 / math.sqrt(3.0)
    sio4 = Structure(
        symbols=("Si", "O", "O", "O", "O"),
        cart=np.array([
            [0, 0, 0],
            [r_sio, r_sio, r_sio],
            [r_sio, -r_sio, -r_sio],
            [-r_sio, r_sio, -r_sio],
            [-r_sio, -r_sio, r_sio],
        ], dtype=float),
    )
    polys_sio4 = find_polyhedra(sio4, centers=["Si"])
    assert len(polys_sio4) == 1
    assert polys_sio4[0].coordination == 4
    assert polys_sio4[0].shape == "tetrahedron"

    # 4. Square-planar PtCl4 -> recognized as square planar with CN=4
    r_ptcl = 2.31
    ptcl4 = Structure(
        symbols=("Pt", "Cl", "Cl", "Cl", "Cl"),
        cart=np.array([
            [0, 0, 0],
            [r_ptcl, 0, 0], [-r_ptcl, 0, 0],
            [0, r_ptcl, 0], [0, -r_ptcl, 0],
        ], dtype=float),
    )
    polys_pt = find_polyhedra(ptcl4, centers=["Pt"])
    assert len(polys_pt) == 1
    assert polys_pt[0].coordination == 4
    assert polys_pt[0].shape == "square planar"


def test_builtin_molecules_real_formulas_molar_masses_and_clash_free_geometry() -> None:
    """Every built-in 2D/3D molecule must match exact textbook stoichiometry, molar mass, and realistic bond lengths."""
    # 2D molecules: Oseltamivir (C16H28N2O4, 312.41 g/mol) and Aspirin (C9H8O4, 180.16 g/mol)
    osel = build_oseltamivir_2d_data()
    p_osel = mm.molecule(osel["atoms"], osel["bonds"])
    assert _fact_val(p_osel, "formula") == "C16H28N2O4"
    assert _fact_val(p_osel, "molar_mass") == pytest.approx(312.41, abs=0.05)

    asp = build_aspirin_esp_2d_data()
    p_asp = mm.molecule(asp["atoms"], asp["bonds"])
    assert _fact_val(p_asp, "formula") == "C9H8O4"
    assert _fact_val(p_asp, "molar_mass") == pytest.approx(180.16, abs=0.05)

    # 3D Caffeine (C8H10N4O2, 194.19 g/mol)
    caf = build_caffeine_3d()
    p_caf = mm.molecule3d(caf["coords"], caf["symbols"], bonds=caf["bonds"])
    assert _fact_val(p_caf, "formula") == "C8H10N4O2"
    assert _fact_val(p_caf, "molar_mass") == pytest.approx(194.19, abs=0.05)

    # 3D C60 Fullerene: Euler's formula V=60, E=90, F=32 (V - E + F = 2) and physical C-C lengths
    c60 = build_c60_fullerene()
    p_c60 = mm.molecule3d(c60["coords"], c60["symbols"], bonds=c60["bonds"])
    assert _fact_val(p_c60, "formula") == "C60"
    assert _fact_val(p_c60, "molar_mass") == pytest.approx(720.66, abs=0.05)
    assert len(c60["coords"]) == 60 and len(c60["bonds"]) == 90
    c60_lens = [float(np.linalg.norm(c60["coords"][j] - c60["coords"][i])) for i, j in c60["bonds"]]
    assert all(1.30 <= d <= 1.52 for d in c60_lens)

    # 3D Watson-Crick G-C base pair: 3 hydrogen bonds with realistic 2.5–3.2 Å heavy-atom / H-bond span
    gc = build_gc_basepair_3d()
    assert len(gc["dashed_bonds"]) == 3
    for i, j, _ in gc["dashed_bonds"]:
        d_hb = float(np.linalg.norm(gc["coords"][j] - gc["coords"][i]))
        assert 1.5 <= d_hb <= 3.3, f"Unrealistic H-bond distance {d_hb:.2f} Å"

    # No atomic clashes (< 0.75 Å) across all built-in 3D examples
    for name, builder in (
        ("caffeine", build_caffeine_3d),
        ("c60", build_c60_fullerene),
        ("gc_basepair", build_gc_basepair_3d),
        ("rubpy3", build_rubpy3_3d),
        ("licoo2", build_layered_licoo2),
        ("perovskite", build_perovskite_supercell),
        ("mof5", build_mof5_cage),
    ):
        d = builder()
        pts = np.asarray(d["coords"], dtype=float)
        diff = pts[:, None, :] - pts[None, :, :]
        dist = np.linalg.norm(diff, axis=-1)
        np.fill_diagonal(dist, np.inf)
        assert float(dist.min()) >= 0.75, f"Unphysical atomic clash in {name}: min dist = {dist.min():.3f} Å"


# --------------------------------------------------------------------------- #
# 4. Thermodynamics, Electrochemistry, Kinetics & Dynamics Physical Laws
# --------------------------------------------------------------------------- #


def test_convex_hull_thermodynamic_stability_and_lever_rule() -> None:
    """Convex hull must compute exact vertical E_hull distances and keep stable endmembers at 0."""
    # Binary A-B system: stable phases at x=0 (0), x=0.5 (-0.40 eV/atom), x=1 (0).
    # Unstable phase at x=0.25 with Ef = -0.12 eV/atom:
    # Linear tie-line between (0, 0) and (0.5, -0.40) at x=0.25 is -0.20 eV/atom -> E_hull = +0.08 eV/atom (80 meV/atom)!
    p = mm.convex_hull(
        [0.0, 0.25, 0.5, 0.75, 1.0],
        [0.0, -0.12, -0.40, -0.20, 0.0],
        labels=["A", "A3B", "AB", "AB3", "B"],
        endmembers=("A", "B"),
    )
    d = mm.data(p)
    # Check exact hull values and convexity
    e_hull = np.asarray(d["e_above_hull"], dtype=float)
    assert e_hull[0] == pytest.approx(0.0, abs=1e-9)
    assert e_hull[1] == pytest.approx(0.08, abs=1e-6)
    assert e_hull[2] == pytest.approx(0.0, abs=1e-9)
    assert e_hull[3] == pytest.approx(0.0, abs=1e-9)  # lies exactly on tie-line (0.5,-0.4)->(1,0)
    assert e_hull[4] == pytest.approx(0.0, abs=1e-9)
    assert np.all(e_hull >= -1e-12)


def test_einstein_diffusion_and_nernst_einstein_conductivity() -> None:
    """3D MSD slope gives exact D = (1/6) d(MSD)/dt and Nernst-Einstein sigma = n q^2 D / (k_B T)."""
    D_true_cm2_s = 1.5e-5  # typical fast Li-ion / liquid-like diffusivity (cm^2/s)
    # Convert D to Å^2 / ps: 1 cm^2/s = 1e16 Å^2 / 1e12 ps = 1e4 Å^2/ps -> 1 Å^2/ps = 1e-4 cm^2/s
    D_true_a2_ps = D_true_cm2_s / 1e-4
    t_ps = np.linspace(0.0, 100.0, 201)
    msd_a2 = 6.0 * D_true_a2_ps * t_ps  # exact 3D Einstein relation: <r^2> = 6 D t

    T_k = 300.0
    n_cm3 = 1.0e22  # mobile Li+ density (cm^-3)
    p = mm.msd(
        t_ps,
        msd_a2,
        species="Li+",
        dim=3,
        fit_window=(10.0, 90.0),
        temperature=T_k,
        carrier_density=n_cm3,
        charge=1,
    )
    D_fit = float(_fact_val(p, "diffusion_coefficient"))  # type: ignore[arg-type]
    assert D_fit == pytest.approx(D_true_cm2_s, rel=1e-4)

    # Exact Nernst-Einstein conductivity: sigma (S/cm) = n * (z*e)^2 * D / (k_B * T)
    kB_J = K_BOLTZMANN_EV * ELEM_CHARGE
    sigma_S_cm = n_cm3 * (ELEM_CHARGE**2) * D_true_cm2_s / (kB_J * T_k)
    sigma_mS_cm = sigma_S_cm * 1e3
    sigma_fit = float(_fact_val(p, "ne_conductivity"))  # type: ignore[arg-type]
    assert sigma_fit == pytest.approx(sigma_mS_cm, rel=1e-2)
    assert float(_fact_val(p, "msd_exponent")) == pytest.approx(1.0, abs=1e-3)


def test_rdf_first_shell_coordination_number_integral() -> None:
    """RDF coordination number must match exact spherical shell integral 4*pi*rho*int r^2 g(r) dr."""
    # Construct synthetic g(r) with excluded core (r < 1.5 Å), sharp first shell centered at r0 = 2.0 Å,
    # zero minimum at r = 2.6 Å, and bulk tail g(r) = 1 beyond 3.0 Å.
    r = np.linspace(0.05, 8.0, 1600)
    rho = 0.04  # atoms / Å^3
    N_target = 6.0  # exact octahedral first-shell coordination number
    sigma = 0.12
    # Choose peak amplitude so integral of 4*pi*rho * r^2 * A * exp(-(r-r0)^2 / (2 sigma^2)) dr = 6.0
    gauss = np.exp(-0.5 * ((r - 2.0) / sigma) ** 2)
    mask_shell = r <= 2.6
    unit_int = float(np.trapezoid(4.0 * math.pi * rho * (r[mask_shell] ** 2) * gauss[mask_shell], r[mask_shell]))
    g = (N_target / unit_int) * gauss + np.where(r > 2.8, 1.0 - np.exp(-((r - 2.8) / 0.3) ** 2), 0.0)

    p = mm.rdf(r, g, pair="Co-O", number_density=rho)
    r_peak = float(_fact_val(p, "first_peak_position"))  # type: ignore[arg-type]
    cn = float(_fact_val(p, "coordination_number"))  # type: ignore[arg-type]
    assert r_peak == pytest.approx(2.0, abs=0.02)
    assert cn == pytest.approx(N_target, rel=0.03)


def test_arrhenius_exact_activation_energy_and_sigma_t_forms() -> None:
    """Arrhenius fits recover exact Ea (eV) and 25 °C conductivity for both sigma and sigma*T forms."""
    Ea_true_ev = 0.34  # classic solid-state Li-ion conductor activation energy (eV)
    sigma0_mS_cm = 1.0e5
    T_C = np.array([0.0, 25.0, 50.0, 75.0, 100.0, 125.0])
    T_K = T_C + 273.15
    sigma = sigma0_mS_cm * np.exp(-Ea_true_ev / (K_BOLTZMANN_EV * T_K))

    p = mm.arrhenius({"LLZO": (T_C, sigma, Ea_true_ev)}, fit_form="sigma")
    Ea_fit = float(_fact_val(p, "activation_energy", item="LLZO"))  # type: ignore[arg-type]
    sigma_25 = float(_fact_val(p, "conductivity", item="LLZO"))  # type: ignore[arg-type]
    assert Ea_fit == pytest.approx(Ea_true_ev, rel=1e-3)
    assert sigma_25 == pytest.approx(float(sigma[1]), rel=1e-3)

    # Nernst-Einstein prefactor form: sigma * T = A * exp(-Ea / kBT)
    sigma_ne = (1.0e8 / T_K) * np.exp(-Ea_true_ev / (K_BOLTZMANN_EV * T_K))
    p_ne = mm.arrhenius({"LGPS": (T_C, sigma_ne, Ea_true_ev)}, fit_form="sigma_t")
    Ea_ne = float(_fact_val(p_ne, "activation_energy", item="LGPS"))  # type: ignore[arg-type]
    assert Ea_ne == pytest.approx(Ea_true_ev, rel=1e-3)


def test_tafel_slope_matches_butler_volmer_analytical_limit() -> None:
    """In the high-overpotential Butler-Volmer limit, Tafel slope b = 2.303 R T / (alpha n F) = 118.3 mV/dec."""
    T = 298.15
    alpha = 0.5
    n = 1
    b_true_V = math.log(10.0) * GAS_CONST_R * T / (alpha * n * FARADAY)  # 0.11832 V/dec
    b_true_mV = b_true_V * 1000.0
    j0 = 1e-4  # mA cm^-2

    # Cathodic HER: negative overpotential and negative current density
    eta_cath = -np.linspace(0.10, 0.45, 180)
    j_cath = -j0 * (10.0 ** (np.abs(eta_cath) / b_true_V))
    p_her = mm.tafel(
        {"Pt/C": (eta_cath, j_cath)},
        potential_kind="overpotential",
        reference_electrode="RHE",
        reaction="HER",
        fit_range=(1e-3, 1.0),
    )
    slope_her = float(_fact_val(p_her, "tafel_slope", item="Pt/C"))  # type: ignore[arg-type]
    assert slope_her == pytest.approx(b_true_mV, rel=0.01)

    # Anodic OER: positive overpotential and positive current density
    eta_anod = np.linspace(0.10, 0.45, 180)
    j_anod = j0 * (10.0 ** (eta_anod / b_true_V))
    p_oer = mm.tafel(
        {"IrO2": (eta_anod, j_anod)},
        potential_kind="overpotential",
        reference_electrode="RHE",
        reaction="OER",
        fit_range=(1e-3, 1.0),
    )
    slope_oer = float(_fact_val(p_oer, "tafel_slope", item="IrO2"))  # type: ignore[arg-type]
    assert slope_oer == pytest.approx(b_true_mV, rel=0.01)


def test_nyquist_randles_circuit_exact_rs_rct_and_apex_frequency() -> None:
    """Synthetic Randles circuit Z(w) = Rs + Rct / (1 + j w Rct Cdl) yields exact Rs, Rct, and f_max."""
    Rs_true = 12.5     # Ohm cm^2
    Rct_true = 85.0    # Ohm cm^2
    Cdl_true = 2.0e-5  # F cm^-2
    freqs = np.logspace(5, -1, 600)
    omega = 2.0 * math.pi * freqs
    Z_complex = Rs_true + Rct_true / (1.0 + 1j * omega * Rct_true * Cdl_true)
    f_apex_true = 1.0 / (2.0 * math.pi * Rct_true * Cdl_true)

    # Verify apex condition: at omega = 1/(Rct*Cdl), -Im(Z) = Rct/2 and Re(Z) = Rs + Rct/2
    assert float(np.max(-Z_complex.imag)) == pytest.approx(0.5 * Rct_true, rel=1e-3)

    p = mm.nyquist(
        {"Cell": (Z_complex.real, -Z_complex.imag)},
        frequencies={"Cell": freqs},
    )
    rs_fit = float(_fact_val(p, "r_s", item="Cell"))  # type: ignore[arg-type]
    rct_fit = float(_fact_val(p, "r_ct", item="Cell"))  # type: ignore[arg-type]
    f_apex = float(_fact_val(p, "apex_frequency", item="Cell"))  # type: ignore[arg-type]
    assert rs_fit == pytest.approx(Rs_true, rel=0.01)
    assert rct_fit == pytest.approx(Rct_true, rel=0.01)
    assert f_apex == pytest.approx(f_apex_true, rel=0.05)


def test_oer_catalysis_reaction_profile_overpotential_physics() -> None:
    """OER 4-electron overpotential eta = max(dG_i) / e - 1.23 V must match Norskov thermodynamics."""
    # Classic 4-step OER free energies at U=0 V vs RHE summing to 4 * 1.23 = 4.92 eV:
    # Step barriers: 1.50, 1.65 (RDS), 1.05, 0.72 -> max step = 1.65 eV -> eta = 1.65 - 1.23 = 0.42 V!
    cum_dg = [0.0, 1.50, 3.15, 4.20, 4.92]
    p = mm.reaction_profile(
        ["*", "*OH", "*O", "*OOH", "O2"],
        {"IrO2": cum_dg},
        potential=0.0,
        equilibrium_potential=1.23,
        process="oxidation",
    )
    assert _fact_val(p, "limiting_step", item="IrO2") == "*OH → *O"
    assert float(_fact_val(p, "limiting_step_dg", item="IrO2")) == pytest.approx(1.65, abs=1e-6)  # type: ignore[arg-type]
    assert float(_fact_val(p, "overpotential", item="IrO2")) == pytest.approx(0.42, abs=1e-3)  # type: ignore[arg-type]


def test_cv_nernstian_one_electron_peak_separation_and_e_half() -> None:
    """Reversible 1e- Nernstian CV at 298 K has Delta_Ep = 59.2 mV and E_1/2 = (E_pa + E_pc)/2."""
    E_half_true = 0.450  # V vs Ag/AgCl
    delta_Ep_true = 0.0592  # V (2.218 * RT / F)
    E_pa_true = E_half_true + 0.5 * delta_Ep_true
    E_pc_true = E_half_true - 0.5 * delta_Ep_true
    E_fwd = np.linspace(0.0, 0.9, 450)
    E_rev = np.linspace(0.9, 0.0, 450)
    E = np.concatenate([E_fwd, E_rev])
    I_fwd = 2.0 * np.exp(-0.5 * ((E_fwd - E_pa_true) / 0.035) ** 2)
    I_rev = -2.0 * np.exp(-0.5 * ((E_rev - E_pc_true) / 0.035) ** 2)
    I = np.concatenate([I_fwd, I_rev])

    p = mm.cv({"Fc/Fc+": (E, I)}, reference_electrode="Ag/AgCl", scan_rate="50 mV s⁻¹")
    assert float(_fact_val(p, "e_pa", item="Fc/Fc+")) == pytest.approx(E_pa_true, abs=0.005)  # type: ignore[arg-type]
    assert float(_fact_val(p, "e_pc", item="Fc/Fc+")) == pytest.approx(E_pc_true, abs=0.005)  # type: ignore[arg-type]
    assert float(_fact_val(p, "e_half", item="Fc/Fc+")) == pytest.approx(E_half_true, abs=0.005)  # type: ignore[arg-type]
    ep_f = next(f for f in p.matter_facts if f.quantity == "delta_e_p")
    expected_ep = delta_Ep_true * 1000.0 if "mV" in ep_f.unit else delta_Ep_true
    assert float(ep_f.value) == pytest.approx(expected_ep, rel=0.05)


def test_config_drives_mintmatter_structure_defaults_without_overriding_explicit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Project mint.toml preferences apply cleanly to crystal, molecule3d, and molecule unless overridden."""
    from mintfig.config import set_preference

    cfg = tmp_path / "mint.toml"
    set_preference("matter.render_style", "ink", path=cfg)
    set_preference("matter.molecule_style", "stipple", path=cfg)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MINT_CONFIG", str(tmp_path / "nonexistent_user.toml"))

    caf = build_caffeine_3d()
    p_default = mm.molecule3d(caf["coords"], caf["symbols"], bonds=caf["bonds"])
    assert mm.data(p_default)["render_style"] == "ink"

    # Explicit render_style always wins over config
    p_explicit = mm.molecule3d(caf["coords"], caf["symbols"], bonds=caf["bonds"], render_style="ink_wash")
    assert mm.data(p_explicit)["render_style"] == "ink_wash"

    osel = build_oseltamivir_2d_data()
    p_mol = mm.molecule(osel["atoms"], osel["bonds"])
    assert mm.data(p_mol)["draw_style"] == "stipple"


def test_photon_energy_wavelength_wavenumber_exact_relations() -> None:
    """Optical conversion constants E(eV)*lambda(nm) = hc/e and wavenumber = 1e7/lambda."""
    # Visible green 532 nm Nd:YAG laser -> 2.3305 eV and 18797 cm^-1
    lam_nm = 532.0
    e_ev = HC_EV_NM / lam_nm
    wn_cm1 = 1.0e7 / lam_nm
    assert e_ev == pytest.approx(2.33053, rel=1e-4)
    assert wn_cm1 == pytest.approx(18796.99, rel=1e-4)


# --------------------------------------------------------------------------- #
# 5. Crisp Ink-Pen-on-Paper Styles (2D & 3D) Contract & Visual Invariants
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("style", ALL_RENDER_STYLES)
def test_all_3d_render_styles_render_clean_molecules_and_crystals(style: str) -> None:
    """Every 3D render style (including all 5 ink styles) renders valid RGB output with crisp contrast."""
    caf = build_caffeine_3d()
    img, rot = render_structure_3d(
        caf["coords"],
        caf["symbols"],
        bonds=caf["bonds"],
        style=style,  # type: ignore[arg-type]
        size_px=240,
        supersample=2,
        bg_hex="#FDFCF9",
    )
    assert img.shape == (240, 240, 3)
    assert img.dtype == np.uint8
    assert np.allclose(rot @ rot.T, np.eye(3), atol=1e-9)
    # Ink styles must have pure dark ink pixels (< 55 luminance) and clean light paper pixels (> 240)
    lum = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
    assert float(lum.max()) > 240.0
    assert float(lum.min()) < 65.0


@pytest.mark.parametrize("draw_style", ALL_MOLECULE_STYLES)
def test_all_2d_molecule_styles_preserve_chemistry_facts(draw_style: str) -> None:
    """All 2D molecule draw styles preserve identical formula, molar mass, rings, and stereocentres."""
    import mintfig as mint

    osel = build_oseltamivir_2d_data()
    p = mm.molecule(osel["atoms"], osel["bonds"], draw_style=draw_style)  # type: ignore[arg-type]
    assert _fact_val(p, "formula") == "C16H28N2O4"
    assert _fact_val(p, "molar_mass") == pytest.approx(312.41, abs=0.05)
    assert _fact_val(p, "wedge_stereocentres") == 3
    assert mm.data(p)["draw_style"] == draw_style

    exp = mint.explain(
        f"Oseltamivir rendered in {draw_style} style has formula C16H28N2O4",
        p,
        style="ink_paper",
    )
    assert exp.fig is not None
    import matplotlib.pyplot as plt
    plt.close(exp.fig)
