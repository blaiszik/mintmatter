"""Regenerate the reader fixtures in this directory.

Run from the repo root: ``.venv/bin/python tests/fixtures/make_fixtures.py``.
Crystal structures are authored from published parameters (cited in each file). Every
instrument file (patterns, spectra, electrochemistry, images) is SYNTHETIC: computed from a
simple model and written in the vendor's export layout. None of it is measured data.
"""

from __future__ import annotations

import itertools
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# --------------------------------------------------------------------------- #
# Symmetry operations (generated, then checked for group closure)
# --------------------------------------------------------------------------- #


def _fmt(rot: np.ndarray, t: np.ndarray) -> str:
    out = []
    for r in range(3):
        s = ""
        for c, v in zip("xyz", rot[r]):
            if v == 1:
                s += ("+" if s else "") + c
            elif v == -1:
                s += "-" + c
        tr = Fraction(float(t[r])).limit_denominator(12) % 1
        if tr:
            s += f"+{tr}"
        out.append(s)
    return ", ".join(out)


def _parse(op: str) -> tuple[np.ndarray, np.ndarray]:
    import sys

    sys.path.insert(0, str(HERE.parents[1] / "src"))
    from mintmatter.io.cif import parse_symop

    return parse_symop(op)


def _signed_perms() -> list[np.ndarray]:
    mats = []
    for p in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            m = np.zeros((3, 3))
            for r in range(3):
                m[r, p[r]] = signs[r]
            mats.append(m)
    return mats


def _closed(ops: list[tuple[np.ndarray, np.ndarray]]) -> bool:
    def key(r: np.ndarray, t: np.ndarray) -> tuple:
        return tuple(r.flatten().astype(int)), tuple(np.round((t % 1) * 24).astype(int) % 24)

    keys = {key(r, t) for r, t in ops}
    return len(keys) == len(ops) and all(
        key(r1 @ r2, r1 @ t2 + t1) in keys for (r1, t1), (r2, t2) in itertools.product(ops, ops))


F_CENT = [np.zeros(3), np.array([0, 0.5, 0.5]), np.array([0.5, 0, 0.5]), np.array([0.5, 0.5, 0])]
OH = _signed_perms()


def ops_fm3m() -> list[str]:
    ops = [(m, c) for c in F_CENT for m in OH]
    assert _closed(ops)
    return [_fmt(r, t) for r, t in ops]


def ops_pm3m() -> list[str]:
    ops = [(m, np.zeros(3)) for m in OH]
    assert _closed(ops)
    return [_fmt(r, t) for r, t in ops]


def ops_fd3m_origin1() -> list[str]:
    # Origin choice 1 (site symmetry -43m at the origin): the 24 operations of Td carry no
    # translation; the other 24 of Oh carry (1/4, 1/4, 1/4).
    ops = []
    for c in F_CENT:
        for m in OH:
            in_td = np.prod(m.sum(axis=1)) > 0
            ops.append((m, (c + (0 if in_td else 0.25)) % 1))
    assert _closed(ops)
    return [_fmt(r, t) for r, t in ops]


R3M = [
    "x,y,z", "-y,x-y,z", "-x+y,-x,z", "y,x,-z", "x-y,-y,-z", "-x,-x+y,-z",
    "-x,-y,-z", "y,-x+y,-z", "x-y,x,-z", "-y,-x,z", "-x+y,y,z", "x,x-y,z",
]
P42MNM = [
    "x,y,z", "-x,-y,z", "-y+1/2,x+1/2,z+1/2", "y+1/2,-x+1/2,z+1/2", "-x+1/2,y+1/2,-z+1/2",
    "x+1/2,-y+1/2,-z+1/2", "y,x,-z", "-y,-x,-z", "-x,-y,-z", "x,y,-z", "y+1/2,-x+1/2,-z+1/2",
    "-y+1/2,x+1/2,-z+1/2", "x+1/2,-y+1/2,z+1/2", "-x+1/2,y+1/2,z+1/2", "-y,-x,z", "y,x,z",
]


def ops_r3m_hex() -> list[str]:
    cents = [np.zeros(3), np.array([2, 1, 1]) / 3, np.array([1, 2, 2]) / 3]
    ops = [(_parse(s)[0], (_parse(s)[1] + c) % 1) for c in cents for s in R3M]
    assert _closed(ops)
    return [_fmt(r, t) for r, t in ops]


def ops_p42mnm() -> list[str]:
    ops = [_parse(s) for s in P42MNM]
    assert _closed(ops)
    return [_fmt(r, t) for r, t in ops]


def _loop(tag_id: str, tag_xyz: str, ops: list[str]) -> str:
    rows = "\n".join(f"{k} '{op}'" for k, op in enumerate(ops, 1))
    return f"loop_\n{tag_id}\n{tag_xyz}\n{rows}\n"


NEW = ("_space_group_symop_id", "_space_group_symop_operation_xyz")
OLD = ("_symmetry_equiv_pos_site_id", "_symmetry_equiv_pos_as_xyz")

# --------------------------------------------------------------------------- #
# Crystal structures
# --------------------------------------------------------------------------- #


def write_cifs() -> None:
    (HERE / "NaCl.cif").write_text(f"""\
# Rock-salt NaCl, Fm-3m (No. 225), Na on 4a and Cl on 4b.
# a = 5.6402 A is the standard room-temperature lattice parameter of halite
# (e.g. ICDD PDF 00-005-0628). Old-style _symmetry_* tags on purpose.
data_NaCl
_chemical_formula_sum 'Cl Na'
_symmetry_space_group_name_H-M 'F m -3 m'
_symmetry_Int_Tables_number 225
_cell_length_a 5.6402(3)
_cell_length_b 5.6402(3)
_cell_length_c 5.6402(3)
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
{_loop(*OLD, ops_fm3m())}
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Na1 Na1+ 0 0 0 1
Cl1 Cl1- 0.5 0.5 0.5 1
""")

    (HERE / "SrTiO3.cif").write_text(f"""\
# Cubic perovskite SrTiO3, Pm-3m (No. 221): Sr 1a, Ti 1b, O 3c.
# a = 3.9051 A at 293 K, the commonly tabulated room-temperature value
# (cubic above ~105 K; see e.g. the experimental values collected in
# Evarestov et al., arXiv:1008.4003).
data_SrTiO3
_publ_section_title
;
Cubic perovskite SrTiO3 at room temperature,
authored as a reader fixture
;
_chemical_name_common 'strontium titanate'
_space_group_name_H-M_alt 'P m -3 m'
_space_group_IT_number 221
_cell_length_a 3.9051(1)
_cell_length_b 3.9051(1)
_cell_length_c 3.9051(1)
_cell_angle_alpha 90.
_cell_angle_beta 90.
_cell_angle_gamma 90.
{_loop(*NEW, ops_pm3m())}
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_Wyckoff_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Sr1 Sr a 0 0 0 1.0
Ti1 Ti b 0.5 0.5 0.5 1.0
O1 O c 0.5 0.5 0 1.0
""")

    (HERE / "LiCoO2.cif").write_text(f"""\
# Layered LiCoO2, R-3m (No. 166), hexagonal axes: Li 3a, Co 3b, O 6c (0 0 z).
# a = 2.8161(5), c = 14.0536(5) A and z(O) = 0.23951(15) from the single-crystal
# refinement of Akimoto, Gotoh & Oosawa, J. Solid State Chem. 141, 298 (1998).
# Two data blocks: the first has no atoms, so the reader must skip it.
data_global
_journal_name_full 'Journal of Solid State Chemistry'
_journal_volume 141
_journal_page_first 298
_journal_year 1998
_publ_author_name 'Akimoto, J.'

data_LiCoO2
_space_group_name_H-M_alt 'R -3 m :H'
_space_group_IT_number 166
_cell_length_a 2.8161(5)
_cell_length_b 2.8161(5)
_cell_length_c 14.0536(5)
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 120
{_loop(*NEW, ops_r3m_hex())}
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Li1 Li 0 0 0 1
Co1 Co 0 0 0.5 1
O1 O 0 0 0.23951(15) 1
""")

    (HERE / "TiO2_rutile.cif").write_text(f"""\
# Rutile TiO2, P4_2/mnm (No. 136): Ti 2a (0 0 0), O 4f (x x 0).
# a = 4.59308(4), c = 2.95889(3) A, x = 0.30476(6) at 295 K from the neutron
# powder study of Burdett, Hughbanks, Miller, Richardson & Smith,
# J. Am. Chem. Soc. 109, 3639 (1987), doi:10.1021/ja00246a021.
data_rutile
_space_group_name_H-M_alt 'P 42/m n m'
_space_group_IT_number 136
_cell_length_a 4.59308(4)
_cell_length_b 4.59308(4)
_cell_length_c 2.95889(3)
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
{_loop(*NEW, ops_p42mnm())}
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Ti1 Ti 0 0 0
O1 O 0.30476(6) 0.30476(6) 0
""")

    (HERE / "Si_diamond.cif").write_text(f"""\
# Diamond-structure silicon, Fd-3m (No. 227), origin choice 1, Si on 8a (0 0 0).
# a = 5.431020511 A: CODATA 2018 recommended lattice parameter of Si at 22.5 C.
data_Si
_space_group_name_H-M_alt 'F d -3 m :1'
_space_group_IT_number 227
_cell_length_a 5.431020511
_cell_length_b 5.431020511
_cell_length_c 5.431020511
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
{_loop(*NEW, ops_fd3m_origin1())}
loop_
_atom_site_label
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Si1 0 0 0
""")

    (HERE / "NaCl_no_symops.cif").write_text("""\
# NaCl asymmetric unit with a space-group name but no symmetry operations
# (as some databases export it). The built-in reader must refuse to guess.
data_NaCl_nosym
_symmetry_space_group_name_H-M 'F m -3 m'
_cell_length_a 5.6402
_cell_length_b 5.6402
_cell_length_c 5.6402
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
_atom_site_label
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Na1 0 0 0
Cl1 0.5 0.5 0.5
""")


def write_poscar_xyz() -> None:
    (HERE / "POSCAR_SrTiO3").write_text("""\
SrTiO3 cubic perovskite, a = 3.9051 A (see SrTiO3.cif)
1.0
   3.9051000000   0.0000000000   0.0000000000
   0.0000000000   3.9051000000   0.0000000000
   0.0000000000   0.0000000000   3.9051000000
   Sr Ti O
   1 1 3
Direct
  0.0 0.0 0.0
  0.5 0.5 0.5
  0.5 0.5 0.0
  0.5 0.0 0.5
  0.0 0.5 0.5
""")
    a = 5.6402
    na = [(0, 0, 0), (0, 0.5, 0.5), (0.5, 0, 0.5), (0.5, 0.5, 0)]
    cl = [(0.5, 0, 0), (0, 0.5, 0), (0, 0, 0.5), (0.5, 0.5, 0.5)]
    rows = [f"  {x:.4f} {y:.4f} {z:.4f}   {f}" for (x, y, z), f in
            zip(na + cl, ["F F F", "T T T", "T T T", "T T T", "T T T", "T T T", "T T T", "T T F"])]
    (HERE / "NaCl_cart.vasp").write_text(
        "NaCl conventional cell; unit lattice scaled by a negative (volume) scale factor\n"
        f"-{a ** 3:.6f}\n"
        "  1.0 0.0 0.0\n  0.0 1.0 0.0\n  0.0 0.0 1.0\n"
        "Na_pv Cl\n4 4\nSelective dynamics\nCartesian\n" + "\n".join(rows) + "\n")
    lines = [f"{s} {x * a:.5f} {y * a:.5f} {z * a:.5f} 0.00 0.00 {0.01 * k:.2f}"
             for k, (s, (x, y, z)) in enumerate([("Na", p) for p in na] + [("Cl", p) for p in cl])]
    (HERE / "NaCl.extxyz").write_text(
        "8\n"
        f'Lattice="{a} 0.0 0.0 0.0 {a} 0.0 0.0 0.0 {a}" '
        'Properties=species:S:1:pos:R:3:forces:R:3 energy=-27.1 pbc="T T T"\n'
        + "\n".join(lines) + "\n")
    # Idealised D6h benzene (textbook C-C 1.39 A, C-H 1.09 A), plane tilted out of xy.
    ang = np.radians(np.arange(6) * 60.0)
    ring = np.stack([np.cos(ang), np.sin(ang), np.zeros(6)], axis=1)
    pts = np.concatenate([ring * 1.39, ring * (1.39 + 1.09)])
    tilt = np.radians(35.0)
    rot = np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]])
    pts = pts @ rot.T + np.array([1.0, 2.0, 3.0])
    body = "\n".join(f"{s} {x:.5f} {y:.5f} {z:.5f}"
                     for s, (x, y, z) in zip(["C"] * 6 + ["H"] * 6, pts))
    (HERE / "benzene.xyz").write_text("12\nbenzene, idealised D6h, synthetic\n" + body + "\n")


# --------------------------------------------------------------------------- #
# Synthetic instrument exports
# --------------------------------------------------------------------------- #

CU_KA1 = 1.540562


def nacl_pattern() -> tuple[np.ndarray, np.ndarray]:
    """Synthetic Cu Kα1 pattern of NaCl: allowed fcc reflections, Gaussian peaks."""
    a = 5.6402
    tt = np.round(np.arange(20.0, 80.0001, 0.04), 4)
    y = 120.0 + 0.4 * (80 - tt)
    rel = {(1, 1, 1): 13, (2, 0, 0): 100, (2, 2, 0): 55, (3, 1, 1): 2, (2, 2, 2): 15,
           (4, 0, 0): 6, (3, 3, 1): 1, (4, 2, 0): 11}
    for (h, k, m), inten in rel.items():
        d = a / np.sqrt(h * h + k * k + m * m)
        pos = 2 * np.degrees(np.arcsin(CU_KA1 / (2 * d)))
        y = y + 40.0 * inten * np.exp(-0.5 * ((tt - pos) / 0.05) ** 2)
    rng = np.random.default_rng(7)
    return tt, np.round(rng.poisson(y).astype(float), 0)


def write_patterns() -> None:
    tt, y = nacl_pattern()
    head = ("# SYNTHETIC powder pattern of NaCl (a = 5.6402 A), not measured data\n"
            f"# Radiation: Cu K-alpha1, wavelength = {CU_KA1} A\n")
    (HERE / "NaCl_CuKa.xy").write_text(
        head + "2theta intensity\n" + "".join(f"{a:.2f} {b:.0f}\n" for a, b in zip(tt, y)))
    (HERE / "NaCl_CuKa.xye").write_text(
        "".join(f"{a:10.4f} {b:12.2f} {np.sqrt(max(b, 1)):10.3f}\n" for a, b in zip(tt, y)))
    q = 4 * np.pi * np.sin(np.radians(tt / 2)) / CU_KA1
    (HERE / "NaCl_q.csv").write_text(
        "# SYNTHETIC NaCl pattern on a Q axis\nQ (1/A),Intensity,ESD\n"
        + "".join(f"{a:.5f},{b:.0f},{np.sqrt(max(b, 1)):.3f}\n" for a, b in zip(q, y)))


POLYSTYRENE_BANDS = [(3026, 0.35, 8), (2924, 0.45, 12), (1601, 0.30, 5), (1493, 0.55, 5),
                     (1452, 0.60, 6), (1028, 0.25, 5), (757, 0.70, 6), (698, 0.85, 6)]


def ir_spectrum() -> tuple[np.ndarray, np.ndarray]:
    """Synthetic transmittance spectrum with bands at polystyrene positions (cm-1)."""
    x = np.arange(4000.0, 599.0, -2.0)
    absorb = np.zeros_like(x)
    for pos, depth, width in POLYSTYRENE_BANDS:
        absorb += depth * np.exp(-0.5 * ((x - pos) / width) ** 2)
    return x, np.round(np.exp(-absorb) * 1e4) / 1e4


_SQZ_POS, _SQZ_NEG = "@ABCDEFGHI", "@abcdefghi"
_DIF_POS, _DIF_NEG = "%JKLMNOPQR", "%jklmnopqr"
_DUP = "STUVWXYZs"


def _sqz(v: int) -> str:
    s = str(abs(v))
    return (_SQZ_NEG if v < 0 else _SQZ_POS)[int(s[0])] + s[1:]


def _dif(v: int) -> str:
    s = str(abs(v))
    return (_DIF_NEG if v < 0 else _DIF_POS)[int(s[0])] + s[1:]


def _dup(count: int) -> str:
    s = str(count)
    return _DUP[int(s[0]) - 1] + s[1:]


def difdup_lines(xs: np.ndarray, ys: np.ndarray, per_line: int = 10) -> list[str]:
    """ASDF DIFDUP lines. Each line repeats the previous line's last Y (the DIF Y check), and a
    final X/Y pair closes the table, as JCAMP-DX 4.24 writers do."""
    out = []
    n, s = len(ys), 0
    while True:
        e = min(s + per_line, n - 1)
        chunk = ys[s:e + 1]
        body = _sqz(int(chunk[0]))
        diffs = [int(b - a) for a, b in itertools.pairwise(chunk)]
        k = 0
        while k < len(diffs):
            run = 1
            while k + run < len(diffs) and diffs[k + run] == diffs[k]:
                run += 1
            body += _dif(diffs[k]) + (_dup(run) if run > 1 else "")
            k += run
        out.append(f"{int(xs[s])}{body}")
        if e == n - 1:
            break
        s = e
    out.append(f"{int(xs[n - 1])}{_sqz(int(ys[n - 1]))}")
    return out


def write_jcamp() -> None:
    x, t = ir_spectrum()
    yfac = 1e-4
    head = ("##TITLE=Polystyrene film, SYNTHETIC transmittance spectrum\n"
            "##JCAMP-DX=4.24\n##DATA TYPE=INFRARED SPECTRUM\n##ORIGIN=mintmatter test fixture\n"
            "##OWNER=public domain\n##XUNITS=1/CM\n##YUNITS=TRANSMITTANCE\n"
            f"##XFACTOR=1.0\n##YFACTOR={yfac}\n##FIRSTX={x[0]:.1f}\n##LASTX={x[-1]:.1f}\n"
            f"##DELTAX={x[1] - x[0]:.1f}\n##NPOINTS={len(x)}\n##FIRSTY={t[0]}\n")
    yi = np.round(t / yfac).astype(int)
    affn = []
    for i in range(0, len(x), 8):
        affn.append(f"{int(x[i])} " + " ".join(str(v) for v in yi[i:i + 8]))
    (HERE / "polystyrene_affn.jdx").write_text(
        head + "##XYDATA=(X++(Y..Y))\n" + "\n".join(affn) + "\n##END=\n")
    (HERE / "polystyrene_difdup.jdx").write_text(
        head + "##XYDATA=(X++(Y..Y))\n$$ DIFDUP compressed\n"
        + "\n".join(difdup_lines(x, yi)) + "\n##END=\n")
    peaks = " ".join(f"{p},{d:.2f}" for p, d, _ in POLYSTYRENE_BANDS)
    (HERE / "polystyrene_peaks.jdx").write_text(
        "##TITLE=Polystyrene band positions (SYNTHETIC absorbance peak table)\n##JCAMP-DX=5.01\n"
        "##DATA TYPE=INFRARED PEAK TABLE\n##XUNITS=1/CM\n##YUNITS=ABSORBANCE\n"
        f"##NPOINTS={len(POLYSTYRENE_BANDS)}\n##PEAK TABLE=(XY..XY)\n{peaks}\n##END=\n")


def _cv(n_cycles: int = 2, n: int = 200) -> tuple[np.ndarray, ...]:
    """Synthetic CV, 50 mV/s between -0.2 and 0.6 V: capacitive box plus a redox couple at
    E1/2 = 0.20 V (anodic peak 0.23 V, cathodic 0.17 V). Current in mA."""
    up = np.linspace(-0.2, 0.6, n // 2, endpoint=False)
    down = np.linspace(0.6, -0.2, n // 2, endpoint=False)
    e1 = np.concatenate([up, down])
    sweep = np.concatenate([np.ones(n // 2), -np.ones(n // 2)])
    i1 = 0.02 * sweep + np.where(sweep > 0, 0.5 * np.exp(-0.5 * ((e1 - 0.23) / 0.04) ** 2),
                                 -0.5 * np.exp(-0.5 * ((e1 - 0.17) / 0.04) ** 2))
    e = np.tile(e1, n_cycles)
    i = np.tile(i1, n_cycles)
    t = np.arange(len(e)) * (0.8 / (n // 2)) / 0.05
    cyc = np.repeat(np.arange(1, n_cycles + 1), n)
    return t, e, i, cyc


def write_biologic() -> None:
    t, e, i, cyc = _cv()
    cols = ["mode", "ox/red", "error", "control changes", "counter inc.", "time/s",
            "control/V", "Ewe/V", "<I>/mA", "cycle number", "(Q-Qo)/C", "I Range", "P/W"]
    hdr = ["EC-Lab ASCII FILE", "", "", "Cyclic Voltammetry", "",
           "Run on channel : 1", "Electrode material : glassy carbon",
           "Electrolyte : 0.1 M KCl, 1 mM ferrocyanide (SYNTHETIC data)",
           "Reference electrode : Ag/AgCl (3 M KCl)", "dE/dt = 50.000 mV/s", ""]
    nhead = len(hdr) + 1
    hdr[1] = f"Nb header lines : {nhead}"
    q = np.cumsum(i) * 0.08 * 1e-3

    def c(v: float) -> str:  # French-locale export: decimal comma
        return f"{v:.7E}".replace(".", ",")

    rows = [
        "\t".join(["2", "1" if i[k] > 0 else "0", "0", "0", "0", c(t[k]), c(e[k]), c(e[k]),
                   c(i[k]), c(cyc[k]), c(q[k]), "41", c(e[k] * i[k] * 1e-3)])
        for k in range(len(t))
    ]
    (HERE / "cv_biologic.mpt").write_text(
        "\n".join(hdr) + "\n" + "\t".join(cols) + "\t\n" + "\t\n".join(rows) + "\t\n",
        encoding="latin-1")

    # GCPL: 2 cycles at 1 mA between 3.0 and 4.2 V, synthetic linear-ish profile.
    n = 60
    rows = []
    tt = 0.0
    hdr = ["EC-Lab ASCII FILE", "Nb header lines : 6", "",
           "Galvanostatic Cycling with Potential Limitation", "",
           ]
    for cyc_n in range(2):
        for k in range(n):
            frac = k / (n - 1)
            tt += 60.0
            rows.append(f"1\t1\t{tt:.3f}\t{3.0 + 1.2 * frac ** 0.8:.5f}\t1.000\t{cyc_n}"
                        f"\t{frac * 0.98:.5f}")
        for k in range(n):
            frac = k / (n - 1)
            tt += 60.0
            rows.append(f"1\t0\t{tt:.3f}\t{4.2 - 1.2 * frac ** 1.2:.5f}\t-1.000\t{cyc_n}"
                        f"\t{frac * 0.97:.5f}")
    cols = "mode\tox/red\ttime/s\tEwe/V\tI/mA\tcycle number\tQ charge/discharge/mA.h"
    (HERE / "gcpl_biologic.mpt").write_text("\n".join(hdr) + "\n" + cols + "\n"
                                            + "\n".join(rows) + "\n", encoding="latin-1")

    f, zr, zi = randles()
    hdr = ["EC-Lab ASCII FILE", "Nb header lines : 6", "",
           "Potentio Electrochemical Impedance Spectroscopy", ""]
    cols = "freq/Hz\tRe(Z)/Ohm\t-Im(Z)/Ohm\t|Z|/Ohm\tPhase(Z)/deg\ttime/s\t<Ewe>/V\tcycle number"
    rows = [f"{f[k]:.6E}\t{zr[k]:.6E}\t{-zi[k]:.6E}\t{abs(complex(zr[k], zi[k])):.6E}"
            f"\t{np.degrees(np.arctan2(zi[k], zr[k])):.4f}\t{k * 2.0:.3f}\t0.25\t0"
            for k in range(len(f))]
    (HERE / "peis_biologic.mpt").write_text("\n".join(hdr) + "\n" + cols + "\n"
                                            + "\n".join(rows) + "\n", encoding="latin-1")


RS, RCT, CDL = 10.0, 50.0, 20e-6  # Ω, Ω, F


def randles() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Randles cell Z = Rs + Rct / (1 + jωRctCdl), 1 MHz to 0.1 Hz, 7 points per decade."""
    f = np.logspace(6, -1, 50)
    z = RS + RCT / (1 + 1j * 2 * np.pi * f * RCT * CDL)
    return f, z.real, z.imag


def write_gamry() -> None:
    t, e, i, cyc = _cv()
    head = ("EXPLAIN\nTAG\tCV\nTITLE\tLABEL\tCyclic Voltammetry\tTest &Identifier\n"
            "DATE\tLABEL\t11/29/2026\tDate\nTIME\tLABEL\t10:00:00\tTime\n"
            "NOTES\tNOTES\t1\t&Notes...\n\tSYNTHETIC data written as a reader fixture\n"
            "PSTAT\tPSTAT\tREF600-00000\tPotentiostat\n"
            "SCANRATE\tQUANT\t5.00000E+001\tScan Rate (mV/s)\n"
            "AREA\tQUANT\t1.00000E+000\tSample &Area (cm^2)\n")
    body = ""
    for c in (1, 2):
        sel = cyc == c
        body += (f"CURVE{c}\tTABLE\t{sel.sum()}\n"
                 "\tPt\tT\tVf\tIm\tVu\tSig\tAch\tIERange\tOver\tCycle\n"
                 "\t#\ts\tV vs. Ref.\tA\tV\tV\tV\t#\tbits\t#\n")
        for k, (tk, ek, ik) in enumerate(zip(t[sel], e[sel], i[sel])):
            body += (f"\t{k}\t{tk:.5E}\t{ek:.6E}\t{ik * 1e-3:.6E}\t0.000000E+000\t{ek:.6E}"
                     f"\t0.000000E+000\t8\t...........\t{c - 1}\n")
    (HERE / "cv_gamry.DTA").write_text(head + body, encoding="latin-1")

    f, zr, zi = randles()
    body = ("ZCURVE\tTABLE\n\tPt\tTime\tFreq\tZreal\tZimag\tZsig\tZmod\tZphz\tIdc\tVdc\tIERange\n"
            "\t#\ts\tHz\tohm\tohm\tV\tohm\t°\tA\tV\t#\n")
    for k in range(len(f)):
        body += (f"\t{k}\t{k * 2}\t{f[k]:.6E}\t{zr[k]:.6E}\t{zi[k]:.6E}\t1.000000E+000"
                 f"\t{abs(complex(zr[k], zi[k])):.6E}\t{np.degrees(np.arctan2(zi[k], zr[k])):.4f}"
                 "\t1.0E-009\t2.5E-001\t5\n")
    (HERE / "eis_gamry.DTA").write_text(
        "EXPLAIN\nTAG\tEISPOT\nTITLE\tLABEL\tPotentiostatic EIS\tTest &Identifier\n" + body,
        encoding="latin-1")


def write_tiffs() -> None:
    from PIL import Image as PILImage
    from PIL.TiffImagePlugin import ImageFileDirectory_v2

    _, xx = np.mgrid[0:64, 0:48]
    # SYNTHETIC lattice fringes, 0.05 nm pixels: period 0.282 nm (NaCl 200) along x.
    fringes = 30000 + 20000 * np.cos(2 * np.pi * xx * 0.05 / 0.282)
    img = PILImage.fromarray(fringes.astype(np.uint16))

    ifd = ImageFileDirectory_v2()
    ifd[270] = "ImageJ=1.54f\nunit=nm\nspacing=1.0\n"
    ifd[282] = 20.0  # pixels per nm
    ifd[283] = 20.0
    ifd[296] = 1
    img.save(HERE / "fringes_imagej.tif", tiffinfo=ifd)

    ifd = ImageFileDirectory_v2()
    ifd[282] = 1e7 / 2.5  # pixels per cm -> 2.5 nm per pixel
    ifd[283] = 1e7 / 2.5
    ifd[296] = 3
    ifd[270] = "SYNTHETIC SEM-style image with resolution tags in pixels per centimetre"
    img.save(HERE / "fringes_cm.tif", tiffinfo=ifd)

    img8 = PILImage.fromarray((fringes / 256).astype(np.uint8))
    img8.save(HERE / "photo_72dpi.tif", dpi=(72, 72))


def main() -> None:
    write_cifs()
    write_poscar_xyz()
    write_patterns()
    write_jcamp()
    write_biologic()
    write_gamry()
    write_tiffs()


if __name__ == "__main__":
    main()
