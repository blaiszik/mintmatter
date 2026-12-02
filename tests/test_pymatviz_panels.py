"""Tests for pymatviz-inspired panels: split-tile periodic_table, chem_pot, brillouin_zone."""

from __future__ import annotations

import json
import math
import re

import mintfig as mint
import numpy as np
import pytest
from mintfig.specs import JOURNALS

import mintmatter as mm
from mintmatter.brillouin import brillouin_zone
from mintmatter.chem_pot import chem_pot
from mintmatter.cumulative import cumulative_error
from mintmatter.periodic import periodic_table
from mintmatter.symmetry import CENTROSYMMETRIC, spacegroup_bar

LAYOUT_RULES = {"font_sizes", "text_overlaps"}
_MATH = re.compile(r"(?<!\\)\$.*?(?<!\\)\$")


def _rules(exp: mint.Explanation) -> set[str]:
    return {str(i.get("rule")) for i in [*exp.issues, *exp.advisories]}


def _drawn_texts(fig) -> list[str]:
    from matplotlib.text import Text

    return [t.get_text() for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]


def _assert_no_raw_markup(exp: mint.Explanation) -> None:
    for text in _drawn_texts(exp.fig):
        shown = _MATH.sub("", text).replace(r"\$", "$")
        assert not re.search(r"[A-Za-z0-9)][_^]", shown), f"raw markup drawn: {text!r}"
    surfaces = [
        exp.alt_text,
        exp.to_text(),
        *exp.panels["a"].facts,
        str(exp.summary()["deliver"]["caption"]),
        *(f.sentence() for f in mm.facts(exp)["a"]),
    ]
    for text in surfaces:
        assert "$" not in text and not re.search(r"[A-Za-z0-9)][_^]", text), f"raw markup in surface: {text!r}"


# =========================================================================== #
# 1. Split-tile periodic_table
# =========================================================================== #

_SPLIT2_VALUES = {
    "Li": (11.0, 12.5),
    "Be": (130.0, 126.0),
    "B": (320.0, 305.0),
    "C": (442.0, 428.0),
    "Al": (76.0, 79.0),
    "Si": (100.0, 96.0),
    "Ti": (110.0, 114.0),
    "Fe": (170.0, 185.0),
    "Co": (180.0, 178.0),
    "Ni": (180.0, 175.0),
    "Cu": (140.0, 136.0),
    "Mo": (230.0, 240.0),
    "W": (310.0, 285.0),
    "Os": (462.0, 410.0),  # largest diff = 52.0
    "Pt": (230.0, 224.0),
    "Au": (180.0, 172.0),
    "La": (28.0, None),  # partial missing sub-tile
}

_SPLIT4_VALUES = {
    "Li": (11.0, 12.0, 10.5, 11.5),
    "Al": (76.0, 78.0, 74.0, 79.0),
    "Si": (100.0, 98.0, 104.0, 95.0),
    "Ti": (110.0, 115.0, 108.0, 112.0),
    "Fe": (170.0, 185.0, 162.0, 178.0),
    "Co": (180.0, 175.0, 182.0, 179.0),
    "Ni": (180.0, 174.0, 176.0, 181.0),
    "Cu": (140.0, 138.0, 135.0, 141.0),
    "W": (310.0, 295.0, 302.0, 290.0),
    "Os": (462.0, 420.0, 450.0, 400.0),  # largest spread = 62.0
    "Au": (180.0, 175.0, None, 172.0),
}


def test_periodic_split2_facts_and_roundtrip() -> None:
    panel = periodic_table(
        _SPLIT2_VALUES,
        label="Bulk modulus K",
        unit="GPa",
        split_labels=("DFT", "MLIP"),
        highlight=["Os", "Fe"],
        title="DFT vs MLIP elemental bulk modulus",
    )
    assert panel.kind == "matter.periodic_table"
    facts = panel.matter_facts
    by_q = {}
    for f in facts:
        by_q.setdefault(f.quantity, []).append(f)

    assert by_q["elements_covered"][0].value == len(_SPLIT2_VALUES)
    # Per-series counts: DFT has 17, MLIP has 16 (La is None)
    series_counts = {f.item.split(" (")[0]: f.value for f in by_q["elements_covered"][1:]}
    assert series_counts == {"DFT": 17, "MLIP": 16}

    # Per-series max: DFT Os=462, MLIP C=428
    max_by_item = {f.item: f.value for f in by_q["maximum"]}
    assert any(k.startswith("Os (DFT") and v == pytest.approx(462.0) for k, v in max_by_item.items())
    assert any(k.startswith("C (MLIP") and v == pytest.approx(428.0) for k, v in max_by_item.items())

    # Largest inter-split difference: Os (462 - 410 = 52)
    diff_fact = by_q["largest_split_difference"][0]
    assert diff_fact.item.startswith("Os (")
    assert diff_fact.value == pytest.approx(52.0)
    assert panel.matter_data["split_mode"] == 2
    assert panel.matter_data["split_labels"] == ["DFT", "MLIP"]

    exp = mint.explain("DFT and MLIP agree within 52 GPa across the table", panel)
    spec = json.loads(json.dumps(exp.to_spec()))
    reloaded = mint.load(spec)
    assert reloaded.panels["a"].to_spec() == panel.to_spec()


def test_periodic_split4_facts_and_roundtrip() -> None:
    panel = periodic_table(
        _SPLIT4_VALUES,
        label="Bulk modulus K",
        unit="GPa",
        split_labels=("PBE", "r2SCAN", "MACE", "CHGNet"),
        highlight=["Os"],
        title="Four-way bulk modulus comparison",
    )
    by_q = {}
    for f in panel.matter_facts:
        by_q.setdefault(f.quantity, []).append(f)

    assert by_q["elements_covered"][0].value == len(_SPLIT4_VALUES)
    assert len(by_q["maximum"]) == 4
    assert len(by_q["minimum"]) == 4
    diff_fact = by_q["largest_split_difference"][0]
    assert diff_fact.item.startswith("Os (")
    assert diff_fact.value == pytest.approx(62.0)
    assert panel.matter_data["split_mode"] == 4

    exp = mint.explain("Four methods show largest spread on Os", panel)
    spec = json.loads(json.dumps(exp.to_spec()))
    reloaded = mint.load(spec)
    assert reloaded.panels["a"].to_spec() == panel.to_spec()


@pytest.mark.parametrize("split_n", [2, 4])
@pytest.mark.parametrize(
    ("journal", "width", "style"),
    [
        ("nature", "single", "mintfig"),
        ("nature", "double", "mintfig"),
        ("science", "single", "mintfig"),
        ("acs", "single", "mintfig"),
        ("nature", "single", "obsidian"),
    ],
)
def test_periodic_split_ships_across_targets(split_n: int, journal: str, width: str, style: str) -> None:
    if journal not in JOURNALS:
        pytest.skip(f"journal {journal!r} not registered")
    if split_n == 2:
        panel = periodic_table(_SPLIT2_VALUES, label="Bulk modulus K", unit="GPa", split_labels=("DFT", "MLIP"), highlight=["Os"])
    else:
        panel = periodic_table(
            _SPLIT4_VALUES, label="Bulk modulus K", unit="GPa", split_labels=("PBE", "r2SCAN", "MACE", "CHGNet"), highlight=["Os"]
        )
    exp = mint.explain("Elemental property comparison", panel, target=journal, width=width, style=style)
    assert exp.ship, exp.issues
    assert not (_rules(exp) & LAYOUT_RULES), exp.issues
    if journal == "nature" and width == "single" and style == "mintfig":
        _assert_no_raw_markup(exp)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"values": {"Fe": (10.0, 20.0, 30.0)}},  # length 3 unsupported
        {"values": {"Fe": 10.0, "Co": (20.0, 25.0)}},  # mixed scalar & split
        {"values": {"Fe": (10.0, 20.0), "Co": (1, 2, 3, 4)}},  # mixed 2 and 4
        {"values": {"Fe": 10.0}, "split_labels": ("A", "B")},  # split_labels on scalar
        {"values": {"Fe": (10.0, 20.0)}, "split_labels": ("A", "B", "C")},  # wrong count
        {"values": {"Fe": (10.0, 20.0)}, "split_labels": ("A", "")},  # empty label
        {"values": {"Fe": (math.nan, None)}},  # all missing
    ],
)
def test_periodic_split_bad_inputs(kwargs: dict) -> None:
    with pytest.raises(mint.ExplainError) as info:
        periodic_table(**kwargs)
    assert info.value.fix_hint.strip()


# =========================================================================== #
# 2. matter.chem_pot
# =========================================================================== #


def test_chem_pot_facts_and_roundtrip() -> None:
    kw = chem_pot.example()
    panel = chem_pot(**kw)
    assert panel.kind == "matter.chem_pot"
    assert "matter.chem_pot" in mm.matter_kinds()

    facts = panel.matter_facts
    by_q = {}
    for f in facts:
        by_q.setdefault(f.quantity, []).append(f)

    assert by_q["n_phases"][0].value == 6
    areas = {f.item: f.value for f in by_q["stability_area"]}
    assert areas["LiCoO2"] == pytest.approx(1.79, abs=1e-3)
    assert areas["Co3O4"] == pytest.approx(0.96, abs=1e-3)
    assert areas["CoO"] == pytest.approx(2.16, abs=1e-3)
    assert areas["Li2O2"] == pytest.approx(2.40, abs=1e-3)
    assert sum(areas.values()) == pytest.approx(18.0, abs=1e-2)

    assert by_q["mu_a_min"][0].value == pytest.approx(-4.1)
    assert by_q["mu_a_max"][0].value == pytest.approx(-1.7)
    assert by_q["mu_b_min"][0].value == pytest.approx(-2.6)
    assert by_q["mu_b_max"][0].value == pytest.approx(0.0)

    exp = mint.explain("LiCoO2 occupies a 1.79 eV² chemical potential stability window", panel)
    spec = json.loads(json.dumps(exp.to_spec()))
    reloaded = mint.load(spec)
    assert reloaded.panels["a"].kind == "matter.chem_pot"
    assert reloaded.panels["a"].to_spec() == panel.to_spec()


def test_chem_pot_without_highlight_or_limits() -> None:
    panel = chem_pot(
        {
            "A": [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
            "AB2": [(1.0, 0.0), (2.0, 0.0), (2.0, 1.0), (1.0, 1.0)],
        }
    )
    assert panel.matter_data["limits"] == ((0.0, 2.0), (0.0, 1.0))
    assert panel.matter_data["areas"]["A"] == pytest.approx(1.0)
    assert panel.matter_data["areas"]["AB2"] == pytest.approx(1.0)
    exp = mint.explain("Two equal stability domains", panel, target="nature", width="single")
    assert exp.ship, exp.issues


@pytest.mark.parametrize(
    ("journal", "width", "style"),
    [
        ("nature", "single", "mintfig"),
        ("nature", "double", "mintfig"),
        ("science", "single", "mintfig"),
        ("acs", "single", "mintfig"),
        ("nature", "single", "obsidian"),
    ],
)
def test_chem_pot_ships_across_targets(journal: str, width: str, style: str) -> None:
    if journal not in JOURNALS:
        pytest.skip(f"journal {journal!r} not registered")
    panel = chem_pot(**chem_pot.example())
    exp = mint.explain("LiCoO2 stability window", panel, target=journal, width=width, style=style)
    assert exp.ship, exp.issues
    assert not (_rules(exp) & LAYOUT_RULES), exp.issues
    if journal == "nature" and width == "single" and style == "mintfig":
        _assert_no_raw_markup(exp)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"domains": {}},
        {"domains": "not a dict"},
        {"domains": {"": [(0, 0), (1, 0), (0, 1)]}},
        {"domains": {"A": [(0, 0), (1, 0)]}},  # fewer than 3 vertices
        {"domains": {"A": [(0, 0), (1, 1), (2, 2)]}},  # collinear / zero area
        {"domains": {"A": [(0, 0), (math.nan, 0), (0, 1)]}},  # non-finite
        {"domains": {"A": [(0, 0), (1, 0), (0, 1)]}, "highlight": "Missing"},
        {"domains": {"A": [(0, 0), (1, 0), (0, 1)]}, "limits": ((1.0, 0.0), (0.0, 1.0))},
        {"domains": {"A": [(0, 0), (1, 0), (0, 1)]}, "limits": (0.0, 1.0, 2.0)},
    ],
)
def test_chem_pot_bad_inputs(kwargs: dict) -> None:
    with pytest.raises(mint.ExplainError) as info:
        chem_pot(**kwargs)
    assert info.value.fix_hint.strip()


# =========================================================================== #
# 3. matter.brillouin_zone
# =========================================================================== #


def test_brillouin_fcc_example_facts_and_roundtrip() -> None:
    kw = brillouin_zone.example()
    panel = brillouin_zone(**kw)
    assert panel.kind == "matter.brillouin_zone"
    assert "matter.brillouin_zone" in mm.matter_kinds()

    a = 5.431
    # Primitive FCC reciprocal vectors: b_i = (2pi/a) * (-1, 1, 1) etc -> |b_i| = (2pi/a)*sqrt(3)
    expected_b = (2.0 * math.pi / a) * math.sqrt(3.0)
    expected_vol = (2.0 * math.pi) ** 3 / (a**3 / 4.0)

    by_q = {f.quantity: f for f in panel.matter_facts}
    assert by_q["bz_faces"].value == 14
    assert len(panel.matter_data["bz_vertices"]) == 24
    assert len(panel.matter_data["bz_edges"]) == 36
    assert by_q["b1_norm"].value == pytest.approx(expected_b, rel=1e-3)
    assert by_q["b2_norm"].value == pytest.approx(expected_b, rel=1e-3)
    assert by_q["b3_norm"].value == pytest.approx(expected_b, rel=1e-3)
    assert by_q["bz_volume"].value == pytest.approx(expected_vol, rel=1e-3)

    # Verify analytical k-path length for Γ-X-W-K-Γ-L on FCC
    # In units of (2pi/a): Γ=(0,0,0), X=(0,1,0), W=(0.5,1,0), K=(0.75,0.75,0), L=(0.5,0.5,0.5)
    scale = 2.0 * math.pi / a
    expected_path = scale * (
        1.0  # Γ -> X
        + 0.5  # X -> W
        + math.hypot(0.25, 0.25)  # W -> K
        + math.hypot(0.75, 0.75)  # K -> Γ
        + math.sqrt(0.75)  # Γ -> L
    )
    assert by_q["k_path_length"].value == pytest.approx(expected_path, rel=1e-3)

    exp = mint.explain("FCC Si Brillouin zone has 14 faces", panel)
    spec = json.loads(json.dumps(exp.to_spec()))
    reloaded = mint.load(spec)
    assert reloaded.panels["a"].kind == "matter.brillouin_zone"
    assert reloaded.panels["a"].to_spec() == panel.to_spec()


def test_brillouin_cubic_bcc_hexagonal_and_sheared() -> None:
    # 1. Simple cubic (a = 4.0 A): cube (6 faces, 8 vertices, 12 edges)
    sc = brillouin_zone(
        [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        k_path=[("Gamma", [0, 0, 0]), ("X", [0.5, 0, 0]), ("M", [0.5, 0.5, 0]), ("R", [0.5, 0.5, 0.5])],
    )
    sc_q = {f.quantity: f for f in sc.matter_facts}
    assert sc_q["bz_faces"].value == 6
    assert len(sc.matter_data["bz_vertices"]) == 8
    assert len(sc.matter_data["bz_edges"]) == 12
    assert sc.matter_data["k_labels"][0] == "Γ"
    assert sc_q["bz_volume"].value == pytest.approx((2.0 * math.pi / 4.0) ** 3, rel=1e-3)

    # 2. Primitive BCC (a = 3.0 A): rhombic dodecahedron (12 faces, 14 vertices, 24 edges)
    h = 1.5
    bcc = brillouin_zone(
        [[-h, h, h], [h, -h, h], [h, h, -h]],
        k_path=[("Γ", [0, 0, 0]), ("H", [0.5, -0.5, 0.5]), ("N", [0.0, 0.0, 0.5]), ("P", [0.25, 0.25, 0.25])],
    )
    bcc_q = {f.quantity: f for f in bcc.matter_facts}
    assert bcc_q["bz_faces"].value == 12
    assert len(bcc.matter_data["bz_vertices"]) == 14
    assert len(bcc.matter_data["bz_edges"]) == 24
    assert bcc_q["bz_volume"].value == pytest.approx(2.0 * (2.0 * math.pi / 3.0) ** 3, rel=1e-3)

    # 3. Hexagonal (a = 3.2 A, c = 5.2 A): hexagonal prism (8 faces, 12 vertices, 18 edges)
    a_h, c_h = 3.2, 5.2
    hex_cell = [[a_h, 0.0, 0.0], [-0.5 * a_h, 0.5 * math.sqrt(3.0) * a_h, 0.0], [0.0, 0.0, c_h]]
    hx = brillouin_zone(
        hex_cell,
        k_path=[("Γ", [0, 0, 0]), ("M", [0.5, 0, 0]), ("K", [1 / 3, 1 / 3, 0]), ("A", [0, 0, 0.5])],
    )
    hx_q = {f.quantity: f for f in hx.matter_facts}
    assert hx_q["bz_faces"].value == 8
    assert len(hx.matter_data["bz_vertices"]) == 12
    assert len(hx.matter_data["bz_edges"]) == 18
    v_real = abs(float(np.linalg.det(hex_cell)))
    assert hx_q["bz_volume"].value == pytest.approx((2.0 * math.pi) ** 3 / v_real, rel=1e-3)

    # 4. Unimodularly sheared cubic cell (tests LLL basis reduction!)
    shear = np.array([[1, 2, 0], [0, 1, 1], [0, 0, 1]], dtype=float)
    sheared_cell = shear @ (4.0 * np.eye(3))
    sh = brillouin_zone(sheared_cell.tolist())
    sh_q = {f.quantity: f for f in sh.matter_facts}
    assert sh_q["bz_faces"].value == 6
    assert sh_q["bz_volume"].value == pytest.approx((2.0 * math.pi / 4.0) ** 3, rel=1e-3)

    # Verify all four render cleanly
    for panel in (sc, bcc, hx, sh):
        exp = mint.explain("Brillouin zone geometry", panel, target="nature", width="single")
        assert exp.ship, exp.issues


def test_brillouin_discontinuous_segments() -> None:
    cell = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]
    b = 2.0 * math.pi / 4.0
    k_path = [
        ("Γ", [0.0, 0.0, 0.0]),
        ("X", [0.5, 0.0, 0.0]),
        ("M", [0.5, 0.5, 0.0]),
        ("R", [0.5, 0.5, 0.5]),
    ]
    panel = brillouin_zone(cell, k_path=k_path, segments=[[0, 1], [2, 3]], show_axes=False)
    by_q = {f.quantity: f for f in panel.matter_facts}
    # Only Γ->X (0.5*b) + M->R (0.5*b) = 1.0*b (the X->M jump is excluded)
    assert by_q["k_path_length"].value == pytest.approx(b, rel=1e-3)
    exp = mint.explain("Discontinuous k-path segments", panel, target="nature", width="single")
    assert exp.ship, exp.issues


@pytest.mark.parametrize(
    ("journal", "width", "style"),
    [
        ("nature", "single", "mintfig"),
        ("nature", "double", "mintfig"),
        ("science", "single", "mintfig"),
        ("acs", "single", "mintfig"),
        ("nature", "single", "obsidian"),
    ],
)
def test_brillouin_ships_across_targets(journal: str, width: str, style: str) -> None:
    if journal not in JOURNALS:
        pytest.skip(f"journal {journal!r} not registered")
    panel = brillouin_zone(**brillouin_zone.example())
    exp = mint.explain("FCC Si Brillouin zone", panel, target=journal, width=width, style=style)
    assert exp.ship, exp.issues
    assert not (_rules(exp) & LAYOUT_RULES), exp.issues
    if journal == "nature" and width == "single" and style == "mintfig":
        _assert_no_raw_markup(exp)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"cell": [[1.0, 0.0], [0.0, 1.0]]},  # not 3x3
        {"cell": [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0]]},  # singular
        {"cell": [[math.nan, 0, 0], [0, 1, 0], [0, 0, 1]]},  # NaN
        {"cell": "not a cell"},
        {"cell": [[4, 0, 0], [0, 4, 0], [0, 0, 4]], "k_path": []},
        {"cell": [[4, 0, 0], [0, 4, 0], [0, 0, 4]], "k_path": [("Γ", [0, 0])]},  # 2D k-point
        {"cell": [[4, 0, 0], [0, 4, 0], [0, 0, 4]], "segments": [[0, 1]]},  # segments without k_path
        {"cell": [[4, 0, 0], [0, 4, 0], [0, 0, 4]], "k_path": [("Γ", [0, 0, 0]), ("X", [0.5, 0, 0])], "segments": [[0, 5]]},
        {"cell": [[4, 0, 0], [0, 4, 0], [0, 0, 4]], "view": (120.0, 30.0)},  # elev > 90
    ],
)
def test_brillouin_bad_inputs(kwargs: dict) -> None:
    with pytest.raises(mint.ExplainError) as info:
        brillouin_zone(**kwargs)
    assert info.value.fix_hint.strip()


# =========================================================================== #
# 4. Turn 2: brillouin_zone basis labels b1/b2/b3 across Bravais lattices
# =========================================================================== #


@pytest.mark.parametrize(
    ("name", "cell", "k_path"),
    [
        ("sc", [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]], [("Γ", [0, 0, 0]), ("X", [0.5, 0, 0]), ("M", [0.5, 0.5, 0]), ("R", [0.5, 0.5, 0.5])]),
        ("fcc", brillouin_zone.example()["cell"], brillouin_zone.example()["k_path"]),
        ("bcc", [[-1.5, 1.5, 1.5], [1.5, -1.5, 1.5], [1.5, 1.5, -1.5]], [("Γ", [0, 0, 0]), ("H", [0.5, -0.5, 0.5]), ("N", [0.0, 0.0, 0.5]), ("P", [0.25, 0.25, 0.25])]),
        ("hex", [[3.2, 0.0, 0.0], [-1.6, 1.6 * math.sqrt(3.0), 0.0], [0.0, 0.0, 5.2]], [("Γ", [0, 0, 0]), ("M", [0.5, 0, 0]), ("K", [1 / 3, 1 / 3, 0]), ("A", [0, 0, 0.5])]),
    ],
)
@pytest.mark.parametrize(("journal", "width"), [("nature", "single"), ("nature", "double"), ("science", "single")])
def test_brillouin_all_three_basis_labels_visible(name: str, cell: list, k_path: list, journal: str, width: str) -> None:
    panel = brillouin_zone(cell, k_path=k_path)
    exp = mint.explain(f"{name.upper()} first Brillouin zone shows all three reciprocal basis vectors", panel, target=journal, width=width)
    assert exp.ship, exp.issues
    assert not (_rules(exp) & LAYOUT_RULES), exp.issues
    texts = [t.get_text() for t in exp.axes["a"].texts]
    for idx in (1, 2, 3):
        assert any(f"{{{idx}}}" in tx for tx in texts), f"{name} {journal}/{width} missing b_{idx} in {texts}"


# =========================================================================== #
# 5. Turn 2: periodic_table histogram-in-tile mode (ptable_hists) + crosspanel
# =========================================================================== #

_HIST_VALUES = {
    "Li": [1.2, 1.4, 1.6, 1.8, 2.0, 2.1, 1.7],
    "C": [2.5, 3.0, 3.5, 4.0, 4.5, 5.0],
    "O": [0.5, 1.2, 2.0, 3.2, 4.4, 5.5, 5.8],  # widest IQR
    "Si": [1.0, 1.1, 1.2, 1.15, 1.05, 1.25],
    "Fe": [0.4, 0.6, 0.8, 1.0, 0.9, 0.7, None],
    "Co": [0.8, 1.0, 1.2, 1.1, 0.9, math.nan],
    "Ni": [0.5, 0.7, 0.8, 0.9, 1.1],
    "Cu": [0.3, 0.4, 0.5, 0.6, 0.5],
}


def test_periodic_hist_auto_facts_and_roundtrip() -> None:
    panel = periodic_table(
        _HIST_VALUES,
        label="Band gap E_g",
        unit="eV",
        fmt=".1f",
        bins=8,
        x_range=(0.0, 6.0),
        highlight=["O"],
        title="Elemental band-gap distributions",
    )
    assert panel.matter_data["tile_mode"] == "hist"
    by_q = {f.quantity: f for f in panel.matter_facts}

    all_nums = [v for seq in _HIST_VALUES.values() for v in seq if v is not None and not math.isnan(v)]
    expected_med = float(np.median(all_nums))
    q25, q75 = (float(x) for x in np.percentile(all_nums, [25.0, 75.0]))
    o_arr = np.asarray(_HIST_VALUES["O"], dtype=float)
    expected_o_iqr = float(np.percentile(o_arr, 75.0) - np.percentile(o_arr, 25.0))

    assert by_q["elements_covered"].value == len(_HIST_VALUES)
    assert by_q["global_median"].value == pytest.approx(expected_med, abs=1e-3)
    assert by_q["global_iqr"].value == pytest.approx(q75 - q25, abs=1e-3)
    assert by_q["widest_spread"].item.startswith("O ")
    assert by_q["widest_spread"].value == pytest.approx(expected_o_iqr, abs=1e-3)

    exp = mint.explain("Oxygen compounds span the widest band-gap distribution", panel)
    spec = json.loads(json.dumps(exp.to_spec()))
    reloaded = mint.load(spec)
    assert reloaded.panels["a"].to_spec() == panel.to_spec()


def test_periodic_hist_explicit_short_sequences() -> None:
    panel = periodic_table({"Fe": [1.0, 2.0, 3.0], "Co": [1.5, 2.5]}, tile_mode="hist", bins=4, label="E_g", unit="eV")
    assert panel.matter_data["tile_mode"] == "hist"
    exp = mint.explain("Explicit tile_mode=hist supports short sequences", panel, target="nature", width="single")
    assert exp.ship, exp.issues


@pytest.mark.parametrize(
    ("journal", "width", "style"),
    [
        ("nature", "single", "mintfig"),
        ("nature", "double", "mintfig"),
        ("science", "single", "mintfig"),
        ("acs", "single", "mintfig"),
        ("nature", "single", "obsidian"),
    ],
)
def test_periodic_hist_ships_across_targets(journal: str, width: str, style: str) -> None:
    if journal not in JOURNALS:
        pytest.skip(f"journal {journal!r} not registered")
    panel = periodic_table(_HIST_VALUES, label="Band gap E_g", unit="eV", fmt=".1f", bins=8, x_range=(0.0, 6.0), highlight=["O"])
    exp = mint.explain("Elemental band-gap distributions across the table", panel, target=journal, width=width, style=style)
    assert exp.ship, exp.issues
    assert not (_rules(exp) & LAYOUT_RULES), exp.issues
    if journal == "nature" and width == "single" and style == "mintfig":
        _assert_no_raw_markup(exp)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"values": _HIST_VALUES, "bins": 1},
        {"values": _HIST_VALUES, "bins": 100},
        {"values": _HIST_VALUES, "tile_mode": "invalid"},
        {"values": {"Fe": 170.0}, "x_range": (0.0, 500.0)},
        {"values": {"Fe": 170.0}, "tile_mode": "hist"},
        {"values": _HIST_VALUES, "split_labels": ("A", "B")},
        {"values": _HIST_VALUES, "tile_mode": "scalar"},
    ],
)
def test_periodic_hist_bad_inputs(kwargs: dict) -> None:
    with pytest.raises(mint.ExplainError) as info:
        periodic_table(**kwargs)
    assert info.value.fix_hint.strip()


def test_two_split_periodic_tables_no_cross_sample_false_positive() -> None:
    p_bulk = periodic_table(_SPLIT2_VALUES, label="Bulk modulus K", unit="GPa", split_labels=("DFT", "MLIP"))
    p_shear = periodic_table(
        {"Fe": (82.0, 85.0), "Os": (222.0, 200.0), "C": (535.0, 510.0), "Al": (26.0, 28.0)},
        label="Shear modulus G",
        unit="GPa",
        split_labels=("DFT", "MLIP"),
    )
    p_quad = periodic_table(_SPLIT4_VALUES, label="Bulk modulus K", unit="GPa", split_labels=("PBE", "r2SCAN", "MACE", "CHGNet"))

    for pair in ((p_bulk, p_shear), (p_bulk, p_quad)):
        exp = mm.render("Two split-tile periodic tables compare distinct series without conflict", *pair, journal="nature", columns="double")
        assert exp.ship, exp.issues
        audit = mm.check_matter(exp)
        rules = {i["rule"] for i in audit["issues"]}
        assert "matter_cross_sample_value" not in rules, audit["issues"]


# =========================================================================== #
# 6. Turn 2: matter.spacegroup_bar
# =========================================================================== #


def test_spacegroup_bar_facts_sequence_mapping_and_roundtrip() -> None:
    assert len(CENTROSYMMETRIC) == 92

    # 1. Exact sequence input (including HM symbol string and integer)
    seq = [225, 225, 225, "Fm-3m", 62, 62, 14, 1, 186]  # 9 structures: 4x 225 (centro), 2x 62 (centro), 1x 14 (centro), 1x 1 (non), 1x 186 (non)
    p_seq = spacegroup_bar(seq)
    by_q = {f.quantity: f for f in p_seq.matter_facts}
    assert p_seq.kind == "matter.spacegroup_bar"
    assert by_q["total_structures"].value == 9
    assert by_q["unique_spacegroups"].value == 5
    assert by_q["dominant_crystal_system"].value == "Cubic"
    assert by_q["dominant_system_share"].value == pytest.approx(44.4, abs=0.1)
    assert by_q["most_frequent_spacegroup"].value == 4
    assert "225" in by_q["most_frequent_spacegroup"].item
    # 7 of 9 are centrosymmetric (225x4, 62x2, 14x1) -> 77.8%
    assert by_q["centrosymmetric_fraction"].value == pytest.approx(77.8, abs=0.1)

    # 2. Example mapping round-trip
    kw = spacegroup_bar.example()
    p_map = spacegroup_bar(**kw)
    ex_q = {f.quantity: f for f in p_map.matter_facts}
    total_ex = sum(kw["spacegroups"].values())
    assert ex_q["total_structures"].value == total_ex
    assert ex_q["unique_spacegroups"].value == len(kw["spacegroups"])
    assert ex_q["most_frequent_spacegroup"].value == 112

    exp = mint.explain("Orthorhombic Pnma is the most populated space group in the dataset", p_map)
    spec = json.loads(json.dumps(exp.to_spec()))
    reloaded = mint.load(spec)
    assert reloaded.panels["a"].kind == "matter.spacegroup_bar"
    assert reloaded.panels["a"].to_spec() == p_map.to_spec()


@pytest.mark.parametrize("extra", [{}, {"top_n": 8}, {"log_y": True}])
@pytest.mark.parametrize(
    ("journal", "width", "style"),
    [
        ("nature", "single", "mintfig"),
        ("nature", "double", "mintfig"),
        ("science", "single", "mintfig"),
        ("acs", "single", "mintfig"),
        ("nature", "single", "obsidian"),
    ],
)
def test_spacegroup_bar_ships_across_targets(extra: dict, journal: str, width: str, style: str) -> None:
    if journal not in JOURNALS:
        pytest.skip(f"journal {journal!r} not registered")
    panel = spacegroup_bar(**{**spacegroup_bar.example(), **extra})
    exp = mint.explain("Orthorhombic and monoclinic symmetries dominate the dataset", panel, target=journal, width=width, style=style)
    assert exp.ship, exp.issues
    assert not (_rules(exp) & LAYOUT_RULES), exp.issues
    if not extra and journal == "nature" and width == "single" and style == "mintfig":
        _assert_no_raw_markup(exp)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"spacegroups": []},
        {"spacegroups": {}},
        {"spacegroups": "Fm-3m"},  # bare string, not sequence
        {"spacegroups": [0]},
        {"spacegroups": [231]},
        {"spacegroups": [True]},
        {"spacegroups": ["NotASpaceGroup"]},
        {"spacegroups": {225: -3}},
        {"spacegroups": {225: 0, 62: 0}},
        {"spacegroups": [225, 62], "top_n": 0},
        {"spacegroups": [225, 62], "top_n": 250},
        {"spacegroups": [225, 62], "annotate_top": -1},
    ],
)
def test_spacegroup_bar_bad_inputs(kwargs: dict) -> None:
    with pytest.raises(mint.ExplainError) as info:
        spacegroup_bar(**kwargs)
    assert info.value.fix_hint.strip()


# =========================================================================== #
# 7. Turn 3: spacegroup_bar all-7-systems coverage (Tri + Mono visible)
# =========================================================================== #


@pytest.mark.parametrize(("journal", "width", "style"), [("nature", "single", "mintfig"), ("nature", "double", "mintfig"), ("nature", "single", "obsidian")])
def test_spacegroup_bar_shows_all_seven_systems(journal: str, width: str, style: str) -> None:
    panel = spacegroup_bar(**spacegroup_bar.example())
    exp = mint.explain("All seven crystal systems are accounted for", panel, target=journal, width=width, style=style)
    assert exp.ship, exp.issues
    assert not (_rules(exp) & LAYOUT_RULES), exp.issues
    texts = [t.get_text() for t in exp.axes["a"].texts]
    joined = " ".join(texts)
    for token in ("Tri ", "Mono ", "Ortho", "Tetragonal", "Trigonal", "Hex", "Cubic"):
        assert token in joined, f"missing {token!r} in {texts}"
    # Sum of displayed integer percentages across all 7 crystal system headers ~ 100%
    pcts = [int(m) for tx in texts for m in re.findall(r"(\d+)%", tx)]
    assert len(pcts) == 7
    assert 98 <= sum(pcts) <= 102


# =========================================================================== #
# 8. Turn 3: periodic_table scatter-in-tile mode (ptable_scatter)
# =========================================================================== #

_SCATTER_TUPLE_VALUES = {
    "Si": ([1.0, 2.0, 3.0, 4.0, 5.0], [1.02, 1.98, 3.01, 3.99, 5.01]),  # r ~ 1.000
    "Fe": ([1.0, 2.0, 3.0, 4.0, 5.0], [1.2, 2.1, 2.8, 4.2, 4.7]),
    "Mn": ([1.0, 2.0, 3.0, 4.0, 5.0], [2.4, 1.8, 3.6, 2.9, 4.1]),  # weakest r
    "O": ([0.5, 1.5, 2.5, 3.5, 4.5], [0.6, 1.4, 2.6, 3.4, 4.6]),
    "Li": ([0.8, 1.6, 2.4, 3.2], [0.85, 1.55, 2.45, 3.15]),
}

_SCATTER_PAIR_VALUES = {
    "Si": [(1.0, 1.02), (2.0, 1.98), (3.0, 3.01), (4.0, 3.99)],
    "Fe": [(1.0, 1.3), (2.0, 2.1), (3.0, 2.7), (4.0, 4.2)],
    "O": [(1.0, 1.1), (2.0, 1.9), (3.0, 3.2), (4.0, 3.8)],
}


def test_periodic_scatter_auto_facts_and_roundtrip() -> None:
    panel = periodic_table(
        _SCATTER_TUPLE_VALUES,
        label="Formation energy",
        unit="eV/atom",
        fmt=".1f",
        x_range=(0.0, 5.5),
        y_range=(0.0, 5.5),
        x_label="DFT",
        y_label="MLIP",
        parity_line=True,
        highlight=["Si", "Mn"],
        title="Elemental MLIP vs DFT parity scatter",
    )
    assert panel.matter_data["tile_mode"] == "scatter"
    by_q = {f.quantity: f for f in panel.matter_facts}
    all_x = np.concatenate([np.asarray(v[0], float) for v in _SCATTER_TUPLE_VALUES.values()])
    all_y = np.concatenate([np.asarray(v[1], float) for v in _SCATTER_TUPLE_VALUES.values()])
    expected_r = float(np.corrcoef(all_x, all_y)[0, 1])
    expected_mae = float(np.mean(np.abs(all_y - all_x)))

    assert by_q["elements_covered"].value == len(_SCATTER_TUPLE_VALUES)
    assert by_q["total_points"].value == len(all_x)
    assert by_q["global_pearson_r"].value == pytest.approx(expected_r, abs=1e-3)
    assert by_q["global_mae"].value == pytest.approx(expected_mae, abs=1e-3)
    assert by_q["strongest_correlation"].item.startswith("Si")
    assert by_q["weakest_correlation"].item.startswith("Mn")

    exp = mint.explain("Silicon shows the tightest MLIP parity correlation", panel)
    spec = json.loads(json.dumps(exp.to_spec()))
    reloaded = mint.load(spec)
    assert reloaded.panels["a"].to_spec() == panel.to_spec()


def test_periodic_scatter_pair_list_input() -> None:
    panel = periodic_table(_SCATTER_PAIR_VALUES, label="Energy", unit="eV", parity_line=True)
    assert panel.matter_data["tile_mode"] == "scatter"
    assert panel.matter_data["scatter_stats"]["total_points"] == 12
    exp = mint.explain("Pair-list scatter input renders cleanly", panel, target="nature", width="single")
    assert exp.ship, exp.issues


@pytest.mark.parametrize(
    ("journal", "width", "style"),
    [
        ("nature", "single", "mintfig"),
        ("nature", "double", "mintfig"),
        ("science", "single", "mintfig"),
        ("acs", "single", "mintfig"),
        ("nature", "single", "obsidian"),
    ],
)
def test_periodic_scatter_ships_across_targets(journal: str, width: str, style: str) -> None:
    if journal not in JOURNALS:
        pytest.skip(f"journal {journal!r} not registered")
    panel = periodic_table(
        _SCATTER_TUPLE_VALUES,
        label="Formation energy",
        unit="eV/atom",
        fmt=".1f",
        x_label="DFT",
        y_label="MLIP",
        parity_line=True,
        highlight=["Si", "Mn"],
    )
    exp = mint.explain("Elemental MLIP parity scatter across the table", panel, target=journal, width=width, style=style)
    assert exp.ship, exp.issues
    assert not (_rules(exp) & LAYOUT_RULES), exp.issues
    if journal == "nature" and width == "single" and style == "mintfig":
        _assert_no_raw_markup(exp)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"values": {"Fe": ([1.0, 2.0], [1.0])}},  # mismatched x/y length
        {"values": {"Fe": 170.0}, "parity_line": True},  # scatter option on scalar
        {"values": {"Fe": 170.0}, "y_range": (0.0, 10.0)},  # scatter option on scalar
        {"values": {"Fe": 170.0}, "tile_mode": "scatter"},  # scalar under tile_mode=scatter
        {"values": _SCATTER_TUPLE_VALUES, "tile_mode": "hist"},  # nested under hist
        {"values": {"Fe": ([1.0, 2.0], [1.0, 2.0]), "Co": [1.0, 2.0, 3.0]}},  # mixed scatter & flat
    ],
)
def test_periodic_scatter_bad_inputs(kwargs: dict) -> None:
    with pytest.raises(mint.ExplainError) as info:
        periodic_table(**kwargs)
    assert info.value.fix_hint.strip()


# =========================================================================== #
# 9. Turn 3: matter.cumulative_error
# =========================================================================== #


def test_cumulative_error_facts_sequence_mapping_and_roundtrip() -> None:
    # Exact hand-checked two-model mapping
    errs = {
        "FastMLIP": [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10],
        "Baseline": [0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20],
    }
    panel = cumulative_error(errs, unit="eV/atom", threshold=0.05, threshold_label="50 meV/atom", highlight="FastMLIP")
    assert panel.kind == "matter.cumulative_error"
    by_qi = {(f.quantity, f.item): f for f in panel.matter_facts}
    assert by_qi[("best_model", None)].value == "FastMLIP"
    assert by_qi[("mae", "FastMLIP")].value == pytest.approx(0.055, abs=1e-4)
    assert by_qi[("mae", "Baseline")].value == pytest.approx(0.110, abs=1e-4)
    assert by_qi[("median_error", "FastMLIP")].value == pytest.approx(0.055, abs=1e-4)
    assert by_qi[("p90_error", "FastMLIP")].value == pytest.approx(0.091, abs=1e-3)
    assert by_qi[("p95_error", "FastMLIP")].value == pytest.approx(0.0955, abs=1e-3)
    assert by_qi[("fraction_within_threshold", "FastMLIP")].value == pytest.approx(50.0, abs=0.1)
    assert by_qi[("fraction_within_threshold", "Baseline")].value == pytest.approx(20.0, abs=0.1)

    # Single 1D sequence input + signed residuals
    p_single = cumulative_error([-0.04, -0.02, 0.0, 0.01, 0.03, 0.05], absolute=False)
    assert p_single.matter_data["absolute"] is False
    exp_s = mint.explain("Signed residuals are centred near zero", p_single, target="nature", width="single")
    assert exp_s.ship, exp_s.issues

    # Example C7 JSON round-trip
    ex_panel = cumulative_error(**cumulative_error.example())
    exp = mint.explain("MACE reaches chemical accuracy on the largest share of predictions", ex_panel)
    spec = json.loads(json.dumps(exp.to_spec()))
    reloaded = mint.load(spec)
    assert reloaded.panels["a"].kind == "matter.cumulative_error"
    assert reloaded.panels["a"].to_spec() == ex_panel.to_spec()


@pytest.mark.parametrize("extra", [{}, {"log_x": True}])
@pytest.mark.parametrize(
    ("journal", "width", "style"),
    [
        ("nature", "single", "mintfig"),
        ("nature", "double", "mintfig"),
        ("science", "single", "mintfig"),
        ("acs", "single", "mintfig"),
        ("nature", "single", "obsidian"),
    ],
)
def test_cumulative_error_ships_across_targets(extra: dict, journal: str, width: str, style: str) -> None:
    if journal not in JOURNALS:
        pytest.skip(f"journal {journal!r} not registered")
    panel = cumulative_error(**{**cumulative_error.example(), **extra})
    exp = mint.explain("MACE reaches 1 kcal/mol on most structures", panel, target=journal, width=width, style=style)
    assert exp.ship, exp.issues
    assert not (_rules(exp) & LAYOUT_RULES), exp.issues
    if not extra and journal == "nature" and width == "single" and style == "mintfig":
        _assert_no_raw_markup(exp)


def test_cumulative_error_ships_on_16x9_slides() -> None:
    panel = cumulative_error(**cumulative_error.example())
    for cols, sty in (("two_thirds", "mintfig"), ("half", "obsidian")):
        r = mm.render("The panel shows the measured result", panel, journal="slide_16x9", columns=cols, style=sty)
        audit = mm.check_matter(r)
        assert r.ship, r.issues
        assert audit["ship"], audit["issues"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"errors": {}},
        {"errors": []},
        {"errors": "not errors"},
        {"errors": {"MACE": [0.01]}},  # fewer than 2 values
        {"errors": {"MACE": [math.nan, math.nan]}},
        {"errors": {"": [0.01, 0.02]}},
        {"errors": {"MACE": [0.01, 0.02]}, "highlight": "Missing"},
        {"errors": {"MACE": [0.01, 0.02]}, "threshold": -0.05},  # negative under absolute=True
        {"errors": {"MACE": [-0.01, 0.02]}, "absolute": False, "log_x": True},  # log_x with signed residuals
        {"errors": {"MACE": [0.01, 0.02]}, "max_error": -1.0},
    ],
)
def test_cumulative_error_bad_inputs(kwargs: dict) -> None:
    with pytest.raises(mint.ExplainError) as info:
        cumulative_error(**kwargs)
    assert info.value.fix_hint.strip()


def test_cumulative_error_100pct_saturation_tiebreak_by_mae() -> None:
    # Both models saturate at 100% well before max_error=0.20, but ZetaBest has much lower MAE
    # than AlphaSlow (alphabetically later, so alphabetical tie-breaking would put AlphaSlow on top).
    errs = {
        "AlphaSlow": [0.04, 0.05, 0.06, 0.07, 0.08],
        "ZetaBest": [0.005, 0.01, 0.015, 0.02, 0.025],
    }
    panel = cumulative_error(errs, max_error=0.20, unit="eV/atom")
    exp = mint.explain("ZetaBest achieves lower MAE than AlphaSlow", panel, target="nature", width="double")
    assert exp.ship, exp.issues
    lbl_y = {t.get_text(): t.get_position()[1] for t in exp.axes["a"].texts}
    assert "ZetaBest" in lbl_y and "AlphaSlow" in lbl_y
    assert lbl_y["ZetaBest"] > lbl_y["AlphaSlow"]
