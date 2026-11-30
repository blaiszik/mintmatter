"""matter.crystal / matter.molecule3d / matter.molecule: automatic mode, facts, specs, overrides."""

from __future__ import annotations

import json
from pathlib import Path

import mintfig as mint
import numpy as np
import pytest

import mintmatter as mm
from mintmatter import structures

FIX = Path(__file__).resolve().parent / "fixtures"


def _facts(panel) -> dict:
    return {(f.quantity, f.item): f for f in panel.matter_facts}


@pytest.mark.parametrize(
    ("name", "centre", "cn", "dist"),
    [("LiCoO2.cif", "Co", 6, 1.92), ("SrTiO3.cif", "Ti", 6, 1.953), ("TiO2_rutile.cif", "Ti", 6, 1.96), ("NaCl.cif", "Na", 6, 2.82)],
)
def test_automatic_mode_finds_the_coordination(name: str, centre: str, cn: int, dist: float) -> None:
    panel = mm.crystal(FIX / name)
    facts = _facts(panel)
    assert facts[("coordination_number", centre)].value == cn
    lig = "Cl" if name.startswith("NaCl") else "O"
    assert facts[("mean_bond_length", f"{centre}–{lig}")].value == pytest.approx(dist, abs=0.02)
    assert facts[("polyhedron_shape", f"{centre}{lig}{cn}")].value == "octahedron"
    data = panel.matter_data
    assert data["boundary_completed"] and data["view"]["zone_axis"] is not None
    assert "[" in panel.measure_note and not any(w in panel.measure_note for w in ("VESTA", "glossy", "AO", "render"))


def test_polyhedral_mode_has_no_ionic_a_site_sticks() -> None:
    data = mm.crystal(FIX / "SrTiO3.cif").matter_data
    assert len(data["polyhedra"]) == 1 and data["polyhedra"][0]["coordination"] == 6
    assert data["bonds"] == []  # Ti-O sit inside the octahedron, Sr-O are ionic A-site contacts
    si = mm.crystal(FIX / "Si_diamond.cif").matter_data
    assert si["polyhedra"] == [] and len(si["bonds"]) == 16
    nacl = mm.crystal(FIX / "NaCl.cif").matter_data  # rock salt: space-filling octahedra, drawn ball-and-stick
    assert nacl["polyhedra"] == [] and nacl["bonds"]


def test_cell_formula_and_space_group_facts() -> None:
    panel = mm.crystal(FIX / "LiCoO2.cif")
    facts = _facts(panel)
    assert facts[("formula", None)].value == "LiCoO2"
    assert facts[("space_group", None)].provenance == "supplied"
    assert facts[("cell_a", None)].value == pytest.approx(2.8161, abs=1e-4)
    assert facts[("cell_c", None)].value == pytest.approx(14.0536, abs=1e-4)
    assert facts[("cell_gamma", None)].value == pytest.approx(120.0, abs=1e-3)
    vol = 2.8161**2 * 14.0536 * np.sin(np.radians(120))
    assert facts[("cell_volume", None)].value == pytest.approx(vol, rel=1e-4)
    assert facts[("atoms_per_cell", None)].value == 12
    assert panel.matter_data["supercell"] == (3, 3, 1)  # c/a = 5: repeated in-plane


def test_spec_from_a_file_round_trips_without_the_file() -> None:
    panel = mm.crystal(str(FIX / "TiO2_rutile.cif"))
    assert "$file" not in json.dumps(panel.to_spec())
    assert panel.spec["spacegroup"] == "P42/mnm" and len(panel.spec["coords"]) == 6
    exp = mint.explain("Rutile is built from edge-sharing TiO6 chains", panel)
    again = mint.load(json.loads(json.dumps(exp.to_spec())))
    assert again.panels["a"].to_spec() == panel.to_spec()


def test_explicit_arguments_win() -> None:
    path = FIX / "LiCoO2.cif"
    plain = mm.crystal(path, polyhedra=[], legend_items=[], formula_box="", supercell=(1, 1, 1))
    assert plain.matter_data["polyhedron_faces"] == 0 and plain.matter_data["bonds"]
    assert plain.matter_data["supercell"] == (1, 1, 1)
    li = mm.crystal(path, polyhedra="Li")
    assert {p["coordination"] for p in li.matter_data["polyhedra"]} == {6}
    assert ("coordination_number", "Li") in _facts(li)
    zone = mm.crystal(path, zone_axis="[001]")
    assert zone.matter_data["view"]["zone_axis"] == [0, 0, 1] and "along [001]" in zone.measure_note
    given = mm.crystal(path, azim=10.0, elev=20.0)
    assert given.matter_data["view"]["method"] == "given" and given.matter_data["view"]["roll"] == 0.0
    exp = mint.explain("LiCoO2 is a layered oxide", plain, target="nature", width="single")
    assert exp.ship and not exp.panels["a"].matter_data["render"]["key_drawn"]
    assert not exp.panels["a"].matter_data["render"]["box_drawn"]


def test_molecules_formula_and_molar_mass() -> None:
    benz = mm.molecule3d(FIX / "benzene.xyz")
    facts = _facts(benz)
    assert facts[("formula", None)].value == "C6H6"
    assert facts[("molar_mass", None)].value == pytest.approx(78.11, abs=0.01)
    assert len(benz.matter_data["bonds"]) == 12 and "face-on" in benz.measure_note
    ala = mm.molecule(**mm.molecule.example())
    facts = _facts(ala)
    assert facts[("formula", None)].value == "C3H7NO2"
    assert facts[("molar_mass", None)].value == pytest.approx(89.09, abs=0.01)
    assert facts[("wedge_stereocentres", None)].value == 1
    ose = mm.build_oseltamivir_2d_data()
    assert _facts(mm.molecule(ose["atoms"], ose["bonds"]))[("formula", None)].value == "C16H28N2O4"


def test_molecule_string_keys_from_json_rebuild() -> None:
    asp = mm.build_aspirin_esp_2d_data()
    panel = mm.molecule(asp["atoms"], asp["bonds"], atom_values=asp["atom_values"], atom_values_label="Mulliken charge")
    exp = mint.explain("The ester carbon is the electrophile", panel, target="nature", width="single")
    assert exp.ship, exp.issues
    again = mint.load(json.loads(json.dumps(exp.to_spec())))
    assert again.panels["a"].to_spec() == panel.to_spec()


def test_adapters_go_through_crystal() -> None:
    class Atoms:  # duck-typed ase.Atoms
        pbc = (True, True, True)

        def get_chemical_symbols(self):
            return ["Sr", "Ti", "O", "O", "O"]

        def get_positions(self):
            return np.array(mm.crystal.example()["coords"])

        def get_cell(self):
            return np.eye(3) * 3.9051

    panel = mm.from_ase(Atoms())
    assert panel.kind == "matter.crystal" and _facts(panel)[("coordination_number", "Ti")].value == 6


def test_raster_is_cached_across_builds(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    real = structures.render_structure_3d
    monkeypatch.setattr(structures, "render_structure_3d", lambda *a, **k: calls.append(1) or real(*a, **k))
    structures._RENDER_CACHE.clear()
    panel = mm.crystal(**mm.crystal.example())
    for _ in range(2):
        exp = mint.explain("SrTiO3 is a cubic perovskite", panel, target="nature", width="single")
    assert len(calls) == 1
    render = exp.panels["a"].matter_data["render"]
    assert render["raster_dpi"] == 500.0 and render["raster_px"][0] > 1000


def test_examples_moved_but_reachable() -> None:
    assert "build_c60_fullerene" not in mm.__all__ and len(mm.build_c60_fullerene()["coords"]) == 60


@pytest.mark.parametrize(
    "call",
    [
        lambda: mm.molecule3d(FIX / "LiCoO2.cif"),
        lambda: mm.crystal(FIX / "NaCl_no_symops.cif"),
        lambda: mm.crystal(**mm.crystal.example(), boundary=True, bonds=[(0, 1)]),
        lambda: mm.crystal([[0, 0, 0], [1, 0, 0]], ["C", "C"], zone_axis="[001]"),
        lambda: mm.crystal([[0, 0, 0], [1, 0, 0]], ["C", "Xx"]),
        lambda: mm.crystal(**mm.crystal.example(), polyhedra="Fe"),
        lambda: mm.crystal(**mm.crystal.example(), zone_axis="[000]"),
        lambda: mm.crystal(**mm.crystal.example(), render_style="pov"),
        lambda: mm.crystal([[0, 0, 0], [1, 0, 0]], ["C", "C"], bonds=[(0, 5)]),
        lambda: mm.molecule([(0, 0, "C"), (1, 0, "O")], [(0, 1, 4)]),
        lambda: mm.molecule([(0, 0, "C"), (1, 0, "O")], [(0, 1, 1)], atom_values={7: 0.1}),
    ],
)
def test_bad_input(call) -> None:
    with pytest.raises(mint.ExplainError) as info:
        call()
    assert info.value.fix_hint


def test_space_group_is_typeset_in_the_header_and_box() -> None:
    rutile = mm.crystal(FIX / "TiO2_rutile.cif")
    assert "(P4₂/mnm)" in rutile.measure_note
    nacl = mm.crystal(FIX / "NaCl.cif")
    assert "(Fm-3m)" in nacl.measure_note  # headers cannot draw the overbar; the ASCII form stays
    view = rutile.matter_data["view"]
    assert view["zone_axis"] is not None and view["zone_axis_offset_deg"] > 0
