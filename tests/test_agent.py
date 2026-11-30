"""The agent surface: inspect, auto, figure, edit (C12), and the loop an agent runs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from mintfig import ExplainError

import mintmatter as mm
from mintmatter.agent import SPEC_FORMAT, load_spec

FIX = Path(__file__).parent / "fixtures"


def _fact(info: dict, quantity: str) -> dict:
    return next(f for f in info["facts"] if f["quantity"] == quantity)


def test_inspect_structure_reports_citable_numbers() -> None:
    info = mm.inspect(FIX / "LiCoO2.cif")
    assert info["dataset"] == "structure" and info["format"] == "cif"
    assert info["suggested_kind"] == "matter.crystal"
    data = info["data"]
    assert data["reduced_formula"] == "LiCoO2"
    assert data["spacegroup"] == {"symbol": "R-3m", "number": 166}
    assert data["cell"]["a"] == pytest.approx(2.816, abs=1e-3)
    assert data["cell"]["gamma"] == pytest.approx(120.0)
    assert data["cell"]["volume"] == pytest.approx(96.52, abs=0.01)
    assert data["formula_units_per_cell"] == 3 and data["n_atoms"] == 12
    assert data["polyhedra"][0]["center"] == "Co" and data["polyhedra"][0]["shape"] == "octahedron"
    assert _fact(info, "cell_volume")["value"] == pytest.approx(96.52, abs=0.01)
    assert _fact(info, "space_group")["provenance"] == "supplied"  # read, not re-derived
    assert info["call"]["panel"] == {"kind": "matter.crystal", "file": info["path"]}
    json.dumps(info)


def test_inspect_pattern_finds_the_strongest_peaks() -> None:
    info = mm.inspect(FIX / "NaCl_CuKa.xy")
    data = info["data"]
    assert info["suggested_kind"] == "matter.xrd"
    assert data["wavelength"] == pytest.approx(1.5406, abs=1e-4)
    assert data["x_range"] == [20.0, 80.0] and data["points"] == 1501
    # Rock-salt NaCl (a = 5.64 Å): the (200) reflection is the strongest, d = a / 2.
    top = data["peaks"][0]
    assert top["x"] == pytest.approx(31.7, abs=0.1)
    assert top["d"] == pytest.approx(5.64 / 2, abs=0.01)
    assert data["peaks"][1]["x"] == pytest.approx(45.4, abs=0.1)  # (220)


@pytest.mark.parametrize(
    ("name", "dataset", "kind"),
    [
        ("polystyrene_affn.jdx", "spectrum", "matter.spectrum"),
        ("cv_biologic.mpt", "echem", "matter.cv"),
        ("eis_gamry.DTA", "impedance", "matter.nyquist"),
        ("fringes_cm.tif", "image", "matter.micrograph"),
        ("benzene.xyz", "structure", "matter.molecule3d"),
    ],
)
def test_inspect_and_auto_agree_on_the_kind(name: str, dataset: str, kind: str) -> None:
    info = mm.inspect(FIX / name)
    assert info["dataset"] == dataset and info["suggested_kind"] == kind
    assert info["facts"] and all(f["sentence"] for f in info["facts"])
    assert mm.auto(FIX / name).kind == kind


def test_inspect_states_what_the_file_does_not() -> None:
    info = mm.inspect(FIX / "photo_72dpi.tif")
    assert info["data"]["calibrated"] is False
    assert any("nm_per_px" in n for n in info["notes"])
    image = mm.inspect(FIX / "fringes_cm.tif")["data"]
    assert image["nm_per_px"] == 2.5 and image["field_of_view_nm"] == [120.0, 160.0]


def test_inspect_missing_file_raises_with_fix_hint(tmp_path: Path) -> None:
    with pytest.raises(ExplainError) as err:
        mm.inspect(tmp_path / "missing.cif")
    assert err.value.fix_hint


def test_figure_without_takeaway_invents_no_claim(tmp_path: Path) -> None:
    r = mm.figure(files=[FIX / "NaCl_CuKa.xy"], journal="nature", columns="single", out=tmp_path / "f.png")
    assert r["ship"] is True
    assert r["spec"]["takeaway"] is None
    assert "diffraction" in r["takeaway"].lower() and not any(ch.isdigit() for ch in r["takeaway"])
    advisory = next(a for a in r["advisories"] if a["rule"] == "matter_no_takeaway")
    assert advisory["fix_hint"] and advisory["blocks_ship"] is False
    assert all(i["rule"] != "takeaway_is_a_topic" for i in r["issues"])
    assert r["size_mm"][0] == pytest.approx(89.0, abs=0.5)
    json.dumps(r)
    # The PNG carries the spec; .json writes the spec alone.
    assert load_spec(r["paths"]["figure"]) == r["spec"]
    r2 = mm.figure(r["spec"], out=tmp_path / "f.json")
    assert json.loads(Path(r2["paths"]["spec"]).read_text())["format"] == SPEC_FORMAT


def test_figure_accepts_panel_specs_with_files_and_manuscript_mode() -> None:
    r = mm.figure(
        [{"kind": "crystal", "file": str(FIX / "SrTiO3.cif"), "zone_axis": [1, 0, 0]}],
        takeaway="SrTiO3 is cubic with a cell volume of 59.55 Å³",
        journal="acs",
        columns="single",
        mode="manuscript",
    )
    assert r["mode"] == "manuscript" and r["journal"] == "acs"
    assert r["caption"].startswith("SrTiO₃ is cubic")  # the formula is typeset; the spec keeps the markup
    assert r["spec"]["takeaway"].startswith("SrTiO3 is cubic")
    assert r["ship"] == r.figure.summary()["ship"]  # the manuscript's own audit
    assert r["spec"]["panels"][0]["zone_axis"] == [1, 0, 0]
    assert r["facts"]["a"] and all("sentence" in f for f in r["facts"]["a"])


def test_edit_errors_name_the_valid_keys_and_arguments() -> None:
    r = mm.figure(files=[FIX / "SrTiO3.cif", FIX / "NaCl_CuKa.xy"])
    with pytest.raises(ExplainError, match="Valid panel keys: a, b"):
        mm.edit(r, panels={"c": {"title": "x"}})
    with pytest.raises(ExplainError) as err:
        mm.edit(r["spec"], panels={"a": {"zone_axs": [0, 0, 1]}})
    assert "zone_axis" in err.value.fix_hint
    with pytest.raises(ExplainError, match="every panel"):
        mm.edit(r, drop=["a", "b"])
    dropped = mm.edit(r, drop="a")
    assert [p["kind"] for p in dropped["panels"]] == ["matter.xrd"]


def test_agent_loop_end_to_end(tmp_path: Path) -> None:
    """inspect a CIF and a pattern -> two-panel Nature figure -> rotate and retarget to ACS."""
    cif, scan = FIX / "LiCoO2.cif", FIX / "NaCl_CuKa.xy"
    s_info, p_info = mm.inspect(cif), mm.inspect(scan)
    volume = _fact(s_info, "cell_volume")["value"]
    peak = p_info["data"]["peaks"][0]["x"]
    takeaway = f"LiCoO2 is R-3m with a cell volume of {volume:.2f} Å³; NaCl's strongest reflection is at {peak:.1f}°"

    first = mm.figure(files=[cif, scan], journal="nature", columns="double", takeaway=takeaway,
                      out=tmp_path / "fig.png")
    assert first["ship"] is True, first["issues"]
    assert first["size_mm"][0] == pytest.approx(183.0, abs=0.5)
    assert [p["kind"] for p in first["panels"]] == ["matter.crystal", "matter.xrd"]
    sentences = " ".join(f["sentence"] for f in first["facts"]["a"])
    assert "R-3m" in sentences and "96.52" in sentences
    assert any(f["quantity"] == "strongest_reflection" for f in first["facts"]["b"])
    assert not any(i["rule"] == "claim_number_mismatch" for i in first["issues"])

    second = mm.edit(tmp_path / "fig.png", panels={"a": {"zone_axis": [0, 0, 1]}},
                     journal="jacs", columns="single", out=tmp_path / "fig_acs.png")
    assert second["ship"] is True, second["issues"]
    assert second["journal"] == "acs"
    assert second["size_mm"][0] == pytest.approx(84.6, abs=0.5)
    a, b = first["spec"], second["spec"]
    changed = {k for k in a if a[k] != b[k] and k != "panels"}
    assert changed == {"journal", "columns"}
    assert b["panels"][1] == a["panels"][1]
    patched = {k for k in set(a["panels"][0]) | set(b["panels"][0]) if a["panels"][0].get(k) != b["panels"][0].get(k)}
    assert patched == {"zone_axis"} and b["panels"][0]["zone_axis"] == [0, 0, 1]
    assert "[001]" in second.figure.panels["a"].measure_note


def test_figure_and_edit_take_a_screen_width_source_kicker_and_layout(tmp_path: Path) -> None:
    out = tmp_path / "chat.png"
    r = mm.figure(files=[FIX / "NaCl_CuKa.xy"], width="chat", source="Synthetic: NaCl_CuKa.xy", out=out)
    assert r["size_mm"][0] == pytest.approx(140.0, abs=0.5)  # mintfig's chat width, not the 240 mm slide
    assert r["spec"]["width"] == "chat" and r["spec"]["source"] == "Synthetic: NaCl_CuKa.xy"
    e = mm.edit(out, kicker="Diffraction", layout=[["a"]])
    assert {k: e["spec"].get(k) for k in ("width", "source", "kicker", "layout")} == {
        "width": "chat", "source": "Synthetic: NaCl_CuKa.xy", "kicker": "Diffraction", "layout": [["a"]]}
    assert mm.edit(out, source="")["spec"].get("source") is None
    texts = [t.get_text() for t in e.figure.fig.texts]
    assert any("NaCl_CuKa.xy" in t for t in texts)  # the source line is not typeset as a formula


def test_a_manuscript_bundle_carries_its_spec(tmp_path: Path) -> None:
    r = mm.figure(files=[FIX / "NaCl_CuKa.xy"], journal="nature", columns="single", mode="manuscript",
                  bundle=tmp_path / "b", source="Synthetic pattern")
    assert (tmp_path / "b" / "spec.json").is_file() and "Synthetic pattern" in r["caption"]
    assert mm.edit(tmp_path / "b" / "spec.json")["ship"]
