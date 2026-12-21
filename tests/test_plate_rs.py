"""Specimens, the solar strip, the nuclide chart, clay rendering, and plates R and S."""

from __future__ import annotations

import csv
import hashlib
import importlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import mintfig as mint
import numpy as np
import pytest

import mintmatter as mm

GALLERY = Path(__file__).resolve().parents[1] / "gallery"
DATA = GALLERY / "data" / "iconic"
if str(GALLERY) not in sys.path:
    sys.path.insert(0, str(GALLERY))


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    matplotlib.pyplot.close("all")


def _facts(panel) -> dict:
    return {f["quantity"]: f["value"] for f in panel.quantities if f.get("quantity")}


def test_specimens_count_atoms_and_pick_a_view_that_shows_the_coloured_one() -> None:
    from mintmatter.iconic import _revealing_view
    from mintmatter.structures import rotation_matrix

    # A lit atom at the origin, walled off along +z and +x.
    pts = np.array([[0.0, 0, 0], [0, 0, 2.0], [2.0, 0, 0]])
    az, el = _revealing_view(pts, np.full(3, 0.8), np.array([True, False, False]))
    at = (pts - pts.mean(axis=0)) @ rotation_matrix(az, el, 0.0).T
    for k in (1, 2):
        in_front = at[k, 2] > at[0, 2]
        assert not in_front or np.linalg.norm(at[k, :2] - at[0, :2]) > 1.0


def test_solar_lines_shift_between_air_and_vacuum() -> None:
    from mintmatter.iconic import _air_to_vacuum

    assert mm.FRAUNHOFER_NM["Hα"] == pytest.approx(656.28)
    assert float(_air_to_vacuum(656.28)) == pytest.approx(656.46, abs=0.01)


def test_named_lines_fall_on_dips_in_the_measured_solar_spectrum() -> None:
    from mintmatter.iconic import _air_to_vacuum

    with (DATA / "sun_visible.csv").open(encoding="utf-8") as handle:
        rows = [[float(v) for v in list(r.values())[:2]] for r in csv.DictReader(handle)]
    nm, light = np.array(rows).T
    for name, air in mm.FRAUNHOFER_NM.items():
        at = float(_air_to_vacuum(air))
        around = np.abs(nm - at) < 0.25  # the sodium pair is only 0.6 nm apart
        assert abs(nm[around][np.argmin(light[around])] - at) < 0.08, name


def test_nuclides_need_no_half_life_for_stable_ones_and_reject_duplicates() -> None:
    panel = mm.nuclides([1, 1, 1], [0, 1, 2], [None, None, 3.9e8], stable=[True, True, False])
    assert _facts(panel)["stable_nuclides"] == 2
    with pytest.raises(mint.ExplainError):
        mm.nuclides([1, 1], [0, 0], [None, None], stable=[True, True])


def test_periodic_table_log_scale() -> None:
    values = {"C": 5554, "Fe": 60, "Gd": 1}
    exp = mint.explain("Carbon is in nearly every molecule", mm.periodic_table(values, fmt=",.0f", log=True))
    assert exp.ship, exp.issues
    drawn = {t.get_text() for ax in exp.fig.axes for t in ax.texts}
    assert {"1", "10", "100", "5,554"} <= drawn
    with pytest.raises(mint.ExplainError, match="above zero"):
        mm.periodic_table({"C": 5, "Fe": 0}, log=True)


@pytest.mark.parametrize("top", [1100, 2500, 5554, 9999])
def test_periodic_table_log_key_labels_never_meet(top: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """The powers of ten are placed by measured width, so a wide fallback font is safe too."""
    from matplotlib import font_manager as fm

    wide = fm.fontManager.findfont(fm.FontProperties(family="DejaVu Sans"))
    monkeypatch.setattr(fm.fontManager, "findfont", lambda *a, **k: wide)
    values = {"H": 1, "C": top, "Fe": 60}
    exp = mint.explain("Counts by element", mm.periodic_table(values, fmt=",.0f", log=True), width="narrow")
    assert not [i for i in exp.summary()["issues"] if "overlap" in i["rule"]]


def test_clay_keeps_colour_for_the_atoms_you_name() -> None:
    from mintmatter._render3d import element_color_radius

    grey = element_color_radius("O", clay=True)[0]
    assert not np.allclose(grey, element_color_radius("O")[0])


def test_vendored_data_matches_its_manifest() -> None:
    files = json.loads((DATA / "MANIFEST.json").read_text(encoding="utf-8"))["files"]
    assert {p.name for p in DATA.iterdir() if p.suffix in {".csv", ".json"}} - {"MANIFEST.json"} == set(files)
    for name, info in files.items():
        assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == info["snapshot_sha256"], name
        assert info["license"] and info["credit"] and info["retrieved_at"]


@pytest.mark.parametrize(
    ("module", "plate"),
    [("plate_r_field_notes", p) for p in ("metals", "elements", "ions", "polymers", "chain")]
    + [("plate_s_sun_and_nuclei", p) for p in ("sun", "nuclei")],
)
def test_plates_ship(module: str, plate: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    common = importlib.import_module("iconic_common")
    (tmp_path / "data").mkdir()
    monkeypatch.setattr(common, "GALLERY", tmp_path)  # write there, not over the published plates
    saved = importlib.import_module(module).PLATES[plate]()
    assert min(saved["pixels"]) >= 1000
    assert list(tmp_path.rglob("*.png"))
