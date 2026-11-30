"""``mm.review``: findings drawn on the figure, the before/after sheet, the text fallback."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pytest
from mintfig import ExplainError

import mintmatter as mm
from mintmatter._core import matter_kinds
from mintmatter.review import review, review_sheet, review_text

GALLERY = Path(__file__).resolve().parents[1] / "gallery"
sys.path.insert(0, str(GALLERY))
import plate_c_reviewer as plate

REPAIRABLE = {
    "matter_banned_colormap",
    "matter_axis_not_reversed",
    "matter_parity_not_square",
    "matter_nyquist_not_equal",
}


def _gids(sheet) -> set[str]:
    return {a.get_gid() for a in sheet.findobj() if a.get_gid()}


def _state(fig) -> list:
    """What mm.fix could change: limits, aspect, position, colour maps (incl. colour bars)."""
    out = []
    for ax in fig.axes:
        out.append((
            tuple(ax.get_xlim()), tuple(ax.get_ylim()), str(ax.get_aspect()), tuple(ax.get_position(original=True).bounds),
            tuple(a.cmap.name for a in [*ax.images, *ax.collections] if getattr(a, "cmap", None) is not None),
        ))
    return out


@pytest.fixture(scope="module")
def plate_review():
    fig = plate.build_submitted_figure()
    sheet, res = review_sheet(fig, fixed=True, width_mm=184)
    return fig, sheet, res


def test_every_finding_has_a_marker_off_the_data(plate_review) -> None:
    _, sheet, res = plate_review
    gids = _gids(sheet)
    numbers = [f["number"] for f in res["findings"]]
    assert numbers == list(range(1, len(numbers) + 1))
    for n in numbers:
        assert f"mintmatter-review:before:{n}" in gids
    after = {m["number"] for m in res["markers"] if m["side"] == "after"}
    assert after == set(numbers) | {g["number"] for g in res["fixed"]["introduced"]}
    assert not any(m["covers_data"] for m in res["markers"])
    anchors = {f["rule"]: f["anchor"]["kind"] for f in res["findings"]}
    assert anchors["matter_axis_not_reversed"] == "xaxis"
    assert anchors["matter_micrograph_missing_scalebar"] == "image"
    assert anchors["matter_banned_colormap"] == "colorbar"
    assert anchors["matter_parity_r2_only"] == "metrics"


def test_fixed_side_is_what_fix_did_and_the_rest_needs_a_person(plate_review) -> None:
    _, _, res = plate_review
    fx = res["fixed"]
    assert {c["rule"] for c in fx["changed"]} == REPAIRABLE
    left = {g["rule"] for g in fx["needs_human"]}
    assert not left & REPAIRABLE
    assert left == {f["rule"] for f in res["findings"]} - REPAIRABLE
    assert fx["introduced"] == []
    assert fx["ship"] is False  # the scale bar still blocks
    repaired = {m["number"] for m in res["markers"] if m["side"] == "after" and m["status"] == "fixed"}
    assert repaired == {n for c in fx["changed"] for n in c["numbers"]}


def test_callers_figure_is_untouched(tmp_path) -> None:
    fig = plate.build_submitted_figure()
    before, nums = _state(fig), plt.get_fignums()
    res = review(fig, fixed=True, out=tmp_path / "sheet.pdf")
    assert _state(fig) == before
    assert plt.get_fignums() == nums  # the copy never joins pyplot
    assert Path(res["paths"][0]).stat().st_size > 0
    assert res["sheet"]["ship"] is True  # mintfig's own gate on the sheet, read at half size


def test_clean_figure_says_no_findings(tmp_path) -> None:
    b = matter_kinds()["matter.xrd"]
    exp = mm.render("The synthetic pattern indexes to a single cubic phase", b(**b.example()))
    sheet, res = review_sheet(exp)
    assert res["findings"] == [] and res["ship"] is True and res["markers"] == []
    texts = " ".join(t.get_text() for t in sheet.findobj(lambda a: hasattr(a, "get_text")) if t.get_text())
    assert "No findings" in texts
    assert review_text(exp).startswith("mintmatter review: no findings")


def test_text_fallback_lists_the_same_findings_in_order() -> None:
    fig = plate.build_submitted_figure()
    _, res = review_sheet(fig)
    want = [(f["number"], f["title"]) for f in res["findings"]]
    for text in (review_text(fig), review_text(res)):
        got = [(int(m.group(1)), m.group(2)) for m in
               re.finditer(r"^\s*(\d+)\. \[(?:BLOCKS SHIP|WARNING)\] (.+?) \((?:axes \d+|figure)\):", text, re.MULTILINE)]
        assert got == want


def test_out_must_be_png_or_pdf() -> None:
    with pytest.raises(ExplainError):
        review(plate.build_submitted_figure(), out="sheet.svg")


def test_plate_script_runs(tmp_path) -> None:
    assert plate.main([str(tmp_path)]) == 0
    for name in ("plate_c_reviewer.png", "plate_c_reviewer_original.png", "plate_c_submitted.png",
                 "plate_c_reviewer.txt"):
        assert (tmp_path / name).stat().st_size > 0
    rules = {i["rule"] for i in mm.check_matter(plate.build_submitted_figure())["issues"]}
    assert len({r for r in rules if r.startswith("matter_")}) >= 4


def test_markers_are_placed_from_the_findings_where_field(plate_review) -> None:
    _, _, res = plate_review
    located = {f["rule"]: f["anchor"]["located_by"] for f in res["findings"]}
    with_where = [f for f in res["findings"] if f.get("where", {}).get("part")]
    assert with_where and all(located[f["rule"]] in ("where", "fallback") for f in with_where)
    assert "rainbow_colormap" not in located  # folded into matter_banned_colormap by check_matter
