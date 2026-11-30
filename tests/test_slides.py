"""Slide targets (mintmatter.slides): regions, aliases, exact widths, the slide gate, the agent surfaces."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from matplotlib.image import imread
from matplotlib.text import Text
from mintfig import ExplainError

import mintmatter as mm
from mintmatter.cli import main
from mintmatter.slides import SLIDE_TARGETS, slide_findings

FIX = Path(__file__).parent / "fixtures"
TAKEAWAY = "The result holds up"
KINDS = sorted(mm.matter_kinds())


def _example(kind: str):
    b = mm.matter_kinds()[kind]
    return b(**b.example())


def _xrd(**kw):
    b = mm.matter_kinds()["matter.xrd"]
    return b(**{**b.example(), **kw})


@pytest.mark.parametrize(
    ("target", "width", "full", "two_thirds", "half", "third"),
    [("slide_16x9", 338.67, 311.58, 204.33, 150.71, 97.09), ("slide_4x3", 254.0, 233.68, 153.25, 113.03, 72.81)],
)
def test_region_arithmetic(target: str, width: float, full: float, two_thirds: float, half: float, third: float) -> None:
    r = mm.slide_regions(target)
    margin, gutter = 0.04 * width, 0.03 * width
    assert r["slide"]["margin_mm"] == pytest.approx(margin, abs=0.01)
    assert r["slide"]["gutter_mm"] == pytest.approx(gutter, abs=0.01)
    widths = {k: v["width_mm"] for k, v in r["regions"].items()}
    assert widths == pytest.approx({"full": full, "two_thirds": two_thirds, "half": half, "third": third}, abs=0.01)
    assert widths["full"] == pytest.approx(width - 2 * margin, abs=0.01)
    assert 2 * widths["half"] + gutter == pytest.approx(widths["full"], abs=0.02)
    assert widths["two_thirds"] + gutter + widths["third"] == pytest.approx(widths["full"], abs=0.02)
    assert r["max_height_mm"] == pytest.approx(190.5 * 0.74, abs=0.01)
    assert r["max_page_height_mm"] == pytest.approx(190.5 * 0.88, abs=0.01)
    px = r["slide"]["width_px"] / width
    assert r["regions"]["half"]["width_px"] == round(half * px)
    assert r["slide"]["width_px"] == (1920 if target == "slide_16x9" else 1440)
    assert r["aliases"] == {"double": "two_thirds", "single": "half"}
    spec = SLIDE_TARGETS[target].spec
    assert (spec.body_pt, spec.tick_pt, spec.font_min_pt, spec.font_max_pt, spec.min_linewidth_pt) == (18, 16, 14, 28, 0.75)
    assert spec.dpi_combo == 288  # 2x the slide's 144 px per inch


@pytest.mark.parametrize(("alias", "name"), [("16x9", "slide_16x9"), ("16:9", "slide_16x9"), ("widescreen", "slide_16x9"),
                                             ("4x3", "slide_4x3"), ("4:3", "slide_4x3"), ("standard", "slide_4x3"),
                                             ("Slide-16x9", "slide_16x9")])  # fmt: skip
def test_aliases(alias: str, name: str) -> None:
    assert mm.get_journal(alias).name == name
    assert mm.get_journal(alias).default_style == "mintfig"


def test_bare_slide_is_not_a_slide_target() -> None:
    with pytest.raises(ExplainError):  # width="slide" is mintfig's 240 mm screen preset
        mm.get_journal("slide")


@pytest.mark.parametrize("target", ["slide_16x9", "slide_4x3"])
@pytest.mark.parametrize("columns", ["full", "two_thirds", "half", "third", "double", "single"])
def test_exact_figure_width_per_region(target: str, columns: str) -> None:
    exp = mm.render(TAKEAWAY, _example("matter.spectrum"), journal=target, columns=columns)
    regions = mm.slide_regions(target)
    region = regions["aliases"].get(columns, columns)
    assert exp.width_mm == pytest.approx(regions["regions"][region]["width_mm"], abs=0.05)
    assert exp.size_px[0] == regions["regions"][region]["width_px"]
    assert exp.theme.name == "mintfig"


def test_default_columns_is_two_thirds_and_png_is_2x(tmp_path: Path) -> None:
    exp = mm.render(TAKEAWAY, _example("matter.cv"), journal="16:9")
    assert exp.width_mm == pytest.approx(mm.slide_regions("16:9")["regions"]["two_thirds"]["width_mm"], abs=0.05)
    exp.save(tmp_path / "f.png")
    h, w = imread(tmp_path / "f.png").shape[:2]
    assert abs(w - 2 * exp.size_px[0]) <= 1 and abs(h - 2 * exp.size_px[1]) <= 1


def _sizes(fig) -> list[float]:
    return sorted({round(float(t.get_fontsize()), 2) for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()})


def test_overflow_is_one_blocking_finding_and_text_is_not_shrunk() -> None:
    normal = mm.render(TAKEAWAY, _xrd(), journal="slide_16x9", columns="half")
    tall = mm.render(TAKEAWAY, _xrd(height_mm=220.0), journal="slide_16x9", columns="half")
    report = mm.check_matter(tall)
    rules = [i["rule"] for i in report["issues"]]
    assert report["ship"] is False
    assert rules.count("matter_slide_overflow") == 1 and "too_tall" not in rules
    over = next(i for i in report["issues"] if i["rule"] == "matter_slide_overflow")
    assert over["blocks_ship"] and over["details"]["max_height_mm"] == pytest.approx(167.64)
    assert f"{tall.height_mm:.0f} mm" in over["message"] and "168 mm" in over["message"]
    assert "manuscript" in over["fix_hint"] and "wider region" in over["fix_hint"]
    assert [d["rule"] for d in over.get("duplicates", [])] == ["too_tall"]
    assert _sizes(tall.fig) == _sizes(normal.fig) and min(_sizes(tall.fig)) >= 14.0
    assert mm.check_matter(normal)["ship"] is True


def test_overflow_in_manuscript_mode_uses_the_title_band_limit() -> None:
    ms = mm.render(TAKEAWAY, _xrd(height_mm=220.0), journal="slide_16x9", columns="half", mode="manuscript")
    over = [i for i in ms.audit()["issues"] if i["rule"] == "matter_slide_overflow"]
    assert len(over) == 1 and over[0]["details"]["max_height_mm"] == pytest.approx(140.97)
    assert "title band" in over[0]["message"] and ms.audit()["ship"] is False


def test_many_panels_is_a_warning() -> None:
    panels = [_example(k) for k in ("matter.cv", "matter.spectrum", "matter.xps", "matter.rdf")]
    exp = mm.render(TAKEAWAY, *panels, journal="slide_16x9", columns="full", layout=[["a", "b"], ["c", "d"]])
    many = [i for i in mm.check_matter(exp)["issues"] if i["rule"] == "matter_slide_many_panels"]
    assert len(many) == 1 and many[0]["blocks_ship"] is False and "4 panels" in many[0]["message"]


def test_thin_strokes_block_on_a_slide_only() -> None:
    exp = mm.render(TAKEAWAY, _example("matter.cv"), journal="slide_16x9", columns="half")
    thin = {"rule": "hairline_strokes", "severity": "warning", "blocks_ship": False, "message": "1 stroke(s) below 0.75 pt"}
    kept, added = slide_findings(exp, exp.fig, [thin])
    assert kept[0]["blocks_ship"] is True and kept[0]["severity"] == "error" and added == []
    journal = mm.render(TAKEAWAY, _example("matter.cv"), journal="nature", columns="single")
    assert slide_findings(journal, journal.fig, [thin]) == ([thin], [])


def test_strokes_follow_the_slide_line_widths() -> None:
    slide = mm.render(TAKEAWAY, _example("matter.cv"), journal="slide_16x9", columns="half")
    nature = mm.render(TAKEAWAY, _example("matter.cv"), journal="nature", columns="single")
    s_spine = slide.fig.axes[0].spines["left"].get_linewidth()
    n_spine = nature.fig.axes[0].spines["left"].get_linewidth()
    assert s_spine == pytest.approx(1.25, abs=0.05) and s_spine > 2 * n_spine
    s_data = max(ln.get_linewidth() for ln in slide.fig.axes[0].lines)
    assert s_data >= 2.5


def test_title_and_notes() -> None:
    exp = mm.render(TAKEAWAY, _example("matter.cv"), journal="slide_16x9", columns="half")
    assert exp.title == TAKEAWAY and TAKEAWAY in exp.notes and exp.notes.strip()
    ms = mm.render(TAKEAWAY, _example("matter.cv"), journal="slide_16x9", columns="half", mode="manuscript")
    assert ms.title == TAKEAWAY and ms.notes == ms.caption
    assert not any(TAKEAWAY in t.get_text() for t in ms.fig.findobj(Text))
    journal = mm.render(TAKEAWAY, _example("matter.cv"), journal="nature", columns="single")
    assert not hasattr(journal, "notes") and not hasattr(journal, "size_px")


def test_agent_figure_and_edit_accept_slide_targets(tmp_path: Path) -> None:
    spec = {"kind": "matter.xrd", **mm.matter_kinds()["matter.xrd"].example()}
    r = mm.figure([spec], takeaway=TAKEAWAY, journal="16:9", columns="half", out=tmp_path / "f.png")
    assert r["ship"] is True and r["journal"] == "slide_16x9" and r["size_px"][0] == 854
    e = mm.edit(tmp_path / "f.png", journal="slide_4x3", columns="two_thirds", style="obsidian")
    assert e["journal"] == "slide_4x3" and e["style"] == "obsidian" and e["size_px"][0] == 869
    assert e["size_mm"][0] == pytest.approx(153.2, abs=0.1)


def test_cli_accepts_slide_targets(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["plot", str(FIX / "NaCl_CuKa.xy"), "--journal", "slide_16x9", "--columns", "half",
                 "--out", str(tmp_path / "s.png"), "--json"])  # fmt: skip
    r = json.loads(capsys.readouterr().out)
    assert code in (0, 1) and r["journal"] == "slide_16x9" and r["size_mm"][0] == pytest.approx(150.7, abs=0.1)
    assert r["size_px"][0] == 854


def test_mcp_schema_and_call_accept_slide_targets(monkeypatch: pytest.MonkeyPatch) -> None:
    from mintfig import mcp_server
    from mintfig.mcp_server import MCPServer

    from mintmatter import mcp as matter_mcp

    tools = {t["name"]: t for t in matter_mcp.tool_definitions()}
    props = tools["matter_figure"]["inputSchema"]["properties"]
    assert {"slide_16x9", "slide_4x3", "16:9", "4:3"} <= set(props["journal"]["enum"])
    assert {"full", "two_thirds", "half", "third"} <= set(props["columns"]["oneOf"][0]["enum"])
    monkeypatch.setattr(mcp_server, "_EXTENSION_TOOLS", {})
    monkeypatch.setattr(mcp_server, "_tool_entry_points", list)
    matter_mcp.register()
    server = MCPServer()
    spec = {"kind": "matter.cv", **mm.matter_kinds()["matter.cv"].example()}
    reply = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
        "name": "matter_figure", "arguments": {"panels": [spec], "journal": "slide_4x3", "columns": "half",
                                               "takeaway": TAKEAWAY}}})["result"]  # fmt: skip
    assert not reply["isError"] and reply["structuredContent"]["journal"] == "slide_4x3"


_SLIDE_COMBOS = [("two_thirds", "mintfig"), ("half", "obsidian")]
_FULL_SAMPLE_KINDS = ("matter.crystal", "matter.xrd", "matter.band_dos", "matter.cycling", "matter.pourbaix", "matter.micrograph")


@pytest.mark.slow
@pytest.mark.parametrize(("columns", "style"), _SLIDE_COMBOS)
@pytest.mark.parametrize("kind", KINDS)
def test_every_kind_ships_on_a_16x9_slide(kind: str, columns: str, style: str) -> None:
    exp = mm.render(TAKEAWAY, _example(kind), journal="slide_16x9", columns=columns, style=style)
    report = mm.check_matter(exp)
    assert report["ship"], [i for i in report["issues"] if i.get("blocks_ship")]
    assert min(_sizes(exp.fig)) >= 14.0


@pytest.mark.slow
@pytest.mark.parametrize("kind", _FULL_SAMPLE_KINDS)
def test_representative_kinds_ship_at_full_slide_width(kind: str) -> None:
    exp = mm.render(TAKEAWAY, _example(kind), journal="slide_16x9", columns="full", style="mintfig")
    report = mm.check_matter(exp)
    assert report["ship"], [i for i in report["issues"] if i.get("blocks_ship")]
    assert min(_sizes(exp.fig)) >= 14.0
