"""Tests for Plotly go.Figure materials domain auditing and mechanical fixing in mintmatter."""

from __future__ import annotations

import copy
from typing import Any

import pytest

import mintmatter as mm
from mintmatter.audit import check_matter
from mintmatter.fix import fix


class FakePlotlyFigure:
    """Lightweight mock implementing real Plotly Figure methods without importing plotly."""

    def __init__(self, data: list[dict[str, Any]] | None = None, layout: dict[str, Any] | None = None) -> None:
        self.data: list[dict[str, Any]] = copy.deepcopy(data or [])
        self.layout: dict[str, Any] = copy.deepcopy(layout or {})

    def to_dict(self) -> dict[str, Any]:
        return {"data": copy.deepcopy(self.data), "layout": copy.deepcopy(self.layout)}

    def update_layout(self, **kwargs: Any) -> FakePlotlyFigure:
        self.layout.update(kwargs)
        return self

    def update_xaxes(self, **kwargs: Any) -> FakePlotlyFigure:
        keys = [k for k in self.layout if k.startswith("xaxis")] or ["xaxis"]
        for k in keys:
            self.layout.setdefault(k, {}).update(kwargs)
        return self

    def update_yaxes(self, **kwargs: Any) -> FakePlotlyFigure:
        keys = [k for k in self.layout if k.startswith("yaxis")] or ["yaxis"]
        for k in keys:
            self.layout.setdefault(k, {}).update(kwargs)
        return self

    def update_coloraxes(self, **kwargs: Any) -> FakePlotlyFigure:
        keys = [k for k in self.layout if k.startswith("coloraxis")] or ["coloraxis"]
        for k in keys:
            self.layout.setdefault(k, {}).update(kwargs)
        return self

    def update_traces(self, **kwargs: Any) -> FakePlotlyFigure:
        for tr in self.data:
            tr.update(kwargs)
        return self


def _rules_in(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {i["rule"]: i for i in report["issues"]}


def _checked_map(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {row["id"]: row for row in report["matter_rules_checked"]}


def test_banned_colormap_deduplicates_rainbow_colormap_and_fixes_to_viridis() -> None:
    fig = FakePlotlyFigure(
        data=[{"type": "heatmap", "z": [[0.1, 0.5], [0.9, 1.4]], "colorscale": "Jet"}],
        layout={
            "title": "Values span 0.1 to 1.4",
            "xaxis": {"title": "Position (nm)"},
            "yaxis": {"title": "Height (nm)"},
        },
    )
    z_before = copy.deepcopy(fig.data[0]["z"])
    rep = check_matter(fig)
    assert rep["ship"] is False
    by_rule = _rules_in(rep)
    assert "matter_banned_colormap" in by_rule
    assert "rainbow_colormap" not in by_rule  # deduplicated via SAME_DEFECT
    finding = by_rule["matter_banned_colormap"]
    assert finding["severity"] == "error"
    assert finding["blocks_ship"] is True
    assert finding["tier"] == "heuristic"
    assert finding["basis"]
    assert finding["fix_hint"]
    assert [d["rule"] for d in finding["duplicates"]] == ["rainbow_colormap"]
    assert _checked_map(rep)["matter_banned_colormap"]["status"] == "failed"

    # mm.fix replaces Jet with Viridis without touching z data
    frep = fix(fig)
    assert "matter_banned_colormap" in {c["rule"] for c in frep["changed"]}
    assert "matter_banned_colormap" not in frep["remaining"]
    assert fig.data[0]["colorscale"] == "Viridis"
    assert fig.data[0]["z"] == z_before

    # Re-audit passes
    after = check_matter(fig)
    assert after["ship"] is True
    assert _checked_map(after)["matter_banned_colormap"]["status"] == "passed"


def test_coloraxis_banned_colormap_fix() -> None:
    fig = FakePlotlyFigure(
        data=[{"type": "heatmap", "z": [[1, 2], [3, 4]], "coloraxis": "coloraxis"}],
        layout={
            "title": "Energy map up to 4",
            "coloraxis": {"colorscale": "Turbo"},
            "xaxis": {"title": "x (Å)"},
            "yaxis": {"title": "y (Å)"},
        },
    )
    rep = check_matter(fig)
    assert rep["ship"] is False
    assert "matter_banned_colormap" in _rules_in(rep)

    fix(fig)
    assert fig.layout["coloraxis"]["colorscale"] == "Viridis"
    assert check_matter(fig)["ship"] is True


def test_diverging_colormap_not_centred_vs_centred() -> None:
    # Signed data [-1, 5] with RdBu and no cmid=0 -> fails
    bad = FakePlotlyFigure(
        data=[{"type": "heatmap", "z": [[-1.0, 0.5], [2.0, 5.0]], "colorscale": "RdBu"}],
        layout={
            "title": "Charge density -1 to 5",
            "xaxis": {"title": "x (Å)"},
            "yaxis": {"title": "y (Å)"},
        },
    )
    rep_bad = check_matter(bad)
    assert "matter_diverging_not_centred" in _rules_in(rep_bad)
    assert _checked_map(rep_bad)["matter_diverging_not_centred"]["status"] == "failed"

    # Centred with cmid=0 -> passes
    good = FakePlotlyFigure(
        data=[{"type": "heatmap", "z": [[-1.0, 0.5], [2.0, 5.0]], "colorscale": "RdBu", "zmid": 0}],
        layout={
            "title": "Charge density -1 to 5",
            "xaxis": {"title": "x (Å)"},
            "yaxis": {"title": "y (Å)"},
        },
    )
    rep_good = check_matter(good)
    assert "matter_diverging_not_centred" not in _rules_in(rep_good)
    assert _checked_map(rep_good)["matter_diverging_not_centred"]["status"] == "passed"


def test_axis_missing_unit() -> None:
    bad = FakePlotlyFigure(
        data=[{"type": "scatter", "mode": "lines", "x": [0, 1, 2], "y": [10, 20, 30]}],
        layout={
            "title": "Pressure reaches 30",
            "xaxis": {"title": "Time (s)"},
            "yaxis": {"title": "Pressure"},
        },
    )
    rep = check_matter(bad)
    by_rule = _rules_in(rep)
    assert "matter_axis_missing_unit" in by_rule
    assert by_rule["matter_axis_missing_unit"]["where"] == {"part": "yaxis", "text": "Pressure"}

    # With unit -> passes
    bad.update_yaxes(title="Pressure (GPa)")
    rep_ok = check_matter(bad)
    assert "matter_axis_missing_unit" not in _rules_in(rep_ok)
    assert _checked_map(rep_ok)["matter_axis_missing_unit"]["status"] == "passed"


def test_raw_markup_catches_raw_but_ignores_valid_html() -> None:
    bad = FakePlotlyFigure(
        data=[{"type": "scatter", "mode": "lines", "x": [0, 1], "y": [1.1, 2.2]}],
        layout={
            "title": "Band gap E_g reaches 2.2 eV (R_wp = 4.1%)",
            "xaxis": {"title": "Wavenumber (cm^-1)", "autorange": "reversed"},
            "yaxis": {"title": "Intensity (a.u.)"},
        },
    )
    rep_bad = check_matter(bad)
    markup_issues = [i for i in rep_bad["issues"] if i["rule"] == "matter_raw_markup"]
    assert len(markup_issues) >= 2
    assert any(i["where"]["text"] in {"_g", "^-1", "_wp"} for i in markup_issues)

    # Valid Plotly HTML <sub> / <sup> must NOT trigger matter_raw_markup
    good = FakePlotlyFigure(
        data=[{"type": "scatter", "mode": "lines", "x": [0, 1], "y": [1.1, 2.2]}],
        layout={
            "title": "Band gap E<sub>g</sub> reaches 2.2 eV (R<sub>wp</sub> = 4.1%)",
            "xaxis": {"title": "Wavenumber (cm<sup>-1</sup>)", "autorange": "reversed"},
            "yaxis": {"title": "Intensity (a.u.)"},
        },
    )
    rep_good = check_matter(good)
    assert "matter_raw_markup" not in _rules_in(rep_good)
    assert _checked_map(rep_good)["matter_raw_markup"]["status"] == "passed"


@pytest.mark.parametrize(
    ("xlabel", "xrange"),
    [
        ("Wavenumber (cm<sup>-1</sup>)", [400, 4000]),
        ("Binding energy (eV)", [280, 295]),
        ("Chemical shift (ppm)", [0, 12]),
    ],
)
def test_spectroscopy_axis_not_reversed_and_fix(xlabel: str, xrange: list[float]) -> None:
    fig = FakePlotlyFigure(
        data=[{"type": "scatter", "mode": "lines", "x": xrange, "y": [0.1, 0.9]}],
        layout={
            "title": "Peak reaches 0.9",
            "xaxis": {"title": xlabel, "range": xrange},
            "yaxis": {"title": "Absorbance (a.u.)"},
        },
    )
    rep = check_matter(fig)
    assert rep["ship"] is False
    assert "matter_axis_not_reversed" in _rules_in(rep)
    assert _rules_in(rep)["matter_axis_not_reversed"]["blocks_ship"] is True

    frep = fix(fig)
    assert "matter_axis_not_reversed" in {c["rule"] for c in frep["changed"]}
    assert "matter_axis_not_reversed" not in frep["remaining"]
    assert fig.layout["xaxis"]["range"] == [xrange[1], xrange[0]]

    after = check_matter(fig)
    assert "matter_axis_not_reversed" not in _rules_in(after)
    assert _checked_map(after)["matter_axis_not_reversed"]["status"] == "passed"


def test_parity_rules_and_square_fix() -> None:
    # Realistic pymatviz parity scatter with annotate_metrics showing R^2 only, missing n, and not square
    xs = [-3.2, -2.1, -1.0, 0.2, 0.4]
    ys = [-3.1, -2.0, -1.1, 0.1, 0.35]
    fig = FakePlotlyFigure(
        data=[{"type": "scattergl", "mode": "markers", "x": xs, "y": ys, "name": "MACE"}],
        layout={
            "title": "MACE parity across 5 points",
            "xaxis": {"title": "DFT formation energy (eV/atom)", "range": [-3.5, 0.5]},
            "yaxis": {"title": "Predicted formation energy (eV/atom)", "range": [-4.0, 1.0]},
            "annotations": [{"text": "R<sup>2</sup> = 0.996", "xref": "paper", "yref": "paper", "x": 0.05, "y": 0.95}],
        },
    )
    rep = check_matter(fig)
    assert rep["ship"] is False
    rules = _rules_in(rep)
    assert "matter_parity_not_square" in rules
    assert rules["matter_parity_not_square"]["blocks_ship"] is True
    assert "matter_parity_r2_only" in rules
    assert "matter_parity_missing_n" in rules

    # mm.fix squares the parity plot and leaves r2_only / missing_n in needs_human
    frep = fix(fig)
    assert "matter_parity_not_square" in {c["rule"] for c in frep["changed"]}
    assert "matter_parity_not_square" not in frep["remaining"]
    assert {"matter_parity_r2_only", "matter_parity_missing_n"} <= {h["rule"] for h in frep["needs_human"]}
    assert fig.layout["xaxis"]["range"] == fig.layout["yaxis"]["range"]
    assert fig.layout["yaxis"]["scaleanchor"] == "x"
    assert fig.layout["yaxis"]["scaleratio"] == 1
    assert fig.data[0]["x"] == xs and fig.data[0]["y"] == ys

    # Adding MAE and n = 5 resolves the human findings too
    fig.layout["annotations"][0]["text"] = "R<sup>2</sup> = 0.996<br>MAE = 0.09 eV/atom<br>n = 5"
    after = check_matter(fig)
    assert after["ship"] is True
    checked = _checked_map(after)
    assert checked["matter_parity_not_square"]["status"] == "passed"
    assert checked["matter_parity_r2_only"]["status"] == "passed"
    assert checked["matter_parity_missing_n"]["status"] == "passed"


def test_xrd_missing_radiation_and_clean_control() -> None:
    bad = FakePlotlyFigure(
        data=[{"type": "bar", "x": [28.4, 47.3, 56.1], "y": [100, 55, 30]}],
        layout={
            "title": "Si diffraction peak at 28.4 deg",
            "xaxis": {"title": "2&theta; (deg)"},
            "yaxis": {"title": "Intensity (a.u.)"},
        },
    )
    rep_bad = check_matter(bad)
    assert "matter_xrd_missing_radiation" in _rules_in(rep_bad)

    bad.update_xaxes(title="2θ (deg, Cu Kα, λ = 1.5406 Å)")
    rep_good = check_matter(bad)
    assert "matter_xrd_missing_radiation" not in _rules_in(rep_good)
    assert _checked_map(rep_good)["matter_xrd_missing_radiation"]["status"] == "passed"


def test_band_missing_fermi_text_and_shape_controls() -> None:
    bad = FakePlotlyFigure(
        data=[{"type": "scatter", "mode": "lines", "x": [0, 1, 2], "y": [-1.0, 0.5, 2.0]}],
        layout={
            "title": "Electronic band structure of Si",
            "xaxis": {"title": "Wave vector"},
            "yaxis": {"title": "Energy (eV)"},
        },
    )
    rep_bad = check_matter(bad)
    assert "matter_band_missing_fermi" in _rules_in(rep_bad)

    # Adding a Fermi line shape at y=0 resolves it
    with_shape = FakePlotlyFigure(
        data=bad.data,
        layout={
            **bad.layout,
            "shapes": [{"type": "line", "x0": 0, "x1": 1, "xref": "paper", "y0": 0, "y1": 0, "yref": "y"}],
        },
    )
    assert "matter_band_missing_fermi" not in _rules_in(check_matter(with_shape))

    # Or labelling E - E<sub>F</sub> (eV) resolves it
    with_label = FakePlotlyFigure(data=bad.data, layout=bad.layout)
    with_label.update_yaxes(title="E − E<sub>F</sub> (eV)")
    assert "matter_band_missing_fermi" not in _rules_in(check_matter(with_label))


def test_hull_units_and_clean_control() -> None:
    bad = FakePlotlyFigure(
        data=[{"type": "scatter", "mode": "lines+markers", "x": [0.0, 0.5, 1.0], "y": [0.0, -0.42, 0.0]}],
        layout={
            "title": "Li-Fe convex hull reaches -0.42",
            "xaxis": {"title": "Composition fraction"},
            "yaxis": {"title": "Formation energy (eV)"},
        },
    )
    assert "matter_hull_units" in _rules_in(check_matter(bad))

    bad.update_yaxes(title="Formation energy (eV/atom)")
    rep_ok = check_matter(bad)
    assert "matter_hull_units" not in _rules_in(rep_ok)
    assert _checked_map(rep_ok)["matter_hull_units"]["status"] == "passed"


def test_nyquist_not_equal_and_fix() -> None:
    fig = FakePlotlyFigure(
        data=[{"type": "scatter", "mode": "lines+markers", "x": [10, 25, 40], "y": [0, 15, 0]}],
        layout={
            "title": "Nyquist arc diameter 30 Ohm",
            "xaxis": {"title": "Z' (Ω cm²)"},
            "yaxis": {"title": "−Z'' (Ω cm²)"},
        },
    )
    rep = check_matter(fig)
    assert rep["ship"] is False
    assert "matter_nyquist_not_equal" in _rules_in(rep)
    assert _rules_in(rep)["matter_nyquist_not_equal"]["blocks_ship"] is True

    frep = fix(fig)
    assert "matter_nyquist_not_equal" in {c["rule"] for c in frep["changed"]}
    assert "matter_nyquist_not_equal" not in frep["remaining"]
    assert fig.layout["yaxis"]["scaleanchor"] == "x"
    assert fig.layout["yaxis"]["scaleratio"] == 1

    after = check_matter(fig)
    assert after["ship"] is True
    assert _checked_map(after)["matter_nyquist_not_equal"]["status"] == "passed"


def test_public_mm_entrypoints_dispatch_plotly() -> None:
    fig = FakePlotlyFigure(
        data=[{"type": "scatter", "mode": "lines", "x": [400, 4000], "y": [0.2, 0.8]}],
        layout={
            "title": "FTIR peak at 0.8",
            "xaxis": {"title": "Wavenumber (cm<sup>-1</sup>)"},
            "yaxis": {"title": "Transmittance (a.u.)"},
        },
    )
    rep = mm.check_matter(fig)
    assert rep["ship"] is False
    assert "matter_axis_not_reversed" in _rules_in(rep)
    frep = mm.fix(fig)
    assert frep["changed"] and not frep["remaining"]
    assert fig.layout["xaxis"]["autorange"] == "reversed"
    assert mm.check_matter(fig)["ship"] is True


def test_review_plotly_parity_before_after_png_and_immutability(tmp_path) -> None:
    import matplotlib.pyplot as plt

    from mintmatter.review import review, review_brief, review_text

    xs = [-3.2, -2.5, -1.8, -1.0, -0.3, 0.2, 0.4]
    ys = [-3.1, -2.4, -1.9, -0.9, -0.35, 0.15, 0.38]
    errs = [abs(y - x) for x, y in zip(xs, ys, strict=True)]
    bad_pmv_parity = FakePlotlyFigure(
        data=[
            {
                "type": "scattergl",
                "mode": "markers",
                "x": xs,
                "y": ys,
                "name": "MACE-MP-0",
                "marker": {"color": errs, "colorscale": "Jet", "colorbar": {"title": "|ΔE| (eV/atom)"}},
            }
        ],
        layout={
            "title": "MACE parity across 7 structures",
            "xaxis": {"title": "DFT formation energy (eV/atom)", "range": [-3.5, 0.5]},
            "yaxis": {"title": "Predicted formation energy (eV/atom)", "range": [-4.2, 1.2]},
            "shapes": [{"type": "line", "x0": -3.5, "x1": 0.5, "y0": -3.5, "y1": 0.5, "line": {"dash": "dash"}}],
            "annotations": [
                {"text": "R<sup>2</sup> = 0.996", "xref": "paper", "yref": "paper", "x": 0.05, "y": 0.95}
            ],
            "width": 700,
            "height": 450,
        },
    )
    before_snapshot = bad_pmv_parity.to_dict()
    fignums_before = plt.get_fignums()
    out_png = tmp_path / "r.png"

    res = review(bad_pmv_parity, out=out_png, fixed=True)

    # Valid PNG written, sheet itself ships, caller figure & pyplot untouched
    assert out_png.is_file() and out_png.stat().st_size > 5000
    assert res["paths"] == [str(out_png)]
    assert res["sheet"]["ship"] is True
    assert bad_pmv_parity.to_dict() == before_snapshot
    assert plt.get_fignums() == fignums_before

    # Before/after repair accounting
    assert res["ship"] is False
    fx = res["fixed"]
    assert fx is not None
    assert {"matter_banned_colormap", "matter_parity_not_square"} <= {c["rule"] for c in fx["changed"]}
    needs_rules = {g["rule"] for g in fx["needs_human"]}
    assert {"matter_parity_r2_only", "matter_parity_missing_n"} <= needs_rules
    assert "matter_banned_colormap" not in needs_rules
    assert "matter_parity_not_square" not in needs_rules
    assert fx["ship"] is True  # both blocking issues repaired; remaining are warnings

    # Anchors land accurately on colorbar, axes, and metrics without covering data
    anchors = {f["rule"]: f["anchor"]["kind"] for f in res["findings"]}
    assert anchors["matter_banned_colormap"] == "colorbar"
    assert anchors["matter_parity_not_square"] == "axes"
    assert anchors["matter_parity_r2_only"] == "metrics"
    assert not any(m["covers_data"] for m in res["markers"])
    repaired_markers = [m for m in res["markers"] if m["side"] == "after" and m["status"] == "fixed"]
    assert len(repaired_markers) >= 2

    # review_text and review_brief work cleanly on both figure and result dict
    brief = review_brief(res)
    assert brief["path"] == str(out_png)
    assert brief["fixed"]["ship"] is True
    txt = review_text(bad_pmv_parity, fixed=True)
    assert "[REPAIRED]" in txt
    assert "Rainbow colour map" in txt
    assert "Parity plot not square" in txt


def test_review_plotly_ir_before_after_png(tmp_path) -> None:
    from mintmatter.review import review, review_text

    bad_pmv_ir = FakePlotlyFigure(
        data=[
            {
                "type": "scatter",
                "mode": "lines",
                "x": [400, 1000, 1650, 2900, 3400, 4000],
                "y": [0.15, 0.42, 0.88, 0.55, 0.72, 0.12],
                "name": "Sample A",
            }
        ],
        layout={
            "title": "FTIR peak at 1650 cm^-1 reaches 0.88",
            "xaxis": {"title": "Wavenumber (cm^-1)", "range": [400, 4000]},
            "yaxis": {"title": "Absorbance"},
            "width": 700,
            "height": 420,
        },
    )
    before_snapshot = bad_pmv_ir.to_dict()
    out_png = tmp_path / "ir.png"

    res = review(bad_pmv_ir, out=out_png, fixed=True)

    assert out_png.is_file() and out_png.stat().st_size > 5000
    assert bad_pmv_ir.to_dict() == before_snapshot
    assert res["ship"] is False
    assert res["sheet"]["ship"] is True
    fx = res["fixed"]
    assert fx is not None
    assert {c["rule"] for c in fx["changed"]} == {"matter_axis_not_reversed"}
    needs_rules = {g["rule"] for g in fx["needs_human"]}
    assert {"matter_raw_markup", "matter_axis_missing_unit"} <= needs_rules
    assert fx["ship"] is True

    anchors = {f["rule"]: f["anchor"]["kind"] for f in res["findings"]}
    assert anchors["matter_axis_not_reversed"] == "xaxis"
    assert anchors["matter_axis_missing_unit"] == "yaxis"
    assert anchors["matter_raw_markup"] == "text"
    assert "Axis runs the wrong way" in review_text(res)


def test_review_plotly_single_clean_and_supplied_fixed(tmp_path) -> None:
    from mintmatter.review import review, review_sheet, review_text

    # Clean Plotly figure -> no findings, single sheet ships
    clean = FakePlotlyFigure(
        data=[{"type": "bar", "x": [28.4, 47.3, 56.1], "y": [100.0, 55.0, 30.0]}],
        layout={
            "title": "Si strongest peak is 100 at 28.4 deg",
            "xaxis": {"title": "2&theta; (deg, Cu Kα, λ = 1.5406 Å)"},
            "yaxis": {"title": "Intensity (a.u.)"},
        },
    )
    single_png = tmp_path / "clean.png"
    res_clean = review(clean, out=single_png)
    assert single_png.is_file() and single_png.stat().st_size > 5000
    assert res_clean["ship"] is True
    assert res_clean["findings"] == []
    assert review_text(clean).startswith("mintmatter review: no findings")

    # Caller-supplied fixed Plotly figure
    bad_nyq = FakePlotlyFigure(
        data=[{"type": "scatter", "mode": "lines+markers", "x": [10, 25, 40], "y": [0, 15, 0]}],
        layout={
            "title": "Nyquist arc peaks at 15 Ohm",
            "xaxis": {"title": "Z' (Ω cm²)"},
            "yaxis": {"title": "−Z'' (Ω cm²)"},
        },
    )
    good_nyq = FakePlotlyFigure(
        data=bad_nyq.data,
        layout={
            **bad_nyq.layout,
            "yaxis": {"title": "−Z'' (Ω cm²)", "scaleanchor": "x", "scaleratio": 1},
        },
    )
    _sheet, res_supplied = review_sheet(bad_nyq, fixed=good_nyq)
    assert res_supplied["ship"] is False
    assert res_supplied["fixed"]["ship"] is True
    assert res_supplied["fixed"]["method"] == "a fixed Plotly figure supplied by the caller"
    assert res_supplied["fixed"]["needs_human"] == []


def test_multi_subplot_plotly_audit_fix_and_review_png(tmp_path) -> None:
    from mintmatter.review import review

    xs = [-3.1, -2.2, -1.3, -0.4, 0.3]
    ys = [-3.0, -2.3, -1.2, -0.45, 0.25]
    errs = [abs(y - x) for x, y in zip(xs, ys, strict=True)]

    multi = FakePlotlyFigure(
        data=[
            # Subplot 0: XRD pattern missing radiation source
            {"type": "bar", "x": [28.4, 47.3, 56.1, 69.1], "y": [100.0, 55.0, 30.0, 14.0], "xaxis": "x", "yaxis": "y"},
            # Subplot 1: Parity scatter with Jet colormap, non-square limits, R^2 only, missing n
            {
                "type": "scattergl",
                "mode": "markers",
                "x": xs,
                "y": ys,
                "name": "MACE",
                "xaxis": "x2",
                "yaxis": "y2",
                "marker": {"color": errs, "colorscale": "Jet", "colorbar": {"title": "|ΔE| (eV/atom)"}},
            },
        ],
        layout={
            "title": "Si XRD and MACE formation-energy parity",
            "font": {"size": 16},
            "xaxis": {"title": "2&theta; (deg)", "domain": [0.0, 0.44]},
            "yaxis": {"title": "Intensity (a.u.)", "domain": [0.0, 1.0]},
            "xaxis2": {"title": "DFT formation energy (eV/atom)", "range": [-3.5, 0.5], "domain": [0.56, 1.0]},
            "yaxis2": {"title": "Predicted formation energy (eV/atom)", "range": [-4.2, 1.2], "domain": [0.0, 1.0]},
            "shapes": [
                {"type": "line", "xref": "x2", "yref": "y2", "x0": -3.5, "x1": 0.5, "y0": -3.5, "y1": 0.5, "line": {"dash": "dash"}}
            ],
            "annotations": [
                {"text": "XRD Pattern", "xref": "paper", "yref": "paper", "x": 0.22, "y": 1.02, "showarrow": False},
                {"text": "MACE Parity", "xref": "paper", "yref": "paper", "x": 0.78, "y": 1.02, "showarrow": False},
                {"text": "R<sup>2</sup> = 0.994", "xref": "x2 domain", "yref": "y2 domain", "x": 0.05, "y": 0.95},
            ],
            "width": 980,
            "height": 440,
        },
    )

    before_snap = multi.to_dict()
    rep = check_matter(multi)
    assert rep["ship"] is False
    by_rule_axes = {(i["rule"], i.get("axes")) for i in rep["issues"]}
    assert ("matter_xrd_missing_radiation", 0) in by_rule_axes
    assert ("matter_banned_colormap", 1) in by_rule_axes
    assert ("matter_parity_not_square", 1) in by_rule_axes
    assert ("matter_parity_r2_only", 1) in by_rule_axes
    assert ("matter_parity_missing_n", 1) in by_rule_axes

    # Before/after review PNG does not mutate input, repairs subplot 1, keeps subplot 0 XRD untouched
    out_png = tmp_path / "multi_review.png"
    rres = review(multi, out=out_png, fixed=True)
    assert out_png.is_file() and out_png.stat().st_size > 8000
    assert multi.to_dict() == before_snap
    assert rres["sheet"]["ship"] is True
    fx = rres["fixed"]
    assert fx is not None
    assert {(c["rule"], c["axes"]) for c in fx["changed"]} == {
        ("matter_banned_colormap", 1),
        ("matter_parity_not_square", 1),
    }
    assert fx["ship"] is True
    assert {g["rule"] for g in fx["needs_human"]} >= {
        "matter_xrd_missing_radiation",
        "matter_parity_r2_only",
        "matter_parity_missing_n",
    }
    assert not any(m["covers_data"] for m in rres["markers"])

    # Verify in-place mm.fix mutates only subplot 1 (xaxis2/yaxis2 + trace 1) and leaves subplot 0 alone
    frep = fix(multi)
    assert {(c["rule"], c["axes"]) for c in frep["changed"]} == {
        ("matter_banned_colormap", 1),
        ("matter_parity_not_square", 1),
    }
    assert multi.data[1]["marker"]["colorscale"] == "Viridis"
    assert multi.layout["xaxis2"]["range"] == multi.layout["yaxis2"]["range"]
    assert multi.layout["yaxis2"]["scaleanchor"] == "x2"
    assert multi.layout["yaxis2"]["scaleratio"] == 1
    assert "range" not in multi.layout["xaxis"]


def test_mcp_matter_check_runs_domain_audit_on_python_script(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """matter_check MCP tool audits both Matplotlib and Plotly figures in .py scripts with matter_* rules."""
    from mintfig import mcp_server
    from mintfig.mcp_server import MCPServer

    from mintmatter import mcp as matter_mcp

    monkeypatch.setattr(mcp_server, "_EXTENSION_TOOLS", {})
    monkeypatch.setattr(mcp_server, "_tool_entry_points", list)
    matter_mcp.register()
    server = MCPServer()

    script = tmp_path / "materials_script.py"
    script.write_text(
        "import matplotlib.pyplot as plt\n"
        "# 1. Defective Matplotlib FTIR figure (ascending wavenumber)\n"
        "fig, ax = plt.subplots(figsize=(5, 3.2))\n"
        "ax.plot([400, 1650, 4000], [0.1, 0.9, 0.2])\n"
        "ax.set_xlabel('Wavenumber (cm^-1)')\n"
        "ax.set_ylabel('Absorbance (a.u.)')\n"
        "ax.set_title('FTIR peak at 0.9')\n"
        "\n"
        "# 2. Defective duck-typed Plotly parity figure (Jet colormap + non-square + R2 only)\n"
        "class MockPlotly:\n"
        "    def __init__(self):\n"
        "        self.data = [{\n"
        "            'type': 'scattergl', 'mode': 'markers',\n"
        "            'x': [-2.0, -1.0, 0.0], 'y': [-1.9, -1.1, 0.1],\n"
        "            'marker': {'color': [0.1, 0.1, 0.1], 'colorscale': 'Jet'},\n"
        "        }]\n"
        "        self.layout = {\n"
        "            'title': 'Parity check',\n"
        "            'xaxis': {'title': 'DFT energy (eV/atom)', 'range': [-2.5, 0.5]},\n"
        "            'yaxis': {'title': 'Predicted energy (eV/atom)', 'range': [-3.0, 1.0]},\n"
        "            'annotations': [{'text': 'R<sup>2</sup> = 0.99', 'xref': 'paper', 'yref': 'paper', 'x': 0.1, 'y': 0.9}],\n"
        "        }\n"
        "    def to_dict(self):\n"
        "        return {'data': self.data, 'layout': self.layout}\n"
        "pfig = MockPlotly()\n",
        encoding="utf-8",
    )

    reply = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 42,
            "method": "tools/call",
            "params": {"name": "matter_check", "arguments": {"path": str(script)}},
        }
    )
    result = reply["result"]
    assert not result["isError"]
    sc = result["structuredContent"]
    assert sc["tool"] == "matter_check"
    assert sc["figure_count"] == 2
    assert sc["ship"] is False
    rules = {i["rule"] for i in sc["issues"]}
    assert "matter_axis_not_reversed" in rules
    assert "matter_banned_colormap" in rules
    assert "matter_parity_not_square" in rules
    assert "matter_parity_r2_only" in rules
    assert all(i.get("fix_hint") for i in sc["issues"])


def test_mintmatter_cold_import_has_no_plotly_or_optional_deps() -> None:
    """Cold `import mintmatter` does not import plotly, kaleido, pymatviz, or _plotly_audit."""
    import subprocess
    import sys

    code = (
        "import sys, mintmatter\n"
        "forbidden = ('plotly', 'pymatviz', 'kaleido', 'mintmatter._plotly_audit')\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "assert not loaded, f'Eagerly imported on import mintmatter: {loaded}'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout



