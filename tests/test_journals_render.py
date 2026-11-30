"""render(): exact journal widths, the manuscript mode, aliases and bundles."""

from __future__ import annotations

import mintfig as mint
import pytest
from mintfig.specs import JOURNALS

import mintmatter as mm
from mintmatter.journals import MANUSCRIPT_STYLE

TAKEAWAY = "The film is phase-pure cubic perovskite"


def _panel():
    return mm.xrd(**mm.xrd.example())


@pytest.mark.parametrize(("journal", "columns"), [("nature", "single"), ("nature", "double"), ("science", "single")])
def test_exact_width(journal: str, columns: str) -> None:
    exp = mm.render(TAKEAWAY, _panel(), journal=journal, columns=columns)
    assert isinstance(exp, mint.Explanation)
    assert exp.width_mm == pytest.approx(JOURNALS[journal].widths_mm[columns], abs=0.1)
    assert exp.spec is JOURNALS[journal]
    assert exp.ship, exp.issues


def test_no_journal_is_a_screen_figure() -> None:
    exp = mm.render(TAKEAWAY, _panel())
    assert exp.spec.name == "screen" and exp.width == "slide"


def test_kicker_is_not_rewritten() -> None:
    exp = mm.render(TAKEAWAY, _panel(), journal="nature", columns="single", kicker="XRD")
    assert exp.kicker == "XRD"
    texts = " ".join(t.get_text() for t in exp.fig.texts)
    assert "89 mm" not in texts.lower() and "NATURE" not in texts


def test_manuscript_has_no_headline_and_keeps_takeaway_in_caption() -> None:
    ms = mm.render(TAKEAWAY, _panel(), _panel(), journal="nature", columns="double", mode="manuscript")
    assert isinstance(ms, mm.Manuscript)
    assert ms.width_mm == pytest.approx(183.0, abs=0.1)
    drawn = [t.get_text() for t in ms.fig.texts if t.get_visible()]
    assert TAKEAWAY not in drawn
    assert not any(getattr(t, "_mintfig_headline", False) and t.get_visible() for t in ms.fig.texts)
    assert [t.get_text() for t in ms.fig.texts if getattr(t, "_mintfig_panel_label", False)] == ["a", "b"]
    assert ms.caption.startswith(TAKEAWAY)
    assert "$" not in ms.caption and "_" not in ms.caption
    summ = ms.summary()
    assert summ["mode"] == "manuscript" and summ["caption"] == ms.caption
    assert ms.preflight() is not None


def test_manuscript_needs_a_journal() -> None:
    with pytest.raises(mint.ExplainError):
        mm.render(TAKEAWAY, _panel(), mode="manuscript")


def test_manuscript_bundle_pdf_width(tmp_path) -> None:
    ms = mm.render(TAKEAWAY, _panel(), journal="nature", columns="single", mode="manuscript")
    result = ms.bundle(tmp_path / "fig")
    assert (tmp_path / "fig" / "caption.txt").read_text("utf-8").startswith(TAKEAWAY)
    pypdf = pytest.importorskip("pypdf")
    page = pypdf.PdfReader(str(result.figure_pdf)).pages[0]
    assert float(page.mediabox.width) * 25.4 / 72.0 == pytest.approx(89.0, abs=0.1)


@pytest.mark.parametrize(
    ("alias", "key"),
    [("jacs", "acs"), ("chem_mater", "acs"), ("acs_nano", "acs"), ("adv_mater", "wiley"), ("angew", "wiley"),
     ("am", "wiley"), ("ees", "rsc"), ("chem_sci", "rsc"), ("prb", "aps"), ("prl", "aps"),
     ("nature_materials", "nature"), ("nature_energy", "nature"), ("nature_catalysis", "nature")],
)  # fmt: skip
def test_aliases_resolve_lazily(alias: str, key: str) -> None:
    profile = mm.get_journal(alias)
    assert profile.name == key
    if key in JOURNALS:
        assert profile.spec is JOURNALS[key]
    else:
        with pytest.raises(mint.ExplainError, match=key):
            _ = profile.spec


def test_unknown_journal() -> None:
    with pytest.raises(mint.ExplainError, match="Unknown journal"):
        mm.get_journal("journal_of_nothing")


def test_acs_tags_follow_the_spec() -> None:
    if "acs" not in JOURNALS:
        pytest.skip("mintfig.specs.JOURNALS has no 'acs' yet")
    exp = mm.render(TAKEAWAY, _panel(), _panel(), journal="acs", columns="double")
    tags = [t.get_text() for t in exp.fig.texts if getattr(t, "_mintfig_panel_label", False)]
    style = getattr(JOURNALS["acs"], "panel_label_style", "plain")
    assert tags == (["(a)", "(b)"] if style == "paren" else ["a", "b"])


def _crystal():
    return mm.crystal(**mm.crystal.example())


def test_manuscript_is_white_with_tags_and_content_only() -> None:
    ms = mm.render(TAKEAWAY, _panel(), _crystal(), journal="acs", columns="double", mode="manuscript")
    assert ms.explanation.theme.name == MANUSCRIPT_STYLE and ms.fig.get_facecolor()[:3] == (1.0, 1.0, 1.0)
    drawn = " ".join(t.get_text() for t in ms.fig.texts if t.get_visible())
    titles = [p.title for p in ms.explanation.panels.values()]
    assert titles[0] and "Rietveld fit of" not in drawn and "Relative intensity (%)" not in drawn
    assert [t.get_text() for t in ms.fig.texts if getattr(t, "_mintfig_panel_label", False)] == ["(a)", "(b)"]
    assert "(a) Rietveld fit of α-CsPbI₃ with a trace δ-phase. Relative intensity (%); Cu Kα" in ms.caption
    kept = mm.render(TAKEAWAY, _panel(), _crystal(), journal="acs", mode="manuscript", panel_titles=True)
    assert "Rietveld fit of" in " ".join(t.get_text() for t in kept.fig.texts)
    assert mm.render(TAKEAWAY, _panel(), journal="acs", mode="manuscript", style="folio").explanation.theme.name == "folio"


@pytest.mark.parametrize(("journal", "first"), [("nature", "a, "), ("science", "(A) "), ("aps", "(a) "), ("wiley", "a) ")])
def test_legend_keys_follow_the_journal(journal: str, first: str) -> None:
    ms = mm.render(TAKEAWAY, _panel(), _crystal(), journal=journal, columns="double", mode="manuscript")
    assert f". {first}Rietveld fit" in ms.caption
    title = ms.explanation.panels["b"].title
    assert ms.caption.count(title) == 1  # the title once, not title; title (n atoms)
    assert "Shaded regions" not in ms.caption and "$" not in ms.caption


def test_headline_formulae_are_typeset_and_plain_words_kept() -> None:
    exp = mm.render("LiCoO2 is phase-pure", _panel(), journal="nature", columns="single", kicker="Cathode",
                    source="Synthetic data")
    assert exp.takeaway == "LiCoO₂ is phase-pure" and exp.kicker == "Cathode" and exp.source == "Synthetic data"


def test_claims_are_strict_by_default() -> None:
    claim = "Rwp = 40% for the refined film"  # the fit's computed Rwp is about 11.9%
    strict = mm.render(claim, _panel(), journal="nature", columns="single")
    loose = mm.render(claim, _panel(), journal="nature", columns="single", strict_claims=False)
    rule = "claim_number_mismatch"
    assert any(i["rule"] == rule and i["blocks_ship"] for i in strict.issues) and not strict.ship
    assert any(i["rule"] == rule and not i["blocks_ship"] for i in loose.issues)
    ms = mm.render(claim, _panel(), journal="nature", columns="single", mode="manuscript")
    assert ms.summary()["ship"] is False and ms.summary()["ship"] == ms.audit()["ship"]


def test_manuscript_drops_a_wrapped_source_line_and_the_chat_only_checks() -> None:
    src = "Synthetic data from the NaCl_CuKa.xy fixture; no refinement; long enough to wrap twice at 89 mm wide"
    kw = mm.xrd.example()
    panels = [mm.xrd(**kw), mm.xrd(**{**kw, "calculated": None}), mm.xrd(**kw), mm.xrd(**kw), mm.xrd(**kw)]
    ms = mm.render("Five patterns", *panels, journal="nature", columns="single", mode="manuscript", source=src)
    drawn = " ".join(t.get_text() for t in ms.fig.findobj(lambda a: hasattr(a, "get_text")) if t.get_text())
    assert "wrap" not in drawn and "NaCl_CuKa.xy" in ms.caption
    assert "many_panels" not in {i["rule"] for i in ms.summary()["issues"]}


def test_manuscript_does_not_repeat_an_axis_label_in_a_header() -> None:
    import numpy as np

    hist = mint.histogram(np.random.default_rng(0).normal(10, 2, 200), label="Edge length (nm)")
    ms = mm.render("Edges cluster near 10 nm", hist, journal="nature", columns="single", mode="manuscript")
    assert ms.fig.axes[0].get_xlabel() == "Edge length (nm)"
    assert not [t for t in ms.fig.texts if "Edge length" in t.get_text()]


def test_a_measure_named_on_the_axis_is_not_reported_unnamed() -> None:
    import numpy as np

    h = mint.histogram(list(np.random.default_rng(1).lognormal(2.6, 0.2, 100)), label="Edge length", unit="nm",
                       title="Sizes")
    ms = mm.render("Median edge length is 13.5 nm", h, journal="science", mode="manuscript")
    assert "measure_unnamed" not in {i["rule"] for i in ms.audit()["issues"]}


def test_source_line_typesets_formulae_but_not_file_names() -> None:
    exp = mm.render("t", mm.xrd(**mm.xrd.example()), source="FeN4 model; NaCl_CuKa.xy and runs/run1.csv")
    assert exp.source == "FeN₄ model; NaCl_CuKa.xy and runs/run1.csv"
    line = next(t.get_text() for t in exp.fig.texts if "model" in t.get_text())
    assert "FeN$_{\\mathregular{4}}$ model" in line and "NaCl_CuKa.xy" in line  # drawn with a real subscript
