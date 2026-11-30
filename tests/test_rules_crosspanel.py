"""Cross-panel rules: every rule catches its seeded defect and passes a clean control.

Cases come from the matter-bench corpus (``evals/matter_bench/corpus.py``): third-party
Matplotlib figures for the heuristic tier, mintmatter figures (wrong inputs, or edited after
rendering) for the data tier.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals" / "matter_bench"))
from corpus import BUILDER_ENFORCED, family_cases
from run_bench import run_case

from mintmatter.rules import RULES
from mintmatter.rules.crosspanel import reduced

FAMILY = "crosspanel"
TIERS = [(r.id, r.tier) for r in RULES if r.family == FAMILY]


@pytest.fixture(scope="module")
def results() -> list[dict]:
    return [run_case(c) for c in family_cases(FAMILY)]


def test_family_has_rules() -> None:
    assert TIERS


@pytest.mark.parametrize(("rule_id", "tier"), TIERS)
def test_seeded_defect_is_caught(results: list[dict], rule_id: str, tier: str) -> None:
    if (rule_id, tier) in BUILDER_ENFORCED:
        pytest.skip(BUILDER_ENFORCED[(rule_id, tier)])
    key = f"{rule_id}/{tier}"
    assert [r["case_id"] for r in results if r["split"] == "defective" and r["status"].get(key) == "failed"]
    assert not [r["case_id"] for r in results if rule_id in r["expected"] and rule_id not in r["fired"]]


@pytest.mark.parametrize(("rule_id", "tier"), TIERS)
def test_clean_control_passes(results: list[dict], rule_id: str, tier: str) -> None:
    key = f"{rule_id}/{tier}"
    if (rule_id, tier) == ("matter_diverging_not_centred", "data"):
        pytest.skip(BUILDER_ENFORCED[(rule_id, tier)])
    assert [r["case_id"] for r in results if r["split"] == "clean" and r["status"].get(key) == "passed"]
    assert not [r["case_id"] for r in results if r["split"] == "clean" and rule_id in r["fired"]]


def test_reduced_formula() -> None:
    assert reduced("Sr2Ti2O6") == reduced("SrTiO3") == "O3Sr1Ti1"
    assert reduced("α-phase") is None


def test_cross_panel_findings_name_the_axes_they_compared(results: list[dict]) -> None:
    from corpus import family_cases

    from mintmatter.rules import run_rules

    seen = 0
    for case in family_cases(FAMILY):
        if case.split != "defective":
            continue
        obj = case.build()
        fig = getattr(obj, "fig", obj)
        for issue in run_rules(fig)[0]:
            if issue["rule"].startswith("matter_cross_"):
                compared = issue["where"]["axes_compared"]
                assert compared and all(0 <= i < len(fig.axes) for i in compared)  # one when compared with figure text
                seen += 1
    assert seen


def test_cross_panel_rules_use_the_wavelength_the_pattern_was_built_with() -> None:
    import mintmatter as mm
    from mintmatter.rules._base import AxesView
    from mintmatter.rules.diffraction import panel_wavelength, wavelength

    kw = {**mm.xrd.example(), "radiation": "Cu Kα", "wavelength": 1.540562}
    exp = mm.render("t", mm.xrd(**kw))
    ax = exp.axes["a"]
    view = AxesView(exp.fig.axes.index(ax), ax, exp.fig, ax._mintmatter)
    assert wavelength("Cu Kα") != 1.540562 and panel_wavelength(view) == 1.540562


@pytest.mark.parametrize(("r_fit", "fires"), [(1.92, False), (2.25, True)])
def test_exafs_shell_against_a_polyhedral_crystal(r_fit: float, fires: bool) -> None:
    """A polyhedral drawing leaves Co–O out of its bonds; the rule reads the polyhedra."""
    import mintmatter as mm
    from mintmatter.rules import run_rules

    fixtures = Path(__file__).resolve().parent / "fixtures"
    crystal = mm.crystal(mm.read(fixtures / "LiCoO2.cif"), polyhedra="Co")
    ex = {**mm.exafs.example(), "shells": [{"path": "Co–O", "n": 6, "r": r_fit, "sigma2": 0.004}], "edge": "Co K-edge"}
    issues, checked = run_rules(mm.render("t", mm.exafs(**ex), crystal).fig)
    status = next(c["status"] for c in checked if c["id"] == "matter_cross_exafs_bond")
    assert status == ("failed" if fires else "passed")
    assert ("matter_cross_exafs_bond" in {i["rule"] for i in issues}) is fires
