"""General rules: every rule catches its seeded defect and passes a clean control.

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

FAMILY = "general"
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


def test_a_rule_that_does_not_apply_is_not_reported_as_passed(results: list[dict]) -> None:
    bars = next(r for r in results if r["case_id"] == "mpl_bars_unrelated")
    assert bars["status"]["matter_banned_colormap/heuristic"] == "not_applicable"


def test_a_jet_map_is_reported_once_with_mintfigs_finding_as_its_duplicate() -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    from mintmatter import check_matter

    fig, ax = plt.subplots()
    im = ax.imshow(np.arange(64.0).reshape(8, 8), cmap="jet")
    fig.colorbar(im, ax=ax, label="Counts")
    ax.set_xlabel("x (nm)")
    ax.set_ylabel("y (nm)")
    issues = check_matter(fig)["issues"]
    plt.close(fig)
    rules = [i["rule"] for i in issues]
    assert rules.count("matter_banned_colormap") == 1 and "rainbow_colormap" not in rules
    found = next(i for i in issues if i["rule"] == "matter_banned_colormap")
    assert [d["rule"] for d in found["duplicates"]] == ["rainbow_colormap"]
    assert found["where"] == {"part": "colorbar"}


def test_findings_say_where_they_point() -> None:
    import matplotlib.pyplot as plt

    from mintmatter.rules import run_rules

    fig, ax = plt.subplots()
    ax.plot([0, 1, 2], [0, 1, 4])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Pressure")
    ax.text(0.5, 0.5, "E_g = 1.1 eV")
    issues = {i["rule"]: i for i in run_rules(fig)[0]}
    plt.close(fig)
    assert issues["matter_axis_missing_unit"]["where"] == {"part": "yaxis", "text": "Pressure"}
    assert issues["matter_raw_markup"]["where"] == {"part": "text", "text": "_g"}


@pytest.mark.parametrize(("label", "ok"), [
    ("Training-set size N", True), ("Sample size", True), ("Number of atoms", True),
    ("Particle size", False), ("Crystallite size (nm)", True), ("Round", True), ("Trial", True),
    ("Count", True), ("Cycle number", True), ("N", True), ("Run time", False), ("Energy", False),
])  # fmt: skip
def test_a_count_needs_no_unit_but_a_length_does(label: str, ok: bool) -> None:
    from mintmatter.rules._base import label_has_unit

    assert label_has_unit(label) is ok
