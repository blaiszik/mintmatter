"""Spectroscopy rules: every rule catches its seeded defect and passes a clean control.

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
from mintmatter.rules.spectroscopy import DOUBLET_RATIO, SPIN_ORBIT_SPLITTING

FAMILY = "spectroscopy"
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


def test_reference_tables() -> None:
    assert DOUBLET_RATIO["p"] == 2.0 and DOUBLET_RATIO["d"] == 1.5
    lo, hi = SPIN_ORBIT_SPLITTING["Ti 2p"]
    assert lo <= 5.7 <= hi
