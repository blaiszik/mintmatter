"""Diffraction rules: every rule catches its seeded defect and passes a clean control.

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
from mintmatter.rules.diffraction import d_spacing, hkl, is_cubic, two_theta, wavelength

FAMILY = "diffraction"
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


def test_crystallography_helpers() -> None:
    assert wavelength("Cu Kα (λ = 1.5406 Å)") == pytest.approx(1.5406)
    assert wavelength("Mo Kα1") == pytest.approx(0.7093)
    assert wavelength("0.1 nm") == pytest.approx(1.0)
    assert hkl("(110)") == (1, 1, 0) and hkl("(1 -1 0)") == (1, -1, 0) and hkl("δ-phase") is None
    d = d_spacing([[3.905, 0, 0], [0, 3.905, 0], [0, 0, 3.905]], (1, 1, 0))
    assert d == pytest.approx(3.905 / 2**0.5)
    assert two_theta(d, 1.5406) == pytest.approx(32.40, abs=0.02)
    assert is_cubic("α-CsPbI3 (Pm-3m)") and not is_cubic("TiO2 (P42/mnm)")
