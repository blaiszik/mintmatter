"""matter.reaction_profile and matter.volcano: limiting steps, overpotential, the apex."""

from __future__ import annotations

import mintfig as mint
import pytest

import mintmatter as mm


def _facts(panel) -> dict:
    return {(f.quantity, f.item, f.provenance): f for f in panel.matter_facts}


def test_limiting_step_and_overpotential_per_pathway() -> None:
    facts = _facts(mm.reaction_profile(**mm.reaction_profile.example()))
    assert facts[("limiting_step", "Ni–Fe–N6", "computed")].value == "*O → *OOH"
    assert facts[("limiting_step_dg", "Ni–Fe–N6", "computed")].value == pytest.approx(0.26)
    assert facts[("limiting_step_dg", "RuO2(110)", "computed")].value == pytest.approx(0.56)
    assert facts[("overpotential", "Ni–Fe–N6", "computed")].value == pytest.approx(0.26)


@pytest.mark.parametrize(("process", "eta"), [("oxidation", 0.26 - 1.23), ("reduction", 0.26 + 1.23)])
def test_overpotential_away_from_equilibrium(process: str, eta: float) -> None:
    # Energies drawn at U = 0: shifting each one-electron step to U_eq = 1.23 V.
    kw = {**mm.reaction_profile.example(), "potential": 0.0, "process": process}
    facts = _facts(mm.reaction_profile(**kw))
    assert facts[("overpotential", "Ni–Fe–N6", "computed")].value == pytest.approx(eta)


def test_supplied_rds_and_overpotential_are_checked() -> None:
    kw = mm.reaction_profile.example()
    agree = mm.reaction_profile(**kw, rds=("Ni–Fe–N6", 2, "RDS ΔG = +0.26 eV"), overpotential=0.26)
    assert not [i for i in agree.issues if i["rule"] == "matter_fact_mismatch"]
    off = mm.reaction_profile(**kw, rds=("Ni–Fe–N6", 1, "RDS ΔG = +0.40 eV"), overpotential=0.5)
    assert len([i for i in off.issues if i["rule"] == "matter_fact_mismatch"]) == 3


def test_no_overpotential_without_potentials() -> None:
    kw = {k: v for k, v in mm.reaction_profile.example().items() if k not in ("potential", "equilibrium_potential")}
    assert not [f for f in mm.reaction_profile(**kw).matter_facts if f.quantity == "overpotential"]


def test_unstated_conditions_are_not_asserted() -> None:
    kw = {k: v for k, v in mm.reaction_profile.example().items() if k != "conditions"}
    panel = mm.reaction_profile(**kw)
    assert "RHE" not in (panel.measure_note or "") and "298 K" not in (panel.measure_note or "")
    assert panel.matter_data["conditions"] is None
    (adv,) = [i for i in panel.issues if i["rule"] == "matter_condition_unstated"]
    assert not adv["blocks_ship"] and "conditions=" in adv["fix_hint"]
    stated = mm.reaction_profile(**mm.reaction_profile.example())
    assert not [i for i in stated.issues if i["rule"] == "matter_condition_unstated"]


def test_volcano_apex_and_best_catalyst() -> None:
    panel = mm.volcano(**mm.volcano.example())
    facts = _facts(panel)
    assert facts[("volcano_apex", None, "computed")].value == pytest.approx(1.55, abs=0.01)
    assert facts[("volcano_apex", None, "computed")].unit == "eV"
    assert facts[("best_catalyst", None, "computed")].value == "Ni–Fe–N6"
    assert facts[("apex_distance", "Ni–Fe–N6", "computed")].value == pytest.approx(0.01, abs=0.011)
    assert not [i for i in panel.issues if i["rule"] == "matter_fact_mismatch"]
    off = mm.volcano(**{**mm.volcano.example(), "apex_x": 1.8})
    assert [i for i in off.issues if i["rule"] == "matter_fact_mismatch"]


@pytest.mark.parametrize(
    ("kind", "over"),
    [
        ("reaction_profile", {"pathways": {"a": [0.0, 0.1]}}),
        ("reaction_profile", {"highlight": "nope"}),
        ("reaction_profile", {"rds": ("Ni–Fe–N6", 9, "x")}),
        ("reaction_profile", {"process": "sideways"}),
        ("volcano", {"catalysts": [(1.0, -0.5)]}),
        ("volcano", {"catalysts": []}),
        ("volcano", {"highlight": "nope"}),
        ("volcano", {"catalysts": [(1.0, -0.5, "A", True), (1.2, -0.4, "A", True)]}),
    ],
)
def test_bad_input(kind: str, over: dict) -> None:
    builder = getattr(mm, kind)
    with pytest.raises(mint.ExplainError) as info:
        builder(**{**builder.example(), **over})
    assert info.value.fix_hint


@pytest.mark.parametrize("kind", ["reaction_profile", "volcano"])
@pytest.mark.parametrize("journal", ["aps", "wiley"])
def test_ships_at_large_type_single_columns(kind: str, journal: str) -> None:
    builder = getattr(mm, kind)
    exp = mint.explain("The dual site is the better catalyst", builder(**builder.example()), target=journal, width="single")
    assert exp.ship, exp.issues
    assert not {i["rule"] for i in exp.issues} & {"font_sizes", "text_overlaps"}
