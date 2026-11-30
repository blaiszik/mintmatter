"""A takeaway number that names a computed quantity is checked against it (mintfig claim check
fed by ``Panel.quantities``, which ``matter_panel`` fills from the facts)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import mintfig as mint
import numpy as np
import pytest
from mintfig.epistemic import audit_epistemic

import mintmatter as mm
from mintmatter._core import _MATTER_KINDS, Fact, fact_quantity
from mintmatter.audit import check_matter


def example(kind: str, **over):
    kw = _MATTER_KINDS[f"matter.{kind}"].example()
    kw.update(over)
    return _MATTER_KINDS[f"matter.{kind}"].builder(**kw)


def verdict(takeaway: str, *panels) -> str:
    rules = {i["rule"] for i in audit_epistemic(takeaway, {chr(97 + i): p for i, p in enumerate(panels)})}
    if "claim_number_mismatch" in rules:
        return "mismatch"
    return "unverified" if "claim_number_unverified" in rules else "confirmed"


def value(panel, quantity: str, item: str | None = None) -> float:
    return float(next(f.value for f in panel.matter_facts if f.quantity == quantity and f.provenance == "computed"
                      and (item is None or f.item == item)))  # fmt: skip


CASES = [
    ("parity", "mae", None, "The MLIP reaches {} meV/Å MAE on forces"),
    ("band_dos", "band_gap", None, "CsPbI3 has a direct band gap of {} eV"),
    ("xrd", "r_wp", None, "The refinement converges with Rwp = {}%"),
    ("cv", "e_half", "Co-doped NiOOH", "Co-doped NiOOH keeps E½ at {} V vs RHE"),
    ("nyquist", "r_ct", "Co-doped NiOOH", "Co-doped NiOOH has an Rct of only {} Ω cm²"),
    ("isotherm", "bet_area", "MOF-5", "MOF-5 reaches a BET area of {} m² g⁻¹"),
    ("arrhenius", "activation_energy", "LGPS", "LGPS conducts with an activation energy of {} eV"),
    ("convex_hull", "energy_above_hull", "LiSi", "LiSi sits {} meV/atom above the hull"),
    ("micrograph", "d_spacing", "lowest-order FFT spot", "HRTEM shows a d-spacing of {} nm"),
    ("reaction_profile", "overpotential", "Ni–Fe–N6", "Ni–Fe–N6 needs an overpotential of {} V"),
    ("crystal", "cell_a", None, "The SrTiO3 lattice parameter is {} Å"),
    ("volcano", "volcano_apex", None, "The volcano apex sits at {} eV"),
]


def g3(v: float) -> str:
    return f"{v:.0f}" if abs(v) >= 1000 else f"{v:.3g}"


@pytest.mark.parametrize(("kind", "quantity", "item", "template"), CASES)
def test_right_number_confirmed_wrong_number_mismatched(kind, quantity, item, template) -> None:
    panel = example(kind)
    v = value(panel, quantity, item)
    assert verdict(template.format(g3(v)), panel) == "confirmed"
    assert verdict(template.format(g3(v * 1.57)), panel) == "mismatch"


def test_the_reported_reproduction_now_mismatches() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 600)
    panel = mm.parity(x, x + rng.normal(0, 0.02, 600))
    exp = mm.render("MLIP reaches 99 meV/Å MAE on forces", panel)
    issue = next(i for i in exp.issues if i["rule"] == "claim_number_mismatch")
    assert f"MAE = {value(panel, 'mae'):.3g} meV/Å" in issue["message"]
    assert "claim_number_unverified" not in {i["rule"] for i in exp.issues}


@pytest.mark.parametrize(
    ("kind", "takeaway_of"),
    [
        ("band_dos", lambda p: f"A {value(p, 'band_gap') * 1000:.0f} meV gap opens at R"),
        ("cv", lambda p: f"Co-doped NiOOH shows a peak separation of {value(p, 'delta_e_p', 'Co-doped NiOOH') / 1000:.3g} V"),
        ("parity", lambda p: f"Force MAE is {value(p, 'mae') / 1000:.3g} eV/Å"),
        ("parity", lambda p: f"Predictions reach R² of {value(p, 'r2') * 100:.2f}%"),
        ("xrd", lambda p: f"Rwp is {value(p, 'r_wp') / 100:.3f}"),
        ("micrograph", lambda p: f"The fringes give a d-spacing of {value(p, 'd_spacing') * 10:.3g} Å"),
        ("convex_hull", lambda p: f"LiSi sits {value(p, 'energy_above_hull', 'LiSi') / 1000:.3g} eV/atom above the hull"),
    ],
)
def test_unit_scaling(kind, takeaway_of) -> None:
    panel = example(kind)
    assert verdict(takeaway_of(panel), panel) == "confirmed"


def test_supplied_value_cannot_confirm_against_the_computed_one() -> None:
    kw = _MATTER_KINDS["matter.band_dos"].example()
    kw["band_gap"] = (3.0, 0.0, 2.1, "Eg = 2.1 eV")
    panel = mm.band_dos(**kw)
    assert "matter_fact_mismatch" in {i["rule"] for i in panel.issues}
    issues = audit_epistemic("The band gap is 2.1 eV", {"a": panel})
    msg = next(i["message"] for i in issues if i["rule"] == "claim_number_mismatch")
    assert "1.73 eV" in msg and "supplied 2.1 disagrees" in msg


def test_strict_claims_block_ship() -> None:
    panel = example("isotherm")
    exp = mint.explain("MOF-5 reaches a BET area of 3520 m² g⁻¹", panel, strict_claims=True)
    assert not exp.ship and any(i["rule"] == "claim_number_mismatch" and i["severity"] == "error" for i in exp.issues)


def test_check_matter_checks_a_claim_on_a_bare_figure() -> None:
    exp = mm.render("Forces from the MLIP", example("parity"))
    rep = check_matter(exp.fig, "The MLIP reaches 99 meV/Å MAE on forces")
    assert any(i["rule"] == "claim_number_mismatch" and "MAE" in i["message"] for i in rep["issues"])


def test_text_facts_state_no_quantity_and_numbers_carry_their_words() -> None:
    assert fact_quantity(Fact("formula", "SrTiO3")) is None
    q = fact_quantity(Fact("r_ct", 14.58, "Ω cm²", item="Co-doped NiOOH"))
    assert q is not None and q["unit"] == "Ω cm²" and q["item"] == "Co-doped NiOOH"
    assert {"Rct", "R_ct", "charge-transfer resistance"} <= set(q["aliases"])
    assert example("xrd").quantities and all("name" in q for q in example("xrd").quantities)


# --------------------------------------------------------------------------- paraphrases


def _paraphrase_results() -> list[dict]:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals" / "matter_bench"))
    from corpus import paraphrase_claim_cases
    from run_bench import run_claim

    return [run_claim(c) for c in paraphrase_claim_cases()]


def test_paraphrases_never_mismatch_a_right_number_and_mostly_catch_a_wrong_one() -> None:
    results = _paraphrase_results()
    right = [r for r in results if r["expect"] == "confirmed"]
    wrong = [r for r in results if r["expect"] == "mismatch"]
    assert len({r["kind"] for r in results}) >= 25 and len(wrong) >= 50
    assert not [r["takeaway"] for r in right if r["mismatch"]]
    caught = sum(r["ok"] for r in wrong) / len(wrong)
    assert caught >= 0.65, [r["takeaway"] for r in wrong if not r["ok"]]


def test_item_and_unit_bind_without_the_quantity_word() -> None:
    from pathlib import Path

    cif = Path(__file__).parent / "fixtures" / "LiCoO2.cif"
    panel = mm.auto(cif)
    bond = value(panel, "mean_bond_length")
    assert verdict("Co sits in octahedra with a mean Co–O distance of 2.4 Å", panel) == "mismatch"
    assert verdict(f"Co sits in octahedra with a mean Co–O distance of {bond:.3g} Å", panel) == "confirmed"


def test_partially_named_items_stay_unverified() -> None:
    panel = example("cycling")
    assert verdict("Coated NMC811 keeps 50% of its capacity after 300 cycles", panel) == "unverified"


def test_overpotential_in_volts_and_millivolts() -> None:
    # catalysis states the overpotential in V, kinetics in mV, under one quantity id
    profile, lsv = example("reaction_profile"), example("lsv")
    assert verdict("Ni–Fe–N6 needs an overpotential of 260 mV", profile, lsv) == "confirmed"
    assert verdict("NiFe-LDH needs an overpotential of 0.268 V", profile, lsv) == "confirmed"
    assert verdict("NiFe-LDH needs an overpotential of 0.40 V", profile, lsv) == "mismatch"


def test_scientific_notation_on_a_real_kind() -> None:
    panel = example("msd")
    d = value(panel, "diffusion_coefficient", "Li^+ 1000 K")
    mant, exp = f"{d:.2e}".split("e")
    assert verdict(f"At 1000 K Li⁺ diffuses at {float(mant):.3g} × 10^{int(exp)} cm² s⁻¹", panel) == "confirmed"
    assert verdict(f"At 1000 K Li⁺ diffuses at {float(mant) * 1.6:.3g} × 10^{int(exp)} cm² s⁻¹", panel) == "mismatch"


@pytest.mark.parametrize(("index", "reported"), [(200, False), (999, True)])
def test_an_index_on_the_axis_is_not_an_unverified_claim(index: int, reported: bool) -> None:
    """"Cycle 200" names a point on the cycle axis; "Cycle 999", which no axis holds, is still reported."""
    import mintmatter as mm

    r = mm.check_matter(mm.render(f"Cycle {index} shows the cell still holds most of its capacity",
                                  mm.cycling(**mm.cycling.example())))
    rules = {i["rule"] for i in r["issues"] + r.get("advisories", [])}
    assert ("claim_number_unverified" in rules) is reported


def test_two_parity_panels_each_keep_their_own_count() -> None:
    import numpy as np

    import mintmatter as mm

    rng = np.random.default_rng(0)
    y = rng.normal(size=30000)
    forces = mm.parity_density(y, y + rng.normal(0, 0.03, y.size))
    e = rng.normal(-5, 1, 2500)
    energies = mm.parity_density(e, e + rng.normal(0, 0.006, e.size), unit="eV/atom", error_unit="meV/atom")
    for n, ok in ((30_000, True), (40_000, False)):
        r = mm.check_matter(mm.render(f"The MLIP predicts {n:,} held-out force components to 24.0 meV/Å MAE",
                                      energies, forces, journal="nature", columns="double"))
        assert r["ship"] is ok
