"""matter.band_dos: the gap from the bands, supplied gap and gap type, metals, validation."""

from __future__ import annotations

import mintfig as mint
import numpy as np
import pytest

import mintmatter as mm


def _facts(panel) -> dict:
    return {(f.quantity, f.provenance): f for f in panel.matter_facts}


def _example(**over):
    return {**mm.band_dos.example(), **over}


def test_direct_gap_at_r_from_the_bands() -> None:
    panel = mm.band_dos(**_example())
    facts = _facts(panel)
    assert facts[("band_gap", "computed")].value == pytest.approx(1.73, abs=1e-3)
    assert facts[("gap_type", "computed")].value == "direct"
    assert facts[("vbm", "computed")].item == "R" and facts[("cbm", "computed")].item == "R"
    assert panel.matter_data["direct"] is True and panel.matter_data["metallic"] is False
    assert not [i for i in panel.issues if i["rule"] == "matter_fact_mismatch"]


def test_supplied_gap_and_type_are_checked() -> None:
    off = mm.band_dos(**_example(band_gap=(3.0, 0.0, 1.50, "E_g = 1.50 eV (indirect)")))
    issues = [i for i in off.issues if i["rule"] == "matter_fact_mismatch"]
    assert len(issues) == 2 and all(i["blocks_ship"] is False for i in issues)
    assert _facts(off)[("band_gap", "supplied")].value == pytest.approx(1.50)


def test_indirect_gap_names_both_k_points() -> None:
    k = np.linspace(0.0, 2.0, 81)
    vb = -0.5 * (k - 0.0) ** 2  # VBM at Γ (k = 0)
    cb = 1.2 + 0.4 * (k - 2.0) ** 2  # CBM at X (k = 2)
    panel = mm.band_dos(k, [vb, cb], k_ticks=[(0.0, "Γ"), (2.0, "X")], ylim=(-2.0, 3.0))
    facts = _facts(panel)
    assert facts[("gap_type", "computed")].value == "indirect"
    assert facts[("band_gap", "computed")].value == pytest.approx(1.2, abs=1e-6)
    assert facts[("vbm", "computed")].item == "Γ" and facts[("cbm", "computed")].item == "X"
    assert facts[("direct_gap", "computed")].value > 1.2


def test_bands_crossing_the_fermi_level_are_metallic() -> None:
    k = np.linspace(0.0, 1.0, 41)
    panel = mm.band_dos(k, [np.cos(np.pi * k), 2.0 + 0 * k], k_ticks=[(0.0, "Γ"), (1.0, "X")],
                        band_gap=(0.5, 0.0, 0.4, "E_g = 0.4 eV"), ylim=(-1.5, 2.5))  # fmt: skip
    assert panel.matter_data["metallic"] is True
    assert _facts(panel)[("band_gap", "computed")].value == 0.0
    assert [i for i in panel.issues if i["rule"] == "matter_fact_mismatch"]


def test_transposed_bands_and_fermi_shift() -> None:
    kw = _example()
    bands = np.asarray(kw["bands"]) + 2.0
    panel = mm.band_dos(kw["k_dist"], bands.T, k_ticks=kw["k_ticks"], fermi=2.0)
    assert _facts(panel)[("band_gap", "computed")].value == pytest.approx(1.73, abs=1e-3)


@pytest.mark.parametrize(
    "over",
    [
        {"k_dist": list(np.linspace(4.0, 0.0, 161))},
        {"bands": [[0.0] * 10]},
        {"pdos": {"I 5p": [1.0] * 155}, "dos_energy": None},
        {"pdos": {"I 5p": [-1.0] * 155}},
        {"band_gap": (3.0, 1.73, 0.0, "reversed")},
        {"ylim": (4.0, -3.0)},
        {"fermi": 10.0},
        {"k_ticks": [(9.0, "Z")]},
    ],
)
def test_bad_input(over: dict) -> None:
    with pytest.raises(mint.ExplainError) as info:
        mm.band_dos(**_example(**over))
    assert info.value.fix_hint


def test_no_raw_fermi_markup_and_audit_data() -> None:
    exp = mint.explain("A direct gap at R", mm.band_dos(**_example()), target="nature", width="single")
    ax = exp.axes["a"]
    assert ax._mintmatter.kind == "matter.band_dos" and ax._mintmatter.data["fermi_line"] is True
    assert not [a for a in vars(ax) if a.startswith("_mintchem")]


@pytest.mark.parametrize("journal", ["aps", "wiley"])
def test_ships_at_large_type_single_columns(journal: str) -> None:
    exp = mint.explain("A direct gap at R", mm.band_dos(**_example()), target=journal, width="single")
    assert exp.ship, exp.issues
    assert not {i["rule"] for i in exp.issues} & {"font_sizes", "text_overlaps"}


def test_functional_and_spin_lead_the_measure_line() -> None:
    panel = mm.band_dos(**mm.band_dos.example(), functional="HSE06", spin="spin-polarised")
    assert panel.measure_note.startswith("HSE06; spin-polarised; ")
    assert (panel.matter_data["functional"], panel.matter_data["spin"]) == ("HSE06", "spin-polarised")
    assert mm.band_dos(**mm.band_dos.example()).matter_data["functional"] is None
