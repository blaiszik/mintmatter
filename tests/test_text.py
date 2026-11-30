"""chem(): one markup, three forms, no raw markup in any of them."""

from __future__ import annotations

import pytest

from mintmatter import chem

CASES = [
    # text, mathtext, unicode, plain
    ("CsPbI3", r"CsPbI$_{\mathregular{3}}$", "CsPbI₃", "CsPbI3"),
    ("E_g", r"E$_{\mathregular{g}}$", "Eg", "Eg"),
    ("R_wp", r"R$_{\mathregular{wp}}$", "Rwp", "Rwp"),
    ("E_{1/2}", r"E$_{\mathregular{1/2}}$", "E½", "E1/2"),
    ("cm^-1", r"cm$^{\mathregular{{-}1}}$", "cm⁻¹", "cm⁻¹"),
    ("Li^+", r"Li$^{\mathregular{{+}}}$", "Li⁺", "Li⁺"),
    ("Fe^{3+}", r"Fe$^{\mathregular{3{+}}}$", "Fe³⁺", "Fe³⁺"),
    ("CuSO4·5H2O", r"CuSO$_{\mathregular{4}}$·5H$_{\mathregular{2}}$O", "CuSO₄·5H₂O", "CuSO4·5H2O"),
    ("Ca(OH)2", r"Ca(OH)$_{\mathregular{2}}$", "Ca(OH)₂", "Ca(OH)2"),
]


@pytest.mark.parametrize(("text", "math", "uni", "plain"), CASES)
def test_three_forms(text: str, math: str, uni: str, plain: str) -> None:
    assert chem(text) == math
    assert chem(text, "unicode") == uni
    assert chem(text, "plain") == plain


@pytest.mark.parametrize("text", ["B3LYP", "PBE0", "C1s", "Pm-3m", "Cu Kα (λ = 1.5406 Å)", "(100)", "2θ"])
def test_names_that_are_not_formulae_are_untouched(text: str) -> None:
    for form in ("mathtext", "unicode", "plain"):
        assert chem(text, form) == text


def test_formulas_can_be_turned_off_for_site_labels() -> None:
    assert chem("Li1O2", formulas=False) == "Li1O2"
    assert chem("Li1O2") == r"Li$_{\mathregular{1}}$O$_{\mathregular{2}}$"
    assert chem("O1") == "O1"  # a lone symbol and number is a label by default


# Lone element + number: a label unless the element is a molecule on its own (rule in _text.py).
@pytest.mark.parametrize("text", ["Figure S1", "S1", "V2", "Y2", "K2", "B12", "N5", "sample V2 after 100 cycles"])
def test_sample_and_version_labels_are_not_formulae(text: str) -> None:
    for form in ("mathtext", "unicode", "plain"):
        assert chem(text, form) == text


@pytest.mark.parametrize(("text", "uni"), [
    ("O2", "O₂"), ("N2", "N₂"), ("H2", "H₂"), ("C60", "C₆₀"), ("CO2", "CO₂"), ("TiO2", "TiO₂"),
    ("LiCoO2", "LiCoO₂"), ("Fe3O4", "Fe₃O₄"), ("Li7P3S11", "Li₇P₃S₁₁"), ("N2 at 77 K", "N₂ at 77 K"),
    ("H2-TPR", "H₂-TPR"), ("Fe3O4-based", "Fe₃O₄-based"),
])  # fmt: skip
def test_formulae_keep_their_subscripts(text: str, uni: str) -> None:
    assert chem(text, "unicode") == uni


@pytest.mark.parametrize(("text", "math", "uni"), [
    ("Ni3+", r"Ni$^{\mathregular{3{+}}}$", "Ni³⁺"),
    ("Fe2+", r"Fe$^{\mathregular{2{+}}}$", "Fe²⁺"),
    ("Ti4+", r"Ti$^{\mathregular{4{+}}}$", "Ti⁴⁺"),
    ("O2-", r"O$^{\mathregular{2{-}}}$", "O²⁻"),
    ("Fe2+/Fe3+ couple", r"Fe$^{\mathregular{2{+}}}$/Fe$^{\mathregular{3{+}}}$ couple", "Fe²⁺/Fe³⁺ couple"),
])  # fmt: skip
def test_a_sign_after_a_lone_element_count_is_a_charge(text: str, math: str, uni: str) -> None:
    assert chem(text) == math
    assert chem(text, "unicode") == uni
    assert chem(text, "plain") == uni


def test_overbarred_space_groups_are_ascii_in_headers_and_barred_in_axes() -> None:
    """Matplotlib does not shape text, so a combining overbar lands beside its digit: headers
    (unicode form) write the rotoinversion as -3, axes text (mathtext) draws a real bar."""
    assert chem("NaCl (Fm3̄m)", "unicode") == "NaCl (Fm-3m)"
    assert chem("Fm3̄m") == r"Fm$\bar{3}$m"
    assert chem("Fm3̄m", "plain") == "Fm3̄m"
    assert chem("Fm-3m", "unicode") == "Fm-3m"


def test_mathtext_is_idempotent_and_reads_back() -> None:
    once = chem("R_wp = 4.2%")
    assert chem(once) == once
    assert chem(once, "plain") == "Rwp = 4.2%"


def test_existing_unicode_scripts_become_mathtext_in_axes() -> None:
    assert chem("CsPbI₃") == r"CsPbI$_{\mathregular{3}}$"
    assert chem("CsPbI₃", "plain") == "CsPbI3"


def test_dollar_is_escaped_only_beside_math() -> None:
    assert chem("$5 per gram") == "$5 per gram"
    assert chem("$5 per g of CO2") == r"\$5 per g of CO$_{\mathregular{2}}$"


def test_letter_subscripts_are_consistent_in_unicode() -> None:
    # "Rₚ" beside "Rwp" would read as a typo: letter subscripts are always inline.
    assert chem("R_p, R_wp", "unicode") == "Rp, Rwp"


def test_none_and_bad_form() -> None:
    assert chem(None) == ""
    with pytest.raises(ValueError):
        chem("E_g", "latex")  # type: ignore[arg-type]
