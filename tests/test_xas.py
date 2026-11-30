"""matter.xanes and matter.exafs: values recovered from the synthetic generators (edge shifts,
oxidation state, first-shell peak), normalisation of raw μ(E), the FT and R-factor, supplied
values, validation, and the C3 acceptance checks (run here too, since the generic tests see
these kinds only once ``mintmatter/__init__`` imports ``mintmatter.xas``)."""

from __future__ import annotations

import json

import mintfig as mint
import numpy as np
import pytest
from mintfig.specs import JOURNALS
from test_all_kinds import LAYOUT_RULES, TAKEAWAY, _bad_inputs, _drawn_texts, _rules, _shown

from mintmatter import xas
from mintmatter._core import facts as matter_facts
from mintmatter.xas import exafs, xanes

KINDS = {"xanes": xanes, "exafs": exafs}


def _facts(panel) -> dict:
    return {(f.quantity, f.item, f.provenance): f.value for f in panel.matter_facts}


# ---- values built into the examples ----------------------------------------------------


def test_xanes_recovers_the_built_edge_shifts_and_oxidation_state() -> None:
    panel = xanes(**xanes.example())
    f = _facts(panel)
    e0 = xas._SYN_E0
    for ref in ("Cu foil", "Cu2O", "CuO"):
        built = e0["Cu-CHA"] - e0[ref]
        assert f[("edge_shift", f"Cu-CHA relative to {ref}", "computed")] == pytest.approx(built, abs=0.1)
        assert f[("e0", ref, "computed")] == pytest.approx(e0[ref], abs=0.2)
    assert f[("oxidation_state", "Cu-CHA", "computed")] == pytest.approx(1.5, abs=0.05)
    ox = next(x for x in panel.matter_facts if x.quantity == "oxidation_state")
    assert "linear interpolation" in ox.sentence()
    # The 1s→3d pre-edge peak sits 9.5 eV below E0 in the Cu(II)-bearing traces only.
    assert f[("pre_edge_energy", "CuO", "computed")] == pytest.approx(e0["CuO"] - 9.5, abs=0.3)
    assert f[("pre_edge_energy", "Cu-CHA", "computed")] == pytest.approx(e0["Cu-CHA"] - 9.5, abs=0.3)
    assert ("pre_edge_energy", "Cu foil", "computed") not in f
    assert f[("white_line_energy", "Cu foil", "computed")] == pytest.approx(e0["Cu foil"] + 7.0, abs=0.6)
    assert "maximum of dμ/dE" in panel.measure_note and "as supplied" in panel.measure_note


def test_xanes_half_height_definition_is_a_parameter() -> None:
    f = _facts(xanes(**{**xanes.example(), "e0_method": "half_height"}))
    e0 = xas._SYN_E0
    assert f[("edge_shift", "Cu-CHA relative to CuO", "computed")] == pytest.approx(e0["Cu-CHA"] - e0["CuO"], abs=0.1)
    d = _facts(xanes(**xanes.example()))
    assert f[("e0", "Cu foil", "computed")] != pytest.approx(d[("e0", "Cu foil", "computed")], abs=0.05)


def test_xanes_normalises_raw_absorption_with_pre_and_post_edge_ranges() -> None:
    e = np.arange(8850.0, 9250.0, 0.35)
    norm = xas._xanes_trace(e, 0.0, 8983.2, 1.0, 0.42, 0.0)
    raw = 0.35 + 4e-4 * (e - 8850.0) + 2.3 * norm
    panel = xanes(e, raw, sample="raw", pre_edge=(8860, 8955), post_edge=(9040, 9240))
    ref = xanes(e, norm, sample="raw")
    f, g = _facts(panel), _facts(ref)
    assert f[("e0", "raw", "computed")] == pytest.approx(g[("e0", "raw", "computed")], abs=0.05)
    assert f[("white_line_intensity", "raw", "computed")] == pytest.approx(g[("white_line_intensity", "raw", "computed")], rel=0.03)
    assert panel.matter_data["traces"]["raw"]["edge_step"] == pytest.approx(2.3, rel=0.03)
    assert "normalised here: pre-edge line 8860–8955 eV" in panel.measure_note
    # Raw input without ranges is flagged (a warning, not a failure).
    flagged = xanes(e, raw, sample="raw")
    assert any(i["rule"] == "matter_not_normalised" for i in flagged.issues)


def test_xanes_typed_e0_is_kept_as_supplied_and_checked() -> None:
    kw = xanes.example()
    ok = xanes(**{**kw, "e0": 8983.3})
    assert ("e0", "Cu-CHA", "supplied") in _facts(ok)
    assert not [i for i in ok.issues if i["rule"] == "matter_fact_mismatch"]
    off = xanes(**{**kw, "e0": 8986.0})
    assert [i for i in off.issues if i["rule"] == "matter_fact_mismatch"]


def test_exafs_recovers_the_built_shell_peaks_and_states_the_fit() -> None:
    panel = exafs(**exafs.example())
    peaks = sorted(p for p, _h in panel.matter_data["r_peaks"])
    built = [r - xas._SYN_PHASE_A for _p, _n, r, _s in xas._SYN_SHELLS]
    assert peaks == pytest.approx(built, abs=0.04)
    f = _facts(panel)
    assert f[("path_length", "Cu–O", "supplied")] == pytest.approx(1.952)
    assert f[("coordination_number", "Cu–Cu", "supplied")] == pytest.approx(3.8)
    assert f[("sigma2", "Cu–O", "supplied")] == pytest.approx(0.0037)
    r_fac = f[("exafs_r_factor", None, "computed")]
    assert 0.0 < r_fac < 0.02
    assert ("exafs_r_factor", None, "supplied") in f
    assert not [i for i in panel.issues if i["rule"] == "matter_fact_mismatch"]
    off = exafs(**{**exafs.example(), "r_factor": 0.2})
    assert [i for i in off.issues if i["rule"] == "matter_fact_mismatch"]
    assert "not phase-corrected" in panel.measure_note and "Hanning" in panel.measure_note


def test_exafs_k_space_and_a_supplied_transform() -> None:
    kw = exafs.example()
    k_panel = exafs(**{**kw, "space": "k", "fit_window": None})
    assert k_panel.matter_data["r"] is None and k_panel.matter_data["r_factor"] > 0
    assert "k²-weighted" in k_panel.measure_note and "transform window 3–12" in k_panel.measure_note
    # An R-space magnitude passed in directly gives the same peaks (from magnitudes only).
    r_panel = exafs(**kw)
    r, mag, fit = (r_panel.matter_data[k] for k in ("r", "chi_r_mag", "chi_r_fit_mag"))
    sel = r <= 6.0
    direct = exafs(r[sel], mag[sel], x_kind="r", fit=fit[sel], fit_window=(1.0, 3.2), k_window=(3.0, 12.0))
    assert [p for p, _ in direct.matter_data["r_peaks"]] == pytest.approx([p for p, _ in r_panel.matter_data["r_peaks"]], abs=1e-6)
    assert "magnitudes only" in next(f for f in direct.matter_facts if f.quantity == "exafs_r_factor").method
    assert ("k_range", None, "supplied") in _facts(direct)


@pytest.mark.parametrize(
    ("kind", "over"),
    [("exafs", {"x_kind": "r", "space": "k"}), ("exafs", {"fit_window": None}), ("exafs", {"k_window": (0.5, 12.0)}),
     ("exafs", {"k_weight": 5}), ("exafs", {"fit": None}), ("exafs", {"space": "q"}),
     ("xanes", {"pre_edge": (8955, 8965)}), ("xanes", {"e0_method": "inflection"}),
     ("xanes", {"references": {"CuO": [1, 2, 3]}}), ("xanes", {"sample": "CuO"})],
)  # fmt: skip
def test_xas_bad_input(kind: str, over: dict) -> None:
    with pytest.raises(mint.ExplainError) as info:
        KINDS[kind](**{**KINDS[kind].example(), **over})
    assert info.value.fix_hint.strip()


# ---- C3 acceptance for these kinds --------------------------------------------------------


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_spec_round_trips_through_json(kind: str) -> None:
    panel = KINDS[kind](**KINDS[kind].example())
    again = mint.load(json.loads(json.dumps(mint.explain(TAKEAWAY, panel).to_spec())))
    assert again.panels["a"].kind == f"matter.{kind}"
    assert again.panels["a"].to_spec() == panel.to_spec()


_VARIANTS = {"xanes": [{}], "exafs": [{}, {"space": "k", "fit_window": None}]}
_TARGETS = [("nature", "single", None), ("nature", "double", None)]
_SLOW_TARGETS = [("science", "single", None), ("acs", "single", None), ("aps", "single", None),
                 ("wiley", "single", None), ("nature", "single", "obsidian")]  # fmt: skip
_CASES = [(k, i) for k in sorted(KINDS) for i in range(len(_VARIANTS[k]))]


def _ships(kind: str, variant: int, journal: str, width: str, style: str | None) -> None:
    kw = {"target": journal, "width": width} | ({"style": style} if style else {})
    panel = KINDS[kind](**{**KINDS[kind].example(), **_VARIANTS[kind][variant]})
    exp = mint.explain(TAKEAWAY, panel, **kw)
    assert abs(exp.width_mm - JOURNALS[journal].widths_mm[width]) < 0.1
    assert exp.ship, exp.issues
    assert not (_rules(exp) & LAYOUT_RULES), exp.issues


@pytest.mark.parametrize(("journal", "width", "style"), _TARGETS)
@pytest.mark.parametrize(("kind", "variant"), _CASES)
def test_ships_at_nature_widths(kind: str, variant: int, journal: str, width: str, style: str | None) -> None:
    _ships(kind, variant, journal, width, style)


@pytest.mark.slow
@pytest.mark.parametrize(("journal", "width", "style"), _SLOW_TARGETS)
@pytest.mark.parametrize(("kind", "variant"), _CASES)
def test_ships_at_the_other_targets(kind: str, variant: int, journal: str, width: str, style: str | None) -> None:
    _ships(kind, variant, journal, width, style)


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_generic_bad_input(kind: str) -> None:
    for label, kwargs in _bad_inputs(f"matter.{kind}"):
        with pytest.raises(mint.ExplainError) as info:
            KINDS[kind](**kwargs)
        assert info.value.fix_hint.strip(), label


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_no_raw_markup_in_figure_or_text_surfaces(kind: str) -> None:
    import re

    exp = mint.explain(TAKEAWAY, KINDS[kind](**KINDS[kind].example()), target="nature", width="single")
    for text in _drawn_texts(exp.fig):
        assert not re.search(r"[A-Za-z0-9)][_^]", _shown(text)), f"raw markup drawn: {text!r}"
    surfaces = [exp.alt_text, exp.to_text(), *exp.panels["a"].facts, str(exp.summary()["deliver"]["caption"])]
    surfaces += [f.sentence() for f in matter_facts(exp)["a"]]
    for text in surfaces:
        assert "$" not in text and not re.search(r"[A-Za-z0-9)][_^]", text), text


def test_xanes_references_never_share_a_colour_and_style() -> None:
    from matplotlib.colors import to_hex

    import mintmatter as mm

    ex = mm.xanes.example()
    refs = dict(ex["references"])
    e0, mu0 = next(iter(refs.values()))[:2]
    for i in range(8):
        refs[f"Ref{i}"] = (e0, np.asarray(mu0) * (1 + 0.01 * i))
    exp = mint.explain("t", mm.xanes(**{**ex, "references": refs}))
    lines = [ln for ln in exp.axes["a"].lines if len(ln.get_xdata()) > 5]
    looks = [(to_hex(ln.get_color()), repr(ln._unscaled_dash_pattern)) for ln in lines]
    assert len(set(looks)) == len(looks)
    assert any(", dashed" in t.get_text() for t in exp.axes["a"].texts)
