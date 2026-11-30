"""matter.phonon, matter.rdf, matter.msd: values recovered from the synthetic generators, unit
conversion, validation, and the C3 acceptance checks (run here too, since the generic tests see
these kinds only once ``mintmatter/__init__`` imports ``mintmatter.dynamics``)."""

from __future__ import annotations

import json
import math
import re

import mintfig as mint
import numpy as np
import pytest
from mintfig.specs import JOURNALS

from mintmatter import dynamics
from mintmatter._core import facts as matter_facts
from mintmatter.dynamics import msd, phonon, rdf

KINDS = {"phonon": phonon, "rdf": rdf, "msd": msd}
TAKEAWAY = "The panel shows the measured result"
LAYOUT_RULES = {"font_sizes", "text_overlaps"}


def _facts(panel) -> dict:
    return {(f.quantity, f.item, f.provenance): f.value for f in panel.matter_facts}


# ---- values built into the examples ----------------------------------------------------


def test_phonon_recovers_the_generated_dispersion() -> None:
    panel = phonon(**phonon.example())
    f = _facts(panel)
    top = max(o for o, _ in dynamics._SYN_OPTICAL)
    gap = min(o - d for o, d in dynamics._SYN_OPTICAL) - max(dynamics._SYN_ACOUSTIC)
    assert f[("max_frequency", "DFT", "computed")] == pytest.approx(top, abs=1e-3)
    assert f[("acoustic_optical_gap", "DFT", "computed")] == pytest.approx(gap, abs=1e-3)
    assert f[("imaginary_modes", "DFT", "computed")] == "none"
    # The MLIP's lowest branch dips to 0.97 × 3.0 − 3.4 = −0.49 THz at M.
    soft = dynamics._SYN_MLIP_SCALE * dynamics._SYN_ACOUSTIC[0] - dynamics._SYN_SOFT
    assert f[("imaginary_modes", "MLIP", "computed")] == "yes"
    assert f[("max_imaginary_frequency", "MLIP", "computed")] == pytest.approx(-soft, abs=1e-3)
    assert "around M" in " ".join(panel.facts)
    assert panel.matter_data["sets"]["MLIP"]["q_imaginary"] == pytest.approx(2.0)
    # Away from the dip the MLIP is the DFT set scaled by 0.97: the RMS difference follows.
    kw = phonon.example()
    dft = np.sort(np.asarray(kw["frequencies"]), axis=0)
    rms = math.sqrt(float(np.mean((np.sort(np.asarray(kw["overlay"]), axis=0) - dft) ** 2)))
    assert f[("rms_frequency_difference", "MLIP vs DFT", "computed")] == pytest.approx(rms, rel=1e-3)


def test_phonon_converts_units() -> None:
    kw = phonon.example()
    thz = _facts(phonon(**kw))[("max_frequency", "DFT", "computed")]
    cm = _facts(phonon(**{**kw, "unit": "cm^-1"}))[("max_frequency", "DFT", "computed")]
    mev = phonon(**{**kw, "unit": "meV"})
    assert cm == pytest.approx(thz * 33.35641, rel=1e-4)
    assert _facts(mev)[("max_frequency", "DFT", "computed")] == pytest.approx(thz * 4.135667696, rel=1e-4)
    back = phonon(**{**kw, "frequencies": (np.asarray(kw["frequencies"]) * 33.35641).tolist(),
                     "overlay": None, "input_unit": "cm-1", "dos": None, "dos_frequency": None})  # fmt: skip
    assert _facts(back)[("max_frequency", "DFT", "computed")] == pytest.approx(thz, rel=1e-4)
    assert mev.unit == "meV"


def test_rdf_recovers_the_generated_shells() -> None:
    panel = rdf(**rdf.example())
    f = _facts(panel)
    rho = dynamics._SYN_RHO
    for name, (centre, width, cn) in dynamics._SYN_RDF.items():
        item = f"Li–O ({name})"
        assert f[("first_peak_position", item, "computed")] == pytest.approx(centre, abs=0.03)
        height = cn / (4 * math.pi * rho * centre**2) / (width * math.sqrt(2 * math.pi))
        assert f[("first_peak_height", item, "computed")] == pytest.approx(height, rel=0.06)
        assert f[("coordination_number", item, "computed")] == pytest.approx(cn, abs=0.1)
        assert 2.2 < f[("first_minimum", item, "computed")] < 2.9
    shift = dynamics._SYN_RDF["MLIP"][0] - dynamics._SYN_RDF["AIMD"][0]
    assert f[("peak_position_difference", "MLIP vs AIMD", "computed")] == pytest.approx(shift, abs=0.021)


def test_rdf_without_density_states_no_coordination_number() -> None:
    kw = rdf.example()
    panel = rdf(**{**kw, "number_density": None, "g": kw["g"]["AIMD"], "labels": None})
    assert not [x for x in panel.matter_facts if x.quantity == "coordination_number"]
    assert "coordination" not in panel.measure_note


def test_msd_recovers_the_generated_diffusion_coefficients() -> None:
    panel = msd(**msd.example())
    f = _facts(panel)
    for name, d in dynamics._SYN_MSD_D.items():
        item = f"Li^+ {name}"
        assert f[("diffusion_coefficient", item, "computed")] == pytest.approx(d, rel=0.03)
        assert f[("msd_exponent", item, "computed")] == pytest.approx(1.0, abs=0.05)
        t = dynamics._SYN_MSD_T[name]
        sigma = dynamics._SYN_MSD_N * dynamics._E**2 * d / (dynamics._K_B * t) * 1000.0
        assert f[("ne_conductivity", item, "computed")] == pytest.approx(sigma, rel=0.03)
    assert "Haven ratio 1" in " ".join(panel.facts)
    assert not panel.issues


def test_msd_flags_subdiffusion_and_takes_a_window() -> None:
    t = np.linspace(0.0, 100.0, 101)
    caged = (2.0 * t**0.5).tolist()
    panel = msd(t.tolist(), caged, fit_window=(10.0, 90.0), scale="loglog", dim=2)
    f = _facts(panel)
    assert f[("msd_exponent", "msd", "computed")] == pytest.approx(0.5, abs=0.02)
    assert [i for i in panel.issues if i["rule"] == "matter_msd_subdiffusive" and i["blocks_ship"] is False]
    assert "sub-diffusive" in " ".join(panel.facts)
    assert panel.matter_data["fit_window"] == (10.0, 90.0) and panel.matter_data["dim"] == 2


# ---- validation -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "over"),
    [("phonon", {"unit": "Hz"}), ("phonon", {"overlay": [[0.0, 1.0]]}), ("phonon", {"q_dist": [3.0, 2.0, 1.0]}),
     ("phonon", {"dos": None}), ("phonon", {"overlay_name": "DFT"}), ("phonon", {"q_ticks": [(9.0, "Z")]}),
     ("rdf", {"g": {"AIMD": [-1.0] * 351}}), ("rdf", {"number_density": -1.0}), ("rdf", {"number_density": [0.05]}),
     ("rdf", {"labels": ["a", "b"]}), ("msd", {"dim": 4}), ("msd", {"fit_window": (500.0, 600.0)}),
     ("msd", {"time_unit": "min"}), ("msd", {"msd_unit": "cm"}), ("msd", {"scale": "log"}), ("msd", {"charge": 0}),
     ("msd", {"temperature": [600.0]})],
)  # fmt: skip
def test_bad_dynamics_input(kind: str, over: dict) -> None:
    builder = KINDS[kind]
    with pytest.raises(mint.ExplainError) as info:
        builder(**{**builder.example(), **over})
    assert info.value.fix_hint.strip()


# ---- C3 acceptance for these kinds --------------------------------------------------------


def _rules(exp) -> set[str]:
    return {str(i.get("rule")) for i in [*exp.issues, *exp.advisories]}


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_spec_round_trips_through_json(kind: str) -> None:
    panel = KINDS[kind](**KINDS[kind].example())
    again = mint.load(json.loads(json.dumps(mint.explain(TAKEAWAY, panel).to_spec())))
    assert again.panels["a"].kind == f"matter.{kind}"
    assert again.panels["a"].to_spec() == panel.to_spec()


_TARGETS = [("nature", "single", None), ("nature", "double", None)]
_SLOW_TARGETS = [("science", "single", None), ("acs", "single", None), ("aps", "single", None),
                 ("wiley", "single", None), ("nature", "single", "obsidian")]  # fmt: skip


def _ships(kind: str, journal: str, width: str, style: str | None) -> None:
    kw = {"target": journal, "width": width} | ({"style": style} if style else {})
    exp = mint.explain(TAKEAWAY, KINDS[kind](**KINDS[kind].example()), **kw)
    assert abs(exp.width_mm - JOURNALS[journal].widths_mm[width]) < 0.1
    assert exp.ship, exp.issues
    assert not (_rules(exp) & LAYOUT_RULES), exp.issues


@pytest.mark.parametrize(("journal", "width", "style"), _TARGETS)
@pytest.mark.parametrize("kind", sorted(KINDS))
def test_ships_at_nature_widths(kind: str, journal: str, width: str, style: str | None) -> None:
    _ships(kind, journal, width, style)


@pytest.mark.slow
@pytest.mark.parametrize(("journal", "width", "style"), _SLOW_TARGETS)
@pytest.mark.parametrize("kind", sorted(KINDS))
def test_ships_at_the_other_targets(kind: str, journal: str, width: str, style: str | None) -> None:
    _ships(kind, journal, width, style)


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_generic_bad_input(kind: str) -> None:
    builder = KINDS[kind]
    good = builder.example()
    cases = [{**good, "not_an_argument": 1}]
    for name in builder.positional:
        cases += [{k: v for k, v in good.items() if k != name}, {**good, name: "not data"}, {**good, name: math.nan},
                  {**good, name: []}]  # fmt: skip
    for kwargs in cases:
        with pytest.raises(mint.ExplainError) as info:
            builder(**kwargs)
        assert info.value.fix_hint.strip()


_MATH = re.compile(r"(?<!\\)\$.*?(?<!\\)\$")


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_no_raw_markup_in_figure_or_text_surfaces(kind: str) -> None:
    from matplotlib.text import Text

    exp = mint.explain(TAKEAWAY, KINDS[kind](**KINDS[kind].example()), target="nature", width="single")
    for t in exp.fig.findobj(Text):
        if t.get_visible() and t.get_text().strip():
            shown = _MATH.sub("", t.get_text()).replace(r"\$", "$")
            assert not re.search(r"[A-Za-z0-9)][_^]", shown), f"raw markup drawn: {t.get_text()!r}"
    surfaces = [exp.alt_text, exp.to_text(), *exp.panels["a"].facts, str(exp.summary()["deliver"]["caption"])]
    surfaces += [f.sentence() for f in matter_facts(exp)["a"]]
    for text in surfaces:
        assert "$" not in text and not re.search(r"[A-Za-z0-9)][_^]", text), text
