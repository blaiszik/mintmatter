"""matter.learning_curve and matter.parity_density: values recovered from the synthetic generators,
.npy input, the compact spec for 10⁶ points (time, memory and size measured), validation, and the
C3 acceptance checks (run here too, since the generic tests see these kinds only once
``mintmatter/__init__`` imports ``mintmatter.ml``)."""

from __future__ import annotations

import json
import math
import re
import time
import tracemalloc

import mintfig as mint
import numpy as np
import pytest
from mintfig.specs import JOURNALS

from mintmatter import ml
from mintmatter._core import facts as matter_facts
from mintmatter._core import matter_kinds
from mintmatter.ml import learning_curve, parity_density

KINDS = {"learning_curve": learning_curve, "parity_density": parity_density}
TAKEAWAY = "The panel shows the measured result"
LAYOUT_RULES = {"font_sizes", "text_overlaps"}


def _facts(panel) -> dict:
    return {(f.quantity, f.item, f.provenance): f.value for f in panel.matter_facts}


# ---- learning curves ----------------------------------------------------------------------


def test_learning_curve_recovers_the_generated_exponents_and_crossings() -> None:
    panel = learning_curve(**learning_curve.example())
    f = _facts(panel)
    target = ml._SYN_LC_TARGET
    n_star = {}
    for name, (a, b) in ml._SYN_LC.items():
        assert f[("learning_exponent", name, "computed")] == pytest.approx(b, abs=0.03)
        assert f[("final_error", name, "computed")] == pytest.approx(a * 1e4**b, rel=0.06)
        n_star[name] = (target / a) ** (1 / b)
        assert f[("target_training_size", name, "computed")] == pytest.approx(n_star[name], rel=0.15)
    text = " ".join(panel.facts)
    assert "Equivariant: 1470 training points (error = 15 meV/Å; interpolated" in text
    assert "extrapolated from the power-law fit" in text  # the invariant model passes 15 meV/Å beyond N = 10⁴
    ratio = n_star["Invariant"] / n_star["Equivariant"]
    assert f[("data_efficiency_ratio", "Equivariant vs Invariant", "computed")] == pytest.approx(ratio, rel=0.25)


def test_learning_curve_axis_stops_near_an_extrapolated_crossing() -> None:
    """The x axis reaches the extrapolated crossing (~2e4) and the labels' room, not a decade beyond."""
    ex = learning_curve.example()
    exp = mint.explain("t", learning_curve(**ex), target=JOURNALS["nature"], width="single")
    ax = exp.axes["a"]
    _lo, hi = ax.get_xlim()
    assert hi < 8 * ex["n_train"][-1]
    from mintmatter.rules import run_rules

    assert "matter_axis_missing_unit" not in {i["rule"] for i in run_rules(exp.fig)[0]}  # a count needs no unit


def test_learning_curve_band_must_be_named_with_repeats() -> None:
    kw = learning_curve.example()
    with pytest.raises(mint.ExplainError) as info:
        learning_curve(**{**kw, "band": None})
    assert "std" in info.value.fix_hint and "minmax" in info.value.fix_hint
    single = {k: np.asarray(v).mean(axis=0).tolist() for k, v in kw["errors"].items()}
    assert learning_curve(**{**kw, "errors": single, "band": None}).matter_data["band"] is None
    mm = learning_curve(**{**kw, "band": "minmax"})
    assert "min–max" in mm.measure_note


# ---- parity density -----------------------------------------------------------------------


def test_parity_density_recovers_the_generated_errors() -> None:
    kw = parity_density.example()
    panel = parity_density(**kw)
    f = _facts(panel)
    err = (np.asarray(kw["y_pred"]) - np.asarray(kw["y_true"])) * 1000.0
    assert f[("n_points", None, "computed")] == 4000
    assert f[("mae", None, "computed")] == pytest.approx(np.mean(np.abs(err)), rel=1e-3)
    assert f[("rmse", None, "computed")] == pytest.approx(math.sqrt(np.mean(err**2)), rel=1e-3)
    assert f[("p95_abs_error", None, "computed")] == pytest.approx(np.percentile(np.abs(err), 95), rel=1e-3)
    assert f[("max_abs_error", None, "computed")] == pytest.approx(np.max(np.abs(err)), rel=1e-3)
    assert f[("fraction_beyond_tolerance", "|error| > 100 meV/Å", "computed")] == pytest.approx(100 * np.mean(np.abs(err) > 100), abs=1e-3)
    # Per-element MAE tracks the generated widths (Li 20, O 35, S 50 meV/Å; MAE ≈ 0.8σ, plus the tail).
    for g, sigma in (("Li", 20.0), ("O", 35.0), ("S", 50.0)):
        assert f[("mae", g, "computed")] == pytest.approx(math.sqrt(2 / math.pi) * sigma, rel=0.15)
    assert panel.matter_data["counts"].sum() == 4000
    assert panel.matter_data["stored"] == "pairs"


def test_parity_density_reads_npy_paths(tmp_path) -> None:
    kw = parity_density.example()
    np.save(tmp_path / "ref.npy", np.asarray(kw["y_true"]))
    np.save(tmp_path / "pred.npy", np.asarray(kw["y_pred"]))
    np.savez(tmp_path / "pairs.npz", y_true=np.asarray(kw["y_true"]), y_pred=np.asarray(kw["y_pred"]))
    a = parity_density(str(tmp_path / "ref.npy"), y_pred=str(tmp_path / "pred.npy"))
    b = parity_density(tmp_path / "pairs.npz")
    c = parity_density(y_true=kw["y_true"], y_pred=kw["y_pred"])
    assert a.matter_data["mae"] == pytest.approx(c.matter_data["mae"]) == pytest.approx(b.matter_data["mae"])
    spec = json.dumps(a.to_spec())
    assert "ref.npy" not in spec and "pred.npy" not in spec  # the spec holds the arrays, not the files
    with pytest.raises(mint.ExplainError) as info:
        parity_density(str(tmp_path / "missing.npy"), y_pred=kw["y_pred"])
    assert ".npy" in info.value.fix_hint


def test_a_million_points_are_fast_frugal_and_saved_binned(capsys) -> None:
    rng = np.random.default_rng(1)
    n = 1_000_000
    ref = rng.normal(0.0, 1.0, n)
    pred = ref + rng.normal(0.0, 0.03, n)
    tracemalloc.start()
    t0 = time.perf_counter()
    panel = parity_density(ref, pred, tolerance=100.0)
    t_build = time.perf_counter() - t0
    _, peak_build = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    t0 = time.perf_counter()
    exp = mint.explain(TAKEAWAY, panel, target="nature", width="single")
    t_render = time.perf_counter() - t0
    spec = json.dumps(exp.to_spec())
    with capsys.disabled():
        print(f"\nparity_density 10^6: build {t_build:.2f} s (peak {peak_build / 2**20:.0f} MiB traced), "
              f"render {t_render:.2f} s at Nature single, spec {len(spec) / 1024:.0f} kB")  # fmt: skip
    assert exp.ship, exp.issues
    assert panel.matter_data["stored"] == "binned"
    assert t_build < 5.0 and peak_build < 400 * 2**20
    assert len(spec) < 300_000  # the pairs alone would be ~20 MB
    assert "y_true" not in panel.to_spec() and "binned" in panel.to_spec()
    assert "binned counts" in " ".join(panel.facts) and "binned counts" in panel.measure_note
    assert panel.matter_data["mae"] == pytest.approx(30.0 * math.sqrt(2 / math.pi), rel=0.01)
    again = mint.load(json.loads(spec))
    assert again.panels["a"].to_spec() == panel.to_spec()
    assert again.panels["a"].facts == panel.facts


def test_the_registered_builder_writes_the_compact_spec() -> None:
    assert matter_kinds()["matter.parity_density"] is parity_density
    from mintfig._explain.layout import _BUILDERS

    assert _BUILDERS["matter.parity_density"] is parity_density


def test_binned_records_are_checked() -> None:
    rng = np.random.default_rng(2)
    ref = rng.normal(0.0, 1.0, 30_000)
    spec = parity_density(ref, ref + 0.01).to_spec()
    bad = json.loads(json.dumps(spec["binned"]))
    bad["metrics"]["n"] = 5
    with pytest.raises(mint.ExplainError):
        parity_density(binned=bad)
    with pytest.raises(mint.ExplainError):
        parity_density(ref, ref, binned=spec["binned"])


# ---- validation -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "over"),
    [("learning_curve", {"band": "iqr"}), ("learning_curve", {"n_train": [100, 50, 200, 300, 400, 500, 600]}),
     ("learning_curve", {"errors": {"A": [1.0, -2.0, 1.0, 1.0, 1.0, 1.0, 1.0]}}), ("learning_curve", {"target": 0}),
     ("learning_curve", {"compare": ("Equivariant", "Nope")}), ("learning_curve", {"errors": {"A": [1.0, 2.0]}}),
     ("parity_density", {"groups": ["Li"]}), ("parity_density", {"tolerance": -1.0}), ("parity_density", {"bins": 2}),
     ("parity_density", {"error_scale": 0})],
)  # fmt: skip
def test_bad_ml_input(kind: str, over: dict) -> None:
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
        if isinstance(good[name], list) and all(isinstance(v, float) for v in good[name]):
            cases += [{**good, name: [math.nan] * len(good[name])}, {**good, name: good[name][:-1]}]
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
