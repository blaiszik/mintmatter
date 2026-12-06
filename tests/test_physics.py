"""Tests for physics panels (mintmatter.physics) and domain audit rules (mintmatter.rules.physics)."""

from __future__ import annotations

import ast
import json
import math
import re
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import mintfig as mint
import numpy as np
import pytest
from mintfig.specs import JOURNALS

import mintmatter as mm
import mintmatter.physics as mphys
import mintmatter.rules.physics  # noqa: F401 - register physics audit rules
from mintmatter.audit import check_matter

matplotlib.use("Agg")

PHYSICS_KINDS = ("matter.arpes", "matter.bloch", "matter.corner", "matter.hist_ratio", "matter.hysteresis")
TAKEAWAY = "The physics panel shows the computed result"
LAYOUT_RULES = {"font_sizes", "text_overlaps"}
_MATH = re.compile(r"(?<!\\)\$.*?(?<!\\)\$")


def _build(kind: str):
    builder = mm.matter_kinds()[kind]
    assert callable(builder.example), f"{kind} registers no example"
    return builder(**builder.example())


def _rules(exp: mint.Explanation) -> set[str]:
    return {str(i.get("rule")) for i in [*exp.issues, *exp.advisories]}


def _drawn_texts(fig) -> list[str]:
    from matplotlib.text import Text

    return [t.get_text() for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]


def _shown(text: str) -> str:
    return _MATH.sub("", text).replace(r"\$", "$")


def _fact_map(exp: mint.Explanation) -> dict[str, list]:
    out: dict[str, list] = {}
    for f in mm.facts(exp)["a"]:
        out.setdefault(f.quantity, []).append(f)
    return out


# --------------------------------------------------------------------------- #
# Registry, JSON round-trip & literal lint
# --------------------------------------------------------------------------- #


def test_physics_kinds_registered() -> None:
    kinds = mm.matter_kinds()
    for k in PHYSICS_KINDS:
        assert k in kinds, f"{k} not registered"
    assert set(mphys.__all__) == {"arpes", "bloch", "corner", "hist_ratio", "hysteresis"}


@pytest.mark.parametrize("kind", PHYSICS_KINDS)
def test_json_spec_round_trip(kind: str) -> None:
    panel = _build(kind)
    exp = mint.explain(TAKEAWAY, panel)
    spec = json.loads(json.dumps(exp.to_spec()))
    again = mint.load(spec)
    assert again.panels["a"].kind == kind
    assert again.panels["a"].to_spec() == panel.to_spec()
    plt.close(exp.fig)
    plt.close(again.fig)


def test_literal_lint_physics_module() -> None:
    size_keywords = {"fontsize", "labelsize", "linewidth", "lw", "markersize", "ms"}
    path = Path(mphys.__file__).resolve()
    tree = ast.parse(path.read_text("utf-8"))

    def is_number(node: ast.AST) -> bool:
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            node = node.operand
        return isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool)

    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            callee = fn.attr if isinstance(fn, ast.Attribute) else fn.id if isinstance(fn, ast.Name) else ""
            for kw in node.keywords:
                if kw.arg is None:
                    continue
                if (kw.arg in size_keywords or (kw.arg == "s" and callee == "scatter")) and is_number(kw.value):
                    hits.append(f"line {node.lineno}: {callee}({kw.arg}={ast.unparse(kw.value)})")
        elif isinstance(node, ast.Dict):
            for key, val in zip(node.keys, node.values, strict=True):
                if isinstance(key, ast.Constant) and key.value in size_keywords and is_number(val):
                    hits.append(f"line {node.lineno}: {{{key.value!r}: {ast.unparse(val)}}}")
    assert not hits, f"Literal sizes found in physics.py: {hits}"


# --------------------------------------------------------------------------- #
# Journal matrix & dark theme ship-gate checks
# --------------------------------------------------------------------------- #


_MATRIX = [
    ("nature", "single", "mintfig"),
    ("aps", "single", "mintfig"),
    ("aps", "double", "mintfig"),
    ("aip", "double", "mintfig"),
    ("aps", "double", "obsidian"),
    ("nature", "single", "obsidian"),
]


@pytest.mark.parametrize(("journal", "width", "style"), _MATRIX)
@pytest.mark.parametrize("kind", PHYSICS_KINDS)
def test_ships_across_journals_and_dark_theme(kind: str, journal: str, width: str, style: str) -> None:
    exp = mint.explain(TAKEAWAY, _build(kind), target=journal, width=width, style=style)
    try:
        assert abs(exp.width_mm - JOURNALS[journal].widths_mm[width]) < 0.15
        assert exp.ship, f"{kind} failed ship at {journal}/{width}/{style}: {exp.issues}"
        assert not (_rules(exp) & LAYOUT_RULES), f"{kind} layout issues at {journal}/{width}/{style}: {exp.issues}"
        if journal == "nature" and width == "single" and style == "mintfig":
            for text in _drawn_texts(exp.fig):
                shown = _shown(text)
                assert not re.search(r"[A-Za-z0-9)][_^]", shown), f"raw markup drawn in {kind}: {text!r}"
            surfaces = [exp.alt_text, exp.to_text(), *exp.panels["a"].facts, str(exp.summary()["deliver"]["caption"])]
            surfaces += [f.sentence() for f in mm.facts(exp)["a"]]
            for text in surfaces:
                assert "$" not in text and not re.search(r"[A-Za-z0-9)][_^]", text), f"raw markup in text surface ({kind}): {text!r}"
    finally:
        plt.close(exp.fig)


def test_corner_two_to_five_params_and_modes() -> None:
    rng = np.random.default_rng(123)
    for d in (2, 4, 5):
        pts = rng.normal(loc=np.arange(d, dtype=float), scale=0.4, size=(350, d))
        names = [f"θ_{i + 1}" for i in range(d)]
        panel = mphys.corner(pts, names, truths=np.arange(d, dtype=float).tolist())
        exp = mint.explain(TAKEAWAY, panel, target="aps", width="double")
        try:
            assert exp.ship, exp.issues
            assert not (_rules(exp) & LAYOUT_RULES), exp.issues
        finally:
            plt.close(exp.fig)


def test_hist_ratio_modes_and_log_scale() -> None:
    ex = mphys.hist_ratio.example()
    for mode, yscale in (("ratio", "linear"), ("pull", "log")):
        panel = mphys.hist_ratio(**{**ex, "ratio_mode": mode, "y_scale": yscale})
        exp = mint.explain(TAKEAWAY, panel, target="aps", width="single")
        try:
            assert exp.ship, exp.issues
            assert not (_rules(exp) & LAYOUT_RULES), exp.issues
        finally:
            plt.close(exp.fig)


def test_arpes_narrow_simplification() -> None:
    ex = mphys.arpes.example()
    exp = mint.explain(TAKEAWAY, mphys.arpes(**ex), target="science", width="single")
    try:
        assert exp.ship, exp.issues
        assert not (_rules(exp) & LAYOUT_RULES), exp.issues
    finally:
        plt.close(exp.fig)


def test_bloch_discrete_states_and_labels() -> None:
    panel = mphys.bloch(
        states={"|ψ_1⟩": [1.0, 0.0, 0.0], "|ψ_2⟩": [0.0, 0.6, 0.6]},
        target=[0.0, 0.0, 1.0],
    )
    exp = mint.explain(TAKEAWAY, panel, target="aps", width="single")
    try:
        assert exp.ship, exp.issues
        assert not (_rules(exp) & LAYOUT_RULES), exp.issues
    finally:
        plt.close(exp.fig)


# --------------------------------------------------------------------------- #
# Computed facts accuracy against analytical ground truth
# --------------------------------------------------------------------------- #


def test_hysteresis_known_coercivity_remanence_saturation() -> None:
    h_c_true, m_sat_true, w = 0.60, 4.0, 0.30
    h_down = np.linspace(3.0, -3.0, 401)
    h_up = np.linspace(-3.0, 3.0, 401)[1:]
    field = np.concatenate([h_down, h_up])
    mag = np.concatenate([m_sat_true * np.tanh((h_down + h_c_true) / w), m_sat_true * np.tanh((h_up - h_c_true) / w)])
    exp = mint.explain(TAKEAWAY, mphys.hysteresis(field, mag))
    try:
        fm = _fact_map(exp)
        assert math.isclose(fm["coercivity"][0].value, h_c_true, abs_tol=0.01)
        assert math.isclose(fm["saturation"][0].value, m_sat_true, abs_tol=0.01)
        expected_mr = m_sat_true * math.tanh(h_c_true / w)
        assert math.isclose(fm["remanence"][0].value, expected_mr, abs_tol=0.02)
        assert fm["hysteresis_loss"][0].value > 0.0
    finally:
        plt.close(exp.fig)


def test_bloch_known_purity_radius_theta_fidelity() -> None:
    # Mixed state r = (0.6, 0.0, 0.0): |r| = 0.6, purity = (1 + 0.36)/2 = 0.68, theta = 90 deg.
    # Fidelity to pure target |+> = (1, 0, 0): F = 0.5 * (1 + 0.6) = 0.80.
    panel = mphys.bloch(states=[[0.6, 0.0, 0.0]], labels=["ρ"], target=[1.0, 0.0, 0.0])
    exp = mint.explain(TAKEAWAY, panel)
    try:
        fm = _fact_map(exp)
        assert math.isclose(fm["bloch_radius"][0].value, 0.6, abs_tol=1e-4)
        assert math.isclose(fm["purity"][0].value, 0.68, abs_tol=1e-4)
        assert math.isclose(fm["theta_deg"][0].value, 90.0, abs_tol=1e-2)
        assert math.isclose(fm["fidelity_to_target"][0].value, 0.80, abs_tol=1e-4)
    finally:
        plt.close(exp.fig)


def test_corner_known_median_and_correlation() -> None:
    rng = np.random.default_rng(99)
    x = rng.normal(loc=5.0, scale=1.0, size=2000)
    y = 2.0 * x + rng.normal(loc=0.0, scale=0.1, size=2000)  # strong positive correlation ~0.999
    samples = np.column_stack([x, y])
    exp = mint.explain(TAKEAWAY, mphys.corner(samples, ["x", "y"]))
    try:
        fm = _fact_map(exp)
        meds = {f.item: f.value for f in fm["posterior_median"]}
        assert math.isclose(meds["x"], float(np.median(x)), abs_tol=1e-3)
        assert math.isclose(meds["y"], float(np.median(y)), abs_tol=1e-3)
        assert fm["strongest_correlation"][0].value > 0.98
    finally:
        plt.close(exp.fig)


def test_hist_ratio_known_chi2_ndf_and_max_pull() -> None:
    # 4 bins, model = [100, 100, 100, 100], sigma = sqrt(100) = 10.
    # data = [110, 90, 120, 100] -> pulls = [+1, -1, +2, 0] -> chi2 = 6, ndf = 4 -> chi2/ndf = 1.5, max_pull = 2.0.
    edges = [0.0, 1.0, 2.0, 3.0, 4.0]
    counts = [110.0, 90.0, 120.0, 100.0]
    model = {"Bkg": [80.0, 80.0, 80.0, 80.0], "Sig": [20.0, 20.0, 20.0, 20.0]}
    exp = mint.explain(TAKEAWAY, mphys.hist_ratio(edges, counts, model))
    try:
        fm = _fact_map(exp)
        assert math.isclose(fm["chi2_ndf"][0].value, 1.5, abs_tol=1e-4)
        assert fm["total_events"][0].value == 420
        assert math.isclose(fm["max_pull"][0].value, 2.0, abs_tol=1e-4)
    finally:
        plt.close(exp.fig)


def test_arpes_known_bandwidth_and_peak_k() -> None:
    k = np.linspace(-0.4, 0.4, 81)
    e = np.linspace(-0.8, 0.2, 101)
    kk, ee = np.meshgrid(k, e)
    # Sharp parabolic band from E = -0.60 at k = 0 up to E = 0.0 at |k| = 0.30.
    e_band = -0.60 + (0.60 / 0.09) * kk**2
    z = np.exp(-0.5 * ((ee - e_band) / 0.02) ** 2) * (ee <= 0.0)
    # Add strongest hotspot at k = 0.10.
    z += 0.5 * np.exp(-0.5 * (((kk - 0.10) / 0.015) ** 2 + ((ee - (-0.60 + 0.60 / 9.0)) / 0.015) ** 2))
    exp = mint.explain(TAKEAWAY, mphys.arpes(k, e, z, fermi_energy=0.0))
    try:
        fm = _fact_map(exp)
        assert math.isclose(fm["fermi_level"][0].value, 0.0, abs_tol=1e-4)
        assert math.isclose(fm["bandwidth"][0].value, 0.60, abs_tol=0.05)
        assert math.isclose(fm["peak_k"][0].value, 0.10, abs_tol=0.02)
    finally:
        plt.close(exp.fig)


# --------------------------------------------------------------------------- #
# Invalid inputs raise ExplainError with fix_hint
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("fn", "kwargs"),
    [
        (mphys.corner, {"samples": [[1.0, 2.0]], "param_names": ["a", "b"]}),  # too few samples
        (mphys.corner, {"samples": np.zeros((20, 2)), "param_names": ["a", "b"]}),  # zero variance
        (mphys.corner, {"samples": np.random.default_rng(1).normal(size=(20, 2)), "param_names": ["a", "b", "c"]}),
        (mphys.corner, {"samples": np.random.default_rng(1).normal(size=(20, 1)), "param_names": ["a"]}),
        (mphys.hist_ratio, {"bin_edges": [0, 1, 2], "data_counts": [10, 20, 30], "model_components": {"m": [10, 20]}}),
        (mphys.hist_ratio, {"bin_edges": [2, 1, 0], "data_counts": [10, 20], "model_components": {"m": [10, 20]}}),
        (mphys.hist_ratio, {"bin_edges": [0, 1, 2], "data_counts": [-1, 5], "model_components": {"m": [1, 5]}}),
        (mphys.hist_ratio, {"bin_edges": [0, 1, 2], "data_counts": [1, 5], "model_components": {}, "ratio_mode": "pull"}),
        (mphys.hysteresis, {"field": [1.0, 2.0], "polarization": [1.0, 2.0]}),  # < 4 points
        (mphys.hysteresis, {"field": [1, 2, 3, 4], "polarization": [1, 2, 3], "sweep": "full"}),
        (mphys.hysteresis, {"field": [1, 2, 3, 4], "polarization": [1, 2, 3, 4], "sweep": "bad"}),
        (mphys.arpes, {"k": [0, 1, 2], "energy": [-1, 0, 1], "intensity": np.ones((2, 3))}),  # shape mismatch
        (mphys.arpes, {"k": [2, 1, 0], "energy": [-1, 0, 1], "intensity": np.ones((3, 3))}),  # non-increasing k
        (mphys.arpes, {"k": [0, 1, 2], "energy": [-1, 0, 1], "intensity": np.ones((3, 3)), "cmap": "not_a_cmap"}),
        (mphys.bloch, {}),  # neither trajectory nor states
        (mphys.bloch, {"trajectory": [[1.0, 0.0], [0.0, 1.0]]}),  # 2D instead of 3D
        (mphys.bloch, {"states": {"s": [1.0, 0.0]}}),  # length-2 vector
        (mphys.bloch, {"trajectory": [[0, 0, 1], [1, 0, 0]], "unknown_kw": 1}),
    ],
)
def test_invalid_inputs_raise_explain_error(fn, kwargs) -> None:
    with pytest.raises(mint.ExplainError) as info:
        fn(**kwargs)
    assert info.value.fix_hint.strip()


# --------------------------------------------------------------------------- #
# Seeded domain audit rules (mintmatter.rules.physics)
# --------------------------------------------------------------------------- #


def _fired_rules(audit: dict) -> dict[str, dict]:
    return {str(i["rule"]): i for i in audit["issues"]}


def test_rule_bloch_unphysical_state_blocks_ship() -> None:
    # Seeded defect: Bloch vector |r| = 1.25 > 1.001
    bad_exp = mint.explain(TAKEAWAY, mphys.bloch(states=[[1.25, 0.0, 0.0]]))
    good_exp = mint.explain(TAKEAWAY, mphys.bloch(**mphys.bloch.example()))
    try:
        bad_audit = check_matter(bad_exp)
        fired = _fired_rules(bad_audit)
        assert "physics_bloch_unphysical_state" in fired
        assert fired["physics_bloch_unphysical_state"]["blocks_ship"] is True
        assert bad_audit["ship"] is False

        good_audit = check_matter(good_exp)
        assert "physics_bloch_unphysical_state" not in _fired_rules(good_audit)
    finally:
        plt.close(bad_exp.fig)
        plt.close(good_exp.fig)


def test_rule_arpes_missing_fermi() -> None:
    ex = mphys.arpes.example()
    bad_exp = mint.explain(TAKEAWAY, mphys.arpes(**{**ex, "fermi_energy": None, "mdc_e": None}))
    good_exp = mint.explain(TAKEAWAY, mphys.arpes(**ex))
    try:
        bad_audit = check_matter(bad_exp)
        fired = _fired_rules(bad_audit)
        assert "physics_arpes_missing_fermi" in fired
        assert fired["physics_arpes_missing_fermi"]["blocks_ship"] is False

        good_audit = check_matter(good_exp)
        assert "physics_arpes_missing_fermi" not in _fired_rules(good_audit)
    finally:
        plt.close(bad_exp.fig)
        plt.close(good_exp.fig)


def test_rule_hist_missing_uncertainty() -> None:
    ex = mphys.hist_ratio.example()
    zeros = [0.0] * len(ex["data_counts"])
    bad_exp = mint.explain(TAKEAWAY, mphys.hist_ratio(**{**ex, "data_errors": zeros}))
    good_exp = mint.explain(TAKEAWAY, mphys.hist_ratio(**ex))
    try:
        bad_audit = check_matter(bad_exp)
        fired = _fired_rules(bad_audit)
        assert "physics_hist_missing_uncertainty" in fired
        assert fired["physics_hist_missing_uncertainty"]["blocks_ship"] is False

        good_audit = check_matter(good_exp)
        assert "physics_hist_missing_uncertainty" not in _fired_rules(good_audit)
    finally:
        plt.close(bad_exp.fig)
        plt.close(good_exp.fig)


def test_rule_corner_missing_quantiles() -> None:
    ex = mphys.corner.example()
    bad_exp = mint.explain(TAKEAWAY, mphys.corner(**{**ex, "quantiles": ()}))
    good_exp = mint.explain(TAKEAWAY, mphys.corner(**ex))
    try:
        bad_audit = check_matter(bad_exp)
        fired = _fired_rules(bad_audit)
        assert "physics_corner_missing_quantiles" in fired
        assert fired["physics_corner_missing_quantiles"]["blocks_ship"] is False

        good_audit = check_matter(good_exp)
        assert "physics_corner_missing_quantiles" not in _fired_rules(good_audit)
    finally:
        plt.close(bad_exp.fig)
        plt.close(good_exp.fig)


def test_rule_hysteresis_missing_units() -> None:
    ex = mphys.hysteresis.example()
    bad_exp = mint.explain(TAKEAWAY, mphys.hysteresis(**{**ex, "field_unit": "", "y_unit": ""}))
    good_exp = mint.explain(TAKEAWAY, mphys.hysteresis(**ex))
    try:
        bad_audit = check_matter(bad_exp)
        fired = _fired_rules(bad_audit)
        assert "physics_hysteresis_missing_units" in fired
        assert fired["physics_hysteresis_missing_units"]["blocks_ship"] is False

        good_audit = check_matter(good_exp)
        assert "physics_hysteresis_missing_units" not in _fired_rules(good_audit)
    finally:
        plt.close(bad_exp.fig)
        plt.close(good_exp.fig)


# --------------------------------------------------------------------------- #
# Options: corner smooth/square, hist_ratio component_labels, bloch readout,
# hysteresis saturation mark
# --------------------------------------------------------------------------- #


def _corner_cells(exp: mint.Explanation) -> list:
    return [c for c in exp.axes["a"].child_axes if c.get_visible()]


def test_corner_square_cells_and_three_ticks() -> None:
    ex = mphys.corner.example()
    exp = mint.explain(TAKEAWAY, mphys.corner(**ex), target="aps", width="double")
    try:
        exp.fig.canvas.draw()
        for cell in _corner_cells(exp):
            bb = cell.get_window_extent()
            assert bb.width == pytest.approx(bb.height, rel=0.03), "corner cells are square by default"
            for ticks, (lo, hi) in ((cell.get_xticks(), cell.get_xlim()), (cell.get_yticks(), cell.get_ylim())):
                inside = [t for t in ticks if lo <= t <= hi]
                assert len(inside) <= 3
                assert all(lo + 0.02 * (hi - lo) < t < hi - 0.02 * (hi - lo) for t in inside), "ticks clear the edges"
        loose = mint.explain(TAKEAWAY, mphys.corner(**{**ex, "square": False}), target="aps", width="double")
        loose.fig.canvas.draw()
        ratios = [c.get_window_extent().width / c.get_window_extent().height for c in _corner_cells(loose)]
        assert max(abs(r - 1.0) for r in ratios) > 0.05, "square=False stretches cells to the panel"
        plt.close(loose.fig)
    finally:
        plt.close(exp.fig)


def test_corner_smooth_draws_smooth_marginals() -> None:
    ex = {**mphys.corner.example(), "bins": 30}
    stepped = mphys.corner(**ex)
    smooth = mphys.corner(**{**ex, "smooth": 1.5})
    assert stepped.matter_data["smooth"] is None and smooth.matter_data["smooth"] == 1.5
    exp = mint.explain(TAKEAWAY, smooth)
    try:
        diag_lines = [ln for c in _corner_cells(exp) for ln in c.get_lines() if len(ln.get_xdata()) == 30]
        assert len(diag_lines) == 3, "each marginal is one smooth curve through the bin centres"
        assert exp.ship, exp.issues
    finally:
        plt.close(exp.fig)


def test_hist_ratio_component_labels() -> None:
    ex = mphys.hist_ratio.example()
    on = mint.explain(TAKEAWAY, mphys.hist_ratio(**ex), target="aps", width="double")
    off_panel = mphys.hist_ratio(**{**ex, "component_labels": False})
    off = mint.explain(TAKEAWAY, off_panel, target="aps", width="double")
    try:
        names = list(ex["model_components"])
        drawn = " ".join(_drawn_texts(on.fig))
        assert all(n in drawn for n in names), drawn
        assert on.ship and not (_rules(on) & LAYOUT_RULES), on.issues
        in_plot = " ".join(t.get_text() for ax in off.fig.axes for t in ax.texts)
        assert not any(n in in_plot for n in names), "component_labels=False names them only in the header"
        assert "stacked:" in off_panel.measure_note
    finally:
        plt.close(on.fig)
        plt.close(off.fig)


def test_hysteresis_marks_saturation_like_remanence_and_coercivity() -> None:
    exp = mint.explain(TAKEAWAY, mphys.hysteresis(**mphys.hysteresis.example()), target="aps", width="double")
    try:
        drawn = _drawn_texts(exp.fig)
        for sub in ("s", "r", "c"):
            assert any(r"\mathregular{" + sub + "}" in t for t in drawn), (sub, drawn)
        assert exp.ship and not (_rules(exp) & LAYOUT_RULES), exp.issues
    finally:
        plt.close(exp.fig)


def test_bloch_readout_beside_final_state() -> None:
    ex = mphys.bloch.example()
    exp = mint.explain(TAKEAWAY, mphys.bloch(**ex), target="aps", width="double")
    plain = mint.explain(TAKEAWAY, mphys.bloch(**{**ex, "readout": None}), target="aps", width="double")
    radius = mint.explain(TAKEAWAY, mphys.bloch(**{**ex, "readout": "radius"}), target="aps", width="double")
    try:
        purity = mphys.bloch(**ex).matter_data["purity"]
        assert f"purity {purity:.2f}" in _drawn_texts(exp.fig)
        assert exp.ship and not (_rules(exp) & LAYOUT_RULES), exp.issues
        assert not any(t.startswith("purity") for t in _drawn_texts(plain.fig))
        assert any(t.startswith("|r| = ") for t in _drawn_texts(radius.fig))
    finally:
        for e in (exp, plain, radius):
            plt.close(e.fig)
    with pytest.raises(mint.ExplainError):
        mphys.bloch(trajectory=ex["trajectory"], readout="fidelity")
    assert mphys.bloch(states=[[0.0, 0.0, 1.0]]).matter_data["readout"] is None
