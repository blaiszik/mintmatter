"""_core: facts, validators, the JSON codec, matter_kind and the drawing context."""

from __future__ import annotations

import json
import math

import mintfig as mint
import numpy as np
import pytest
from mintfig._explain import layout as _layout

import mintmatter as mm
from mintmatter import _core
from mintmatter._core import (
    ARRAY_INLINE_MAX,
    Fact,
    MatterCtx,
    as_1d,
    as_pairs,
    as_range,
    check_supplied,
    from_jsonable,
    matter_kind,
    matter_panel,
    same_length,
    to_jsonable,
)

# --------------------------------------------------------------------------- facts


def test_fact_sentence_and_dict() -> None:
    f = Fact("band_gap", 1.734, "eV", item="CsPbI3", method="from the band edges")
    assert f.sentence() == "Band gap of CsPbI3: 1.734 eV (from the band edges)"
    d = f.to_dict()
    assert d["quantity"] == "band_gap" and d["provenance"] == "computed" and d["sentence"] == f.sentence()
    json.dumps(d)
    assert Fact("r_wp", 4.2, "%").sentence() == "Rwp: 4.2%"
    assert Fact("x", 1.0, text="E_g is 1 eV").sentence() == "Eg is 1 eV"


def test_check_supplied_flags_disagreement_only() -> None:
    computed = Fact("r_wp", 5.0, "%", method="from the profiles")
    same, issue = check_supplied(computed, 5.2, rel_tol=0.1)
    assert issue is None and same.provenance == "supplied" and same.value == 5.2
    _, issue = check_supplied(computed, 9.0, rel_tol=0.1)
    assert issue is not None
    assert issue["rule"] == "matter_fact_mismatch" and issue["blocks_ship"] is False
    assert "9" in issue["message"] and "5" in issue["message"] and issue["fix_hint"]


# --------------------------------------------------------------------------- validators


@pytest.mark.parametrize(
    "value",
    [None, [], [1.0], "abc", {"a": 1}, [[1, 2], [3, 4]], [math.nan, math.nan], [1, math.inf], ["a", "b"]],
)
def test_as_1d_rejects_bad_input(value: object) -> None:
    with pytest.raises(mint.ExplainError) as info:
        as_1d(value, "x")
    assert info.value.fix_hint


def test_as_1d_nan_policy() -> None:
    with pytest.raises(mint.ExplainError):
        as_1d([1.0, math.nan, 3.0], "x")
    assert np.isnan(as_1d([1.0, None, 3.0], "x", allow_nan=True)[1])


def test_same_length_and_pairs_and_range() -> None:
    assert same_length(a=[1, 2], b=np.zeros(2), c=None) == 2
    with pytest.raises(mint.ExplainError, match="lengths differ"):
        same_length(a=[1, 2], b=[1, 2, 3])
    assert as_pairs([(1, "a"), [2.5, "b"]], "p") == [(1.0, "a"), (2.5, "b")]
    with pytest.raises(mint.ExplainError):
        as_pairs([(1, "a")], "p", within=(2, 3))
    with pytest.raises(mint.ExplainError):
        as_pairs([(1, 2)], "p")  # label must be text
    with pytest.raises(mint.ExplainError):
        as_range((3, 1), "xlim")


# --------------------------------------------------------------------------- codec


def test_codec_small_and_large_arrays_are_exact() -> None:
    small = np.linspace(0, 1, 5)
    assert to_jsonable(small) == small.tolist()
    assert to_jsonable(np.array([1.0, np.nan])) == [1.0, None]
    big = np.random.default_rng(0).normal(size=ARRAY_INLINE_MAX + 1)  # synthetic
    enc = to_jsonable(big)
    assert set(enc) == {"$array"}
    back = from_jsonable(json.loads(json.dumps(enc)))
    assert back.dtype == big.dtype and np.array_equal(back, big)
    assert set(to_jsonable(big.tolist())) == {"$array"}
    with pytest.raises(TypeError):
        to_jsonable(object())


def test_codec_file_reference_is_hash_checked(tmp_path) -> None:
    path = tmp_path / "pattern.xy"
    path.write_text("10 1\n11 2\n", encoding="utf-8")
    enc = to_jsonable(path)
    assert enc["$file"]["path"] == str(path) and len(enc["$file"]["sha256"]) == 64
    assert from_jsonable(enc) == path
    path.write_text("10 1\n11 3\n", encoding="utf-8")
    with pytest.raises(mint.ExplainError, match="changed"):
        from_jsonable(enc)
    path.unlink()
    with pytest.raises(mint.ExplainError, match="does not exist"):
        from_jsonable(enc)


# --------------------------------------------------------------------------- matter_kind


@pytest.fixture
def toy_kind():
    """A throwaway kind registered for one test, then removed from both registries."""
    seen: dict = {}

    def _draw(ax, m: MatterCtx) -> None:
        seen["m"] = m
        ax.plot([0, 1], [0, 1], lw=m.lw(1.0))

    @matter_kind("zz_toy", positional=("y",), example=lambda: {"y": [1.0, 2.0, 3.0]})
    def zz_toy(y, *, title=None, explode=False):
        arr = as_1d(y, "y")
        if explode:
            raise IndexError("boom")
        return matter_panel(
            "zz_toy", _draw, title=title or "Toy", label="Signal", unit="a.u.",
            facts=[Fact("peak", float(arr.max()), "a.u.")], data={"y": arr},
        )  # fmt: skip

    yield zz_toy, seen
    _core._MATTER_KINDS.pop("matter.zz_toy", None)
    _layout._BUILDERS.pop("matter.zz_toy", None)
    _layout._POSITIONAL.pop("matter.zz_toy", None)
    _layout._EXTENSION_KINDS.discard("matter.zz_toy")


def test_matter_kind_records_spec_and_round_trips(toy_kind) -> None:
    zz_toy, _ = toy_kind
    panel = zz_toy(np.array([1.0, 2.0, 4.0]), title="R_wp")
    assert panel.kind == "matter.zz_toy"
    assert panel.to_spec() == {"kind": "matter.zz_toy", "y": [1.0, 2.0, 4.0], "title": "R_wp"}
    assert panel.title == "Rwp"  # header text is drawn in the Unicode form
    assert panel.facts == ["peak: 4 a.u."]
    exp = mint.explain("The toy peaks at 4", panel)
    assert mint.load(json.loads(json.dumps(exp.to_spec()))).panels["a"].to_spec() == panel.to_spec()
    assert [f.quantity for f in mm.facts(exp)["a"]] == ["peak"]


def test_matter_kind_errors_are_explain_errors(toy_kind) -> None:
    zz_toy, _ = toy_kind
    with pytest.raises(mint.ExplainError, match="Did you mean title"):
        zz_toy([1, 2], titel="x")
    with pytest.raises(mint.ExplainError, match="mm.zz_toy"):
        zz_toy()
    with pytest.raises(mint.ExplainError, match="IndexError"):
        zz_toy([1, 2], explode=True)
    with pytest.raises(mint.ExplainError, match="matter.zz_toy: y is empty"):
        zz_toy([])


def test_matter_ctx_sizes_follow_the_target(toy_kind) -> None:
    zz_toy, seen = toy_kind
    mint.explain("The toy peaks at 3", zz_toy([1, 2, 3]), target="nature", width="single")
    m = seen["m"]
    spec = mint.pub.JOURNALS["nature"]
    assert m.label_pt == spec.body_pt and m.tick_pt == spec.tick_pt
    assert m.fine_pt >= spec.font_min_pt
    assert m.lw(0.01) == spec.min_linewidth_pt
    assert m.lw(1.0) == pytest.approx(spec.body_pt / 8.5)
    assert 70 < m.width_mm < 89 and m.width_em > 25
    assert m.dark is False
    ax = next(a for a in m.ctx.fig.axes if hasattr(a, "_mintmatter"))
    assert ax._mintmatter.kind == "matter.zz_toy" and list(ax._mintmatter.data["y"]) == [1, 2, 3]


def test_facts_needs_an_explanation() -> None:
    with pytest.raises(mint.ExplainError):
        mm.facts("not a figure")


def test_data_is_the_public_view_of_a_panels_audit_data() -> None:
    import mintmatter as mm

    p = mm.parity_density(**mm.parity_density.example())
    d = mm.data(p)
    assert "mae" in d and not any(k.startswith("_") for k in d)
    assert list(mm.data(mm.render("t", p))) == ["a"]
