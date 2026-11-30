"""Core hooks for panel modules: width-dependent height, frames, series expand, compact
spec, rebuild from stored arguments, advisories from a draw callback."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import mintfig as mint
import pytest
from mintfig._explain import layout as _layout

from mintmatter import _core
from mintmatter._core import kind_arguments, matter_kind, matter_panel, rebuild


@pytest.fixture
def cleanup():
    yield
    for full in [k for k in _core._MATTER_KINDS if k.startswith("matter.zz_")]:
        _core._MATTER_KINDS.pop(full)
        _layout._BUILDERS.pop(full, None)
        _layout._POSITIONAL.pop(full, None)
        _layout._EXTENSION_KINDS.discard(full)


def _draw(ax, m):
    ax.plot([0, 1], [0, 1], lw=m.lw(1.0))
    ax.set_xlabel("x (nm)", fontsize=m.label_pt)
    ax.set_ylabel("y (nm)", fontsize=m.label_pt)


def test_height_may_depend_on_width() -> None:
    one = matter_panel("zz_h", _draw, height_mm=lambda w: 0.5 * w)
    two = matter_panel("zz_h", _draw, height_mm=lambda w, sizes: 0.25 * w * float(sizes.scale))
    fixed = matter_panel("zz_h", _draw, height_mm=40.0, min_height_mm=lambda w: 0.1 * w)

    class Sizes:
        scale = 2.0

    assert one._height_mm(80.0, None, Sizes, None) == 40.0
    assert two._height_mm(80.0, None, Sizes, None) == 40.0
    assert fixed._height_mm(10.0, None, Sizes, None) == 40.0 and fixed._min_height_mm(80.0, None, Sizes, None) == 8.0


def test_frames_pass_through() -> None:
    def frames(ctx, ax, rect):
        return [(ax, rect)]

    assert matter_panel("zz_f", _draw, frames=frames)._frames is frames
    assert matter_panel("zz_f", _draw)._frames is None


def test_advise_reaches_the_figure_without_blocking(cleanup) -> None:
    def draw(ax, m):
        _draw(ax, m)
        m.advise("The inset was left out at this width.", "Use a wider column.", rule="matter_inset_dropped")

    exp = mint.explain("A toy panel", matter_panel("zz_a", draw))
    issue = next(i for i in exp.issues if i["rule"] == "matter_inset_dropped")
    assert issue["blocks_ship"] is False and exp.ship


def test_series_expand_spec_hook_and_rebuild(cleanup, tmp_path) -> None:
    files = []
    for i, v in enumerate((1.0, 2.0, 3.0)):
        f = tmp_path / f"scan{i}.txt"
        f.write_text(str(v))
        files.append(f)

    def expand(value):
        items = value if isinstance(value, list) else [value]
        return {"values": [float(open(f).read()) for f in items]}

    def compact(recorded, panel):
        return {**recorded, "values": [round(v, 1) for v in recorded["values"]], "note": "compact"}

    @matter_kind("zz_series", positional=("values",), expand=expand, spec=compact)
    def zz_series(values, *, note=None):
        return matter_panel("zz_series", _draw, facts=(), data={"values": list(values)})

    panel = zz_series([str(f) for f in files])
    assert panel.matter_data["values"] == [1.0, 2.0, 3.0]
    assert panel.spec == {"values": [1.0, 2.0, 3.0], "note": "compact"}
    info = _core._MATTER_KINDS["matter.zz_series"]
    assert info.expand is expand and info.spec is compact
    again = rebuild("zz_series", panel.to_spec())
    assert again.matter_data["values"] == [1.0, 2.0, 3.0]
    assert kind_arguments("zz_series") == ("values", "note")
    assert zz_series([1.0, 5.0]).matter_data["values"] == [1.0, 5.0]  # numbers are not a series


def test_rebuild_and_arguments_for_a_real_kind() -> None:
    kw = _core._MATTER_KINDS["matter.xrd"].example()
    panel = rebuild("matter.xrd", {"kind": "matter.xrd", **kw})
    assert panel.kind == "matter.xrd"
    assert "two_theta" in kind_arguments("xrd")
    with pytest.raises(mint.ExplainError):
        rebuild("xrdd", kw)
    with pytest.raises(mint.ExplainError):
        rebuild("xrd", {**kw, "two_thta": [1, 2]})
