"""``mm.fix``: mechanical fixes for heuristic findings; the data are never touched."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals" / "matter_bench"))
import corpus

from mintmatter.fix import fix
from mintmatter.rules import run_rules


def _data(fig) -> list[np.ndarray]:
    out = []
    for ax in fig.axes:
        out += [np.asarray(ln.get_xydata()).copy() for ln in ax.get_lines()]
        out += [np.asarray(c.get_offsets()).copy() for c in ax.collections]
        out += [np.asarray(c.get_array()).copy() for c in ax.collections if c.get_array() is not None]
        out += [np.asarray(im.get_array()).copy() for im in ax.images]
    return out


@pytest.mark.parametrize(
    ("build", "rule_id"),
    [
        (lambda: corpus.mpl_ftir(False), "matter_axis_not_reversed"),
        (lambda: corpus.mpl_nmr(False), "matter_axis_not_reversed"),
        (lambda: corpus.mpl_parity(square=False), "matter_parity_not_square"),
        (lambda: corpus.mpl_nyquist(equal=False), "matter_nyquist_not_equal"),
        (lambda: corpus.mpl_map("jet"), "matter_banned_colormap"),
    ],
)
def test_fixes_the_finding_and_leaves_the_data(build, rule_id: str) -> None:
    fig = build()
    before = _data(fig)
    report = fix(fig)
    assert rule_id in {c["rule"] for c in report["changed"]}
    assert rule_id not in report["remaining"]
    assert rule_id not in {i["rule"] for i in run_rules(fig, tiers=("heuristic",))[0]}
    after = _data(fig)
    assert len(before) == len(after) and all(np.array_equal(a, b) for a, b in zip(before, after, strict=True))


def test_jet_becomes_viridis() -> None:
    fig = corpus.mpl_map("jet")
    fix(fig)
    assert fig.axes[0].collections[0].cmap.name == "viridis"


def test_what_cannot_be_guessed_is_left_for_a_person() -> None:
    report = fix(corpus.mpl_cv(False))
    assert not report["changed"]
    assert {"matter_cv_missing_reference", "matter_cv_missing_scan_rate"} <= {i["rule"] for i in report["needs_human"]}
    assert all(i["fix_hint"] for i in report["needs_human"])


def test_clean_figure_is_unchanged() -> None:
    report = fix(corpus.mpl_ftir(True))
    assert report == {"changed": [], "needs_human": [], "remaining": []}


def test_mintmatter_panels_are_left_alone() -> None:
    fig = corpus.tampered_aspect("nyquist")
    report = fix(fig)
    assert not report["changed"]
    assert fig.axes[0].get_aspect() != 1.0


def test_rejects_other_objects() -> None:
    import mintfig as mint

    with pytest.raises(mint.ExplainError):
        fix("not a figure")


def test_recolour_updates_the_colour_bar_of_an_unpickled_figure() -> None:
    """A figure loaded from a pickle has lost the image -> colour bar callback; fix redraws the bar itself."""
    import pickle

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    im = ax.imshow(np.arange(64.0).reshape(8, 8), cmap="jet")
    fig.colorbar(im, ax=ax, label="Counts")
    ax.set_xlabel("x (nm)")
    ax.set_ylabel("y (nm)")
    copy = pickle.loads(pickle.dumps(fig))
    plt.close(fig)
    fix(copy)
    bars = [cax._colorbar for cax in copy.axes if getattr(cax, "_colorbar", None) is not None]
    assert bars and all(cb.cmap.name == "viridis" for cb in bars)
    assert copy.axes[0].images[0].cmap.name == "viridis"
    plt.close(copy)


def test_parity_repair_picks_tidy_limits_that_hold_the_data() -> None:
    fig = corpus.mpl_parity(square=False)
    ax = fig.axes[0]
    ax.set_xlim(-3.478, 0.4561)
    ax.set_ylim(-3.2, 0.31)
    report = fix(fig)
    action = next(c["action"] for c in report["changed"] if c["rule"] == "matter_parity_not_square")
    assert "-4 to 1" in action
    assert ax.get_xlim() == ax.get_ylim() == (-4.0, 1.0)
