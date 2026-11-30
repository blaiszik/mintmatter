"""mintmatter.crystallography: d-spacings from the metric tensor, centring extinctions, merging."""

from __future__ import annotations

import math
from pathlib import Path

import mintfig as mint
import numpy as np
import pytest

import mintmatter as mm
from mintmatter.crystallography import (
    allowed,
    bragg_positions,
    cell_matrix,
    centering_of,
    d_spacing,
)

FIX = Path(__file__).resolve().parent / "fixtures"


def test_nacl_f_centring_leaves_the_rock_salt_reflections() -> None:
    st = mm.read(FIX / "NaCl.cif")
    pat = mm.read(FIX / "NaCl_CuKa.xy")
    refl = bragg_positions(st.cell, pat.wavelength, (float(pat.x[0]), float(pat.x[-1])), centering=st.spacegroup)
    assert [r.label for r in refl[:5]] == ["(111)", "(200)", "(220)", "(311)", "(222)"]
    assert [r.multiplicity for r in refl[:5]] == [8, 6, 12, 24, 8]
    primitive = bragg_positions(st.cell, pat.wavelength, (20, 80))
    assert primitive[0].label == "(110)"  # P keeps what F forbids


def test_positions_match_the_pattern_peaks() -> None:
    st = mm.read(FIX / "NaCl.cif")
    pat = mm.read(FIX / "NaCl_CuKa.xy")
    x, y = np.asarray(pat.x), np.asarray(pat.y)
    refl = {r.label: r for r in bragg_positions(st.cell, pat.wavelength, (20, 80), centering="F")}
    for label in ("(111)", "(200)", "(220)", "(222)", "(400)", "(420)"):  # the reflections well above noise
        r = refl[label]
        win = np.abs(x - r.two_theta) < 0.3
        assert abs(x[win][np.argmax(y[win])] - r.two_theta) <= 0.05, label


def test_d_spacing_matches_closed_forms() -> None:
    a, c = 2.8161, 14.0536
    hexagonal = cell_matrix((a, a, c, 90, 90, 120))
    for h, k, l in [(0, 0, 3), (1, 0, 4), (1, 1, 0), (0, 1, 2)]:
        expect = 1.0 / math.sqrt(4.0 / 3.0 * (h * h + h * k + k * k) / a**2 + l * l / c**2)
        assert d_spacing(hexagonal, (h, k, l)) == pytest.approx(expect, rel=1e-10)
    # the matrix from a CIF and the six-number form agree
    st = mm.read(FIX / "LiCoO2.cif")
    assert d_spacing(st.cell, (1, 0, 4)) == pytest.approx(d_spacing(hexagonal, (1, 0, 4)), rel=1e-6)
    # triclinic: compare with the general formula through the reciprocal lengths
    cell = (5.1, 6.2, 7.3, 81.0, 95.0, 103.0)
    m = cell_matrix(cell)
    recip = np.linalg.inv(m).T  # rows are the reciprocal vectors b1, b2, b3
    assert d_spacing(cell, (1, 2, -1)) == pytest.approx(1 / np.linalg.norm(np.array([1, 2, -1]) @ recip), rel=1e-10)


def test_licoo2_r_centring_on_hexagonal_axes() -> None:
    st = mm.read(FIX / "LiCoO2.cif")
    labels = [r.label for r in bragg_positions(st.cell, 1.540562, (15, 50), centering=st.spacegroup)]
    assert labels == ["(003)", "(101)", "(006)", "(012)", "(104)", "(015)"]
    # 1 0 1 and its position twin 0 -1 1 merge into one named entry
    first = bragg_positions(st.cell, 1.540562, (37, 38), centering="R")[0]
    assert first.label == "(101)" and len(first.hkls) == first.multiplicity == 6


@pytest.mark.parametrize(
    ("centering", "hkl", "ok"),
    [("I", (1, 1, 0), True), ("I", (1, 0, 0), False), ("F", (2, 0, 0), True), ("F", (2, 1, 0), False),
     ("A", (1, 1, 1), True), ("A", (1, 1, 0), False), ("B", (1, 1, 1), True), ("B", (1, 1, 0), False),
     ("C", (1, 1, 0), True), ("C", (1, 0, 0), False), ("R", (0, 0, 3), True), ("R", (0, 0, 1), False)],
)  # fmt: skip
def test_centring_rules(centering: str, hkl: tuple[int, int, int], ok: bool) -> None:
    assert allowed(hkl, centering) is ok


def test_bad_input_raises_explain_error() -> None:
    with pytest.raises(mint.ExplainError):
        bragg_positions([[1, 0, 0], [0, 1, 0]], 1.54, (10, 80))
    with pytest.raises(mint.ExplainError):
        bragg_positions(np.eye(3) * 4, -1.0, (10, 80))
    with pytest.raises(mint.ExplainError):
        bragg_positions(np.eye(3) * 4, 1.54, (80, 10))
    with pytest.raises(mint.ExplainError):
        centering_of("Xm-3m")
    with pytest.raises(mint.ExplainError):
        d_spacing(np.eye(3), (0, 0, 0))
