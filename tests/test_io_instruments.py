"""Instrument readers: powder patterns, JCAMP-DX, BioLogic .mpt, Gamry .DTA, TIFF, and read().

Every instrument fixture is SYNTHETIC (see fixtures/make_fixtures.py), written in the vendor's
export layout, so the expected physics is known exactly.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
from mintfig import ExplainError

from mintmatter.io import (
    Echem,
    Image,
    Impedance,
    Pattern,
    Spectrum,
    detect_kind,
    read,
)

FIX = Path(__file__).resolve().parent / "fixtures"
CU_KA1 = 1.540562
A_NACL = 5.6402


def _write(tmp_path: Path, name: str, text: str) -> Path:
    p = tmp_path / name
    p.write_text(text, encoding="latin-1")
    return p


# --------------------------------------------------------------------------- #
# Powder patterns
# --------------------------------------------------------------------------- #


def test_xy_with_header_and_wavelength() -> None:
    p = read(FIX / "NaCl_CuKa.xy")
    assert isinstance(p, Pattern)
    assert p.x_kind == "two_theta" and p.source["x_kind_from"] == "header"
    assert p.wavelength == pytest.approx(CU_KA1)
    # Strongest NaCl reflection is (200): Bragg's law with d = a/2.
    expected = 2 * np.degrees(np.arcsin(CU_KA1 / A_NACL))
    assert p.x[np.argmax(p.y)] == pytest.approx(expected, abs=0.03)


def test_xye_three_columns_no_header() -> None:
    p = read(FIX / "NaCl_CuKa.xye")
    assert p.sigma is not None and np.allclose(p.sigma, np.sqrt(np.maximum(p.y, 1)), rtol=1e-3)
    assert p.x_kind == "two_theta" and p.source["x_kind_from"] == "default"
    assert p.wavelength is None


def test_csv_q_axis_from_header() -> None:
    p = read(FIX / "NaCl_q.csv")
    assert p.x_kind == "q"
    assert p.x[np.argmax(p.y)] == pytest.approx(2 * np.pi / (A_NACL / 2), abs=0.005)
    assert p.source["columns"] == ["Q (1/A)", "Intensity", "ESD"]


def test_pattern_column_roles_and_locales(tmp_path: Path) -> None:
    riet = _write(tmp_path, "fit.dat", "# Rietveld export\n2theta yobs ycalc ybkg\n"
                  "10.0 100 98 20\n10.02 104 101 20\n10.04 99 100 20\n")
    p = read(riet, kind="pattern")
    assert np.allclose(p.calculated, [98, 101, 100]) and np.allclose(p.background, 20)
    comma = _write(tmp_path, "eu.txt", "2Theta;Counts\n10,00;100,5\n10,02;101,5\n")
    p = read(comma)
    assert np.allclose(p.x, [10.0, 10.02]) and np.allclose(p.y, [100.5, 101.5])
    d = _write(tmp_path, "d.csv", "d-spacing (A),I\n3.2,10\n2.8,50\n")
    assert read(d).x_kind == "d"
    qnm = _write(tmp_path, "q.csv", "Q (nm-1),I\n10,1\n20,2\n")
    assert np.allclose(read(qnm).x, [1.0, 2.0])  # nm^-1 -> Å^-1
    tof = _write(tmp_path, "tof.xy", "1000 5\n2000 6\n")
    assert read(tof, x_kind="d").x_kind == "d"
    mo = _write(tmp_path, "mo.xy", "# Mo K-alpha tube\n5 1\n6 2\n")
    assert read(mo).wavelength == pytest.approx(0.7093)


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("", "no numeric data rows"),
        ("# only comments\n", "no numeric data rows"),
        ("10\n11\n", "only one column"),
        ("10 1\n11 2 3\n", "line 2: 3 columns"),
        ("10 1\nbad row\n", "line 2: 'bad row' is not a row of numbers"),
        ("500 1\n900 2\n", "outside 0-180"),
    ],
)
def test_malformed_pattern(tmp_path: Path, text: str, match: str) -> None:
    with pytest.raises(ExplainError, match=match):
        read(_write(tmp_path, "bad.xy", text))


def test_pattern_rejects_unknown_x_kind(tmp_path: Path) -> None:
    with pytest.raises(ExplainError, match="x_kind"):
        read(_write(tmp_path, "a.xy", "1 2\n3 4\n"), x_kind="energy")


# --------------------------------------------------------------------------- #
# JCAMP-DX
# --------------------------------------------------------------------------- #


def test_jcamp_affn() -> None:
    s = read(FIX / "polystyrene_affn.jdx")
    assert isinstance(s, Spectrum)
    assert (s.x_kind, s.x_unit, s.y_unit) == ("wavenumber", "cm^-1", "transmittance")
    assert len(s) == 1701 and s.x[0] == 4000 and s.x[-1] == 600
    assert s.x[np.argmin(s.y)] == pytest.approx(698, abs=2)  # deepest polystyrene band
    assert s.source["data_form"] == "xydata"


def test_jcamp_difdup_matches_affn() -> None:
    a = read(FIX / "polystyrene_affn.jdx")
    b = read(FIX / "polystyrene_difdup.jdx")
    assert np.allclose(a.x, b.x) and np.allclose(a.y, b.y)


def test_jcamp_peak_table() -> None:
    s = read(FIX / "polystyrene_peaks.jdx")
    assert s.source["data_form"] == "peak_table" and s.y_unit == "absorbance"
    assert list(s.x[:3]) == [3026, 2924, 1601]


JDX = ("##TITLE=t\n##JCAMP-DX=4.24\n##XUNITS=1/CM\n##YUNITS=ABSORBANCE\n##FIRSTX=10\n"
       "##LASTX=15\n##NPOINTS=6\n##XYDATA=(X++(Y..Y))\n")


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("hello\n", "no ##TITLE"),
        ("##TITLE=t\n##END=\n", "no ##XYDATA"),
        ("##TITLE=t\n##NTUPLES=NMR\n##END=\n", "NTUPLES"),
        (JDX + "10 1 2 3\n13 4 5\n##END=\n", "NPOINTS=6 but the table holds 5"),
        (JDX + "10A0J0\n12C0J\n##END=\n", "line 10: DIF Y-check failed"),
        (JDX + "10 1 2 3 ~ 4\n##END=\n", "unexpected character"),
        (JDX.replace("(X++(Y..Y))", "(XY..XY)") + "10 1\n##END=\n", "is not supported"),
        (JDX + "##END=\n", "has no data lines"),
    ],
)
def test_malformed_jcamp(tmp_path: Path, text: str, match: str) -> None:
    with pytest.raises(ExplainError, match=match):
        read(_write(tmp_path, "bad.jdx", text))


# --------------------------------------------------------------------------- #
# Electrochemistry
# --------------------------------------------------------------------------- #


def test_biologic_cv_decimal_comma() -> None:
    e = read(FIX / "cv_biologic.mpt")
    assert isinstance(e, Echem)
    assert e.mode == "cv" and e.reference == "Ag/AgCl (3 M KCl)"
    assert e.potential.min() == pytest.approx(-0.2) and e.potential.max() == pytest.approx(0.6)
    assert e.potential[np.argmax(e.current)] == pytest.approx(0.23, abs=0.01)  # anodic peak
    assert e.potential[np.argmin(e.current)] == pytest.approx(0.17, abs=0.01)  # cathodic
    assert set(e.cycle) == {1, 2}
    assert np.all(np.isfinite(e.capacity))


def test_biologic_gcpl() -> None:
    e = read(FIX / "gcpl_biologic.mpt")
    assert e.mode == "gcd" and e.reference is None
    assert set(np.unique(e.current)) == {-1.0, 1.0}
    assert e.capacity.max() == pytest.approx(0.98)
    assert set(e.cycle) == {0, 1}
    assert 3.0 <= e.potential.min() and e.potential.max() <= 4.2


RS, RCT, CDL = 10.0, 50.0, 20e-6


def _check_randles(z: Impedance) -> None:
    assert np.all(z.z_imag <= 0)  # capacitive arc: Im(Z) negative
    assert z.z_real[np.argmax(z.frequency)] == pytest.approx(RS, abs=0.1)
    assert z.z_real[np.argmin(z.frequency)] == pytest.approx(RS + RCT, abs=0.5)
    f_apex = z.frequency[np.argmin(z.z_imag)]
    assert f_apex == pytest.approx(1 / (2 * np.pi * RCT * CDL), rel=0.25)


def test_biologic_peis_is_impedance() -> None:
    z = read(FIX / "peis_biologic.mpt")
    assert isinstance(z, Impedance) and len(z) == 50
    _check_randles(z)


def test_gamry_matches_biologic() -> None:
    g = read(FIX / "cv_gamry.DTA")
    b = read(FIX / "cv_biologic.mpt")
    assert g.mode == "cv" and g.reference is None
    assert np.allclose(g.current, b.current, rtol=1e-5, atol=1e-9)  # A -> mA
    assert np.allclose(g.potential, b.potential, atol=1e-6)
    assert set(g.cycle) == {0, 1}
    zg, zb = read(FIX / "eis_gamry.DTA"), read(FIX / "peis_biologic.mpt")
    _check_randles(zg)
    assert np.allclose(zg.z_imag, zb.z_imag, rtol=1e-5)


MPT = "EC-Lab ASCII FILE\nNb header lines : 4\n\ntime/s\tEwe/V\tI/mA\n1\t0.1\t0.2\n2\t0.2\t0.3\n"


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("", "empty file"),
        ("EC-Lab ASCII FILE\nheader?\n", "line 2: expected 'Nb header lines"),
        ("EC-Lab ASCII FILE\nNb header lines : 40\n", "does not fit"),
        (MPT + "3\t0.3\n", "line 7: 2 values"),
        (MPT + "3\tabc\t0.3\n", "line 7: non-numeric"),
        (MPT.replace("Ewe/V", "Foo/V"), "no potential column"),
        (MPT.split("1\t0.1")[0], "header but no data rows"),
    ],
)
def test_malformed_mpt(tmp_path: Path, text: str, match: str) -> None:
    with pytest.raises(ExplainError, match=match):
        read(_write(tmp_path, "bad.mpt", text))


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("NOT GAMRY\n", "starts with 'EXPLAIN'"),
        ("EXPLAIN\nTAG\tCV\n", "no CURVE or ZCURVE"),
        ("EXPLAIN\nTAG\tEISPOT\nZCURVE\tTABLE\n\tPt\tFreq\tZreal\n\t#\tHz\tohm\n\t0\t1\t2\n",
         "lacks Freq, Zreal or Zimag"),
        ("EXPLAIN\nTAG\tCV\nCURVE1\tTABLE\n\tPt\tT\tVf\tIm\n\t#\ts\tV\tA\n\t0\t0\tx\t1\n",
         "line 6: non-numeric"),
    ],
)
def test_malformed_dta(tmp_path: Path, text: str, match: str) -> None:
    with pytest.raises(ExplainError, match=match):
        read(_write(tmp_path, "bad.DTA", text))


# --------------------------------------------------------------------------- #
# TIFF
# --------------------------------------------------------------------------- #


def test_tiff_imagej_calibration_and_fringe_spacing() -> None:
    im = read(FIX / "fringes_imagej.tif")
    assert isinstance(im, Image)
    assert im.nm_per_px == pytest.approx(0.05) and im.meta["calibration"] == "imagej"
    assert im.data.shape == (64, 48) and im.data.dtype == np.uint16
    spec = np.abs(np.fft.rfft(im.data[0].astype(float) - im.data[0].mean()))
    period_nm = im.data.shape[1] / np.argmax(spec) * im.nm_per_px
    assert period_nm == pytest.approx(0.282, abs=0.03)  # synthetic NaCl (200) fringes


def test_tiff_resolution_tags_in_cm() -> None:
    im = read(FIX / "fringes_cm.tif")
    assert im.nm_per_px == pytest.approx(2.5) and im.meta["calibration"] == "resolution_tags"


def test_tiff_print_dpi_is_not_a_calibration() -> None:
    im = read(FIX / "photo_72dpi.tif")
    assert im.nm_per_px is None and im.meta["dpi"] == pytest.approx(72)


def test_malformed_tiff(tmp_path: Path) -> None:
    with pytest.raises(ExplainError, match="cannot open as an image"):
        read(_write(tmp_path, "fake.tif", "not a tiff"))
    with pytest.raises(ExplainError, match="frame 3 out of range"):
        read(FIX / "photo_72dpi.tif", frame=3)


# --------------------------------------------------------------------------- #
# read(): dispatch and errors
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("name", "kind"),
    [("NaCl.cif", "cif"), ("POSCAR_SrTiO3", "poscar"), ("NaCl_cart.vasp", "poscar"),
     ("NaCl.extxyz", "xyz"), ("NaCl_CuKa.xye", "pattern"), ("polystyrene_affn.jdx", "jcamp"),
     ("cv_biologic.mpt", "mpt"), ("cv_gamry.DTA", "dta"), ("fringes_cm.tif", "tiff")],
)
def test_detect_kind_by_extension(name: str, kind: str) -> None:
    assert detect_kind(FIX / name) == kind


@pytest.mark.parametrize(
    ("name", "kind"),
    [("NaCl.cif", "cif"), ("polystyrene_affn.jdx", "jcamp"), ("cv_biologic.mpt", "mpt"),
     ("cv_gamry.DTA", "dta"), ("fringes_cm.tif", "tiff"), ("benzene.xyz", "xyz"),
     ("POSCAR_SrTiO3", "poscar")],
)
def test_detect_kind_by_content(tmp_path: Path, name: str, kind: str) -> None:
    copy = tmp_path / "export.dat"
    shutil.copy(FIX / name, copy)
    assert detect_kind(copy) == kind


def test_read_errors(tmp_path: Path) -> None:
    with pytest.raises(ExplainError, match="no such file") as err:
        read(tmp_path / "missing.cif")
    assert err.value.rule == "matter_file_missing"
    with pytest.raises(ExplainError, match="Unknown kind"):
        read(FIX / "NaCl.cif", kind="pdb")
    with pytest.raises(ExplainError, match="do not apply to the cif reader") as err:
        read(FIX / "NaCl.cif", frame=1)
    assert "block" in err.value.fix_hint
    with pytest.raises(ExplainError, match="takes no options"):
        read(FIX / "cv_biologic.mpt", block=1)
