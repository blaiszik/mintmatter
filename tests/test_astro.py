"""Tests for the Astronomy & Astrophysics expansion: FITS I/O, 5 panels, and 5 audit rules."""

from __future__ import annotations

import ast
import json
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
import mintfig as mint
import numpy as np
import pytest
from mintfig.specs import JOURNALS

import mintmatter as mm
import mintmatter.astro as astro
import mintmatter.rules.astro as astro_rules  # noqa: F401 - registers astro audit rules
from mintmatter.io.fits import AstroImage, read_fits, write_fits_image

ASTRO_KINDS = (
    "matter.light_curve",
    "matter.astro_spectrum",
    "matter.hr_diagram",
    "matter.cutout",
    "matter.sky_map",
)
TAKEAWAY = "The panel shows the astronomical measurement"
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


# --------------------------------------------------------------------------- #
# 1. FITS I/O tests
# --------------------------------------------------------------------------- #


def test_fits_round_trip_float32_and_wcs_cd_matrix(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    img = rng.normal(10.0, 2.5, size=(32, 40)).astype(np.float32)
    # 0.25 arcsec/px rotated by 30 deg
    scale_deg = 0.25 / 3600.0
    th = math.radians(30.0)
    hdr = {
        "OBJECT": "NGC 1300",
        "BUNIT": "mJy/beam",
        "CTYPE1": "RA---TAN",
        "CTYPE2": "DEC--TAN",
        "CRVAL1": 49.921,
        "CRVAL2": -19.411,
        "CRPIX1": 20.5,
        "CRPIX2": 16.5,
        "CD1_1": -scale_deg * math.cos(th),
        "CD1_2": scale_deg * math.sin(th),
        "CD2_1": scale_deg * math.sin(th),
        "CD2_2": scale_deg * math.cos(th),
        "BMAJ": 1.2 / 3600.0,
        "BMIN": 0.8 / 3600.0,
        "BPA": 42.5,
    }
    fpath = write_fits_image(tmp_path / "galaxy.fits", img, header=hdr)
    assert fpath.stat().st_size % 2880 == 0

    out = read_fits(fpath)
    assert isinstance(out, AstroImage)
    assert out.shape == (32, 40)
    assert np.allclose(out.data, img, rtol=1e-6, atol=1e-6)
    assert not out.data.flags.writeable
    assert out.object_name == "NGC 1300"
    assert out.unit == "mJy/beam"
    assert out.pixel_scale_arcsec == pytest.approx(0.25, rel=1e-5)
    assert out.beam_arcsec is not None
    assert out.beam_arcsec[0] == pytest.approx(1.2, rel=1e-5)
    assert out.beam_arcsec[1] == pytest.approx(0.8, rel=1e-5)
    assert out.beam_arcsec[2] == pytest.approx(42.5, rel=1e-5)
    assert out.wcs["CTYPE1"] == "RA---TAN"
    assert out.wcs["CRVAL1"] == pytest.approx(49.921)


def test_fits_round_trip_int16_bscale_bzero_and_cdelt(tmp_path: Path) -> None:
    arr = np.linspace(1000.0, 4200.0, 24 * 20).reshape(24, 20)
    fpath = write_fits_image(
        tmp_path / "scaled.fits",
        arr,
        bitpix=16,
        bscale=0.5,
        bzero=2000.0,
        header={"CDELT1": -0.5 / 3600.0, "CDELT2": 0.5 / 3600.0, "BUNIT": "ADU"},
    )
    out = read_fits(fpath)
    assert np.allclose(out.data, arr, atol=0.5)
    assert out.pixel_scale_arcsec == pytest.approx(0.5, rel=1e-5)
    assert out.unit == "ADU"


@pytest.mark.parametrize("dtype,bitpix", [(np.uint8, 8), (np.int32, 32), (np.float64, -64)])
def test_fits_other_bitpix_modes(tmp_path: Path, dtype, bitpix: int) -> None:
    arr = np.arange(120, dtype=dtype).reshape(10, 12)
    fpath = write_fits_image(tmp_path / f"bp_{bitpix}.fits", arr)
    out = read_fits(fpath)
    assert out.source["bitpix"] == bitpix
    assert np.array_equal(out.data, arr)


def test_fits_malformed_files_raise_explain_error(tmp_path: Path) -> None:
    # Missing file
    with pytest.raises(mint.ExplainError) as info:
        read_fits(tmp_path / "does_not_exist.fits")
    assert info.value.fix_hint.strip()

    # Non-FITS file
    bad = tmp_path / "not_fits.fits"
    bad.write_bytes(b"NOT A FITS FILE AT ALL" * 200)
    with pytest.raises(mint.ExplainError) as info:
        read_fits(bad)
    assert info.value.fix_hint.strip()

    # Truncated header (missing END card)
    trunc_hdr = tmp_path / "trunc_hdr.fits"
    trunc_hdr.write_bytes((b"SIMPLE  =                    T" + b" " * 50).ljust(2880))
    with pytest.raises(mint.ExplainError) as info:
        read_fits(trunc_hdr)
    assert info.value.fix_hint.strip()

    # Truncated data payload
    good = write_fits_image(tmp_path / "good.fits", np.zeros((32, 32), dtype=np.float32))
    raw = good.read_bytes()
    trunc_data = tmp_path / "trunc_data.fits"
    trunc_data.write_bytes(raw[:2880])
    with pytest.raises(mint.ExplainError) as info:
        read_fits(trunc_data)
    assert info.value.fix_hint.strip()


def test_cutout_accepts_fits_path_and_astro_image(tmp_path: Path) -> None:
    yy, xx = np.mgrid[0:32, 0:32]
    img = 1.0 + 120.0 * np.exp(-((xx - 16.0) ** 2 + (yy - 16.0) ** 2) / 9.0)
    fpath = write_fits_image(
        tmp_path / "m51.fits",
        img.astype(np.float32),
        header={
            "OBJECT": "M51 core",
            "BUNIT": "MJy sr^-1",
            "CDELT1": -0.4 / 3600.0,
            "CDELT2": 0.4 / 3600.0,
            "BMAJ": 1.2 / 3600.0,
            "BMIN": 1.0 / 3600.0,
            "BPA": 20.0,
        },
    )
    # Path positional
    p_path = astro.cutout(fpath)
    exp_path = mint.explain(TAKEAWAY, p_path, target="aas", width="single")
    assert exp_path.ship, exp_path.issues
    assert p_path.matter_data["pixel_scale_arcsec"] == pytest.approx(0.4, rel=1e-5)
    assert p_path.matter_data["unit"] == "MJy sr^-1"

    # AstroImage positional + JSON round-trip
    astro_img = read_fits(fpath)
    p_obj = astro.cutout(astro_img)
    exp_obj = mint.explain(TAKEAWAY, p_obj)
    spec = json.loads(json.dumps(exp_obj.to_spec()))
    reloaded = mint.load(spec)
    assert reloaded.panels["a"].kind == "matter.cutout"
    assert reloaded.panels["a"].matter_data["pixel_scale_arcsec"] == pytest.approx(0.4, rel=1e-5)
    assert not any(i.get("rule") == "matter_spec_not_serialisable" for i in p_obj.issues)


# --------------------------------------------------------------------------- #
# 2. C3 acceptance: JSON round-trip, ship across journals & dark theme, markup
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("kind", ASTRO_KINDS)
def test_astro_spec_round_trip(kind: str) -> None:
    panel = _build(kind)
    exp = mint.explain(TAKEAWAY, panel)
    spec = json.loads(json.dumps(exp.to_spec()))
    again = mint.load(spec)
    assert again.panels["a"].kind == kind
    assert again.panels["a"].to_spec() == panel.to_spec()


_JOURNAL_MATRIX = [
    ("nature", "single", None),
    ("aas", "single", None),
    ("aas", "double", None),
    ("mnras", "single", None),
    ("aas", "single", "obsidian"),
]


@pytest.mark.parametrize(("journal", "width", "style"), _JOURNAL_MATRIX)
@pytest.mark.parametrize("kind", ASTRO_KINDS)
def test_astro_kinds_ship_across_journals_and_dark_theme(kind: str, journal: str, width: str, style: str | None) -> None:
    kwargs = {"target": journal, "width": width}
    if style is not None:
        kwargs["style"] = style
    exp = mint.explain(TAKEAWAY, _build(kind), **kwargs)
    assert abs(exp.width_mm - JOURNALS[journal].widths_mm[width]) < 0.2
    assert exp.ship, exp.issues
    assert not (_rules(exp) & LAYOUT_RULES), exp.issues

    # Also verify mintmatter domain audit passes with zero blocking errors
    audit = mm.check_matter(exp)
    assert audit["ship"], audit["issues"]

    # No raw markup on drawn text or text surfaces
    if journal == "aas" and width == "single" and style is None:
        for text in _drawn_texts(exp.fig):
            shown = _shown(text)
            assert not re.search(r"[A-Za-z0-9)][_^]", shown), f"raw markup drawn: {text!r}"
        surfaces = [exp.alt_text, exp.to_text(), *exp.panels["a"].facts, str(exp.summary()["deliver"]["caption"])]
        surfaces += [f.sentence() for f in mm.facts(exp)["a"]]
        for text in surfaces:
            assert "$" not in text and not re.search(r"[A-Za-z0-9)][_^]", text), text


# --------------------------------------------------------------------------- #
# 3. Computed Fact verification against analytical fixtures
# --------------------------------------------------------------------------- #


def test_light_curve_facts_and_mag_inversion() -> None:
    # Exact 2% transit dip on baseline 1.0
    t = np.linspace(0.0, 4.0, 81)
    f = np.ones_like(t)
    f[40] = 0.98
    p = astro.light_curve(t, f, period=2.0, t0=2.0, time_unit="BJD")
    facts = {fct.quantity: fct for fct in p.matter_facts}
    assert facts["n_obs"].value == 81
    assert facts["amplitude"].value == pytest.approx(0.02, abs=1e-4)
    assert facts["transit_depth"].value == pytest.approx(2.0, abs=1e-3)
    assert facts["period"].value == pytest.approx(2.0, abs=1e-5)

    # Magnitude mode must invert y-axis
    mags = np.array([12.4, 12.1, 11.8, 12.2, 12.6, 12.9])
    pm = astro.light_curve(np.arange(6, dtype=float), mags, is_mag=True)
    exp = mint.explain(TAKEAWAY, pm, target="aas", width="single")
    assert exp.ship, exp.issues
    y0, y1 = exp.fig.axes[0].get_ylim()
    assert y0 > y1, "is_mag=True must invert y axis (brighter up)"
    audit = mm.check_matter(exp)
    assert audit["ship"], audit["issues"]


def test_astro_spectrum_facts_and_analytical_ew() -> None:
    # Gaussian emission line A=4.0, sigma=10.0 Å over constant continuum C=2.0
    # Analytical EW = int (1 - (C + G)/C) dlam = - (A / C) * sigma * sqrt(2*pi)
    lam = np.linspace(6400.0, 6720.0, 641)
    c = np.full_like(lam, 2.0)
    lam0, amp, sig = 6562.8, 4.0, 10.0
    flux = c + amp * np.exp(-0.5 * ((lam - lam0) / sig) ** 2)
    expected_ew = -(amp / c[0]) * sig * math.sqrt(2.0 * math.pi)

    p = astro.astro_spectrum(lam, flux, redshift=0.0, frame="rest", lines=[(lam0, "Hα")], continuum=c)
    facts = {fct.quantity: fct for fct in p.matter_facts}
    assert facts["redshift"].value == 0.0
    assert facts["peak_wavelength"].value == pytest.approx(lam0, abs=0.5)
    assert facts["line_ew"].value == pytest.approx(expected_ew, rel=0.03)


def test_hr_diagram_facts_and_teff_axis_direction() -> None:
    colors = np.array([0.4, 0.8, 1.2, 1.6, 2.0])
    mags = np.array([1.5, 3.2, 5.0, 6.8, 8.5])
    p = astro.hr_diagram(colors, mags, mode="cmd")
    facts = {fct.quantity: fct for fct in p.matter_facts}
    assert facts["n_stars"].value == 5
    assert facts["brightest_mag"].value == pytest.approx(1.5)
    assert facts["median_color"].value == pytest.approx(1.2)

    # teff=True must invert x axis (hotter left) AND keep magnitude inverted
    teffs = np.array([9500.0, 7200.0, 5800.0, 4400.0, 3500.0])
    pt = astro.hr_diagram(teffs, mags, mode="cmd", teff=True)
    exp = mint.explain(TAKEAWAY, pt, target="aas", width="single")
    assert exp.ship, exp.issues
    x0, x1 = exp.fig.axes[0].get_xlim()
    y0, y1 = exp.fig.axes[0].get_ylim()
    assert x0 > x1, "teff=True must invert x axis (hotter left)"
    assert y0 > y1, "CMD magnitude y axis must be inverted (brighter up)"


def test_cutout_facts_and_stretches() -> None:
    rng = np.random.default_rng(123)
    img = rng.normal(0.0, 1.0, (40, 50))
    img[20, 25] = 100.0
    for st in ("asinh", "log", "sqrt", "linear"):
        p = astro.cutout(img, stretch=st, pixel_scale_arcsec=0.2)
        facts = {fct.quantity: fct for fct in p.matter_facts}
        assert facts["fov_arcsec"].value == pytest.approx(10.0, abs=0.05)
        assert facts["peak_snr"].value == pytest.approx(100.0, rel=0.25)
        assert facts["dynamic_range"].value > 60.0


def test_sky_map_facts_projections_and_ra_left() -> None:
    ra = np.linspace(15.0, 345.0, 60)
    dec = np.linspace(-60.0, 60.0, 60)
    for proj, dens, frame in [
        ("mollweide", False, "equatorial"),
        ("aitoff", False, "equatorial"),
        ("mollweide", True, "equatorial"),
        ("aitoff", False, "galactic"),
    ]:
        p = astro.sky_map(ra, dec, projection=proj, density=dens, frame=frame)
        facts = {fct.quantity: fct for fct in p.matter_facts}
        assert facts["n_sources"].value == 60
        assert 0.0 < facts["sky_fraction"].value <= 100.0
        exp = mint.explain(TAKEAWAY, p, target="aas", width="single")
        assert exp.ship, exp.issues
        audit = mm.check_matter(exp)
        assert audit["ship"], audit["issues"]

    # Explicit RA East-left geometry check: RA=270° must sit LEFT of RA=90°
    x, _ = astro._project_sky(np.array([270.0, 180.0, 90.0]), np.array([0.0, 0.0, 0.0]), projection="mollweide", lon_center_deg=180.0)
    assert x[0] < x[1] < x[2], "RA must increase right-to-left (East left)"


# --------------------------------------------------------------------------- #
# 4. Bad inputs raise ExplainError
# --------------------------------------------------------------------------- #


def _bad_inputs(kind: str) -> list[tuple[str, dict]]:
    builder = mm.matter_kinds()[kind]
    good = builder.example()
    cases: list[tuple[str, dict]] = [("unknown argument", {**good, "not_an_argument": 1})]
    lengths = {}
    for name in builder.positional:
        value = good.get(name)
        cases.append((f"missing {name}", {k: v for k, v in good.items() if k != name}))
        cases.append((f"{name} wrong type", {**good, name: "not data"}))
        if isinstance(value, list) and value and all(isinstance(v, (int, float)) for v in value):
            lengths[name] = len(value)
            cases.append((f"{name} empty", {**good, name: []}))
            cases.append((f"{name} all NaN", {**good, name: [math.nan] * len(value)}))
    same = [n for n, ln in lengths.items() if list(lengths.values()).count(ln) > 1]
    if same:
        cases.append((f"{same[0]} mismatched", {**good, same[0]: good[same[0]][:-1]}))
    return cases


_BAD = [(kind, label, kwargs) for kind in ASTRO_KINDS for label, kwargs in _bad_inputs(kind)]


@pytest.mark.parametrize(("kind", "label", "kwargs"), _BAD, ids=[f"{k}-{lbl}" for k, lbl, _ in _BAD])
def test_astro_bad_inputs_raise_explain_error(kind: str, label: str, kwargs: dict) -> None:
    with pytest.raises(mint.ExplainError) as info:
        mm.matter_kinds()[kind](**kwargs)
    assert info.value.fix_hint.strip()


def test_astro_banned_colormap_and_invalid_options() -> None:
    ex_cut = astro.cutout.example()
    with pytest.raises(mint.ExplainError) as info:
        astro.cutout(**{**ex_cut, "cmap": "jet"})
    assert info.value.fix_hint.strip()

    with pytest.raises(mint.ExplainError) as info:
        astro.cutout(**{**ex_cut, "stretch": "bogus"})
    assert info.value.fix_hint.strip()

    ex_sky = astro.sky_map.example()
    with pytest.raises(mint.ExplainError) as info:
        astro.sky_map(**{**ex_sky, "dec_deg": [95.0] * len(ex_sky["dec_deg"])})
    assert info.value.fix_hint.strip()


# --------------------------------------------------------------------------- #
# 5. Literal-lint check on astro.py (C3 item 5)
# --------------------------------------------------------------------------- #


def test_astro_module_passes_literal_lint() -> None:
    size_keywords = {"fontsize", "labelsize", "linewidth", "lw", "markersize", "ms"}

    def _is_number(node: ast.AST) -> bool:
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            node = node.operand
        return isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool)

    path = Path(astro.__file__).resolve()
    tree = ast.parse(path.read_text("utf-8"))
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            callee = fn.attr if isinstance(fn, ast.Attribute) else fn.id if isinstance(fn, ast.Name) else ""
            for kw in node.keywords:
                if kw.arg is None:
                    continue
                if (kw.arg in size_keywords or (kw.arg == "s" and callee == "scatter")) and _is_number(kw.value):
                    hits.append(f"line {node.lineno}: {callee}({kw.arg}={ast.unparse(kw.value)})")
        elif isinstance(node, ast.Dict):
            for key, val in zip(node.keys, node.values, strict=True):
                if isinstance(key, ast.Constant) and key.value in size_keywords and _is_number(val):
                    hits.append(f"line {node.lineno}: {{{key.value!r}: {ast.unparse(val)}}}")
    assert not hits, f"astro.py passes literal sizes: {hits}"


# --------------------------------------------------------------------------- #
# 6. Seeded audit rule tests (all 5 rules in rules/astro.py)
# --------------------------------------------------------------------------- #


def _issue_ids(audit: dict) -> set[str]:
    return {str(i.get("rule")) for i in audit.get("issues", [])}


def test_rule_astro_mag_axis_upright_data_and_heuristic() -> None:
    # Data tier: flip hr_diagram y axis upright -> blocks ship
    exp = mint.explain(TAKEAWAY, _build("matter.hr_diagram"), target="aas", width="single")
    exp.fig.axes[0].invert_yaxis()  # undo inversion -> ascending magnitude
    audit = mm.check_matter(exp)
    assert "astro_mag_axis_upright" in _issue_ids(audit)
    assert not audit["ship"]

    # Heuristic tier: generic Matplotlib figure with M_G upright -> blocks ship
    fig, ax = plt.subplots()
    ax.scatter([0.5, 1.0, 1.5], [2.0, 4.5, 7.0])
    ax.set_xlabel("BP − RP (mag)")
    ax.set_ylabel("M_G (mag)")
    audit_bad = mm.check_matter(fig)
    assert "astro_mag_axis_upright" in _issue_ids(audit_bad)
    assert not audit_bad["ship"]

    # Invert -> passes astro_mag_axis_upright
    ax.invert_yaxis()
    audit_ok = mm.check_matter(fig)
    assert "astro_mag_axis_upright" not in _issue_ids(audit_ok)
    plt.close(fig)

    # Non-astronomy "Magnetic field (T)" must NOT trigger
    fig_m, ax_m = plt.subplots()
    ax_m.plot([0, 1, 2], [0, 2, 4])
    ax_m.set_xlabel("Time (s)")
    ax_m.set_ylabel("Magnetic field (T)")
    audit_mag = mm.check_matter(fig_m)
    assert "astro_mag_axis_upright" not in _issue_ids(audit_mag)
    plt.close(fig_m)


def test_rule_astro_linear_stretch_clip() -> None:
    ex = astro.cutout.example()
    exp_lin = mint.explain(TAKEAWAY, astro.cutout(**{**ex, "stretch": "linear"}), target="aas", width="single")
    audit_lin = mm.check_matter(exp_lin)
    assert "astro_linear_stretch_clip" in _issue_ids(audit_lin)
    assert audit_lin["ship"]  # warning only, does not block ship

    exp_asinh = mint.explain(TAKEAWAY, astro.cutout(**{**ex, "stretch": "asinh"}), target="aas", width="single")
    audit_asinh = mm.check_matter(exp_asinh)
    assert "astro_linear_stretch_clip" not in _issue_ids(audit_asinh)


def test_rule_astro_missing_redshift_frame() -> None:
    ex = astro.astro_spectrum.example()
    exp_no_frame = mint.explain(
        TAKEAWAY,
        astro.astro_spectrum(**{**ex, "redshift": 0.45, "frame": None}),
        target="aas",
        width="single",
    )
    audit_bad = mm.check_matter(exp_no_frame)
    assert "astro_missing_redshift_frame" in _issue_ids(audit_bad)
    assert audit_bad["ship"]  # warning only

    exp_ok = mint.explain(TAKEAWAY, astro.astro_spectrum(**ex), target="aas", width="single")
    audit_ok = mm.check_matter(exp_ok)
    assert "astro_missing_redshift_frame" not in _issue_ids(audit_ok)

    # Heuristic tier: generic spectrum mentioning z = 0.8 without frame
    fig, ax = plt.subplots()
    ax.plot([4000, 5000, 6000], [1.0, 2.5, 1.2])
    ax.set_xlabel("Wavelength (Å)")
    ax.set_ylabel("Flux (erg s⁻¹ cm⁻² Å⁻¹)")
    ax.set_title("Quasar spectrum (z = 0.8)")
    audit_h = mm.check_matter(fig)
    assert "astro_missing_redshift_frame" in _issue_ids(audit_h)
    plt.close(fig)


def test_rule_astro_missing_angular_scale() -> None:
    ex = astro.cutout.example()
    exp_uncal = mint.explain(
        TAKEAWAY,
        astro.cutout(**{**ex, "pixel_scale_arcsec": None, "beam_arcsec": None}),
        target="aas",
        width="single",
    )
    audit_uncal = mm.check_matter(exp_uncal)
    assert "astro_missing_angular_scale" in _issue_ids(audit_uncal)
    assert audit_uncal["ship"]  # warning only

    exp_cal = mint.explain(TAKEAWAY, astro.cutout(**ex), target="aas", width="single")
    audit_cal = mm.check_matter(exp_cal)
    assert "astro_missing_angular_scale" not in _issue_ids(audit_cal)


def test_rule_astro_ra_direction_data_and_heuristic() -> None:
    # Data tier: default sky_map passes; inverting x axis flips RA left-to-right -> blocks ship
    exp = mint.explain(TAKEAWAY, _build("matter.sky_map"), target="aas", width="single")
    assert "astro_ra_direction" not in _issue_ids(mm.check_matter(exp))
    exp.fig.axes[0].invert_xaxis()
    audit_bad = mm.check_matter(exp)
    assert "astro_ra_direction" in _issue_ids(audit_bad)
    assert not audit_bad["ship"]

    # Heuristic tier: generic Cartesian equatorial plot with RA increasing left-to-right -> blocks ship
    fig, ax = plt.subplots()
    ax.scatter([10.0, 90.0, 180.0, 270.0], [-20.0, 0.0, 15.0, 40.0])
    ax.set_xlabel("Right Ascension (deg)")
    ax.set_ylabel("Declination (deg)")
    audit_h_bad = mm.check_matter(fig)
    assert "astro_ra_direction" in _issue_ids(audit_h_bad)
    assert not audit_h_bad["ship"]

    ax.invert_xaxis()
    audit_h_ok = mm.check_matter(fig)
    assert "astro_ra_direction" not in _issue_ids(audit_h_ok)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 7. Showcase options (transit view, rest axis, isochrone emphasis, smoothed
#    contours, equal-area log density with labels off the data)
# --------------------------------------------------------------------------- #


def _synthetic_transit(seed: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    rng = np.random.default_rng(seed)
    truth = {"period": 1.5, "rp_rs": 0.1, "a_rs": 5.0, "b": 0.3}
    t = np.sort(rng.uniform(0.0, 15.0, 6000))
    dt = ((t - 0.4) / truth["period"] + 0.5) % 1.0 - 0.5
    flux = astro.transit_model(dt * truth["period"], **truth) + rng.normal(0.0, 5e-4, t.size)
    return t, flux, np.full(t.size, 5e-4), truth


def test_transit_model_depth_matches_geometry() -> None:
    # No limb darkening, central transit: depth is exactly (Rp/R*)^2.
    f0 = astro.transit_model(np.array([0.0]), period=2.0, rp_rs=0.1, a_rs=8.0, b=0.0, limb_darkening=(0.0, 0.0))
    assert 1.0 - f0[0] == pytest.approx(0.01, rel=2e-3)
    # Limb darkening deepens a central transit; out of transit the star is unobscured.
    f_ld = astro.transit_model(np.array([0.0, 0.5]), period=2.0, rp_rs=0.1, a_rs=8.0, b=0.0)
    assert 1.0 - f_ld[0] > 0.01 and f_ld[1] == 1.0


def test_light_curve_transit_fit_bins_and_residuals() -> None:
    t, flux, err, truth = _synthetic_transit()
    p = astro.light_curve(t, flux, flux_err=err, period=truth["period"], t0=0.4, time_unit="BJD",
                          window_hours=3.0, bin_minutes=10, fit_transit=True, residuals=True)
    facts = {f.quantity: f for f in p.matter_facts}
    assert facts["rp_rs"].value == pytest.approx(truth["rp_rs"], rel=0.03)
    true_depth = 100.0 * (1.0 - astro.transit_model(np.array([0.0]), **truth)[0])
    assert facts["transit_depth"].value == pytest.approx(true_depth, rel=0.03)
    assert "fitted" in facts["transit_depth"].method and facts["transit_duration"].unit == "h"
    exp = mint.explain(TAKEAWAY, p, target="aas", width="single")
    assert exp.ship, exp.issues
    assert mm.check_matter(exp)["ship"]
    ax = exp.fig.axes[0]
    assert ax.get_xlim() == pytest.approx((-3.0, 3.0))
    assert len(ax.child_axes) == 1  # the residual strip
    with pytest.raises(mint.ExplainError):
        astro.light_curve(t, flux, residuals=True, period=truth["period"])  # nothing to subtract
    with pytest.raises(mint.ExplainError):
        astro.light_curve(t, flux, window_hours=3.0)  # no period to fold on


def test_astro_spectrum_rest_axis_and_quiet_data() -> None:
    ex = {**astro.astro_spectrum.example(), "rest_axis": True}
    exp = mint.explain(TAKEAWAY, astro.astro_spectrum(**ex), target="aas", width="single")
    assert exp.ship, exp.issues
    ax = exp.fig.axes[0]
    top = [c for c in ax.child_axes if c.get_xlabel().startswith("Rest")]
    assert top, "rest_axis=True adds a rest-frame scale on top"
    with pytest.raises(mint.ExplainError):
        astro.astro_spectrum(**{**ex, "frame": "rest"})


def test_hr_diagram_highlight_and_isochrone_labels() -> None:
    ex = astro.hr_diagram.example()
    p = astro.hr_diagram(**{**ex, "highlight": "2 Gyr", "label_marker": False})
    exp = mint.explain(TAKEAWAY, p, target="aas", width="double")
    assert exp.ship, exp.issues
    texts = _drawn_texts(exp.fig)
    assert any("100 Myr" in t for t in texts) and any("2 Gyr" in t for t in texts)
    with pytest.raises(mint.ExplainError):
        astro.hr_diagram(**{**ex, "highlight": "13 Gyr"})


def test_cutout_contours_follow_smoothed_image() -> None:
    ex = astro.cutout.example()
    raw = astro.cutout(**{**ex, "contour_smooth": None})
    smooth = astro.cutout(**ex)
    assert raw.matter_data["contour_smooth_px"] == 0.0
    assert smooth.matter_data["contour_smooth_px"] == pytest.approx(1.0 / 0.25 / 2.355, rel=1e-6)
    arr = np.asarray(ex["image"], dtype=float)
    assert np.std(astro._gauss_smooth(arr, 2.0) - arr) > 0.5  # noise removed
    noise_only = np.random.default_rng(0).normal(0.0, 1.0, (64, 64))
    assert np.std(astro._gauss_smooth(noise_only, 2.0)) < 0.2


def test_sky_map_equal_area_log_density_and_labels_below() -> None:
    rng = np.random.default_rng(5)
    l_deg = rng.uniform(0.0, 360.0, 4000)
    b_deg = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, 4000)))  # isotropic
    p = astro.sky_map(l_deg, b_deg, frame="galactic", density=True, density_bins=24, density_scale="log",
                      meridian_labels="below", colorbar="right", cmap="magma")
    facts = {f.quantity: f for f in p.matter_facts}
    assert facts["median_abs_lat"].value == pytest.approx(30.0, abs=1.5)  # isotropic sky: median |b| = 30°
    exp = mint.explain(TAKEAWAY, p, target="aas", width="double", style="obsidian")
    assert exp.ship, exp.issues
    mesh = next(c for c in exp.fig.axes[0].collections if hasattr(c, "get_array") and c.get_array() is not None)
    counts = np.ma.compressed(mesh.get_array())
    assert counts.std() / counts.mean() < 0.4  # equal-area cells: an isotropic sky is flat, no pole deficit
    ax = exp.fig.axes[0]
    y_floor = -math.sqrt(2.0)
    labels = [t for t in ax.texts if t.get_text().endswith("°") and t.get_position()[1] < y_floor]
    assert len(labels) >= 3, "meridian labels sit under the map"
    for bad in ({"density_scale": "sqrt"}, {"meridian_labels": "top"}, {"colorbar": "left"}, {"density_bins": 2}):
        with pytest.raises(mint.ExplainError):
            astro.sky_map(l_deg, b_deg, density=True, **bad)
