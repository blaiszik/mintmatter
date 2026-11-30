"""matter.micrograph: calibration required, scale bar and FFT d-spacing computed, datasets and
files accepted (C11), large images through the $array codec."""

from __future__ import annotations

import json
from pathlib import Path

import mintfig as mint
import numpy as np
import pytest

import mintmatter as mm

FIX = Path(__file__).resolve().parent / "fixtures"


def _facts(panel) -> dict:
    return {(f.quantity, f.provenance): f for f in panel.matter_facts}


def _lattice(n: int, px: float, d_nm: float, rng_seed: int = 1) -> np.ndarray:
    yy, xx = np.mgrid[0:n, 0:n]
    k = 2 * np.pi * px / d_nm
    img = np.cos(k * xx) * np.cos(k * yy) + np.random.default_rng(rng_seed).normal(0, 0.2, (n, n))
    return np.round((img - img.min()) / np.ptp(img) * 255).astype(np.uint8)


def test_fft_d_spacing_caliper_and_scale_bar() -> None:
    panel = mm.micrograph(**mm.micrograph.example())
    facts = _facts(panel)
    assert facts[("d_spacing", "computed")].value == pytest.approx(0.629, rel=0.01)
    assert facts[("caliper_length", "computed")].value == pytest.approx(3 * 0.629, rel=0.01)
    assert not [i for i in panel.issues if i["rule"] == "matter_fact_mismatch"]
    assert facts[("scale_bar", "computed")].sentence() == "Scale bar: 1 nm = 31.2 px"
    assert panel.matter_data["has_scalebar"] and panel.matter_data["fov_nm"] == pytest.approx((4.096, 4.096))


def test_typed_d_spacing_is_checked_against_the_fft() -> None:
    kw = mm.micrograph.example()
    (p0, p1, _) = kw["d_spacing"]
    off = mm.micrograph(**{**kw, "d_spacing": (p0, p1, "3×d_100 = 2.40 nm")})
    rules = [i for i in off.issues if i["rule"] == "matter_fact_mismatch"]
    assert len(rules) == 2  # the caliper length and the FFT d-spacing both disagree
    assert ("d_spacing", "supplied") in _facts(off)


def test_uncalibrated_image_fails_with_a_fix_hint() -> None:
    with pytest.raises(mint.ExplainError) as info:
        mm.micrograph(_lattice(64, 0.05, 0.4))
    assert info.value.rule == "matter_uncalibrated" and "nm_per_px" in info.value.fix_hint
    with pytest.raises(mint.ExplainError) as info:
        mm.micrograph(FIX / "photo_72dpi.tif")
    assert info.value.rule == "matter_uncalibrated"


def test_tiff_path_and_dataset_carry_their_calibration() -> None:
    panel = mm.micrograph(FIX / "fringes_imagej.tif", scalebar_nm=None, fft_inset=True)
    assert panel.matter_data["nm_per_px"] == pytest.approx(0.05)
    assert _facts(panel)[("d_spacing", "computed")].value == pytest.approx(0.282, rel=0.05)
    assert isinstance(panel.spec["image"], list)  # the spec holds the pixels, not the path
    image = mm.read(FIX / "fringes_imagej.tif")
    again = mm.micrograph(image, scalebar_nm=None, fft_inset=True)
    assert again.to_spec() == panel.to_spec()


def test_large_image_round_trips_through_the_array_codec() -> None:
    img = _lattice(512, 0.02, 0.35)
    panel = mm.micrograph(img, nm_per_px=0.02, scalebar_nm=2.0, fft_inset=True)
    spec = json.loads(json.dumps(mint.explain("The fringes repeat every 0.35 nm", panel).to_spec()))
    assert "$array" in json.dumps(spec)
    assert len(json.dumps(spec)) < 600_000
    again = mint.load(spec)
    assert again.panels["a"].to_spec() == panel.to_spec()
    assert np.array_equal(again.panels["a"].matter_data["image"], img.astype(float))


def test_scale_bar_unit_is_converted_not_relabelled() -> None:
    img = _lattice(128, 20.0, 400.0)  # SEM-like: 20 nm px, 2.56 µm field
    exp = mint.explain("Grains are about 0.4 µm", mm.micrograph(img, nm_per_px=20.0, scalebar_nm=500.0, scalebar_unit="µm"),
                       target="nature", width="single")  # fmt: skip
    texts = [t.get_text() for t in exp.axes["a"].texts]
    assert "0.5 µm" in texts and exp.ship, exp.issues


@pytest.mark.parametrize(
    "over",
    [{"cmap": "jet"}, {"cmap": "rainbow"}, {"scalebar_nm": 50.0}, {"scalebar_unit": "furlong"},
     {"d_spacing": ((0, 0), (500, 0), "d = 1 nm")}, {"zoom_box": (120, 120, 40, 40)}, {"nm_per_px": -1.0}],
)  # fmt: skip
def test_micrograph_bad_input(over: dict) -> None:
    with pytest.raises(mint.ExplainError) as info:
        mm.micrograph(**{**mm.micrograph.example(), **over})
    assert info.value.fix_hint
    if "cmap" in over:
        assert info.value.rule == "matter_banned_colormap"


def test_micrograph_ships_narrow_and_dark() -> None:
    for target, width, style in (("science", "single", "mintfig"), ("nature", "single", "obsidian")):
        exp = mint.explain("HRTEM resolves the fringes", mm.micrograph(**mm.micrograph.example()),
                           target=target, width=width, style=style)  # fmt: skip
        assert exp.ship, exp.issues
        assert not [a for a in vars(exp.axes["a"]) if a.startswith("_mintchem")]


def test_micrograph_records_fft_and_planes_and_flags_the_drawn_bar() -> None:
    panel = mm.micrograph(**mm.micrograph.example(), phase="CsPbI3", hkl=(1, 0, 0))
    d = panel.matter_data
    assert d["fft_inset"] is True and d["fft_label"] == "FFT [001]" and (d["phase"], d["hkl"]) == ("CsPbI3", "(100)")
    assert any(f.quantity == "d_spacing" and f.item.startswith("CsPbI3 (100)") for f in panel.matter_facts)
    exp = mint.explain("Fringes", panel, target="nature", width="single")
    assert exp.axes["a"]._mintfig_has_scalebar is True and d["has_scalebar"] is True


def test_images_are_stored_at_their_natural_width_and_floats_never_down_cast() -> None:
    from mintmatter.microscopy import _compact, _lut_index

    levels = np.tile(np.arange(160, dtype=float), (160, 1))  # integer grey levels held as float64
    img = mm.micrograph(mm.Image(data=levels, nm_per_px=0.05), scalebar_nm=1.0)
    assert img.spec["image"]["$array"]["dtype"] == "|u1"  # 25,600 whole numbers 0-159: one byte each, exact
    assert img.matter_data["image"].dtype == np.float32
    counts = mm.micrograph((levels * 300).tolist(), nm_per_px=0.05, scalebar_nm=1.0)
    assert counts.spec["image"]["$array"]["dtype"] == "<u2"  # nested lists of counts: uint16
    smooth = levels / 7.0
    assert mm.micrograph(smooth, nm_per_px=0.05, scalebar_nm=1.0).spec["image"]["$array"]["dtype"] == "<f8"
    for panel in (img, counts):
        again = mint.load(mint.explain("t", panel).to_spec()).panels["a"]
        assert again.spec == panel.spec
    for arr in (levels / 7.0, np.random.default_rng(0).normal(0.5, 0.1, (160, 160))):
        assert np.array_equal(_lut_index(_compact(arr)), _lut_index(arr))  # never a different drawing


def test_micrograph_states_its_contrast_scaling() -> None:
    ex = mm.micrograph.example()
    auto = mm.micrograph(**ex)
    assert "grey levels linear from the image minimum" in auto.measure_note
    given = mm.micrograph(**ex, contrast_limits=(60, 200))
    assert "linear from 60 to 200 (limits given)" in given.measure_note
    d = mm.data(given)
    assert d["contrast_limits"] == (60.0, 200.0) and d["fraction_low"] > 0.1
