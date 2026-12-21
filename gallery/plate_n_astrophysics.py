"""Plate N, astrophysics: four standard views of astronomical data, and a one-claim sky slide.

Use the domain plate when a paper needs the field's standard figure types side by side,
each panel carrying its own one-sentence finding; the reader takes away what each view
shows, not one shared number. Use the sky slide when a single all-sky density map makes
one claim a room can check at a glance.

Real data (vendored snapshots, see ``gallery/data/astro/MANIFEST.json``):

* (b) ``light_curve``: TESS Sector 2 2-min photometry of WASP-18, folded, binned and fitted
  with a quadratic limb-darkened transit, residuals beneath;
* (d) ``hr_diagram``: Gaia DR3 members of the open cluster M67 with PARSEC isochrones;
* slide ``sky_map``: a random Gaia DR3 subsample in Galactic coordinates.

Synthetic (fixed seeds, labelled as such on the figure): (a) a spiral-galaxy continuum
image written to FITS and read back through :func:`mintmatter.read`, and (c) a z = 0.12
emission-line galaxy spectrum.

    python gallery/plate_n_astrophysics.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mintfig as mint
import mintmatter as mm
import numpy as np

PATTERN = "domain plate with per-panel findings; one-claim sky-density slide"
HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "astro"
OUT = HERE / "output" / "plate_n_astrophysics"
JOURNAL, COLUMNS = "apj", "double"
LAYOUT_APJ = [["a", "b"], ["c", "d"]]
MANIFEST = json.loads((DATA / "MANIFEST.json").read_text(encoding="utf-8"))
RETRIEVED = MANIFEST["retrieved_at"]
M67 = json.loads((DATA / "m67_parameters.json").read_text(encoding="utf-8"))
#: Lines blended at this scale share one tag, as astronomers write them (λλ = both lines).
SPECTRUM_TAGS = {"Hβ": "Hβ", "[O III] 5007": "[O III] λλ4959, 5007", "Hα": "Hα + [N II]"}


def _fact(panel: Any, quantity: str) -> Any:
    return next(f.value for f in panel.matter_facts if f.quantity == quantity)


def _csv(name: str) -> np.ndarray:
    return np.genfromtxt(DATA / name, delimiter=",", names=True)


def _write_synthetic_fits(path: Path) -> Path:
    """Write a calibrated 2-D spiral galaxy + companion FITS image with WCS & beam keywords."""
    img = np.asarray(mm.cutout.example()["image"], dtype=np.float32)  # fixed seed 7
    scale_deg = 0.25 / 3600.0
    header = {
        "OBJECT": "Spiral galaxy continuum cutout", "BUNIT": "mJy beam^-1",
        "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRVAL1": 187.7059, "CRVAL2": 12.3911,
        "CRPIX1": 48.5, "CRPIX2": 48.5, "CDELT1": -scale_deg, "CDELT2": scale_deg,
        "BMAJ": 1.4 / 3600.0, "BMIN": 1.0 / 3600.0, "BPA": 35.0,
    }
    return mm.write_fits_image(path, img, header=header)


def cutout_panel(fits_path: Path) -> Any:
    probe = mm.cutout(mm.read(fits_path))
    img = probe.matter_data["image"]
    sigma = (np.nanmax(img) - np.nanmedian(img)) / _fact(probe, "peak_snr")  # background RMS, as the panel measures it
    levels = [3.0 * sigma, 10.0 * sigma, 40.0 * sigma]
    title = f"Spiral arms and a companion; nucleus S/N {_fact(probe, 'peak_snr'):.0f}"
    return mm.cutout(mm.read(fits_path), contours=levels, cmap="magma", title=title)


def transit_panel() -> Any:
    lc = json.loads((DATA / "wasp18_tess_s2.json").read_text(encoding="utf-8"))
    eph = lc["ephemeris"]
    kw = dict(flux_err=lc["flux_err"], period=eph["period_d"], t0=eph["t0_btjd"], time_unit="BTJD",
              window_hours=3.0, bin_minutes=10, fit_transit=True, residuals=True)
    probe = mm.light_curve(lc["time"], lc["flux"], **kw)
    title = (f"WASP-18 b dims its star by {_fact(probe, 'transit_depth'):.1f}% "
             f"every {_fact(probe, 'period'):.2f} days")
    return mm.light_curve(lc["time"], lc["flux"], **kw, title=title)


def spectrum_panel() -> Any:
    ex = mm.astro_spectrum.example()  # synthetic, fixed seed 17
    shift = 1.0 + ex["redshift"]  # tags at observed wavelengths, from the library's rest-frame table
    lines = [(mm.astro.ASTRO_LINES_ANGSTROM[k] * shift, tag) for k, tag in SPECTRUM_TAGS.items()]
    ex.update(lines=lines, rest_axis=True, title=None)
    probe = mm.astro_spectrum(**ex)
    ex["title"] = f"Hα dominates a z = {_fact(probe, 'redshift'):.2f} galaxy spectrum (synthetic)"
    return mm.astro_spectrum(**ex)


def cmd_panel() -> Any:
    stars, iso, par = _csv("m67_gaia_dr3.csv"), _csv("parsec_isochrones_gaia.csv"), M67
    dist_mod = 5.0 * np.log10(100.0 / np.median(stars["parallax"]))  # cluster distance from median parallax
    colour = stars["bp_rp"] - par["r_bp_rp"] * par["ebv"]
    mag = stars["phot_g_mean_mag"] - dist_mod - par["r_g"] * par["ebv"]
    rgb_red = colour[mag < 2.0].max() + 0.1  # giant branch drawn only as far as observed giants reach
    tracks = {}
    for log_age in np.unique(iso["log_age"]):
        t = iso[(iso["log_age"] == log_age) & (iso["label"] >= 1) & (iso["G"] < mag.max())
                & ((iso["label"] < 3) | (iso["BP"] - iso["RP"] < rgb_red))]
        tracks[f"{10 ** (log_age - 9):.1f} Gyr"] = (t["BP"] - t["RP"], t["G"])
    # Best age: tracks scored by the median distance of turn-off and subgiant stars (2 < M_G < 4).
    sel = (mag > 2.0) & (mag < 4.0)
    def score(xy: tuple[np.ndarray, np.ndarray]) -> float:
        d = np.hypot((colour[sel, None] - xy[0][None]) / 0.05, (mag[sel, None] - xy[1][None]) / 0.25)
        return float(np.median(d.min(axis=1)))
    best = min(tracks, key=lambda k: score(tracks[k]))
    bx, by = tracks[best]
    i_to = int(np.argmin(np.where((by > 2.5) & (by < 5.0), bx, np.inf)))  # bluest point: the turn-off
    giants = (mag < 2.0) & (colour > 0.95)
    clump = giants & (mag > 0.0) & (mag < 1.3) & (colour < 1.25)
    straggler = (mag < by[i_to] - 0.4) & (colour < bx[i_to] - 0.05)
    labels = [(float(bx[i_to]), float(by[i_to]), "Turn-off"),
              (float(np.median(colour[giants & ~clump & (mag < 0.0)])), float(np.median(mag[giants & ~clump & (mag < 0.0)])), "Red giants"),
              (float(np.median(colour[clump])), float(np.median(mag[clump])), "Red clump"),
              (float(np.median(colour[straggler])), float(np.median(mag[straggler])), "Blue stragglers"),
              (float(np.interp(6.5, by[by > 4.5][::-1], bx[by > 4.5][::-1])), 6.5, "Main sequence")]
    return mm.hr_diagram(colour, mag, isochrones=tracks, highlight=best, labels=labels, label_marker=False,
                         color_label="(BP − RP)₀", mag_label="M_G",
                         title=f"M67's turn-off and giants follow the {best} isochrone")


def sky_panel() -> tuple[Any, str]:
    sky = _csv("gaia_dr3_random_sky.csv")
    p = mm.sky_map(sky["l"], sky["b"], frame="galactic", density=True, density_bins=72, density_scale="log",
                   cmap="magma", meridian_labels="below", colorbar="right", value_label="Stars per cell",
                   title="A random sample of Gaia DR3, counted in equal-area cells", height_mm=64.0)
    claim = f"Half of the stars Gaia sees lie within {_fact(p, 'median_abs_lat'):.1f}° of the Galactic plane"
    return p, claim


def _save_png(obj: Any, path: Path, *, dpi: int = 300) -> None:
    exp = getattr(obj, "explanation", obj)
    spec = obj.spec if isinstance(obj, mm.Manuscript) else exp.spec
    with exp.theme.rc_context(spec):
        obj.fig.savefig(path, dpi=dpi, facecolor=exp.theme.background)


def _audit(obj: Any, label: str) -> dict[str, Any]:
    rep = obj.audit() if isinstance(obj, mm.Manuscript) else mm.check_matter(obj)
    bad = [i for i in rep.get("issues", []) if i.get("rule") in ("claim_number_mismatch", "text_overlaps")]
    assert not bad and rep.get("ship"), f"{label}: {rep.get('issues')}"
    return rep


def _write_spec(exp: Any, path: Path, *, load: bool = True) -> None:
    """Write the spec and prove it round-trips: every panel rebuilds; a journal figure also
    reloads whole through ``mint.load`` (mintfig does not know mintmatter's slide targets)."""
    path.write_text(json.dumps(exp.to_spec(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    spec = json.loads(path.read_text(encoding="utf-8"))
    for pspec in spec["panels"]:
        mm.rebuild(pspec["kind"], pspec)
    if load:
        assert list(mint.load(spec).panels) == list(exp.panels)


def build(out_dir: str | Path = OUT) -> dict[str, Any]:
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    fits_path = _write_synthetic_fits(d / "synthetic_galaxy.fits")
    panels = [cutout_panel(fits_path), transit_panel(), spectrum_panel(), cmd_panel()]
    headline = "Four standard views of astronomical data, each drawn to its field's conventions"
    subtitle = "Image, transit light curve, spectrum and colour–magnitude diagram; b and d are real data, a and c synthetic"
    source = (f"(a, c) synthetic, fixed seeds; (b) TESS Sector 2, WASP-18, via MAST; (d) Gaia DR3, ESA/Gaia/DPAC, "
              f"with PARSEC v1.2S isochrones; retrieved {RETRIEVED}")
    common = dict(journal=JOURNAL, columns=COLUMNS, layout=LAYOUT_APJ, subtitle=subtitle, source=source)

    out: dict[str, Any] = {"plate": "N", "ship": {}, "issues": {}, "paths": {"fits": str(fits_path)}}
    apj_exp = mm.render(headline, *panels, mode="explain", **common)
    _save_png(apj_exp, d / "plate_n_apj_explain.png")
    rep = _audit(apj_exp, "plate_n_apj_explain")
    _write_spec(apj_exp, d / "plate_n_apj_explain.spec.json")
    out["ship"]["apj_explain"], out["issues"]["apj_explain"] = rep["ship"], rep["issues"]

    apj_ms = mm.render(headline, *panels, mode="manuscript", **common)
    _save_png(apj_ms, d / "plate_n_apj_manuscript.png")
    rep = _audit(apj_ms, "plate_n_apj_manuscript")
    methods = (
        "(a) Synthetic 96 × 96 px continuum image, 0.25 arcsec px⁻¹, 1.4″ × 1.0″ beam at PA 35°; contours on a "
        "beam-smoothed copy. (b) TESS 2-min PDCSAP photometry of WASP-18 (TIC 100100827), quality-flagged cadences "
        "removed, folded on the box-search period; the model is a least-squares quadratic limb-darkened transit "
        f"(Rp/R★ = {_fact(panels[1], 'rp_rs'):.3f}, duration {_fact(panels[1], 'transit_duration'):.2f} h). "
        "(c) Synthetic observed-frame spectrum with ±1σ band; top axis is rest wavelength. (d) Gaia DR3 stars within "
        "0.5° of M67 selected on parallax and proper motion, placed at the median-parallax distance and dereddened "
        f"with E(B−V) = {M67['ebv']}; PARSEC v1.2S solar-metallicity isochrones, the best match scored on turn-off and "
        "subgiant stars. Acknowledgements: ESA/Gaia/DPAC; the TESS mission is funded by the NASA Explorer Program."
    )
    # mintmatter.journals.panel_legend upper-cases a legend's first letter, turning the unit
    # "mJy" into "MJy" (megajansky); restore it until that is fixed upstream.
    caption = apj_ms.caption.strip().replace("MJy beam", "mJy beam")
    (d / "caption.txt").write_text(caption + "\n\n" + methods + "\n", encoding="utf-8")
    out["ship"]["apj_manuscript"], out["issues"]["apj_manuscript"] = rep["ship"], rep["issues"]

    sky, claim = sky_panel()
    slide = mm.render(claim, sky, journal="16:9", columns="full", mode="explain", style="obsidian",
                      source=f"Gaia DR3 random subset, ESA/Gaia/DPAC, via the Gaia archive; retrieved {RETRIEVED}")
    _save_png(slide, d / "plate_n_skymap_dark.png", dpi=288)
    rep = _audit(slide, "plate_n_skymap_dark")
    _write_spec(slide, d / "plate_n_skymap_dark.spec.json", load=False)
    out["ship"]["skymap_dark"], out["issues"]["skymap_dark"] = rep["ship"], rep["issues"]

    out["headlines"] = {"apj": headline, "skymap_dark": claim}
    out["paths"].update({k: str(d / f"plate_n_{k}.png") for k in ("apj_explain", "apj_manuscript", "skymap_dark")})
    out["paths"]["caption"] = str(d / "caption.txt")
    plt.close("all")
    return out


def main() -> int:
    res = build(OUT)
    print(f"Plate N ship: {res['ship']}")
    for k, iss in res["issues"].items():
        print(f"  {k} issues ({len(iss)}): {[i.get('rule') for i in iss]}")
    for k, p in res["paths"].items():
        print(f"  {k}: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
