"""matter-bench corpus: seeded-defect figures and clean controls for ``mm.check_matter``.

Three sources, all built here from synthetic data (named as synthetic; nothing is
downloaded and no image is stored):

* ``matplotlib``: third-party figures written the way a hurried author would (an FTIR
  axis left ascending, a jet colour map, a parity plot on auto limits), and the same
  plots written properly as clean controls. These exercise the heuristic tier.
* ``mintmatter``: panels built with deliberately wrong inputs (a mis-indexed reflection,
  a CV with no scan rate, a structure whose cell contradicts the pattern beside it), and
  every kind's example plus consistent multi-panel figures as clean controls. These
  exercise the data tier and the cross-panel rules.
* ``tampered``: a correct mintmatter figure edited after rendering (a scale-bar label
  retyped, an aspect reset), for the rules a builder makes impossible to break on input.

``CLAIM_CASES`` pairs every computed numeric fact of every kind's example with a takeaway
stating it correctly and one stating a wrong number.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, Literal

import matplotlib

matplotlib.use("Agg")
import mintmatter as mm
import numpy as np
from matplotlib.figure import Figure
from mintmatter._core import _MATTER_KINDS, QUANTITY_LABELS, MatterInfo

import mintfig as mint

Split = Literal["clean", "defective"]
Source = Literal["matplotlib", "mintmatter", "tampered"]


@dataclass(frozen=True)
class Case:
    case_id: str
    split: Split
    source: Source
    family: str
    expected_rules: tuple[str, ...]
    build: Callable[[], Any]
    description: str = ""
    #: part of the fast subset the test suite runs
    fast: bool = False


def _example(kind: str, **over: Any) -> dict[str, Any]:
    kw = _MATTER_KINDS[f"matter.{kind}"].example()
    kw.update(over)
    return kw


def _render(*panels: Any, takeaway: str = "Synthetic benchmark figure") -> Any:
    return mint.explain(takeaway, *panels, target="nature", width="double")


def _fig(w: float = 5.0, h: float = 4.0) -> tuple[Figure, Any]:
    fig = Figure(figsize=(w, h), layout="constrained")
    return fig, fig.add_subplot()


# --------------------------------------------------------------------------- #
# Synthetic data (named as synthetic)
# --------------------------------------------------------------------------- #

_RNG_SEED = 1234


def _voigt(x: np.ndarray, x0: float, w: float, a: float) -> np.ndarray:
    u = (x - x0) / w
    return a * (0.7 * np.exp(-4 * math.log(2) * u**2) + 0.3 / (1 + 4 * u**2))


def _ftir() -> tuple[np.ndarray, np.ndarray]:
    wn = np.linspace(600.0, 4000.0, 600)
    y = 0.05 + _voigt(wn, 1715, 25, 0.8) + _voigt(wn, 2950, 40, 0.4) + _voigt(wn, 3400, 120, 0.5)
    return wn, y


def _xps(split: float = 5.7, ratio: float = 2.0) -> dict[str, Any]:
    be = np.linspace(452.0, 470.0, 361)
    c1 = _voigt(be, 458.6, 1.1, 80.0)
    c2 = _voigt(be, 458.6 + split, 1.4, 80.0 / ratio * 1.1 / 1.4)
    total = c1 + c2
    bg = 5 + 10 * np.cumsum(total) / np.sum(total)
    raw = bg + total + np.random.default_rng(_RNG_SEED).normal(0, 0.8, be.size)
    return {
        "binding_energy": be.tolist(),
        "raw_counts": raw.tolist(),
        "background": bg.tolist(),
        "components": {"Ti^{4+} 2p_{3/2}": c1.tolist(), "Ti^{4+} 2p_{1/2}": c2.tolist()},
        "core_level": "Ti 2p",
    }


def _cubic_xrd(a: float, lam: float = 1.5406, hkls: tuple[tuple[int, int, int], ...] = ((1, 0, 0), (1, 1, 0), (1, 1, 1), (2, 0, 0), (2, 1, 0), (2, 1, 1))) -> tuple[np.ndarray, np.ndarray, list[tuple[float, str]]]:
    """Synthetic powder pattern of a primitive cubic cell of edge ``a`` (Å)."""
    tt = np.linspace(15.0, 70.0, 1101)
    y = 20 + 0.0 * tt
    peaks = []
    for h in hkls:
        d = a / math.sqrt(sum(i * i for i in h))
        pos = math.degrees(2 * math.asin(lam / (2 * d)))
        y = y + _voigt(tt, pos, 0.18, 100.0 / (1 + sum(h)))
        peaks.append((round(pos, 3), "(" + "".join(map(str, h)) + ")"))
    y = np.random.default_rng(_RNG_SEED).poisson(y * 10) / 10.0
    return tt, y, peaks


def _srtio3(a: float = 3.905) -> dict[str, Any]:
    return {
        "coords": [[0, 0, 0], [a / 2, a / 2, a / 2], [a / 2, a / 2, 0], [a / 2, 0, a / 2], [0, a / 2, a / 2]],
        "symbols": ["Sr", "Ti", "O", "O", "O"],
        "cell": [[a, 0, 0], [0, a, 0], [0, 0, a]],
        "spacegroup": "Pm-3m",
        "title": "SrTiO3 unit cell",
    }


def _fringes(d_nm: float, px: float = 0.02, n: int = 160) -> np.ndarray:
    """Synthetic lattice-fringe image with spacing ``d_nm`` and Gaussian noise."""
    yy, xx = np.mgrid[0:n, 0:n]
    th = math.radians(17.0)
    u = (xx - n / 2) * math.cos(th) + (yy - n / 2) * math.sin(th)
    img = 0.5 + 0.35 * np.cos(2 * np.pi * u / (d_nm / px)) + np.random.default_rng(_RNG_SEED).normal(0, 0.05, (n, n))
    return np.round(np.clip(img, 0.0, 1.0) * 1000).astype(int) + 100


def _randles(f: np.ndarray, rs: float, rct: float, c: float) -> np.ndarray:
    w = 2 * np.pi * f
    return rs + rct / (1 + 1j * w * rct * c)


def _nyq(rct: float, rs: float = 3.0) -> tuple[list[float], list[float], list[float]]:
    f = np.logspace(5, -1, 40)
    z = _randles(f, rs, rct, 2e-5)
    return z.real.tolist(), (-z.imag).tolist(), f.tolist()


# --------------------------------------------------------------------------- #
# Heuristic tier: third-party Matplotlib figures
# --------------------------------------------------------------------------- #


def mpl_ftir(reversed_axis: bool) -> Figure:
    fig, ax = _fig()
    wn, y = _ftir()
    ax.plot(wn, y)
    ax.set_xlabel("Wavenumber (cm$^{-1}$)")
    ax.set_ylabel("Absorbance (a.u.)")
    ax.set_title("FTIR of the polymer film")
    if reversed_axis:
        ax.invert_xaxis()
    return fig


def mpl_xps(reversed_axis: bool, calibrated: bool) -> Figure:
    fig, ax = _fig()
    d = _xps()
    be = np.asarray(d["binding_energy"])
    ax.plot(be, d["raw_counts"], "k.", ms=2)
    ax.plot(be, np.asarray(d["background"]) + np.sum([np.asarray(c) for c in d["components"].values()], axis=0))
    ax.set_xlabel("Binding energy (eV)")
    ax.set_ylabel("Intensity (counts)")
    ax.set_title("Ti 2p" + (", calibrated to C 1s = 284.8 eV" if calibrated else ""))
    if reversed_axis:
        ax.invert_xaxis()
    return fig


def mpl_nmr(reversed_axis: bool) -> Figure:
    fig, ax = _fig()
    ppm = np.linspace(0, 10, 800)
    ax.plot(ppm, _voigt(ppm, 7.26, 0.02, 1) + _voigt(ppm, 2.1, 0.03, 0.6) + _voigt(ppm, 3.7, 0.03, 0.4))
    ax.set_xlabel("Chemical shift (ppm)")
    ax.set_ylabel("Intensity (a.u.)")
    if reversed_axis:
        ax.invert_xaxis()
    return fig


def mpl_map(cmap: str, centred: bool = True, signed: bool = False) -> Figure:
    fig, ax = _fig()
    yy, xx = np.mgrid[-2:2:120j, -2:2:120j]
    z = np.exp(-(xx**2 + yy**2)) * (np.sin(2 * xx) if signed else 1.0)
    kw = {"vmin": -1.0, "vmax": 1.0} if (signed and centred) else ({"vmin": -0.5, "vmax": 1.5} if signed else {})
    mesh = ax.pcolormesh(xx, yy, z, cmap=cmap, shading="auto", **kw)
    fig.colorbar(mesh, ax=ax, label="Δρ (e Å$^{-3}$)" if signed else "Height (nm)")
    ax.set_xlabel("x (nm)")
    ax.set_ylabel("y (nm)")
    ax.set_aspect("equal")
    return fig


def mpl_tem(*, scalebar: bool = True, stretched: bool = False, clipped: bool = False, inset: str | None = None) -> Figure:
    fig, ax = _fig(6.0, 4.0)
    img = _fringes(0.39).astype(float)
    if clipped:
        lo, hi = np.percentile(img, [12, 88])
        img = np.clip(img, lo, hi)
    ax.imshow(img, cmap="gray", aspect="auto" if stretched else "equal")
    ax.set_axis_off()
    ax.set_title("HRTEM of SrTiO3")
    if scalebar:
        ax.plot([10, 60], [150, 150], color="w", lw=3)
        ax.text(35, 145, "1 nm", color="w", ha="center")
    if inset is not None:
        ins = ax.inset_axes([0.65, 0.65, 0.3, 0.3])
        ins.imshow(np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(img - img.mean())))), cmap="inferno")
        ins.set_xticks([])
        ins.set_yticks([])
        if inset:
            ins.set_title(inset, color="k", fontsize=8)
    return fig


def mpl_parity(*, square: bool, r2_only: bool = False, units: bool = True, n: bool = True) -> Figure:
    fig, ax = _fig(4.5, 4.5)
    rng = np.random.default_rng(_RNG_SEED)
    x = rng.normal(0, 1.5, 500)
    y = x + rng.normal(0, 0.05, 500)
    ax.scatter(x, y, s=4)
    ax.plot([-5, 5], [-5, 5], "k--", lw=0.8)
    u = " (eV/Å)" if units else ""
    ax.set_xlabel(f"DFT force{u}")
    ax.set_ylabel(f"MLIP force{u}")
    stats = ["R$^2$ = 0.999"] if r2_only else ["MAE = 40 meV/Å", "RMSE = 50 meV/Å", "R$^2$ = 0.999"]
    if n:
        stats.append("n = 500")
    ax.text(0.05, 0.95, "\n".join(stats), transform=ax.transAxes, va="top")
    if square:
        ax.set_xlim(-5, 5)
        ax.set_ylim(-5, 5)
        ax.set_aspect("equal")
    else:
        ax.set_xlim(-5, 5)
        ax.set_ylim(-4, 6)
    return fig


def mpl_nyquist(*, equal: bool, freq: bool = True, fit: str | None = None) -> Figure:
    fig, ax = _fig(5.0, 3.0 if equal else 4.2)
    zr, zi, _ = _nyq(40.0)
    ax.plot(zr, zi, "o", ms=3, label="measured")
    if fit is not None:
        ax.plot(zr, zi, "-", label=fit)
        ax.legend()
    ax.set_xlabel("Z' (Ω)")
    ax.set_ylabel("−Z'' (Ω)")
    if freq:
        ax.set_title("100 kHz to 0.1 Hz, 10 mV amplitude")
    if equal:
        ax.set_aspect("equal", adjustable="box")
    return fig


def mpl_cv(complete: bool) -> Figure:
    fig, ax = _fig()
    e = np.concatenate([np.linspace(0.2, 1.2, 200), np.linspace(1.2, 0.2, 200)])
    j = np.concatenate([_voigt(e[:200], 0.8, 0.05, 2.0), -_voigt(e[200:], 0.74, 0.05, 1.8)]) + 0.2 * (e - 0.7)
    ax.plot(e, j)
    ax.set_xlabel("Potential (V vs. RHE)" if complete else "Potential (V)")
    ax.set_ylabel("Current density (mA cm$^{-2}$)")
    if complete:
        ax.set_title("1.0 M KOH, 50 mV s$^{-1}$")
    return fig


def mpl_xrd(*, radiation: bool, rietveld: str | None = None) -> Figure:
    fig, ax = _fig()
    tt, y, _ = _cubic_xrd(3.905)
    ax.plot(tt, y, "k.", ms=2)
    if rietveld is not None:
        ax.plot(tt, y * 0.98, "r-", lw=0.8)
        if rietveld == "full":
            ax.plot(tt, y - y * 0.98 - 5, "b-", lw=0.6)
            ax.text(0.7, 0.9, "Rwp = 6.1%, χ$^2$ = 1.3", transform=ax.transAxes)
        ax.set_title("Rietveld refinement of SrTiO3")
    ax.set_xlabel("2θ (°), Cu Kα" if radiation else "2θ (°)")
    ax.set_ylabel("Intensity (a.u.)")
    return fig


def mpl_bands(fermi: bool) -> Figure:
    fig, ax = _fig(4.0, 4.0)
    k = np.linspace(0, 1, 100)
    for off in (-2.0, -1.0, 1.2, 2.5):
        ax.plot(k, off + 0.5 * np.cos(np.pi * k) * np.sign(off))
    ax.set_title("Band structure")
    ax.set_ylabel("E − E$_F$ (eV)" if fermi else "Energy (eV)")
    ax.set_xticks([0, 1], ["Γ", "X"])
    if fermi:
        ax.axhline(0, ls="--", color="k", lw=0.8)
    return fig


def mpl_hull(per_atom: bool) -> Figure:
    fig, ax = _fig()
    x = np.array([0, 0.25, 0.5, 0.75, 1])
    e = np.array([0, -0.3, -0.42, -0.2, 0])
    ax.plot(x, e, "o-")
    ax.set_xlabel("x in Li$_x$Si$_{1-x}$")
    ax.set_ylabel("Formation energy (eV/atom)" if per_atom else "Formation energy (eV)")
    return fig


def mpl_markup(raw: bool) -> Figure:
    fig, ax = _fig()
    t = np.linspace(200, 400, 20)
    ax.plot(t, 1.5 - 0.001 * t)
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel("E_g (eV)" if raw else "E$_g$ (eV)")
    return fig


def mpl_units(with_units: bool) -> Figure:
    fig, ax = _fig()
    t = np.linspace(300, 600, 20)
    ax.plot(t, np.exp(-2000 / t))
    ax.set_xlabel("Temperature (K)" if with_units else "Temperature")
    ax.set_ylabel("Conductivity (S cm$^{-1}$)" if with_units else "Conductivity")
    return fig


def mpl_bars() -> Figure:
    fig, ax = _fig()
    ax.bar(["A", "B", "C"], [3.1, 4.2, 2.7])
    ax.set_ylabel("Yield (%)")
    ax.set_title("Synthesis yield by route")
    return fig


# --------------------------------------------------------------------------- #
# Data tier: mintmatter panels with wrong inputs, and clean figures
# --------------------------------------------------------------------------- #


def mm_kind_example(kind: str) -> Any:
    return _render(_MATTER_KINDS[f"matter.{kind}"].builder(**_example(kind)))


def mm_spectrum_wrong_modality() -> Any:
    wn, y = _ftir()
    return _render(mm.spectrum(wn.tolist(), {"film": y.tolist()}, modality="other", xlabel="Wavenumber (cm^-1)"))


def mm_xps(split: float = 5.7, ratio: float = 2.0, calibration: str = "C 1s = 284.8 eV") -> Any:
    return _render(mm.xps(**_xps(split, ratio), calibration=calibration))


def mm_xrd(**over: Any) -> Any:
    return _render(mm.xrd(**_example("xrd", **over)))


def mm_xrd_misindexed() -> Any:
    kw = _example("xrd")
    peaks = list(kw["peaks"])
    (p1, h1), (p2, h2) = peaks[1], peaks[2]
    peaks[1], peaks[2] = (p1, h2), (p2, h1)  # (110) and (111) labels swapped
    kw["peaks"] = peaks
    return _render(mm.xrd(**kw))


def mm_cv(**over: Any) -> Any:
    return _render(mm.cv(**_example("cv", **over)))


def mm_nyquist_supplied_fit() -> Any:
    zr, zi, _ = _nyq(40.0)
    return _render(mm.nyquist({"cell": (zr, zi)}, fits={"cell": (zr, zi)}))


def mm_nyquist_named_fit() -> Any:
    zr, zi, f = _nyq(40.0)
    return _render(mm.nyquist({"cell": (zr, zi)}, fits={"cell": (zr, zi)}, frequencies={"cell": f},
                              title="Randles circuit Rs(Rct‖Cdl) fit"))  # fmt: skip


def mm_micrograph_clipped() -> Any:
    img = _fringes(0.39).astype(float)
    lo, hi = np.percentile(img, [10, 90])
    return _render(mm.micrograph(np.clip(img, lo, hi), nm_per_px=0.02, scalebar_nm=1.0))


def mm_parity_no_units() -> Any:
    rng = np.random.default_rng(_RNG_SEED)
    x = rng.normal(0, 1, 300)
    return _render(mm.parity(x, x + rng.normal(0, 0.02, 300), xlabel="DFT force", ylabel="MLIP force"))


def mm_band_window(ylim: tuple[float, float]) -> Any:
    return _render(mm.band_dos(**_example("band_dos", ylim=ylim, band_gap=None)))


def mm_band_gap_title(title: str) -> Any:
    return _render(mm.band_dos(**_example("band_dos", title=title)))




def mm_cross_exafs_bond(r_model: float) -> Any:
    """EXAFS Cu–O shell fitted at 1.952 Å (the kind's synthetic example) beside a synthetic
    square-planar CuO4 unit whose Cu–O bonds are ``r_model`` Å."""
    cu_o4 = [[0.0, 0.0, 0.0], [r_model, 0.0, 0.0], [-r_model, 0.0, 0.0], [0.0, r_model, 0.0], [0.0, -r_model, 0.0]]
    model = mm.molecule3d(cu_o4, ["Cu", "O", "O", "O", "O"], title="Synthetic CuO4 site")
    return _render(mm.exafs(**_example("exafs")), model)


def mm_cross_cell_xrd(a_pattern: float) -> Any:
    tt, y, peaks = _cubic_xrd(a_pattern)
    xrd = mm.xrd(tt.tolist(), y.tolist(), peaks=peaks, reference_label="SrTiO3 (Pm-3m)", title="SrTiO3 pattern",
                 radiation="Cu Kα (λ = 1.5406 Å)")
    return _render(mm.crystal(**_srtio3()), xrd)


def mm_cross_dspacing(d_nm: float) -> Any:
    micro = mm.micrograph(_fringes(d_nm), nm_per_px=0.02, scalebar_nm=1.0, fft_inset=True)
    return _render(mm.crystal(**_srtio3()), micro)


def mm_cross_xrd_dspacing(d_nm: float) -> Any:
    micro = mm.micrograph(_fringes(d_nm), nm_per_px=0.02, scalebar_nm=1.0, fft_inset=True)
    return _render(mm.xrd(**_example("xrd")), micro)


def mm_cross_band_gap(optical: float) -> Any:
    wl = np.linspace(400, 900, 200)
    absorb = 1 / (1 + np.exp((wl - 1239.84 / optical) / 8))
    spec = mm.spectrum(wl.tolist(), {"film": absorb.tolist()}, modality="uvvis", xlabel="Wavelength (nm)",
                       title=f"Absorption, optical gap {optical:g} eV")  # fmt: skip
    return _render(mm.band_dos(**_example("band_dos")), spec)


def mm_cross_sample(same_name: bool, rct2: float = 25.0) -> Any:
    a, b = _nyq(40.0), _nyq(rct2)
    n1 = "Co-doped NiOOH"
    n2 = n1 if same_name else "Fe-doped NiOOH"
    p1 = mm.nyquist({n1: (a[0], a[1])}, frequencies={n1: a[2]}, title="Cell 1")
    p2 = mm.nyquist({n2: (b[0], b[1])}, frequencies={n2: b[2]}, title="Cell 2")
    return _render(p1, p2)


def mm_fact_mismatch() -> Any:
    return _render(mm.xrd(**_example("xrd", gof={"R_wp": 40.0})))


def mm_kind(kind: str, **over: Any) -> Any:
    return _render(_MATTER_KINDS[f"matter.{kind}"].builder(**_example(kind, **over)))


def _one_cell_from_gcd() -> dict[str, list[float]]:
    """A one-cell cycling record that agrees with the gcd example at its cycles (synthetic)."""
    gcd = mm.gcd(**_example("gcd"))
    caps = gcd.matter_data["capacities"]
    known = sorted(caps)
    cycles = list(range(1, max(known) + 1))
    dis = np.interp(cycles, known, [caps[c]["discharge"] for c in known])
    ch = np.interp(cycles, known, [caps[c]["charge"] for c in known])
    return {"cycle": cycles, "discharge": dis.tolist(), "charge": ch.tolist()}


def mm_cross_gcd_cycling(consistent: bool) -> Any:
    if consistent:
        cell = _one_cell_from_gcd()
    else:
        cell = _example("cycling")["cells"]["Coated NMC811"]  # another cell's record
    cyc = mm.cycling({"Cell A": cell}, capacity_unit="mAh/g", title="Cell A cycling")
    return _render(mm.gcd(**_example("gcd")), cyc)


def mm_cross_capacity_units(consistent: bool) -> Any:
    gcd = mm.gcd(**_example("gcd", **({} if consistent else {"mass_mg": None, "capacity_unit": "mAh"})))
    return _render(gcd, mm.rate_capability(**_example("rate_capability")))


def mm_cross_overpotential(e_eq_tafel: float) -> Any:
    return _render(mm.lsv(**_example("lsv")), mm.tafel(**_example("tafel", equilibrium_potential=e_eq_tafel)))


def mm_msd_subdiffusive() -> Any:
    t = np.linspace(0.5, 200.0, 200)
    msd = 0.8 * t**0.6  # synthetic caged motion, MSD ∝ t^0.6
    return _render(mm.msd(t.tolist(), {"600 K": msd.tolist()}, species="Li^+")).fig


def tampered_parity_density_limits() -> Any:
    exp = _render(mm.parity_density(**_example("parity_density")))
    ax = _first_matter_axes(exp, "parity_density")
    lo, hi = ax.get_xlim()
    ax.set_aspect("auto")
    ax.set_ylim(lo, hi + 0.5 * (hi - lo))
    return exp.fig


# ---- tampered: a correct figure edited after rendering --------------------------------


def _first_matter_axes(exp: Any, kind: str) -> Any:
    return next(ax for ax in exp.fig.axes if getattr(getattr(ax, "_mintmatter", None), "kind", "") == f"matter.{kind}")


def tampered_scalebar() -> Any:
    exp = _render(mm.micrograph(**_example("micrograph")))
    ax = _first_matter_axes(exp, "micrograph")
    bar = next(t for t in ax.texts if t.get_text().strip() == "1 nm")
    bar.set_text("2 nm")  # the label retyped; the bar and the pixel size unchanged
    return exp.fig


def tampered_aspect(kind: str) -> Any:
    exp = _render(_MATTER_KINDS[f"matter.{kind}"].builder(**_example(kind)))
    ax = _first_matter_axes(exp, kind)
    ax.set_aspect("auto")
    if kind == "parity":
        lo, hi = ax.get_xlim()
        ax.set_ylim(lo, hi + 0.4 * (hi - lo))
    return exp.fig


def tampered_axis_direction(kind: str, axis: str) -> Any:
    """Flip one axis after rendering: magnitudes drawn brighter-down, or RA increasing to the right."""
    exp = _render(_MATTER_KINDS[f"matter.{kind}"].builder(**_example(kind)))
    ax = _first_matter_axes(exp, kind)
    (ax.invert_yaxis if axis == "y" else ax.invert_xaxis)()
    return exp.fig


def mm_bloch_outside_sphere() -> Any:
    return _render(mm.bloch(states=[[1.25, 0.0, 0.0]]))  # |r| > 1 is not a density matrix


def mm_hist_zero_errors() -> Any:
    ex = _example("hist_ratio")
    return _render(mm.hist_ratio(**{**ex, "data_errors": [0.0] * len(ex["data_counts"])}))


def tampered_cmap() -> Any:
    exp = _render(mm.operando_contour(**_example("operando_contour")))
    ax = _first_matter_axes(exp, "operando_contour")
    for artist in [*ax.images, *ax.collections]:
        if getattr(artist, "cmap", None) is not None:
            artist.set_cmap("jet")  # the builder refuses jet; an edit after rendering does not
    return exp.fig


def tampered_scalebar_removed() -> Any:
    exp = _render(mm.micrograph(**_example("micrograph")))
    ax = _first_matter_axes(exp, "micrograph")
    for t in list(ax.texts):
        if t.get_text().strip() == "1 nm":
            t.remove()  # cropped off, or deleted before submission
    return exp.fig


def tampered_parity_text(keep: str) -> Any:
    exp = _render(mm.parity(**_example("parity", show_residual_inset=False)))
    ax = _first_matter_axes(exp, "parity")
    for t in list(ax.texts):
        if "MAE" in t.get_text():
            t.set_text(keep)
    return exp.fig


def tampered_raw_label() -> Any:
    exp = _render(mm.xrd(**_example("xrd")))
    ax = _first_matter_axes(exp, "xrd")
    ax.text(0.5, 0.5, "R_wp = 11.9%", transform=ax.transAxes)  # typed in by hand
    return exp.fig


def tampered_inset_label() -> Any:
    exp = _render(mm.micrograph(**_example("micrograph")))
    ax = _first_matter_axes(exp, "micrograph")
    for child in ax.child_axes:
        for t in list(child.texts):
            t.remove()
    return exp.fig


def tampered_ternary() -> Any:
    exp = _render(mm.ternary(**_example("ternary")))
    ax = _first_matter_axes(exp, "ternary")
    info = ax._mintmatter
    comp = np.asarray(info.data["compositions"], dtype=float).copy()
    comp[-1] = comp[-1] * 1.2  # a pipeline that skipped normalisation
    ax._mintmatter = replace(info, data={**info.data, "compositions": comp})
    return exp.fig


def tampered_hull_units() -> Any:
    exp = _render(mm.convex_hull(**_example("convex_hull")))
    ax = _first_matter_axes(exp, "convex_hull")
    info = ax._mintmatter
    facts = tuple(replace(f, unit="eV") if f.quantity == "formation_energy" else f for f in info.facts)
    ax._mintmatter = MatterInfo(info.kind, info.data, facts, info.issues)
    return exp.fig


# --------------------------------------------------------------------------- #
# The corpus
# --------------------------------------------------------------------------- #


def _c(case_id: str, split: Split, source: Source, family: str, rules: tuple[str, ...], build: Callable[[], Any],
       description: str = "", fast: bool = False) -> Case:  # fmt: skip
    return Case(case_id, split, source, family, rules, build, description, fast)


CASES: list[Case] = [
    # ---- heuristic tier, defective -------------------------------------------------
    _c("mpl_ftir_ascending", "defective", "matplotlib", "spectroscopy", ("matter_axis_not_reversed",),
       lambda: mpl_ftir(False), "FTIR plotted low to high", fast=True),
    _c("mpl_xps_ascending_uncalibrated", "defective", "matplotlib", "spectroscopy",
       ("matter_axis_not_reversed", "matter_xps_missing_calibration"), lambda: mpl_xps(False, False)),
    _c("mpl_nmr_ascending", "defective", "matplotlib", "spectroscopy", ("matter_axis_not_reversed",), lambda: mpl_nmr(False)),
    _c("mpl_jet_map", "defective", "matplotlib", "general", ("matter_banned_colormap",), lambda: mpl_map("jet"), fast=True),
    _c("mpl_rdbu_off_centre", "defective", "matplotlib", "general", ("matter_diverging_not_centred",),
       lambda: mpl_map("RdBu_r", centred=False, signed=True)),
    _c("mpl_raw_markup", "defective", "matplotlib", "general", ("matter_raw_markup",), lambda: mpl_markup(True)),
    _c("mpl_no_units", "defective", "matplotlib", "general", ("matter_axis_missing_unit",), lambda: mpl_units(False)),
    _c("mpl_tem_no_scalebar", "defective", "matplotlib", "microscopy", ("matter_micrograph_missing_scalebar",),
       lambda: mpl_tem(scalebar=False), fast=True),
    _c("mpl_tem_stretched", "defective", "matplotlib", "microscopy", ("matter_image_stretched",), lambda: mpl_tem(stretched=True)),
    _c("mpl_tem_clipped", "defective", "matplotlib", "microscopy", ("matter_image_clipped",), lambda: mpl_tem(clipped=True)),
    _c("mpl_tem_inset_unlabelled", "defective", "matplotlib", "microscopy", ("matter_inset_unlabelled",), lambda: mpl_tem(inset="")),
    _c("mpl_parity_auto_limits", "defective", "matplotlib", "parity", ("matter_parity_not_square",),
       lambda: mpl_parity(square=False), fast=True),
    _c("mpl_parity_r2_only", "defective", "matplotlib", "parity",
       ("matter_parity_r2_only", "matter_parity_missing_n", "matter_parity_missing_units", "matter_axis_missing_unit"),
       lambda: mpl_parity(square=True, r2_only=True, units=False, n=False)),
    _c("mpl_nyquist_auto_aspect", "defective", "matplotlib", "electrochem", ("matter_nyquist_not_equal",),
       lambda: mpl_nyquist(equal=False), fast=True),
    _c("mpl_nyquist_fit_no_freq", "defective", "matplotlib", "electrochem",
       ("matter_nyquist_missing_freq", "matter_nyquist_fit_method"), lambda: mpl_nyquist(equal=True, freq=False, fit="fit")),
    _c("mpl_cv_bare", "defective", "matplotlib", "electrochem",
       ("matter_cv_missing_reference", "matter_cv_missing_scan_rate", "matter_cv_missing_electrolyte"),
       lambda: mpl_cv(False), fast=True),
    _c("mpl_xrd_no_radiation", "defective", "matplotlib", "diffraction", ("matter_xrd_missing_radiation",),
       lambda: mpl_xrd(radiation=False)),
    _c("mpl_rietveld_no_difference", "defective", "matplotlib", "diffraction",
       ("matter_rietveld_missing_diff", "matter_rietveld_missing_rfactors"), lambda: mpl_xrd(radiation=True, rietveld="bare")),
    _c("mpl_bands_no_fermi", "defective", "matplotlib", "electronic", ("matter_band_missing_fermi",), lambda: mpl_bands(False)),
    _c("mpl_hull_per_fu", "defective", "matplotlib", "thermo", ("matter_hull_units",), lambda: mpl_hull(False)),
    # ---- heuristic tier, clean --------------------------------------------------------
    _c("mpl_ftir_clean", "clean", "matplotlib", "spectroscopy", (), lambda: mpl_ftir(True), fast=True),
    _c("mpl_xps_clean", "clean", "matplotlib", "spectroscopy", (), lambda: mpl_xps(True, True)),
    _c("mpl_nmr_clean", "clean", "matplotlib", "spectroscopy", (), lambda: mpl_nmr(True)),
    _c("mpl_viridis_map", "clean", "matplotlib", "general", (), lambda: mpl_map("viridis"), fast=True),
    _c("mpl_rdbu_centred", "clean", "matplotlib", "general", (), lambda: mpl_map("RdBu_r", centred=True, signed=True)),
    _c("mpl_markup_clean", "clean", "matplotlib", "general", (), lambda: mpl_markup(False)),
    _c("mpl_units_clean", "clean", "matplotlib", "general", (), lambda: mpl_units(True)),
    _c("mpl_bars_unrelated", "clean", "matplotlib", "general", (), mpl_bars),
    _c("mpl_tem_clean", "clean", "matplotlib", "microscopy", (), lambda: mpl_tem(inset="FFT"), fast=True),
    _c("mpl_parity_clean", "clean", "matplotlib", "parity", (), lambda: mpl_parity(square=True), fast=True),
    _c("mpl_nyquist_clean", "clean", "matplotlib", "electrochem", (), lambda: mpl_nyquist(equal=True)),
    _c("mpl_nyquist_fit_named", "clean", "matplotlib", "electrochem", (),
       lambda: mpl_nyquist(equal=True, fit="Randles circuit fit")),
    _c("mpl_cv_clean", "clean", "matplotlib", "electrochem", (), lambda: mpl_cv(True), fast=True),
    _c("mpl_xrd_clean", "clean", "matplotlib", "diffraction", (), lambda: mpl_xrd(radiation=True)),
    _c("mpl_rietveld_clean", "clean", "matplotlib", "diffraction", (), lambda: mpl_xrd(radiation=True, rietveld="full")),
    _c("mpl_bands_clean", "clean", "matplotlib", "electronic", (), lambda: mpl_bands(True)),
    _c("mpl_hull_clean", "clean", "matplotlib", "thermo", (), lambda: mpl_hull(True)),
    # ---- data tier, defective (wrong inputs) --------------------------------------
    _c("mm_spectrum_wrong_modality", "defective", "mintmatter", "spectroscopy", ("matter_axis_not_reversed",),
       mm_spectrum_wrong_modality, "IR data passed as modality='other'", fast=True),
    _c("mm_xps_bad_doublet", "defective", "mintmatter", "spectroscopy",
       ("matter_xps_doublet_splitting", "matter_xps_doublet_ratio"), lambda: mm_xps(split=4.0, ratio=1.0)),
    _c("mm_xps_no_calibration", "defective", "mintmatter", "spectroscopy", ("matter_xps_missing_calibration",),
       lambda: mm_xps(calibration="as recorded")),
    _c("mm_xrd_no_radiation", "defective", "mintmatter", "diffraction", ("matter_xrd_missing_radiation",),
       lambda: mm_xrd(radiation="X-rays")),
    _c("mm_xrd_misindexed", "defective", "mintmatter", "diffraction", ("matter_xrd_index_inconsistent",),
       mm_xrd_misindexed, "(110) and (111) labels swapped", fast=True),
    _c("mm_cv_missing_metadata", "defective", "mintmatter", "electrochem",
       ("matter_cv_missing_reference", "matter_cv_missing_scan_rate", "matter_cv_missing_electrolyte"),
       lambda: mm_cv(reference_electrode="vs. ref.", scan_rate="", electrolyte=""), fast=True),
    _c("mm_nyquist_supplied_fit", "defective", "mintmatter", "electrochem",
       ("matter_nyquist_missing_freq", "matter_nyquist_fit_method"), mm_nyquist_supplied_fit),
    _c("mm_micrograph_clipped", "defective", "mintmatter", "microscopy", ("matter_image_clipped",), mm_micrograph_clipped),
    _c("mm_parity_no_units", "defective", "mintmatter", "parity",
       ("matter_parity_missing_units", "matter_axis_missing_unit"), mm_parity_no_units),
    _c("mm_band_window_misses_ef", "defective", "mintmatter", "electronic", ("matter_band_missing_fermi",),
       lambda: mm_band_window((0.5, 4.4))),
    _c("mm_band_gap_title_wrong", "defective", "mintmatter", "electronic", ("matter_band_gap_text",),
       lambda: mm_band_gap_title("Band structure, E_g = 1.2 eV"), fast=True),
    _c("mm_fact_mismatch", "defective", "mintmatter", "general", ("matter_fact_mismatch",), mm_fact_mismatch),
    _c("mm_cross_exafs_vs_model", "defective", "mintmatter", "crosspanel", ("matter_cross_exafs_bond",),
       lambda: mm_cross_exafs_bond(2.25), "EXAFS Cu–O 1.952 Å beside a model with 2.25 Å Cu–O bonds"),
    _c("mm_cross_cell_vs_xrd", "defective", "mintmatter", "crosspanel", ("matter_cross_cell_xrd",),
       lambda: mm_cross_cell_xrd(4.10), "SrTiO3 cell a = 3.905 Å beside a pattern of a = 4.10 Å", fast=True),
    _c("mm_cross_cell_vs_fringe", "defective", "mintmatter", "crosspanel", ("matter_cross_cell_dspacing",),
       lambda: mm_cross_dspacing(0.32)),
    _c("mm_cross_xrd_vs_fringe", "defective", "mintmatter", "crosspanel", ("matter_cross_xrd_dspacing",),
       lambda: mm_cross_xrd_dspacing(0.50)),
    _c("mm_cross_band_vs_optical", "defective", "mintmatter", "crosspanel", ("matter_cross_band_gap",),
       lambda: mm_cross_band_gap(2.4)),
    _c("mm_cross_same_sample", "defective", "mintmatter", "crosspanel", ("matter_cross_sample_value",),
       lambda: mm_cross_sample(True)),
    # ---- data tier, defective: kinds added in round 3 --------------------------------
    _c("mm_tafel_narrow_window", "defective", "mintmatter", "battery", ("matter_tafel_narrow_window",),
       lambda: mm_kind("tafel", fit_range=(1.0, 3.0)), "Tafel fit over half a decade", fast=True),
    _c("mm_cycling_branches_swapped", "defective", "mintmatter", "battery", ("matter_ce_above_100",),
       lambda: mm_kind("cycling", first_branch="discharge")),
    _c("mm_gcd_branches_swapped", "defective", "mintmatter", "battery", ("matter_ce_above_100",),
       lambda: mm_kind("gcd", first_branch="discharge")),
    _c("mm_phonon_axis_from_zero", "defective", "mintmatter", "battery", ("matter_phonon_imaginary_clipped",),
       lambda: mm_kind("phonon", ylim=(0.0, 11.0)), "MLIP imaginary modes cropped by ylim"),
    _c("mm_parity_density_no_units", "defective", "mintmatter", "parity",
       ("matter_parity_missing_units", "matter_axis_missing_unit"),
       lambda: mm_kind("parity_density", xlabel="DFT force", ylabel="MLIP force")),
    _c("mm_msd_subdiffusive", "defective", "mintmatter", "battery", ("matter_msd_subdiffusive",), mm_msd_subdiffusive,
       "a build-time issue surfaced on the bare figure"),
    _c("mm_cross_gcd_vs_cycling", "defective", "mintmatter", "crosspanel", ("matter_cross_battery_capacity",),
       lambda: mm_cross_gcd_cycling(False)),
    _c("mm_cross_capacity_units", "defective", "mintmatter", "crosspanel", ("matter_cross_capacity_unit",),
       lambda: mm_cross_capacity_units(False)),
    _c("mm_cross_overpotential_scale", "defective", "mintmatter", "crosspanel", ("matter_cross_overpotential_scale",),
       lambda: mm_cross_overpotential(1.0)),
    _c("tampered_parity_density_limits", "defective", "tampered", "parity", ("matter_parity_not_square",),
       tampered_parity_density_limits),
    # ---- tampered ---------------------------------------------------------------------
    _c("tampered_scalebar_label", "defective", "tampered", "microscopy", ("matter_scalebar_length",), tampered_scalebar, fast=True),
    _c("tampered_micrograph_aspect", "defective", "tampered", "microscopy", ("matter_image_stretched",),
       lambda: tampered_aspect("micrograph")),
    _c("tampered_nyquist_aspect", "defective", "tampered", "electrochem", ("matter_nyquist_not_equal",),
       lambda: tampered_aspect("nyquist")),
    _c("tampered_parity_limits", "defective", "tampered", "parity", ("matter_parity_not_square",),
       lambda: tampered_aspect("parity")),
    _c("tampered_operando_jet", "defective", "tampered", "general", ("matter_banned_colormap",), tampered_cmap),
    _c("tampered_scalebar_removed", "defective", "tampered", "microscopy", ("matter_micrograph_missing_scalebar",),
       tampered_scalebar_removed),
    _c("tampered_parity_no_n", "defective", "tampered", "parity", ("matter_parity_missing_n",),
       lambda: tampered_parity_text("MAE 18.7 meV/Å")),
    _c("tampered_parity_r2_only", "defective", "tampered", "parity", ("matter_parity_r2_only",),
       lambda: tampered_parity_text("R$^2$ = 0.9997\nn = 600")),
    _c("tampered_raw_markup", "defective", "tampered", "general", ("matter_raw_markup",), tampered_raw_label),
    _c("tampered_fft_label_removed", "defective", "tampered", "microscopy", ("matter_inset_unlabelled",), tampered_inset_label),
    _c("tampered_ternary_unnormalised", "defective", "tampered", "thermo", ("matter_ternary_not_normalised",), tampered_ternary),
    _c("tampered_hull_units", "defective", "tampered", "thermo", ("matter_hull_units",), tampered_hull_units),
    # ---- astronomy and physics kinds, defective -----------------------------------------
    _c("tampered_cmd_magnitude_upright", "defective", "tampered", "astro", ("astro_mag_axis_upright",),
       lambda: tampered_axis_direction("hr_diagram", "y"), "magnitude axis flipped so brighter is down"),
    _c("tampered_sky_ra_rightward", "defective", "tampered", "astro", ("astro_ra_direction",),
       lambda: tampered_axis_direction("sky_map", "x"), "right ascension increasing to the right"),
    _c("mm_cutout_linear_stretch", "defective", "mintmatter", "astro", ("astro_linear_stretch_clip",),
       lambda: mm_kind("cutout", stretch="linear")),
    _c("mm_cutout_no_angular_scale", "defective", "mintmatter", "astro", ("astro_missing_angular_scale",),
       lambda: mm_kind("cutout", pixel_scale_arcsec=None, beam_arcsec=None)),
    _c("mm_spectrum_redshift_no_frame", "defective", "mintmatter", "astro", ("astro_missing_redshift_frame",),
       lambda: mm_kind("astro_spectrum", redshift=0.45, frame=None)),
    _c("mm_bloch_outside_sphere", "defective", "mintmatter", "physics", ("physics_bloch_unphysical_state",),
       mm_bloch_outside_sphere),
    _c("mm_arpes_no_fermi_level", "defective", "mintmatter", "physics", ("physics_arpes_missing_fermi",),
       lambda: mm_kind("arpes", fermi_energy=None, mdc_e=None)),
    _c("mm_hist_zero_errors", "defective", "mintmatter", "physics", ("physics_hist_missing_uncertainty",),
       mm_hist_zero_errors),
    _c("mm_corner_no_quantiles", "defective", "mintmatter", "physics", ("physics_corner_missing_quantiles",),
       lambda: mm_kind("corner", quantiles=())),
    _c("mm_hysteresis_no_units", "defective", "mintmatter", "physics", ("physics_hysteresis_missing_units", "matter_axis_missing_unit"),
       lambda: mm_kind("hysteresis", field_unit="", y_unit="")),
    # ---- data tier, clean -------------------------------------------------------------
    *[
        _c(f"mm_example_{short}", "clean", "mintmatter", "example", (), partial(mm_kind_example, short),
           fast=short in {"xrd", "cv", "micrograph"})
        for short in sorted(k.split(".", 1)[1] for k in _MATTER_KINDS)
    ],
    _c("mm_cross_exafs_model_clean", "clean", "mintmatter", "crosspanel", (), lambda: mm_cross_exafs_bond(1.95)),
    _c("mm_cross_cell_xrd_clean", "clean", "mintmatter", "crosspanel", (), lambda: mm_cross_cell_xrd(3.905), fast=True),
    _c("mm_cross_cell_fringe_clean", "clean", "mintmatter", "crosspanel", (), lambda: mm_cross_dspacing(0.3905)),
    _c("mm_cross_xrd_fringe_clean", "clean", "mintmatter", "crosspanel", (), lambda: mm_cross_xrd_dspacing(0.629)),
    _c("mm_cross_band_optical_clean", "clean", "mintmatter", "crosspanel", (), lambda: mm_cross_band_gap(1.75)),
    _c("mm_cross_samples_named_apart", "clean", "mintmatter", "crosspanel", (), lambda: mm_cross_sample(False)),
    _c("mm_cross_same_sample_agrees", "clean", "mintmatter", "crosspanel", (), lambda: mm_cross_sample(True, 41.0)),
    _c("mm_xps_clean", "clean", "mintmatter", "spectroscopy", (), lambda: mm_xps()),
    _c("mm_nyquist_fit_named", "clean", "mintmatter", "electrochem", (), mm_nyquist_named_fit),
    _c("mm_cross_gcd_cycling_clean", "clean", "mintmatter", "crosspanel", (), lambda: mm_cross_gcd_cycling(True)),
    _c("mm_cross_capacity_units_clean", "clean", "mintmatter", "crosspanel", (), lambda: mm_cross_capacity_units(True)),
    _c("mm_cross_overpotential_clean", "clean", "mintmatter", "crosspanel", (), lambda: mm_cross_overpotential(1.23)),
]

#: Rule tiers no input to a builder can break (the builder computes or draws the thing the
#: rule checks); the data-tier rule still guards a figure edited after rendering.
BUILDER_ENFORCED: dict[tuple[str, str], str] = {
    ("matter_rietveld_missing_diff", "data"): "xrd() draws Y_obs − Y_calc whenever calculated= is given",
    ("matter_rietveld_missing_rfactors", "data"): "xrd() computes Rwp and Rp from the profiles",
    ("matter_diverging_not_centred", "data"): "no kind draws a scalar diverging map (molecule ESP is drawn as RGB)",
}

#: The kinds' example figures that serve as each family's data-tier clean controls.
FAMILY_EXAMPLES: dict[str, tuple[str, ...]] = {
    "general": ("xrd", "arrhenius", "micrograph"),
    "spectroscopy": ("spectrum", "xps"),
    "diffraction": ("xrd",),
    "microscopy": ("micrograph",),
    "electrochem": ("cv", "nyquist"),
    "electronic": ("band_dos",),
    "thermo": ("convex_hull", "ternary"),
    "parity": ("parity", "parity_density"),
    "battery": ("gcd", "cycling", "tafel", "phonon"),
    "crosspanel": (),
}


def family_cases(family: str) -> list[Case]:
    """A family's seeded defects and clean controls, with the kind examples it is checked on."""
    from mintmatter.rules import RULES

    examples = {f"mm_example_{k}" for k in FAMILY_EXAMPLES.get(family, ())}
    ids = {r.id for r in RULES if r.family == family}
    return [c for c in CASES if c.family == family or c.case_id in examples or ids & set(c.expected_rules)]


# --------------------------------------------------------------------------- #
# Claim cases: every computed numeric fact, stated right and wrong
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ClaimCase:
    case_id: str
    kind: str
    quantity: str
    value: float
    takeaway: str
    #: "mismatch": the takeaway's number is wrong; "confirmed": it is the computed value
    expect: Literal["mismatch", "confirmed"]


def _fmt3(v: float) -> str:
    """Three significant figures, written out (no exponent above 1000)."""
    if v == int(v) and abs(v) < 1e6:
        return str(int(v))
    if abs(v) >= 1000:
        return f"{v:.0f}"
    return f"{v:.3g}" if abs(v) >= 1e-3 else f"{v:.2e}"


_SUPERSCRIPT = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def _fmt_x10(v: float) -> str:
    """``2.21 × 10⁻⁵``: how a person writes a small number."""
    mant, exp = f"{v:.2e}".split("e")
    return f"{float(mant):.3g} × 10{str(int(exp)).translate(_SUPERSCRIPT)}"


def _sentence(f: Any, value: float) -> str:
    label = QUANTITY_LABELS.get(f.quantity, f.quantity.replace("_", " "))
    item = f" of {mm.chem(f.item, 'plain')}" if f.item else ""
    unit = mm.chem(f.unit, "plain")
    num = _fmt3(value).replace("-", "\N{MINUS SIGN}")
    sep = "" if unit in {"%", "°", ""} else " "
    name = mm.chem(label, "plain")
    verb = "=" if len(name) == 1 else "is"  # a one-letter symbol is written "a = 3.9 Å"
    return f"{name}{item} {verb} {num}{sep}{unit}"


def _wrong(v: float) -> float:
    """A clearly wrong value: 1.57× the true one (never a round number that a coarse
    printed precision would still match)."""
    if v == 0:
        return 1.37
    w = v * 1.57
    return float(round(w)) if v == int(v) and abs(v) >= 2 else w


def claim_cases() -> list[ClaimCase]:
    """Every computed numeric fact of every kind's example, stated right and wrong."""
    out: list[ClaimCase] = []
    for kind in sorted(_MATTER_KINDS):
        info = _MATTER_KINDS[kind]
        panel = info.builder(**info.example())
        seen: set[tuple[str, str | None]] = set()
        for f in panel.matter_facts:
            if f.provenance != "computed" or isinstance(f.value, (str, bool)) or not math.isfinite(float(f.value)):
                continue
            key = (f.quantity, f.item)
            if key in seen:
                continue
            seen.add(key)
            short = kind.split(".", 1)[1]
            v = float(f.value)
            out.append(ClaimCase(f"{short}:{f.quantity}:{f.item or ''}:right", short, f.quantity, v, _sentence(f, v), "confirmed"))
            out.append(ClaimCase(f"{short}:{f.quantity}:{f.item or ''}:wrong", short, f.quantity, v, _sentence(f, _wrong(v)), "mismatch"))
    return out


#: Takeaways written the way a person would, with the quantity in other units where noted:
#: (kind, quantity, item or None, template with {v}, factor from the fact's unit to the template's).
NATURAL_CLAIMS: list[tuple[str, str, str | None, str, float]] = [
    ("parity", "mae", None, "The MLIP reaches {v} meV/Å MAE on forces", 1.0),
    ("parity", "mae", None, "Force MAE is {v} eV/Å", 1e-3),
    ("parity", "r2", None, "Predictions track DFT with R² = {v}", 1.0),
    ("parity", "r2", None, "The model explains {v}% of the variance (R²)", 100.0),
    ("band_dos", "band_gap", None, "CsPbI3 has a direct band gap of {v} eV at R", 1.0),
    ("band_dos", "band_gap", None, "A {v} meV gap opens at R", 1000.0),
    ("xrd", "r_wp", None, "The refinement converges with Rwp = {v}%", 1.0),
    ("cv", "e_half", "Co-doped NiOOH", "Co-doped NiOOH keeps E½ at {v} V vs RHE", 1.0),
    ("cv", "delta_e_p", "Co-doped NiOOH", "Co doping narrows ΔEp of Co-doped NiOOH to {v} mV", 1.0),
    ("cv", "delta_e_p", "Co-doped NiOOH", "Co-doped NiOOH shows a peak separation of {v} V", 1e-3),
    ("nyquist", "r_ct", "Co-doped NiOOH", "Co-doped NiOOH has an Rct of only {v} Ω cm²", 1.0),
    ("nyquist", "rct_change", "Co-doped NiOOH vs Bare Ni foam", "Co doping cuts Rct by {v}%", -1.0),
    ("isotherm", "bet_area", "MOF-5", "MOF-5 reaches a BET area of {v} m² g⁻¹", 1.0),
    ("arrhenius", "activation_energy", "LGPS", "LGPS conducts with an activation energy of just {v} eV", 1.0),
    ("arrhenius", "activation_energy", "LGPS", "LGPS has an Ea of {v} meV", 1000.0),
    ("convex_hull", "energy_above_hull", "LiSi", "LiSi sits {v} meV/atom above the hull", 1.0),
    ("convex_hull", "energy_above_hull", "LiSi", "LiSi sits {v} eV/atom above the hull", 1e-3),
    ("micrograph", "d_spacing", "lowest-order FFT spot", "HRTEM shows a d-spacing of {v} nm", 1.0),
    ("micrograph", "d_spacing", "lowest-order FFT spot", "The fringes give a d-spacing of {v} Å", 10.0),
    ("xps", "doublet_splitting", "Ti⁴⁺ 2p", "The Ti 2p doublet is split by {v} eV", 1.0),
    ("reaction_profile", "overpotential", "Ni–Fe–N6", "Ni–Fe–N6 needs an overpotential of only {v} V", 1.0),
    ("volcano", "volcano_apex", None, "The volcano apex sits at {v} eV", 1.0),
    ("crystal", "cell_a", None, "The SrTiO3 lattice parameter is {v} Å", 1.0),
    ("crystal", "mean_bond_length", "Ti–O", "The mean Ti–O bond length is {v} Å", 1.0),
]


#: Paraphrases: for every kind with a numeric main quantity, two sentences that do not reuse
#: the quantity's label (other word order, synonyms, or the item named and the quantity only
#: implied). Written before the binding was extended to read them; kept as written.
#: (kind, quantity, item or None, template with {v}, factor from the fact's unit to the template's)
PARAPHRASES: list[tuple[str, str, str | None, str, float]] = [
    ("arrhenius", "activation_energy", "LGPS", "Ion hopping in LGPS costs only {v} eV", 1.0),
    ("arrhenius", "activation_energy", "LGPS", "LGPS shows the shallowest Arrhenius slope, a barrier of {v} eV", 1.0),
    ("arrhenius", "conductivity", "LGPS", "At room temperature LGPS conducts Li⁺ at {v} mS cm⁻¹", 1.0),
    ("arrhenius", "conductivity", "LGPS", "LGPS leads with σ = {v} mS cm⁻¹", 1.0),
    ("ashby", "extreme", "Ceramics", "The stiffest ceramics reach {v} GPa", 1.0),
    ("ashby", "extreme", "Ceramics", "Ceramics top the modulus axis at {v} GPa", 1.0),
    ("band_dos", "band_gap", None, "The conduction band sits {v} eV above the valence band at R", 1.0),
    ("band_dos", "band_gap", None, "CsPbI3 is a semiconductor with a {v} eV bandgap", 1.0),
    ("chem_space", "pareto_front", None, "Only {v} compositions are Pareto-optimal", 1.0),
    ("chem_space", "candidates", None, "We screened {v} compositions", 1.0),
    ("convex_hull", "energy_above_hull", "LiSi", "LiSi is metastable by {v} meV/atom", 1.0),
    ("convex_hull", "energy_above_hull", "LiSi", "LiSi would decompose, releasing {v} meV per atom", 1.0),
    ("convex_hull", "formation_energy", "Li15Si4", "Li15Si4 is the deepest phase at {v} eV/atom", 1.0),
    ("convex_hull", "formation_energy", "Li15Si4", "Forming Li15Si4 from the elements releases {v} eV/atom", -1.0),
    ("crystal", "cell_a", None, "SrTiO3 has a cubic cell edge of {v} Å", 1.0),
    ("crystal", "cell_a", None, "The perovskite cell measures {v} Å on a side", 1.0),
    ("crystal", "mean_bond_length", "Ti–O", "Ti–O distances average {v} Å", 1.0),
    ("crystal", "mean_bond_length", "Ti–O", "Ti sits in octahedra with a mean Ti–O distance of {v} Å", 1.0),
    ("cv", "e_half", "Co-doped NiOOH", "The Co-doped NiOOH redox couple is centred at {v} V vs RHE", 1.0),
    ("cv", "e_half", "Co-doped NiOOH", "Co-doped NiOOH switches at a midpoint potential of {v} V vs RHE", 1.0),
    ("cv", "delta_e_p", "Co-doped NiOOH", "Co-doped NiOOH oxidises and reduces just {v} mV apart", 1.0),
    ("cv", "delta_e_p", "Co-doped NiOOH", "The Co-doped NiOOH peaks are separated by only {v} mV", 1.0),
    ("cycling", "capacity_retention", "Coated NMC811, cycle 300", "Coated NMC811 keeps {v}% of its capacity after 300 cycles", 1.0),
    ("cycling", "capacity_retention", "Coated NMC811, cycle 300", "After 300 cycles the coated NMC811 retains {v}%", 1.0),
    ("cycling", "discharge_capacity", "Coated NMC811, cycle 300", "After 300 cycles the coated NMC811 still delivers {v} mAh g⁻¹", 1.0),
    ("cycling", "discharge_capacity", "Coated NMC811, cycle 300", "Coated NMC811 gives {v} mAh g⁻¹ at cycle 300", 1.0),
    ("dqdv", "dqdv_peak", "charge, cycle 1", "On the first charge the main redox peak appears at {v} V vs Li/Li⁺", 1.0),
    ("dqdv", "dqdv_peak", "charge, cycle 1", "The first-charge H1–M transition shows up at {v} V vs Li/Li⁺", 1.0),
    ("gcd", "discharge_capacity", "cycle 1", "The first discharge delivers {v} mAh g⁻¹", 1.0),
    ("gcd", "discharge_capacity", "cycle 1", "Cycle 1 gives back {v} mAh g⁻¹ on discharge", 1.0),
    ("gcd", "coulombic_efficiency", "cycle 1", "Only {v}% of the first charge comes back on discharge", 1.0),
    ("gcd", "coulombic_efficiency", "cycle 1", "The first cycle runs at {v}% efficiency", 1.0),
    ("isotherm", "bet_area", "MOF-5", "MOF-5 exposes {v} m² of surface per gram", 1.0),
    ("isotherm", "bet_area", "MOF-5", "MOF-5 has {v} m² g⁻¹ of accessible surface", 1.0),
    ("isotherm", "uptake", "MOF-5", "MOF-5 adsorbs {v} cm³ g⁻¹ of N2 near saturation", 1.0),
    ("isotherm", "uptake", "MOF-5", "Near p/p0 = 1 MOF-5 holds {v} cm³ g⁻¹ of nitrogen", 1.0),
    ("lsv", "overpotential", "NiFe-LDH", "NiFe-LDH needs {v} mV of extra driving force", 1.0),
    ("lsv", "overpotential", "NiFe-LDH", "NiFe-LDH drives water oxidation with η = {v} mV", 1.0),
    ("micrograph", "d_spacing", "lowest-order FFT spot", "The lattice fringes repeat every {v} nm", 1.0),
    ("micrograph", "d_spacing", "lowest-order FFT spot", "Fringes {v} nm apart resolve the (100) planes", 1.0),
    ("molecule", "molar_mass", None, "Alanine weighs {v} g/mol", 1.0),
    ("molecule", "molar_mass", None, "The molecule has a mass of {v} g mol⁻¹", 1.0),
    ("molecule3d", "molar_mass", None, "Benzene weighs {v} g/mol", 1.0),
    ("molecule3d", "molar_mass", None, "At {v} g mol⁻¹ benzene is the lightest aromatic", 1.0),
    ("nyquist", "r_ct", "Co-doped NiOOH", "Charge transfer on Co-doped NiOOH costs only {v} Ω cm²", 1.0),
    ("nyquist", "r_ct", "Co-doped NiOOH", "The Co-doped NiOOH semicircle spans just {v} Ω cm²", 1.0),
    ("operando_contour", "peak_shift", None, "The tracked reflection moves {v}° on charging", -1.0),
    ("operando_contour", "peak_shift", None, "During delithiation the peak drifts by {v}° to lower angle", -1.0),
    ("parity", "mae", None, "Forces are off by {v} meV/Å on average", 1.0),
    ("parity", "mae", None, "The MLIP's typical force error is {v} meV/Å", 1.0),
    ("periodic_table", "maximum", "Os", "Os is the stiffest element at {v} GPa", 1.0),
    ("periodic_table", "maximum", "Os", "Os tops the map with a bulk modulus of {v} GPa", 1.0),
    ("rate_capability", "rate_capacity", "Porous graphite at 5C", "At 5C porous graphite still stores {v} mAh g⁻¹", 1.0),
    ("rate_capability", "rate_capacity", "Porous graphite at 5C", "Porous graphite delivers {v} mAh g⁻¹ at 5C", 1.0),
    ("rate_capability", "high_rate_retention", "Porous graphite", "Porous graphite keeps {v}% of its low-rate capacity at the top rate", 1.0),
    ("rate_capability", "high_rate_retention", "Porous graphite", "At the fastest rate porous graphite retains {v}%", 1.0),
    ("reaction_profile", "overpotential", "Ni–Fe–N6", "Ni–Fe–N6 needs only {v} V beyond the equilibrium potential", 1.0),
    ("reaction_profile", "overpotential", "Ni–Fe–N6", "On Ni–Fe–N6 the OER runs with η = {v} V", 1.0),
    ("spectrum", "peak_position", "ν(C=O)", "Pairing moves the carbonyl stretch to {v} cm⁻¹", 1.0),
    ("spectrum", "peak_position", "ν(C=O)", "ν(C=O) appears at {v} cm⁻¹ in the pair", 1.0),
    ("tafel", "tafel_slope", "NiFe-LDH", "NiFe-LDH needs {v} mV more per decade of current", 1.0),
    ("tafel", "tafel_slope", "NiFe-LDH", "NiFe-LDH kinetics give {v} mV dec⁻¹", 1.0),
    ("volcano", "volcano_apex", None, "Activity peaks at a descriptor value of {v} eV", 1.0),
    ("volcano", "volcano_apex", None, "The best catalysts bind with ΔG(O) − ΔG(OH) near {v} eV", 1.0),
    ("xps", "area_fraction", "Ti⁴⁺ 2p", "Ti⁴⁺ makes up {v}% of the surface titanium", 1.0),
    ("xps", "area_fraction", "Ti⁴⁺ 2p", "{v}% of the Ti 2p signal comes from Ti⁴⁺", 1.0),
    ("xps", "peak_position", "Ti⁴⁺ 2p3/2", "The Ti⁴⁺ 2p3/2 line sits at {v} eV", 1.0),
    ("xps", "peak_position", "Ti⁴⁺ 2p3/2", "Ti⁴⁺ 2p3/2 is found at {v} eV binding energy", 1.0),
    ("xrd", "r_wp", None, "The fit leaves a weighted residual of {v}%", 1.0),
    ("xrd", "r_wp", None, "The refined profile matches the data to within {v}% (weighted)", 1.0),
    ("xrd", "strongest_reflection", "(100)", "The (100) reflection is the most intense, at {v}°", 1.0),
    ("xrd", "strongest_reflection", "(100)", "The pattern is dominated by (100) at 2θ = {v}°", 1.0),
    # Round 3: kinds added later (written before the round-3 binding changes, kept as written)
    ("xanes", "edge_shift", "Cu-CHA relative to Cu foil", "The Cu-CHA edge sits {v} eV above Cu foil", 1.0),
    ("xanes", "edge_shift", "Cu-CHA relative to Cu foil", "Relative to Cu foil, the Cu-CHA absorption edge moves up by {v} eV", 1.0),
    ("xanes", "oxidation_state", "Cu-CHA", "Linear interpolation puts the copper in Cu-CHA at an average valence of {v}", 1.0),
    ("xanes", "oxidation_state", "Cu-CHA", "Cu-CHA holds copper at a mean oxidation state of {v}", 1.0),
    ("exafs", "r_peak", "peak 1", "The first coordination shell shows up at {v} Å in |χ(R)|", 1.0),
    ("exafs", "r_peak", "peak 1", "The strongest |χ(R)| feature lies at {v} Å, before phase correction", 1.0),
    ("pattern_stack", "peak_shift", "(110)", "On heating, (110) moves to lower angle by {v}°", -1.0),
    ("pattern_stack", "peak_shift", "(110)", "The (110) reflection drifts {v}° down in 2θ", -1.0),
    ("pattern_stack", "appears_at", "Fe3O4 (311)", "Fe3O4 first appears at {v} °C", 1.0),
    ("pattern_stack", "appears_at", "Fe3O4 (311)", "Magnetite (311) emerges once the furnace reaches {v} °C", 1.0),
    ("eds_map", "area_fraction", "O", "O covers {v}% of the mapped area", 1.0),
    ("eds_map", "area_fraction", "O", "Oxygen-rich pixels make up {v}% of the field", 1.0),
    ("eds_map", "correlation", "Co and O", "The Co and O maps correlate with r = {v}", 1.0),
    ("eds_map", "correlation", "Co and O", "Co tracks O pixel by pixel (correlation {v})", 1.0),
    ("line_profile", "interface_width", "La", "La falls off across {v} nm at the interface", 1.0),
    ("line_profile", "interface_width", "La", "The La/Sr interface is {v} nm wide", 1.0),
    ("line_profile", "plateau_left", "La", "The La-rich side holds {v} at.% La", 1.0),
    ("line_profile", "plateau_left", "La", "Far from the interface, La sits at {v} at.%", 1.0),
    ("phonon", "acoustic_optical_gap", "DFT", "DFT separates acoustic and optical branches by {v} THz", 1.0),
    ("phonon", "acoustic_optical_gap", "DFT", "A {v} THz window opens between acoustic and optical modes in DFT", 1.0),
    ("phonon", "max_imaginary_frequency", "MLIP", "The MLIP produces a soft mode reaching {v} THz imaginary", 1.0),
    ("phonon", "max_imaginary_frequency", "MLIP", "MLIP phonons go unstable, down to {v}i THz", 1.0),
    ("rdf", "first_peak_position", "Li–O (AIMD)", "In AIMD, Li–O neighbours sit at {v} Å", 1.0),
    ("rdf", "first_peak_position", "Li–O (AIMD)", "The first Li–O shell peaks at {v} Å in AIMD", 1.0),
    ("rdf", "coordination_number", "Li–O (AIMD)", "Each Li binds {v} O in AIMD", 1.0),
    ("rdf", "coordination_number", "Li–O (AIMD)", "AIMD gives Li a {v}-fold oxygen shell", 1.0),
    ("msd", "diffusion_coefficient", "Li⁺ 1000 K", "At 1000 K Li⁺ diffuses at {x10} cm² s⁻¹", 1.0),
    ("msd", "diffusion_coefficient", "Li⁺ 1000 K", "Li⁺ at 1000 K has D = {e} cm² s⁻¹", 1.0),
    ("msd", "msd_exponent", "Li⁺ 600 K", "At 600 K Li⁺ motion is diffusive, with a log–log slope of {v}", 1.0),
    ("msd", "msd_exponent", "Li⁺ 600 K", "Even at 600 K the MSD grows as t^{v}", 1.0),
    ("learning_curve", "final_error", "Equivariant", "With the full training set the Equivariant model's error falls to {v} meV/Å", 1.0),
    ("learning_curve", "final_error", "Equivariant", "Trained on everything, Equivariant ends at {v} meV/Å", 1.0),
    ("learning_curve", "data_efficiency_ratio", "Equivariant vs Invariant", "Equivariant is {v}× more data-efficient than Invariant", 1.0),
    ("learning_curve", "data_efficiency_ratio", "Equivariant vs Invariant", "Equivariance cuts the data needed by a factor of {v}", 1.0),
    ("parity_density", "mae", None, "Force errors average {v} meV/Å", 1.0),
    ("parity_density", "mae", None, "Across all forces the mean miss is {v} meV/Å", 1.0),
    ("parity_density", "fraction_beyond_tolerance", "|error| > 100 meV/Å", "Only {v}% of forces miss by more than 100 meV/Å", 1.0),
    ("parity_density", "fraction_beyond_tolerance", "|error| > 100 meV/Å", "Outliers past 100 meV/Å are {v}% of the set", 1.0),
    ("phase_diagram", "invariant_temperature", "eutectic L → α + β", "The eutectic melts at {v} °C", 1.0),
    ("phase_diagram", "invariant_temperature", "eutectic L → α + β", "A and B form a eutectic at {v} °C", 1.0),
    ("phase_diagram", "invariant_composition", "eutectic L → α + β", "The eutectic lies at {v} at% B", 1.0),
    ("phase_diagram", "invariant_composition", "eutectic L → α + β", "Liquid freezes in one step at {v} at% B", 1.0),
]


def natural_claim_cases(entries: list[tuple[str, str, str | None, str, float]] | None = None, tag: str = "natural") -> list[ClaimCase]:
    """The hand-written takeaways of :data:`NATURAL_CLAIMS` (or ``entries``), right and wrong."""
    out: list[ClaimCase] = []
    for kind, quantity, item, template, factor in NATURAL_CLAIMS if entries is None else entries:
        if f"matter.{kind}" not in _MATTER_KINDS:
            continue
        panel = claim_panel(kind)
        fact = next(
            f for f in panel.matter_facts
            if f.quantity == quantity and f.provenance == "computed" and (item is None or mm.chem(f.item or "", "plain") == item)
        )  # fmt: skip
        v = float(fact.value) * factor
        for expect, value in (("confirmed", v), ("mismatch", _wrong(v))):
            text = template.format(v=_fmt3(value), x10=_fmt_x10(value), e=f"{value:.3g}")
            out.append(ClaimCase(f"{tag}:{kind}:{quantity}:{template[:24]}:{expect}", kind, quantity, v, text, expect))  # type: ignore[arg-type]
    return out


def paraphrase_claim_cases() -> list[ClaimCase]:
    """:data:`PARAPHRASES`, right and wrong."""
    return natural_claim_cases(PARAPHRASES, "paraphrase")


def claim_panel(kind: str) -> Any:
    info = _MATTER_KINDS[f"matter.{kind}"]
    return info.builder(**info.example())
