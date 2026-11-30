"""Plate B, file to figure: every number on the plate is derived from two files.

Inputs are the NaCl fixtures in ``tests/fixtures``: ``NaCl.cif`` (rock salt, a = 5.6402 Å,
the standard halite value cited in the file) and ``NaCl_CuKa.xy``, a SYNTHETIC Cu Kα1
powder pattern written by ``make_fixtures.py`` (Gaussian peaks of σ = 0.05° on a linear
background, Poisson noise, seed 7). Nothing is typed by hand:

* the structure panel is drawn from the CIF alone (bonds, polyhedra, view all derived);
* the Bragg ticks come from ``mintmatter.crystallography.bragg_positions`` applied to the
  CIF's cell, its F centring and the wavelength the pattern file states;
* the calculated profile is a whole-pattern pseudo-Voigt profile fit (Pawley-type: one
  cell scale, a zero shift, one width and mixing for all peaks, free peak intensities and
  a quadratic background), fitted here by Levenberg-Marquardt. It is a profile fit, not a
  Rietveld refinement: no atomic positions or structure factors are refined;
* the labelled reflection positions are single-peak fits that know nothing about the cell,
  so the cross-panel rule ``matter_cross_cell_xrd`` compares measured peaks with the cell
  drawn in panel a. ``__main__`` shows it passing, and failing when the cell is scaled.

    .venv/bin/python gallery/plate_b_file_to_figure.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mintmatter as mm
import numpy as np
from mintmatter.crystallography import Reflection, bragg_positions

import mintfig as mint
from mintfig.specs import JOURNALS

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
FIX = HERE.parent / "tests" / "fixtures"
CIF = FIX / "NaCl.cif"
PATTERN = FIX / "NaCl_CuKa.xy"
JOURNAL, COLUMNS = "nature", "double"
PLATE = "plate_b"


# --------------------------------------------------------------------------- #
# Profile fitting (numpy only): pseudo-Voigt peaks, variable projection, LM
# --------------------------------------------------------------------------- #


def pseudo_voigt(x: np.ndarray, fwhm: float, eta: float) -> np.ndarray:
    """Unit-height pseudo-Voigt of full width ``fwhm`` and Lorentzian fraction ``eta``."""
    u = x / fwhm
    return (1.0 - eta) * np.exp(-4.0 * math.log(2.0) * u * u) + eta / (1.0 + 4.0 * u * u)


def _linear_solve(basis: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sw = np.sqrt(w)
    coef, *_ = np.linalg.lstsq(basis * sw[:, None], y * sw, rcond=None)
    return coef, basis @ coef


def _lm(residual: Any, p0: np.ndarray, *, steps: np.ndarray, iters: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """Levenberg-Marquardt on weighted residuals; returns the parameters and the Jacobian."""
    p = np.asarray(p0, float).copy()
    lam = 1e-3
    r = residual(p)
    cost = float(r @ r)

    def jac(q: np.ndarray) -> np.ndarray:
        cols = []
        for i, h in enumerate(steps):
            dq = q.copy()
            dq[i] += h
            cols.append((residual(dq) - residual(q)) / h)
        return np.stack(cols, axis=1)

    jm = jac(p)
    for _ in range(iters):
        a = jm.T @ jm
        g = jm.T @ r
        trial = p - np.linalg.lstsq(a + lam * np.diag(np.diag(a)), g, rcond=None)[0]
        rt = residual(trial)
        ct = float(rt @ rt)
        if ct < cost:
            done = (cost - ct) < 1e-10 * cost
            p, r, cost, lam = trial, rt, ct, lam / 3.0
            jm = jac(p)
            if done:
                break
        else:
            lam *= 4.0
    return p, jm


def profile_fit(tt: np.ndarray, y: np.ndarray, cell: np.ndarray, lam: float, refl: list[Reflection]) -> dict[str, Any]:
    """Whole-pattern fit with peak positions tied to an isotropically scaled cell."""
    w = 1.0 / np.maximum(y, 1.0)
    d0 = np.array([r.d for r in refl])
    t = (tt - tt.mean()) / (tt.max() - tt.min())

    def model(p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        scale, zero, fwhm, eta = p
        pos = np.degrees(2.0 * np.arcsin(lam / (2.0 * d0 * scale))) + zero
        basis = np.column_stack([pseudo_voigt(tt - c, fwhm, min(max(eta, 0.0), 1.0)) for c in pos] + [t**0, t, t * t])
        coef, calc = _linear_solve(basis, y, w)
        return calc, coef, pos

    def residual(p: np.ndarray) -> np.ndarray:
        return (y - model(p)[0]) * np.sqrt(w)

    p, _ = _lm(residual, np.array([1.0, 0.0, 0.12, 0.2]), steps=np.array([1e-6, 1e-4, 1e-4, 1e-3]))
    calc, coef, pos = model(p)
    return {
        "calculated": calc,
        "scale": float(p[0]),
        "zero": float(p[1]),
        "fwhm": float(p[2]),
        "eta": float(min(max(p[3], 0.0), 1.0)),
        "intensities": coef[: len(refl)],
        "positions": pos,
        "n_params": 4 + len(refl) + 3,
    }


def single_peak(tt: np.ndarray, y: np.ndarray, guess: float, fwhm: float, eta: float) -> tuple[float, float]:
    """Centre and its standard error from a free pseudo-Voigt fit in a ±4·FWHM window."""
    win = np.abs(tt - guess) <= 4.0 * fwhm
    x, yy = tt[win], y[win]
    w = 1.0 / np.maximum(yy, 1.0)

    def residual(p: np.ndarray) -> np.ndarray:
        basis = np.column_stack([pseudo_voigt(x - p[0], p[1], eta), np.ones_like(x), x - guess])
        return (yy - _linear_solve(basis, yy, w)[1]) * np.sqrt(w)

    p, jm = _lm(residual, np.array([guess, fwhm]), steps=np.array([1e-5, 1e-5]))
    r = residual(p)
    dof = max(len(x) - 5, 1)
    cov = np.linalg.inv(jm.T @ jm) * float(r @ r) / dof
    return float(p[0]), float(math.sqrt(cov[0, 0]))


# --------------------------------------------------------------------------- #
# The figure
# --------------------------------------------------------------------------- #


def _fact(facts: list[Any], quantity: str, provenance: str = "computed") -> Any:
    return next(f for f in facts if f.quantity == quantity and f.provenance == provenance)


def analyse(cell_scale: float = 1.0) -> dict[str, Any]:
    """Read both files, derive the reflections, fit the pattern. ``cell_scale`` scales the CIF
    cell (and atoms) to make the deliberately inconsistent figure of ``__main__``."""
    st = mm.read(CIF)
    pat = mm.read(PATTERN)
    insp = mm.inspect(CIF)
    tt, y = np.asarray(pat.x, float), np.asarray(pat.y, float)
    lam = float(pat.wavelength)
    cell = np.asarray(st.cell, float)
    refl = bragg_positions(cell, lam, (float(tt[0]), float(tt[-1])), centering=st.spacegroup)
    fit = profile_fit(tt, y, cell, lam, refl)
    peaks = [single_peak(tt, y, float(c), fit["fwhm"], fit["eta"]) for c in fit["positions"]]
    density = next(f for f in insp["facts"] if f["quantity"] == "density")
    z = next(f for f in insp["facts"] if f["quantity"] == "formula_units")
    return {
        "structure": st, "pattern": pat, "tt": tt, "y": y, "lam": lam, "cell": cell, "refl": refl,
        "fit": fit, "peaks": peaks, "density": density, "z": z["value"], "cell_scale": cell_scale,
    }  # fmt: skip


def panels(an: dict[str, Any]) -> tuple[list[Any], dict[str, Any]]:
    st, lam, refl, fit, peaks = an["structure"], an["lam"], an["refl"], an["fit"], an["peaks"]
    k = an["cell_scale"]
    sg = str(st.spacegroup.symbol)
    radiation = f"Cu Kα1, λ = {lam:.4f} Å"
    cargs = (np.asarray(st.cart) * k, list(st.symbols))
    ckw = {"cell": np.asarray(st.cell) * k, "spacegroup": sg}
    cf = mm.crystal(*cargs, **ckw).matter_facts
    a_cif = _fact(cf, "cell_a").value
    crystal = mm.crystal(*cargs, **ckw, title=f"NaCl ({sg}), a = {a_cif:.4f} Å, drawn from the CIF")
    sigma = np.sqrt(np.maximum(an["y"], 1.0))  # counting statistics of the raw counts
    xkw = {
        "two_theta": an["tt"], "intensity": an["y"], "calculated": fit["calculated"], "sigma": sigma, "n_params": fit["n_params"],
        "radiation": radiation, "wavelength": lam,
        "peaks": [(c, r.label) for (c, _), r in zip(peaks, refl)],
        "reference_sticks": [(r.two_theta, 1.0) for r in refl],
        "reference_label": f"NaCl ({sg}) Bragg positions from the CIF cell",
        "phase": "NaCl", "cell": {"a": a_cif * fit["scale"], "b": a_cif * fit["scale"], "c": a_cif * fit["scale"]},
    }  # fmt: skip
    xf = mm.xrd(**xkw).matter_facts
    r_wp, r_p, chi2 = (_fact(xf, q).value for q in ("r_wp", "r_p", "chi2"))
    xrd = mm.xrd(**xkw, title=f"Profile fit: Rwp = {r_wp:.1f}%, χ² = {chi2:.2f}")
    # Single-peak centre minus the Bragg position of the CIF cell, in millidegrees, ±1.96 σ.
    delta = {r.label: round(1e3 * (c - r.two_theta), 1) for (c, _), r in zip(peaks, refl)}
    ci = {r.label: round(1.96e3 * s, 1) for (_, s), r in zip(peaks, refl)}
    worst = max(abs(v) for v in delta.values())
    n_idx = int(_fact(xf, "indexed_reflections").value)
    on_cell = sum(abs(delta[k_]) <= ci[k_] for k_ in delta)
    head = (f"All {n_idx} peak centres match the CIF positions within their 95% CI" if on_cell == len(delta)
            else f"{on_cell} of {len(delta)} peak centres match the CIF positions within their 95% CI")
    forest = mint.forest(
        delta, error=ci, error_label="95% CI", reference=0.0, sort=False, fmt=".1f", title=head,
        label="Single-peak centre − Bragg position from the CIF", unit="m°",
    )  # fmt: skip
    a_fit = a_cif * fit["scale"]
    v_cif = _fact(cf, "cell_volume").value
    dens = an["density"]["value"]
    rows = [
        ["a (Å)", f"{a_cif:.4f}", f"{a_fit:.5f}", "CIF vectors; fit: one cell scale"],
        ["V (Å³)", f"{v_cif:.2f}", f"{v_cif * fit['scale'] ** 3:.2f}", "|det(cell)|"],
        ["Density (g/cm³)", f"{dens:.3f}", f"{dens / fit['scale'] ** 3:.3f}", f"Z = {an['z']} NaCl per cell"],
        ["Zero shift (°)", "–", f"{fit['zero']:.4f}", "fitted 2θ offset"],
        ["Peak FWHM (°)", "–", f"{fit['fwhm']:.4f}", f"pseudo-Voigt, η = {fit['eta']:.2f}"],
        ["Rwp, Rp (%)", "–", f"{r_wp:.2f}, {r_p:.2f}", "weights 1/σ², σ = √counts"],
        ["χ²", "–", f"{chi2:.2f}", f"N − {fit['n_params']} degrees of freedom"],
    ]  # fmt: skip
    table = mint.table(rows, columns=["Quantity", "CIF", "Fit", "Basis"],
                       title="The CIF cell and the pattern's own cell agree")  # fmt: skip
    values = {
        "a_cif": a_cif, "a_fit": a_fit, "volume_cif": v_cif, "density": an["density"]["value"],
        "r_wp": r_wp, "r_p": r_p, "chi2": chi2, "n_reflections": n_idx, "worst_mdeg": worst, "on_cell": on_cell,
        "zero": fit["zero"], "fwhm": fit["fwhm"], "eta": fit["eta"],
    }  # fmt: skip
    return [crystal, xrd, forest, table], values


def takeaway(v: dict[str, Any]) -> str:
    return (f"Rock-salt NaCl from two files: all {v['n_reflections']} reflections index to the CIF cell "
            f"(a = {v['a_cif']:.4f} Å) and the profile fit reaches Rwp = {v['r_wp']:.1f}%")  # fmt: skip


SOURCE = ("Structure: NaCl.cif (halite standard cell). Pattern: NaCl_CuKa.xy, synthetic Cu Kα1 data (test fixture). "
          "Pseudo-Voigt profile fit with peak positions tied to one cell: not a Rietveld refinement.")  # fmt: skip
LAYOUT = [["a", "a", "b", "b", "b", "b"], ["c", "c", "c", "d", "d", "d"]]


def render(an: dict[str, Any], mode: str) -> tuple[Any, dict[str, Any]]:
    ps, values = panels(an)
    obj = mm.render(takeaway(values), *ps, journal=JOURNAL, columns=COLUMNS, mode=mode, layout=LAYOUT,
                    source=SOURCE)  # fmt: skip
    return obj, values


def _audit(obj: Any) -> dict[str, Any]:
    return obj.audit() if isinstance(obj, mm.Manuscript) else mm.check_matter(obj)


def _rule(report: dict[str, Any], name: str) -> dict[str, Any]:
    rows = [r for r in report["matter_rules_checked"] if r.get("id") == name]
    status = "failed" if any(r["status"] == "failed" for r in rows) else rows[0]["status"] if rows else "absent"
    msgs = [i["message"] for i in report["issues"] if i.get("rule") == name]
    return {"status": status, "messages": msgs}


def _save_png(obj: Any, path: Path) -> None:
    exp = getattr(obj, "explanation", obj)
    spec = getattr(obj, "spec", None) if isinstance(obj, mm.Manuscript) else exp.spec
    with exp.theme.rc_context(spec):
        obj.fig.savefig(path, dpi=300, facecolor=exp.theme.background)


def build(out_dir: str | Path | None = None) -> dict[str, Any]:
    an = analyse()
    out: dict[str, Any] = {"plate": "B", "journal": JOURNAL, "columns": COLUMNS,
                           "width_mm": JOURNALS[JOURNAL].resolve_width_mm(COLUMNS)}  # fmt: skip
    ship, sizes, blocking, figs = {}, {}, {}, {}
    for mode in ("explain", "manuscript"):
        obj, values = render(an, mode)
        rep = _audit(obj)
        figs[mode] = obj
        ship[mode] = bool(rep["ship"])
        blocking[mode] = [i for i in rep["issues"] if i.get("blocks_ship")]
        fig = obj.fig
        sizes[mode] = [round(fig.get_figwidth() * 25.4, 1), round(fig.get_figheight() * 25.4, 1)]
        out.setdefault("cross_cell_xrd", {})[mode] = _rule(rep, "matter_cross_cell_xrd")
    exp = figs["explain"]
    out.update({
        "ship": ship, "blocking": blocking, "sizes_mm": sizes, "takeaway": exp.takeaway,
        "facts": {k: [f.to_dict() for f in v] for k, v in mm.facts(exp).items()}, "values": values,
    })  # fmt: skip
    if out_dir is not None:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        _save_png(figs["explain"], d / f"{PLATE}_explain.png")
        _save_png(figs["manuscript"], d / f"{PLATE}_manuscript.png")
        bundle = figs["manuscript"].bundle(d / f"{PLATE}_bundle")  # writes spec.json with the figure
        out["paths"] = {"explain": str(d / f"{PLATE}_explain.png"), "manuscript": str(d / f"{PLATE}_manuscript.png"),
                        "bundle": str(Path(bundle.out_dir))}  # fmt: skip
        (d / f"{PLATE}.json").write_text(json.dumps(
            {k: out[k] for k in ("plate", "journal", "columns", "ship", "takeaway", "facts", "sizes_mm")},
            indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")  # fmt: skip
    plt.close("all")
    return out


def main() -> int:
    res = build(OUT)
    v = res["values"]
    print(f"ship: {res['ship']}  sizes (mm): {res['sizes_mm']}")
    print(f"takeaway: {res['takeaway']}")
    print("generating value -> recovered:")
    print(f"  a: 5.6402 Å (fixture generator) -> CIF {v['a_cif']:.4f} Å, profile fit {v['a_fit']:.5f} Å")
    print(f"  peak width: Gaussian σ 0.05° (FWHM {0.05 * 2 * math.sqrt(2 * math.log(2)):.4f}°) -> "
          f"FWHM {v['fwhm']:.4f}°, Lorentzian fraction {v['eta']:.3f}")
    print(f"  zero shift: 0 -> {v['zero']:.4f}°; χ² (Poisson noise, expect ~1) -> {v['chi2']:.3f}")
    for mode, r in res["cross_cell_xrd"].items():
        print(f"matter_cross_cell_xrd ({mode}): {r['status']}")
    # The same figure with the structure's cell scaled by 3%: the measured peaks no longer
    # index to the cell drawn in panel a.
    bad = analyse(cell_scale=1.03)
    obj, _ = render(bad, "explain")
    rep = mm.check_matter(obj)
    r = _rule(rep, "matter_cross_cell_xrd")
    print(f"cell scaled by 1.03: matter_cross_cell_xrd {r['status']}, ship {rep['ship']}")
    for msg in r["messages"][:3]:
        print("   ", msg)
    for p in res.get("paths", {}).values():
        print(p)
    plt.close("all")
    return 0


if __name__ == "__main__":
    sys.exit(main())
