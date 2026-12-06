"""Plate O: four physics measurements, each read off its own marks, plus a posterior card.

Pattern: a finding-per-panel plate. Use it when one figure gathers independent
measurements that share no single number: the headline says what the plate shows, each
panel title states that panel's computed finding, the measure lines stay one line, and the
detail moves to the caption. The dark card shows the corner plot carrying one result.

All data are SYNTHETIC, from fixed-seed physical models defined below (ARPES Shockley
state, tanh M(H) loop, diphoton spectrum with a 125 GeV resonance, a dephasing qubit, a
Planck-like Gaussian posterior). Every number in a title or headline is read back from the
panel's computed facts. Run from the mintmatter repo root:

    python gallery/plate_o_physics.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mintmatter as mm
import numpy as np

PATTERN = "finding-per-panel plate"
HERE = Path(__file__).resolve().parent
OUT = HERE / "output" / "plate_o_physics"

PLATE_TAKEAWAY = "Four physics measurements, each with its key number marked on the data"
SOURCE_PRL = "Synthetic data from fixed-seed physical models (Plate O script); no measured data shown"
N_DRAWS = 20_000
SOURCE_CORNER = f"Synthetic {N_DRAWS:,}-draw Planck-like Gaussian chain; smoothed-histogram contours"


def fact(panel: Any, quantity: str, item: str | None = None) -> float:
    """A computed fact of ``panel`` (the number a title may quote)."""
    return float(next(f.value for f in panel.matter_facts if f.quantity == quantity and item in (None, f.item)))


def titled(kind: Any, args: dict[str, Any], title: Any) -> Any:
    """Build a panel, then build it again with a title written from its own facts."""
    return kind(**args, title=title(kind(**args)))


def prl_panels() -> list[Any]:
    # (a) ARPES: Shockley-like surface state E(k) = E0 + a k², Lorentzian width, Fermi cutoff.
    k, e = np.linspace(-0.35, 0.35, 71), np.linspace(-0.65, 0.15, 65)
    kk, ee = np.meshgrid(k, e)
    z = 1.0 / ((ee - (-0.45 + 7.5 * kk**2)) ** 2 + 0.045**2) / (1.0 + np.exp(ee / 0.025))
    z = z + 4.0 * np.exp(-(((ee + 0.55) / 0.4) ** 2))
    arpes = titled(mm.arpes, {"k": k.round(4), "energy": e.round(4), "intensity": (z / z.max()).round(4),
                              "k_label": "k_∥", "edc_k": 0.0, "mdc_e": -0.05},
                   lambda p: f"The surface band bottoms out {fact(p, 'bandwidth'):.2f} eV below the Fermi level")

    # (b) Ferromagnet: tanh branches with Ms = 3.2 μB/f.u., Hc = 0.45 T, switching width 0.3 T.
    h_dn, h_up = np.linspace(1.6, -1.6, 121), np.linspace(-1.6, 1.6, 121)[1:]
    loop = {"field": np.r_[h_dn, h_up].round(4),
            "polarization": np.r_[3.2 * np.tanh((h_dn + 0.45) / 0.3), 3.2 * np.tanh((h_up - 0.45) / 0.3)].round(4)}
    hyst = titled(mm.hysteresis, loop,
                  lambda p: f"Magnetisation reverses at a coercive field of {fact(p, 'coercivity'):.2f} T")

    # (c) Diphoton spectrum: two falling backgrounds and a 125.1 GeV resonance (σ = 1.7 GeV).
    edges = np.linspace(105.0, 160.0, 23)
    mid = 0.5 * (edges[:-1] + edges[1:])
    comps = {
        "γγ continuum": 160.0 * np.exp(-(mid - 105.0) / 28.0),
        "γ+jet": 60.0 * np.exp(-(mid - 105.0) / 36.0),
        "H → γγ signal": 70.0 * np.exp(-0.5 * ((mid - 125.1) / 1.7) ** 2),
    }
    counts = np.random.default_rng(7).poisson(sum(comps.values())).astype(float)
    hist = titled(mm.hist_ratio, {"bin_edges": edges, "data_counts": counts,
                                  "model_components": {n: c.round(2) for n, c in comps.items()},
                                  "x_label": "m_{γγ}", "y_unit": "Events"},
                  lambda p: "Falling background plus a 125 GeV signal fits the data")

    # (d) Qubit: π/2 pulse |0⟩ → |+⟩, then free precession with T2 = 2.2 and T1 = 9 (units of 1/ω).
    th = np.linspace(0.0, np.pi / 2, 16)
    t = np.linspace(0.0, 1.6, 110)[1:]
    perp, rz = np.exp(-t / 2.2), 1.0 - np.exp(-t / 9.0)
    path = np.r_[np.c_[np.sin(th), 0 * th, np.cos(th)], np.c_[perp * np.cos(2 * np.pi * t), perp * np.sin(2 * np.pi * t), rz]]
    bloch = titled(mm.bloch, {"trajectory": path.round(4), "elev": 28.0, "azim": -60.0, "readout": "radius"},
                   lambda p: f"Dephasing shrinks the Bloch vector to |r| = {fact(p, 'bloch_radius'):.2f}")
    return [arpes, hyst, hist, bloch]


def caption_notes(panels: list[Any]) -> dict[str, str]:
    """Per-panel legend: the one-line header plus what the figure leaves to the caption."""
    _, b, c, d = panels
    chi = c.matter_data
    extra = {
        "a": "Model E(k) = −0.45 + 7.5k² eV, 45 meV Lorentzian width, 290 K Fermi cutoff; "
        "EDC at k∥ = 0 Å⁻¹ (right), MDC at E − EF = −0.05 eV (top)",
        "b": f"Ms = {fact(b, 'saturation'):.2f} μB f.u.⁻¹ (half peak-to-peak), Mr = {fact(b, 'remanence'):.2f} "
        f"μB f.u.⁻¹ at H = 0, Hc = {fact(b, 'coercivity'):.2f} T at M = 0; loop area {fact(b, 'hysteresis_loss'):.2f} μB f.u.⁻¹ T",
        "c": "γ+jet includes dijet events with jets misidentified as photons; "
        f"Garwood 68% Poisson intervals; pulls use σ = √model; χ² = {chi['chi2']:.1f} over "
        f"{chi['ndf']} bins; largest pull {fact(c, 'max_pull'):.1f}σ",
        "d": f"Final state purity Tr(ρ²) = {fact(d, 'purity'):.3f}, |r| = {fact(d, 'bloch_radius'):.3f}, "
        f"polar angle θ = {fact(d, 'theta_deg'):.1f}°",
    }
    return {key: f"{mm.panel_legend(p)}. {extra[key]}" for key, p in zip("abcd", panels, strict=True)}


def corner_panel() -> Any:
    cov = [[0.25, -0.0028, 0.0012], [-0.0028, 0.000049, -0.000018], [0.0012, -0.000018, 0.000036]]
    draws = np.random.default_rng(42).multivariate_normal([67.4, 0.315, 0.811], cov, size=N_DRAWS)
    args = {"samples": draws.round(4), "param_names": ["H_0", "Ω_m", "σ_8"], "truths": [67.4, 0.315, 0.811],
            "units": ["km s^-1 Mpc^-1", "", ""], "bins": 36, "smooth": 1.2}
    return titled(mm.corner, args, lambda p: f"H₀ and matter density trade off, r = {fact(p, 'strongest_correlation'):.2f}")


def _ship(rep: dict[str, Any], label: str) -> None:
    bad = [i for i in rep["issues"] if i.get("rule") == "claim_number_mismatch"]
    assert not bad and rep["ship"], f"{label} does not ship: {rep['issues']}"


def _save_png(obj: Any, path: Path, *, dpi: int) -> None:
    exp = getattr(obj, "explanation", obj)
    with exp.theme.rc_context(obj.spec):
        obj.fig.savefig(path, dpi=dpi, facecolor=exp.theme.background)


def build(out_dir: str | Path = OUT) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    panels = prl_panels()
    common = {"journal": "prl", "columns": "double", "layout": [["a", "b"], ["c", "d"]], "source": SOURCE_PRL}
    explain = mm.render(PLATE_TAKEAWAY, *panels, mode="explain", **common)
    manuscript = mm.render(PLATE_TAKEAWAY, *panels, mode="manuscript", **common)
    reports = {"prl_explain": mm.check_matter(explain), "prl_manuscript": manuscript.audit()}

    cp = corner_panel()
    h0, h0_err = fact(cp, "posterior_median", "H0"), fact(cp, "posterior_uncertainty", "H0")
    corner = mm.render(f"The chain constrains H₀ to {h0:.1f} ± {h0_err:.1f} km/s/Mpc", cp,
                       width=115.0, style="obsidian", source=SOURCE_CORNER)
    reports["corner_obsidian"] = mm.check_matter(corner)
    for label, rep in reports.items():
        _ship(rep, label)

    paths = {"prl_explain": out / "plate_o_prl_explain.png", "prl_manuscript": out / "plate_o_prl_manuscript.png",
             "corner_obsidian": out / "plate_o_corner_obsidian.png"}
    _save_png(explain, paths["prl_explain"], dpi=300)
    _save_png(manuscript, paths["prl_manuscript"], dpi=300)
    _save_png(corner, paths["corner_obsidian"], dpi=240)
    for key, exp in (("prl_explain", explain), ("corner_obsidian", corner)):
        paths[key].with_suffix(".spec.json").write_text(json.dumps(exp.to_spec(), indent=2, ensure_ascii=False) + "\n", "utf-8")
    caption = mm.caption_for(manuscript.explanation, manuscript.spec, legend_keys="paren", notes=caption_notes(panels))
    (out / "caption.txt").write_text(caption.strip() + "\n", encoding="utf-8")

    figs = {"prl_explain": explain, "prl_manuscript": manuscript, "corner_obsidian": corner}
    summary = {"plate": "O", "pattern": PATTERN}
    for key, obj in figs.items():
        summary[key] = {"path": str(paths[key]), "ship": reports[key]["ship"], "issues": reports[key]["issues"],
                        "size_mm": [round(obj.width_mm, 1), round(obj.height_mm, 1)]}
    plt.close("all")
    return summary


def main() -> int:
    print(json.dumps(build(OUT), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
