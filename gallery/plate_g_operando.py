"""Plate G, operando catalysis: one FeN4 site, four techniques that agree.

A single-site FeN4 oxygen-reduction catalyst, modelled as an iron porphine cluster
(Fe–N 2.00 Å, N–Cα 1.38 Å, Cα–Cβ 1.44 Å, Cα–Cmeso 1.38 Å; D4h), examined under reaction
conditions. All data are SYNTHETIC, generated below from one model with a fixed seed, so the
panels must agree with each other and with the generating values:

* Fe K-edge XANES: every trace is the same line shape (arctan step, white line, damped
  post-edge wiggle, 1s→3d pre-edge peak) placed at E0 = 7112.0 eV + 3.6 eV per unit of
  formal oxidation state (white line 0.06 + 0.09 × state), on a sloping pre-edge
  background with an edge step of 1.4; references Fe foil (0), FeO (+2), Fe2O3 (+3); the
  catalyst is Fe(+2.1) at 0.30 V and Fe(+2.6) at 0.90 V vs. RHE; noise σ = 0.004;
* Fe K-edge EXAFS: single-scattering χ(k) summed over every atom of the drawn structure
  within 4.5 Å of Fe (σ² 0.0055 Å² for N, 0.0080 Å² for C), S0² = 0.85, mean free path
  8 Å, phase 2k(R − 0.40 Å) + 0.3; noise σ = 0.003. The first shell is fitted in this
  script (N, R, σ² over R + ΔR = 1.0–2.1 Å, same theoretical amplitude and phase), and
  the panel computes the fit's R-factor;
* the free-energy profile of the 4e⁻ ORR from a computational-hydrogen-electrode model with
  step free energies at U = 0 of −0.88, −1.55, −1.69 and −0.80 eV.

    .venv/bin/python gallery/plate_g_operando.py

Writes, under ``gallery/output/``: ``plate_g_operando.png`` (explain, JACS double column),
``plate_g_operando_manuscript.png``, ``plate_g_bundle/`` and ``plate_g.json``.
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

from mintfig.specs import JOURNALS

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
JOURNAL, COLUMNS = "acs", "double"
SEED = 20261130

# --- generating parameters ---------------------------------------------------------------
R_FEN = 2.00  # Å, Fe–N in the drawn site; the EXAFS is computed from the same coordinates
E0_FOIL, EV_PER_OX = 7112.0, 3.6
OX = {"Fe foil": 0.0, "FeO": 2.0, "Fe2O3": 3.0, "FeN4, 0.30 V": 2.1, "FeN4, 0.90 V": 2.6}
SIGMA2 = {"N": 0.0055, "C": 0.0080, "H": 0.0120}
AMP = {"N": 1.0, "C": 0.9, "H": 0.0}  # H scatters too weakly to count
S02, MFP, PHASE_A, PHASE_0 = 0.85, 8.0, 0.40, 0.3
K_WINDOW, DK, K_WEIGHT = (3.0, 11.5), 1.0, 2
FIT_WINDOW = (1.0, 2.1)
LAYOUT = [["a", "a", "a", "b", "b", "b"], ["c", "c", "d", "d", "d", "d"]]
DG_U0 = (-0.88, -1.55, -1.69, -0.80)  # eV per step, O2 → *OOH → *O → *OH → H2O at U = 0
U_RHE, U_EQ = 1.23, 1.23


# --------------------------------------------------------------------------- #
# The site
# --------------------------------------------------------------------------- #


def fe_porphine(r_fen: float = R_FEN) -> tuple[list[list[float]], list[str]]:
    """Planar iron porphine (FeC20N4H12) with Fe–N = ``r_fen``; idealised D4h geometry
    (Cα–N–Cα 106°, N–Cα 1.38 Å, Cα–Cβ 1.44 Å, Cβ–Cβ 1.35 Å, Cα–Cmeso 1.38 Å, C–H 1.08 Å)."""
    half = math.radians(53.0)
    ca = np.array([r_fen + 1.38 * math.cos(half), 1.38 * math.sin(half)])
    cb = np.array([ca[0] + math.sqrt(1.44**2 - (ca[1] - 0.675) ** 2), 0.675])
    ring = (np.array([r_fen, 0.0]) + 2 * ca * [1, 0] + 2 * cb * [1, 0]) / 5  # pyrrole centre (on the axis)
    hb = cb + 1.08 * (cb - ring) / np.linalg.norm(cb - ring)
    # Meso carbon on the diagonal, 1.38 Å from Cα of this pyrrole and of the next one.
    p, q = ca
    t = 0.5 * ((p + q) + math.sqrt((p + q) ** 2 - 2 * (p**2 + q**2 - 1.38**2)))
    meso = np.array([t, t])
    hm = meso + 1.08 * meso / np.linalg.norm(meso)
    pts: list[tuple[str, np.ndarray]] = [("Fe", np.zeros(2))]
    for ang in (0.0, 90.0, 180.0, 270.0):
        c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        rot = np.array([[c, -s], [s, c]])
        pts.append(("N", rot @ np.array([r_fen, 0.0])))
        for sign in (1.0, -1.0):
            flip = np.array([1.0, sign])
            pts += [("C", rot @ (ca * flip)), ("C", rot @ (cb * flip)), ("H", rot @ (hb * flip))]
        pts += [("C", rot @ meso), ("H", rot @ hm)]
    coords = [[round(float(v[0]), 4), round(float(v[1]), 4), 0.0] for _s, v in pts]
    return coords, [s for s, _v in pts]


# --------------------------------------------------------------------------- #
# Synthetic spectra
# --------------------------------------------------------------------------- #


def xanes_trace(e: np.ndarray, ox: float, rng: np.random.Generator) -> np.ndarray:
    """Raw μ(E): background line + 1.4 × (normalised edge at E0(ox)) + noise."""
    e0 = E0_FOIL + EV_PER_OX * ox
    u = e - e0
    norm = 0.5 + np.arctan(u / 1.2) / math.pi
    norm += (0.06 + 0.09 * ox) * np.exp(-0.5 * ((u - 9.0) / 4.0) ** 2)  # white line grows with ox
    norm += 0.05 * np.sin((u - 18.0) / 7.0) * np.exp(-np.clip(u - 18.0, 0, None) / 30.0) * (u > 18.0)
    norm += (0.02 + 0.03 * ox / 3.0) * np.exp(-0.5 * ((e - (e0 - 8.5)) / 1.0) ** 2) * (ox > 0)
    background = 0.25 - 0.0008 * (e - 7050.0)
    return background + 1.4 * norm + rng.normal(0.0, 0.004, e.size)


def chi_k(k: np.ndarray, paths: list[tuple[float, float, float, float]]) -> np.ndarray:
    """Single-scattering EXAFS: Σ N S0² A f(k)/(kR²) e^(−2k²σ²) e^(−2R/λ) sin(2k(R − a) + φ)."""
    f = 0.9 * np.exp(-(((k - 5.5) / 6.5) ** 2)) + 0.15
    out = np.zeros_like(k)
    for n, r, s2, amp in paths:
        out += n * S02 * amp * f / (k * r**2) * np.exp(-2 * k**2 * s2) * math.exp(-2 * r / MFP) * np.sin(2 * k * (r - PHASE_A) + PHASE_0)
    return out


#: Bond cut-offs (Å) for the porphine: C–C and C–N up to 1.6, C–H up to 1.2, Fe–N up to 2.3.
_BOND_MAX = {frozenset({"C"}): 1.6, frozenset({"C", "N"}): 1.6, frozenset({"C", "H"}): 1.2, frozenset({"Fe", "N"}): 2.3}


def site_bonds(coords: list[list[float]], symbols: list[str]) -> list[tuple[int, int]]:
    """Every bond of the site, Fe–N included. Passed explicitly because the derived bonds of a
    polyhedral drawing leave out centre–ligand contacts, and ``matter_cross_exafs_bond`` reads
    the drawn bonds."""
    xyz = np.asarray(coords)
    out = []
    for i in range(len(symbols)):
        for j in range(i + 1, len(symbols)):
            cut = _BOND_MAX.get(frozenset({symbols[i], symbols[j]}))
            if cut is not None and float(np.linalg.norm(xyz[i] - xyz[j])) <= cut:
                out.append((i, j))
    return out


def structure_paths(coords: list[list[float]], symbols: list[str], r_max: float = 4.5) -> list[tuple[float, float, float, float]]:
    """(N, R, σ², amplitude) per neighbour shell of the central Fe, from the coordinates."""
    xyz = np.asarray(coords)
    fe = xyz[symbols.index("Fe")]
    shells: dict[tuple[str, float], int] = {}
    for s, p in zip(symbols, xyz, strict=True):
        r = float(np.linalg.norm(p - fe))
        if s == "Fe" or r > r_max or AMP[s] == 0.0:
            continue
        key = (s, round(r, 3))
        shells[key] = shells.get(key, 0) + 1
    return [(float(n), r, SIGMA2[s], AMP[s]) for (s, r), n in sorted(shells.items(), key=lambda kv: kv[0][1])]


def _ft(k: np.ndarray, chi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """kⁿχ(k) → χ(R) with a Hanning-sill window (the convention the exafs panel states)."""
    step, nfft = 0.05, 2048
    kg = np.arange(0.0, K_WINDOW[1] + 0.5 * step, step)
    cg = np.interp(kg, k, chi, left=0.0, right=0.0)
    w = np.zeros_like(kg)
    lo, hi = K_WINDOW
    up = (kg >= lo) & (kg < lo + DK)
    flat = (kg >= lo + DK) & (kg <= hi - DK)
    down = (kg > hi - DK) & (kg <= hi)
    w[up] = np.sin(0.5 * math.pi * (kg[up] - lo) / DK) ** 2
    w[flat] = 1.0
    w[down] = np.cos(0.5 * math.pi * (kg[down] - (hi - DK)) / DK) ** 2
    buf = np.zeros(nfft, dtype=complex)
    buf[: kg.size] = cg * kg**K_WEIGHT * w
    out = (step / math.sqrt(math.pi)) * np.fft.ifft(buf)[: nfft // 2] * nfft
    return math.pi / (step * nfft) * np.arange(nfft // 2), out


def fit_first_shell(k: np.ndarray, chi: np.ndarray) -> dict[str, float]:
    """Least squares of one Fe–N path to χ(R) (real and imaginary parts) over FIT_WINDOW:
    grid over R and σ², N linear at each grid point, then a finer grid around the best."""
    r, data = _ft(k, chi)
    sel = (r >= FIT_WINDOW[0]) & (r <= FIT_WINDOW[1])
    y = np.concatenate([data[sel].real, data[sel].imag])

    def search(rs: np.ndarray, ss: np.ndarray) -> tuple[float, float, float, float]:
        best = (math.inf, 0.0, 0.0, 0.0)
        for rr in rs:
            for s2 in ss:
                _, b = _ft(k, chi_k(k, [(1.0, rr, s2, AMP["N"])]))
                x = np.concatenate([b[sel].real, b[sel].imag])
                n = float(x @ y / (x @ x))
                sse = float(np.sum((y - n * x) ** 2))
                if sse < best[0]:
                    best = (sse, n, float(rr), float(s2))
        return best

    _, n, rr, s2 = search(np.arange(1.80, 2.20, 0.01), np.arange(0.002, 0.012, 0.0005))
    _, n, rr, s2 = search(np.arange(rr - 0.01, rr + 0.0101, 0.001), np.arange(max(s2 - 0.0005, 0.001), s2 + 0.00051, 0.0001))
    return {"n": n, "r": rr, "sigma2": s2}


# --------------------------------------------------------------------------- #
# The plate
# --------------------------------------------------------------------------- #


def make_data() -> dict[str, Any]:
    rng = np.random.default_rng(SEED)
    coords, symbols = fe_porphine()
    e = np.round(np.arange(7060.0, 7200.0 + 1e-9, 0.3), 2)
    traces = {name: np.round(xanes_trace(e, ox, rng), 5) for name, ox in OX.items()}
    k = np.round(np.arange(1.0, 13.0 + 1e-9, 0.05), 3)
    paths = structure_paths(coords, symbols)
    chi = np.round(chi_k(k, paths) + rng.normal(0.0, 0.003, k.size), 6)
    fit = fit_first_shell(k, chi)
    chi_fit = np.round(chi_k(k, [(fit["n"], fit["r"], fit["sigma2"], AMP["N"])]), 6)
    g = [0.0]
    for dg in DG_U0:
        g.append(g[-1] + dg + U_RHE)  # each step transfers one (H+ + e-): ΔG(U) = ΔG(0) + eU
    return {"coords": coords, "symbols": symbols, "energy": e, "traces": traces, "k": k, "chi": chi,
            "fit": fit, "chi_fit": chi_fit, "paths": paths, "profile": [round(v, 3) for v in g]}  # fmt: skip


def panels(d: dict[str, Any], *, titles: dict[str, str] | None = None, callout: str | None = None) -> list[Any]:
    t = titles or {}
    e, tr = d["energy"].tolist(), d["traces"]
    refs = {name: [e, tr[name].tolist(), OX[name]] for name in ("Fe foil", "FeO", "Fe2O3")}
    refs["FeN4, 0.30 V"] = [e, tr["FeN4, 0.30 V"].tolist()]  # no stated oxidation state: measured, not a standard
    a = mm.xanes(e, tr["FeN4, 0.90 V"].tolist(), sample="FeN4, 0.90 V", references=refs, edge="Fe K-edge",
                 pre_edge=(7065.0, 7095.0), post_edge=(7150.0, 7195.0), xlim=(7095.0, 7160.0),
                 title=t.get("a", "Fe K-edge XANES"))  # fmt: skip
    f = d["fit"]
    b = mm.exafs(d["k"].tolist(), d["chi"].tolist(), space="r", k_weight=K_WEIGHT, k_window=K_WINDOW, dk=DK,
                 fit=d["chi_fit"].tolist(), fit_window=FIT_WINDOW, phase_corrected=False, r_max=5.0,
                 shells=[{"path": "Fe–N", "n": round(f["n"], 2), "r": round(f["r"], 3), "sigma2": round(f["sigma2"], 4)}],
                 edge="Fe K-edge", title=t.get("b", "Fe K-edge EXAFS"))  # fmt: skip
    c = mm.crystal(d["coords"], d["symbols"], polyhedra="Fe", bonds=site_bonds(d["coords"], d["symbols"]),
                   formula_box=callout, title=t.get("c", "FeN4 site"))  # fmt: skip
    steps = ["* + O2", "*OOH", "*O", "*OH", "* + H2O"]
    e_ = mm.reaction_profile(steps, {"FeN4": d["profile"]}, conditions=f"ORR at U = {U_RHE:g} V vs. RHE, 298 K",
                             potential=U_RHE, equilibrium_potential=U_EQ, process="reduction",
                             title=t.get("d", "ORR free energy"))  # fmt: skip
    return [a, b, c, e_]


def _fact(fl: list[mm.Fact], quantity: str, item: str | None = None, provenance: str = "computed") -> mm.Fact:
    for f in fl:
        if f.quantity == quantity and f.provenance == provenance and (item is None or (f.item or "").startswith(item)):
            return f
    raise KeyError(f"no {provenance} {quantity!r} fact" + (f" for {item!r}" if item else ""))


def build(out_dir: str | Path | None = None) -> dict[str, Any]:
    out = Path(out_dir) if out_dir is not None else OUT
    out.mkdir(parents=True, exist_ok=True)
    d = make_data()
    draft = mm.render("FeN4 under ORR", *panels(d), journal=JOURNAL, columns=COLUMNS)
    fx = mm.facts(draft)
    plt.close(draft.fig)
    ox = float(_fact(fx["a"], "oxidation_state").value)
    shift = float(_fact(fx["a"], "edge_shift", "FeN4, 0.90 V relative to FeN4, 0.30 V").value)
    r_fit = float(_fact(fx["b"], "path_length", "Fe–N", provenance="supplied").value)
    n_fit = float(_fact(fx["b"], "coordination_number", "Fe–N", provenance="supplied").value)
    r_factor = float(_fact(fx["b"], "exafs_r_factor").value)
    r_struct = float(_fact(fx["c"], "mean_bond_length", "Fe–N").value)
    dg = float(_fact(fx["d"], "limiting_step_dg", "FeN4").value)
    eta = float(_fact(fx["d"], "overpotential", "FeN4").value)
    step = str(_fact(fx["d"], "limiting_step", "FeN4").value)
    titles = {
        "a": f"Edge moves {shift:+.2f} eV from 0.30 to 0.90 V: Fe at +{ox:.1f}",
        "b": f"First shell: {n_fit:.1f} N at {r_fit:.2f} Å, R-factor {r_factor:.3f}",
        "c": f"Square-planar FeN4, Fe–N {r_struct:.2f} Å",
        "d": f"{step.split(' → ')[0]} removal limits ORR: η = {eta:.2f} V",
    }
    callout = f"Fe–N {r_struct:.2f} Å"
    takeaway = f"At 0.90 V vs. RHE the single Fe site sits at +{ox:.1f}, bound to four N at {r_fit:.2f} Å"
    kicker = "Operando Fe K-edge XAS during oxygen reduction"
    source = "SYNTHETIC spectra and energies generated from one FeN4 model with stated parameters (seed 20261130)"

    result: dict[str, Any] = {"takeaway": takeaway, "titles": titles}
    for mode in ("explain", "manuscript"):
        fig = mm.render(takeaway, *panels(d, titles=titles, callout=callout), journal=JOURNAL, columns=COLUMNS,
                        mode=mode, source=source, kicker=kicker, layout=LAYOUT)  # fmt: skip
        exp = getattr(fig, "explanation", fig)
        audit = fig.audit() if mode == "manuscript" else mm.check_matter(fig)
        size = [round(float(exp.fig.get_figwidth()) * 25.4, 1), round(float(exp.fig.get_figheight()) * 25.4, 1)]
        name = "plate_g_operando.png" if mode == "explain" else "plate_g_operando_manuscript.png"
        if mode == "explain":
            exp.save(out / name)
            result["facts"] = {k: [f.to_dict() for f in v] for k, v in mm.facts(exp).items()}
        else:
            fig.save(out / name)
            result["caption"] = fig.caption
            result["bundle"] = str(fig.bundle(out / "plate_g_bundle").out_dir)
        result[mode] = {
            "ship": bool(audit["ship"]),
            "size_mm": size,
            "issues": [f"{i.get('rule')}: {i.get('message')}" for i in audit["issues"]],
            "png": str(out / name),
        }
        plt.close(exp.fig)
    result["ship"] = result["explain"]["ship"] and result["manuscript"]["ship"]
    result["width_mm_expected"] = float(JOURNALS[JOURNAL].resolve_width_mm(COLUMNS))
    peaks = [float(f.value) for f in fx["b"] if f.quantity == "r_peak"]
    result["check"] = {
        "ox_generated": OX["FeN4, 0.90 V"],
        "ox_recovered": ox,
        "edge_shift_generated_ev": EV_PER_OX * (OX["FeN4, 0.90 V"] - OX["FeN4, 0.30 V"]),
        "edge_shift_recovered_ev": shift,
        "r_fen_generated": R_FEN,
        "r_fen_structure": r_struct,
        "r_fen_exafs_fit": r_fit,
        "n_fen_exafs_fit": n_fit,
        "sigma2_generated": SIGMA2["N"],
        "sigma2_fit": d["fit"]["sigma2"],
        "r_peak_uncorrected": min(peaks) if peaks else None,
        "phase_shift_length": PHASE_A,
        "r_factor": r_factor,
        "limiting_dg_generated": max(x + U_RHE for x in DG_U0),
        "limiting_dg_recovered": dg,
        "eta_recovered": eta,
    }
    summary = {
        "ship": result["ship"],
        "ship_by_mode": {m: result[m]["ship"] for m in ("explain", "manuscript")},
        "takeaway": takeaway,
        "titles": titles,
        "journal": JOURNAL,
        "columns": COLUMNS,
        "size_mm": {m: result[m]["size_mm"] for m in ("explain", "manuscript")},
        "facts": result["facts"],
        "check": result["check"],
    }
    (out / "plate_g.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    result["json"] = str(out / "plate_g.json")
    return result


def exafs_bond_rule(r_fen: float) -> dict[str, Any]:
    """``matter_cross_exafs_bond`` on the EXAFS and structure panels, with the structure
    drawn at ``r_fen`` (the EXAFS data stay those generated from the 2.00 Å site)."""
    d = make_data()
    coords, symbols = fe_porphine(r_fen)
    d_alt = {**d, "coords": coords, "symbols": symbols}
    p = panels(d_alt)
    exp = mm.render("EXAFS against structure", p[1], p[2], journal=JOURNAL, columns=COLUMNS)
    audit = mm.check_matter(exp)
    plt.close(exp.fig)
    row = next((r for r in audit["matter_rules_checked"] if r.get("id") == "matter_cross_exafs_bond"), None)
    found = [i["message"] for i in audit["issues"] if i.get("rule") == "matter_cross_exafs_bond"]
    return {"row": row, "findings": found, "ship": audit["ship"]}


def main(argv: list[str] | None = None) -> int:
    out_dir = Path(argv[0]) if argv else OUT
    res = build(out_dir)
    print(f"ship: explain {res['explain']['ship']}, manuscript {res['manuscript']['ship']}")
    for m in ("explain", "manuscript"):
        print(f"  {m}: {res[m]['size_mm'][0]} x {res[m]['size_mm'][1]} mm (expected width {res['width_mm_expected']} mm)")
        for i in res[m]["issues"]:
            print(f"    issue {i}")
    print(f"takeaway: {res['takeaway']}")
    ck = res["check"]
    print("generating value vs recovered:")
    print(f"  Fe oxidation state at 0.90 V: {ck['ox_generated']:+.1f} -> {ck['ox_recovered']:+.2f} (E0 interpolation)")
    print(f"  edge shift 0.30 -> 0.90 V: {ck['edge_shift_generated_ev']:+.2f} eV -> {ck['edge_shift_recovered_ev']:+.2f} eV")
    print(f"  Fe-N sigma2: {ck['sigma2_generated']} -> {ck['sigma2_fit']:.4f} A^2; N: 4 -> {ck['n_fen_exafs_fit']:.2f}")
    print(f"  limiting step dG at U = 1.23 V: {ck['limiting_dg_generated']:.2f} eV -> {ck['limiting_dg_recovered']:.2f} eV "
          f"(eta {ck['eta_recovered']:.2f} V)")
    print("EXAFS against the structure:")
    print(f"  structure panel Fe-N (mean centre-ligand distance): {ck['r_fen_structure']:.3f} A (generated {ck['r_fen_generated']:.3f})")
    print(f"  EXAFS first-shell fit R: {ck['r_fen_exafs_fit']:.3f} A -- phase-corrected by the fit's theoretical phase "
          f"2k(R - {ck['phase_shift_length']:.2f} A) + {PHASE_0}; difference {ck['r_fen_exafs_fit'] - ck['r_fen_structure']:+.3f} A")
    if ck["r_peak_uncorrected"] is not None:
        print(f"  uncorrected |chi(R)| peak: {ck['r_peak_uncorrected']:.3f} A (R + dR); + {ck['phase_shift_length']:.2f} A "
              f"phase-shift length = {ck['r_peak_uncorrected'] + ck['phase_shift_length']:.3f} A (approximate correction)")
    print(f"  fit R-factor {ck['r_factor']:.4f}")
    for r in (R_FEN, R_FEN + 0.10):
        rep = exafs_bond_rule(r)
        row = rep["row"] or {}
        print(f"matter_cross_exafs_bond with the structure at Fe-N {r:.2f} A: {row.get('status')} "
              f"(applied {row.get('applied')}, findings {row.get('findings')}, ship {rep['ship']})")
        for m in rep["findings"]:
            print(f"  {m}")
    print(res["json"])
    plt.close("all")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
