"""Plate 03, Wiley (Advanced Materials) double column: Li–Si hull, Li–P–S ternary, cyclic
voltammetry and impedance of a Co-doped NiOOH electrode.

All SYNTHETIC: formation energies, a ternary diagram with stated tie-lines, two CV loops
(Gaussian redox peaks on a capacitive band) and Randles-circuit impedance with Gaussian
noise (seed 77). Conditions are stated: potentials vs. RHE, 20 mV s⁻¹, 1.0 M KOH.

Corrections against the prototype: its CV title typed ΔEp "160 to 60 mV" (the loops give
156 and 55 mV) and its Nyquist summary typed Rct values; both are now computed. Wiley sets
type at 10 pt or more, so the plate is taller than the prototype's 7 pt version.
"""

from __future__ import annotations

import mintmatter as mm
import numpy as np

from .common import Figure, Plate, fact, gauss

BARE, DOPED = "Bare Ni foam", "Co-doped NiOOH"


def hull() -> object:
    args = ([0.0, 0.25, 0.50, 0.545, 0.62, 0.692, 0.786, 0.815, 0.88, 1.0],
            [0.0, -0.04, -0.21, -0.27, -0.19, -0.34, -0.38, -0.35, -0.14, 0.0])  # fmt: skip
    kw = {"labels": ["Si", "LiSi3", "LiSi", "Li12Si7", "Li13Si8", "Li9Si4", "Li15Si4", "Li22Si5", "Li7Si", "Li"],
          "endmembers": ("Si", "Li"), "threshold_ev": 0.05, "highlight": "Li15Si4"}  # fmt: skip
    p = mm.convex_hull(*args, **kw)
    e = fact(p, "formation_energy", "Li15Si4")
    return mm.convex_hull(*args, **kw, title=f"Li15Si4 is the hull minimum, {e:.2f} eV/atom".replace("-", "−"))


def ternary() -> object:
    pts = [
        (1.0, 0.0, 0.0, "Li", True), (0.0, 1.0, 0.0, "P", True), (0.0, 0.0, 1.0, "S", True),
        (2 / 3, 0.0, 1 / 3, "Li2S", True), (0.75, 0.25, 0.0, "Li3P", True), (0.0, 2 / 7, 5 / 7, "P2S5", True),
        (3 / 8, 1 / 8, 4 / 8, "Li3PS4", True), (7 / 21, 3 / 21, 11 / 21, "Li7P3S11", False),
        (0.50, 0.15, 0.35, "Li10P3S7", False),
    ]  # fmt: skip
    ties = [(0, 3), (0, 4), (3, 4), (3, 6), (4, 6), (1, 4), (1, 6), (1, 5), (2, 5), (2, 6), (3, 2), (5, 6)]
    kw = {"corners": ("Li", "P", "S"), "tie_lines": ties, "highlight_point": "Li3PS4",
          "highlight_region": [(0.45, 0.10, 0.45), (0.28, 0.20, 0.52), (0.32, 0.10, 0.58)],
          "highlight_label": "glass-forming window"}  # fmt: skip
    p = mm.ternary(pts, **kw)
    join = next(j for j in str(fact(p, "on_join", "Li3PS4")).split(", ") if "Li2S" in j)
    return mm.ternary(pts, **kw, title=f"Li3PS4 lies on the {join} join")


def _loop(e_fwd: np.ndarray, e_rev: np.ndarray, amp: float, e_ox: float, e_red: float, cap: float) -> np.ndarray:
    jf = cap + gauss(e_fwd, e_ox, 0.065, amp) - 0.15 * amp * np.exp(-(((e_fwd - (e_ox + 0.18)) / 0.14) ** 2))
    jr = -cap - gauss(e_rev, e_red, 0.065, amp) + 0.15 * amp * np.exp(-(((e_rev - (e_red - 0.18)) / 0.14) ** 2))
    return np.concatenate([jf, jr])


def voltammetry() -> object:
    e_fwd, e_rev = np.linspace(0.25, 1.15, 180), np.linspace(1.15, 0.25, 180)
    e = np.concatenate([e_fwd, e_rev])
    curves = {BARE: (e, _loop(e_fwd, e_rev, 2.1, 0.78, 0.62, 0.16)), DOPED: (e, _loop(e_fwd, e_rev, 3.8, 0.73, 0.67, 0.24))}
    kw = {"reference_electrode": "vs. RHE", "scan_rate": "20 mV s⁻¹", "electrolyte": "1.0 M KOH", "highlight": DOPED,
          "arrow_indices": (60, 240)}  # fmt: skip
    p = mm.cv(curves, **kw)
    a, b = fact(p, "delta_e_p", BARE), fact(p, "delta_e_p", DOPED)
    return mm.cv(curves, **kw, title=f"Co doping narrows ΔEp from {a:.0f} to {b:.0f} mV")


def impedance() -> object:
    freqs = np.logspace(4.5, -0.5, 42)
    omega = 2.0 * np.pi * freqs

    def randles(rs: float, rct: float, cdl: float, sw: float) -> tuple[np.ndarray, np.ndarray]:
        z = rs + 1.0 / (1.0 / (rct + sw / np.sqrt(omega) * (1.0 - 1.0j)) + 1.0j * omega * cdl)
        return z.real, -z.imag

    rng = np.random.default_rng(77)
    fits = {BARE: randles(3.2, 42.0, 2.2e-5, 0.75), DOPED: randles(3.0, 14.5, 3.8e-5, 0.55)}
    noise = {BARE: 0.45, DOPED: 0.25}
    series = {k: (re + rng.normal(0, noise[k], re.size), im + rng.normal(0, noise[k], im.size)) for k, (re, im) in fits.items()}

    def at(name: str, f0: float, label: str) -> tuple[float, float, str]:
        i = int(np.argmin(np.abs(freqs - f0)))
        return float(fits[name][0][i]), float(fits[name][1][i]), label

    kw = {"fits": fits, "highlight": DOPED, "frequencies": {k: freqs for k in fits}, "fit_model": "Randles",
          "freq_markers": {BARE: [at(BARE, 100.0, "100 Hz")]}}  # fmt: skip
    p = mm.nyquist(series, **kw)
    a, b = fact(p, "r_ct", BARE), fact(p, "r_ct", DOPED)
    return mm.nyquist(series, **kw, title=f"Rct falls from {a:.1f} to {b:.1f} Ω cm²")


def make_a() -> Figure:
    pa, pb = hull(), ternary()
    e = fact(pa, "formation_energy", "Li15Si4")
    return Figure(
        takeaway=f"Li15Si4 is the deepest Li–Si phase, at {e:.2f} eV/atom".replace("-", "−"),
        panels=[pa, pb],
        layout=[["a", "b"]],
        kicker="Battery materials: phase stability",
        subtitle="Li–Si convex hull and the Li–P–S ternary",
        source="Synthetic formation energies and phase diagram; not calculations or measurements.",
        values={"formation_energy_li15si4": e, "li3ps4_joins": fact(pb, "on_join", "Li3PS4")},
    )  # fmt: skip


def make_b() -> Figure:
    pc, pd = voltammetry(), impedance()
    drop = fact(pd, "rct_change")
    return Figure(
        takeaway=f"Co doping cuts the charge-transfer resistance of NiOOH by {abs(drop):.0f}%",
        panels=[pc, pd],
        layout=[["a", "b"]],
        kicker="Battery materials: electrode kinetics",
        subtitle="Cyclic voltammetry and impedance of bare and Co-doped NiOOH on Ni foam",
        source="Synthetic CV and impedance (Randles circuit, seed 77); not measurements.",
        values={"rct_change": drop, "r_ct_bare": fact(pd, "r_ct", BARE), "r_ct_doped": fact(pd, "r_ct", DOPED),
                "delta_e_p_bare": fact(pc, "delta_e_p", BARE), "delta_e_p_doped": fact(pc, "delta_e_p", DOPED)},
    )  # fmt: skip


# Wiley's 10 pt type makes the 2 × 2 plate 257 mm tall in explain mode, past the journal's
# 200 mm maximum, so the prototype's four panels become two plates of two.
PLATES = [
    Plate("03a", "wiley_phase_stability", "wiley", "double", make_a, "03_adv_mater_battery_4panel.png", 180.0,
          "Wiley's 10 pt type at 178 mm (the 2 × 2 original split in two); hull and join facts computed"),
    Plate("03b", "wiley_electrode_kinetics", "wiley", "double", make_b, "03_adv_mater_battery_4panel.png", 180.0,
          "Second half of plate 03: ΔEp and Rct computed from the curves, conditions stated"),
]
