"""Plate 14, Nature double column: layered LiCoO2, an operando (003) map through one cycle,
and the Arrhenius conductivity of three solid electrolytes.

LiCoO2 is read from ``tests/fixtures/LiCoO2.cif`` (Akimoto 1998). The operando map is
SYNTHETIC: (003) moves to lower 2θ as c expands on charge, an H1-3 reflection grows above
~78% state of charge, and the cycle reverses. The conductivities are SYNTHETIC Arrhenius
data (σ25 and Ea are stated parameters) with 3% Gaussian scatter (seed 14).

Corrections against the prototype: the operando panel had no colour bar (the kind now
draws one); the Arrhenius title typed "E_a = 0.24 eV" in raw markup and the axis carried
its unit twice; the points sat exactly on their fit lines. Ea is now fitted, the scatter
is stated, and LiCoO2 comes from its CIF rather than a hand-built slab.
"""

from __future__ import annotations

import mintmatter as mm
import numpy as np

from .common import FIXTURES, Figure, Plate, fact, pv

CIF = FIXTURES / "LiCoO2.cif"
KB = 8.617333e-5  # eV/K
ELECTROLYTES = {"LGPS": (12.2, 0.24), "Li6PS5Cl": (3.4, 0.31), "LLZO": (0.55, 0.36)}  # σ25 (mS/cm), Ea (eV)


def structure() -> object:
    kw = {"zone_axis": [1, 0, 0]}
    p = mm.crystal(CIF, **kw)
    c = fact(p, "cell_c")
    return mm.crystal(CIF, **kw, title=f"LiCoO2: CoO6 layers stacked along c = {c:.2f} Å")


def operando() -> object:
    tt = np.linspace(17.8, 19.6, 160)
    t = np.linspace(0.0, 10.0, 90)
    soc = np.where(t <= 5.0, t / 5.0, (10.0 - t) / 5.0)
    volt = 3.75 + 0.55 * soc + 0.25 * soc**3 + 0.04 * np.where(t <= 5.0, 1.0, -1.0)
    z = np.zeros((t.size, tt.size))
    for k, s in enumerate(soc):
        w = float(np.clip((s - 0.78) / 0.22, 0.0, 1.0))
        z[k] = 0.06 + (1.0 - 0.65 * w) * pv(tt, 18.96 - 0.52 * s, 0.15, 1.0) + 0.85 * w * pv(tt, 19.28, 0.17, 1.0)
    args = (tt, t, z, volt)
    kw = {"radiation": "Cu Kα1 (λ = 1.5406 Å)", "track": (18.2, 19.1),
          "peak_annotations": [(18.98, 0.9, "O3 (003)"), (19.28, 5.0, "H1-3")]}  # fmt: skip
    p = mm.operando_contour(*args, **kw)
    shift = fact(p, "peak_shift")
    return mm.operando_contour(*args, **kw, title=f"Operando (003): {shift:+.2f}° on charge, then back".replace("-", "−"))


def arrhenius() -> object:
    rng = np.random.default_rng(14)
    temps = np.array([100.0, 75.0, 50.0, 25.0, 0.0, -15.0])
    inv = 1.0 / (temps + 273.15)
    series = {}
    for name, (s25, ea) in ELECTROLYTES.items():
        sigma = s25 * np.exp(-(ea / KB) * (inv - 1.0 / 298.15)) * (1.0 + rng.normal(0.0, 0.03, temps.size))
        series[name] = (temps, sigma)
    kw = {"highlight": "LGPS", "target_sigma": (10.0, "Liquid electrolyte, 10 mS cm⁻¹")}
    p = mm.arrhenius(series, **kw)
    ea, s = fact(p, "activation_energy", "LGPS"), fact(p, "conductivity", "LGPS")
    return mm.arrhenius(series, **kw, title=f"LGPS: {s:.1f} mS cm⁻¹ at 25 °C, Ea = {ea:.2f} eV")


def make() -> Figure:
    pa, pb, pc = structure(), operando(), arrhenius()
    s, ea = fact(pc, "conductivity", "LGPS"), fact(pc, "activation_energy", "LGPS")
    return Figure(
        takeaway=f"LGPS conducts {s:.1f} mS cm⁻¹ at 25 °C, above a liquid electrolyte, with Ea = {ea:.2f} eV",
        panels=[pa, pb, pc],
        layout=[["a", "b", "c"]],
        kicker="Solid-state ionics",
        subtitle="Layered LiCoO2, its (003) reflection through one charge and discharge, and electrolyte conductivity",
        source="LiCoO2 from LiCoO2.cif (Akimoto 1998). Operando map and conductivities: synthetic, seeded.",
        values={"peak_shift": fact(pb, "peak_shift"), "lgps_sigma25": s, "lgps_ea": ea, "cell_c": fact(pa, "cell_c")},
    )  # fmt: skip


PLATES = [
    Plate("14", "nature_operando", "nature", "double", make, "14_nature_energy_operando_cathode.png", 183.0,
          "Structure, operando map with colour bar and Arrhenius fit in one Nature row; Ea fitted"),
]
