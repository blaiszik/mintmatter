"""Plate 16, Wiley double column: an Ashby modulus–density chart beside a SYNTHETIC
1,200-candidate catalyst screen with its Pareto front.

Family envelopes are the prototype's approximate Ashby bounds; the two highlighted
materials are stated values (Ti-6Al-4V: 4.43 Mg m⁻³, 114 GPa; the carbon nanolattice is
illustrative). The screen is SYNTHETIC (seed 108): energy above hull vs. log TOF.

Corrections against the prototype: its title claimed all three named leads were on the
Pareto front, a typed claim. The front is now computed (the kind adds named leads to the
candidates) and the title states how many leads it holds. The screen's activity was
clipped at 2.65, piling points on a ceiling; the clip is gone.
"""

from __future__ import annotations

import mintmatter as mm
import numpy as np

from .common import Figure, Plate, fact

FAMILIES = [
    ("Foams", -0.68, -0.65, 0.85, 1.25, 38.0, "#8B95A5"),
    ("Polymers", 0.05, 0.32, 0.46, 0.72, 14.0, "#D97706"),
    ("Composites", 0.26, 1.40, 0.56, 0.62, 12.0, "#0F766E"),
    ("Metals", 0.86, 1.92, 0.56, 0.72, 10.0, "#2C6E8A"),
    ("Ceramics", 0.54, 2.42, 0.46, 0.56, 8.0, "#B84A27"),
]
# (name, x, y, label dx, label dy as fractions of the data span)
LEADS = [("Ni3MoN", 0.030, 2.30, 0.22, -0.06), ("Co2FeP", 0.010, 1.95, 0.12, 0.03), ("Ir0.2Ru0.8O2", 0.13, 2.24, 0.04, 0.0)]


def ashby() -> object:
    kw = {"highlights": [("Carbon nanolattice", 0.24, 38.0, "#0F766E", 0.0, 0.7),
                         ("Ti-6Al-4V", 4.43, 114.0, "#1E4E8C", 0.0, -0.8)],
          "merit_lines": [(1.0, 1.35, "E/ρ = const"), (2.0, 1.85, "E½/ρ = const")]}  # fmt: skip
    p = mm.ashby(FAMILIES, **kw)
    best = next(f for f in p.matter_facts if f.quantity == "best_merit")
    return mm.ashby(FAMILIES, **kw, title=f"{best.item} has the highest E/ρ, {best.value:.0f} GPa m³ Mg⁻¹")


def screen() -> object:
    rng = np.random.default_rng(108)
    x = rng.beta(2.2, 3.0, 1200) * 0.22
    y = 0.55 + 2.8 * x**0.55 + rng.normal(0.0, 0.22, 1200)
    xs, ys = x, y  # the kind adds the named leads to the candidates for the front
    kw = {"highlights": list(LEADS), "target_box": (0.0, 1.5, 0.05, 2.45, "target window"), "maximize_x": False,
          "maximize_y": True, "xlabel": "Energy above hull (eV/atom)", "ylabel": "log10 TOF (s⁻¹)"}  # fmt: skip
    p = mm.chem_space(xs, ys, **kw)
    d = mm.data(p)
    on_front = sum(1 for i in d["pareto_indices"] if i >= len(xs))  # leads follow the data
    n_front = fact(p, "pareto_front")
    return mm.chem_space(xs, ys, **kw, title=f"{on_front} of {len(LEADS)} named leads on the {n_front}-member Pareto front")


def make() -> Figure:
    pa, pb = ashby(), screen()
    n = fact(pb, "candidates")
    return Figure(
        takeaway=f"Lattices lead on specific stiffness, and a screen of {n:,} candidates leaves a short Pareto front",
        panels=[pa, pb],
        layout=[["a", "b"]],
        kicker="Materials selection and discovery",
        subtitle="Modulus–density map with merit lines, and a stability–activity screen",
        source="Ashby envelopes: approximate family bounds. Screen: synthetic candidates (seed 108), not predictions.",
        values={"candidates": n, "pareto_front": fact(pb, "pareto_front")},
    )  # fmt: skip


PLATES = [
    Plate("16", "wiley_ashby_pareto", "wiley", "double", make, "16_adv_mater_ashby_and_discovery_pareto.png", 180.0,
          "Log–log Ashby chart and a Pareto screen at Wiley's 10 pt; front membership computed"),
]
