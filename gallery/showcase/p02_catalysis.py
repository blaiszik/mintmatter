"""Plate 02, ACS double column: a dual-atom Ni–Fe–N6 OER site, its free-energy profile and
where it sits on the activity volcano.

SYNTHETIC free energies (computational-hydrogen-electrode bookkeeping at U = 1.23 V vs.
RHE). The volcano is the scaling-relation bound −η = −(max(x, 3.2 − x) − 1.23) V with
x = ΔG(*O) − ΔG(*OH), and the two catalysts of panel b are placed on it from their own
profiles (x = ΔG step 2 + 1.23 eV, −η = −largest step), so panels b and c agree.

Corrections against the prototype: its volcano put RuO2 at −0.47 V and Ni–Fe–N6 at
x = 1.56 eV while its own profile gave RuO2 η = 0.56 V and Ni–Fe–N6 x = 1.41 eV; its
volcano curve (apex −0.30 V) was not the scaling relation it was labelled with; the formula
box typed d(Ni–Fe) = 2.30 Å, which a skeletal drawing cannot show.
"""

from __future__ import annotations

import mintmatter as mm
import numpy as np

from .common import Figure, Plate, fact

U_EQ = 1.23  # V vs. RHE, OER equilibrium potential
STEPS = ["* + H2O", "*OH", "*O", "*OOH", "* + O2"]
SITE, BENCH = "Ni–Fe–N₆", "RuO2(110)"
PATHWAYS = {BENCH: [0.00, -0.35, 0.12, 0.68, 0.00], SITE: [0.00, -0.10, 0.08, 0.34, 0.00]}
# Other oxides: descriptor x (eV) and their offset from the scaling volcano (V), synthetic.
OTHERS = [("MnO2", 0.98, -0.05), ("IrO2", 1.30, 0.02), ("Co3O4", 1.86, -0.03), ("NiO", 2.02, -0.04),
          ("Fe2O3", 2.18, 0.01)]  # fmt: skip


def _volcano_y(x: np.ndarray | float) -> np.ndarray:
    return -(np.maximum(x, 3.2 - np.asarray(x)) - U_EQ)


def site() -> object:
    d = mm.build_dual_atom_ni_fe_n6_data()
    return mm.molecule(
        d["atoms"], d["bonds"],
        highlight_regions=[([0, 1, 2, 3, 4, 5, 6, 7], "#0F766E", "Ni–Fe–N₆ core"), ([1, 30, 31], "#C85A32", "*OOH")],
        title=f"{SITE} site with *OOH bound",
    )  # fmt: skip


def profile() -> object:
    kw = {"highlight": SITE, "unit": "eV", "potential": U_EQ, "equilibrium_potential": U_EQ,
          "conditions": f"U = {U_EQ:.2f} V vs. RHE, 298 K"}  # fmt: skip
    p = mm.reaction_profile(STEPS, PATHWAYS, **kw)
    a, b = fact(p, "limiting_step_dg", BENCH), fact(p, "limiting_step_dg", SITE)
    return mm.reaction_profile(STEPS, PATHWAYS, **kw, title=f"Limiting step falls from {a:.2f} to {b:.2f} eV")


def volcano() -> object:
    x = np.linspace(0.85, 2.30, 291)
    cats = []
    for name, path in ((SITE, PATHWAYS[SITE]), ("RuO2", PATHWAYS[BENCH])):
        dg = np.diff(path)
        cats.append((round(float(dg[1] + U_EQ), 3), round(-float(dg.max()), 3), name, False))
    cats += [(xc, round(float(_volcano_y(xc)) + off, 3), name, False) for name, xc, off in OTHERS]
    kw = {"apex_x": 1.6, "xlabel": "Descriptor ΔG(*O) − ΔG(*OH) (eV)", "left_regime": "*OOH formation\nlimits",
          "right_regime": "*O formation\nlimits", "highlight": SITE}  # fmt: skip
    p = mm.volcano(x, _volcano_y(x), cats, **kw)
    gap = fact(p, "activity_gap", SITE)
    return mm.volcano(x, _volcano_y(x), cats, **kw,
                      title=f"{SITE} sits {abs(gap):.2f} V above the volcano")  # fmt: skip


def make() -> Figure:
    pa, pb, pc = site(), profile(), volcano()
    a, b = fact(pb, "limiting_step_dg", BENCH), fact(pb, "limiting_step_dg", SITE)
    return Figure(
        takeaway=f"Dual-site {SITE} stabilises *OOH and cuts the OER limiting step from {a:.2f} to {b:.2f} eV",
        panels=[pa, pb, pc],
        layout=[["a", "b", "c"]],
        kicker="Electrocatalysis mechanism",
        subtitle="Active-site motif, free-energy profile at the equilibrium potential, and the OER activity volcano",
        source="Synthetic free energies (computational hydrogen electrode bookkeeping); not DFT results.",
        values={"limiting_bench": a, "limiting_site": b, "activity_gap": fact(pc, "activity_gap", SITE)},
    )  # fmt: skip


PLATES = [
    Plate("02", "acs_catalysis", "acs", "double", make, "02_jacs_catalysis_with_molecule.png", 178.0,
          "ACS (paren tags) three-panel row; profile and volcano placed from the same free energies"),
]
