"""Plate 17, ACS double column: a lead compound, a charge map, and a SYNTHETIC 800-compound
potency–stability screen.

Panel a is oseltamivir's skeletal formula standing in for lead "MM-41"; panel b is
aspirin with the MODEL atom charges of ``mm.build_aspirin_esp_2d_data``; panel c is a
SYNTHETIC screen (seed 55): pIC50 normal about 6.3, microsomal half-life falling with
potency, log-normal scatter (σ = 0.15) so it stays positive without a clip.

Corrections against the prototype: panel b carried panel a's subtitle and the label "DFT
Mulliken ESP" (the values are model atom charges, not an electrostatic potential, and not
DFT); the half-lives were clipped at 140 min, so dozens of points piled on that ceiling;
the formula box typed "MW 312.4 · cLogP 1.2" (the molar mass is now computed, cLogP is
dropped because nothing computes it); the headline's pIC50 and half-life were typed.
"""

from __future__ import annotations

import mintmatter as mm
import numpy as np

from .common import Figure, Plate, fact
from .p11_coordination import aspirin_charges

LEADS = [("MM-19", 7.90, 160.0, -0.18, 0.10), ("MM-41", 8.70, 128.0, -0.05, -0.16)]  # (name, x, y, label dx, dy)


def lead() -> object:
    d = mm.build_oseltamivir_2d_data()
    kw = {"highlight_regions": [([11, 12, 13, 14, 15, 16], "#0F766E", "hydrophobic group"),
                                ([3, 17, 18, 19, 4, 21], "#B84A27", "H-bond donors and acceptors")]}  # fmt: skip
    p = mm.molecule(d["atoms"], d["bonds"], **kw)
    m, n = fact(p, "molar_mass"), fact(p, "wedge_stereocentres")
    return mm.molecule(d["atoms"], d["bonds"], **kw, title=f"Lead MM-41: {m:.1f} g/mol, {n} stereocentres")


def charges() -> object:
    return aspirin_charges(title="Acylating motif (aspirin), model charges: the acetyl C is most positive")


def screen() -> object:
    rng = np.random.default_rng(55)
    pic50 = rng.normal(6.3, 0.95, 800)
    t_half = np.exp(np.log(125.0) - 0.11 * (pic50 - 5.0) + rng.normal(0.0, 0.15, 800))
    kw = {"highlights": list(LEADS), "target_box": (7.5, 60.0, 9.6, 220.0, "target window"), "maximize_x": True,
          "maximize_y": True, "xlabel": "Potency pIC50", "ylabel": "Microsomal half-life t½ (min)"}  # fmt: skip
    p = mm.chem_space(pic50, t_half, **kw)
    d = mm.data(p)
    on_front = [LEADS[i - len(pic50)][0] for i in d["pareto_indices"] if i >= len(pic50)]
    head = f"{' and '.join(on_front)} on the Pareto front" if on_front else "No named lead on the Pareto front"
    return mm.chem_space(pic50, t_half, **kw, title=f"{head}; {fact(p, 'in_target')} compounds in the window")


def make() -> Figure:
    pa, pb, pc = lead(), charges(), screen()
    hl = {h[0]: (h[1], h[2]) for h in mm.data(pc)["highlights"]}
    x, y = hl["MM-41"]
    return Figure(
        takeaway=f"MM-41 pairs pIC50 {x:.2f} with a {y:.0f} min microsomal half-life",
        panels=[pa, pb, pc],
        layout=[["a", "b", "c"]],
        kicker="Medicinal chemistry: lead optimisation",
        subtitle="Lead structure with stereochemistry, a charge map of an acylating motif, and a potency–stability screen",
        source="Structures and charges: mintmatter example builders (model charges). Screen: synthetic, seed 55.",
        values={"mm41_pic50": x, "mm41_t_half": y, "in_target": fact(pc, "in_target"),
                "pareto_front": fact(pc, "pareto_front")},
    )  # fmt: skip


PLATES = [
    Plate("17", "acs_lead_optimisation", "acs", "double", make, "17_jacs_ai_drug_discovery_mixed_plate.png", 178.0,
          "Molecule, charge map and screen in an ACS row; the charge map labelled for what it plots"),
]
