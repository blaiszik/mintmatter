"""Plate 08, RSC double column: elemental bulk modulus across the periodic table.

The values are the prototype's rounded reference values (GPa; diamond for C), kept as data;
the extremes in the titles are computed from them. RSC tags panels "(a)", so this single
panel carries no tag.
"""

from __future__ import annotations

import mintmatter as mm

from .common import Figure, Plate, fact

BULK_MODULUS_GPA = {
    "Li": 11, "Be": 130, "B": 320, "C": 442, "Na": 6, "Mg": 45, "Al": 76, "Si": 100, "P": 11, "S": 8,
    "K": 3, "Ca": 17, "Sc": 57, "Ti": 110, "V": 160, "Cr": 160, "Mn": 120, "Fe": 170, "Co": 180,
    "Ni": 180, "Cu": 140, "Zn": 70, "Ga": 56, "Ge": 75, "As": 22, "Se": 8, "Rb": 3, "Sr": 12,
    "Y": 41, "Zr": 91, "Nb": 170, "Mo": 230, "Tc": 297, "Ru": 220, "Rh": 380, "Pd": 180, "Ag": 100,
    "Cd": 42, "In": 41, "Sn": 58, "Sb": 42, "Te": 65, "I": 8, "Cs": 2, "Ba": 10, "La": 28, "Ce": 22,
    "Pr": 29, "Nd": 32, "Sm": 38, "Eu": 8, "Gd": 38, "Tb": 39, "Dy": 41, "Ho": 40, "Er": 44, "Tm": 45,
    "Yb": 31, "Lu": 48, "Hf": 110, "Ta": 200, "W": 310, "Re": 370, "Os": 462, "Ir": 320, "Pt": 230,
    "Au": 180, "Tl": 43, "Pb": 46, "Bi": 31, "Th": 54, "U": 100,
}  # fmt: skip


def table() -> object:
    kw = {"label": "Bulk modulus K", "unit": "GPa", "highlight": ["Os", "C", "Rh", "Re"], "vmin": 0.0, "vmax": 470.0}
    p = mm.periodic_table(BULK_MODULUS_GPA, **kw)
    top, el = fact(p, "maximum"), next(f.item for f in p.matter_facts if f.quantity == "maximum")
    return mm.periodic_table(BULK_MODULUS_GPA, **kw, height_mm=88.0,
                             title=f"Bulk modulus across {fact(p, 'elements_covered')} elements; {el} is stiffest at {top:.0f} GPa")  # fmt: skip


def make() -> Figure:
    p = table()
    top, el = fact(p, "maximum"), next(f.item for f in p.matter_facts if f.quantity == "maximum")
    c = mm.data(p)["values"]["C"]  # the value as the panel holds it
    return Figure(
        takeaway=f"{el} ({top:.0f} GPa) and diamond carbon ({c:.0f} GPa) are the least compressible elements",
        panels=[p],
        kicker="Periodic property map",
        subtitle="Bulk modulus K of the elements at ambient conditions; grey tiles: no value",
        source="Rounded reference values for the elemental solids (C as diamond), as tabulated in the prototype.",
        values={"maximum": top, "element": el},
    )  # fmt: skip


PLATES = [
    Plate("08", "rsc_periodic_table", "rsc", "double", make, "08_rsc_nordic_periodic_table.png", 171.0,
          "A full-width periodic-table heat map at RSC's 171 mm; extremes computed"),
]
