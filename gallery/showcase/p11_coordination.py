"""Plate 11, ACS double column: [Ru(bpy)3]2+ in 3D beside aspirin's partial charges.

The Ru complex comes from ``mm.build_rubpy3_3d`` (Ru–N 2.06 Å, a builder parameter);
aspirin and its atom charges from ``mm.build_aspirin_esp_2d_data``, whose charges are
MODEL values typed into the builder, not a calculation.

Corrections against the prototype: its box called the charges a "DFT Mulliken ESP
contour". Mulliken charges are atom charges, not an electrostatic potential, and these
are model values: the panel now says "model partial charges". It called the complex
"fac-[Ru(bpy)3]2+"; bpy is a symmetric chelate, so the tris complex has no fac/mer
isomers (it is D3, Δ or Λ). Its formula box typed d(Ru–N), which the panel does not
measure.
"""

from __future__ import annotations

import re

import mintmatter as mm

from .common import Figure, Plate, fact

RUBPY = "[Ru(bpy)₃]²⁺"


def rubpy3(*, legend: bool = True) -> object:
    ru = mm.build_rubpy3_3d()
    kw = {"bonds": ru["bonds"], "ring_fills": ru["ring_fills"], "azim": 36.0, "elev": 28.0, "perspective": 0.12,
          "render_style": "chimerax", "radius_scale": 0.58, "bond_radius": 0.125,
          "legend_items": [("Ru", "Ru"), ("N", "N"), ("C", "C"), ("H", "H")] if legend else None}  # fmt: skip
    p = mm.molecule3d(ru["coords"], ru["symbols"], **kw)
    n = int(re.search(r"N(\d+)", str(fact(p, "formula"))).group(1))
    return mm.molecule3d(ru["coords"], ru["symbols"], **kw, title=f"{RUBPY}: Ru chelated by {n} bipyridine N atoms")


def aspirin_charges(title: str = "Aspirin, model partial charges: the acetyl carbonyl C is most positive") -> object:
    a = mm.build_aspirin_esp_2d_data()
    vals = a["atom_values"]
    top = max(vals, key=vals.get)
    neighbours = sorted(a["atoms"][j][2] for i, j, _ in a["bonds"] if i == top) + sorted(
        a["atoms"][i][2] for i, j, _ in a["bonds"] if j == top)
    # The most positive atom is the acetyl carbonyl carbon (C bonded to two O and a methyl C).
    assert a["atoms"][top][2] == "C" and sorted(neighbours) == ["C", "O", "O"], neighbours
    return mm.molecule(
        a["atoms"], a["bonds"], atom_values=vals, atom_values_label="Model partial charge (e)",
        curved_arrows=a["curved_arrows"], annotations=a["annotations"],
        title=title,
    )  # fmt: skip


def make() -> Figure:
    pa, pb = rubpy3(), aspirin_charges()
    return Figure(
        takeaway="The acetyl carbonyl carbon is aspirin's most positive site, where Ser530 attacks",
        panels=[pa, pb],
        kicker="Coordination and mechanistic chemistry",
        subtitle=f"The D₃ {RUBPY} photoredox complex in 3D, and aspirin coloured by model atom charges",
        source="Structures and charges from the mintmatter example builders; the charges are model values, not DFT.",
        values={"formula_a": fact(pa, "formula"), "formula_b": fact(pb, "formula")},
    )  # fmt: skip


PLATES = [
    Plate("11", "acs_coordination", "acs", "double", make, "11_jacs_photoredox_and_esp_map.png", 178.0,
          "3D complex beside a 2D charge map; the map now says what it plots (model atom charges)"),
]
