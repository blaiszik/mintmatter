"""Plate 05, Nature double column (explain mode in the serif ``editorial`` style): a skeletal
formula with stereochemistry beside a molecule in 3D.

Oseltamivir from the 2D builder in ``mintmatter.examples``; caffeine from its 3D builder.
Formula, molar mass, ring and stereocentre counts are computed from the atoms and bonds.

Corrections against the prototype: its headline, subtitle and boxes described the renderer
("pure-NumPy", "ChimeraX AO + silhouettes", "ACS-1996"); they now describe the molecules.
"""

from __future__ import annotations

import mintmatter as mm

from .common import Figure, Plate, fact


def oseltamivir() -> object:
    d = mm.build_oseltamivir_2d_data()
    kw = {"highlight_regions": [([11, 12, 13, 14, 15, 16], "#0F766E", "3-pentyloxy group"),
                                ([3, 17, 18, 19, 4, 21], "#B84A27", "acetamido and amine")]}  # fmt: skip
    p = mm.molecule(d["atoms"], d["bonds"], **kw)
    n, formula = fact(p, "wedge_stereocentres"), fact(p, "formula")
    return mm.molecule(d["atoms"], d["bonds"], **kw, title=f"Oseltamivir, {formula}: {n} stereocentres on one ring")


def caffeine() -> object:
    c = mm.build_caffeine_3d()
    kw = {"bonds": c["bonds"], "azim": -24.0, "elev": 22.0, "render_style": "chimerax", "radius_scale": 0.62,
          "bond_radius": 0.145, "legend_items": [("C", "C"), ("N", "N"), ("O", "O"), ("H", "H")]}  # fmt: skip
    p = mm.molecule3d(c["coords"], c["symbols"], **kw)
    formula, m = fact(p, "formula"), fact(p, "molar_mass")
    return mm.molecule3d(c["coords"], c["symbols"], **kw, title=f"Caffeine, {formula} ({m:.2f} g/mol), in 3D")


def make() -> Figure:
    pa, pb = oseltamivir(), caffeine()
    n = fact(pa, "wedge_stereocentres")
    return Figure(
        takeaway=f"Oseltamivir's {n} stereocentres read from wedges in 2D; caffeine's shape reads in 3D",
        panels=[pa, pb],
        kicker="Molecular structure",
        subtitle="Skeletal formula with wedge and hash bonds, and a ball-and-stick model",
        source="Structures from the mintmatter example builders (oseltamivir 2D, caffeine 3D coordinates).",
        style="editorial",
        values={"stereocentres": n, "formula_a": fact(pa, "formula"), "molar_mass_b": fact(pb, "molar_mass")},
    )  # fmt: skip


PLATES = [
    Plate("05", "nature_molecules", "nature", "double", make, "05_nature_chem_iconic_molecules.png", 183.0,
          "A 2D skeletal formula and a 3D model in one Nature plate; serif screen style, journal manuscript"),
]
