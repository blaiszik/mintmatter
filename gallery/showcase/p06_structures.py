"""Plate 06, Wiley double column (explain mode in the ``nordic`` style): three structures in
three drawing conventions: LiCoO2 as polyhedra, C60 as ball-and-stick, caffeine
space-filling.

LiCoO2 is now read from ``tests/fixtures/LiCoO2.cif`` (Akimoto et al., J. Solid State Chem.
141, 298 (1998)). The prototype drew it from a hand-built slab whose atoms gave the formula
Li9Co18O60 and no cell; its boxes and headline described the renderer.
"""

from __future__ import annotations

import mintmatter as mm

from .common import FIXTURES, Figure, Plate, fact

CIF = FIXTURES / "LiCoO2.cif"


def licoo2() -> object:
    kw = {"zone_axis": [1, 0, 0]}
    p = mm.crystal(CIF, **kw)
    d, sg = fact(p, "mean_bond_length", "Co–O"), fact(p, "space_group", provenance="supplied")
    return mm.crystal(CIF, **kw, title=f"LiCoO2 ({sg}): CoO6 layers, Co–O {d:.2f} Å")


def c60() -> object:
    c = mm.build_c60_fullerene()
    kw = {"bonds": c["bonds"], "azim": 22.0, "elev": 16.0, "render_style": "chimerax", "radius_scale": 0.62,
          "bond_radius": 0.135}  # fmt: skip
    p = mm.molecule3d(c["coords"], c["symbols"], **kw)
    return mm.molecule3d(c["coords"], c["symbols"], **kw, title=f"C60 cage, {fact(p, 'atoms_drawn')} atoms")


def caffeine() -> object:
    c = mm.build_caffeine_3d()
    kw = {"bonds": c["bonds"], "azim": -24.0, "elev": 22.0, "render_style": "cpk", "radius_scale": 0.64,
          "legend_items": [("C", "C"), ("N", "N"), ("O", "O"), ("H", "H")]}  # fmt: skip
    p = mm.molecule3d(c["coords"], c["symbols"], **kw)
    return mm.molecule3d(c["coords"], c["symbols"], **kw, title=f"Caffeine, {fact(p, 'formula')}, space-filling")


def make() -> Figure:
    pa, pb, pc = licoo2(), c60(), caffeine()
    return Figure(
        takeaway="A layered oxide, a carbon cage and a small molecule, each in the convention that suits it",
        panels=[pa, pb, pc],
        layout=[["a", "b", "c"]],
        kicker="3D structure conventions",
        subtitle="Coordination polyhedra, ball-and-stick, and van der Waals spheres",
        source="LiCoO2 from LiCoO2.cif (Akimoto 1998); C60 and caffeine from the mintmatter example builders.",
        style="nordic",
        values={"co_o": fact(pa, "mean_bond_length", "Co–O"), "c60_atoms": fact(pb, "atoms_drawn")},
    )  # fmt: skip


PLATES = [
    Plate("06", "wiley_structures", "wiley", "double", make, "06_vesta_chimerax_3d_materials.png", 180.0,
          "Three 3D conventions in a Wiley row at 10 pt; LiCoO2 read from its CIF"),
]
