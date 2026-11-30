"""Plate 13, a dark slide (``obsidian``, no journal): three 3D structures side by side, the
MOF-5 cage fragment of plate 10, the [Ru(bpy)3]2+ complex of plate 11 and C60. A screen
figure at mintfig's ``slide`` width, so it has no manuscript form. The prototype's
headline and subtitle described the renderer; they now describe the structures.
"""

from __future__ import annotations

import mintmatter as mm

from .common import Figure, Plate, fact
from .p10_mof5 import cage
from .p11_coordination import rubpy3


def c60() -> object:
    c = mm.build_c60_fullerene()
    kw = {"bonds": c["bonds"], "azim": 22.0, "elev": 16.0, "perspective": 0.11, "render_style": "chimerax",
          "radius_scale": 0.62, "bond_radius": 0.135, "atom_colors": {"C": "#24A19C"}}  # fmt: skip
    p = mm.molecule3d(c["coords"], c["symbols"], **kw)
    return mm.molecule3d(c["coords"], c["symbols"], **kw, title=f"C60: a closed cage of {fact(p, 'atoms_drawn')} carbons")


def make() -> Figure:
    pa, pb, pc = cage(), rubpy3(), c60()
    return Figure(
        takeaway="Three cages at three scales: a framework pore, a metal complex and a carbon cluster",
        panels=[pa, pb, pc],
        layout=[["a", "b", "c"]],
        kicker="Structures in 3D",
        subtitle="MOF-5 cage fragment with its pore, the D₃ Ru tris-bipyridine complex, and C60",
        source="Structures from the mintmatter example builders (MOF-5 fragment cleaned, see plate 10).",
        style="obsidian",
        values={"formula_a": fact(pa, "formula"), "formula_b": fact(pb, "formula"), "c60_atoms": fact(pc, "atoms_drawn")},
    )  # fmt: skip


PLATES = [
    Plate("13", "obsidian_triptych", None, None, make, "13_obsidian_3d_gallery_triptych.png", None,
          "Three 3D panels on a dark slide (screen figure, no journal)"),
]
