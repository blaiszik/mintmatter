"""Plate 10, Nature double column: the MOF-5 cage beside its N2 isotherm.

The cage comes from ``mm.build_mof5_cage`` (eight Zn4O nodes on the corners of a 12.9 Å
cube, twelve BDC linkers on its edges), cleaned here so the atoms are chemistry: the
builder adds three free oxygen vertices per Zn to draw ZnO4 tetrahedra on top of the
carboxylate oxygens that already bond to it (96 spurious O atoms, giving Zn32C96O152), and
draws the linkers without hydrogen. The free vertices are dropped, H is added to each
ring, and the polyhedra drawn are the OZn4 tetrahedra of the μ4-oxo nodes: the fragment
is Zn32C96H48O56, eight Zn4O nodes and twelve C8H4O4 linkers. It is a cage fragment, not a
periodic cell, so no cell is drawn and no pore size is claimed (the prototype typed
"12.1 Å").

The isotherm is SYNTHETIC (Langmuir-type uptake). Correction against the prototype: it
typed a BET area of 3,520 m² g⁻¹ and V_pore = 1.41 cm³ g⁻¹; the same data give 3,990 and
1.52, which the panel now computes and the titles state.
"""

from __future__ import annotations

import mintmatter as mm
import numpy as np

from .common import Figure, Plate, fact


def mof5_fragment() -> dict:
    m = mm.build_mof5_cage(L=12.90)
    xyz, sym = np.asarray(m["coords"], float), list(m["symbols"])
    bonded = {i for b in m["bonds"] for i in b[:2]}
    keep = [i for i in range(len(sym)) if i in bonded]  # drops the free tetrahedron vertices
    index = {old: new for new, old in enumerate(keep)}
    coords, symbols = [xyz[i] for i in keep], [sym[i] for i in keep]
    bonds = [(index[a], index[b], o) for a, b, o in m["bonds"]]
    rings = [[index[i] for i in r] for r, _, _ in m["ring_fills"]]
    for ring in rings:  # H on the four ring carbons that carry no carboxylate
        ring_xyz = np.array([coords[i] for i in ring])
        mid = ring_xyz.mean(axis=0)
        for i in ring:
            heavy = [a if b == i else b for a, b, _ in bonds if i in (a, b)]
            if len(heavy) == 2:  # two ring neighbours only
                out = coords[i] - mid
                coords.append(coords[i] + 1.08 * out / np.linalg.norm(out))
                symbols.append("H")
                bonds.append((i, len(coords) - 1, 1.0))
    # OZn4 tetrahedra around each μ4-oxo oxygen (the O bonded to four Zn).
    polyhedra = []
    for o in (i for i, s in enumerate(symbols) if s == "O"):
        zn = [a if b == o else b for a, b, _ in bonds if o in (a, b) and symbols[a if b == o else b] == "Zn"]
        if len(zn) == 4:
            for tri in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
                polyhedra.append(([zn[t] for t in tri], "#2E6F9E", 0.55))
    return {"coords": np.array(coords), "symbols": symbols, "bonds": bonds, "polyhedra": polyhedra,
            "ring_fills": [(r, "#1A936F", 0.24) for r in rings], "pore_spheres": m["pore_spheres"]}  # fmt: skip


def cage() -> object:
    f = mof5_fragment()
    kw = {"bonds": f["bonds"], "polyhedra": f["polyhedra"], "ring_fills": f["ring_fills"],
          "pore_spheres": f["pore_spheres"], "azim": 22.0, "elev": 16.0, "perspective": 0.10, "render_style": "vesta",
          "radius_scale": 0.58, "bond_radius": 0.135, "show_cell": False, "show_axes": False,
          "legend_items": [("Zn", "Zn"), ("O", "O"), ("C", "C"), ("H", "H")]}  # fmt: skip
    p = mm.crystal(f["coords"], f["symbols"], **kw)
    return mm.crystal(f["coords"], f["symbols"], **kw,
                      title=f"MOF-5 cage fragment, {fact(p, 'formula')}: Zn4O nodes and BDC linkers")  # fmt: skip


def isotherm() -> object:
    p_rel = np.array([0.002, 0.006, 0.015, 0.03, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35, 0.48, 0.62, 0.76, 0.88, 0.96, 0.99])
    q_mof = 920.0 * (1.0 - np.exp(-p_rel / 0.018)) + 52.0 * p_rel + 18.0 * p_rel**6
    q_des = q_mof + 8.0 * np.exp(-(((p_rel - 0.45) / 0.22) ** 2))
    q_ac = 310.0 * (1.0 - np.exp(-p_rel / 0.045)) + 45.0 * p_rel
    args = (p_rel, q_mof)
    kw = {"uptake_des": q_des, "comparison": ("Activated carbon", p_rel, q_ac), "gas": "N₂", "temperature_k": 77.0,
          "series_label": "MOF-5"}  # fmt: skip
    p = mm.isotherm(*args, **kw)
    s, v = fact(p, "bet_area", "MOF-5"), fact(p, "pore_volume", "MOF-5")
    return mm.isotherm(*args, **kw, title=f"Type-I N₂ uptake: BET area {s:,.0f} m² g⁻¹, pore volume {v:.2f} cm³ g⁻¹")


def make() -> Figure:
    pa, pb = cage(), isotherm()
    s, ratio = fact(pb, "bet_area", "MOF-5"), fact(pb, "uptake_ratio")
    return Figure(
        takeaway=f"MOF-5 takes up {ratio:.1f} times the N₂ of activated carbon, a BET area of {s:,.0f} m² g⁻¹",
        panels=[pa, pb],
        kicker="Reticular chemistry",
        subtitle="The Zn4O(BDC)3 cage with its central pore, and the 77 K N₂ adsorption–desorption isotherm",
        source="Cage: mintmatter example builder (cleaned, see script). Isotherm: synthetic, not measured.",
        values={"bet_area": s, "pore_volume": fact(pb, "pore_volume", "MOF-5"), "uptake_ratio": ratio,
                "formula": fact(pa, "formula")},
    )  # fmt: skip


PLATES = [
    Plate("10", "nature_mof5", "nature", "double", make, "10_nature_mof5_reticular_pore.png", 183.0,
          "A 3D framework beside an isotherm; BET area and pore volume computed (the original typed 3,520)"),
]
