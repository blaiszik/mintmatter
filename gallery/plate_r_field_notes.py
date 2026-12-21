"""Plate R. Field notes on two open quantum-chemistry datasets, OMol25 and OPoly26.

Grey clay models with one glossy colour, on notebook paper. Run all five, or name some::

    python gallery/plate_r_field_notes.py
    python gallery/plate_r_field_notes.py metals ions
"""

from __future__ import annotations

import sys
from collections import Counter
from typing import Any

import mintfig as mint
import numpy as np
from iconic_common import BLUE, GREEN, OCHRE, RED, credit, molecules, rows, ship

import mintmatter as mm

FOLDER = "plate_r_field_notes"
METAL_NAMES = {
    "Mn": "manganese", "Cu": "copper", "Mo": "molybdenum", "Pd": "palladium", "W": "tungsten", "Re": "rhenium",
    "Ir": "iridium", "Au": "gold", "Zr": "zirconium", "Os": "osmium", "Ru": "ruthenium", "Rh": "rhodium",
}  # fmt: skip
ION_NAMES = {"Na": "sodium", "K": "potassium", "Ca": "calcium"}
SHELL = {"Na": 3.0, "Ca": 3.0, "K": 3.3}  # Å, as in data/iconic/fetch.py


def _cluster(row: int) -> dict[str, Any]:
    return next(c for c in molecules("opoly26_clusters.json") if c["row"] == row)


def _largest_piece(symbols: list[str], pts: np.ndarray) -> list[int]:
    """Atoms of the largest bonded piece."""
    near: dict[int, set[int]] = {k: set() for k in range(len(symbols))}
    for a, b in mm.guess_bonds(mm.Structure(tuple(symbols), pts)).pairs:
        near[int(a)].add(int(b))
        near[int(b)].add(int(a))
    left, pieces = set(near), []
    while left:
        piece, todo = set(), [left.pop()]
        while todo:
            k = todo.pop()
            piece.add(k)
            todo += [j for j in near[k] if j not in piece]
        left -= piece
        pieces.append(sorted(piece))
    return max(pieces, key=len)


def metals() -> dict[str, Any]:
    """Twelve OMol25 metal complexes at one scale, the metal the only colour."""
    items = []
    for c in molecules("omol25_metals.json"):
        metal = next(s for s in c["symbols"] if s in METAL_NAMES)
        items.append({"name": METAL_NAMES[metal], "note": c["formula"], "symbols": c["symbols"], "coords": c["coords"],
                      "atom_colors": {metal: BLUE}})  # fmt: skip
    card = mint.poster(
        "Twelve metals, each held in a cage of its own",
        mm.specimens(items, columns=4, radius_scale=0.85),
        kicker="notes from OMol25",
        subtitle="Molecules from an open set of over 100 million quantum calculations, all drawn at one scale. Blue is the metal.",
        source=credit("omol25_metals.json") + ".", aspect="portrait", style="fieldnotes", panel_titles=False,
    )  # fmt: skip
    return ship(card, FOLDER, "r1_metal_cages")


def elements() -> dict[str, Any]:
    """How far a small random sample of OMol25 reaches across the periodic table."""
    data = rows("omol25_elements.csv")
    sampled = int(data[0]["sampled"])
    card = mint.poster(
        f"{sampled:,} molecules are enough to meet {len(data)} elements",
        mm.periodic_table({r["element"]: int(r["molecules"]) for r in data}, label="Molecules that hold the element", fmt=".0f", log=True),
        kicker="notes from OMol25",
        subtitle="Colour counts the molecules that hold each element, in a random sample. Pale grey tiles did not turn up.",
        source=credit("omol25_elements.csv") + ".", aspect="landscape", style="fieldnotes", panel_titles=False,
    )  # fmt: skip
    return ship(card, FOLDER, "r2_elements")


def ions() -> dict[str, Any]:
    """Three metal ions in OPoly26 and the oxygens that hold them."""
    table = rows("opoly26_ions.csv")
    held = Counter(r["nearest"] for r in table)
    items = []
    for row, ion in ((5461, "Na"), (333, "K"), (8106, "Ca")):
        c = _cluster(row)
        pts = np.array(c["coords"])
        at = c["symbols"].index(ion)
        away = np.linalg.norm(pts - pts[at], axis=1)
        keep = [k for k in range(len(pts)) if away[k] < 6.2 and c["symbols"][k] != "H"]
        slot = {k: j for j, k in enumerate(keep)}
        shell = [k for k in keep if c["symbols"][k] == "O" and away[k] < SHELL[ion]]
        near = mm.guess_bonds(mm.Structure(tuple(c["symbols"][k] for k in keep), pts[keep])).pairs
        items.append({
            "name": ION_NAMES[ion], "note": f"{len(shell)} oxygens within {SHELL[ion]:.1f} Å",
            "symbols": [c["symbols"][k] for k in keep], "coords": pts[keep].tolist(),
            "bonds": [[int(a), int(b)] for a, b in near if slot[at] not in (int(a), int(b))],
            "dashed": [[slot[at], slot[k]] for k in shell], "atom_colors": {ion: BLUE, "O": RED},
        })  # fmt: skip
    card = mint.poster(
        "An ion inside a soft material is held by oxygen",
        mm.specimens(items, columns=3, radius_scale=0.72),
        kicker="notes from OPoly26",
        subtitle=f"The nearest neighbour is oxygen for {held['O']} of the {len(table)} sodium, potassium and calcium ions "
                 "in 12,000 structures. Hydrogens are left out.",
        source=credit("opoly26_ions.csv") + ".", aspect="landscape", style="fieldnotes", panel_titles=False,
    )  # fmt: skip
    return ship(card, FOLDER, "r3_held_by_oxygen")


def polymers() -> dict[str, Any]:
    """Six OPoly26 structures, each coloured by the element that gives it its character."""
    items = []
    for row, element, name, colour in (
        (11648, "F", "fluorine", BLUE), (7718, "Cl", "chlorine", GREEN), (6748, "Br", "bromine", RED),
        (765, "S", "sulfur", OCHRE), (1583, "O", "oxygen", RED), (1465, "", "carbon and hydrogen only", BLUE),
    ):  # fmt: skip
        c = _cluster(row)
        n = c["symbols"].count(element)
        items.append({"name": name, "note": f"{n} of {len(c['symbols'])} atoms" if n else f"{len(c['symbols'])} atoms",
                      "symbols": c["symbols"], "coords": c["coords"], **({"atom_colors": {element: colour}} if element else {})})  # fmt: skip
    card = mint.poster(
        "Six pieces of soft matter, each marked by one element",
        mm.specimens(items, columns=3, radius_scale=1.0),
        kicker="notes from OPoly26",
        subtitle="Polymer fragments and the small molecules around them, from an open set of over 6 million quantum "
                 "calculations. All are drawn at one scale.",
        source=credit("opoly26_clusters.json") + ".", aspect="square", style="fieldnotes", panel_titles=False,
    )  # fmt: skip
    return ship(card, FOLDER, "r4_six_polymers")


def chain() -> dict[str, Any]:
    """One long conjugated chain, sulfur by sulfur."""
    c = _cluster(3635)
    pts = np.array(c["coords"])
    main = _largest_piece(c["symbols"], pts)
    span = float(np.linalg.norm(pts[main][:, None] - pts[main][None], axis=-1).max())
    sulfur = sum(c["symbols"][k] == "S" for k in main)
    card = mint.poster(
        f"One polymer chain, {span / 10:.0f} nanometres long, lined with sulfur",
        mm.specimens([{"name": "", "symbols": c["symbols"], "coords": c["coords"], "atom_colors": {"S": OCHRE}}], radius_scale=1.0),
        kicker="notes from OPoly26",
        subtitle=f"{len(main)} atoms in the chain, {sulfur} of them sulfur, in gold. The loose piece beside it is a separate fragment.",
        source=credit("opoly26_clusters.json") + ".", aspect="landscape", style="fieldnotes", panel_titles=False,
    )  # fmt: skip
    return ship(card, FOLDER, "r5_sulfur_chain")


PLATES = {f.__name__: f for f in (metals, elements, ions, polymers, chain)}

if __name__ == "__main__":
    for name in sys.argv[1:] or PLATES:
        PLATES[name]()
