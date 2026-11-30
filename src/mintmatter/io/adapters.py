"""Optional adapters from pymatgen and ASE objects to :class:`Structure`.

Duck-typed: nothing here imports pymatgen or ASE, so they stay optional (``mintmatter[io]``).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._elements import element
from ._errors import fail
from .datasets import SpaceGroup, Structure


def from_pymatgen(obj: Any) -> Structure:
    """``pymatgen.core.Structure`` or ``Molecule`` -> :class:`Structure`.

    A disordered site becomes one atom per species at that position, with its occupancy.
    """
    sites = getattr(obj, "sites", None)
    if sites is None:
        fail(f"from_pymatgen: {type(obj).__name__} has no .sites.",
             fix_hint="Pass a pymatgen Structure or Molecule.")
    symbols: list[str] = []
    cart: list[np.ndarray] = []
    occ: list[float] = []
    for site in sites:
        species = getattr(site, "species", None)
        items = species.items() if species is not None else [(site.specie, 1.0)]
        for sp, amount in items:
            sym = element(str(getattr(sp, "symbol", sp)))
            if sym is None:
                fail(f"from_pymatgen: cannot read species {sp!r}.",
                     fix_hint="Only element species are supported (no dummy species).")
            symbols.append(sym)
            cart.append(np.asarray(site.coords, dtype=float))
            occ.append(float(amount))
    lattice = getattr(obj, "lattice", None)
    cell = np.asarray(lattice.matrix, dtype=float) if lattice is not None else None
    sg = None
    if cell is not None and hasattr(obj, "get_space_group_info"):
        try:
            symbol, number = obj.get_space_group_info()
            sg = SpaceGroup(str(symbol), int(number))
        except (ImportError, ValueError, TypeError, RuntimeError, AttributeError):  # no spglib
            sg = None
    return Structure(
        symbols=tuple(symbols),
        cart=np.array(cart),
        cell=cell,
        spacegroup=sg,
        source={"path": None, "format": "pymatgen"},
        occupancy=np.array(occ),
    )


def from_ase(obj: Any) -> Structure:
    """``ase.Atoms`` -> :class:`Structure`. A zero cell or all-False ``pbc`` gives a molecule."""
    if not hasattr(obj, "get_chemical_symbols") or not hasattr(obj, "get_positions"):
        fail(f"from_ase: {type(obj).__name__} is not an ase.Atoms.",
             fix_hint="Pass an ase.Atoms object (for example from ase.io.read).")
    symbols = tuple(obj.get_chemical_symbols())
    cart = np.asarray(obj.get_positions(), dtype=float)
    cell = np.asarray(obj.get_cell(), dtype=float) if hasattr(obj, "get_cell") else None
    pbc = np.asarray(getattr(obj, "pbc", [True, True, True]), dtype=bool)
    if cell is not None and (not pbc.any() or abs(float(np.linalg.det(cell))) < 1e-6):
        cell = None
    return Structure(symbols=symbols, cart=cart, cell=cell,
                     source={"path": None, "format": "ase"})
