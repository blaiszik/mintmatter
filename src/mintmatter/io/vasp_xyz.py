"""POSCAR/CONTCAR (VASP 5) and XYZ / extended XYZ readers."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ._elements import SYMBOLS, element
from ._errors import fail, parse_float, where
from .datasets import Structure


def read_poscar(path: str | Path) -> Structure:
    """VASP 5 POSCAR/CONTCAR: species line, Direct or Cartesian, any scale, selective dynamics.

    A negative scale is the cell volume in Å³; three scale values scale x, y and z. Velocity
    and predictor blocks after the coordinates are ignored. Selective-dynamics flags go to
    ``source["selective_dynamics"]`` as an (N, 3) bool list.
    """
    path = Path(path)
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 8:
        fail(f"{where(path)}: only {len(lines)} lines; a POSCAR needs at least 8.",
             fix_hint="Check that this is a complete POSCAR/CONTCAR file.")

    def floats(k: int, count: int, what: str) -> list[float]:
        toks = lines[k].split()
        if len(toks) < count:
            fail(f"{where(path, k + 1)}: expected {count} numbers for {what}, got {lines[k]!r}.",
                 fix_hint="Lines 3-5 hold the lattice vectors; line 2 the scale factor.")
        return [parse_float(t, path=path, line=k + 1, what=what) for t in toks[:count]]

    scale_toks = lines[1].split()
    scale = floats(1, 3 if len(scale_toks) >= 3 else 1, "the scale factor")
    lattice = np.array([floats(k, 3, "a lattice vector") for k in (2, 3, 4)])
    if len(scale) == 1 and scale[0] < 0:
        vol = abs(float(np.linalg.det(lattice)))
        if vol < 1e-9:
            fail(f"{where(path, 3)}: lattice vectors are coplanar.", fix_hint="Fix lines 3-5.")
        factor = np.full(3, (abs(scale[0]) / vol) ** (1.0 / 3.0))
    elif len(scale) == 1:
        factor = np.full(3, scale[0])
    else:
        factor = np.array(scale)
    if np.any(factor <= 0):
        fail(f"{where(path, 2)}: scale factor {lines[1].strip()!r} must be positive "
             "(or a single negative volume).", fix_hint="Fix line 2 of the POSCAR.")
    cell = lattice * factor[None, :]

    species_toks = lines[5].split()
    if not species_toks or re.fullmatch(r"\d+", species_toks[0]):
        fail(f"{where(path, 6)}: no species line (this looks like a VASP 4 file).",
             fix_hint="Add a line naming the species (e.g. 'Li Co O') above the counts "
                      "line, as VASP 5 and later write it.")
    species = []
    for tok in species_toks:
        name = tok.split("_")[0].split("/")[0]
        sym = element(name)
        if sym is None or sym != name:
            fail(f"{where(path, 6)}: {tok!r} is not an element symbol.",
                 fix_hint="Line 6 must list element symbols, e.g. 'Li Co O'.")
        species.append(sym)
    count_toks = lines[6].split()
    try:
        counts = [int(t) for t in count_toks[: len(species)]]
    except ValueError:
        fail(f"{where(path, 7)}: atom counts {lines[6].strip()!r} are not integers.",
             fix_hint="Line 7 gives the number of atoms of each species.")
    if len(counts) != len(species):
        fail(f"{where(path, 7)}: {len(species)} species but {len(counts)} counts.",
             fix_hint="Give one count per species on line 7.")

    k = 7
    selective = lines[k].strip()[:1].lower() == "s"
    if selective:
        k += 1
    if k >= len(lines) or not lines[k].strip():
        fail(f"{where(path, k + 1)}: missing the Direct/Cartesian line.",
             fix_hint="Add 'Direct' or 'Cartesian' before the coordinates.")
    cartesian = lines[k].strip()[:1].lower() in ("c", "k")
    k += 1
    n = sum(counts)
    if len(lines) < k + n:
        fail(f"{where(path)}: expected {n} coordinate lines after line {k}, found "
             f"{max(0, len(lines) - k)}.", fix_hint="Check the counts on line 7.")
    coords = np.empty((n, 3))
    flags: list[list[bool]] = []
    for a in range(n):
        toks = lines[k + a].split()
        if len(toks) < 3:
            fail(f"{where(path, k + a + 1)}: expected x y z, got {lines[k + a]!r}.",
                 fix_hint="Each atom line holds three coordinates.")
        coords[a] = [parse_float(t, path=path, line=k + a + 1, what="coordinate") for t in toks[:3]]
        if selective:
            if len(toks) < 6 or any(t.upper() not in ("T", "F") for t in toks[3:6]):
                fail(f"{where(path, k + a + 1)}: selective dynamics needs three T/F flags.",
                     fix_hint="Add 'T T T' (free) or 'F F F' (fixed) after the coordinates.")
            flags.append([t.upper() == "T" for t in toks[3:6]])
    if cartesian:
        cart = coords * factor[None, :]
        frac = np.linalg.solve(cell.T, cart.T).T
    else:
        frac = coords
        cart = frac @ cell
    symbols = tuple(s for s, c in zip(species, counts) for _ in range(c))
    src = {"path": str(path), "format": "poscar", "comment": lines[0].strip()}
    if selective:
        src["selective_dynamics"] = flags
    return Structure(symbols=symbols, cart=cart, cell=cell, frac=frac, source=src)


_KV = re.compile(r"""(\w+)\s*=\s*("[^"]*"|'[^']*'|\{[^}]*\}|\S+)""")


def _species(tok: str, path: Path, line: int) -> str:
    if tok.isdigit():
        z = int(tok)
        if 0 < z < len(SYMBOLS):
            return SYMBOLS[z]
    sym = element(tok)
    if sym is None:
        fail(f"{where(path, line)}: {tok!r} is not an element symbol or atomic number.",
             fix_hint="Each atom line starts with the element, e.g. 'O 0.0 0.0 0.0'.")
    return sym


def read_xyz(path: str | Path, *, frame: int = 0) -> Structure:
    """XYZ or extended XYZ (``Lattice="..."``, ``Properties=species:S:1:pos:R:3...``).

    Reads one frame (``frame=``, default the first) of a multi-frame file. A ``Lattice`` key
    gives a periodic structure unless ``pbc="F F F"``. Other per-atom properties are ignored;
    their names and the comment-line keys go to ``source["properties"]`` and ``source["info"]``.
    """
    path = Path(path)
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    start = 0
    for f in range(frame + 1):
        while start < len(lines) and not lines[start].strip():
            start += 1
        if start >= len(lines):
            fail(f"{where(path)}: frame {frame} not found ({f} frames in the file).",
                 fix_hint="Pass a frame index that exists.")
        try:
            n = int(lines[start].split()[0])
        except (ValueError, IndexError):
            fail(f"{where(path, start + 1)}: first line of an XYZ frame must be the atom count, "
                 f"got {lines[start].strip()!r}.", fix_hint="Start each frame with the count.")
        if n <= 0 or start + 2 + n > len(lines):
            fail(f"{where(path, start + 1)}: frame declares {n} atoms but the file has "
                 f"{max(0, len(lines) - start - 2)} lines after the comment.",
                 fix_hint="Fix the atom count, or the number of atom lines.")
        if f < frame:
            start += 2 + n
    comment = lines[start + 1]
    info = {m.group(1): m.group(2).strip("\"'{}") for m in _KV.finditer(comment)}
    keys = {k.lower(): k for k in info}

    cell = None
    if "lattice" in keys:
        vals = info[keys["lattice"]].split()
        if len(vals) != 9:
            fail(f"{where(path, start + 2)}: Lattice needs 9 numbers, got {len(vals)}.",
                 fix_hint='Write Lattice="ax ay az bx by bz cx cy cz".')
        cell = np.array([parse_float(v, path=path, line=start + 2, what="Lattice") for v in vals])
        cell = cell.reshape(3, 3)
        pbc = info.get(keys.get("pbc", ""), "T T T").split()
        if pbc and all(p.upper() in ("F", "FALSE", "0") for p in pbc):
            cell = None

    sp_col, pos_col, names = 0, 1, ["species", "pos"]
    if "properties" in keys:
        spec = info[keys["properties"]].split(":")
        if len(spec) % 3:
            fail(f"{where(path, start + 2)}: Properties must be name:type:count triples.",
                 fix_hint="e.g. Properties=species:S:1:pos:R:3")
        col, names, sp_col, pos_col = 0, [], -1, -1
        for name, _typ, count in zip(spec[::3], spec[1::3], spec[2::3]):
            if name.lower() == "species":
                sp_col = col
            elif name.lower() == "pos":
                pos_col = col
            names.append(name)
            col += int(count)
        if sp_col < 0 or pos_col < 0:
            fail(f"{where(path, start + 2)}: Properties lacks species or pos.",
                 fix_hint="Include species:S:1 and pos:R:3 in Properties.")

    symbols, cart = [], np.empty((n, 3))
    for a in range(n):
        ln = start + 2 + a
        toks = lines[ln].split()
        if len(toks) < max(sp_col + 1, pos_col + 3):
            fail(f"{where(path, ln + 1)}: too few columns in {lines[ln]!r}.",
                 fix_hint="Each atom line needs the element and x y z.")
        symbols.append(_species(toks[sp_col], path, ln + 1))
        cart[a] = [parse_float(t, path=path, line=ln + 1, what="coordinate")
                   for t in toks[pos_col:pos_col + 3]]
    extra = {k: v for k, v in info.items() if k.lower() not in ("lattice", "properties")}
    src = {"path": str(path), "format": "extxyz" if keys else "xyz", "frame": frame,
           "properties": names, "info": extra}
    if not keys:
        src["comment"] = comment.strip()
    return Structure(symbols=tuple(symbols), cart=cart, cell=cell, source=src)

