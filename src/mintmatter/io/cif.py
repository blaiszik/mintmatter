"""CIF 1.1 reader: cell, sites, occupancies, symmetry expansion, space group.

Supported: several data blocks, loops, quoted and ``;``-delimited multi-line values, numbers
with standard uncertainties (``5.6402(3)``) and fractions (``1/3``), dotted (DDLm) tag names,
``_symmetry_equiv_pos_as_xyz`` and ``_space_group_symop_operation_xyz``. Save frames are skipped.
Not supported: CIF 2.0 lists, tables and triple-quoted strings (they read as plain tokens), and
Cartesian-only sites (``_atom_site_Cartn_x``), which raise ``ExplainError``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from ._elements import element
from ._errors import fail, where
from .datasets import SpaceGroup, Structure

_NUM = re.compile(r"^([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)(?:\(\d+\))?$")
_FRAC = re.compile(r"^([+-]?\d+)/(\d+)$")

_SYMOP_TAGS = (
    "_space_group_symop_operation_xyz",
    "_symmetry_equiv_pos_as_xyz",
)
_HM_TAGS = (
    "_space_group_name_h-m_alt",
    "_symmetry_space_group_name_h-m",
    "_space_group_name_h-m_full",
)
_HALL_TAGS = ("_space_group_name_hall", "_symmetry_space_group_name_hall")
_NUMBER_TAGS = ("_space_group_it_number", "_symmetry_int_tables_number")


@dataclass
class _Token:
    text: str
    line: int
    quoted: bool = False


@dataclass
class _Block:
    name: str
    line: int
    items: dict[str, Any] = field(default_factory=dict)   # tag -> str | None | list
    lines: dict[str, int] = field(default_factory=dict)   # tag -> line it appeared on


def _tokenize(text: str, path: object) -> list[_Token]:
    tokens: list[_Token] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith(";"):
            start = i + 1
            buf = [line[1:]]
            i += 1
            while i < len(lines) and not lines[i].startswith(";"):
                buf.append(lines[i])
                i += 1
            if i >= len(lines):
                fail(f"{where(path, start)}: multi-line text field is never closed.",
                     fix_hint="End the field with a line that starts with ';'.")
            tokens.append(_Token("\n".join(buf).strip(), start, quoted=True))
            _split_line(lines[i][1:], i + 1, tokens, path)
            i += 1
            continue
        _split_line(line, i + 1, tokens, path)
        i += 1
    return tokens


def _split_line(line: str, lineno: int, out: list[_Token], path: object) -> None:
    p, n = 0, len(line)
    while p < n:
        ch = line[p]
        if ch.isspace():
            p += 1
            continue
        if ch == "#":
            return
        if ch in "'\"":
            q = p + 1
            while True:
                q = line.find(ch, q)
                if q < 0:
                    fail(f"{where(path, lineno)}: quoted value is never closed.",
                         fix_hint=f"Close the {ch} quote on the same line, or use a ';' text field.")
                if q + 1 >= n or line[q + 1].isspace():
                    break
                q += 1
            out.append(_Token(line[p + 1:q], lineno, quoted=True))
            p = q + 1
            continue
        q = p
        while q < n and not line[q].isspace():
            q += 1
        out.append(_Token(line[p:q], lineno))
        p = q


def _is_reserved(tok: _Token) -> bool:
    if tok.quoted:
        return False
    low = tok.text.lower()
    return (low.startswith(("_", "data_", "save_")) or low in ("loop_", "global_", "stop_"))


def _norm_tag(tag: str) -> str:
    return tag.lower().replace(".", "_")


def _value(tok: _Token) -> str | None:
    if not tok.quoted and tok.text in ("?", "."):
        return None
    return tok.text


def parse_blocks(text: str, path: object = None) -> list[_Block]:
    """Split CIF text into data blocks of tag -> value (scalar) or list (loop column)."""
    tokens = _tokenize(text, path)
    blocks: list[_Block] = []
    i, n = 0, len(tokens)
    in_save = False
    while i < n:
        tok = tokens[i]
        low = tok.text.lower()
        if not tok.quoted and low.startswith("save_"):
            in_save = low != "save_"
            i += 1
            continue
        if in_save:
            i += 1
            continue
        if not tok.quoted and low.startswith("data_"):
            blocks.append(_Block(tok.text[5:], tok.line))
            i += 1
            continue
        if not tok.quoted and low == "global_":
            i += 1
            continue
        if not blocks:
            fail(f"{where(path, tok.line)}: content before the first data_ block.",
                 fix_hint="Start the file with a 'data_<name>' line (is this really a CIF?).")
        block = blocks[-1]
        if not tok.quoted and low == "loop_":
            i += 1
            tags: list[str] = []
            while i < n and not tokens[i].quoted and tokens[i].text.startswith("_"):
                tags.append(_norm_tag(tokens[i].text))
                i += 1
            if not tags:
                fail(f"{where(path, tok.line)}: loop_ has no tags.",
                     fix_hint="Follow loop_ with one or more _tag lines, then the values.")
            values: list[_Token] = []
            while i < n and not _is_reserved(tokens[i]):
                values.append(tokens[i])
                i += 1
            if len(values) % len(tags):
                fail(f"{where(path, tok.line)}: loop with {len(tags)} tags has {len(values)} "
                     "values, not a whole number of rows.",
                     fix_hint="Check for a missing value or an unquoted value containing spaces.")
            for k, tag in enumerate(tags):
                block.items[tag] = [_value(v) for v in values[k::len(tags)]]
                block.lines[tag] = tok.line
            continue
        if not tok.quoted and tok.text.startswith("_"):
            if i + 1 >= n or _is_reserved(tokens[i + 1]):
                fail(f"{where(path, tok.line)}: tag {tok.text} has no value.",
                     fix_hint="Give the tag a value, or '?' if it is unknown.")
            tag = _norm_tag(tok.text)
            block.items[tag] = _value(tokens[i + 1])
            block.lines[tag] = tok.line
            i += 2
            continue
        fail(f"{where(path, tok.line)}: value {tok.text!r} has no tag.",
             fix_hint="Quote values that contain spaces, and check loop rows are complete.")
    return blocks


def number(text: str | None) -> float | None:
    """CIF numeric value with an optional standard uncertainty in parentheses."""
    if text is None:
        return None
    t = text.strip()
    m = _NUM.match(t)
    if m:
        return float(m.group(1))
    m = _FRAC.match(t)
    if m and int(m.group(2)) != 0:
        return int(m.group(1)) / int(m.group(2))
    return None


def cell_matrix(a: float, b: float, c: float, alpha: float, beta: float, gamma: float) -> np.ndarray:
    """Lattice vectors as rows: a along x, b in the xy plane (the usual crystallographic setting)."""
    al, be, ga = np.radians([alpha, beta, gamma])
    ca, cb, cg, sg = np.cos(al), np.cos(be), np.cos(ga), np.sin(ga)
    cx = cb
    cy = (ca - cb * cg) / sg
    cz2 = 1.0 - cx * cx - cy * cy
    if cz2 <= 0:
        fail(f"Cell angles {alpha}, {beta}, {gamma} do not describe a 3-D cell.",
             fix_hint="Check _cell_angle_alpha, _beta and _gamma.")
    m = np.array([[a, 0.0, 0.0], [b * cg, b * sg, 0.0], [c * cx, c * cy, c * np.sqrt(cz2)]])
    m[np.abs(m) < 1e-10] = 0.0
    return m


def parse_symop(text: str) -> tuple[np.ndarray, np.ndarray]:
    """``"-x+1/2, y, z"`` -> (3x3 rotation, translation). Raises ValueError when unreadable."""
    parts = text.lower().replace(" ", "").split(",")
    if len(parts) != 3:
        raise ValueError(text)
    rot = np.zeros((3, 3))
    trans = np.zeros(3)
    for row, part in enumerate(parts):
        if not part:
            raise ValueError(text)
        for sign, term in re.findall(r"([+-]?)([^+-]+)", part):
            s = -1.0 if sign == "-" else 1.0
            if term[-1] in "xyz":
                coef = term[:-1].rstrip("*")
                value = float(Fraction(coef)) if coef else 1.0
                rot[row, "xyz".index(term[-1])] += s * value
            else:
                trans[row] += s * float(Fraction(term))
        if "".join(sign + term for sign, term in re.findall(r"([+-]?)([^+-]+)", part)) != part:
            raise ValueError(text)
    return rot, trans


def _first(block: _Block, tags: tuple[str, ...]) -> tuple[Any, str | None]:
    for t in tags:
        if t in block.items and block.items[t] is not None:
            return block.items[t], t
    return None, None


def _spacegroup(block: _Block) -> SpaceGroup | None:
    hm, _ = _first(block, _HM_TAGS)
    hall, _ = _first(block, _HALL_TAGS)
    num, _ = _first(block, _NUMBER_TAGS)
    if isinstance(hm, list):
        hm = hm[0]
    symbol = None
    if hm:
        symbol = re.sub(r"[:\s]*[HR12]$", "", hm.strip()) if ":" in hm else hm.strip()
        symbol = symbol.replace(" ", "")
    number_val = number(num if not isinstance(num, list) else num[0])
    if symbol is None and number_val is None and not hall:
        return None
    return SpaceGroup(symbol or (hall.strip() if isinstance(hall, str) else None),
                      int(number_val) if number_val else None)


def _is_p1(sg: SpaceGroup | None) -> bool:
    """No space group, or P1: the listed sites are the whole cell."""
    return sg is None or sg.number == 1 or (sg.symbol or "").replace(" ", "").upper() in ("P1", "")


def _has_atoms(block: _Block) -> bool:
    return all(f"_atom_site_fract_{k}" in block.items for k in "xyz")


def _select_block(blocks: list[_Block], block: str | int | None, path: object) -> _Block:
    if not blocks:
        fail(f"{where(path)}: no data_ block found.",
             fix_hint="Check that this is a CIF file; it must contain a 'data_<name>' line.")
    if isinstance(block, int):
        if not -len(blocks) <= block < len(blocks):
            fail(f"{where(path)}: block index {block} out of range ({len(blocks)} blocks).",
                 fix_hint=f"Pass block= between 0 and {len(blocks) - 1}, or a block name.")
        return blocks[block]
    if isinstance(block, str):
        for b in blocks:
            if b.name.lower() == block.lower():
                return b
        fail(f"{where(path)}: no data block named {block!r}.",
             fix_hint="Available blocks: " + ", ".join(b.name for b in blocks) + ".")
    for b in blocks:
        if _has_atoms(b):
            return b
    if any("_atom_site_cartn_x" in b.items for b in blocks):
        fail(f"{where(path)}: sites are given only as Cartesian coordinates.",
             fix_hint="Export the CIF with fractional coordinates (_atom_site_fract_x/y/z).")
    fail(f"{where(path)}: no data block lists atom sites with fractional coordinates.",
         fix_hint="Export the structure with an _atom_site loop (_atom_site_fract_x/y/z).")


def _ops(block: _Block, sg: SpaceGroup | None, path: object) -> list[tuple[np.ndarray, np.ndarray]]:
    raw, tag = _first(block, _SYMOP_TAGS)
    if raw is None:
        if _is_p1(sg):
            return [(np.eye(3), np.zeros(3))]
        fail(f"{where(path)}: block {block.name!r} names space group {sg} but lists no "
             "symmetry operations, so the asymmetric unit cannot be expanded.",
             fix_hint="Export the CIF with symmetry operations (_space_group_symop_operation_xyz;"
                      " VESTA, Mercury, ICSD and COD exports include them), or install the "
                      "optional pymatgen reader (pip install 'mintmatter[io]').",
             rule="matter_cif_no_symops")
    rows = raw if isinstance(raw, list) else [raw]
    ops = []
    for text in rows:
        try:
            ops.append(parse_symop(text or ""))
        except (ValueError, ZeroDivisionError):
            fail(f"{where(path, block.lines.get(tag))}: cannot read symmetry operation {text!r}.",
                 fix_hint="Operations look like '-x+1/2, y, z'; check the symop loop.")
    return ops


def _site_floats(block: _Block, tag: str, n: int, path: object, default: float | None) -> list:
    col = block.items.get(tag)
    if col is None:
        if default is None:
            fail(f"{where(path)}: {tag} is missing.", fix_hint=f"Add the {tag} column.")
        return [default] * n
    if not isinstance(col, list):
        col = [col]
    out = []
    for k, v in enumerate(col):
        x = number(v)
        if x is None:
            if default is not None and v is None:
                x = default
            else:
                fail(f"{where(path, block.lines.get(tag))}: {tag} row {k + 1} value {v!r} is "
                     "not a number.", fix_hint="Fix that value in the _atom_site loop.")
        out.append(x)
    return out


def _try_pymatgen(path: Path) -> Structure | None:
    try:
        from pymatgen.core import Structure as PmgStructure  # type: ignore[import-not-found]
    except ImportError:
        return None
    from dataclasses import replace

    from .adapters import from_pymatgen

    s = from_pymatgen(PmgStructure.from_file(str(path)))
    return replace(s, source={"path": str(path), "format": "cif", "reader": "pymatgen"})


def read_cif(path: str | Path, *, block: str | int | None = None, tol: float = 0.05) -> Structure:
    """Read a CIF into a :class:`Structure` with the symmetry operations applied.

    ``block`` selects a data block by name or index (default: the first with atom sites).
    Symmetry images closer than ``tol`` Å to an existing site of the same element are merged.
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    blocks = parse_blocks(text, path)
    blk = _select_block(blocks, block, path)
    if not _has_atoms(blk):
        fail(f"{where(path, blk.line)}: data block {blk.name!r} lists no atom sites with "
             "fractional coordinates.",
             fix_hint="Pick a block with an _atom_site loop: "
                      + ", ".join(b.name for b in blocks if _has_atoms(b)) + ".")

    cell_vals = []
    for key in ("length_a", "length_b", "length_c", "angle_alpha", "angle_beta", "angle_gamma"):
        raw = blk.items.get(f"_cell_{key}")
        val = number(raw if not isinstance(raw, list) else raw[0])
        if val is None and key.startswith("angle"):
            val = 90.0 if raw is None else None
        if val is None or val <= 0:
            fail(f"{where(path, blk.lines.get(f'_cell_{key}'))}: _cell_{key} is missing or "
                 f"not a positive number ({raw!r}).",
                 fix_hint="Give all three cell lengths (Å) and angles (degrees).")
        cell_vals.append(val)
    cell = cell_matrix(*cell_vals)

    sg = _spacegroup(blk)
    if _first(blk, _SYMOP_TAGS)[0] is None and not _is_p1(sg):
        fallback = _try_pymatgen(path)  # space-group name only: needs a symmetry table
        if fallback is not None:
            return fallback
    ops = _ops(blk, sg, path)

    xs = blk.items["_atom_site_fract_x"]
    n = len(xs) if isinstance(xs, list) else 1
    fx = _site_floats(blk, "_atom_site_fract_x", n, path, None)
    fy = _site_floats(blk, "_atom_site_fract_y", n, path, None)
    fz = _site_floats(blk, "_atom_site_fract_z", n, path, None)
    occ = _site_floats(blk, "_atom_site_occupancy", n, path, 1.0)
    labels = blk.items.get("_atom_site_label")
    types = blk.items.get("_atom_site_type_symbol")
    flags = blk.items.get("_atom_site_calc_flag")

    def col(c: Any, k: int) -> str | None:
        if c is None:
            return None
        return c[k] if isinstance(c, list) else c

    out_sym: list[str] = []
    out_frac: list[np.ndarray] = []
    out_occ: list[float] = []
    out_lab: list[str] = []
    for k in range(n):
        if (col(flags, k) or "").lower() == "dum":
            continue
        label = col(labels, k) or f"site{k + 1}"
        sym = element(col(types, k) or "") or element(label)
        if sym is None:
            fail(f"{where(path, blk.lines.get('_atom_site_fract_x'))}: cannot tell the element of "
                 f"site {label!r}.",
                 fix_hint="Add an _atom_site_type_symbol column, or start labels with the element.")
        base = np.array([fx[k], fy[k], fz[k]])
        for rot, trans in ops:
            f = (rot @ base + trans) % 1.0
            f[np.isclose(f, 1.0, atol=1e-8)] = 0.0
            dup = False
            for j in range(len(out_sym)):
                if out_sym[j] != sym:
                    continue
                d = f - out_frac[j]
                d -= np.round(d)
                if np.linalg.norm(d @ cell) < tol:
                    dup = True
                    break
            if not dup:
                out_sym.append(sym)
                out_frac.append(f)
                out_occ.append(float(occ[k]))
                out_lab.append(label)
    if not out_sym:
        fail(f"{where(path)}: block {blk.name!r} has no atoms.",
             fix_hint="Check the _atom_site loop.")
    frac = np.array(out_frac)
    return Structure(
        symbols=tuple(out_sym),
        cart=frac @ cell,
        cell=cell,
        frac=frac,
        spacegroup=sg,
        source={"path": str(path), "format": "cif", "block": blk.name, "n_symops": len(ops)},
        occupancy=np.array(out_occ),
        labels=tuple(out_lab),
    )
