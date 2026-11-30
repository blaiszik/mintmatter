"""BioLogic EC-Lab ``.mpt`` and Gamry ``.DTA`` text exports.

Both return :class:`Echem` (potential V, current mA, time s, capacity mA·h) or, for impedance
data, :class:`Impedance` (Hz, Ω, signed Im(Z)).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ._errors import fail, where
from .datasets import Echem, Impedance

_TECHNIQUES = (
    (re.compile(r"impedance|\bPEIS\b|\bGEIS\b|EISPOT|EISGALV", re.IGNORECASE), "peis"),
    (re.compile(r"cyclic voltammetry|^CV$|\bCV\b", re.IGNORECASE), "cv"),
    (re.compile(r"galvanostatic cycling|\bGCPL\b|charge.?discharge", re.IGNORECASE), "gcd"),
    (re.compile(r"linear sweep|\bLSV\b|potentiodynamic", re.IGNORECASE), "lsv"),
    (re.compile(r"chronoamperometry|CHRONOA\b", re.IGNORECASE), "ca"),
    (re.compile(r"chronopotentiometry|CHRONOP\b", re.IGNORECASE), "cp"),
    (re.compile(r"open circuit|\bOCV\b|CORPOT", re.IGNORECASE), "ocv"),
)

# (column name, factor to the canonical unit)
_MPT_POTENTIAL = (("Ewe/V", 1.0), ("<Ewe>/V", 1.0), ("<Ewe/V>", 1.0), ("Ewe/mV", 1e-3),
                  ("Ecell/V", 1.0))
_MPT_CURRENT = (("<I>/mA", 1.0), ("I/mA", 1.0), ("<I>/A", 1e3), ("I/A", 1e3),
                ("<I>/µA", 1e-3), ("I/µA", 1e-3), ("<I>/uA", 1e-3), ("I/uA", 1e-3))
_MPT_CAPACITY = (("Q charge/discharge/mA.h", 1.0), ("Capacity/mA.h", 1.0),
                 ("(Q-Qo)/mA.h", 1.0), ("(Q-Qo)/C", 1.0 / 3.6))


def _mode(text: str) -> str:
    for rx, mode in _TECHNIQUES:
        if rx.search(text):
            return mode
    return "other"


def _numbers(rows: list[tuple[int, list[str]]], ncol: int, path: Path,
             required: list[int] | None = None) -> np.ndarray:
    """Rows of tokens -> float table. Columns in ``required`` (default: all) must be numeric;
    others (Gamry's ``Over`` status flags) become NaN when they are not numbers."""
    out = np.full((len(rows), ncol), np.nan)
    strict = set(range(ncol)) if required is None else set(required)
    for r, (lineno, toks) in enumerate(rows):
        if len(toks) != ncol:
            fail(f"{where(path, lineno)}: {len(toks)} values but the header names {ncol} columns.",
                 fix_hint="The export is truncated or a row is damaged; re-export the data.")
        for c, tok in enumerate(toks):
            t = tok.strip().replace(",", ".")
            try:
                out[r, c] = float(t) if t else np.nan
            except ValueError:
                if c in strict:
                    fail(f"{where(path, lineno)}: non-numeric value {tok.strip()!r} in column "
                         f"{c + 1}.", fix_hint="Remove text from the data rows, or re-export.")
    return out


def _pick(names: list[str], table: np.ndarray, options: tuple) -> np.ndarray | None:
    for name, factor in options:
        if name in names:
            return table[:, names.index(name)] * factor
    return None


def read_mpt(path: str | Path) -> Echem | Impedance:
    """BioLogic EC-Lab ASCII export. Returns :class:`Impedance` when ``freq/Hz``, ``Re(Z)/Ohm``
    and ``-Im(Z)/Ohm`` are present, else :class:`Echem` (``mode`` from the technique name)."""
    path = Path(path)
    lines = path.read_text(encoding="latin-1").splitlines()
    if not lines:
        fail(f"{where(path)}: empty file.", fix_hint="Export the data from EC-Lab again.")
    nheader = 1
    if "ASCII FILE" in lines[0].upper():
        m = re.search(r"header lines\s*:\s*(\d+)", lines[1] if len(lines) > 1 else "", re.IGNORECASE)
        if not m:
            fail(f"{where(path, 2)}: expected 'Nb header lines : N'.",
                 fix_hint="Export with EC-Lab 'Export as text' and keep the header.")
        nheader = int(m.group(1))
        if nheader < 3 or nheader > len(lines):
            fail(f"{where(path, 2)}: header line count {nheader} does not fit a "
                 f"{len(lines)}-line file.", fix_hint="The export is truncated; re-export.")
    header_text = "\n".join(lines[: nheader - 1])
    names = [c.strip() for c in lines[nheader - 1].rstrip("\t ").split("\t")]
    if len(names) < 2:
        fail(f"{where(path, nheader)}: column header {lines[nheader - 1]!r} is not tab-separated.",
             fix_hint="EC-Lab exports use tabs between columns.")
    rows = [(k + 1, lines[k].rstrip("\t ").split("\t")) for k in range(nheader, len(lines))
            if lines[k].strip()]
    if not rows:
        fail(f"{where(path)}: header but no data rows.", fix_hint="Re-export with the data.")
    table = _numbers(rows, len(names), path)
    reference = None
    m = re.search(r"^Reference electrode\s*:\s*(.+)$", header_text, re.MULTILINE | re.IGNORECASE)
    if m and m.group(1).strip():
        reference = m.group(1).strip()
    src = {"path": str(path), "format": "biologic_mpt", "columns": names,
           "technique": _mode(header_text)}

    if {"freq/Hz", "Re(Z)/Ohm", "-Im(Z)/Ohm"} <= set(names):
        return Impedance(
            frequency=table[:, names.index("freq/Hz")],
            z_real=table[:, names.index("Re(Z)/Ohm")],
            z_imag=-table[:, names.index("-Im(Z)/Ohm")],
            source=src,
        )
    potential = _pick(names, table, _MPT_POTENTIAL)
    if potential is None:
        fail(f"{where(path, nheader)}: no potential column (Ewe/V or <Ewe>/V) in {names}.",
             fix_hint="Export the working-electrode potential (Ewe) with the data.")
    cycle = table[:, names.index("cycle number")] if "cycle number" in names else None
    return Echem(
        potential=potential,
        current=_pick(names, table, _MPT_CURRENT),
        time=table[:, names.index("time/s")] if "time/s" in names else None,
        cycle=None if cycle is None else np.nan_to_num(cycle).astype(int),
        capacity=_pick(names, table, _MPT_CAPACITY),
        mode=src["technique"],
        reference=reference,
        source=src,
    )


_CURRENT_UNITS = {"A": 1e3, "mA": 1.0, "uA": 1e-3, "µA": 1e-3, "nA": 1e-6}
_POTENTIAL_UNITS = {"V": 1.0, "mV": 1e-3}


def read_dta(path: str | Path) -> Echem | Impedance:
    """Gamry ``.DTA``. ``CURVE<n>`` tables are concatenated into :class:`Echem` with ``cycle``
    from the ``Cycle`` column or the table number; a ``ZCURVE`` table gives :class:`Impedance`."""
    path = Path(path)
    lines = path.read_text(encoding="latin-1").splitlines()
    if not lines or lines[0].strip().upper() != "EXPLAIN":
        fail(f"{where(path, 1)}: a Gamry .DTA file starts with 'EXPLAIN'.",
             fix_hint="Pass the .DTA file written by Gamry Framework.")
    header: dict[str, str] = {}
    tables: list[tuple[str, int, list[str], list[str], list[tuple[int, list[str]]]]] = []
    k = 1
    while k < len(lines):
        line = lines[k]
        toks = line.split("\t")
        key = toks[0].strip()
        if key and len(toks) > 1 and toks[1].strip().upper() == "TABLE":
            if k + 2 >= len(lines):
                fail(f"{where(path, k + 1)}: table {key} has no column header.",
                     fix_hint="The export is truncated; re-export.")
            names = [t.strip() for t in lines[k + 1].strip("\t\r\n ").split("\t")]
            units = [t.strip() for t in lines[k + 2].strip("\t\r\n ").split("\t")]
            rows = []
            j = k + 3
            while j < len(lines) and lines[j].startswith(("\t", " ")) and lines[j].strip():
                rows.append((j + 1, lines[j].strip("\t\r\n ").split("\t")))
                j += 1
            tables.append((key.upper(), k + 1, names, units, rows))
            k = j
            continue
        if key and len(toks) > 1:
            header[key.upper()] = toks[2 if len(toks) > 2 else 1].strip()
        k += 1
    tag = header.get("TAG", "")
    src = {"path": str(path), "format": "gamry_dta", "tag": tag, "title": header.get("TITLE", "")}
    z = next((t for t in tables if t[0] == "ZCURVE"), None)
    if z is not None:
        _, line0, names, _units, rows = z
        if not rows:
            fail(f"{where(path, line0)}: ZCURVE has no rows.", fix_hint="Re-export the data.")
        need = ("Freq", "Zreal", "Zimag")
        if not all(n in names for n in need):
            fail(f"{where(path, line0 + 1)}: ZCURVE lacks Freq, Zreal or Zimag ({names}).",
                 fix_hint="Re-export the impedance data from Gamry Framework.")
        tab = _numbers(rows, len(names), path, [names.index(n) for n in need])
        src["columns"] = names
        return Impedance(frequency=tab[:, names.index("Freq")],
                         z_real=tab[:, names.index("Zreal")],
                         z_imag=tab[:, names.index("Zimag")], source=src)
    curves = [t for t in tables if re.fullmatch(r"CURVE\d*", t[0])]
    if not curves:
        fail(f"{where(path)}: no CURVE or ZCURVE table.",
             fix_hint="The file holds no measured data; check the experiment finished.")
    parts: dict[str, list[np.ndarray]] = {"E": [], "I": [], "T": [], "C": []}
    for name, line0, names, units, rows in curves:
        if not rows:
            continue
        if "Vf" not in names:
            fail(f"{where(path, line0 + 1)}: {name} has no Vf (potential) column ({names}).",
                 fix_hint="Re-export the data from Gamry Framework.")
        tab = _numbers(rows, len(names), path,
                       [names.index(n) for n in ("Vf", "Im", "T", "Cycle") if n in names])
        unit = dict(zip(names, units))
        e_unit = unit.get("Vf", "V").split()[0] if unit.get("Vf") else "V"
        parts["E"].append(tab[:, names.index("Vf")] * _POTENTIAL_UNITS.get(e_unit, 1.0))
        if "Im" in names:
            scale = _CURRENT_UNITS.get(unit.get("Im", "A"), 1e3)
            parts["I"].append(tab[:, names.index("Im")] * scale)
        if "T" in names:
            parts["T"].append(tab[:, names.index("T")])
        num = re.sub(r"\D", "", name)
        cyc = (tab[:, names.index("Cycle")] if "Cycle" in names
               else np.full(len(tab), int(num or 1)))
        parts["C"].append(cyc.astype(int))
    if not parts["E"]:
        fail(f"{where(path)}: CURVE tables have no rows.", fix_hint="Re-export the data.")
    full = {k: np.concatenate(v) if v and len(v) == len(parts["E"]) else None
            for k, v in parts.items()}
    return Echem(potential=full["E"], current=full["I"], time=full["T"], cycle=full["C"],
                 mode=_mode(tag), reference=None, source=src)
