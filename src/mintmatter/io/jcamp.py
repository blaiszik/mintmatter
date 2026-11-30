"""JCAMP-DX 4.24 / 5.01 reader for 1-D spectra.

Supported: ``##XYDATA=(X++(Y..Y))`` in AFFN and in the compressed ASDF forms (SQZ, DIF, DUP,
with the DIF Y-check), ``##XYPOINTS`` and ``##PEAK TABLE`` in (XY..XY) / (XYW..XYW),
``##XFACTOR`` / ``##YFACTOR``, ``##FIRSTX`` / ``##LASTX`` / ``##NPOINTS`` / ``##DELTAX``, ``$$``
comments, and linked files (the first block with data is read). ``##NTUPLES`` (2-D NMR, MS
series) raises ``ExplainError``.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ._errors import fail, where
from .datasets import Spectrum

_SQZ = {"@": 0, **{c: i + 1 for i, c in enumerate("ABCDEFGHI")},
        **{c: -(i + 1) for i, c in enumerate("abcdefghi")}}
_DIF = {"%": 0, **{c: i + 1 for i, c in enumerate("JKLMNOPQR")},
        **{c: -(i + 1) for i, c in enumerate("jklmnopqr")}}
_DUP = {**{c: i + 1 for i, c in enumerate("STUVWXYZ")}, "s": 9}
_AFFN = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_AFFN_PLAIN = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)")  # in ASDF lines 'E' is SQZ +5

_XUNITS = {
    "1/CM": ("wavenumber", "cm^-1"), "CM-1": ("wavenumber", "cm^-1"),
    "NANOMETERS": ("wavelength", "nm"), "NM": ("wavelength", "nm"),
    "MICROMETERS": ("wavelength", "µm"), "HZ": ("frequency", "Hz"),
    "PPM": ("chemical_shift", "ppm"), "M/Z": ("mz", "m/z"), "EV": ("energy", "eV"),
    "SECONDS": ("time", "s"), "DEGREES": ("two_theta", "°"), "2THETA": ("two_theta", "°"),
}
_YUNITS = {"ARBITRARYUNITS": "a.u.", "ARBITRARY UNITS": "a.u."}


def _label(raw: str) -> str:
    return re.sub(r"[\s\-/_]", "", raw).upper()


def _decode_line(line: str, path: Path, lineno: int) -> tuple[list[float], bool]:
    """Numbers on one data line (first is X) and whether the line ended in DIF form."""
    tokens = [t for t in re.split(r"[\s,;]+", line.strip()) if t]
    if tokens and all(_AFFN.fullmatch(t) for t in tokens):
        return [float(t) for t in tokens], False
    vals: list[float] = []
    mode = "abs"
    last_diff = 0.0
    i, n = 0, len(line)
    while i < n:
        c = line[i]
        if c in " \t,;":
            i += 1
            continue
        if c in _DUP:
            j = i + 1
            while j < n and line[j].isdigit():
                j += 1
            count = int(str(_DUP[c]) + line[i + 1:j])
            if not vals:
                fail(f"{where(path, lineno)}: DUP character before any value.",
                     fix_hint="The data line is corrupt; re-export the spectrum.")
            for _ in range(count - 1):
                vals.append(vals[-1] + (last_diff if mode == "dif" else 0.0))
            i = j
            continue
        if c in _SQZ or c in _DIF:
            digit = _SQZ.get(c, _DIF.get(c))
            mode = "dif" if c in _DIF else "abs"
            j = i + 1
            while j < n and (line[j].isdigit() or line[j] == "."):
                j += 1
            mag = float(f"{abs(digit)}{line[i + 1:j]}")
            value = -mag if digit < 0 else mag
        elif c in "+-.0123456789":
            m = _AFFN_PLAIN.match(line, i)
            if not m:
                fail(f"{where(path, lineno)}: cannot read {line[i:i + 12]!r}.",
                     fix_hint="The data line is corrupt; re-export the spectrum.")
            value, j, mode = float(m.group(0)), m.end(), "abs"
        else:
            fail(f"{where(path, lineno)}: unexpected character {c!r} in compressed data.",
                 fix_hint="The data line is corrupt; re-export the spectrum.")
        if mode == "dif":
            if not vals:
                fail(f"{where(path, lineno)}: DIF value with no preceding value.",
                     fix_hint="The data line is corrupt; re-export the spectrum.")
            last_diff = value
            value = vals[-1] + value
        vals.append(value)
        i = j
    return vals, mode == "dif"


def _blocks(lines: list[str]) -> list[dict]:
    """Each block: {"ldr": {label: value}, "data": (label, value, [(lineno, text)])}."""
    blocks: list[dict] = []
    cur: dict | None = None
    data_lines: list[tuple[int, str]] | None = None
    for k, raw in enumerate(lines, start=1):
        line = raw.split("$$", 1)[0].rstrip()
        if line.lstrip().startswith("##"):
            label, _, value = line.lstrip()[2:].partition("=")
            lab = _label(label)
            data_lines = None
            if lab == "TITLE":
                cur = {"ldr": {}, "data": None, "line": k}
                blocks.append(cur)
            if cur is None:
                continue
            if lab == "END":
                cur = None
                continue
            cur["ldr"][lab] = value.strip()
            if lab in ("XYDATA", "XYPOINTS", "PEAKTABLE") and cur["data"] is None:
                data_lines = []
                cur["data"] = (lab, value.strip(), data_lines, k)
        elif data_lines is not None and line.strip():
            data_lines.append((k, line))
    return blocks


def read_jcamp(path: str | Path) -> Spectrum:
    """Read the first spectrum in a JCAMP-DX file into a :class:`Spectrum`."""
    path = Path(path)
    lines = path.read_text(encoding="latin-1").splitlines()
    blocks = _blocks(lines)
    if not blocks:
        fail(f"{where(path)}: no ##TITLE= record; this is not a JCAMP-DX file.",
             fix_hint="JCAMP-DX files start with '##TITLE='.")
    if any("NTUPLES" in b["ldr"] for b in blocks) and not any(b["data"] for b in blocks):
        fail(f"{where(path)}: ##NTUPLES data (2-D NMR or MS series) is not supported.",
             fix_hint="Export a 1-D spectrum as ##XYDATA=(X++(Y..Y)), or read it with nmrglue.")
    block = next((b for b in blocks if b["data"]), None)
    if block is None:
        fail(f"{where(path)}: no ##XYDATA, ##XYPOINTS or ##PEAK TABLE record.",
             fix_hint="Export the spectrum with its data table.")
    ldr = block["ldr"]

    def num(key: str, default: float | None = None) -> float | None:
        if key not in ldr:
            return default
        try:
            return float(ldr[key].replace(",", "."))
        except ValueError:
            fail(f"{where(path)}: ##{key}={ldr[key]!r} is not a number.",
                 fix_hint=f"Fix the ##{key} record.")

    xf, yf = num("XFACTOR", 1.0), num("YFACTOR", 1.0)
    label, form, data, line0 = block["data"]
    if not data:
        fail(f"{where(path, line0)}: ##{label} has no data lines.",
             fix_hint="Check that the data table follows the record.")
    compact = form.replace(" ", "").upper()
    if label == "XYDATA":
        if "X++(Y..Y)" not in compact:
            fail(f"{where(path, line0)}: ##XYDATA={form} is not supported.",
                 fix_hint="Only the (X++(Y..Y)) table form is supported.")
        ys: list[float] = []
        xs_line: list[tuple[float, int]] = []
        prev_dif = False
        for lineno, text in data:
            vals, dif = _decode_line(text, path, lineno)
            if len(vals) < 2:
                continue
            y_here = vals[1:]
            if prev_dif and ys:
                if abs(y_here[0] - ys[-1]) > 1e-6 * max(1.0, abs(ys[-1])):
                    fail(f"{where(path, lineno)}: DIF Y-check failed ({y_here[0]:g} vs "
                         f"{ys[-1]:g}).", fix_hint="The compressed data are corrupt; re-export.")
                y_here = y_here[1:]
            xs_line.append((vals[0], len(y_here)))
            ys.extend(y_here)
            prev_dif = dif
        y = np.array(ys) * yf
        npts = num("NPOINTS")
        first, last = num("FIRSTX"), num("LASTX")
        if npts is not None and int(npts) != len(y):
            fail(f"{where(path)}: ##NPOINTS={int(npts)} but the table holds {len(y)} values.",
                 fix_hint="The file is truncated or the compression was decoded wrongly.")
        if first is not None and last is not None and len(y) > 1:
            x = np.linspace(first, last, len(y))
        else:
            dx = num("DELTAX")
            if dx is None and len(xs_line) > 1 and xs_line[0][1]:
                dx = (xs_line[1][0] - xs_line[0][0]) * xf / xs_line[0][1]
            if dx is None:
                fail(f"{where(path)}: cannot place X values (no FIRSTX/LASTX or DELTAX).",
                     fix_hint="Add ##FIRSTX, ##LASTX and ##NPOINTS records.")
            x = xs_line[0][0] * xf + dx * np.arange(len(y))
    else:
        per = 3 if ("XYW" in compact or "XYM" in compact) else 2
        nums: list[float] = []
        for lineno, text in data:
            found = _AFFN.findall(text)
            if not found and text.strip():
                fail(f"{where(path, lineno)}: {text.strip()!r} holds no numbers.",
                     fix_hint="Peak tables list x,y pairs.")
            nums.extend(float(t) for t in found)
        if len(nums) % per:
            fail(f"{where(path, line0)}: ##{label} has {len(nums)} numbers, not a whole number "
                 f"of {per}-tuples.", fix_hint="Each peak needs an x and a y value.")
        arr = np.array(nums).reshape(-1, per)
        x, y = arr[:, 0] * xf, arr[:, 1] * yf
    xu = ldr.get("XUNITS", "").strip()
    x_kind, x_unit = _XUNITS.get(xu.upper().replace(" ", ""), ("other", xu))
    yu = ldr.get("YUNITS", "").strip()
    y_unit = _YUNITS.get(yu.upper(), yu.lower())
    return Spectrum(
        x=x, y=y, x_kind=x_kind, x_unit=x_unit, y_unit=y_unit,
        source={"path": str(path), "format": "jcamp", "title": ldr.get("TITLE", ""),
                "data_type": ldr.get("DATATYPE", ""),
                "data_form": {"XYDATA": "xydata", "XYPOINTS": "xypoints",
                              "PEAKTABLE": "peak_table"}[label]},
    )
