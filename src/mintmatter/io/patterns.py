"""Powder patterns from ``.xy``, ``.xye``, CSV and whitespace text tables."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ._errors import fail, where
from .datasets import Pattern

_COMMENT = ("#", "!", ";", "%", "//", "*")

#: Kα1 wavelengths in Å (International Tables for Crystallography Vol. C, Table 4.2.2.1).
K_ALPHA1 = {"cu": 1.540562, "mo": 0.709300, "co": 1.788965, "cr": 2.289700,
            "fe": 1.936042, "ag": 0.559407}

_TWO_THETA = re.compile(r"2\s*-?\s*th|2θ|two[\s_-]?theta|\btth\b|\bangle\b|\bdeg", re.IGNORECASE)
_Q = re.compile(r"(^|[\s_(\[])q($|[\s_)(\[/])|1/a\b|1/å|å-1|å\^-1|a\^-1|a-1\b|nm-1|1/nm|nm\^-1", re.IGNORECASE)
_D = re.compile(r"d[\s_-]?spacing|(^|\s)d\s*[(\[/]|^d$", re.IGNORECASE)
_WAVELENGTH = re.compile(r"(?:wave\s*length|lambda|λ)\s*[:=]?\s*([0-9]*\.?[0-9]+)\s*(nm|å|a|angstrom)?",
                         re.IGNORECASE)
_ANODE = re.compile(r"\b(cu|mo|co|cr|fe|ag)\s*[-_ ]?\s*k\s*[-_]?\s*(?:α|a\b|alpha)", re.IGNORECASE)

_ROLES = {
    "sigma": re.compile(r"esd|sigma|err|uncert|^e$|^dy$|^s$|std", re.IGNORECASE),
    "calculated": re.compile(r"calc|^fit|model", re.IGNORECASE),
    "background": re.compile(r"bkg|bckg|background|^back", re.IGNORECASE),
    "y": re.compile(r"obs|intens|count|^y$|^i$|cps", re.IGNORECASE),
}


def _is_comment(line: str) -> bool:
    return line.lstrip().startswith(_COMMENT)


def _splitter(line: str) -> tuple[re.Pattern[str], bool]:
    """Delimiter regex and whether decimals use a comma, judged from one data line."""
    if "\t" in line or ";" in line:
        return re.compile(r"[\t;]+|\s+"), "," in line
    if "," in line:
        if "." in line or not re.search(r"\S\s+\S", line.strip()):
            return re.compile(r"\s*,\s*|\s+"), False
        return re.compile(r"\s+"), True
    return re.compile(r"\s+"), False


def _row(line: str, split: re.Pattern[str], comma: bool) -> list[float] | None:
    toks = [t for t in split.split(line.strip()) if t]
    if not toks:
        return None
    try:
        return [float(t.replace(",", ".") if comma else t) for t in toks]
    except ValueError:
        return None


def _x_kind(text: str) -> str | None:
    if _TWO_THETA.search(text):
        return "two_theta"
    if _D.search(text):
        return "d"
    if _Q.search(text):
        return "q"
    return None


def read_pattern(path: str | Path, *, x_kind: str | None = None,
                 wavelength: float | None = None) -> Pattern:
    """Read a two- or three-column powder pattern (x, y[, sigma]) with optional header.

    The x axis kind (2θ in degrees, Q in Å⁻¹, d in Å) comes from ``x_kind=``, else from the
    column header or comment text, else defaults to 2θ. Q in nm⁻¹ and d in nm are converted
    to Å units. A header naming calc/background columns fills ``calculated``/``background``.
    The wavelength comes from ``wavelength=`` or from header text (``wavelength = 1.5406``,
    ``Cu Kα``).
    """
    path = Path(path)
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    comments: list[str] = []
    header: list[str] | None = None
    rows: list[list[float]] = []
    split = None
    comma = False
    first_data_line = None
    for i, raw in enumerate(lines):
        line = raw.strip()
        if not line:
            continue
        if _is_comment(line):
            comments.append(line.lstrip("#!;%/* ").strip())
            continue
        if split is None:
            sp, cm = _splitter(line)
            vals = _row(line, sp, cm)
            if vals is None:
                header = [t.strip().strip("\"'") for t in re.split(r"[\t;,]+|\s{2,}", line) if t]
                if len(header) == 1:
                    header = line.split()
                comments.append(line)
                continue
            split, comma, first_data_line = sp, cm, i + 1
        vals = _row(line, split, comma)
        if vals is None:
            fail(f"{where(path, i + 1)}: {raw.strip()!r} is not a row of numbers.",
                 fix_hint="Mark comment lines with '#', and keep one header line at most, "
                          "before the data.")
        if rows and len(vals) != len(rows[0]):
            fail(f"{where(path, i + 1)}: {len(vals)} columns, but earlier rows have "
                 f"{len(rows[0])}.", fix_hint="Every data row needs the same number of columns.")
        rows.append(vals)
    if not rows:
        fail(f"{where(path)}: no numeric data rows found.",
             fix_hint="A pattern file holds rows of 'x y' or 'x y sigma' numbers.")
    data = np.array(rows)
    ncol = data.shape[1]
    if ncol < 2:
        fail(f"{where(path, first_data_line)}: only one column of numbers.",
             fix_hint="Give x and y on each row (and optionally sigma).")

    roles: dict[str, int] = {}
    names = header if header and len(header) == ncol else None
    if names:
        for k, name in enumerate(names[1:], start=1):
            for role, rx in _ROLES.items():
                if role not in roles and rx.search(name):
                    roles[role] = k
                    break
        roles.setdefault("y", next((k for k in range(1, ncol) if k not in roles.values()), 1))
    else:
        roles["y"] = 1
        if ncol == 3:
            roles["sigma"] = 2

    text = " ".join(comments)
    kind = x_kind
    if kind is None:
        kind = _x_kind(names[0]) if names else None
        kind = kind or _x_kind(text)
    defaulted = kind is None
    kind = kind or "two_theta"
    if kind not in ("two_theta", "q", "d"):
        fail(f"x_kind {kind!r} is not one of two_theta, q, d.",
             fix_hint="Pass x_kind='two_theta', 'q' or 'd'.")
    x = data[:, 0].copy()
    if not np.all(np.isfinite(x)):
        fail(f"{where(path)}: x column contains NaN or inf.", fix_hint="Remove those rows.")
    xname = (names[0] if names else text).lower()
    if kind == "q" and re.search(r"nm-1|1/nm|nm\^-1", xname):
        x = x / 10.0
    if kind == "d" and re.search(r"\bnm\b", xname):
        x = x * 10.0
    if kind == "two_theta" and (x.max() > 180 or x.min() < 0):
        why = "no header names the axis, and " if defaulted else ""
        fail(f"{where(path)}: {why}x runs from {x.min():g} to {x.max():g}, outside 0-180° 2θ.",
             fix_hint="Pass x_kind='q' or 'd' to read(), or add a header naming the x axis.")

    wl = wavelength
    if wl is None:
        m = _WAVELENGTH.search(text)
        if m:
            wl = float(m.group(1)) * (10.0 if (m.group(2) or "").lower() == "nm" else 1.0)
        else:
            a = _ANODE.search(text)
            wl = K_ALPHA1[a.group(1).lower()] if a else None

    ext = path.suffix.lower().lstrip(".")
    used = set(roles.values()) | {0}
    src = {"path": str(path), "format": ext if ext in ("xy", "xye", "csv") else "text",
           "columns": names, "header": comments[:20], "x_kind_from": "default" if defaulted
           else ("argument" if x_kind else "header")}
    if len(used) < ncol:
        src["ignored_columns"] = sorted(set(range(ncol)) - used)
    return Pattern(
        x=x,
        y=data[:, roles["y"]],
        sigma=data[:, roles["sigma"]] if "sigma" in roles else None,
        x_kind=kind,  # type: ignore[arg-type]
        wavelength=wl,
        calculated=data[:, roles["calculated"]] if "calculated" in roles else None,
        background=data[:, roles["background"]] if "background" in roles else None,
        source=src,
    )
