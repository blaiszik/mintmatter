"""``chem``: one formatter for formulae, sub/superscripts, charges and units.

Light markup in, three forms out::

    chem("CsPbI3")          # formula digits become subscripts
    chem("E_g")  chem("R_wp")  chem("E_{1/2}")      # subscripts
    chem("cm^-1")  chem("Li^+")  chem("Fe^{3+}")    # superscripts, charges

* ``form="mathtext"`` (default): Matplotlib mathtext with upright body-font scripts
  (``R$_{\\mathregular{wp}}$``), for text drawn inside an axes.
* ``form="unicode"``: Unicode sub/superscripts where every character of a run has one
  (``cm⁻¹``, ``CsPbI₃``, ``E½``), else the run inline; letter subscripts are always
  inline (``Rwp``, ``Rp``, ``Eg``), since Unicode has only some. Use it for panel titles, labels
  and measure lines: mintfig measures and wraps those, and draws Unicode script runs as
  body-font mathtext itself. A rotoinversion written with an overbar (``Fm3̄m``) is written
  ``Fm-3m`` here: Matplotlib lays text out without shaping, so a combining overbar is drawn
  at the pen position rather than over its digit, and headers cannot hold mathtext.
* ``form="plain"``: no markup and no subscripts (``CsPbI3``, ``Rwp``); superscripts stay
  Unicode when every character has a form (``cm⁻¹``, ``Li⁺``). Use it for text surfaces:
  fact sentences, alt text, captions.

Raw ``_`` / ``^`` markup never survives into any form.

When unmarked digits are a formula (``formulas=True``)::

    TiO2, LiCoO2, Fe3O4, Li7P3S11, 5H2O   two or more element symbols: a formula
    O2, N2, H2, Cl2, O3, P4, S8, C60      one element: a formula only for these molecules
    Figure S1, V2, Y2, K2, B12, N5        any other lone symbol and number: a label, untouched
    Ni3+, Fe2+, Ti4+, O2-                 one element, a number, then + or − ending the token:
                                          a charge (Ni³⁺), not a count (Ni₃+)

A sign followed by a letter or digit is a hyphen, not a charge (``H2-TPR``, ``Fe3O4-based``).
Write anything else explicitly: ``Mn_3``, ``SO4^{2-}``.

Hermann-Mauguin space-group symbols are not formulae: ``chem("P42/mnm", "unicode")`` is
``P4₂/mnm`` (only the screw digit is a subscript) and ``Pm-3m`` is left as written.
:func:`space_group` writes a symbol in full crystallographic form (``P4₂/mnm``, ``Pm3̄m``).
"""

from __future__ import annotations

import re
from typing import Literal

__all__ = ["chem", "parse_space_group", "space_group"]

Form = Literal["mathtext", "unicode", "plain"]

_SUB_MAP = dict(zip("0123456789+-=()aeoxhklmnpst", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₒₓₕₖₗₘₙₚₛₜ", strict=True))
_SUP_MAP = dict(zip("0123456789+-=()ni", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ", strict=True))
_SUB_BACK = {v: k for k, v in _SUB_MAP.items()}
_SUP_BACK = {v: k for k, v in _SUP_MAP.items()}

#: Element symbols, so a formula ("LiCoO2") is told apart from a name ("B3LYP", "PBE0").
_ELEMENTS = frozenset(
    ["H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og", "D"]
)

_MINUS = "\N{MINUS SIGN}"
_SIGNS = f"+\\-{_MINUS}"
# Explicit markup: a script attaches to the character before it ("E_g", "cm^-1").
_MARKUP = re.compile(
    r"(?<=\S)_(?:\{(?P<sub_b>[^{}]*)\}|(?P<sub>[A-Za-z0-9]+))"
    r"|(?<=\S)\^(?:\{(?P<sup_b>[^{}]*)\}"
    rf"|(?P<sup>[{_SIGNS}]?[0-9]+(?:\.[0-9]+)?[{_SIGNS}]?|[{_SIGNS}]|[A-Za-z]+))"
)
_UNI_SCRIPT = re.compile(f"([{''.join(_SUB_BACK)}]+)|([{''.join(_SUP_BACK)}]+)")
# A formula token: element groups with counts, optional leading coefficient ("5H2O"), and a
# sign ending the token, which may make it an ion ("Ni3+", "O2-").
_FORMULA = re.compile(
    r"(?<![A-Za-z0-9.])(?P<coef>\d*)"
    r"(?P<body>(?:[A-Z][a-z]?\d*(?:\.\d+)?|[(\[](?:[A-Z][a-z]?\d*(?:\.\d+)?)+[)\]]\d*)+)"
    rf"(?P<charge>[{_SIGNS}](?![A-Za-z0-9]))?"
    r"(?![A-Za-z0-9])"
)
#: Elements that are molecules on their own: a lone symbol with a count is a formula only for
#: these ("O2", "C60"); otherwise it is a label ("Figure S1", "sample V2").
_MOLECULAR_ELEMENTS = frozenset({"H2", "D2", "N2", "O2", "O3", "F2", "Cl2", "Br2", "I2", "P4", "S8", "C60", "C70"})
# One element, a count, a sign: an ion's charge ("Ni3+" -> Ni³⁺).
_ION = re.compile(r"(?P<el>[A-Z][a-z]?)(?P<n>[1-9])")
_FORMULA_PART = re.compile(r"([A-Z][a-z]?)|(\d+(?:\.\d+)?)|([()\[\]])")
# chem()'s own mathtext output, so formatted text passes through unchanged.
_OWN_MATH = re.compile(r"\$([_^])\{\\mathregular\{(.*?)\}\}\$")

Segment = tuple[str, str]  # ("text" | "sub" | "sup" | "bar", content); "bar": an overbarred digit


def _formula_segments(token: str) -> list[Segment] | None:
    """Split a formula body into text/sub segments, or None when it is not a formula: a
    symbol that is no element, or one lone element with a count that is not a molecule
    (``S1``, ``V2``: labels)."""
    parts = _FORMULA_PART.findall(token)
    if not any(num for _, num, _ in parts):
        return None
    if any(sym and sym not in _ELEMENTS for sym, _, _ in parts):
        return None
    if sum(1 for sym, _, _ in parts if sym) < 2 and token not in _MOLECULAR_ELEMENTS:
        return None
    out: list[Segment] = []
    for sym, num, bracket in parts:
        if sym or bracket:
            out.append(("text", sym or bracket))
        else:
            out.append(("sub", num))
    return out


def _plain_segments(text: str, formulas: bool) -> list[Segment]:
    """Unmarked text: formula digits and existing Unicode script runs become segments."""
    out: list[Segment] = []
    pos = 0
    pattern = _FORMULA if formulas else None
    for m in pattern.finditer(text) if pattern else ():
        body, charge = m.group("body"), m.group("charge")
        ion = _ION.fullmatch(body) if charge and not m.group("coef") else None
        if ion is not None and ion.group("el") in _ELEMENTS:
            segs: list[Segment] | None = [("text", ion.group("el")), ("sup", ion.group("n") + charge)]
            charge = None
        else:
            segs = _formula_segments(body)
        if segs is None:
            continue
        out.extend(_unicode_segments(text[pos : m.start()]))
        if m.group("coef"):
            out.append(("text", m.group("coef")))
        out.extend(segs)
        if charge:
            out.append(("text", charge))
        pos = m.end()
    out.extend(_unicode_segments(text[pos:]))
    return out


def _unicode_segments(text: str) -> list[Segment]:
    out: list[Segment] = []
    pos = 0
    for m in _UNI_SCRIPT.finditer(text):
        if m.start() > pos:
            out.append(("text", text[pos : m.start()]))
        if m.group(1):
            out.append(("sub", "".join(_SUB_BACK[c] for c in m.group(1))))
        else:
            out.append(("sup", "".join(_SUP_BACK[c] for c in m.group(2))))
        pos = m.end()
    if pos < len(text):
        out.append(("text", text[pos:]))
    return out


# --------------------------------------------------------------------------- #
# Space groups
# --------------------------------------------------------------------------- #

_LATTICES = "PIFCABR"
_PLANES = "mnabcde"
_BAR = "\N{COMBINING MACRON}"
# A candidate symbol: a lattice letter then axes, screws, bars, planes and slashes.
_SG_TOKEN = re.compile(
    rf"(?<![\w\-/.])[{_LATTICES}](?:[0-9{_PLANES}/\-_{{}}₀-₉{_BAR}])+(?![\w/{_BAR}])"
)
#: Lattices each crystal system uses in its standard short symbols.
_SYSTEM_LATTICES = {
    "triclinic": "P", "monoclinic": "PC", "orthorhombic": "PCAFI", "tetragonal": "PI",
    "trigonal": "PR", "hexagonal": "P", "cubic": "PFI",
}  # fmt: skip

#: One position: (bar, axis, screw, plane after "/") or a plane letter alone.
Position = tuple[bool, int | None, int | None, str]


def _positions(body: str) -> list[list[Position]]:
    """Every way to read ``body`` (the symbol after its lattice letter) as positions."""
    if not body:
        return [[]]
    out: list[list[Position]] = []
    if body[0] in _PLANES:
        for rest in _positions(body[1:]):
            out.append([(False, None, None, body[0]), *rest])
        return out
    m = re.match(rf"(-)?([1-6])({_BAR})?", body)
    if not m:
        return []
    bar = bool(m.group(1) or m.group(3))
    axis = int(m.group(2))
    tail = body[m.end() :]
    screws: list[tuple[int | None, str]] = [(None, tail)]
    sm = re.match(r"_\{?([1-5])\}?|([₁-₅])|([1-5])", tail)
    if sm and not bar:
        digit = sm.group(1) or sm.group(3) or str("₁₂₃₄₅".index(sm.group(2)) + 1)
        if int(digit) < axis:
            screws.append((int(digit), tail[sm.end() :]))
    for screw, after in screws:
        plane = ""
        pm = re.match(rf"/([{_PLANES}])", after)
        if pm:
            plane, after = pm.group(1), after[pm.end() :]
        for rest in _positions(after):
            out.append([(bar, axis, screw, plane), *rest])
    return out


def _system(lattice: str, pos: list[Position]) -> str | None:
    """The crystal system a reading belongs to, or None when no standard symbol reads so."""
    n = len(pos)
    axes = [p[1] for p in pos]  # None for a plane letter alone
    slash = [p[1] is not None and bool(p[3]) for p in pos]
    screws = [p[2] for p in pos]
    if lattice == "R" and any(sc is not None for sc in screws):
        return None  # rhombohedral symbols carry no screw axes
    if n >= 2 and axes[1] == 3:  # cubic: 3 or -3 second
        if n > 3 or screws[1] is not None or slash[1] or (n == 3 and slash[2]):
            return None
        return "cubic"
    if axes[0] is None or axes[0] == 2:  # a plane or a 2 first: monoclinic or orthorhombic
        if n == 1:
            return "monoclinic"
        if n != 3 or any(a not in (None, 2) for a in axes) or any(slash) or any(p[0] for p in pos):
            return None
        return "orthorhombic"
    if axes[0] == 1:
        return "triclinic" if n == 1 else None
    if axes[0] in (4, 6):
        if n == 1:
            return "tetragonal" if axes[0] == 4 else "hexagonal"
        if n != 3 or any(a not in (None, 2) for a in axes[1:]) or any(slash[1:]):
            return None
        if axes[0] == 6 and any(sc is not None for sc in screws[1:]):
            return None  # no screw in a hexagonal symbol's secondary positions
        if axes[0] == 4 and screws[2] is not None:
            return None  # tetragonal: a 2₁ only in second place
        return "tetragonal" if axes[0] == 4 else "hexagonal"
    if axes[0] == 3:
        if n == 1:
            return "trigonal"
        if n > 3 or any(sc is not None for sc in screws[1:]) or any(slash[1:]):
            return None
        if any(a not in (None, 1, 2) for a in axes[1:]):
            return None
        if (n == 2) != (lattice == "R"):
            return None  # R32, R3m; P312, P3m1
        return "trigonal"
    return None


def parse_space_group(symbol: str) -> tuple[str, list[Position], str] | None:
    """``(lattice, positions, crystal system)`` for a Hermann-Mauguin short symbol
    (``P2_1/c``, ``P21/c``, ``P4₂/mnm``, ``Pm-3m``, ``R3̄m``), or None when ``symbol`` is
    not one (an element, a formula such as ``C60``, a word)."""
    s = re.sub(r"\s+", "", str(symbol)).replace("\N{MINUS SIGN}", "-")
    if len(s) < 2 or s[0] not in _LATTICES or s in _ELEMENTS:
        return None
    readings = []
    for pos in _positions(s[1:]):
        if not pos:
            continue
        system = _system(s[0], pos)
        if system is not None and s[0] in _SYSTEM_LATTICES[system]:
            readings.append((pos, system))
    if not readings:
        return None
    # Two readings of one symbol ("P3121": 3₁21, never 312₁): the one with its screw first.
    readings.sort(key=lambda r: [p[2] is None for p in r[0]])
    pos, system = readings[0]
    digits_only = all(p[3] == "" and p[1] is not None and not p[0] for p in pos)
    if digits_only and len(pos) == 1 and pos[0][2] is None and pos[0][1] != 1 and not re.search(r"[_₀-₉]", s):
        return None  # "C2", "P4", "I2": read as formulae (a molecule) unless marked
    return s[0], pos, system


def _sg_segments(symbol: str) -> list[Segment] | None:
    """A space-group token as text/sub segments: only screw digits are subscripts, and a
    rotoinversion stays as written ("-3")."""
    parsed = parse_space_group(symbol)
    if parsed is None:
        return None
    lattice, pos, _ = parsed
    out: list[Segment] = [("text", lattice)]
    raw = symbol.replace("\N{MINUS SIGN}", "-")
    bars_combining = _BAR in raw
    for bar, axis, screw, plane in pos:
        if axis is None:
            out.append(("text", plane))
            continue
        if bar and bars_combining:
            out.append(("bar", str(axis)))  # see chem(): drawn per form
        else:
            out.append(("text", f"-{axis}" if bar else str(axis)))
        if screw is not None:
            out.append(("sub", str(screw)))
        if plane:
            out.append(("text", f"/{plane}"))
    return out


def space_group(symbol: str, form: Form = "unicode") -> str:
    """A Hermann-Mauguin symbol in crystallographic form: screw digits as subscripts and
    rotoinversions with an overbar (``P42/mnm`` -> ``P4₂/mnm``, ``R-3m`` -> ``R3̄m``;
    mathtext ``R$\bar{3}$m``). ``form="plain"`` is ASCII (``P42/mnm``, ``R-3m``). Text
    that is not a space-group symbol is formatted by :func:`chem`."""
    parsed = parse_space_group(symbol)
    if parsed is None:
        return chem(symbol, form)
    lattice, pos, _ = parsed
    out = [lattice]
    for bar, axis, screw, plane in pos:
        if axis is None:
            out.append(plane)
            continue
        if form == "plain":
            out.append(("-" if bar else "") + str(axis) + (str(screw) if screw is not None else ""))
        elif form == "unicode":
            out.append(str(axis) + (_BAR if bar else "") + (_SUB_MAP[str(screw)] if screw is not None else ""))
        elif bar:
            out.append(rf"$\bar{{{axis}}}$")
        else:
            out.append(str(axis) + (rf"$_{{\mathregular{{{screw}}}}}$" if screw is not None else ""))
        if plane:
            out.append(f"/{plane}")
    return "".join(out)


def _segments(text: str, formulas: bool) -> list[Segment]:
    out: list[Segment] = []
    pos = 0
    if formulas:
        for m in _SG_TOKEN.finditer(text):
            segs = _sg_segments(m.group(0))
            if segs is None:
                continue
            out.extend(_segments_plain_markup(text[pos : m.start()], formulas))
            out.extend(segs)
            pos = m.end()
        out.extend(_segments_plain_markup(text[pos:], formulas))
        return [s for s in out if s[1]]
    return _segments_plain_markup(text, formulas)


def _segments_plain_markup(text: str, formulas: bool) -> list[Segment]:
    out: list[Segment] = []
    pos = 0
    for m in _MARKUP.finditer(text):
        out.extend(_plain_segments(text[pos : m.start()], formulas))
        if m.group("sub_b") is not None or m.group("sub") is not None:
            out.append(("sub", m.group("sub_b") if m.group("sub_b") is not None else m.group("sub")))
        else:
            out.append(("sup", m.group("sup_b") if m.group("sup_b") is not None else m.group("sup")))
        pos = m.end()
    out.extend(_plain_segments(text[pos:], formulas))
    return [s for s in out if s[1]]


def _script_math(kind: str, body: str) -> str:
    """One script run as mintfig draws it: upright body font, signs kept unspaced."""
    esc = []
    for c in body.replace(_MINUS, "-"):
        if c in "-+=":
            esc.append("{" + c + "}")
        elif c == " ":
            esc.append(r"\ ")
        elif c in "{}$%#&\\":
            esc.append("\\" + c)
        else:
            esc.append(c)
    mark = "_" if kind == "sub" else "^"
    return f"${mark}{{\\mathregular{{{''.join(esc)}}}}}$"


def _as_unicode(kind: str, body: str) -> str | None:
    table = _SUB_MAP if kind == "sub" else _SUP_MAP
    flat = body.replace(_MINUS, "-")
    if kind == "sub" and flat == "1/2":
        return "\N{VULGAR FRACTION ONE HALF}"
    if kind == "sub" and any(c.isalpha() for c in flat):
        # Letter subscripts exist for only part of the alphabet: "Rₚ" beside "Rwp" reads as
        # a typo, so every letter subscript is written inline ("Rp", "Rwp", "Eg").
        return None
    if all(c in table for c in flat):
        return "".join(table[c] for c in flat)
    return None


def _inline(body: str) -> str:
    """A script run written on the line, with a sign drawn as a true minus."""
    return re.sub(r"(?<![A-Za-z0-9])-(?=\d)|-$", _MINUS, body)


def chem(text: str | None, form: Form = "mathtext", *, formulas: bool = True) -> str:
    """Format light chemical markup (``CsPbI3``, ``E_g``, ``R_wp``, ``cm^-1``, ``Li^+``).

    ``formulas=False`` leaves digits after element symbols alone (atom-site labels
    such as ``O1``). Text that already carries mathtext is returned unchanged by the
    mathtext form, and read back to text by the other forms.
    """
    if text is None:
        return ""
    s = str(text)
    if form not in ("mathtext", "unicode", "plain"):
        raise ValueError(f"chem(form={form!r}): use 'mathtext', 'unicode' or 'plain'.")
    if _OWN_MATH.search(s):
        if form == "mathtext":
            return s
        s = _OWN_MATH.sub(
            lambda m: ("_" if m.group(1) == "_" else "^")
            + "{"
            + m.group(2).replace("{", "").replace("}", "").replace("\\ ", " ")
            + "}",
            s,
        )
    segs = _segments(s, formulas)
    out: list[str] = []
    has_math = form == "mathtext" and any(kind != "text" for kind, _ in segs)
    for kind, body in segs:
        if kind == "text":
            out.append(body.replace("$", r"\$") if has_math else body)
        elif kind == "bar":  # a rotoinversion written with an overbar (see the module notes)
            out.append(rf"$\bar{{{body}}}$" if form == "mathtext" else f"-{body}" if form == "unicode" else body + _BAR)
        elif form == "mathtext":
            out.append(_script_math(kind, body))
        elif form == "unicode" or kind == "sup":
            uni = _as_unicode(kind, body)
            out.append(uni if uni is not None else _inline(body))
        else:
            out.append(_inline(body))
    return "".join(out)
