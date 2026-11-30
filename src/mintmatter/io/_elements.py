"""Element data shared by the readers and ``mintmatter._geometry``.

Covalent radii (Å): B. Cordero et al., "Covalent radii revisited", Dalton Trans. 2008, 2832-2838,
Table 2. Where Cordero gives several values, C is sp3 (0.76) and Mn, Fe, Co are low spin (1.39,
1.32, 1.26); the high-spin values are 1.61, 1.52 and 1.50. Elements past Cm use 1.70.

Electronegativities: Pauling scale as tabulated in the CRC Handbook of Chemistry and Physics.
Noble gases without a Pauling value are given None.
"""

from __future__ import annotations

SYMBOLS: tuple[str, ...] = (
    "X", "H", "He",
    "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar",
    "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr",
    "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I", "Xe",
    "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm",
    "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn",
    "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No",
    "Lr",
)  # fmt: skip

Z: dict[str, int] = {s: i for i, s in enumerate(SYMBOLS) if i > 0}

_RADII = (
    0.31, 0.28,
    1.28, 0.96, 0.84, 0.76, 0.71, 0.66, 0.57, 0.58,
    1.66, 1.41, 1.21, 1.11, 1.07, 1.05, 1.02, 1.06,
    2.03, 1.76, 1.70, 1.60, 1.53, 1.39, 1.39, 1.32, 1.26, 1.24, 1.32, 1.22,
    1.22, 1.20, 1.19, 1.20, 1.20, 1.16,
    2.20, 1.95, 1.90, 1.75, 1.64, 1.54, 1.47, 1.46, 1.42, 1.39, 1.45, 1.44,
    1.42, 1.39, 1.39, 1.38, 1.39, 1.40,
    2.44, 2.15, 2.07, 2.04, 2.03, 2.01, 1.99, 1.98, 1.98, 1.96, 1.94, 1.92, 1.92, 1.89, 1.90,
    1.87, 1.87, 1.75, 1.70, 1.62, 1.51, 1.44, 1.41, 1.36, 1.36, 1.32,
    1.45, 1.46, 1.48, 1.40, 1.50, 1.50,
    2.60, 2.21, 2.15, 2.06, 2.00, 1.96, 1.90, 1.87, 1.80, 1.69,
)  # fmt: skip

COVALENT_RADIUS: dict[str, float] = {
    s: (_RADII[i - 1] if i <= len(_RADII) else 1.70) for s, i in Z.items()
}

_CHI = (
    2.20, None,
    0.98, 1.57, 2.04, 2.55, 3.04, 3.44, 3.98, None,
    0.93, 1.31, 1.61, 1.90, 2.19, 2.58, 3.16, None,
    0.82, 1.00, 1.36, 1.54, 1.63, 1.66, 1.55, 1.83, 1.88, 1.91, 1.90, 1.65,
    1.81, 2.01, 2.18, 2.55, 2.96, 3.00,
    0.82, 0.95, 1.22, 1.33, 1.60, 2.16, 1.90, 2.20, 2.28, 2.20, 1.93, 1.69,
    1.78, 1.96, 2.05, 2.10, 2.66, 2.60,
    0.79, 0.89, 1.10, 1.12, 1.13, 1.14, 1.13, 1.17, 1.20, 1.20, 1.10, 1.22, 1.23, 1.24, 1.25,
    1.10, 1.27, 1.30, 1.50, 2.36, 1.90, 2.20, 2.20, 2.28, 2.54, 2.00,
    1.62, 2.33, 2.02, 2.00, 2.20, 2.20,
    0.70, 0.90, 1.10, 1.30, 1.50, 1.38, 1.36, 1.28, 1.13, 1.28,
)  # fmt: skip

ELECTRONEGATIVITY: dict[str, float | None] = {
    s: (_CHI[i - 1] if i <= len(_CHI) else 1.30) for s, i in Z.items()
}

#: Non-metals and metalloids. Everything else counts as a metal for bonding decisions.
NONMETALS = frozenset([
    "H", "He", "B", "C", "N", "O", "F", "Ne", "Si", "P", "S", "Cl", "Ar", "Ge", "As", "Se",
    "Br", "Kr", "Sb", "Te", "I", "Xe", "At", "Rn",
])  # fmt: skip

#: Species that act as ligands (anions) in coordination polyhedra by default.
ANIONS = frozenset(["N", "O", "F", "S", "Cl", "Se", "Br", "Te", "I"])

ALKALI = frozenset(["Li", "Na", "K", "Rb", "Cs", "Fr"])


def element(token: str) -> str | None:
    """Element symbol at the start of ``token`` (``"Co3+"`` -> ``"Co"``, ``"O1"`` -> ``"O"``).

    Deuterium and tritium map to H. Returns None when no element symbol leads the token.
    """
    t = token.strip()
    if not t or not t[0].isalpha():
        return None
    first = t[0].upper()
    if len(t) > 1 and t[1].isalpha() and t[1].islower():
        two = first + t[1]
        if two in Z:
            return two
    if first in ("D", "T"):
        return "H"
    return first if first in Z else None


def chi(symbol: str) -> float:
    """Pauling electronegativity, with noble gases treated as 4.0 (never a cation)."""
    value = ELECTRONEGATIVITY.get(symbol)
    return 4.0 if value is None else float(value)


def radius(symbol: str) -> float:
    return COVALENT_RADIUS.get(symbol, 1.50)
