"""Optional duck-typed adapters from pymatgen, ASE, phonopy, and pymatviz objects.

Zero hard imports of ``pymatgen``, ``ase``, ``phonopy``, ``pymatviz``, or ``plotly``: every
adapter duck-types its input and raises :class:`mintfig.ExplainError` with an actionable
``fix_hint`` on bad input.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ._elements import SYMBOLS as _BASE_SYMBOLS
from ._elements import element
from ._errors import fail
from .datasets import Pattern, SpaceGroup, Structure

__all__ = [
    "from_ase",
    "from_pymatgen",
    "from_pymatgen_bands_dos",
    "from_pymatgen_chem_pot",
    "from_pymatgen_phase_diagram",
    "from_pymatgen_phonon",
    "from_pymatgen_pourbaix",
    "from_pymatgen_xrd",
    "from_pymatviz_elements",
    "from_pymatviz_spacegroups",
    "from_pymatviz_trajectory_msd",
    "from_pymatviz_trajectory_rdf",
]

# Complete periodic table symbols (Z = 1..118) for element normalization without importing panel modules.
_EXTRA_SYMBOLS = (
    "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn",
    "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
)
_ALL_SYMBOLS: tuple[str, ...] = _BASE_SYMBOLS + _EXTRA_SYMBOLS
_Z_TO_SYM: dict[int, str] = {z: sym for z, sym in enumerate(_ALL_SYMBOLS) if z > 0}
_SYM_LOWER: dict[str, str] = {sym.lower(): sym for sym in _Z_TO_SYM.values()}

# Standard laboratory X-ray anode wavelengths (Å) matching pymatgen XRDCalculator names.
_RADIATION_WAVELENGTHS: dict[str, float] = {
    "cuka": 1.54184,
    "cuka1": 1.54056,
    "cuka2": 1.54439,
    "cukb": 1.39222,
    "moka": 0.71073,
    "moka1": 0.70930,
    "moka2": 0.71359,
    "coka": 1.79026,
    "coka1": 1.78897,
    "crka": 2.29100,
    "crka1": 2.28970,
    "feka": 1.93735,
    "feka1": 1.93604,
    "agka": 0.56087,
    "agka1": 0.55941,
}

_FORMULA_TOKEN = re.compile(r"([A-Z][a-z]?|\(|\))(\d*(?:\.\d+)?)")
_POURBAIX_CHARGE = re.compile(r"\[(\d*[+-])\]")
_POURBAIX_SOLID = re.compile(r"\(s\)(?=$|\s|\+)")
_ION_TOKEN = re.compile(r"^([A-Za-z]{1,2})\s*(?:\^?\{?\d*[+-]\}?)$")


# --------------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------------- #


def _norm_symbol(raw: Any) -> str | None:
    """Normalize an element symbol, ion token (``'Co3+'``), atomic number (1..118), or Element/Species object."""
    if isinstance(raw, (bool, np.bool_)):
        return None
    if isinstance(raw, (int, np.integer)):
        return _Z_TO_SYM.get(int(raw))
    if isinstance(raw, (float, np.floating)):
        if math.isfinite(float(raw)) and float(raw).is_integer():
            return _Z_TO_SYM.get(int(raw))
        return None
    sym_attr = getattr(raw, "symbol", None)
    if isinstance(sym_attr, str):
        raw = sym_attr
    else:
        z_attr = getattr(raw, "Z", None)
        if isinstance(z_attr, (int, np.integer)):
            return _Z_TO_SYM.get(int(z_attr))
    if not isinstance(raw, str):
        return None
    tok = raw.strip()
    if not tok:
        return None
    if tok.isdigit():
        return _Z_TO_SYM.get(int(tok))
    exact = _SYM_LOWER.get(tok.lower())
    if exact is not None:
        return exact
    mt = _ION_TOKEN.match(tok)
    if mt is not None:
        return _SYM_LOWER.get(mt.group(1).lower())
    return None


def _parse_formula(formula: str) -> dict[str, float]:
    """Parse a chemical formula like ``'Li15Si4'``, ``'Ca(OH)2'``, ``'Li0.5Si0.5'``."""
    text = formula.strip().replace(" ", "")
    if not text:
        fail("Empty chemical formula.", fix_hint="Provide a non-empty formula such as 'Li15Si4' or 'Si'.")
    stack: list[dict[str, float]] = [{}]
    pos = 0
    for mt in _FORMULA_TOKEN.finditer(text):
        if mt.start() != pos:
            fail(
                f"Cannot parse formula {formula!r} near {text[pos:mt.start()]!r}.",
                fix_hint="Pass a standard chemical formula (e.g. 'Li15Si4', 'Fe2O3') or a {element: amount} dict.",
            )
        pos = mt.end()
        tok, num_s = mt.group(1), mt.group(2)
        mult = float(num_s) if num_s else 1.0
        if tok == "(":
            stack.append({})
        elif tok == ")":
            if len(stack) == 1:
                fail(f"Unmatched ')' in formula {formula!r}.", fix_hint="Check parentheses in the chemical formula.")
            grp = stack.pop()
            for el, amt in grp.items():
                stack[-1][el] = stack[-1].get(el, 0.0) + amt * mult
        else:
            sym = _norm_symbol(tok)
            if sym is None:
                fail(
                    f"Unknown element symbol {tok!r} in formula {formula!r}.",
                    fix_hint="Use standard element symbols such as 'Li', 'Si', 'O'.",
                )
            stack[-1][sym] = stack[-1].get(sym, 0.0) + mult
    if pos != len(text) or len(stack) != 1 or not stack[0]:
        fail(
            f"Cannot parse formula {formula!r}.",
            fix_hint="Pass a standard chemical formula (e.g. 'Li15Si4') or a {element: amount} dict.",
        )
    return {k: v for k, v in stack[0].items() if v > 0}


def _format_formula(counts: Mapping[str, float]) -> str:
    """Format an element-count mapping into a compact reduced formula string."""
    nonzero = {k: float(v) for k, v in counts.items() if float(v) > 1e-12}
    if not nonzero:
        return ""
    vals = list(nonzero.values())
    # Attempt to scale fractional counts to small integers (up to denominator 24).
    best_scale = 1.0
    for denom in range(1, 25):
        scaled = [v * denom / min(vals) for v in vals]
        if all(abs(s - round(s)) < 1e-3 for s in scaled):
            ints = [round(s) for s in scaled]
            g = math.gcd(*ints)
            best_scale = denom / (min(vals) * max(g, 1))
            break
    parts = []
    for sym in sorted(nonzero):
        v = nonzero[sym] * best_scale
        if abs(v - 1.0) < 1e-3:
            parts.append(sym)
        elif abs(v - round(v)) < 1e-3:
            parts.append(f"{sym}{round(v)}")
        else:
            parts.append(f"{sym}{v:.3g}")
    return "".join(parts)


def _extract_composition(comp: Any) -> tuple[dict[str, float], float, str]:
    """Return ``(fractional_dict, total_atoms, formula_str)`` from a Composition, dict, or str."""
    if isinstance(comp, str):
        counts = _parse_formula(comp)
        total = sum(counts.values())
        return {k: v / total for k, v in counts.items()}, total, comp.strip()
    if isinstance(comp, Mapping):
        counts = {}
        for k, v in comp.items():
            sym = _norm_symbol(k)
            if sym is None:
                fail(
                    f"Unknown element {k!r} in composition mapping.",
                    fix_hint="Use element symbols as keys, e.g. {'Li': 15, 'Si': 4}.",
                )
            try:
                amt = float(v)
            except (TypeError, ValueError):
                fail(
                    f"Composition amount for {k!r} is not numeric ({v!r}).",
                    fix_hint="Pass positive numbers for element amounts.",
                )
            if amt > 0:
                counts[sym] = counts.get(sym, 0.0) + amt
        if not counts:
            fail("Composition mapping is empty.", fix_hint="Include at least one element with positive amount.")
        total = sum(counts.values())
        return {k: v / total for k, v in counts.items()}, total, _format_formula(counts)
    # Duck-type pymatgen Composition
    formula = getattr(comp, "reduced_formula", None) or getattr(comp, "formula", None)
    num_atoms = getattr(comp, "num_atoms", None)
    if hasattr(comp, "get_el_amt_dict") and callable(comp.get_el_amt_dict):
        raw = comp.get_el_amt_dict()
        fracs, total, auto_f = _extract_composition(raw)
        return fracs, float(num_atoms) if num_atoms is not None else total, str(formula or auto_f)
    if hasattr(comp, "as_dict") and callable(comp.as_dict):
        raw = comp.as_dict()
        if isinstance(raw, Mapping) and raw and not any(k.startswith("@") for k in raw):
            fracs, total, auto_f = _extract_composition(raw)
            return fracs, float(num_atoms) if num_atoms is not None else total, str(formula or auto_f)
    elems = getattr(comp, "elements", None)
    get_frac = getattr(comp, "get_atomic_fraction", None)
    if elems is not None and callable(get_frac):
        fracs_raw: dict[str, float] = {}
        for el in elems:
            sym = _norm_symbol(el)
            if sym is not None:
                f = float(get_frac(el))
                if f > 0:
                    fracs_raw[sym] = f
        if fracs_raw:
            s = sum(fracs_raw.values())
            fracs = {k: v / s for k, v in fracs_raw.items()}
            total = float(num_atoms) if num_atoms is not None else 1.0
            return fracs, total, str(formula or _format_formula(fracs))
    fail(
        f"Cannot read composition from {type(comp).__name__}.",
        fix_hint="Pass a pymatgen Composition, a formula string ('Li15Si4'), or a dict ({'Li': 15, 'Si': 4}).",
    )


def _clean_klabel(label: Any) -> str:
    """Normalize high-symmetry k/q-point labels (e.g. ``'\\\\Gamma'`` -> ``'Γ'``)."""
    s = str(label).strip()
    if s.startswith("$") and s.endswith("$") and len(s) >= 2:
        s = s[1:-1].strip()
    s = re.sub(r"\\Gamma\b|GAMMA\b|Gamma\b|gamma\b", "Γ", s)
    s = re.sub(r"\\Sigma\b", "Σ", s)
    s = re.sub(r"\\Delta\b", "Δ", s)
    s = re.sub(r"\\Lambda\b", "Λ", s)
    s = s.replace("\\", "")
    return s


def _dedup_ticks(raw_ticks: list[tuple[float, str]]) -> list[tuple[float, str]]:
    """Collapse duplicate ticks and merge branch-discontinuity labels at equal k/q positions."""
    if not raw_ticks:
        return []
    out: list[tuple[float, str]] = []
    for pos, lbl in raw_ticks:
        clean = _clean_klabel(lbl)
        if not clean:
            continue
        if out and abs(pos - out[-1][0]) <= 1e-6:
            prev_pos, prev_lbl = out[-1]
            parts = prev_lbl.split("|")
            if clean not in parts:
                out[-1] = (prev_pos, f"{prev_lbl}|{clean}")
        else:
            out.append((float(pos), clean))
    return out


def _clean_pourbaix_name(raw: Any) -> str:
    """Format a pymatgen PourbaixEntry / MultiEntry name into C9 markup."""
    if isinstance(raw, str):
        text = raw.strip()
    elif hasattr(raw, "name") and raw.name:
        text = str(raw.name).strip()
    elif hasattr(raw, "composition"):
        _, _, text = _extract_composition(raw.composition)
    else:
        text = str(raw).strip()
    text = _POURBAIX_CHARGE.sub(r"^{\1}", text)
    text = _POURBAIX_SOLID.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _parse_wavelength(raw: Any) -> float | None:
    """Parse a numeric wavelength (Å) or radiation anode name (e.g. ``'CuKa'``)."""
    if raw is None:
        return None
    if isinstance(raw, (int, float, np.integer, np.floating)) and not isinstance(raw, (bool, np.bool_)):
        val = float(raw)
        if math.isfinite(val) and val > 0:
            return val
        fail(f"Invalid wavelength {raw!r}.", fix_hint="Pass a positive wavelength in Å (e.g. 1.5406).")
    if isinstance(raw, str):
        key = re.sub(r"[\s_\-]", "", raw).lower()
        key = key.replace("α", "a").replace("β", "b")
        if key in _RADIATION_WAVELENGTHS:
            return _RADIATION_WAVELENGTHS[key]
        mt = re.search(r"([0-9]*\.?[0-9]+)", raw)
        if mt:
            val = float(mt.group(1))
            if val > 0:
                return val
    return None


def _format_hkl(entry: Any) -> str | None:
    """Format one pymatgen ``hkls`` slot (list of dicts, tuple, or str) as ``'(hkl)'``."""
    if entry is None:
        return None
    if isinstance(entry, str):
        s = entry.strip()
        return s if s else None
    if isinstance(entry, Mapping):
        hkl = entry.get("hkl")
        if hkl is not None:
            return _format_hkl(hkl)
        return None
    if isinstance(entry, Sequence):
        if not entry:
            return None
        first = entry[0]
        if isinstance(first, Mapping):
            return _format_hkl(first)
        if isinstance(first, (int, np.integer)) and len(entry) in (3, 4):
            nums = [int(v) for v in entry]
            if any(abs(v) >= 10 or v < 0 for v in nums):
                return "(" + " ".join(str(v) for v in nums) + ")"
            return "(" + "".join(str(v) for v in nums) + ")"
        return _format_hkl(first)
    return None


def _order_polygon_ccw(pts: np.ndarray) -> np.ndarray | None:
    """Deduplicate near-coincident vertices and order a convex polygon CCW around its centroid."""
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
        return None
    if not np.all(np.isfinite(pts)):
        return None
    unique: list[np.ndarray] = []
    for p in pts:
        if not any(np.linalg.norm(p - q) < 1e-6 for q in unique):
            unique.append(p)
    if len(unique) < 3:
        return None
    arr = np.asarray(unique, dtype=float)
    centroid = arr.mean(axis=0)
    angles = np.arctan2(arr[:, 1] - centroid[1], arr[:, 0] - centroid[0])
    arr = arr[np.argsort(angles)]
    area = 0.5 * float(np.sum(arr[:, 0] * np.roll(arr[:, 1], -1) - np.roll(arr[:, 0], -1) * arr[:, 1]))
    if abs(area) < 1e-12:
        return None
    return arr


# --------------------------------------------------------------------------- #
# Structure adapters (existing + dict support)
# --------------------------------------------------------------------------- #


def from_pymatgen(obj: Any) -> Structure:
    """``pymatgen.core.Structure``, ``Molecule``, or serialized structure dict -> :class:`Structure`.

    A disordered site becomes one atom per species at that position, with its occupancy.
    """
    if isinstance(obj, Mapping) and "sites" in obj:
        return _structure_from_dict(obj)
    sites = getattr(obj, "sites", None)
    if sites is None:
        fail(
            f"from_pymatgen: {type(obj).__name__} has no .sites.",
            fix_hint="Pass a pymatgen Structure, Molecule, or serialized structure dict with 'sites'.",
        )
    symbols: list[str] = []
    cart: list[np.ndarray] = []
    occ: list[float] = []
    for site in sites:
        species = getattr(site, "species", None)
        items = species.items() if species is not None else [(site.specie, 1.0)]
        for sp, amount in items:
            sym = element(str(getattr(sp, "symbol", sp)))
            if sym is None:
                fail(
                    f"from_pymatgen: cannot read species {sp!r}.",
                    fix_hint="Only element species are supported (no dummy species).",
                )
            symbols.append(sym)
            cart.append(np.asarray(site.coords, dtype=float))
            occ.append(float(amount))
    if not symbols:
        fail(
            "from_pymatgen: structure has no sites.",
            fix_hint="Pass a pymatgen Structure or Molecule containing at least one site.",
        )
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


def _structure_from_dict(obj: Mapping[str, Any]) -> Structure:
    """Parse a pymatgen/pymatviz JSON structure dict into :class:`Structure`."""
    sites = obj.get("sites")
    if not isinstance(sites, Sequence) or isinstance(sites, (str, bytes)) or not sites:
        fail(
            "Structure dict has empty or invalid 'sites'.",
            fix_hint="Pass a dict with non-empty 'sites' (and optional 'lattice': {'matrix': ...}).",
        )
    lattice = obj.get("lattice")
    cell: np.ndarray | None = None
    if isinstance(lattice, Mapping) and lattice.get("matrix") is not None:
        cell = np.asarray(lattice["matrix"], dtype=float)
    elif isinstance(lattice, Sequence) and not isinstance(lattice, (str, bytes)):
        arr = np.asarray(lattice, dtype=float)
        if arr.shape == (3, 3):
            cell = arr
    if cell is not None and (cell.shape != (3, 3) or abs(float(np.linalg.det(cell))) < 1e-6):
        cell = None

    symbols: list[str] = []
    cart: list[np.ndarray] = []
    occ: list[float] = []
    for i, site in enumerate(sites):
        if not isinstance(site, Mapping):
            fail(f"Structure dict sites[{i}] is not a mapping.", fix_hint="Each site must be a dict with 'species' and 'xyz' or 'abc'.")
        xyz = site.get("xyz")
        if xyz is None:
            xyz = site.get("coords")
        if xyz is None and site.get("abc") is not None and cell is not None:
            xyz = np.asarray(site["abc"], dtype=float) @ cell
        if xyz is None:
            fail(
                f"Structure dict sites[{i}] has neither 'xyz' nor ('abc' with 'lattice').",
                fix_hint="Provide Cartesian 'xyz' coordinates or fractional 'abc' coordinates with a lattice matrix.",
            )
        coords = np.asarray(xyz, dtype=float)
        raw_sp = site.get("species")
        pairs: list[tuple[str, float]] = []
        if isinstance(raw_sp, Sequence) and not isinstance(raw_sp, (str, bytes)):
            for sp in raw_sp:
                if isinstance(sp, Mapping):
                    sym = element(str(sp.get("element") or sp.get("symbol") or sp.get("label") or ""))
                    if sym is None:
                        fail(f"Cannot read species {sp!r} at site {i}.", fix_hint="Use valid element symbols in site species.")
                    pairs.append((sym, float(sp.get("occu", 1.0))))
                else:
                    sym = element(str(sp))
                    if sym is None:
                        fail(f"Cannot read species {sp!r} at site {i}.", fix_hint="Use valid element symbols in site species.")
                    pairs.append((sym, 1.0))
        elif isinstance(raw_sp, Mapping):
            for k, v in raw_sp.items():
                sym = element(str(k))
                if sym is None:
                    fail(f"Cannot read species {k!r} at site {i}.", fix_hint="Use valid element symbols in site species.")
                pairs.append((sym, float(v)))
        elif site.get("label"):
            sym = element(str(site["label"]))
            if sym is None:
                fail(f"Cannot read site label {site['label']!r} at site {i}.", fix_hint="Provide valid element symbols.")
            pairs.append((sym, 1.0))
        else:
            fail(f"Structure dict sites[{i}] has no 'species' or 'label'.", fix_hint="Include 'species': [{'element': 'Fe', 'occu': 1.0}].")
        for sym, amount in pairs:
            symbols.append(sym)
            cart.append(coords)
            occ.append(amount)

    return Structure(
        symbols=tuple(symbols),
        cart=np.asarray(cart, dtype=float),
        cell=cell,
        source={"path": None, "format": "pymatgen_dict"},
        occupancy=np.asarray(occ, dtype=float),
    )


def from_ase(obj: Any) -> Structure:
    """``ase.Atoms`` -> :class:`Structure`. A zero cell or all-False ``pbc`` gives a molecule."""
    if not hasattr(obj, "get_chemical_symbols") or not hasattr(obj, "get_positions"):
        fail(
            f"from_ase: {type(obj).__name__} is not an ase.Atoms.",
            fix_hint="Pass an ase.Atoms object (for example from ase.io.read).",
        )
    symbols = tuple(obj.get_chemical_symbols())
    cart = np.asarray(obj.get_positions(), dtype=float)
    cell = np.asarray(obj.get_cell(), dtype=float) if hasattr(obj, "get_cell") else None
    pbc = np.asarray(getattr(obj, "pbc", [True, True, True]), dtype=bool)
    if cell is not None and (not pbc.any() or abs(float(np.linalg.det(cell))) < 1e-6):
        cell = None
    return Structure(
        symbols=symbols,
        cart=cart,
        cell=cell,
        source={"path": None, "format": "ase"},
    )


# --------------------------------------------------------------------------- #
# XRD adapter
# --------------------------------------------------------------------------- #


def from_pymatgen_xrd(pattern: Any) -> Pattern:
    """``pymatgen.analysis.diffraction.core.DiffractionPattern`` (or dict) -> :class:`Pattern`.

    Extracts 2θ (``x``), intensities (``y``), optional ``hkls`` (stored as ``source["peaks"]``),
    ``d_hkls`` (stored in ``source["d_hkls"]``), and wavelength metadata. When ``wavelength`` is
    not explicitly attached but ``d_hkls`` is present and Bragg-consistent with ``x``, the exact
    Bragg wavelength ``2·d·sin(θ)`` is derived; otherwise ``wavelength`` stays ``None``.
    """
    if isinstance(pattern, Pattern):
        return pattern
    if isinstance(pattern, Mapping):
        raw_x = pattern.get("x") if "x" in pattern else pattern.get("two_theta")
        raw_y = pattern.get("y") if "y" in pattern else pattern.get("intensity")
        raw_hkls = pattern.get("hkls")
        raw_d = pattern.get("d_hkls")
        raw_lam = pattern.get("wavelength")
        raw_rad = pattern.get("radiation")
    else:
        raw_x = getattr(pattern, "x", None)
        raw_y = getattr(pattern, "y", None)
        raw_hkls = getattr(pattern, "hkls", None)
        raw_d = getattr(pattern, "d_hkls", None)
        raw_lam = getattr(pattern, "wavelength", None)
        raw_rad = getattr(pattern, "radiation", None)
        meta = getattr(pattern, "metadata", None)
        if raw_lam is None and isinstance(meta, Mapping):
            raw_lam = meta.get("wavelength")
        if raw_rad is None and isinstance(meta, Mapping):
            raw_rad = meta.get("radiation")

    if raw_x is None or raw_y is None:
        fail(
            f"from_pymatgen_xrd: {type(pattern).__name__} must provide x (2θ) and y (intensity).",
            fix_hint="Pass a pymatgen DiffractionPattern (with .x and .y) or a dict {'x': [...], 'y': [...]}.",
        )
    try:
        x_arr = np.asarray(raw_x, dtype=float)
        y_arr = np.asarray(raw_y, dtype=float)
    except (TypeError, ValueError):
        fail(
            "from_pymatgen_xrd: x and y must be numeric 1-D sequences.",
            fix_hint="Pass numeric 2θ angles (degrees) in x and intensities in y.",
        )
    if x_arr.ndim != 1 or y_arr.ndim != 1 or x_arr.size == 0:
        fail(
            f"from_pymatgen_xrd: x (shape {x_arr.shape}) and y (shape {y_arr.shape}) must be non-empty 1-D arrays.",
            fix_hint="Pass non-empty 1-D arrays of equal length.",
        )
    if x_arr.size != y_arr.size:
        fail(
            f"from_pymatgen_xrd: x has {x_arr.size} points but y has {y_arr.size}.",
            fix_hint="Ensure x and y have the same number of points.",
            rule="matter_length_mismatch",
        )
    if not np.all(np.isfinite(x_arr)) or not np.all(np.isfinite(y_arr)):
        fail(
            "from_pymatgen_xrd: x and y contain NaN or infinite values.",
            fix_hint="Remove non-finite values before converting.",
        )

    # Sort by 2θ and collapse any exact duplicate angles (summing intensity, keeping strongest hkl).
    order = np.argsort(x_arr, kind="stable")
    x_sorted = x_arr[order]
    y_sorted = y_arr[order]

    hkls_list: list[str | None] | None = None
    if raw_hkls is not None and not isinstance(raw_hkls, (str, bytes)) and len(raw_hkls) == len(x_arr):
        hkls_list = [_format_hkl(raw_hkls[int(i)]) for i in order]

    d_sorted: np.ndarray | None = None
    if raw_d is not None:
        try:
            d_arr = np.asarray(raw_d, dtype=float)
            if d_arr.ndim == 1 and d_arr.size == x_arr.size and np.all(np.isfinite(d_arr)):
                d_sorted = d_arr[order]
        except (TypeError, ValueError):
            d_sorted = None

    merged_x: list[float] = []
    merged_y: list[float] = []
    merged_hkls: list[str | None] = []
    merged_d: list[float] = []
    for idx in range(len(x_sorted)):
        xi, yi = float(x_sorted[idx]), float(y_sorted[idx])
        hkl_i = hkls_list[idx] if hkls_list is not None else None
        di = float(d_sorted[idx]) if d_sorted is not None else math.nan
        if merged_x and abs(xi - merged_x[-1]) <= 1e-6:
            merged_y[-1] += yi
            if merged_hkls[-1] is None and hkl_i is not None:
                merged_hkls[-1] = hkl_i
        else:
            merged_x.append(xi)
            merged_y.append(yi)
            merged_hkls.append(hkl_i)
            if d_sorted is not None:
                merged_d.append(di)

    x_final = np.asarray(merged_x, dtype=float)
    y_final = np.asarray(merged_y, dtype=float)

    wavelength = _parse_wavelength(raw_lam)
    if wavelength is None and raw_rad is not None:
        wavelength = _parse_wavelength(raw_rad)
    wavelength_source = "explicit" if wavelength is not None else None
    if wavelength is None and merged_d:
        d_vec = np.asarray(merged_d, dtype=float)
        valid = (d_vec > 0) & (x_final > 0) & (x_final < 180)
        if np.any(valid):
            lams = 2.0 * d_vec[valid] * np.sin(np.radians(0.5 * x_final[valid]))
            if np.all(np.isfinite(lams)) and lams.size > 0:
                med = float(np.median(lams))
                if med > 0 and float(np.max(np.abs(lams - med))) <= 1e-2 * med:
                    wavelength = round(med, 5)
                    wavelength_source = "bragg_from_d_hkls"

    peaks = [(float(pos), lbl) for pos, lbl in zip(x_final, merged_hkls, strict=True) if lbl]
    source: dict[str, Any] = {
        "path": None,
        "format": "pymatgen_xrd",
    }
    if peaks:
        source["peaks"] = peaks
        source["hkls"] = [lbl for lbl in merged_hkls]
    if merged_d:
        source["d_hkls"] = merged_d
    if isinstance(raw_rad, str) and raw_rad.strip():
        source["radiation"] = raw_rad.strip()
    if wavelength_source is not None:
        source["wavelength_source"] = wavelength_source

    reflections = x_final if (peaks or len(x_final) <= 60) else None
    return Pattern(
        x=x_final,
        y=y_final,
        x_kind="two_theta",
        wavelength=wavelength,
        reflections=reflections,
        source=source,
    )


# --------------------------------------------------------------------------- #
# Phase diagram adapter (binary convex_hull & ternary)
# --------------------------------------------------------------------------- #


def _ternary_lower_hull(
    u: np.ndarray, v: np.ndarray, e: np.ndarray
) -> tuple[set[int], list[tuple[int, int]]]:
    """Compute exact 2D lower convex hull vertices and non-crossing tie-lines in pure NumPy."""
    n = len(e)
    # Keep only the lowest energy entry per unique (u, v) composition.
    best_by_comp: dict[tuple[float, float], int] = {}
    for i in range(n):
        key = (round(float(u[i]), 5), round(float(v[i]), 5))
        if key not in best_by_comp or e[i] < e[best_by_comp[key]]:
            best_by_comp[key] = i
    cand = sorted(best_by_comp.values())
    m = len(cand)
    if m < 3:
        return set(cand), []

    cu = u[cand]
    cv = v[cand]
    ce = e[cand]
    stable_local: set[int] = set()
    raw_edges: set[tuple[int, int]] = set()
    tol = 1e-6

    for a in range(m):
        for b in range(a + 1, m):
            for c in range(b + 1, m):
                mat = np.array(
                    [
                        [cu[a], cv[a], 1.0],
                        [cu[b], cv[b], 1.0],
                        [cu[c], cv[c], 1.0],
                    ],
                    dtype=float,
                )
                det = float(np.linalg.det(mat))
                if abs(det) < 1e-10:
                    continue
                coeffs = np.linalg.solve(mat, np.array([ce[a], ce[b], ce[c]], dtype=float))
                plane = coeffs[0] * cu + coeffs[1] * cv + coeffs[2]
                if np.all(ce >= plane - tol):
                    stable_local.update((a, b, c))
                    raw_edges.add((a, b))
                    raw_edges.add((b, c))
                    raw_edges.add((a, c))

    # Map back to original indices and filter any crossing diagonals from coplanar facets.
    def _crosses(e1: tuple[int, int], e2: tuple[int, int]) -> bool:
        i1, j1 = e1
        i2, j2 = e2
        if len({i1, j1, i2, j2}) < 4:
            return False
        p1, p2 = (u[i1], v[i1]), (u[j1], v[j1])
        q1, q2 = (u[i2], v[i2]), (u[j2], v[j2])

        def _orient(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
            return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

        o1 = _orient(p1, p2, q1)
        o2 = _orient(p1, p2, q2)
        o3 = _orient(q1, q2, p1)
        o4 = _orient(q1, q2, p2)
        return (o1 * o2 < -1e-10) and (o3 * o4 < -1e-10)

    stable_global = {cand[i] for i in stable_local}
    candidate_edges = sorted((min(cand[i], cand[j]), max(cand[i], cand[j])) for i, j in raw_edges)
    # Prefer shorter tie-lines first if a coplanar quad produces two crossing diagonals.
    candidate_edges.sort(key=lambda ij: math.hypot(u[ij[1]] - u[ij[0]], v[ij[1]] - v[ij[0]]))
    accepted: list[tuple[int, int]] = []
    for edge in candidate_edges:
        if not any(_crosses(edge, prev) for prev in accepted):
            accepted.append(edge)
    return stable_global, accepted


def from_pymatgen_phase_diagram(pd_or_entries: Any) -> dict[str, Any]:
    """``pymatgen.analysis.phase_diagram.PhaseDiagram`` or list of entries -> panel kwargs.

    Detects binary vs ternary chemical systems and returns a dict with ``"kind"`` set to
    ``"convex_hull"`` (2 elements) or ``"ternary"`` (3 elements), ready for
    :func:`mintmatter.convex_hull` or :func:`mintmatter.ternary`.
    """
    pd_obj = None
    if isinstance(pd_or_entries, Mapping):
        if "entries" in pd_or_entries:
            entries_raw = pd_or_entries["entries"]
        else:
            fail(
                "from_pymatgen_phase_diagram: dict input must contain an 'entries' list.",
                fix_hint="Pass a pymatgen PhaseDiagram, a list of PDEntry/entry dicts, or {'entries': [...]}.",
            )
    elif isinstance(pd_or_entries, Sequence) and not isinstance(pd_or_entries, (str, bytes)):
        entries_raw = pd_or_entries
    else:
        pd_obj = pd_or_entries
        entries_raw = (
            getattr(pd_obj, "all_entries", None)
            or getattr(pd_obj, "entries", None)
            or getattr(pd_obj, "pd_entries", None)
            or getattr(pd_obj, "qhull_entries", None)
        )
        if entries_raw is None:
            fail(
                f"from_pymatgen_phase_diagram: {type(pd_or_entries).__name__} is not a PhaseDiagram or entry sequence.",
                fix_hint="Pass a pymatgen PhaseDiagram or a list of PDEntry objects / entry dicts.",
            )

    entries_list = list(entries_raw)
    if len(entries_list) < 2:
        fail(
            f"from_pymatgen_phase_diagram: got {len(entries_list)} entry(ies); at least 2 are needed.",
            fix_hint="Provide entries spanning a binary (2 elements) or ternary (3 elements) chemical system.",
        )

    get_form_fn = getattr(pd_obj, "get_form_energy_per_atom", None) if pd_obj is not None else None
    get_ehull_fn = getattr(pd_obj, "get_e_above_hull", None) if pd_obj is not None else None
    stable_set_ids: set[int] | None = None
    if pd_obj is not None and getattr(pd_obj, "stable_entries", None) is not None:
        stable_set_ids = {id(e) for e in pd_obj.stable_entries}

    parsed: list[dict[str, Any]] = []
    all_els: set[str] = set()
    for i, entry in enumerate(entries_list):
        if isinstance(entry, Mapping):
            comp_raw = entry.get("composition") or entry.get("formula") or entry.get("name")
            if comp_raw is None:
                fail(
                    f"from_pymatgen_phase_diagram: entries[{i}] has no 'composition' or 'formula'.",
                    fix_hint="Give each entry dict a 'composition' (str or dict) and energy.",
                )
            fracs, n_atoms, formula = _extract_composition(comp_raw)
            label = str(entry.get("name") or entry.get("formula") or formula).strip() or formula
            e_form = (
                entry.get("e_form_per_atom")
                if entry.get("e_form_per_atom") is not None
                else entry.get("formation_energy_per_atom")
                if entry.get("formation_energy_per_atom") is not None
                else entry.get("formation_energy")
            )
            e_per_atom = entry.get("energy_per_atom")
            if e_per_atom is None and entry.get("energy") is not None:
                e_per_atom = float(entry["energy"]) / max(n_atoms, 1e-12)
            e_above = entry.get("e_above_hull")
            if e_above is None:
                e_above = entry.get("e_above_hull_per_atom")
            is_stable = entry.get("is_stable")
        else:
            comp_raw = getattr(entry, "composition", None)
            if comp_raw is None:
                fail(
                    f"from_pymatgen_phase_diagram: entries[{i}] ({type(entry).__name__}) has no .composition.",
                    fix_hint="Pass pymatgen PDEntry objects or dicts with 'composition' and 'energy'.",
                )
            fracs, n_atoms, formula = _extract_composition(comp_raw)
            label = str(getattr(entry, "name", None) or formula).strip() or formula
            e_form = None
            if callable(get_form_fn):
                e_form = float(get_form_fn(entry))
            else:
                e_form = getattr(entry, "e_form_per_atom", None)
                if e_form is None:
                    e_form = getattr(entry, "formation_energy_per_atom", None)
            e_per_atom = getattr(entry, "energy_per_atom", None)
            if e_per_atom is None and getattr(entry, "energy", None) is not None:
                e_per_atom = float(entry.energy) / max(n_atoms, 1e-12)
            e_above = float(get_ehull_fn(entry)) if callable(get_ehull_fn) else getattr(entry, "e_above_hull", None)
            is_stable = (id(entry) in stable_set_ids) if stable_set_ids is not None else getattr(entry, "is_stable", None)

        all_els.update(fracs.keys())
        parsed.append(
            {
                "raw": entry,
                "fracs": fracs,
                "label": label,
                "e_form": None if e_form is None else float(e_form),
                "e_per_atom": None if e_per_atom is None else float(e_per_atom),
                "e_above": None if e_above is None else float(e_above),
                "is_stable": None if is_stable is None else bool(is_stable),
            }
        )

    # Determine chemical system elements (preserving pd.elements order when available).
    ordered_els: list[str] = []
    if pd_obj is not None and getattr(pd_obj, "elements", None) is not None:
        for el in pd_obj.elements:
            sym = _norm_symbol(el)
            if sym is not None and sym in all_els and sym not in ordered_els:
                ordered_els.append(sym)
    for sym in sorted(all_els):
        if sym not in ordered_els:
            ordered_els.append(sym)

    if len(ordered_els) not in (2, 3):
        fail(
            f"from_pymatgen_phase_diagram: system has {len(ordered_els)} element(s) ({', '.join(ordered_els)}); "
            "expected a binary (2) or ternary (3) system.",
            fix_hint="Filter entries to a 2-element system (for convex_hull) or 3-element system (for ternary).",
        )

    # Compute formation energies per atom if not already provided.
    need_eform = any(p["e_form"] is None for p in parsed)
    if need_eform:
        el_refs: dict[str, float] = {}
        if pd_obj is not None and isinstance(getattr(pd_obj, "el_refs", None), Mapping):
            for el_k, ref_e in pd_obj.el_refs.items():
                sym = _norm_symbol(el_k)
                if sym is not None:
                    val = getattr(ref_e, "energy_per_atom", None)
                    if val is None and getattr(ref_e, "energy", None) is not None:
                        _, na, _ = _extract_composition(ref_e.composition)
                        val = float(ref_e.energy) / max(na, 1e-12)
                    if val is not None:
                        el_refs[sym] = float(val)
        for p in parsed:
            if len(p["fracs"]) == 1 and p["e_per_atom"] is not None:
                only_el = next(iter(p["fracs"]))
                if only_el not in el_refs or p["e_per_atom"] < el_refs[only_el]:
                    el_refs[only_el] = p["e_per_atom"]
        for p in parsed:
            if p["e_form"] is not None:
                continue
            if p["e_per_atom"] is not None and all(el in el_refs for el in p["fracs"]):
                p["e_form"] = p["e_per_atom"] - sum(f * el_refs[el] for el, f in p["fracs"].items())
            elif p["is_stable"] is not None and len(ordered_els) == 3:
                # Ternary with explicit stability flags does not strictly require energies.
                continue
            else:
                missing = [el for el in ordered_els if el not in el_refs]
                fail(
                    f"from_pymatgen_phase_diagram: cannot compute formation energies (missing elemental references: {', '.join(missing) or 'energies'}).",
                    fix_hint="Include pure elemental end-member entries (or pass precomputed 'e_form_per_atom' on each entry).",
                )

    if len(ordered_els) == 2:
        el_a, el_b = ordered_els[0], ordered_els[1]
        rows = sorted(
            (
                (float(p["fracs"].get(el_b, 0.0)), float(p["e_form"]), p["label"])
                for p in parsed
            ),
            key=lambda r: (r[0], r[1]),
        )
        xs = [r[0] for r in rows]
        efs = [r[1] for r in rows]
        labels = [r[2] for r in rows]
        if min(xs) > 1e-9 or max(xs) < 1.0 - 1e-9:
            fail(
                f"from_pymatgen_phase_diagram: binary {el_a}–{el_b} system is missing an elemental end-member.",
                fix_hint=f"Include pure {el_a} (x = 0) and pure {el_b} (x = 1) entries.",
            )
        return {
            "kind": "convex_hull",
            "x": xs,
            "formation_energy": efs,
            "labels": labels,
            "endmembers": (el_a, el_b),
        }

    # Ternary system (3 elements)
    el_a, el_b, el_c = ordered_els[0], ordered_els[1], ordered_els[2]
    u = np.array([float(p["fracs"].get(el_b, 0.0)) for p in parsed], dtype=float)
    v = np.array([float(p["fracs"].get(el_c, 0.0)) for p in parsed], dtype=float)
    has_all_eform = all(p["e_form"] is not None for p in parsed)

    hull_stable: set[int] = set()
    tie_lines: list[tuple[int, int]] = []
    if has_all_eform:
        e_arr = np.array([float(p["e_form"]) for p in parsed], dtype=float)
        hull_stable, tie_lines = _ternary_lower_hull(u, v, e_arr)

    # Prefer explicit pd.facets when provided on a PhaseDiagram object.
    if pd_obj is not None and getattr(pd_obj, "facets", None) is not None and getattr(pd_obj, "qhull_entries", None) is not None:
        qhull_entries = list(pd_obj.qhull_entries)
        id_to_idx = {id(p["raw"]): idx for idx, p in enumerate(parsed)}
        facet_edges: set[tuple[int, int]] = set()
        for facet in pd_obj.facets:
            mapped: list[int] = []
            for q_idx in facet:
                if 0 <= int(q_idx) < len(qhull_entries):
                    ent = qhull_entries[int(q_idx)]
                    if id(ent) in id_to_idx:
                        mapped.append(id_to_idx[id(ent)])
            if len(mapped) == 3:
                for i_f in range(3):
                    a_i, b_i = mapped[i_f], mapped[(i_f + 1) % 3]
                    if a_i != b_i:
                        facet_edges.add((min(a_i, b_i), max(a_i, b_i)))
        if facet_edges:
            tie_lines = sorted(facet_edges)

    points: list[tuple[float, float, float, str, bool]] = []
    for idx, p in enumerate(parsed):
        fa = float(p["fracs"].get(el_a, 0.0))
        fb = float(p["fracs"].get(el_b, 0.0))
        fc = float(p["fracs"].get(el_c, 0.0))
        if p["is_stable"] is not None:
            st = bool(p["is_stable"])
        elif p["e_above"] is not None:
            st = float(p["e_above"]) <= 1e-6
        else:
            st = idx in hull_stable
        points.append((fa, fb, fc, p["label"], st))

    return {
        "kind": "ternary",
        "points": points,
        "corners": (el_a, el_b, el_c),
        "tie_lines": tie_lines,
    }


# --------------------------------------------------------------------------- #
# Electronic band structure & DOS adapter
# --------------------------------------------------------------------------- #


def _extract_dos_density(dos_obj: Any) -> np.ndarray | None:
    """Sum spin channels of a pymatgen Dos / dict into a non-negative 1-D array."""
    dens = dos_obj.get("densities") if isinstance(dos_obj, Mapping) else getattr(dos_obj, "densities", None)
    if dens is None:
        return None
    if isinstance(dens, Mapping):
        if not dens:
            return None
        arrays = [np.abs(np.asarray(v, dtype=float)) for v in dens.values()]
        total = np.sum(arrays, axis=0)
    else:
        total = np.asarray(dens, dtype=float)
    if total.ndim != 1 or total.size == 0 or not np.all(np.isfinite(total)):
        return None
    return np.clip(total, 0.0, None)


def _extract_k_ticks_from_points(
    dist: np.ndarray, kpoints: Sequence[Any] | None, branches: Sequence[Any] | None
) -> list[tuple[float, str]]:
    raw: list[tuple[float, str]] = []
    if kpoints is not None and len(kpoints) == len(dist):
        for pos, kp in zip(dist, kpoints, strict=True):
            lbl = kp.get("label") if isinstance(kp, Mapping) else getattr(kp, "label", None)
            if lbl:
                raw.append((float(pos), str(lbl)))
    if not raw and branches:
        for br in branches:
            if not isinstance(br, Mapping):
                continue
            name = str(br.get("name", ""))
            s_idx = br.get("start_index")
            e_idx = br.get("end_index")
            if "-" in name and s_idx is not None and e_idx is not None:
                left, right = name.split("-", 1)
                if 0 <= int(s_idx) < len(dist):
                    raw.append((float(dist[int(s_idx)]), left))
                if 0 <= int(e_idx) < len(dist):
                    raw.append((float(dist[int(e_idx)]), right))
    return _dedup_ticks(raw)


def _extract_k_dist(obj: Any, points: Sequence[Any] | None, n_k: int) -> np.ndarray:
    raw_dist = obj.get("distance") if isinstance(obj, Mapping) else getattr(obj, "distance", None)
    if raw_dist is None and isinstance(obj, Mapping):
        raw_dist = obj.get("k_dist")
        if raw_dist is None:
            raw_dist = obj.get("q_dist")
    if raw_dist is not None:
        dist = np.asarray(raw_dist, dtype=float)
        if dist.ndim == 1 and dist.size == n_k and np.all(np.isfinite(dist)):
            return dist
    if points is not None and len(points) == n_k:
        coords: list[np.ndarray] = []
        lat_rec = obj.get("lattice_rec") if isinstance(obj, Mapping) else getattr(obj, "lattice_rec", None)
        rec_mat = None
        if lat_rec is not None:
            mat = lat_rec.get("matrix") if isinstance(lat_rec, Mapping) else getattr(lat_rec, "matrix", None)
            if mat is not None:
                rec_mat = np.asarray(mat, dtype=float)
        for pt in points:
            c = pt.get("cart_coords") if isinstance(pt, Mapping) else getattr(pt, "cart_coords", None)
            if c is None:
                f = pt.get("frac_coords") if isinstance(pt, Mapping) else getattr(pt, "frac_coords", None)
                if f is not None:
                    f_arr = np.asarray(f, dtype=float)
                    c = f_arr @ rec_mat if rec_mat is not None else f_arr
                elif isinstance(pt, (Sequence, np.ndarray)) and not isinstance(pt, (str, bytes)):
                    c = np.asarray(pt, dtype=float)
            if c is not None:
                coords.append(np.asarray(c, dtype=float))
        if len(coords) == n_k:
            c_arr = np.asarray(coords, dtype=float)
            steps = np.linalg.norm(np.diff(c_arr, axis=0), axis=1)
            dist = np.concatenate(([0.0], np.cumsum(steps)))
            if dist[-1] > 0:
                return dist
    return np.linspace(0.0, 1.0, n_k)


def from_pymatgen_bands_dos(band_structure: Any, dos: Any = None) -> dict[str, Any]:
    """``pymatgen`` ``BandStructureSymmLine`` (+ optional ``CompleteDos`` / ``Dos``) -> ``mm.band_dos`` kwargs."""
    is_map = isinstance(band_structure, Mapping)
    raw_bands = band_structure.get("bands") if is_map else getattr(band_structure, "bands", None)
    if raw_bands is None:
        fail(
            f"from_pymatgen_bands_dos: {type(band_structure).__name__} has no bands data.",
            fix_hint="Pass a pymatgen BandStructureSymmLine (with .bands, .distance, .efermi) or equivalent dict.",
        )

    spin_label: str | None = None
    if isinstance(raw_bands, Mapping):
        if not raw_bands:
            fail("from_pymatgen_bands_dos: bands mapping is empty.", fix_hint="Provide at least one spin channel in bands.")
        channels = [np.asarray(v, dtype=float) for v in raw_bands.values()]
        if len(channels) > 1:
            spin_label = "spin-polarised"
        try:
            bands_arr = np.vstack(channels)
        except ValueError as exc:
            fail(
                f"from_pymatgen_bands_dos: spin channels have mismatched shapes ({exc}).",
                fix_hint="Ensure every spin channel has shape (n_bands, n_kpoints).",
            )
    else:
        bands_arr = np.asarray(raw_bands, dtype=float)

    if bands_arr.ndim != 2 or bands_arr.shape[0] < 1 or bands_arr.shape[1] < 2:
        fail(
            f"from_pymatgen_bands_dos: bands has shape {bands_arr.shape}; expected (n_bands, n_kpoints) with n_k >= 2.",
            fix_hint="Pass a 2-D array of band energies along the k-path.",
        )
    if not np.all(np.isfinite(bands_arr)):
        fail("from_pymatgen_bands_dos: bands contain NaN or infinite values.", fix_hint="Pass finite band energies (eV).")

    n_k = bands_arr.shape[1]
    kpoints = band_structure.get("kpoints") if is_map else getattr(band_structure, "kpoints", None)
    branches = band_structure.get("branches") if is_map else getattr(band_structure, "branches", None)
    dist = _extract_k_dist(band_structure, kpoints, n_k)
    if len(dist) != n_k and bands_arr.shape[0] == n_k:
        bands_arr = bands_arr.T
        n_k = bands_arr.shape[1]

    raw_ticks = band_structure.get("k_ticks") if is_map else getattr(band_structure, "k_ticks", None)
    if raw_ticks:
        k_ticks = _dedup_ticks([(float(p), str(lbl)) for p, lbl in raw_ticks])
    else:
        k_ticks = _extract_k_ticks_from_points(dist, kpoints, branches)

    efermi_raw = band_structure.get("efermi") if is_map else getattr(band_structure, "efermi", None)
    if efermi_raw is None and is_map:
        efermi_raw = band_structure.get("fermi")
    fermi = float(efermi_raw) if efermi_raw is not None else 0.0

    out: dict[str, Any] = {
        "k_dist": dist.tolist(),
        "bands": bands_arr.tolist(),
        "k_ticks": k_ticks,
        "fermi": fermi,
    }
    if spin_label is not None:
        out["spin"] = spin_label

    # Keep the band gap inside ylim for wide-gap insulators too.
    eb = bands_arr - fermi
    valence_max = float(eb[eb <= 0.005].max()) if np.any(eb <= 0.005) else -3.5
    cond_min = float(eb[eb >= -0.005].min()) if np.any(eb >= -0.005) else 4.5
    y_lo = min(-3.5, valence_max - 1.5)
    y_hi = max(4.5, cond_min + 1.5)
    if y_lo != -3.5 or y_hi != 4.5:
        out["ylim"] = (round(y_lo, 2), round(y_hi, 2))

    if dos is not None:
        dos_map = isinstance(dos, Mapping)
        raw_e = dos.get("energies") if dos_map else getattr(dos, "energies", None)
        if raw_e is None and dos_map:
            raw_e = dos.get("dos_energy")
        if raw_e is None:
            fail(
                f"from_pymatgen_bands_dos: dos ({type(dos).__name__}) has no .energies.",
                fix_hint="Pass a pymatgen Dos / CompleteDos or a dict with 'energies' and 'densities' or 'pdos'.",
            )
        dos_e = np.asarray(raw_e, dtype=float)
        if dos_e.ndim != 1 or dos_e.size < 2 or not np.all(np.isfinite(dos_e)):
            fail("from_pymatgen_bands_dos: dos energies must be a finite 1-D array.", fix_hint="Check dos.energies.")
        dos_ef = dos.get("efermi") if dos_map else getattr(dos, "efermi", None)
        if dos_ef is not None:
            dos_e = dos_e - float(dos_ef) + fermi

        pdos: dict[str, list[float]] = {}
        if not dos_map and hasattr(dos, "get_element_dos") and callable(dos.get_element_dos):
            try:
                el_dos = dos.get_element_dos()
                for el_k, sub_dos in (el_dos or {}).items():
                    arr = _extract_dos_density(sub_dos)
                    if arr is not None and len(arr) == len(dos_e):
                        pdos[str(getattr(el_k, "symbol", el_k))] = arr.tolist()
            except (AttributeError, KeyError, TypeError, ValueError, RuntimeError):
                pdos = {}
        if not pdos and not dos_map and hasattr(dos, "get_spd_dos") and callable(dos.get_spd_dos):
            try:
                spd_dos = dos.get_spd_dos()
                for orb_k, sub_dos in (spd_dos or {}).items():
                    arr = _extract_dos_density(sub_dos)
                    if arr is not None and len(arr) == len(dos_e):
                        pdos[str(getattr(orb_k, "name", orb_k))] = arr.tolist()
            except (AttributeError, KeyError, TypeError, ValueError, RuntimeError):
                pdos = {}
        if not pdos and dos_map and isinstance(dos.get("pdos"), Mapping):
            for orb_k, vals in dos["pdos"].items():
                arr = np.clip(np.asarray(vals, dtype=float), 0.0, None)
                if arr.ndim == 1 and len(arr) == len(dos_e):
                    pdos[str(orb_k)] = arr.tolist()
        if not pdos:
            total = _extract_dos_density(dos)
            if total is None or len(total) != len(dos_e):
                fail(
                    "from_pymatgen_bands_dos: could not extract DOS densities matching energies.",
                    fix_hint="Provide dos.densities, dos.get_element_dos(), or dos['pdos'].",
                )
            pdos = {"Total": total.tolist()}
        out["dos_energy"] = dos_e.tolist()
        out["pdos"] = pdos

    return out


# --------------------------------------------------------------------------- #
# Phonon dispersion & DOS adapter (pymatgen + phonopy)
# --------------------------------------------------------------------------- #


def _from_phonopy_band_dict(bs: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, list[tuple[float, str]]]:
    """Parse ``phonopy.get_band_structure_dict()`` into ``(q_dist, freqs[branches, q], q_ticks)``."""
    dists_seg = bs.get("distances")
    freqs_seg = bs.get("frequencies")
    if not isinstance(dists_seg, Sequence) or not isinstance(freqs_seg, Sequence):
        fail(
            "from_pymatgen_phonon: phonopy dict must contain 'distances' and 'frequencies' lists.",
            fix_hint="Pass the dict returned by phonopy.get_band_structure_dict().",
        )
    if len(dists_seg) != len(freqs_seg) or len(dists_seg) == 0:
        fail(
            "from_pymatgen_phonon: phonopy 'distances' and 'frequencies' segment counts do not match.",
            fix_hint="Ensure 'distances' and 'frequencies' have one non-empty entry per path segment.",
            rule="matter_length_mismatch",
        )

    q_chunks: list[np.ndarray] = []
    f_chunks: list[np.ndarray] = []
    seg_bounds: list[tuple[float, float]] = []
    offset = 0.0
    for idx, (d_raw, f_raw) in enumerate(zip(dists_seg, freqs_seg, strict=True)):
        d_arr = np.asarray(d_raw, dtype=float)
        f_arr = np.asarray(f_raw, dtype=float)
        if d_arr.ndim != 1 or f_arr.ndim != 2:
            fail(
                f"from_pymatgen_phonon: segment {idx} has bad shapes (distances {d_arr.shape}, frequencies {f_arr.shape}).",
                fix_hint="Each phonopy segment needs 1-D distances and 2-D frequencies (n_q, n_branches).",
            )
        if f_arr.shape[0] != d_arr.size and f_arr.shape[1] == d_arr.size:
            f_arr = f_arr.T
        if f_arr.shape[0] != d_arr.size:
            fail(
                f"from_pymatgen_phonon: segment {idx} frequencies shape {f_arr.shape} does not match {d_arr.size} q-points.",
                fix_hint="Each phonopy segment needs one frequency row per q-point.",
                rule="matter_length_mismatch",
            )
        # Ensure cumulative non-decreasing distances across segments.
        if q_chunks and d_arr[0] < q_chunks[-1][-1] - 1e-9:
            offset = float(q_chunks[-1][-1]) - float(d_arr[0])
        d_shifted = d_arr + offset
        q_chunks.append(d_shifted)
        f_chunks.append(f_arr)
        seg_bounds.append((float(d_shifted[0]), float(d_shifted[-1])))

    q_dist = np.concatenate(q_chunks)
    freqs = np.vstack(f_chunks).T  # (n_branches, n_q)

    raw_ticks: list[tuple[float, str]] = []
    labels = bs.get("labels")
    if isinstance(labels, Sequence) and not isinstance(labels, (str, bytes)):
        if len(labels) == len(seg_bounds) and all(
            isinstance(item, Sequence) and not isinstance(item, (str, bytes)) and len(item) == 2 for item in labels
        ):
            for (d0, d1), (l0, l1) in zip(seg_bounds, labels, strict=True):
                raw_ticks.append((d0, str(l0)))
                raw_ticks.append((d1, str(l1)))
        elif len(labels) == len(seg_bounds) + 1:
            raw_ticks.append((seg_bounds[0][0], str(labels[0])))
            for (_, d1), lbl in zip(seg_bounds, labels[1:], strict=True):
                raw_ticks.append((d1, str(lbl)))
    return q_dist, freqs, _dedup_ticks(raw_ticks)


def from_pymatgen_phonon(band_structure: Any, dos: Any = None) -> dict[str, Any]:
    """``pymatgen`` ``PhononBandStructureSymmLine`` / ``PhononDos`` or phonopy dicts -> ``mm.phonon`` kwargs."""
    is_map = isinstance(band_structure, Mapping)
    unit = "THz"

    if is_map and "distances" in band_structure and "frequencies" in band_structure:
        # Phonopy get_band_structure_dict() format (list of segment arrays).
        first_d = band_structure["distances"]
        if isinstance(first_d, Sequence) and first_d and isinstance(first_d[0], (Sequence, np.ndarray)) and not isinstance(first_d[0], (str, bytes)):
            q_dist, freqs, q_ticks = _from_phonopy_band_dict(band_structure)
        else:
            q_dist = np.asarray(band_structure["distances"], dtype=float)
            freqs = np.asarray(band_structure["frequencies"], dtype=float)
            if freqs.ndim == 2 and freqs.shape[1] != len(q_dist) and freqs.shape[0] == len(q_dist):
                freqs = freqs.T
            q_ticks = _dedup_ticks([(float(p), str(lbl)) for p, lbl in (band_structure.get("q_ticks") or ())])
        unit = str(band_structure.get("unit") or "THz")
    else:
        raw_bands = band_structure.get("bands") if is_map else getattr(band_structure, "bands", None)
        if raw_bands is None and is_map:
            raw_bands = band_structure.get("frequencies")
        if raw_bands is None:
            fail(
                f"from_pymatgen_phonon: {type(band_structure).__name__} has no .bands or 'frequencies'.",
                fix_hint="Pass a pymatgen PhononBandStructureSymmLine or a phonopy band structure dict.",
            )
        freqs = np.asarray(raw_bands, dtype=float)
        if freqs.ndim != 2 or freqs.shape[0] < 1 or freqs.shape[1] < 2:
            fail(
                f"from_pymatgen_phonon: frequencies shape {freqs.shape} is invalid.",
                fix_hint="Pass a 2-D array of phonon branch frequencies along the q-path.",
            )
        if not np.all(np.isfinite(freqs)):
            fail("from_pymatgen_phonon: frequencies contain NaN or infinite values.", fix_hint="Pass finite frequencies.")
        n_q = freqs.shape[1]
        qpoints = band_structure.get("qpoints") if is_map else getattr(band_structure, "qpoints", None)
        branches = band_structure.get("branches") if is_map else getattr(band_structure, "branches", None)
        q_dist = _extract_k_dist(band_structure, qpoints, n_q)
        if len(q_dist) != n_q and freqs.shape[0] == n_q:
            freqs = freqs.T
            n_q = freqs.shape[1]
        raw_ticks = band_structure.get("q_ticks") if is_map else getattr(band_structure, "q_ticks", None)
        if raw_ticks:
            q_ticks = _dedup_ticks([(float(p), str(lbl)) for p, lbl in raw_ticks])
        else:
            q_ticks = _extract_k_ticks_from_points(q_dist, qpoints, branches)
            if not q_ticks:
                # Fall back to pymatgen labels_dict if present.
                labels_dict = band_structure.get("labels_dict") if is_map else getattr(band_structure, "labels_dict", None)
                if isinstance(labels_dict, Mapping) and qpoints is not None and len(qpoints) == len(q_dist):
                    label_coords: list[tuple[np.ndarray, str]] = []
                    for lbl, kp in labels_dict.items():
                        fc = kp.get("frac_coords") if isinstance(kp, Mapping) else getattr(kp, "frac_coords", kp)
                        label_coords.append((np.asarray(fc, dtype=float), str(lbl)))
                    matched: list[tuple[float, str]] = []
                    for pos, qp in zip(q_dist, qpoints, strict=True):
                        fc = qp.get("frac_coords") if isinstance(qp, Mapping) else getattr(qp, "frac_coords", qp)
                        fc_arr = np.asarray(fc, dtype=float)
                        for ref_fc, lbl in label_coords:
                            if fc_arr.shape == ref_fc.shape and np.allclose(fc_arr, ref_fc, atol=1e-4):
                                matched.append((float(pos), lbl))
                                break
                    q_ticks = _dedup_ticks(matched)
        unit = str((band_structure.get("unit") if is_map else getattr(band_structure, "unit", None)) or "THz")

    out: dict[str, Any] = {
        "q_dist": q_dist.tolist(),
        "frequencies": freqs.tolist(),
        "q_ticks": q_ticks,
        "unit": unit,
        "input_unit": unit,
    }

    if dos is not None:
        dos_map = isinstance(dos, Mapping)
        if dos_map:
            raw_f = dos.get("frequency_points")
            if raw_f is None:
                raw_f = dos.get("frequencies")
            if raw_f is None:
                raw_f = dos.get("dos_frequency")
            raw_d = dos.get("total_dos")
            if raw_d is None:
                raw_d = dos.get("densities")
            if raw_d is None:
                raw_d = dos.get("dos")
        else:
            raw_f = getattr(dos, "frequencies", None)
            raw_d = getattr(dos, "densities", None)
        if raw_f is None or raw_d is None:
            fail(
                f"from_pymatgen_phonon: dos ({type(dos).__name__}) must provide frequencies and densities.",
                fix_hint="Pass a pymatgen PhononDos (.frequencies, .densities) or phonopy dict ('frequency_points', 'total_dos').",
            )
        df = np.asarray(raw_f, dtype=float)
        dv = np.clip(np.asarray(raw_d, dtype=float), 0.0, None)
        if df.ndim != 1 or dv.ndim != 1 or df.size != dv.size or df.size < 2:
            fail(
                "from_pymatgen_phonon: dos frequencies and densities must be 1-D arrays of equal length >= 2.",
                fix_hint="Pass matching 1-D frequency and DOS arrays.",
                rule="matter_length_mismatch",
            )
        out["dos_frequency"] = df.tolist()
        out["dos"] = dv.tolist()

    return out


# --------------------------------------------------------------------------- #
# Pourbaix diagram adapter
# --------------------------------------------------------------------------- #


def from_pymatgen_pourbaix(pourbaix: Any) -> dict[str, Any]:
    """``pymatgen.analysis.pourbaix_diagram.PourbaixDiagram`` -> ``mm.pourbaix`` kwargs."""
    limits = None
    domain_vertices: Mapping[Any, Any] | None = None
    domains: Mapping[Any, Any] | None = None

    if isinstance(pourbaix, Mapping):
        if "regions" in pourbaix and isinstance(pourbaix["regions"], Mapping):
            domain_vertices = pourbaix["regions"]
        elif "domain_vertices" in pourbaix and isinstance(pourbaix["domain_vertices"], Mapping):
            domain_vertices = pourbaix["domain_vertices"]
        elif "domains" in pourbaix and isinstance(pourbaix["domains"], Mapping):
            domains = pourbaix["domains"]
        else:
            fail(
                "from_pymatgen_pourbaix: dict input must contain 'regions', 'domain_vertices', or 'domains'.",
                fix_hint="Pass a pymatgen PourbaixDiagram or a dict with 'regions': {species: [(pH, E), ...]}.",
            )
        limits = pourbaix.get("limits")
    else:
        limits = getattr(pourbaix, "_limits", None) or getattr(pourbaix, "limits", None)
        domain_vertices = (
            getattr(pourbaix, "stable_domain_vertices", None)
            or getattr(pourbaix, "_stable_domain_vertices", None)
            or getattr(pourbaix, "domain_vertices", None)
        )
        domains = (
            getattr(pourbaix, "stable_domains", None)
            or getattr(pourbaix, "_stable_domains", None)
            or getattr(pourbaix, "domains", None)
        )
        if domain_vertices is None and domains is None:
            get_dom = getattr(pourbaix, "get_pourbaix_domains", None)
            entries = getattr(pourbaix, "stable_entries", None)
            if callable(get_dom) and entries is not None:
                res = get_dom(entries, limits=limits) if limits is not None else get_dom(entries)
                if isinstance(res, tuple) and len(res) == 2:
                    domains, domain_vertices = res

    if domain_vertices is None and domains is None:
        fail(
            f"from_pymatgen_pourbaix: {type(pourbaix).__name__} has no stable Pourbaix domains.",
            fix_hint="Pass a pymatgen PourbaixDiagram (with stable_entries / get_pourbaix_domains / _stable_domain_vertices).",
        )

    regions: dict[str, list[list[float]]] = {}
    if isinstance(domain_vertices, Mapping):
        for entry, verts in domain_vertices.items():
            pts = np.asarray(verts, dtype=float)
            poly = _order_polygon_ccw(pts)
            if poly is not None:
                name = _clean_pourbaix_name(entry)
                if name:
                    regions[name] = [[round(float(x), 5), round(float(y), 5)] for x, y in poly]
    elif isinstance(domains, Mapping):
        for entry, segs in domains.items():
            pts_list: list[np.ndarray] = []
            for seg in segs:
                arr = np.asarray(seg, dtype=float)
                if arr.ndim == 2 and arr.shape[1] == 2:
                    pts_list.append(arr)
                elif arr.ndim == 1 and arr.size == 2:
                    pts_list.append(arr[None, :])
            if pts_list:
                poly = _order_polygon_ccw(np.vstack(pts_list))
                if poly is not None:
                    name = _clean_pourbaix_name(entry)
                    if name:
                        regions[name] = [[round(float(x), 5), round(float(y), 5)] for x, y in poly]

    if not regions:
        fail(
            "from_pymatgen_pourbaix: no non-degenerate stability regions could be extracted.",
            fix_hint="Ensure each stable Pourbaix domain has at least three non-collinear (pH, E) vertices.",
        )

    all_pts = np.vstack([np.asarray(v, dtype=float) for v in regions.values()])
    if limits is not None and len(limits) == 2:
        ph_range = (float(limits[0][0]), float(limits[0][1]))
        e_range = (float(limits[1][0]), float(limits[1][1]))
    else:
        ph_range = (float(all_pts[:, 0].min()), float(all_pts[:, 0].max()))
        e_range = (float(all_pts[:, 1].min()), float(all_pts[:, 1].max()))

    out: dict[str, Any] = {
        "regions": regions,
        "ph_range": ph_range,
        "e_range": e_range,
    }
    conc_dict = pourbaix.get("conc_dict") if isinstance(pourbaix, Mapping) else getattr(pourbaix, "conc_dict", None)
    if isinstance(conc_dict, Mapping) and conc_dict:
        vals = [float(v) for v in conc_dict.values() if isinstance(v, (int, float, np.number)) and 0 < float(v) <= 1.0]
        if vals:
            out["activity"] = min(vals)
    temp_c = pourbaix.get("temperature_c") if isinstance(pourbaix, Mapping) else getattr(pourbaix, "temperature_c", None)
    if temp_c is not None:
        out["temperature_c"] = float(temp_c)
    return out


# --------------------------------------------------------------------------- #
# Periodic table / element mapping adapter
# --------------------------------------------------------------------------- #


def from_pymatviz_elements(data: Any) -> dict[str, float]:
    """Normalize element-symbol or atomic-number mappings / ``pymatviz.count_elements`` outputs
    into a clean ``{symbol: float}`` mapping for :func:`mintmatter.periodic_table`."""
    if data is None or isinstance(data, (str, bytes)):
        fail(
            f"from_pymatviz_elements: expected a mapping or Series of element values, got {type(data).__name__}.",
            fix_hint="Pass a dict ({'Fe': 170, 'O': 12}), atomic-number map ({26: 170}), or pandas Series from pymatviz.count_elements().",
        )

    items_fn = getattr(data, "items", None)
    if callable(items_fn):
        pairs = list(items_fn())
    elif isinstance(data, Sequence):
        pairs = []
        for idx, item in enumerate(data):
            if isinstance(item, Sequence) and not isinstance(item, (str, bytes)) and len(item) == 2:
                pairs.append((item[0], item[1]))
            else:
                fail(
                    f"from_pymatviz_elements: sequence item {idx} is not an (element, value) pair.",
                    fix_hint="Pass a {element: value} mapping, pandas Series, or list of (element, value) pairs.",
                )
    else:
        fail(
            f"from_pymatviz_elements: cannot read element values from {type(data).__name__}.",
            fix_hint="Pass a dict ({'Fe': 170}), atomic-number map ({26: 170}), or pymatviz count_elements Series.",
        )

    if not pairs:
        fail(
            "from_pymatviz_elements: input is empty.",
            fix_hint="Pass at least one element with a finite numeric value.",
        )

    out: dict[str, float] = {}
    for key, raw_val in pairs:
        sym = _norm_symbol(key)
        if sym is None:
            fail(
                f"from_pymatviz_elements: {key!r} is not a recognized element symbol or atomic number (1–118).",
                fix_hint="Use element symbols ('Fe', 'Li', 'O') or atomic numbers 1–118.",
            )
        if raw_val is None:
            continue
        if isinstance(raw_val, (bool, np.bool_)):
            fail(
                f"from_pymatviz_elements: value for {key!r} is a bool, not a number.",
                fix_hint="Pass numeric values (int or float) for each element.",
            )
        try:
            val = float(raw_val)
        except (TypeError, ValueError):
            fail(
                f"from_pymatviz_elements: value for {key!r} ({raw_val!r}) is not a number.",
                fix_hint="Pass numeric values (int or float) for each element.",
            )
        if math.isnan(val):
            continue
        if not math.isfinite(val):
            fail(
                f"from_pymatviz_elements: value for {key!r} is infinite.",
                fix_hint="Replace infinite values with finite numbers or NaN.",
            )
        out[sym] = val

    if not out:
        fail(
            "from_pymatviz_elements: no finite element values found.",
            fix_hint="Pass at least one element with a finite numeric value.",
        )
    return out


# --------------------------------------------------------------------------- #
# Chemical potential stability diagram adapter (domains or entries)
# --------------------------------------------------------------------------- #


def _clip_polygon_halfspace(
    poly: list[tuple[float, float]], a: float, b: float, c: float
) -> list[tuple[float, float]]:
    """Clip a 2-D polygon to the half-space ``a*x + b*y + c <= 0`` (Sutherland–Hodgman)."""
    if not poly:
        return []
    out: list[tuple[float, float]] = []
    n = len(poly)
    for i in range(n):
        p1 = poly[i]
        p2 = poly[(i + 1) % n]
        v1 = a * p1[0] + b * p1[1] + c
        v2 = a * p2[0] + b * p2[1] + c
        in1 = v1 <= 1e-10
        in2 = v2 <= 1e-10
        if in1 and in2:
            out.append(p2)
        elif in1 and not in2:
            t = v1 / (v1 - v2)
            out.append((p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])))
        elif not in1 and in2:
            t = v1 / (v1 - v2)
            out.append((p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])))
            out.append(p2)
    return out


def _chem_pot_domains_from_entries(
    entries_raw: Sequence[Any],
    el_a: str,
    el_b: str,
    limits: tuple[tuple[float, float], tuple[float, float]],
) -> dict[str, list[list[float]]]:
    """Compute 2-D chemical potential stability polygons via exact grand-potential half-space clipping."""
    parsed: list[dict[str, Any]] = []
    for i, entry in enumerate(entries_raw):
        if isinstance(entry, Mapping):
            comp_raw = entry.get("composition") or entry.get("formula") or entry.get("name")
            if comp_raw is None:
                fail(
                    f"from_pymatgen_chem_pot: entries[{i}] has no 'composition' or 'formula'.",
                    fix_hint="Give each entry dict a 'composition' and 'e_form_per_atom' or 'energy'.",
                )
            fracs, n_atoms, formula = _extract_composition(comp_raw)
            label = str(entry.get("name") or entry.get("formula") or formula).strip() or formula
            e_form = (
                entry.get("e_form_per_atom")
                if entry.get("e_form_per_atom") is not None
                else entry.get("formation_energy_per_atom")
                if entry.get("formation_energy_per_atom") is not None
                else entry.get("formation_energy")
            )
            e_per_atom = entry.get("energy_per_atom")
            if e_per_atom is None and entry.get("energy") is not None:
                e_per_atom = float(entry["energy"]) / max(n_atoms, 1e-12)
        else:
            comp_raw = getattr(entry, "composition", None)
            if comp_raw is None:
                fail(
                    f"from_pymatgen_chem_pot: entries[{i}] ({type(entry).__name__}) has no .composition.",
                    fix_hint="Pass pymatgen PDEntry objects or dicts with 'composition' and energy.",
                )
            fracs, n_atoms, formula = _extract_composition(comp_raw)
            label = str(getattr(entry, "name", None) or formula).strip() or formula
            e_form = getattr(entry, "e_form_per_atom", None)
            if e_form is None:
                e_form = getattr(entry, "formation_energy_per_atom", None)
            e_per_atom = getattr(entry, "energy_per_atom", None)
            if e_per_atom is None and getattr(entry, "energy", None) is not None:
                e_per_atom = float(entry.energy) / max(n_atoms, 1e-12)
        parsed.append(
            {
                "fracs": fracs,
                "label": label,
                "e_form": None if e_form is None else float(e_form),
                "e_per_atom": None if e_per_atom is None else float(e_per_atom),
            }
        )

    if any(p["e_form"] is None for p in parsed):
        el_refs: dict[str, float] = {}
        for p in parsed:
            if len(p["fracs"]) == 1 and p["e_per_atom"] is not None:
                only_el = next(iter(p["fracs"]))
                if only_el not in el_refs or p["e_per_atom"] < el_refs[only_el]:
                    el_refs[only_el] = p["e_per_atom"]
        for p in parsed:
            if p["e_form"] is None:
                if p["e_per_atom"] is not None and all(el in el_refs for el in p["fracs"]):
                    p["e_form"] = p["e_per_atom"] - sum(f * el_refs[el] for el, f in p["fracs"].items())
                else:
                    fail(
                        "from_pymatgen_chem_pot: cannot compute formation energies from raw entries.",
                        fix_hint="Provide 'e_form_per_atom' on each entry or include pure elemental reference entries.",
                    )

    (x_lo, x_hi), (y_lo, y_hi) = limits
    box = [(x_lo, y_lo), (x_hi, y_lo), (x_hi, y_hi), (x_lo, y_hi)]
    domains: dict[str, list[list[float]]] = {}
    for i, p in enumerate(parsed):
        poly = list(box)
        fa_p = float(p["fracs"].get(el_a, 0.0))
        fb_p = float(p["fracs"].get(el_b, 0.0))
        e_p = float(p["e_form"])
        dominated = False
        for j, q in enumerate(parsed):
            if i == j:
                continue
            fa_q = float(q["fracs"].get(el_a, 0.0))
            fb_q = float(q["fracs"].get(el_b, 0.0))
            e_q = float(q["e_form"])
            a = fa_q - fa_p
            b = fb_q - fb_p
            c = e_p - e_q
            if abs(a) < 1e-12 and abs(b) < 1e-12:
                if c > 1e-9:
                    dominated = True
                    break
                continue
            poly = _clip_polygon_halfspace(poly, a, b, c)
            if len(poly) < 3:
                dominated = True
                break
        if dominated or len(poly) < 3:
            continue
        ordered = _order_polygon_ccw(np.asarray(poly, dtype=float))
        if ordered is not None:
            domains[p["label"]] = [[round(float(x), 5), round(float(y), 5)] for x, y in ordered]
    return domains


def from_pymatgen_chem_pot(obj: Any) -> dict[str, Any]:
    """``pymatgen`` ``ChempotDiagram`` or ``ChemPotDiagramWidget`` (``.domains`` or ``.entries``)
    -> ``mm.chem_pot`` kwargs."""
    is_map = isinstance(obj, Mapping)
    raw_domains = obj.get("domains") if is_map else getattr(obj, "domains", None)
    raw_entries = (
        (obj.get("entries") if obj.get("entries") is not None else obj.get("pd_entries"))
        if is_map
        else (getattr(obj, "entries", None) if getattr(obj, "entries", None) is not None else getattr(obj, "pd_entries", None))
    )
    raw_elements = obj.get("elements") if is_map else getattr(obj, "elements", None)
    raw_axes = obj.get("axes") if is_map else getattr(obj, "axes", None)
    raw_limits = obj.get("limits") if is_map else getattr(obj, "limits", None)
    raw_xlabel = obj.get("xlabel") if is_map else getattr(obj, "xlabel", None)
    raw_ylabel = obj.get("ylabel") if is_map else getattr(obj, "ylabel", None)
    raw_highlight = obj.get("highlight") if is_map else getattr(obj, "highlight", None)
    raw_unit = obj.get("unit") if is_map else getattr(obj, "unit", None)

    if raw_domains is None and raw_entries is None:
        fail(
            f"from_pymatgen_chem_pot: {type(obj).__name__} has neither .domains nor .entries.",
            fix_hint="Pass a ChemPotDiagramWidget / ChempotDiagram with .domains or .entries + .elements.",
        )

    axis_els: list[str] = []
    for src in (raw_axes, raw_elements):
        if isinstance(src, Sequence) and not isinstance(src, (str, bytes)):
            cand = [sym for el in src if (sym := _norm_symbol(el)) is not None]
            if len(cand) >= 2:
                axis_els = cand[:2]
                break

    xlabel = str(raw_xlabel) if isinstance(raw_xlabel, str) and raw_xlabel.strip() else (axis_els[0] if len(axis_els) >= 1 else None)
    ylabel = str(raw_ylabel) if isinstance(raw_ylabel, str) and raw_ylabel.strip() else (axis_els[1] if len(axis_els) >= 2 else None)

    limits: tuple[tuple[float, float], tuple[float, float]] | None = None
    if isinstance(raw_limits, Mapping) and xlabel and ylabel:
        lx = raw_limits.get(xlabel)
        ly = raw_limits.get(ylabel)
        if lx is not None and ly is not None:
            limits = ((float(lx[0]), float(lx[1])), (float(ly[0]), float(ly[1])))
    elif isinstance(raw_limits, Sequence) and not isinstance(raw_limits, (str, bytes)) and len(raw_limits) == 2:
        limits = ((float(raw_limits[0][0]), float(raw_limits[0][1])), (float(raw_limits[1][0]), float(raw_limits[1][1])))

    domains: dict[str, list[list[float]]] = {}
    if isinstance(raw_domains, Mapping) and raw_domains:
        for phase, verts in raw_domains.items():
            pts = np.asarray(verts, dtype=float)
            if pts.ndim == 2 and pts.shape[1] >= 2:
                pts2 = pts[:, :2]
                poly = _order_polygon_ccw(pts2)
                if poly is not None:
                    name = str(getattr(phase, "reduced_formula", None) or getattr(phase, "name", None) or phase).strip()
                    if name:
                        domains[name] = [[round(float(x), 5), round(float(y), 5)] for x, y in poly]
    elif isinstance(raw_entries, Sequence) and not isinstance(raw_entries, (str, bytes)) and raw_entries:
        if not xlabel or not ylabel:
            # Infer two axis elements deterministically from the entries.
            seen_els: set[str] = set()
            for ent in raw_entries:
                comp = ent.get("composition") if isinstance(ent, Mapping) else getattr(ent, "composition", None)
                if comp is not None:
                    fracs, _, _ = _extract_composition(comp)
                    seen_els.update(fracs.keys())
            sorted_els = sorted(seen_els)
            if len(sorted_els) < 2:
                fail(
                    "from_pymatgen_chem_pot: entries must span at least two elements.",
                    fix_hint="Pass entries with >= 2 elements and specify elements=(el_a, el_b).",
                )
            xlabel = xlabel or sorted_els[0]
            ylabel = ylabel or sorted_els[1]
        el_a = _norm_symbol(xlabel) or xlabel
        el_b = _norm_symbol(ylabel) or ylabel
        box_limits = limits or ((-5.0, 0.0), (-5.0, 0.0))
        domains = _chem_pot_domains_from_entries(raw_entries, el_a, el_b, box_limits)
        limits = box_limits

    if not domains:
        fail(
            "from_pymatgen_chem_pot: no valid 2-D stability domains could be extracted.",
            fix_hint="Ensure .domains maps phase names to >= 3 (mu_a, mu_b) vertices, or pass valid entries with formation energies.",
        )

    out: dict[str, Any] = {"domains": domains}
    if xlabel:
        out["xlabel"] = xlabel
    if ylabel:
        out["ylabel"] = ylabel
    if limits is not None:
        out["limits"] = limits
    if isinstance(raw_highlight, str) and raw_highlight in domains:
        out["highlight"] = raw_highlight
    if isinstance(raw_unit, str) and raw_unit.strip():
        out["unit"] = raw_unit.strip()
    return out


# --------------------------------------------------------------------------- #
# Spacegroup collection adapter (spacegroup numbers, counts, or structures)
# --------------------------------------------------------------------------- #


def _extract_structure_spg(item: Any) -> int | None:
    """Extract an International Tables spacegroup number (1..230) from a Structure/dict."""
    if isinstance(item, Structure):
        return int(item.spacegroup.number) if (item.spacegroup and item.spacegroup.number) else None
    if isinstance(item, Mapping):
        for key in ("spacegroup_number", "spg_number", "spg", "space_group_number"):
            val = item.get(key)
            if isinstance(val, (int, np.integer)) and not isinstance(val, (bool, np.bool_)):
                return int(val)
        sg = item.get("spacegroup") or item.get("space_group")
        if isinstance(sg, Mapping) and sg.get("number") is not None:
            return int(sg["number"])
        if isinstance(sg, (int, np.integer)) and not isinstance(sg, (bool, np.bool_)):
            return int(sg)
        return None
    get_sg = getattr(item, "get_space_group_info", None)
    if callable(get_sg):
        try:
            _sym, num = get_sg()
            return int(num)
        except (ImportError, ValueError, TypeError, RuntimeError, AttributeError):
            pass
    sg_attr = getattr(item, "spacegroup", None)
    if sg_attr is not None:
        num = getattr(sg_attr, "number", None)
        if num is not None:
            return int(num)
        if isinstance(sg_attr, (int, np.integer)) and not isinstance(sg_attr, (bool, np.bool_)):
            return int(sg_attr)
    for attr in ("spacegroup_number", "spg_number", "spg"):
        val = getattr(item, attr, None)
        if isinstance(val, (int, np.integer)) and not isinstance(val, (bool, np.bool_)):
            return int(val)
    return None


def from_pymatviz_spacegroups(data: Any) -> list[int] | dict[int, float]:
    """Normalize spacegroup numbers, ``{spg: count}`` mappings, or structure sequences for
    :func:`mintmatter.spacegroup_bar`."""
    if data is None or isinstance(data, (str, bytes)):
        fail(
            f"from_pymatviz_spacegroups: expected spacegroup numbers, counts, or structures, got {type(data).__name__}.",
            fix_hint="Pass a list of spacegroup numbers (1–230), a {spg: count} mapping, or a list of structures.",
        )

    items_fn = getattr(data, "items", None)
    if callable(items_fn):
        counts: dict[int, float] = {}
        for k, v in items_fn():
            if isinstance(k, (bool, np.bool_)):
                fail("from_pymatviz_spacegroups: spacegroup key cannot be bool.", fix_hint="Use integer keys 1–230.")
            try:
                spg = int(str(k).strip())
            except (TypeError, ValueError):
                fail(
                    f"from_pymatviz_spacegroups: key {k!r} is not a spacegroup number.",
                    fix_hint="Use International Tables spacegroup numbers 1–230.",
                )
            if not 1 <= spg <= 230:
                fail(
                    f"from_pymatviz_spacegroups: spacegroup {spg} is outside 1–230.",
                    fix_hint="Use International Tables spacegroup numbers 1–230.",
                )
            if isinstance(v, (bool, np.bool_)):
                fail(f"from_pymatviz_spacegroups: count for {spg} is bool.", fix_hint="Pass non-negative counts.")
            try:
                cnt = float(v)
            except (TypeError, ValueError):
                fail(f"from_pymatviz_spacegroups: count {v!r} is not numeric.", fix_hint="Pass numeric counts >= 0.")
            if not math.isfinite(cnt) or cnt < 0:
                fail(f"from_pymatviz_spacegroups: count for {spg} must be finite and >= 0.", fix_hint="Pass counts >= 0.")
            if cnt > 0:
                counts[spg] = counts.get(spg, 0.0) + cnt
        if not counts:
            fail("from_pymatviz_spacegroups: mapping has no positive counts.", fix_hint="Include at least one spacegroup with count > 0.")
        return counts

    if not isinstance(data, Sequence):
        fail(
            f"from_pymatviz_spacegroups: unsupported input type {type(data).__name__}.",
            fix_hint="Pass a sequence of spacegroup numbers (1–230), structures, or a {spg: count} dict.",
        )
    if not data:
        fail("from_pymatviz_spacegroups: input sequence is empty.", fix_hint="Pass at least one spacegroup number or structure.")

    out_nums: list[int] = []
    for idx, item in enumerate(data):
        if isinstance(item, (bool, np.bool_)):
            fail(f"from_pymatviz_spacegroups: item {idx} is bool.", fix_hint="Pass integer spacegroup numbers 1–230 or structures.")
        if isinstance(item, (int, np.integer)):
            spg = int(item)
        elif isinstance(item, str) and item.strip().isdigit():
            spg = int(item.strip())
        else:
            extracted = _extract_structure_spg(item)
            if extracted is None:
                fail(
                    f"from_pymatviz_spacegroups: item {idx} ({type(item).__name__}) has no spacegroup number.",
                    fix_hint="Pass spacegroup integers 1–230 or structures with spacegroup metadata / get_space_group_info().",
                )
            spg = extracted
        if not 1 <= spg <= 230:
            fail(
                f"from_pymatviz_spacegroups: spacegroup {spg} at index {idx} is outside 1–230.",
                fix_hint="Use International Tables spacegroup numbers 1–230.",
            )
        out_nums.append(spg)
    return out_nums


# --------------------------------------------------------------------------- #
# Pure-NumPy MD Trajectory -> RDF & MSD adapters
# --------------------------------------------------------------------------- #


def _coerce_frame(frame: Any, index: int) -> Structure:
    """Convert one trajectory frame into a :class:`Structure`."""
    if isinstance(frame, Mapping) and "structure" in frame and frame["structure"] is not None:
        frame = frame["structure"]
    if isinstance(frame, Structure):
        return frame
    if hasattr(frame, "get_chemical_symbols") and hasattr(frame, "get_positions"):
        return from_ase(frame)
    if (isinstance(frame, Mapping) and "sites" in frame) or getattr(frame, "sites", None) is not None:
        return from_pymatgen(frame)
    fail(
        f"Trajectory frame {index} ({type(frame).__name__}) cannot be read as a Structure.",
        fix_hint="Provide frames as mintmatter Structure, pymatgen Structure, ASE Atoms, or MatterViz structure dicts.",
    )


def _extract_trajectory_frames(traj: Any) -> list[Structure]:
    """Extract a list of :class:`Structure` frames from a ``TrajectoryWidget`` or frame sequence."""
    if traj is None or isinstance(traj, (str, bytes)):
        fail(
            f"Expected a TrajectoryWidget or sequence of structure frames, got {type(traj).__name__}.",
            fix_hint="Pass a TrajectoryWidget (with .trajectory/.frames) or a list of Structures.",
        )
    raw: Any = traj
    if not isinstance(traj, Sequence):
        if isinstance(traj, Mapping):
            raw = traj.get("frames") or traj.get("structures") or traj.get("trajectory")
        else:
            raw = getattr(traj, "trajectory", None)
            if raw is None:
                raw = getattr(traj, "frames", None)
            if raw is None:
                raw = getattr(traj, "structures", None)
        if isinstance(raw, Mapping):
            raw = raw.get("frames") or raw.get("structures")
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or not raw:
        fail(
            "Trajectory contains no frames.",
            fix_hint="Pass a TrajectoryWidget or non-empty sequence of Structure frames.",
        )
    return [_coerce_frame(frame, idx) for idx, frame in enumerate(raw)]


def _parse_rdf_pair(pair: Any) -> tuple[str, str] | None:
    if pair is None:
        return None
    if isinstance(pair, str):
        parts = [p.strip() for p in re.split(r"[-–—,:\s]+", pair.strip()) if p.strip()]
        if len(parts) != 2:
            fail(
                f"from_pymatviz_trajectory_rdf: pair={pair!r} must name two species.",
                fix_hint="Pass pair=('Li', 'O') or pair='Li-O', or leave pair=None for total g(r).",
            )
        a, b = _norm_symbol(parts[0]), _norm_symbol(parts[1])
    elif isinstance(pair, Sequence) and not isinstance(pair, (bytes,)) and len(pair) == 2:
        a, b = _norm_symbol(pair[0]), _norm_symbol(pair[1])
    else:
        fail(
            f"from_pymatviz_trajectory_rdf: pair={pair!r} must be a 2-tuple of element symbols.",
            fix_hint="Pass pair=('Li', 'O') or leave pair=None for total g(r).",
        )
    if a is None or b is None:
        fail(
            f"from_pymatviz_trajectory_rdf: unrecognized element symbol in pair={pair!r}.",
            fix_hint="Use valid element symbols such as pair=('Li', 'O').",
        )
    return a, b


def from_pymatviz_trajectory_rdf(
    traj: Any,
    *,
    r_max: float = 6.0,
    n_bins: int = 120,
    pair: tuple[str, str] | str | None = None,
) -> dict[str, Any]:
    """Compute minimum-image periodic radial distribution function ``g(r)`` averaged across MD
    trajectory frames -> ready kwargs for :func:`mintmatter.rdf`."""
    if isinstance(r_max, (bool, np.bool_)) or not isinstance(r_max, (int, float, np.number)) or float(r_max) <= 0:
        fail(f"from_pymatviz_trajectory_rdf: r_max={r_max!r} must be positive.", fix_hint="Pass r_max > 0 in Å (e.g. 6.0).")
    if isinstance(n_bins, (bool, np.bool_)) or not isinstance(n_bins, (int, np.integer)) or int(n_bins) < 5:
        fail(f"from_pymatviz_trajectory_rdf: n_bins={n_bins!r} must be an integer >= 5.", fix_hint="Pass n_bins >= 5 (e.g. 120).")
    r_cut = float(r_max)
    nb = int(n_bins)
    parsed_pair = _parse_rdf_pair(pair)
    frames = _extract_trajectory_frames(traj)

    edges = np.linspace(0.0, r_cut, nb + 1)
    r_centers = 0.5 * (edges[:-1] + edges[1:])
    shell_vol = (4.0 / 3.0) * math.pi * (edges[1:] ** 3 - edges[:-1] ** 3)

    g_frames: list[np.ndarray] = []
    rhos: list[float] = []
    for f_idx, st in enumerate(frames):
        syms = st.symbols
        if parsed_pair is None:
            idx_a = np.arange(len(syms), dtype=int)
            idx_b = idx_a
            same_set = True
        else:
            sp_a, sp_b = parsed_pair
            idx_a = np.array([i for i, s in enumerate(syms) if s == sp_a], dtype=int)
            idx_b = np.array([i for i, s in enumerate(syms) if s == sp_b], dtype=int)
            if idx_a.size == 0 or idx_b.size == 0:
                avail = ", ".join(sorted(set(syms)))
                fail(
                    f"from_pymatviz_trajectory_rdf: frame {f_idx} does not contain pair {sp_a}–{sp_b} (has: {avail}).",
                    fix_hint=f"Choose a pair from the structure's elements ({avail}), or pass pair=None.",
                )
            same_set = sp_a == sp_b

        if st.cell is not None and st.frac is not None:
            cell = np.asarray(st.cell, dtype=float)
            vol = abs(float(np.linalg.det(cell)))
            rho_b = float(idx_b.size) / vol
            rhos.append(rho_b)

            # Perpendicular box heights determine how many periodic images are needed up to r_cut.
            recip = np.linalg.inv(cell).T
            heights = 1.0 / np.linalg.norm(recip, axis=1)
            n_img = [min(2, max(0, math.ceil(r_cut / max(float(h), 1e-6) - 0.5))) for h in heights]

            fa = np.asarray(st.frac[idx_a], dtype=float)
            fb = np.asarray(st.frac[idx_b], dtype=float)
            df0 = fb[None, :, :] - fa[:, None, :]
            df0 -= np.round(df0)

            counts = np.zeros(nb, dtype=float)
            for s0 in range(-n_img[0], n_img[0] + 1):
                for s1 in range(-n_img[1], n_img[1] + 1):
                    for s2 in range(-n_img[2], n_img[2] + 1):
                        shift = np.array([s0, s1, s2], dtype=float)
                        dc = (df0 + shift) @ cell
                        dists = np.linalg.norm(dc, axis=-1)
                        if same_set and s0 == 0 and s1 == 0 and s2 == 0:
                            mask = dists > 1e-9
                            vals = dists[mask]
                        else:
                            vals = dists.ravel()
                        vals = vals[(vals > 0.0) & (vals < r_cut)]
                        if vals.size:
                            h, _ = np.histogram(vals, bins=edges)
                            counts += h
            norm = max(float(idx_a.size) * rho_b, 1e-12) * shell_vol
            g_frames.append(counts / norm)
        else:
            ca = np.asarray(st.cart[idx_a], dtype=float)
            cb = np.asarray(st.cart[idx_b], dtype=float)
            dc = cb[None, :, :] - ca[:, None, :]
            dists = np.linalg.norm(dc, axis=-1)
            vals = dists[dists > 1e-9] if same_set else dists.ravel()
            vals = vals[(vals > 0.0) & (vals < r_cut)]
            h, _ = np.histogram(vals, bins=edges)
            vol_est = (4.0 / 3.0) * math.pi * (r_cut**3)
            rho_est = max(float(idx_b.size) / vol_est, 1e-12)
            g_frames.append(h.astype(float) / (max(float(idx_a.size) * rho_est, 1e-12) * shell_vol))

    g_avg = np.mean(np.vstack(g_frames), axis=0)
    out: dict[str, Any] = {
        "r": np.round(r_centers, 5).tolist(),
        "g": np.round(g_avg, 5).tolist(),
        "r_unit": "Å",
    }
    if parsed_pair is not None:
        out["pair"] = f"{parsed_pair[0]}–{parsed_pair[1]}"
    if rhos:
        out["number_density"] = round(float(np.mean(rhos)), 6)
    return out


def from_pymatviz_trajectory_msd(
    traj: Any,
    *,
    dt_ps: float = 0.01,
    species: str | None = None,
    unwrap: bool = True,
) -> dict[str, Any]:
    """Compute unwrapped periodic mean-squared displacement ``MSD(t)`` (Å² vs ps) across MD
    trajectory frames -> ready kwargs for :func:`mintmatter.msd`."""
    if isinstance(dt_ps, (bool, np.bool_)) or not isinstance(dt_ps, (int, float, np.number)) or float(dt_ps) <= 0:
        fail(f"from_pymatviz_trajectory_msd: dt_ps={dt_ps!r} must be positive.", fix_hint="Pass dt_ps > 0 (ps per frame).")
    dt = float(dt_ps)
    frames = _extract_trajectory_frames(traj)
    n_frames = len(frames)
    if n_frames < 4:
        fail(
            f"from_pymatviz_trajectory_msd: trajectory has {n_frames} frame(s); at least 4 are needed for MSD.",
            fix_hint="Pass a trajectory with >= 4 frames so a diffusive MSD window can be fitted.",
        )

    sp_sym: str | None = None
    if species is not None:
        sp_sym = _norm_symbol(species)
        if sp_sym is None:
            fail(
                f"from_pymatviz_trajectory_msd: {species!r} is not a valid element symbol.",
                fix_hint="Pass an element symbol such as species='Li', or None for all atoms.",
            )

    ref_syms = frames[0].symbols
    for idx, st in enumerate(frames[1:], start=1):
        if len(st.symbols) != len(ref_syms):
            fail(
                f"from_pymatviz_trajectory_msd: frame {idx} has {len(st.symbols)} atoms, frame 0 has {len(ref_syms)}.",
                fix_hint="All trajectory frames must contain the same number of atoms in matching order.",
                rule="matter_length_mismatch",
            )

    if sp_sym is None:
        sel = np.arange(len(ref_syms), dtype=int)
    else:
        sel = np.array([i for i, s in enumerate(ref_syms) if s == sp_sym], dtype=int)
        if sel.size == 0:
            avail = ", ".join(sorted(set(ref_syms)))
            fail(
                f"from_pymatviz_trajectory_msd: species {sp_sym!r} not found in trajectory (has: {avail}).",
                fix_hint=f"Choose one of {avail}, or pass species=None for all atoms.",
            )

    n_atoms = sel.size
    unwrapped = np.zeros((n_frames, n_atoms, 3), dtype=float)
    unwrapped[0] = np.asarray(frames[0].cart[sel], dtype=float)
    for t in range(1, n_frames):
        prev_st, cur_st = frames[t - 1], frames[t]
        if unwrap and prev_st.cell is not None and cur_st.cell is not None and prev_st.frac is not None and cur_st.frac is not None:
            df = np.asarray(cur_st.frac[sel], dtype=float) - np.asarray(prev_st.frac[sel], dtype=float)
            df -= np.round(df)
            dr = df @ np.asarray(cur_st.cell, dtype=float)
        else:
            dr = np.asarray(cur_st.cart[sel], dtype=float) - np.asarray(prev_st.cart[sel], dtype=float)
        unwrapped[t] = unwrapped[t - 1] + dr

    # Time-origin-averaged MSD(lag) for lag = 0..n_frames-1 (exact and low-variance).
    msd_vals = np.zeros(n_frames, dtype=float)
    for lag in range(1, n_frames):
        disp = unwrapped[lag:] - unwrapped[:-lag]
        msd_vals[lag] = float(np.mean(np.sum(disp * disp, axis=-1)))

    times = np.arange(n_frames, dtype=float) * dt
    out: dict[str, Any] = {
        "time": np.round(times, 6).tolist(),
        "msd": np.round(msd_vals, 6).tolist(),
        "time_unit": "ps",
        "msd_unit": "Å^2",
    }
    if sp_sym is not None:
        out["species"] = sp_sym
    return out

