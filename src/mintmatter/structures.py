"""Structure panels: ``matter.molecule`` (2D skeletal), ``matter.crystal`` and
``matter.molecule3d`` (pseudo-3D, rendered by :mod:`mintmatter._render3d`).

* ``molecule`` draws a skeletal formula in ACS 1996 proportions: mitred acyclic and
  ring-bevelled double bonds, label-trimmed bonds, wedge and hash stereobonds, highlight
  regions and an optional partial-charge field. Facts: formula, molar mass, rings and
  the stereocentres drawn with wedges.
* ``crystal`` and ``molecule3d`` take coordinates (or a ``Structure`` or structure file)
  and derive what is not given: unit-cell completion, coordination polyhedra, bonds, the
  view, a formula box and a species key. Facts: formula, cell, and per kind of
  polyhedron its coordination number, shape and mean centre-ligand distance.

All sizes come from :class:`~mintmatter._core.MatterCtx`; the 3D raster is rendered at
the target's combination-art resolution and cached across mintfig's layout passes.
"""

from __future__ import annotations

import colorsys
import hashlib
import itertools
import math
import re
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import to_hex, to_rgb
from matplotlib.patches import Circle, FancyArrowPatch, Polygon
from matplotlib.transforms import Affine2D, Transform
from mintfig._explain.core import PT_TO_MM
from mintfig.themes import Theme

from ._core import (
    QUANTITY_LABELS,
    Fact,
    MatterCtx,
    as_1d,
    as_2d,
    as_float,
    fail,
    load_dataset,
    matter_kind,
    matter_panel,
    one_of,
    same_length,
)
from ._geometry import (
    View,
    _angles_toward,
    _formula,
    best_view,
    complete_boundary,
    find_polyhedra,
    guess_bonds,
    nearest_zone_axis,
    reduced_formula,
    supercell,
    zone_axis_view,
)
from ._render3d import (
    ALL_RENDER_STYLES,
    LUMINOUS_STYLES,
    RenderStyle,
    _starlight_rgb,
    display_radii,
    element_color_radius,
    projected_extent,
    render_structure_3d,
    rotation_matrix,
)
from ._style import is_dark_theme
from ._text import chem, space_group
from .io._elements import ANIONS
from .io._elements import Z as ELEMENT_Z
from .io._elements import chi as _chi
from .io._elements import element as _element_symbol
from .io.datasets import Structure

__all__ = ["crystal", "from_ase", "from_pymatgen", "molecule", "molecule3d", "validate_molecule_2d"]

HETERO_COLORS_LIGHT: dict[str, str] = {
    "O": "#B83227",
    "N": "#1E4E8C",
    "S": "#B07D12",
    "P": "#C2591A",
    "F": "#157A5E",
    "Cl": "#157A5E",
    "Br": "#8C322A",
    "I": "#6D3E8A",
    "Ni": "#0F766E",
    "Fe": "#B84A27",
    "Co": "#1B6B7C",
    "Mn": "#7C3F8C",
    "Ru": "#176B6F",
    "Pd": "#245C7A",
    "Pt": "#4A5568",
    "Li": "#B57918",
    "B": "#C25940",
}

HETERO_COLORS_DARK: dict[str, str] = {
    "O": "#F2746B",
    "N": "#72A8F2",
    "S": "#F0C85A",
    "P": "#F29C58",
    "F": "#52D6AE",
    "Cl": "#52D6AE",
    "Br": "#E07A6E",
    "I": "#C19AE0",
    "Ni": "#4FE3B8",
    "Fe": "#F08C62",
    "Co": "#56C6DC",
    "Mn": "#C892E0",
    "Ru": "#4FD1C5",
    "Pd": "#6BB8E0",
    "Pt": "#CBD5E1",
    "Li": "#F0C85A",
    "B": "#F0947C",
}


def _group_ink(label: str, theme: Theme, color_mode: str = "editorial") -> str:
    """Resolve muted editorial ink for a 2D chemical atom/group label."""
    if color_mode == "mono":
        return theme.ink
    palette = HETERO_COLORS_DARK if is_dark_theme(theme) else HETERO_COLORS_LIGHT
    clean = label.strip().lstrip("*")
    if clean in palette:
        return palette[clean]
    if clean in ("Me", "Et", "Pr", "i-Pr", "t-Bu", "Ph", "Ac", "CH₃", "CH₂", "H₃C", "C"):
        return theme.ink
    for sym in sorted(palette, key=len, reverse=True):
        if clean.startswith(sym) or clean.endswith(sym):
            return palette[sym]
    return theme.ink


def _find_small_rings(n_atoms: int, bonds: Sequence[tuple[int, int, Any]], max_len: int = 7) -> list[list[int]]:
    """Find chordless small cycles (3..max_len) in a 2D molecular graph (pure Python)."""
    adj: dict[int, list[int]] = defaultdict(list)
    for i, j, order in bonds:
        if order in ("dash", "coord", "hbond"):
            continue
        adj[i].append(j)
        adj[j].append(i)

    seen: set[frozenset[int]] = set()
    rings: list[list[int]] = []

    def dfs(start: int, cur: int, path: list[int]) -> None:
        if len(path) > max_len:
            return
        for nb in adj[cur]:
            if nb == start and len(path) >= 3:
                key = frozenset(path)
                if key not in seen:
                    seen.add(key)
                    rings.append(list(path))
            elif nb > start and nb not in path and len(path) < max_len:
                dfs(start, nb, path + [nb])

    for u in range(n_atoms):
        dfs(u, u, [u])

    rings.sort(key=len)
    basis: list[list[int]] = []
    covered_edges: set[tuple[int, int]] = set()
    for r in rings:
        r_edges = {(min(r[k], r[(k + 1) % len(r)]), max(r[k], r[(k + 1) % len(r)])) for k in range(len(r))}
        if not r_edges.issubset(covered_edges):
            basis.append(r)
            covered_edges |= r_edges
    return basis


def _segments_properly_intersect(
    a1: tuple[float, float],
    a2: tuple[float, float],
    b1: tuple[float, float],
    b2: tuple[float, float],
    eps: float = 1e-6,
) -> bool:
    """Return True if open line segments ``(a1, a2)`` and ``(b1, b2)`` cross strictly inside."""
    def orient(p: tuple[float, float], q: tuple[float, float], r: tuple[float, float]) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    o1 = orient(a1, a2, b1)
    o2 = orient(a1, a2, b2)
    o3 = orient(b1, b2, a1)
    o4 = orient(b1, b2, a2)
    return (o1 * o2 < -eps) and (o3 * o4 < -eps)


def validate_molecule_2d(
    atoms: Sequence[tuple[float, float, str]],
    bonds: Sequence[tuple[int, int, Any]],
) -> dict[str, Any]:
    """Audit 2D molecular geometry: bond lengths, vertex angles, crossings, and overlaps."""
    pts = [(float(x), float(y), str(s)) for x, y, s in atoms]
    cov_bonds = [(int(i), int(j), o) for i, j, o in bonds if o not in ("dash", "coord", "hbond")]
    all_bonds = [(int(i), int(j), o) for i, j, o in bonds]

    cov_lens = [float(np.hypot(pts[j][0] - pts[i][0], pts[j][1] - pts[i][1])) for i, j, _ in cov_bonds]
    adj: dict[int, list[int]] = defaultdict(list)
    for i, j, _ in cov_bonds:
        adj[i].append(j)
        adj[j].append(i)

    vertex_angles: list[tuple[int, float]] = []
    for u, nbs in adj.items():
        if len(nbs) < 2:
            continue
        vecs = []
        for v in nbs:
            dx, dy = pts[v][0] - pts[u][0], pts[v][1] - pts[u][1]
            ang = math.atan2(dy, dx)
            vecs.append(ang)
        vecs.sort()
        for k in range(len(vecs)):
            diff = vecs[(k + 1) % len(vecs)] - vecs[k]
            if diff <= 0:
                diff += 2.0 * math.pi
            vertex_angles.append((u, math.degrees(diff)))

    crossings: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for idx_a in range(len(all_bonds)):
        i1, j1, _ = all_bonds[idx_a]
        for idx_b in range(idx_a + 1, len(all_bonds)):
            i2, j2, _ = all_bonds[idx_b]
            if len({i1, j1, i2, j2}) < 4:
                continue
            if _segments_properly_intersect(pts[i1][:2], pts[j1][:2], pts[i2][:2], pts[j2][:2]):
                crossings.append(((i1, j1), (i2, j2)))

    bonded_pairs = {(min(i, j), max(i, j)) for i, j, _ in all_bonds}
    min_nonbonded = float("inf")
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            if (i, j) in bonded_pairs:
                continue
            d = float(np.hypot(pts[j][0] - pts[i][0], pts[j][1] - pts[i][1]))
            min_nonbonded = min(min_nonbonded, d)

    return {
        "covalent_lengths": cov_lens,
        "mean_bond_length": float(np.mean(cov_lens)) if cov_lens else 0.0,
        "length_cv": float(np.std(cov_lens) / max(float(np.mean(cov_lens)), 1e-9)) if cov_lens else 0.0,
        "vertex_angles_deg": vertex_angles,
        "crossings": crossings,
        "min_nonbonded_dist": min_nonbonded,
    }


def _miter_extension(
    u_vec: tuple[float, float],
    n_vec: tuple[float, float],
    side_sign: float,
    off: float,
    adj_rays: Sequence[tuple[float, float]],
) -> float:
    """Compute exact geometric miter offset ``t`` so a shifted double bond lands dead-on an adjacent bond."""
    best_t = 0.0
    best_score = -1.0
    sx, sy = side_sign * n_vec[0], side_sign * n_vec[1]
    for ax_u, ay_u in adj_rays:
        dot_n = sx * ax_u + sy * ay_u
        if dot_n <= 0.15:
            continue
        dot_u = u_vec[0] * ax_u + u_vec[1] * ay_u
        # Prefer the adjacent bond closest to this side of the double bond
        if dot_n > best_score:
            best_score = dot_n
            t = off * (dot_u / dot_n)
            best_t = float(np.clip(t, -off * 1.4, off * 1.4))
    return best_t


# --------------------------------------------------------------------------- #
# 2D skeletal molecule
# --------------------------------------------------------------------------- #
_BOND_ORDERS = {1: 1.0, 2: 2.0, 3: 3.0, 1.5: 1.5, "wedge": 1.0, "hash": 1.0, "dash_wedge": 1.0, "wavy": 1.0,
                "dash": 0.0, "coord": 0.0, "hbond": 0.0}  # fmt: skip
_WEDGES = frozenset({"wedge", "hash", "dash_wedge"})
#: Default highlight-region tints (light theme, dark theme, colour word for the measure line).
_REGION_COLOURS = (("#2C6E8A", "#58C4F0", "blue"), ("#C2591A", "#F29C58", "orange"),
                   ("#1A936F", "#38E0AC", "green"), ("#7C3AED", "#C19AE0", "violet"))  # fmt: skip


def _region_colour(k: int, dark: bool) -> str:
    light, dark_c, _ = _REGION_COLOURS[k % len(_REGION_COLOURS)]
    return dark_c if dark else light
_METAL_LABELS = frozenset({"Ni", "Fe", "Co", "Mn", "Pd", "Pt", "Ru", "Cl", "Br", "Si", "Li", "Cu", "Zn", "Ir", "Rh", "Au", "Ag"})
#: Group abbreviations in atom labels (Ac is acetyl and Pr propyl here, not the elements).
_ABBREVIATIONS: dict[str, dict[str, int]] = {
    "Me": {"C": 1, "H": 3}, "Et": {"C": 2, "H": 5}, "i-Pr": {"C": 3, "H": 7}, "iPr": {"C": 3, "H": 7},
    "n-Pr": {"C": 3, "H": 7}, "Pr": {"C": 3, "H": 7}, "t-Bu": {"C": 4, "H": 9}, "tBu": {"C": 4, "H": 9},
    "n-Bu": {"C": 4, "H": 9}, "Bu": {"C": 4, "H": 9}, "Ph": {"C": 6, "H": 5}, "Bn": {"C": 7, "H": 7},
    "Ac": {"C": 2, "H": 3, "O": 1}, "Ts": {"C": 7, "H": 7, "S": 1, "O": 2}, "Boc": {"C": 5, "H": 9, "O": 2},
}  # fmt: skip
_SUBSCRIPT_DIGITS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
_LABEL_TOKEN = re.compile("|".join(sorted(map(re.escape, _ABBREVIATIONS), key=len, reverse=True)) + r"|[A-Z][a-z]?|\d+|[()]")


def _label_counts(label: str) -> dict[str, int] | None:
    """Atoms an atom label stands for (``"NH₂"`` -> N, 2 H; ``"CO₂Et"`` -> 3 C, 5 H, 2 O);
    None when it holds something that is not an element or a known abbreviation."""
    text = re.sub(r"[⁺⁻+\-−•*]", "", label.translate(_SUBSCRIPT_DIGITS)).replace("i-Pr", "iPr")
    text = text.replace("t-Bu", "tBu").replace("n-Bu", "nBu").replace("n-Pr", "nPr")
    tokens = _LABEL_TOKEN.findall(text)
    if "".join(tokens) != text.replace(" ", "") or not tokens:
        return None
    stack: list[dict[str, int]] = [{}]
    last: dict[str, int] | None = None
    for tok in tokens:
        if tok == "(":
            stack.append({})
            last = None
        elif tok == ")":
            if len(stack) < 2:
                return None
            last = stack.pop()
            for k, v in last.items():
                stack[-1][k] = stack[-1].get(k, 0) + v
        elif tok.isdigit():
            if last is None:
                return None
            for k, v in last.items():
                stack[-1][k] = stack[-1].get(k, 0) + v * (int(tok) - 1)
            last = None
        else:
            group = _ABBREVIATIONS.get(tok.replace("nBu", "n-Bu").replace("nPr", "n-Pr")) or ({tok: 1} if tok in ATOMIC_WEIGHTS or tok in ELEMENT_Z else None)
            if group is None:
                return None
            for k, v in group.items():
                stack[-1][k] = stack[-1].get(k, 0) + v
            last = group
    return stack[0] if len(stack) == 1 else None


def _example_molecule() -> dict[str, Any]:
    """L-alanine, (S)-2-aminopropanoic acid, as an ACS 1996 skeletal formula (unit bonds,
    120° angles); the amino group on a wedge fixes the S configuration."""
    s3 = round(math.sqrt(3.0) / 2.0, 6)
    return {
        "atoms": [(0.0, 0.0, "C"), (-s3, 0.5, "C"), (s3, 0.5, "C"), (s3, 1.5, "O"), (2 * s3, 0.0, "OH"), (0.0, -1.0, "NH₂")],
        "bonds": [(0, 1, 1), (0, 2, 1), (2, 3, 2), (2, 4, 1), (0, 5, "wedge")],
        "title": "L-Alanine, the (S) enantiomer",
    }


MoleculeDrawStyle = Literal["acs", "ink", "ink_wash", "stipple", "patent", "risograph", "starlight"]
ALL_MOLECULE_STYLES: tuple[str, ...] = ("acs", "ink", "ink_wash", "stipple", "patent", "risograph", "starlight")


def _config_matter_pref(key: str, fallback: Any = None) -> Any:
    """Safely read an optional ``matter.<key>`` default from ``mintfig.config``."""
    try:
        from mintfig.config import get_preference

        val = get_preference(f"matter.{key}")
        return fallback if val is None else val
    except (ImportError, OSError, ValueError):
        return fallback


@matter_kind("molecule", positional=("atoms", "bonds"), example=_example_molecule)
def molecule(
    atoms: Sequence[tuple[float, float, str]],
    bonds: Sequence[tuple[int, int, float | str]],
    *,
    show_carbons: bool = False,
    highlight_atoms: Sequence[int] = (),
    highlight_regions: Sequence[tuple[Sequence[int], str | None, str | None]] = (),
    highlight_label: str | None = None,
    atom_values: Mapping[int, float] | None = None,
    atom_values_label: str | None = None,
    charges: Mapping[int, str] | None = None,
    curved_arrows: Sequence[tuple[tuple[float, float], tuple[float, float], float, str | None]] = (),
    annotations: Sequence[tuple[float, float, str]] = (),
    formula_box: str | None = None,
    color_mode: Literal["editorial", "mono"] = "editorial",
    aromatic_style: Literal["kekule", "circle"] = "kekule",
    draw_style: MoleculeDrawStyle | None = None,
    title: str | None = None,
    height_mm: float = 64.0,
) -> Any:
    """A 2D skeletal structure in ACS 1996 proportions.

    ``atoms`` are ``(x, y, label)`` with unit bond lengths; carbons labelled ``"C"`` are
    drawn as vertices (``show_carbons`` labels them) and carry implicit hydrogens.
    ``bonds`` are ``(i, j, order)``, order 1, 2, 3 or 1.5 (aromatic), ``"wedge"`` or
    ``"hash"`` (stereobonds, narrow end at ``i``), ``"wavy"``, or ``"dash"`` / ``"coord"``
    / ``"hbond"`` (no covalent bond). Highlight regions, an ``atom_values`` field (e.g.
    partial charges), formal ``charges``, curved arrows and text annotations are optional.

    Facts: formula and molar mass (labels and implicit hydrogens), rings, and the
    stereocentres drawn with wedges.
    """
    if isinstance(atoms, (str, bytes, Mapping)) or not isinstance(atoms, Iterable):
        fail(f"atoms must be a list of (x, y, label), got {type(atoms).__name__}.", "Pass atoms=[(0.0, 0.0, 'C'), (0.87, 0.5, 'O'), ...].")
    pts = []
    for k, a in enumerate(atoms):
        if isinstance(a, (str, bytes)) or not isinstance(a, Sequence) or len(a) != 3 or not isinstance(a[2], str) or not a[2].strip():
            fail(f"atoms[{k}] must be (x, y, label), got {a!r}.", "Pass atoms=[(0.0, 0.0, 'C'), ...] with a text label per atom.")
        pts.append((as_float(a[0], f"atoms[{k}] x"), as_float(a[1], f"atoms[{k}] y"), str(a[2])))
    if len(pts) < 2:
        fail("atoms needs at least two atoms.", "Pass the 2D coordinates and label of every atom in atoms=.")
    if isinstance(bonds, (str, bytes, Mapping)) or not isinstance(bonds, Iterable):
        fail(f"bonds must be a list of (i, j, order), got {type(bonds).__name__}.", "Pass bonds=[(0, 1, 1), (1, 2, 2), ...].")
    bonds = [(int(i), int(j), o) for i, j, o in _check_index_list(bonds, "bonds", len(pts), width=(3,))]
    for k, (_, _, o) in enumerate(bonds):
        if isinstance(o, bool) or o not in _BOND_ORDERS:
            fail(f"bonds[{k}] has order {o!r}.", "Use 1, 2, 3, 1.5, 'wedge', 'hash', 'wavy', 'dash', 'coord' or 'hbond'.")
    one_of(color_mode, "color_mode", ("editorial", "mono"))
    one_of(aromatic_style, "aromatic_style", ("kekule", "circle"))
    resolved_draw_style = draw_style if draw_style is not None else str(_config_matter_pref("molecule_style", "acs"))
    d_style = one_of(resolved_draw_style, "draw_style", ALL_MOLECULE_STYLES)
    _check_text(title, "title")
    _check_text(formula_box, "formula_box")
    _check_text(highlight_label, "highlight_label")
    _check_text(atom_values_label, "atom_values_label")
    height_mm = as_float(height_mm, "height_mm", positive=True)
    n_at = len(pts)
    hi_set = {int(i) for i in highlight_atoms}
    if any(not 0 <= i < n_at for i in hi_set):
        fail("highlight_atoms has an index outside the atoms.", f"Use atom indices 0-{n_at - 1}.")
    # JSON object keys are strings; accept both, so a loaded spec rebuilds the panel.
    values = {int(k): as_float(v, f"atom_values[{k!r}]") for k, v in (atom_values or {}).items()}
    charge_map = {int(k): str(v) for k, v in (charges or {}).items()}
    if any(not 0 <= i < n_at for i in [*values, *charge_map]):
        fail("atom_values or charges names an atom outside the atoms.", f"Key them by atom index 0-{n_at - 1}.")
    atom_values = values or None
    charges = charge_map or None
    regions = []
    for k, item in enumerate(highlight_regions):
        if isinstance(item, (str, bytes)) or not isinstance(item, Sequence) or len(item) != 3:
            fail(f"highlight_regions[{k}] must be (atom indices, colour or None, label or None).", "Pass highlight_regions=[([0, 1, 2], None, 'pharmacophore')].")
        regions.append(([int(i) for i in item[0]], item[1], item[2]))
    highlight_regions = regions
    rings = _find_small_rings(len(pts), bonds)

    # Map each bond edge -> (ring_centroid, ring_vertex_list)
    edge_ring_info: dict[tuple[int, int], tuple[tuple[float, float], list[int]]] = {}
    for ring in rings:
        rcx = float(np.mean([pts[k][0] for k in ring]))
        rcy = float(np.mean([pts[k][1] for k in ring]))
        m = len(ring)
        for k in range(m):
            a, b = ring[k], ring[(k + 1) % m]
            ekey = (min(a, b), max(a, b))
            edge_ring_info.setdefault(ekey, ((rcx, rcy), ring))

    # Build adjacency for smart heteroatom alignment & exact double-bond mitering
    nbrs: dict[int, list[int]] = defaultdict(list)
    cov_nbrs: dict[int, list[int]] = defaultdict(list)
    for i, j, order in bonds:
        nbrs[i].append(j)
        nbrs[j].append(i)
        if order not in ("dash", "coord", "hbond"):
            cov_nbrs[i].append(j)
            cov_nbrs[j].append(i)

    # ---- facts: formula from the labels plus implicit hydrogens on carbon ----------------
    valence: dict[int, float] = defaultdict(float)
    for i, j, order in bonds:
        valence[i] += _BOND_ORDERS[order]
        valence[j] += _BOND_ORDERS[order]
    counts: dict[str, int] = {}
    unknown: list[str] = []
    for k, (_, _, label) in enumerate(pts):
        if label.strip().lstrip("*") == "C":
            implicit = max(0, round(4 - valence[k] - (1 if charge_map.get(k) else 0)))
            group = {"C": 1, **({"H": implicit} if implicit else {})}
        else:
            group = _label_counts(label.strip())
            if group is None:
                unknown.append(label)
                continue
        for el_, c in group.items():
            counts[el_] = counts.get(el_, 0) + c
    stereo = sorted({i for i, _, o in bonds if o in _WEDGES})
    fact_list: list[Fact] = []
    formula = mass = None
    if not unknown:
        flat = [el_ for el_, c in counts.items() for _ in range(c)]
        formula = _formula(flat, None, reduce=False)
        mass = _molar_mass(flat)
        fact_list.append(Fact("formula", formula, method="atom labels plus implicit hydrogens on carbon",
                              text=f"Formula {formula} (atom labels plus implicit hydrogens on carbon)"))  # fmt: skip
        if mass is not None:
            fact_list.append(Fact("molar_mass", round(mass, 2), "g/mol", method="IUPAC 2021 standard atomic weights"))
    else:
        fact_list.append(Fact("formula", "not computed", text=f"Formula not computed: label {unknown[0]!r} is not an element or a known abbreviation"))
    fact_list.append(Fact("rings", len(rings), method="smallest set of rings up to 7 atoms"))
    fact_list.append(Fact("wedge_stereocentres", len(stereo), method="atoms at the narrow end of a wedge or hash bond"))

    # ---- header: what is drawn and how ----------------------------------------------------
    region_words = [f"{lbl} ({_colour_word(col) if col else _REGION_COLOURS[k % len(_REGION_COLOURS)][2]})"
                    for k, (_, col, lbl) in enumerate(highlight_regions) if lbl]  # fmt: skip
    parts = [f"Skeletal formula of {formula}" if formula else "Skeletal formula"]
    if stereo:
        parts.append(f"wedges: {len(stereo)} stereocentre{'s' if len(stereo) != 1 else ''}")
    if region_words:
        parts.append("shaded: " + ", ".join(region_words))
    if atom_values:
        parts.append(f"field: {atom_values_label or 'atom values'} (red negative, blue positive)")
    if any(o in ("dash", "coord", "hbond") for _, _, o in bonds):
        parts.append("dashed: coordination or hydrogen bonds")
    note = "; ".join(parts)
    stats: dict[str, Any] = {}

    def _draw(ax: Axes, m: MatterCtx) -> None:
        theme = m.theme
        ax.set_facecolor(theme.background)
        ax.set_axis_off()
        m.refit(ax)

        xs = np.array([p[0] for p in pts], dtype=float)
        ys = np.array([p[1] for p in pts], dtype=float)
        bond_lens = [
            float(np.hypot(pts[j][0] - pts[i][0], pts[j][1] - pts[i][1]))
            for i, j, o in bonds
            if o not in ("dash", "coord", "hbond") and np.hypot(pts[j][0] - pts[i][0], pts[j][1] - pts[i][1]) > 1e-4
        ]
        if not bond_lens:
            bond_lens = [
                float(np.hypot(pts[j][0] - pts[i][0], pts[j][1] - pts[i][1]))
                for i, j, _ in bonds
                if np.hypot(pts[j][0] - pts[i][0], pts[j][1] - pts[i][1]) > 1e-4
            ]
        unit_b = float(np.median(bond_lens)) if bond_lens else 1.0
        # Layout in mm: the molecule, a formula box (top-left) and a key (bottom), never overlapping.
        w_mm, h_mm = m.axes_mm(ax)
        pad = 0.35 * m.label_pt * PT_TO_MM
        lab_pt = m.label_pt
        extra_x = [x for x, _, _ in annotations] + [c for a in curved_arrows for c in (a[0][0], a[1][0])]
        extra_y = [y for _, y, _ in annotations] + [c for a in curved_arrows for c in (a[0][1], a[1][1])]
        room = (1.10 if atom_values else 0.55) * unit_b
        bx0, bx1 = min([*xs, *extra_x]) - room, max([*xs, *extra_x]) + room
        by0, by1 = min([*ys, *extra_y]) - room, max([*ys, *extra_y]) + room
        box_lines = [chem(line, "mathtext") for line in (formula_box or "").split("\n") if line.strip()]
        box_pad = 0.32 * m.annot_pt * PT_TO_MM
        box_w = max((m.text_mm(t, m.annot_pt) for t in box_lines), default=0.0) + 2 * box_pad
        box_h = len(box_lines) * 1.3 * m.annot_pt * PT_TO_MM + 2 * box_pad
        key_entries: list[_KeyEntry] = []
        if atom_values and not region_legend_items:
            key_entries = [_KeyEntry(m.chem("δ− (electron-rich)"), "#C84B31" if not m.dark else "#F87171"),
                           _KeyEntry(m.chem("δ+ (electron-poor)"), "#1E5AA8" if not m.dark else "#60A5FA")]  # fmt: skip
        elif region_legend_items:
            key_entries = [_KeyEntry(m.chem(lbl), col or _region_colour(k, m.dark)) for col, lbl, k in region_legend_items]
        elif highlight_label:
            key_entries = [_KeyEntry(m.chem(highlight_label), m.accent(0))]
        key_line = 1.3 * m.tick_pt * PT_TO_MM
        rows = _key_rows(m, key_entries, w_mm - 2 * pad, m.tick_pt) if key_entries else None
        if rows is not None and len(rows) > 2:
            rows = None  # the key is in the measure line too
        bottom = len(rows) * key_line + pad if rows else 0.0
        cap = 3.5 * lab_pt * PT_TO_MM / unit_b  # a bond at most 3.5 label sizes long
        best = None
        for left, top in ((0.0, box_h + pad if box_lines else 0.0), (box_w + pad if box_lines else 0.0, 0.0)):
            aw, ah = w_mm - left, h_mm - top - bottom
            if aw <= 0 or ah <= 0:
                continue
            mpu = min(aw / (bx1 - bx0), ah / (by1 - by0), cap)
            if best is None or mpu > best[0]:
                best = (mpu, left, top)
        mpu, left, top = best if best is not None else (min(w_mm / (bx1 - bx0), h_mm / (by1 - by0)), 0.0, 0.0)
        cx = 0.5 * (bx0 + bx1) - (left + 0.5 * (w_mm - left)) / mpu
        cy = 0.5 * (by0 + by1) - (bottom + 0.5 * (h_mm - top - bottom)) / mpu
        ax.set_xlim(cx, cx + w_mm / mpu)
        ax.set_ylim(cy, cy + h_mm / mpu)
        ax.set_aspect("auto")
        to_mm = Affine2D().scale(1.0 / w_mm, 1.0 / h_mm) + ax.transAxes
        stats.update({"mm_per_bond": round(mpu * unit_b, 3), "key_drawn": bool(rows), "box_drawn": bool(box_lines)})

        if d_style == "starlight":
            # Deep celestial midnight backdrop (framed card only when embedded inside a light theme)
            from matplotlib.patches import FancyBboxPatch

            star_bg = theme.background if m.dark else "#080C18"
            ax.set_facecolor(star_bg)
            if not m.dark:
                ax.add_patch(
                    FancyBboxPatch(
                        (0.0, 0.0), 1.0, 1.0,
                        boxstyle="round,pad=0.0,rounding_size=0.025",
                        facecolor=star_bg, edgecolor="#283C66", linewidth=m.lw(0.75),
                        transform=ax.transAxes, zorder=0.1, clip_on=True,
                    )
                )
            # Subtle deterministic pinprick background starlight dust
            rng_s = np.random.default_rng(17)
            s_x = rng_s.uniform(0.04, 0.96, 26)
            s_y = rng_s.uniform(0.06, 0.94, 26)
            s_sz = rng_s.uniform(0.5, 2.2, 26)
            s_al = rng_s.uniform(0.18, 0.55, 26)
            for sx_i, sy_i, sz_i, sa_i in zip(s_x, s_y, s_sz, s_al):
                ax.scatter([sx_i], [sy_i], s=sz_i, c="#CBE4FF", alpha=float(sa_i), linewidths=0.0, transform=ax.transAxes, zorder=0.2)

        # ACS 1996 proportions tied to the bond length; line weights from the context.
        dbl_sep = unit_b * (0.132 if d_style in ("ink", "patent") else 0.145)
        wedge_half_w = unit_b * (0.118 if d_style in ("ink", "patent") else 0.125)
        bond_pt = mpu * unit_b / PT_TO_MM
        base_lw = float(np.clip(0.055 * bond_pt, m.lw(0.8), m.lw(1.55)))
        if d_style == "ink_wash":
            bond_lw = base_lw * 1.18
        elif d_style == "ink":
            bond_lw = base_lw * 1.14
        elif d_style == "patent":
            bond_lw = base_lw * 0.94
        elif d_style == "starlight":
            bond_lw = base_lw * 0.95
        else:
            bond_lw = base_lw
        char_h = 0.5 * 0.75 * lab_pt * PT_TO_MM / mpu  # half the cap height, data units
        # Style-aware ink & color palette for 2D crisp pen-on-paper & luminous starlight styles
        is_star2d = d_style == "starlight"
        if is_star2d:
            skel_ink = "#EEF7FF"
        elif d_style == "risograph" and not m.dark:
            skel_ink = "#1B2440"
        elif d_style in ("ink", "ink_wash", "stipple", "patent") and not m.dark:
            skel_ink = "#141619"
        else:
            skel_ink = theme.ink
        eff_color_mode = "mono" if d_style in ("patent", "stipple") else color_mode
        cap_style = "butt" if d_style == "patent" else "round"

        def _plot_bond(
            x_pts: Sequence[float],
            y_pts: Sequence[float],
            *,
            color: str = skel_ink,
            lw: float = bond_lw,
            cap: str = cap_style,
            ls: Any = "-",
            z: float = 2.0,
        ) -> None:
            if is_star2d:
                glow_c = "#5CE1FF" if color == skel_ink else color
                ax.plot(x_pts, y_pts, color=glow_c, lw=lw * 3.8, alpha=0.14, ls=ls, solid_capstyle="round", zorder=z - 0.3)
                ax.plot(x_pts, y_pts, color=glow_c, lw=lw * 2.0, alpha=0.30, ls=ls, solid_capstyle="round", zorder=z - 0.15)
                ax.plot(x_pts, y_pts, color=color, lw=lw * 0.92, alpha=0.98, ls=ls, solid_capstyle="round", zorder=z)
            else:
                ax.plot(x_pts, y_pts, color=color, lw=lw, ls=ls, solid_capstyle=cap, zorder=z)

        # 0. Style underlays (starlight celestial halos, ink_wash medallions, stipple rings, risograph stamps)
        if d_style in ("ink_wash", "stipple", "risograph", "starlight"):
            bond_ord_map = {(min(i, j), max(i, j)): o for i, j, o in bonds}
            riso_palette = ("#00838A", "#E8503A", "#E8A828", "#2B5EA7")
            if is_star2d:
                # Luminous nebula glow inside aromatic rings & glowing star halos behind heteroatoms
                for ring in rings:
                    r_pts = [(pts[k][0], pts[k][1]) for k in ring]
                    ax.add_patch(Polygon(r_pts, closed=True, facecolor="#38BDF8", edgecolor="none", alpha=0.10, zorder=0.5))
                for idx, (ax_x, ax_y, sym) in enumerate(pts):
                    if sym != "C" and sym.strip():
                        h_col = (
                            "#FF6882" if sym.startswith("O")
                            else "#5CE1FF" if sym.startswith("N")
                            else "#FFD45E" if sym.startswith(("S", "P"))
                            else "#4AF0A8"
                        )
                        for rad_m, al_m in ((0.44, 0.10), (0.28, 0.22)):
                            ax.add_patch(Circle((ax_x, ax_y), radius=unit_b * rad_m, facecolor=h_col, edgecolor="none", alpha=al_m, zorder=0.6))
                    else:
                        # Subtle constellation node starpoint at carbon junctions
                        ax.scatter([ax_x], [ax_y], s=max(4.0, (bond_lw ** 2) * 3.8), c="#7CE8FF", alpha=0.32, linewidths=0.0, zorder=1.6)
                        ax.scatter([ax_x], [ax_y], s=max(1.2, (bond_lw ** 2) * 1.0), c="#FFFFFF", alpha=0.85, linewidths=0.0, zorder=2.5)
            elif d_style == "ink_wash":
                # Soft flat Goodsell/Ligne-Claire watercolor wash inside rings & behind heteroatoms
                for r_idx, ring in enumerate(rings):
                    r_pts = [(pts[k][0], pts[k][1]) for k in ring]
                    wash_col = "#E4EFEA" if (not m.dark and r_idx % 2 == 0) else ("#EFEAE1" if not m.dark else "#1F3330")
                    ax.add_patch(Polygon(r_pts, closed=True, facecolor=wash_col, edgecolor="none", alpha=0.58, zorder=0.5))
                for idx, (ax_x, ax_y, sym) in enumerate(pts):
                    if sym != "C" and sym.strip():
                        h_col = _group_ink(sym, theme, "editorial")
                        ax.add_patch(
                            Circle(
                                (ax_x, ax_y),
                                radius=unit_b * 0.27,
                                facecolor=h_col,
                                edgecolor=skel_ink,
                                alpha=0.22,
                                linewidth=m.lw(0.55),
                                zorder=0.6,
                            )
                        )
            elif d_style == "stipple":
                # Deterministic micro-stipple engraving dots inside aromatic / small rings
                for ring in rings:
                    m_r = len(ring)
                    is_arom = any(
                        bond_ord_map.get((min(ring[k], ring[(k + 1) % m_r]), max(ring[k], ring[(k + 1) % m_r]))) in (1.5, 2)
                        for k in range(m_r)
                    )
                    if not is_arom:
                        continue
                    rcx = float(np.mean([pts[k][0] for k in ring]))
                    rcy = float(np.mean([pts[k][1] for k in ring]))
                    rr = float(np.mean([np.hypot(pts[k][0] - rcx, pts[k][1] - rcy) for k in ring])) * 0.56
                    dot_xs, dot_ys = [], []
                    for ring_i, (r_frac, n_dots) in enumerate(((0.35, 6), (0.68, 12), (0.96, 18))):
                        ang0 = 0.26 * ring_i
                        for k in range(n_dots):
                            th = ang0 + 2.0 * math.pi * k / n_dots
                            dot_xs.append(rcx + rr * r_frac * math.cos(th))
                            dot_ys.append(rcy + rr * r_frac * math.sin(th))
                    ax.scatter(
                        dot_xs, dot_ys,
                        s=max(1.2, (m.lw(0.65) ** 2) * 1.4),
                        c=skel_ink, alpha=0.48, linewidths=0.0, zorder=0.6,
                    )
            elif d_style == "risograph":
                # Tactile diagonally offset spot-color risograph ink fills behind rings and heteroatoms
                off_x, off_y = 0.075 * unit_b, -0.075 * unit_b
                for r_idx, ring in enumerate(rings):
                    r_pts = [(pts[k][0] + off_x, pts[k][1] + off_y) for k in ring]
                    ax.add_patch(
                        Polygon(
                            r_pts, closed=True,
                            facecolor=riso_palette[r_idx % len(riso_palette)],
                            edgecolor="none", alpha=0.22, zorder=0.5,
                        )
                    )
                for idx, (ax_x, ax_y, sym) in enumerate(pts):
                    if sym != "C" and sym.strip():
                        r_col = "#E8503A" if sym.startswith("O") else ("#2B5EA7" if sym.startswith("N") else "#00838A")
                        ax.add_patch(
                            Circle(
                                (ax_x + off_x * 0.85, ax_y + off_y * 0.85),
                                radius=unit_b * 0.25,
                                facecolor=r_col, edgecolor="none", alpha=0.28, zorder=0.6,
                            )
                        )

        # 1. RDKit / Nature Chemistry soft highlight ribbons behind bonds (Polygon patches)
        for r_idx, (r_atoms, r_col, _r_lbl) in enumerate(highlight_regions):
            rset = set(r_atoms)
            col = r_col or _region_colour(r_idx, m.dark)
            for a_i in rset:
                if 0 <= a_i < len(pts):
                    ax.add_patch(
                        Circle(
                            (pts[a_i][0], pts[a_i][1]),
                            radius=unit_b * 0.30,
                            facecolor=col,
                            edgecolor="none",
                            alpha=0.17,
                            zorder=0.8,
                        )
                    )
            for bi, bj, _ in bonds:
                if bi in rset and bj in rset:
                    x1, y1, _ = pts[bi]
                    x2, y2, _ = pts[bj]
                    dx, dy = x2 - x1, y2 - y1
                    bl = max(float(np.hypot(dx, dy)), 1e-6)
                    nx, ny = -dy / bl, dx / bl
                    hw = unit_b * 0.22
                    ax.add_patch(
                        Polygon(
                            [
                                (x1 + nx * hw, y1 + ny * hw),
                                (x2 + nx * hw, y2 + ny * hw),
                                (x2 - nx * hw, y2 - ny * hw),
                                (x1 - nx * hw, y1 - ny * hw),
                            ],
                            closed=True,
                            facecolor=col,
                            edgecolor="none",
                            alpha=0.16,
                            zorder=0.7,
                        )
                    )

        for idx in hi_set:
            if 0 <= idx < len(pts):
                hx, hy, sym = pts[idx]
                col = _group_ink(sym, theme, color_mode)
                ax.add_patch(
                    Circle(
                        (hx, hy),
                        radius=unit_b * 0.34,
                        facecolor=col,
                        edgecolor=col,
                        alpha=0.16,
                        linewidth=m.lw(0.95),
                        zorder=0.9,
                    )
                )

        if atom_values:
            # Smooth RDKit SimilarityMaps-style continuous diverging Gaussian electronic field + iso-contours
            vmax = max(abs(float(v)) for v in atom_values.values()) or 1.0
            pad_f = unit_b * 1.35
            gx = np.linspace(float(np.min(xs)) - pad_f, float(np.max(xs)) + pad_f, 220)
            gy = np.linspace(float(np.min(ys)) - pad_f, float(np.max(ys)) + pad_f, 220)
            XX, YY = np.meshgrid(gx, gy)
            field = np.zeros_like(XX, dtype=float)
            sigma = unit_b * 0.56
            for idx, val in atom_values.items():
                if 0 <= idx < len(pts):
                    px_a, py_a, _ = pts[idx]
                    field += (float(val) / vmax) * np.exp(-((XX - px_a) ** 2 + (YY - py_a) ** 2) / (2.0 * sigma * sigma))
            fmax = max(float(np.max(np.abs(field))), 1e-6)
            fnorm = np.clip(field / fmax, -1.0, 1.0)
            dark_m = is_dark_theme(theme)
            bg_rgb_m = np.asarray(to_rgb(theme.background), dtype=float)
            neg_rgb = np.asarray(to_rgb("#F2746B" if dark_m else "#C84B31"), dtype=float)
            pos_rgb = np.asarray(to_rgb("#3B82F6" if dark_m else "#1E5AA8"), dtype=float)
            # Composite smooth diverging Gaussian field + crisp anti-aliased iso-contour lines directly to RGB
            mag = np.abs(fnorm)
            tint = np.where(fnorm[..., None] < 0.0, neg_rgb[None, None, :], pos_rgb[None, None, :])
            alpha_f = np.clip((mag ** 1.15) * 0.42, 0.0, 0.50)
            # Crisp subtle iso-contour rings at ±0.24, ±0.48, ±0.72 (classic RDKit SimilarityMaps look)
            iso_mask = np.zeros_like(fnorm, dtype=float)
            for lvl in (-0.72, -0.48, -0.24, 0.24, 0.48, 0.72):
                iso_mask = np.maximum(iso_mask, np.clip(1.0 - np.abs(fnorm - lvl) / 0.022, 0.0, 1.0))
            alpha_tot = np.clip(alpha_f + iso_mask * 0.28, 0.0, 0.72)
            rgb_field = np.clip(bg_rgb_m[None, None, :] * (1.0 - alpha_tot[..., None]) + tint * alpha_tot[..., None], 0.0, 1.0)
            ax.imshow(
                rgb_field,
                extent=(float(gx[0]), float(gx[-1]), float(gy[0]), float(gy[-1])),
                origin="lower",
                interpolation="bilinear",
                zorder=0.4,
            )

        def _has_label(idx: int) -> bool:
            sym = pts[idx][2]
            return sym != "C" or show_carbons or idx in hi_set

        def _is_stacked_nh(idx: int) -> bool:
            """ChemDraw rule: 2-bonded NH / HN puts N dead-center on vertex and stacks H cleanly away."""
            return pts[idx][2] in ("NH", "HN") and len(nbrs.get(idx, ())) >= 2

        def _ray_box_trim(idx: int, ux: float, uy: float, seg_len: float) -> float:
            """Exact directional ray–rectangle trim distance around a heteroatom label."""
            if not _has_label(idx):
                return 0.0
            sym = pts[idx][2]
            # The label's first element sits on the vertex; trim to its box as drawn.
            first = "N" if _is_stacked_nh(idx) else (sym[:2] if sym[:2] in _METAL_LABELS else sym.lstrip("*")[:1])
            half_w = 0.5 * m.text_mm(first, lab_pt, "bold") / mpu + 0.06 * unit_b
            hx, hy = max(unit_b * 0.2, half_w), max(unit_b * 0.2, char_h + 0.08 * unit_b)
            tx = hx / max(abs(ux), 1e-6)
            ty = hy / max(abs(uy), 1e-6)
            return min(tx, ty, 0.37 * seg_len)

        # Optional inscribed aromatic circles
        circle_arom_edges: set[tuple[int, int]] = set()
        if aromatic_style == "circle":
            bond_orders = {(min(i, j), max(i, j)): o for i, j, o in bonds}
            for ring in rings:
                m = len(ring)
                if m in (5, 6) and all(
                    bond_orders.get((min(ring[k], ring[(k + 1) % m]), max(ring[k], ring[(k + 1) % m]))) == 1.5
                    for k in range(m)
                ):
                    rcx = float(np.mean([pts[k][0] for k in ring]))
                    rcy = float(np.mean([pts[k][1] for k in ring]))
                    rad = float(np.mean([np.hypot(pts[k][0] - rcx, pts[k][1] - rcy) for k in ring])) * 0.60
                    ax.add_patch(Circle((rcx, rcy), radius=rad, facecolor="none", edgecolor=theme.ink, linewidth=bond_lw * 0.85, zorder=2))
                    for k in range(m):
                        circle_arom_edges.add((min(ring[k], ring[(k + 1) % m]), max(ring[k], ring[(k + 1) % m])))

        def _adj_unit_rays(vertex: int, exclude: int) -> list[tuple[float, float]]:
            out = []
            for nb in cov_nbrs.get(vertex, ()):
                if nb == exclude:
                    continue
                vx, vy = pts[nb][0] - pts[vertex][0], pts[nb][1] - pts[vertex][1]
                vl = float(np.hypot(vx, vy))
                if vl > 1e-6:
                    out.append((vx / vl, vy / vl))
            return out

        # 2. Draw mathematically aligned ACS-1996 bonds
        for i, j, order in bonds:
            x1, y1, _ = pts[i]
            x2, y2, _ = pts[j]
            dx, dy = x2 - x1, y2 - y1
            length = max(float(np.hypot(dx, dy)), 1e-6)
            ux, uy = dx / length, dy / length
            nx, ny = -uy, ux

            r1 = _ray_box_trim(i, ux, uy, length)
            r2 = _ray_box_trim(j, -ux, -uy, length)
            sx1, sy1 = x1 + ux * r1, y1 + uy * r1
            sx2, sy2 = x2 - ux * r2, y2 - uy * r2
            ekey = (min(i, j), max(i, j))

            if order in ("dash", "coord", "hbond"):
                # Slightly larger clearance on coordination dashes so they never kiss atom text bboxes
                c1 = min(r1 * 1.18, 0.36 * length) if _has_label(i) else 0.0
                c2 = min(r2 * 1.18, 0.36 * length) if _has_label(j) else 0.0
                col = theme.accent_colors[0] if order in ("dash", "coord") else theme.muted
                ax.plot(
                    [x1 + ux * c1, x2 - ux * c2],
                    [y1 + uy * c1, y2 - uy * c2],
                    color=col,
                    lw=bond_lw * 0.90,
                    ls=(0, (3.0, 2.4)),
                    zorder=2,
                )

            elif order == "wedge":
                # Solid tapered ACS wedge, or crisp technical hollow/ruled ink wedge for patent/ink styles
                w = wedge_half_w
                if d_style == "patent":
                    poly = Polygon(
                        [(sx1, sy1), (sx2 + nx * w, sy2 + ny * w), (sx2 - nx * w, sy2 - ny * w)],
                        closed=True,
                        facecolor=theme.background,
                        edgecolor=skel_ink,
                        linewidth=max(m.min_lw, bond_lw * 0.85),
                        zorder=2.2,
                    )
                    ax.add_patch(poly)
                    # Fine longitudinal ruling line inside the open patent wedge
                    ax.plot(
                        [sx1 + 0.30 * (sx2 - sx1), sx2],
                        [sy1 + 0.30 * (sy2 - sy1), sy2],
                        color=skel_ink, lw=max(m.min_lw, bond_lw * 0.55), zorder=2.3,
                    )
                elif d_style == "stipple":
                    poly = Polygon(
                        [(sx1, sy1), (sx2 + nx * w, sy2 + ny * w), (sx2 - nx * w, sy2 - ny * w)],
                        closed=True,
                        facecolor=theme.background,
                        edgecolor=skel_ink,
                        linewidth=max(m.min_lw, bond_lw * 0.82),
                        zorder=2.2,
                    )
                    ax.add_patch(poly)
                    # Stipple dots packed inside the wedge triangle
                    sxs, sys_d = [], []
                    for row_i in range(2, 9):
                        frac = row_i / 9.0
                        n_across = max(1, row_i // 2)
                        for col_i in range(n_across):
                            u_a = 0.0 if n_across == 1 else (col_i / (n_across - 1) - 0.5) * 1.4
                            sxs.append(sx1 + frac * (sx2 - sx1) + nx * w * frac * u_a)
                            sys_d.append(sy1 + frac * (sy2 - sy1) + ny * w * frac * u_a)
                    ax.scatter(sxs, sys_d, s=max(1.2, (bond_lw ** 2) * 1.3), c=skel_ink, linewidths=0.0, zorder=2.3)
                else:
                    poly = Polygon(
                        [(sx1, sy1), (sx2 + nx * w, sy2 + ny * w), (sx2 - nx * w, sy2 - ny * w)],
                        closed=True,
                        facecolor=skel_ink,
                        edgecolor=("#5CE1FF" if is_star2d else skel_ink),
                        linewidth=m.lw(0.9 if is_star2d else 0.3),
                        zorder=2.2,
                    )
                    if is_star2d:
                        ax.add_patch(
                            Polygon(
                                [(sx1, sy1), (sx2 + nx * w * 1.35, sy2 + ny * w * 1.35), (sx2 - nx * w * 1.35, sy2 - ny * w * 1.35)],
                                closed=True, facecolor="#5CE1FF", edgecolor="none", alpha=0.22, zorder=1.9,
                            )
                        )
                    ax.add_patch(poly)

            elif order in ("hash", "dash_wedge"):
                # Iconic ChemDraw 7-bar tapered parallel hashed wedge spanning full trimmed bond
                n_hashes = 10 if d_style == "ink" else (9 if d_style == "patent" else 7)
                for k in range(n_hashes):
                    frac = 0.08 + 0.92 * (k / max(n_hashes - 1, 1))
                    px = sx1 + frac * (sx2 - sx1)
                    py = sy1 + frac * (sy2 - sy1)
                    hw = wedge_half_w * (0.18 + 0.82 * frac)
                    _plot_bond(
                        [px - nx * hw, px + nx * hw],
                        [py - ny * hw, py + ny * hw],
                        color=skel_ink,
                        lw=max(m.min_lw, bond_lw * (0.58 if d_style in ("ink", "patent") else 0.74)),
                        cap="butt",
                        z=2.2,
                    )

            elif order == "wavy":
                ts = np.linspace(0.0, 1.0, 48)
                amp = wedge_half_w * 0.75 * np.sin(ts * 4.0 * np.pi)
                _plot_bond(sx1 + ts * (sx2 - sx1) + amp * nx, sy1 + ts * (sy2 - sy1) + amp * ny, color=skel_ink, lw=bond_lw * 0.9, cap=cap_style, z=2.2)

            elif order == 2 or (order == 1.5 and ekey not in circle_arom_edges):
                if ekey in edge_ring_info:
                    # Exact interior-angle beveled ring double bond!
                    (rcx, rcy), ring = edge_ring_info[ekey]
                    mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                    if (rcx - mx) * nx + (rcy - my) * ny < 0:
                        nx, ny = -nx, -ny
                    d_in = dbl_sep * 1.08

                    # Compute exact interior half-angles at vertices i and j from ring neighbors
                    def _ring_bevel(v_idx: int, other_idx: int, u_dir: tuple[float, float], r_lbl: float,
                                    ring: list[int] = ring, length: float = length, d_in: float = d_in) -> float:
                        pos_in_r = ring.index(v_idx)
                        m_r = len(ring)
                        prev_v = ring[(pos_in_r - 1) % m_r]
                        next_v = ring[(pos_in_r + 1) % m_r]
                        adj_v = next_v if prev_v == other_idx else prev_v
                        ax_v, ay_v = pts[adj_v][0] - pts[v_idx][0], pts[adj_v][1] - pts[v_idx][1]
                        al = max(float(np.hypot(ax_v, ay_v)), 1e-6)
                        cos_th = float(np.clip((u_dir[0] * ax_v + u_dir[1] * ay_v) / al, -0.98, 0.98))
                        theta = math.acos(cos_th)
                        cot_half = 1.0 / max(math.tan(0.5 * theta), 0.25)
                        return max(r_lbl + 0.03 * length, d_in * cot_half + 0.035 * length)

                    _plot_bond([sx1, sx2], [sy1, sy2], color=skel_ink, lw=bond_lw, cap=cap_style, z=2.0)
                    b1 = _ring_bevel(i, j, (ux, uy), r1)
                    b2 = _ring_bevel(j, i, (-ux, -uy), r2)
                    ix1, iy1 = x1 + ux * b1 + nx * d_in, y1 + uy * b1 + ny * d_in
                    ix2, iy2 = x2 - ux * b2 + nx * d_in, y2 - uy * b2 + ny * d_in
                    inner_scale = 0.68 if d_style == "ink" else (0.74 if d_style == "patent" else 0.92)
                    _plot_bond([ix1, ix2], [iy1, iy2], color=skel_ink, lw=max(m.min_lw, bond_lw * inner_scale), cap="butt", z=2.0)
                else:
                    # Exact line–line mitered acyclic double bond (lands dead-on adjacent C–X bonds!)
                    off = dbl_sep * 0.56
                    rays_i = _adj_unit_rays(i, j) if not _has_label(i) else []
                    rays_j = _adj_unit_rays(j, i) if not _has_label(j) else []
                    for sign in (-1.0, 1.0):
                        ext_i = _miter_extension((ux, uy), (nx, ny), sign, off, rays_i) if rays_i else 0.0
                        ext_j = _miter_extension((-ux, -uy), (nx, ny), sign, off, rays_j) if rays_j else 0.0
                        p1x = sx1 + sign * nx * off + ux * ext_i
                        p1y = sy1 + sign * ny * off + uy * ext_i
                        p2x = sx2 + sign * nx * off - ux * ext_j
                        p2y = sy2 + sign * ny * off - uy * ext_j
                        _plot_bond(
                            [p1x, p2x],
                            [p1y, p2y],
                            color=skel_ink,
                            lw=bond_lw * (0.86 if d_style in ("ink", "patent") else 0.94),
                            cap="butt" if (rays_i or rays_j or d_style == "patent") else "round",
                            z=2.0,
                        )

            elif order == 3:
                off = dbl_sep * 0.92
                for sign in (-1.0, 0.0, 1.0):
                    b1 = r1 if sign == 0.0 else max(r1, 0.08 * length)
                    b2 = r2 if sign == 0.0 else max(r2, 0.08 * length)
                    _plot_bond(
                        [x1 + ux * b1 + sign * nx * off, x2 - ux * b2 + sign * nx * off],
                        [y1 + uy * b1 + sign * ny * off, y2 - uy * b2 + sign * ny * off],
                        color=skel_ink,
                        lw=bond_lw * (0.80 if d_style in ("ink", "patent") else 0.88),
                        cap=cap_style,
                        z=2.0,
                    )

            else:
                _plot_bond([sx1, sx2], [sy1, sy2], color=skel_ink, lw=bond_lw, cap=cap_style, z=2.0)

        # 3. Draw heteroatoms & chemical groups with ChemDraw stacked N/H & exact terminal anchoring
        label_fs = lab_pt
        label_family = (
            "serif" if d_style in ("ink", "stipple")
            else ("monospace" if d_style == "patent" else None)
        )
        font_kw: dict[str, Any] = {"fontfamily": label_family} if label_family else {}
        for idx, (ax_x, ax_y, sym) in enumerate(pts):
            if not _has_label(idx):
                continue
            if is_star2d:
                clean_s = sym.strip().lstrip("*")
                col = (
                    "#FF7B93" if clean_s.startswith("O")
                    else "#74E8FF" if clean_s.startswith("N")
                    else "#FFD45E" if clean_s.startswith(("S", "P"))
                    else "#5CF2A8" if clean_s.startswith(("F", "Cl", "Ni", "Co", "Ru"))
                    else "#EEF7FF"
                )
            else:
                col = skel_ink if eff_color_mode == "mono" else _group_ink(sym, theme, eff_color_mode)
            is_hi = idx in hi_set

            if _is_stacked_nh(idx):
                # Put 'N' dead-center on vertex (x, y) and stack 'H' away from incoming bonds!
                avg_dy = float(np.mean([pts[nb][1] - ax_y for nb in nbrs[idx]]))
                h_dir = -1.0 if avg_dy >= 0.0 else 1.0
                t_n = ax.text(
                    ax_x, ax_y, "N", ha="center", va="center",
                    fontsize=label_fs, fontweight="bold", color=col, zorder=5, **font_kw,
                )
                t_h = ax.text(
                    ax_x, ax_y + h_dir * max(unit_b * 0.44, 2.4 * char_h), "H", ha="center", va="center",
                    fontsize=max(m.fine_pt, label_fs * 0.90), fontweight="bold", color=col, zorder=5, **font_kw,
                )
                t_n._mintfig_heatmap_text = True  # type: ignore[attr-defined]
                t_h._mintfig_heatmap_text = True  # type: ignore[attr-defined]
                continue

            ha = "center"
            tx = ax_x
            if len(sym) >= 2 and len(nbrs.get(idx, ())) == 1 and sym not in _METAL_LABELS:
                nb = nbrs[idx][0]
                vx = ax_x - pts[nb][0]
                half_first = 0.5 * m.text_mm(sym.lstrip("*")[:1], label_fs, "bold") / mpu
                if vx < -0.25 * unit_b:
                    ha = "right"
                    tx = ax_x + half_first
                else:  # to the right, or vertical (NH₂ below a ring): centre the first letter on the vertex
                    ha = "left"
                    tx = ax_x - half_first
            t = ax.text(
                tx,
                ax_y,
                m.chem(sym),
                ha=ha,
                va="center",
                fontsize=label_fs * (1.07 if is_hi else 1.0),
                fontweight="bold" if (is_hi or len(sym) <= 3) else "normal",
                color=col,
                zorder=5,
                **font_kw,
            )
            t._mintfig_heatmap_text = True  # type: ignore[attr-defined]

        for ax_x, ax_y, txt in annotations:
            t_a = ax.text(ax_x, ax_y, m.chem(txt), ha="center", va="center", fontsize=m.annot_pt,
                          color=m.ctx.text_color(theme.muted), fontstyle="italic", zorder=6)  # fmt: skip
            t_a._mintfig_heatmap_text = True  # type: ignore[attr-defined]

        # Optional circled formal charge badges (e.g. '+' / '−')
        if charges:
            for c_idx, chg in charges.items():
                if 0 <= c_idx < len(pts):
                    cx_c, cy_c, _ = pts[c_idx]
                    c_col = m.ctx.text_color("#B83227" if chg in ("−", "-") else "#1E4E8C")
                    off = max(unit_b * 0.24, 1.6 * char_h)
                    t_chg = ax.text(
                        cx_c + off, cy_c + off, chg,
                        ha="center", va="center", fontsize=max(m.fine_pt, 0.85 * m.annot_pt), fontweight="bold", color=c_col,
                        bbox={"boxstyle": "circle,pad=0.10", "facecolor": theme.background, "edgecolor": c_col, "linewidth": m.lw(0.65)},
                        zorder=7,
                    )
                    t_chg._mintfig_heatmap_text = True  # type: ignore[attr-defined]

        # Optional sleek ChemDraw curved electron-pushing mechanism arrows
        for p_start, p_end, rad, arr_col in curved_arrows:
            col_a = arr_col or (theme.accent_colors[1] if len(theme.accent_colors) > 1 else "#C84B31")
            ax.add_patch(
                FancyArrowPatch(
                    p_start, p_end,
                    connectionstyle=f"arc3,rad={rad}",
                    arrowstyle=f"-|>,head_length={5.5 * m.scale:.2f},head_width={3.2 * m.scale:.2f}",
                    color=col_a,
                    linewidth=m.lw(1.35),
                    zorder=6.5,
                )
            )

        if box_lines:
            t_b = ax.text(pad + box_pad, h_mm - pad - box_pad, "\n".join(box_lines), transform=to_mm, ha="left", va="top",
                          fontsize=m.annot_pt, color=theme.ink, linespacing=1.3, zorder=8,
                          bbox={"boxstyle": "round,pad=0.32", "facecolor": theme.background, "edgecolor": theme.grid,
                                "linewidth": m.lw(0.6), "alpha": 0.94})  # fmt: skip
            t_b._mintfig_heatmap_text = True  # type: ignore[attr-defined]
        if rows:
            _draw_key(ax, m, rows, pad, w_mm - pad, bottom - 0.5 * pad, m.tick_pt, transform=to_mm)
        ax.set_xlim(cx, cx + w_mm / mpu)  # patches and images must not move the frame
        ax.set_ylim(cy, cy + h_mm / mpu)

    region_legend_items = [(col, lbl, k) for k, (_, col, lbl) in enumerate(highlight_regions) if lbl]
    data = {
        "atoms": pts,
        "bonds": bonds,
        "rings": rings,
        "formula": formula,
        "molar_mass": mass,
        "stereocentres": stereo,
        "highlight_atoms": sorted(hi_set),
        "highlight_regions": [list(r) for r, _, _ in highlight_regions],
        "atom_values": atom_values,
        "charges": charges,
        "draw_style": d_style,
        "render": stats,  # filled at draw time: mm per bond, whether the key and box fitted
    }
    return matter_panel(
        "molecule",
        _draw,
        title=title or (f"Structure of {formula}" if formula else "Molecular structure"),
        height_mm=height_mm,
        describe=f"Skeletal formula{' of ' + formula if formula else ''} ({len(pts)} atoms, {len(bonds)} bonds, {len(rings)} rings)",
        facts=fact_list,
        measure_note=note,
        data=data,
    )


# --------------------------------------------------------------------------- #
# Shared chemistry: elements, formulae, molar mass, colour names
# --------------------------------------------------------------------------- #

#: IUPAC standard atomic weights, abridged/conventional values (g/mol): Prohaska et al.,
#: "Standard atomic weights of the elements 2021", Pure Appl. Chem. 94, 573 (2022).
#: Elements without a standard atomic weight are absent, so no molar mass is claimed.
ATOMIC_WEIGHTS: dict[str, float] = {
    "H": 1.008, "He": 4.0026, "Li": 6.94, "Be": 9.0122, "B": 10.81, "C": 12.011, "N": 14.007,
    "O": 15.999, "F": 18.998, "Ne": 20.180, "Na": 22.990, "Mg": 24.305, "Al": 26.982,
    "Si": 28.085, "P": 30.974, "S": 32.06, "Cl": 35.45, "Ar": 39.95, "K": 39.098, "Ca": 40.078,
    "Sc": 44.956, "Ti": 47.867, "V": 50.942, "Cr": 51.996, "Mn": 54.938, "Fe": 55.845,
    "Co": 58.933, "Ni": 58.693, "Cu": 63.546, "Zn": 65.38, "Ga": 69.723, "Ge": 72.630,
    "As": 74.922, "Se": 78.971, "Br": 79.904, "Kr": 83.798, "Rb": 85.468, "Sr": 87.62,
    "Y": 88.906, "Zr": 91.224, "Nb": 92.906, "Mo": 95.95, "Ru": 101.07, "Rh": 102.91,
    "Pd": 106.42, "Ag": 107.87, "Cd": 112.41, "In": 114.82, "Sn": 118.71, "Sb": 121.76,
    "Te": 127.60, "I": 126.90, "Xe": 131.29, "Cs": 132.91, "Ba": 137.33, "La": 138.91,
    "Ce": 140.12, "Pr": 140.91, "Nd": 144.24, "Sm": 150.36, "Eu": 151.96, "Gd": 157.25,
    "Tb": 158.93, "Dy": 162.50, "Ho": 164.93, "Er": 167.26, "Tm": 168.93, "Yb": 173.05,
    "Lu": 174.97, "Hf": 178.49, "Ta": 180.95, "W": 183.84, "Re": 186.21, "Os": 190.23,
    "Ir": 192.22, "Pt": 195.08, "Au": 196.97, "Hg": 200.59, "Tl": 204.38, "Pb": 207.2,
    "Bi": 208.98, "Th": 232.04, "Pa": 231.04, "U": 238.03,
}  # fmt: skip

QUANTITY_LABELS.update(
    {
        "formula": "Formula",
        "space_group": "Space group",
        "molar_mass": "Molar mass",
        "atoms_per_cell": "Atoms per cell",
        "atoms_drawn": "Atoms drawn",
        "species": "Species",
        "cell_a": "a",
        "cell_b": "b",
        "cell_c": "c",
        "cell_alpha": "α",
        "cell_beta": "β",
        "cell_gamma": "γ",
        "cell_volume": "Cell volume",
        "coordination_number": "Coordination number",
        "polyhedron_shape": "Polyhedron",
        "mean_bond_length": "Mean bond length",
        "wedge_stereocentres": "Stereocentres drawn with wedges",
        "rings": "Rings",
        "bonds_drawn": "Bonds drawn",
    }
)

# Colour words for the measure line (the key must survive when the in-panel legend is dropped).
_FIXED_COLOUR_WORDS = {"H": "white"}


def _colour_word(colour: str) -> str:
    r, g, b = to_rgb(colour)
    h, lum, sat = colorsys.rgb_to_hls(r, g, b)
    if sat < 0.2 or max(r, g, b) - min(r, g, b) < 0.1:
        return ("white" if lum > 0.85 else "light grey" if lum > 0.62 else "grey" if lum > 0.3
                else "dark grey" if lum > 0.15 else "black")  # fmt: skip
    hue = h * 360.0
    for limit, word in ((15, "red"), (33, "orange"), (58, "gold"), (72, "yellow"), (165, "green"),
                        (200, "teal"), (250, "blue"), (290, "violet"), (335, "purple")):  # fmt: skip
        if hue < limit:
            return word
    return "red"


def _element_tags(symbols: Any, name: str) -> tuple[list[str], list[str]]:
    """``(tags, elements)``: the symbols as given, and the element each one is."""
    if isinstance(symbols, (str, bytes, Mapping)) or not isinstance(symbols, Iterable):
        fail(f"{name} must be a list of element symbols, got {type(symbols).__name__}.",
             f"Pass {name}=['Co', 'O', ...], one symbol per atom.")  # fmt: skip
    tags = list(symbols)
    if not tags:
        fail(f"{name} is empty.", f"Pass one element symbol per atom in {name}=.")
    elements: list[str] = []
    for k, tag in enumerate(tags):
        el = _element_symbol(tag.split("_", 1)[0]) if isinstance(tag, str) else None
        if el is None or el not in ELEMENT_Z:
            fail(f"{name}[{k}] = {tag!r} is not an element symbol.",
                 f"Use element symbols such as 'Co' or 'O' in {name}= (a tag after an underscore, 'C_top', is kept for colour).")  # fmt: skip
        elements.append(el)
    return [str(t) for t in tags], elements


def _molar_mass(elements: Sequence[str]) -> float | None:
    if any(e not in ATOMIC_WEIGHTS for e in elements):
        return None
    return float(sum(ATOMIC_WEIGHTS[e] for e in elements))


def _cell_matrix(cell: Any) -> np.ndarray | None:
    if cell is None:
        return None
    arr = as_2d(cell, "cell", min_shape=(3, 3))
    if arr.shape != (3, 3) or abs(float(np.linalg.det(arr))) < 1e-6:
        fail("cell must be three non-coplanar lattice vectors (a 3x3 matrix, rows a, b, c in Å).",
             "Pass cell=[[ax, ay, az], [bx, by, bz], [cx, cy, cz]], or cell=None for a molecule.")  # fmt: skip
    return arr


def _cell_parameters(cell: np.ndarray) -> dict[str, float]:
    a, b, c = (float(np.linalg.norm(v)) for v in cell)

    def ang(u: np.ndarray, v: np.ndarray) -> float:
        return math.degrees(math.acos(float(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1))))

    return {"a": a, "b": b, "c": c, "alpha": ang(cell[1], cell[2]), "beta": ang(cell[0], cell[2]),
            "gamma": ang(cell[0], cell[1]), "volume": abs(float(np.linalg.det(cell)))}  # fmt: skip


def _wrap_unique(elements: Sequence[str], coords: np.ndarray, cell: np.ndarray) -> Structure:
    """One cell's contents: positions wrapped into the cell, duplicates within 0.1 Å merged."""
    frac = np.linalg.solve(cell.T, coords.T).T
    frac = frac - np.floor(frac + 1e-6)
    tol = 0.1 / np.linalg.norm(cell, axis=1)
    el = np.asarray(elements)
    keep: list[int] = []
    for start in range(0, len(frac), 512):  # pairwise in blocks: duplicates of earlier atoms are dropped
        block = frac[start : start + 512]
        d = block[:, None, :] - frac[None, :, :]
        d -= np.round(d)
        close = np.all(np.abs(d) < tol, axis=2) & (el[start : start + 512, None] == el[None, :])
        for r in range(len(block)):
            k = start + r
            if not close[r, :k].any():
                keep.append(k)
    return Structure(symbols=tuple(elements[k] for k in keep), cart=frac[keep] @ cell, cell=cell)


def _fmt_uvw(uvw: Sequence[int]) -> str:
    return "[" + "".join(f"\N{MINUS SIGN}{-c}" if c < 0 else str(c) for c in uvw) + "]"


def _parse_uvw(value: Any) -> tuple[int, int, int]:
    if isinstance(value, str):
        txt = value.strip().strip("[]<>").replace("\N{MINUS SIGN}", "-")
        parts = re.findall(r"-?\d", txt) if " " not in txt and "," not in txt else re.findall(r"-?\d+", txt)
    elif isinstance(value, Iterable):
        parts = list(value)
    else:
        parts = []
    try:
        uvw = tuple(int(p) for p in parts)
    except (TypeError, ValueError):
        uvw = ()
    if len(uvw) != 3 or uvw == (0, 0, 0) or any(isinstance(p, float) and p != int(p) for p in parts):
        fail(f"zone_axis={value!r} is not a direction [uvw].", "Pass zone_axis='[001]', '1-10' or (1, -1, 0).")
    return uvw  # type: ignore[return-value]


def _crystal_view(cell: np.ndarray, coords: np.ndarray, tags: Sequence[str], style: str, radius_scale: float,
                  centres: Sequence[int] = ()) -> View:
    """:func:`mintmatter._geometry.zone_axis_view` of the atoms as drawn: their display radii,
    and a hidden polyhedron centre (``centres``) counted four times, since it is what the
    polyhedron is about."""
    radii = display_radii(tags, style, radius_scale)  # type: ignore[arg-type]
    weight = np.ones(len(coords))
    weight[list(centres)] = 4.0
    return zone_axis_view(cell, coords, radii, weights=weight)


def _hull_faces(points: np.ndarray, tol: float = 1e-3) -> list[list[int]]:
    """Faces of the convex hull of a few points (a coordination polyhedron), each ordered
    anticlockwise seen from outside; coplanar facets (square faces of a cube) stay one polygon."""
    n = len(points)
    if n < 4:
        return [list(range(n))] if n == 3 else []
    scale = float(np.max(np.linalg.norm(points - points.mean(axis=0), axis=1))) or 1.0
    eps = tol * scale
    seen: set[tuple[int, ...]] = set()
    faces: list[list[int]] = []
    for a, b, c in itertools.combinations(range(n), 3):
        normal = np.cross(points[b] - points[a], points[c] - points[a])
        length = float(np.linalg.norm(normal))
        if length < 1e-9 * scale * scale:
            continue
        normal /= length
        d = (points - points[a]) @ normal
        if (d > eps).any() and (d < -eps).any():
            continue
        if (d > eps).any():  # make the normal point out of the polyhedron
            normal, d = -normal, -d
        on = tuple(int(k) for k in np.nonzero(np.abs(d) <= eps)[0])
        if on in seen or len(on) < 3:
            continue
        seen.add(on)
        pts = points[list(on)]
        cen = pts.mean(axis=0)
        u = pts[0] - cen
        u /= np.linalg.norm(u) or 1.0
        v = np.cross(normal, u)
        order = np.argsort(np.arctan2((pts - cen) @ v, (pts - cen) @ u))
        faces.append([on[k] for k in order])
    return faces


# --------------------------------------------------------------------------- #
# In-panel key: species dots and labels, wrapped to the cell or dropped
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class _KeyEntry:
    label: str  # mathtext-ready
    colour: str


def _key_rows(m: MatterCtx, entries: Sequence[_KeyEntry], width_mm: float, pt: float) -> list[list[tuple[_KeyEntry, float]]] | None:
    """Entries packed into rows no wider than ``width_mm``; None if one entry cannot fit."""
    dot = m.ms(4.0) * PT_TO_MM
    gap = 0.9 * pt * PT_TO_MM
    rows: list[list[tuple[_KeyEntry, float]]] = [[]]
    used = 0.0
    for e in entries:
        w = dot + 0.35 * pt * PT_TO_MM + m.text_mm(e.label, pt)
        if w > width_mm:
            return None
        if rows[-1] and used + gap + w > width_mm:
            rows.append([])
            used = 0.0
        used += (gap if rows[-1] else 0.0) + w
        rows[-1].append((e, w))
    return rows


def _draw_key(ax: Axes, m: MatterCtx, rows: list[list[tuple[_KeyEntry, float]]], x0: float, x1: float, y_top: float,
              pt: float, transform: Transform | None = None) -> None:
    """Draw packed key rows centred between ``x0`` and ``x1`` (mm from the axes' lower left,
    via ``transform``; default data coordinates), first row's top at ``y_top``."""
    tr = transform if transform is not None else ax.transData
    dot = m.ms(4.0) * PT_TO_MM
    gap = 0.9 * pt * PT_TO_MM
    line = 1.3 * pt * PT_TO_MM
    edge = m.theme.ink if not m.dark else m.theme.muted
    for r, row in enumerate(rows):
        total = sum(w for _, w in row) + gap * (len(row) - 1)
        x = 0.5 * (x0 + x1) - 0.5 * total
        y = y_top - (r + 0.5) * line
        for e, w in row:
            ax.plot([x + 0.5 * dot], [y], marker="o", ms=m.ms(4.0), mfc=e.colour, mec=edge,
                    mew=m.lw(0.4), ls="none", zorder=9, clip_on=False, transform=tr)  # fmt: skip
            t = ax.text(x + dot + 0.35 * pt * PT_TO_MM, y, e.label, ha="left", va="center",
                        fontsize=pt, color=m.theme.ink, zorder=9, transform=tr)  # fmt: skip
            t._mintfig_heatmap_text = True  # type: ignore[attr-defined]
            x += w + gap


# --------------------------------------------------------------------------- #
# Crystal and molecule panels (pseudo-3D)
# --------------------------------------------------------------------------- #

#: Rendered structure images kept for re-layouts (mintfig lays a figure out more than once).
_RENDER_CACHE: OrderedDict[str, np.ndarray] = OrderedDict()
_RENDER_CACHE_BYTES = 192 * 2**20
#: Most pixels a structure raster may have; above it the resolution is lowered.
_MAX_RASTER_PX = 24_000_000


def _cached_render(key_parts: tuple[Any, ...], render: Callable[[], np.ndarray]) -> np.ndarray:
    h = hashlib.sha1()
    for part in key_parts:
        h.update(part.tobytes() if isinstance(part, np.ndarray) else repr(part).encode())
        h.update(b"\0")
    key = h.hexdigest()
    hit = _RENDER_CACHE.get(key)
    if hit is not None:
        _RENDER_CACHE.move_to_end(key)
        return hit
    img = render()
    img.flags.writeable = False
    _RENDER_CACHE[key] = img
    while sum(v.nbytes for v in _RENDER_CACHE.values()) > _RENDER_CACHE_BYTES and len(_RENDER_CACHE) > 1:
        _RENDER_CACHE.popitem(last=False)
    return img


def _raster_dpi(m: MatterCtx) -> float:
    """The resolution the target needs: the journal's combination-art dpi (screen: 2x)."""
    spec = getattr(m.ctx, "spec", None)
    if spec is None:
        return 300.0
    dpi = float(spec.dpi_combo)
    return 2.0 * dpi if spec.name == "screen" else dpi


@dataclass(frozen=True)
class _Scene:
    """Everything a structure panel draws, resolved at construction."""

    coords: np.ndarray
    tags: tuple[str, ...]
    bonds: tuple[tuple[Any, ...], ...]
    dashed: tuple[tuple[int, int, str | None], ...]
    faces: tuple[tuple[tuple[int, ...], str | None, float], ...]
    rings: tuple[tuple[tuple[int, ...], str | None, float], ...]
    pores: tuple[tuple[tuple[float, ...], float, str | None, float], ...]
    cell: np.ndarray | None  # outline drawn (None: no outline)
    axes_cell: np.ndarray | None  # cell vectors for the a, b, c triad (None: no triad)
    azim: float
    elev: float
    roll: float
    perspective: float
    style: str
    radius_scale: float
    bond_radius: float
    atom_colors: Mapping[str, str] | None
    ao: float
    shadow: float
    silhouette: float
    box_lines: tuple[str, ...]
    key: tuple[tuple[str, str], ...]  # (tag, label) of the in-panel key
    ground_shadow: bool
    outward_faces: bool  # derived polyhedra: faces ordered anticlockwise from outside


def _cell_edges(cell: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    corners = [i * cell[0] + j * cell[1] + k * cell[2] for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    pairs = ((0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7))
    return [(corners[a], corners[b]) for a, b in pairs]


def _tag_colour(tag: str, colours: Mapping[str, str] | None, dark: bool, *, style: str | None = None) -> str:
    c_dict = dict(colours) if colours else None
    base = element_color_radius(tag, c_dict, dark=dark, clay=style == "clay")[0]
    if style in LUMINOUS_STYLES:
        return to_hex(_starlight_rgb(tag, base, c_dict))
    return to_hex(base)


def _triad_layout(m: MatterCtx, rot: np.ndarray, cell: np.ndarray) -> tuple[list[tuple[np.ndarray, np.ndarray, str]], tuple[float, float, float, float]]:
    """Arms (tip, label position, name) about the origin in mm, and their bounding box."""
    pt = m.tick_pt
    em = pt * PT_TO_MM
    arm = 2.1 * em
    dirs = [(rot @ (v / np.linalg.norm(v)))[:2] for v in cell]
    arms: list[tuple[np.ndarray, np.ndarray, str]] = []
    for k, (d, name) in enumerate(zip(dirs, "abc")):
        length = float(np.hypot(*d))
        if length < 0.3:  # nearly along the line of sight: label beside the origin, away from the others
            others = [dirs[j] / max(float(np.hypot(*dirs[j])), 1e-6) for j in range(3) if j != k]
            away = -np.sum(others, axis=0)
            away = away / max(float(np.hypot(*away)), 1e-6)
            tip = d * arm
            lab = away * 0.9 * em
        else:
            tip = d * arm
            lab = tip + d / length * 0.75 * em
        arms.append((tip, lab, name))
    # Keep the three labels apart: a letter's box is about 1.2 em tall with descender room, so
    # centres closer than 1.3 em can touch when stacked (it showed at slide size).
    sep = 1.3 * em
    for _ in range(12):
        moved = False
        for i in range(3):
            for j in range(i + 1, 3):
                diff = arms[i][1] - arms[j][1]
                dist = float(np.hypot(*diff))
                if dist < sep:
                    push = (diff / dist if dist > 1e-6 else np.array([1.0, 0.0])) * 0.5 * (sep - dist)
                    arms[i] = (arms[i][0], arms[i][1] + push, arms[i][2])
                    arms[j] = (arms[j][0], arms[j][1] - push, arms[j][2])
                    moved = True
        if not moved:
            break
    half = 0.45 * em
    xs = [0.0] + [float(t[0]) for t, _, _ in arms] + [float(p[0]) + s * half for _, p, _ in arms for s in (-1, 1)]
    ys = [0.0] + [float(t[1]) for t, _, _ in arms] + [float(p[1]) + s * half for _, p, _ in arms for s in (-1, 1)]
    return arms, (min(xs), max(xs), min(ys), max(ys))


def _draw_scene(ax: Axes, m: MatterCtx, scene: _Scene) -> dict[str, Any]:
    """Lay out and draw a structure panel; returns what was drawn (for the audit)."""
    ax.set_facecolor(m.theme.background)
    ax.set_axis_off()
    m.refit(ax)
    w, h = m.axes_mm(ax)
    ax.set_xlim(0.0, w)
    ax.set_ylim(0.0, h)
    pad = 0.35 * m.label_pt * PT_TO_MM
    rot = rotation_matrix(scene.azim, scene.elev, scene.roll)
    radii = display_radii(scene.tags, scene.style, scene.radius_scale)  # type: ignore[arg-type]
    edges = _cell_edges(scene.cell) if scene.cell is not None else []
    extra = np.vstack([np.vstack(e) for e in edges]) if edges else None
    ex_w, ex_h = projected_extent(scene.coords, radii, rot, extra)

    # Text blocks and their sizes (mm).
    box_pt = m.annot_pt
    box_pad = 0.32 * box_pt * PT_TO_MM
    box_w = max((m.text_mm(line, box_pt) for line in scene.box_lines), default=0.0) + 2 * box_pad
    box_h = len(scene.box_lines) * 1.3 * box_pt * PT_TO_MM + 2 * box_pad
    has_box = bool(scene.box_lines)
    arms: list[tuple[np.ndarray, np.ndarray, str]] = []
    tri = (0.0, 0.0, 0.0, 0.0)
    if scene.axes_cell is not None:
        arms, tri = _triad_layout(m, rot, scene.axes_cell)
    tri_w, tri_h = (tri[1] - tri[0], tri[3] - tri[2]) if arms else (0.0, 0.0)
    key_pt = m.tick_pt
    entries = [_KeyEntry(label, _tag_colour(tag, scene.atom_colors, m.dark, style=scene.style)) for tag, label in scene.key]
    key_line = 1.3 * key_pt * PT_TO_MM

    def plan(with_box: bool, with_key: bool) -> tuple[float, dict[str, Any]] | None:
        best: tuple[float, dict[str, Any]] | None = None
        bw, bh = (box_w, box_h) if with_box else (0.0, 0.0)
        # A: box above, triad and key below.
        top = bh + pad if bh else 0.0
        side = tri_w + pad if arms else 0.0
        options = []
        if with_key and entries:
            rows = _key_rows(m, entries, w - side - 2 * pad, key_pt)
            if rows is not None and len(rows) <= 2:
                options.append(("A", top, max(tri_h, len(rows) * key_line) + pad, 0.0, rows, side))
            rows = _key_rows(m, entries, w - 2 * pad, key_pt)
            if rows is not None and len(rows) <= 2:
                options.append(("A", top, tri_h + len(rows) * key_line + 2 * pad, 0.0, rows, 0.0))
        else:
            options.append(("A", top, (tri_h + pad) if arms else 0.0, 0.0, None, 0.0))
        # B: box and triad in a left column, key under the structure.
        left = max(bw, tri_w) + pad if (bw or arms) else 0.0
        if bh + tri_h + 2 * pad <= h:
            if with_key and entries:
                rows = _key_rows(m, entries, w - left - pad, key_pt)
                if rows is not None and len(rows) <= 2:
                    options.append(("B", 0.0, len(rows) * key_line + pad, left, rows, left))
            else:
                options.append(("B", 0.0, 0.0, left, None, 0.0))
        for name, top_mm, bottom_mm, left_mm, rows, key_x0 in options:
            rw, rh = w - left_mm, h - top_mm - bottom_mm
            if rw < 0.25 * w or rh < 0.25 * h:
                continue
            score = min(rw / ex_w, rh / ex_h)
            item = {"mode": name, "rect": (left_mm, bottom_mm, w, h - top_mm), "rows": rows, "key_x0": key_x0,
                    "box": with_box, "bottom": bottom_mm}  # fmt: skip
            if best is None or score > best[0]:
                best = (score, item)
        return best

    full = min(w / ex_w, h / ex_h)
    chosen = plan(True, True)
    if chosen is None or chosen[0] < 0.55 * full:
        alt = plan(True, False)  # the key is also in the measure line
        if alt is not None and (chosen is None or alt[0] > 1.15 * chosen[0]):
            chosen = alt
    if chosen is None or chosen[0] < 0.55 * full:
        alt = plan(False, False)  # the formula is also in the title and facts
        if alt is not None and (chosen is None or alt[0] > 1.15 * chosen[0]):
            chosen = alt
    layout = chosen[1] if chosen is not None else {"mode": "A", "rect": (0.0, 0.0, w, h), "rows": None, "key_x0": 0.0, "box": False, "bottom": 0.0}

    # Raster at the target's resolution, with strokes sized from the context.
    x0, y0, x1, y1 = layout["rect"]
    dpi = _raster_dpi(m)
    px_w, px_h = (x1 - x0) / 25.4 * dpi, (y1 - y0) / 25.4 * dpi
    if px_w * px_h > _MAX_RASTER_PX:
        shrink = math.sqrt(_MAX_RASTER_PX / (px_w * px_h))
        dpi, px_w, px_h = dpi * shrink, px_w * shrink, px_h * shrink
    size = (max(16, round(px_w)), max(16, round(px_h)))
    ss = 2 if dpi < 400 else 1
    px_per_pt = dpi / 72.0
    margin = min(0.08, 0.9 / max(min(x1 - x0, y1 - y0), 1e-6))
    strokes = {
        "silhouette_px": m.lw(0.4) * px_per_pt / 0.7,
        "edge_px": m.lw(0.35) * px_per_pt,
        "cell_px": m.lw(0.4) * px_per_pt,
        "dash_px": (m.lw(0.9) * px_per_pt, 2.6 * m.scale * px_per_pt, 1.8 * m.scale * px_per_pt),
        "min_bond_px": 0.5 * m.lw(0.7) * px_per_pt,
    }
    bg, ink = m.theme.background, m.theme.ink
    accent = m.accent(0)
    faces = [(list(f), c or accent, a) for f, c, a in scene.faces]
    rings = [(list(r), c or accent, a) for r, c, a in scene.rings]
    pores = [(list(p), r, c or "#E5A632", a) for p, r, c, a in scene.pores]

    def _render() -> np.ndarray:
        img, _ = render_structure_3d(
            scene.coords, scene.tags, bonds=scene.bonds, dashed_bonds=scene.dashed, polyhedra=faces,
            ring_fills=rings, pore_spheres=pores, cell_edges=edges, azim=scene.azim, elev=scene.elev,
            roll=scene.roll, perspective=scene.perspective, style=scene.style,  # type: ignore[arg-type]
            radius_scale=scene.radius_scale, bond_radius=scene.bond_radius, dual_color_bonds=True,
            atom_colors=dict(scene.atom_colors) if scene.atom_colors else None, bg_hex=bg, ink_hex=ink,
            dark=m.dark, ao_strength=scene.ao, shadow_strength=scene.shadow,
            silhouette_strength=scene.silhouette, ground_shadow=scene.ground_shadow, size_px=size,
            supersample=ss, margin=margin, outward_faces=scene.outward_faces, **strokes,
        )  # fmt: skip
        return img

    key = (scene.coords, scene.tags, scene.bonds, scene.dashed, faces, rings, pores, scene.azim, scene.elev,
           scene.roll, scene.perspective, scene.style, scene.radius_scale, scene.bond_radius,
           sorted((scene.atom_colors or {}).items()), scene.ao, scene.shadow, scene.silhouette,
           scene.ground_shadow, scene.outward_faces, scene.cell, scene.axes_cell, bg, ink, m.dark, size, ss, margin, sorted(strokes.items()))  # fmt: skip
    img = _cached_render(key, _render)
    ax.imshow(img, extent=(x0, x1, y0, y1), origin="upper", interpolation="antialiased", zorder=1)
    ax.set_xlim(0.0, w)
    ax.set_ylim(0.0, h)
    ax.set_aspect("auto")

    if layout["box"] and has_box:
        t = ax.text(pad + box_pad, h - pad - box_pad, "\n".join(scene.box_lines), ha="left", va="top",
                    fontsize=box_pt, color=ink, linespacing=1.3, zorder=10,
                    bbox={"boxstyle": f"round,pad={0.32:.2f}", "facecolor": bg, "edgecolor": m.theme.grid,
                          "linewidth": m.lw(0.6), "alpha": 0.94})  # fmt: skip
        t._mintfig_heatmap_text = True  # type: ignore[attr-defined]
    if arms:
        origin = np.array([pad - tri[0], pad - tri[2]])
        muted = m.theme.muted
        for tip, lab, name in arms:
            if float(np.hypot(*tip)) > 0.15 * m.tick_pt * PT_TO_MM:
                ax.annotate("", xy=tuple(origin + tip), xytext=tuple(origin), xycoords="data",
                            arrowprops={"arrowstyle": "-|>", "color": muted, "lw": m.lw(0.6),
                                        "shrinkA": 0, "shrinkB": 0, "mutation_scale": 0.8 * m.tick_pt},
                            zorder=10)  # fmt: skip
            t = ax.text(*(origin + lab), name, ha="center", va="center", fontsize=m.tick_pt,
                        fontstyle="italic", color=ink, zorder=11)  # fmt: skip
            t._mintfig_heatmap_text = True  # type: ignore[attr-defined]
    if layout["rows"]:
        kx0 = layout["key_x0"] + pad
        _draw_key(ax, m, layout["rows"], kx0, w - pad, layout["bottom"] - 0.5 * pad, key_pt)
    return {"layout": layout["mode"], "key_drawn": bool(layout["rows"]), "box_drawn": bool(layout["box"] and has_box),
            "raster_px": size, "raster_dpi": round(dpi, 1), "supersample": ss}  # fmt: skip


def _check_index_list(value: Any, name: str, n: int, *, width: tuple[int, ...]) -> list[tuple[Any, ...]]:
    """Validate a list of index tuples (``width`` gives the allowed tuple lengths)."""
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Iterable):
        fail(f"{name} must be a list of tuples, got {type(value).__name__}.", f"Pass {name}=[(i, j), ...] with atom indices.")
    out: list[tuple[Any, ...]] = []
    for k, item in enumerate(value):
        if isinstance(item, (str, bytes)) or not isinstance(item, Sequence) or len(item) not in width:
            fail(f"{name}[{k}] = {item!r} has the wrong shape.", f"Each entry of {name}= is a tuple of {' or '.join(map(str, width))} values.")
        for idx in item[:2]:
            if isinstance(idx, bool) or not isinstance(idx, (int, np.integer)) or not 0 <= int(idx) < n:
                fail(f"{name}[{k}] refers to atom {idx!r}, outside 0-{n - 1}.", f"Use atom indices 0-{n - 1} in {name}=.")
        out.append((int(item[0]), int(item[1]), *item[2:]))
    return out


def _check_groups(value: Any, name: str, n: int) -> list[tuple[tuple[int, ...], str | None, float]]:
    """``[(indices, colour or None, alpha), ...]`` (polyhedron faces, ring fills)."""
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Iterable):
        fail(f"{name} must be a list of (indices, colour, alpha), got {type(value).__name__}.", f"Pass {name}=[([i, j, k], None, 0.4), ...].")
    out = []
    for k, item in enumerate(value):
        if isinstance(item, (str, bytes)) or not isinstance(item, Sequence) or len(item) != 3:
            fail(f"{name}[{k}] must be (indices, colour, alpha), got {item!r}.", f"Pass {name}=[([i, j, k], None, 0.4), ...].")
        idx, colour, alpha = item
        if isinstance(idx, (str, bytes)) or not isinstance(idx, Iterable):
            fail(f"{name}[{k}] indices must be a list of atom indices.", f"Pass {name}=[([i, j, k], None, 0.4), ...].")
        ids = tuple(int(i) for i in idx)
        if len(ids) < 3 or any(not 0 <= i < n for i in ids):
            fail(f"{name}[{k}] needs at least 3 atom indices in 0-{n - 1}, got {list(ids)}.", "Give each face or ring as three or more atom indices.")
        if colour is not None and not isinstance(colour, str):
            fail(f"{name}[{k}] colour must be a colour string or None.", "Pass a hex colour such as '#1D7A8A', or None for the theme accent.")
        out.append((ids, colour, as_float(alpha, f"{name}[{k}] alpha", minimum=0.0, maximum=1.0)))
    return out


def _check_pores(value: Any) -> list[tuple[tuple[float, ...], float, str | None, float]]:
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Iterable):
        fail("pore_spheres must be a list of (centre, radius, colour, alpha).", "Pass pore_spheres=[([x, y, z], 4.5, None, 0.8)].")
    out = []
    for k, item in enumerate(value):
        if isinstance(item, (str, bytes)) or not isinstance(item, Sequence) or len(item) != 4:
            fail(f"pore_spheres[{k}] must be (centre, radius, colour, alpha).", "Pass pore_spheres=[([x, y, z], 4.5, None, 0.8)].")
        centre = as_1d(item[0], f"pore_spheres[{k}] centre", min_len=3)
        if len(centre) != 3:
            fail(f"pore_spheres[{k}] centre must be (x, y, z).", "Give the pore centre in Å as three numbers.")
        out.append((tuple(float(c) for c in centre), as_float(item[1], f"pore_spheres[{k}] radius", positive=True),
                    item[2] if isinstance(item[2], str) else None,
                    as_float(item[3], f"pore_spheres[{k}] alpha", minimum=0.0, maximum=1.0)))  # fmt: skip
    return out


def _check_colours(value: Any) -> dict[str, str] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping) or not all(isinstance(k, str) and isinstance(v, str) for k, v in value.items()):
        fail("atom_colors must map symbols to colours, e.g. {'Co': '#1D7A8A'}.", "Pass atom_colors= as a dict of colour strings.")
    for k, v in value.items():
        try:
            to_rgb(v)
        except ValueError:
            fail(f"atom_colors[{k!r}] = {v!r} is not a colour.", "Use hex colours such as '#1D7A8A' or Matplotlib colour names.")
    return dict(value)


def _check_legend(value: Any) -> list[tuple[str, str]] | None:
    if value is None:
        return None
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Iterable):
        fail("legend_items must be a list of (symbol, label) pairs.", "Pass legend_items=[('Co', 'CoO6 octahedra'), ...] or [] for none.")
    out = []
    for k, item in enumerate(value):
        if isinstance(item, (str, bytes)) or not isinstance(item, Sequence) or len(item) != 2 or not all(isinstance(x, str) for x in item):
            fail(f"legend_items[{k}] must be a (symbol, label) pair of strings, got {item!r}.", "Pass legend_items=[('Co', 'CoO6 octahedra'), ...].")
        out.append((item[0], item[1]))
    return out


def _check_text(value: Any, name: str) -> str | None:
    if value is not None and not isinstance(value, str):
        fail(f"{name} must be text, got {type(value).__name__}.", f"Pass {name}= as a string.")
    return value


def _expand_structure(value: Any) -> dict[str, Any]:
    """Arguments for :func:`crystal` / :func:`molecule3d` from a ``Structure`` or a file."""
    from .io import Structure as _Structure

    st = load_dataset(value, _Structure, "coords")
    out: dict[str, Any] = {"coords": np.asarray(st.cart), "symbols": list(st.symbols)}
    if st.cell is not None:
        out["cell"] = np.asarray(st.cell)
    if st.spacegroup is not None and st.spacegroup.symbol:
        out["spacegroup"] = str(st.spacegroup.symbol)
    return out


def _example_crystal() -> dict[str, Any]:
    """Cubic perovskite SrTiO3 (Pm-3m), a = 3.9051 Å: the room-temperature value used for the
    SrTiO3.cif fixture (see the note there). One cell; everything else is derived."""
    a = 3.9051
    return {
        "coords": [[0.0, 0.0, 0.0], [a / 2, a / 2, a / 2], [a / 2, a / 2, 0.0], [a / 2, 0.0, a / 2], [0.0, a / 2, a / 2]],
        "symbols": ["Sr", "Ti", "O", "O", "O"],
        "cell": [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]],
        "spacegroup": "Pm-3m",
    }


def _example_molecule3d() -> dict[str, Any]:
    """Idealised benzene (D6h; C-C 1.39 Å, C-H 1.09 Å), synthetic, as in the benzene.xyz fixture."""
    coords, symbols = [], []
    for k in range(6):
        t = math.radians(60.0 * k + 30.0)
        coords.append([round(1.39 * math.cos(t), 4), round(1.39 * math.sin(t), 4), 0.0])
        symbols.append("C")
    for k in range(6):
        t = math.radians(60.0 * k + 30.0)
        coords.append([round(2.48 * math.cos(t), 4), round(2.48 * math.sin(t), 4), 0.0])
        symbols.append("H")
    return {"coords": coords, "symbols": symbols, "title": "Benzene, a planar aromatic ring"}


def _structure_panel(
    kind: str,
    coords: Any,
    symbols: Any,
    *,
    cell: Any,
    spacegroup: str | None,
    bonds: Any,
    dashed_bonds: Any,
    polyhedra: Any,
    ring_fills: Any,
    pore_spheres: Any,
    azim: float | None,
    elev: float | None,
    roll: float | None,
    perspective: float,
    render_style: str,
    radius_scale: float,
    bond_radius: float,
    atom_colors: Any,
    ao_strength: float,
    shadow_strength: float,
    silhouette_strength: float,
    show_cell: bool,
    show_axes: bool,
    formula_box: str | None,
    legend_items: Any,
    title: str | None,
    height_mm: float,
    boundary: bool | None,
    supercell_reps: Any,
    zone_axis: Any,
    legacy_default_view: tuple[float, float],
) -> Any:
    """The shared builder behind :func:`crystal` and :func:`molecule3d`."""
    pts = as_2d(coords, "coords", min_shape=(1, 3))
    if pts.shape[1] != 3:
        fail(f"coords must have three columns (x, y, z in Å), got shape {tuple(pts.shape)}.", "Pass one [x, y, z] row per atom.")
    tags, elements = _element_tags(symbols, "symbols")
    same_length(coords=pts, symbols=tags)
    cell_mat = _cell_matrix(cell)
    sg = _check_text(spacegroup, "spacegroup")
    _check_text(title, "title")
    _check_text(formula_box, "formula_box")
    style = one_of(render_style, "render_style", ALL_RENDER_STYLES)
    rscale = as_float(radius_scale, "radius_scale", positive=True)
    brad = as_float(bond_radius, "bond_radius", minimum=0.0)
    rl = as_float(roll, "roll") if roll is not None else None
    persp = as_float(perspective, "perspective", minimum=0.0, maximum=0.9)
    ao = as_float(ao_strength, "ao_strength", minimum=0.0, maximum=1.0)
    sh = as_float(shadow_strength, "shadow_strength", minimum=0.0, maximum=1.0)
    sil = as_float(silhouette_strength, "silhouette_strength", minimum=0.0, maximum=1.0)
    height = as_float(height_mm, "height_mm", positive=True)
    colours = _check_colours(atom_colors)
    legend = _check_legend(legend_items)

    # ---- what was given explicitly, and whether the drawing is derived from one cell --------
    face_mode = polyhedra is not None and not isinstance(polyhedra, (str, bool)) and any(
        isinstance(p, Sequence) and not isinstance(p, str) for p in polyhedra
    )
    centres: list[str] | None = None
    draw_polys = True
    if polyhedra is False or (polyhedra is not None and not face_mode and not isinstance(polyhedra, str) and len(list(polyhedra)) == 0):
        draw_polys = False
    elif isinstance(polyhedra, str):
        centres = [polyhedra]
    elif polyhedra is not None and not face_mode:
        centres = list(polyhedra)
        if not all(isinstance(c, str) for c in centres):
            fail("polyhedra must be element symbols of the centres, or a list of (face indices, colour, alpha).",
                 "Pass polyhedra='Co' or ['Ti'], polyhedra=[] for none, or omit it to derive them.")  # fmt: skip
    if centres is not None:
        bad = [c for c in centres if c not in elements]
        if bad:
            fail(f"polyhedra centre(s) {', '.join(bad)} are not in the structure.", f"Use element symbols present in symbols= ({', '.join(sorted(set(elements)))}).")
    index_lists = face_mode or any(v is not None and len(v) > 0 for v in (bonds, dashed_bonds, ring_fills))
    if boundary is None:
        boundary = cell_mat is not None and not index_lists
    elif not isinstance(boundary, bool):
        fail("boundary must be True, False or None.", "Pass boundary=True to complete the unit cell, False to draw coords as given.")
    if boundary and cell_mat is None:
        fail("boundary=True needs a cell.", "Pass cell= (the lattice vectors), or boundary=False.")
    if boundary and index_lists:
        fail("bonds, dashed_bonds, ring_fills and polyhedron faces index the atoms as passed, "
             "but boundary=True adds atoms on the cell faces.",
             "Pass boundary=False to draw coords exactly as given, or drop the index lists and let them be derived.")  # fmt: skip
    if zone_axis is not None and (azim is not None or elev is not None):
        fail("zone_axis and azim/elev both set the view.", "Pass either zone_axis='[001]' or azim= and elev=.")
    if zone_axis is not None and cell_mat is None:
        fail("zone_axis needs a cell to define [uvw].", "Pass cell=, or set the view with azim= and elev=.")

    # ---- the structure the facts describe -------------------------------------------------
    uc: Structure | None = _wrap_unique(elements, pts, cell_mat) if cell_mat is not None else None
    drawn_tags = list(tags)
    drawn_pts = pts
    reps = (1, 1, 1)
    ds = None
    if boundary and uc is not None:
        tag_of = {}
        uc_full = uc
        # Colour tags follow their site (wrapping keeps first occurrence order).
        frac_in = np.linalg.solve(cell_mat.T, pts.T).T
        frac_in -= np.floor(frac_in + 1e-6)
        for k, f in enumerate(uc_full.frac):
            d = frac_in - f
            d -= np.round(d)
            j = int(np.argmin(np.linalg.norm(d @ cell_mat, axis=1)))
            tag_of[k] = tags[j]
        work = uc_full
        site_tags = [tag_of[k] for k in range(len(uc_full))]
        if supercell_reps is not None:
            try:
                reps = tuple(int(r) for r in supercell_reps)
            except (TypeError, ValueError):
                fail(f"supercell={supercell_reps!r} is not three integers.", "Pass supercell=(3, 3, 1), or omit it.")
            if len(reps) != 3 or min(reps) < 1:
                fail(f"supercell={supercell_reps!r} must be three positive integers.", "Pass supercell=(3, 3, 1).")
        else:
            lengths = np.linalg.norm(cell_mat, axis=1)
            longest = float(lengths.max())
            reps = tuple(int(min(3, max(1, round(longest / L)))) if longest / L >= 1.5 else 1 for L in lengths)
            if len(work) * int(np.prod(reps)) > 600:
                reps = (1, 1, 1)
        if reps != (1, 1, 1):
            work = supercell(work, reps)
            site_tags = site_tags * int(np.prod(reps))
        polys_c = find_polyhedra(work, centers=centres) if draw_polys else ()
        if polys_c and polyhedra is None and _space_filling(find_polyhedra(uc_full)):
            polys_c = ()  # rock-salt-like packing: every ligand in five or more polyhedra
            draw_polys = False
        ds = complete_boundary(work, polyhedra=polys_c, bonds=guess_bonds(work))
        drawn_pts = np.asarray(ds.structure.cart)
        drawn_tags = [site_tags[s] for s in ds.site]
    elif supercell_reps is not None:
        fail("supercell= needs boundary completion from one cell.", "Pass a cell (or a structure file) without index lists, or drop supercell=.")

    drawn_el = [_element_symbol(t.split("_", 1)[0]) or "X" for t in drawn_tags]
    nd = len(drawn_tags)
    has_anions = any(e in ANIONS for e in drawn_el)

    # ---- bonds and polyhedra to draw --------------------------------------------------------
    poly_draw: list[Any] = []  # Polyhedron objects indexing the drawn atoms
    if ds is not None:
        poly_draw = list(ds.polyhedra)
        pair_list = [tuple(int(v) for v in b) for b in ds.bonds]
        pair_kinds = list(ds.bond_kinds)
    else:
        if (not face_mode) and draw_polys and (cell_mat is not None or centres is not None):
            cluster = Structure(symbols=tuple(drawn_el), cart=drawn_pts)
            poly_draw = list(find_polyhedra(cluster, centers=centres))
        if bonds is None:
            cluster = Structure(symbols=tuple(drawn_el), cart=drawn_pts)
            gb = guess_bonds(cluster, cation_cation=False if (cell_mat is not None and has_anions) else None)
            pair_list = [tuple(int(v) for v in p) for p in gb.pairs]
            pair_kinds = list(gb.kinds)
        else:
            pair_list, pair_kinds = [], []
    face_list: list[tuple[tuple[int, ...], str | None, float]] = []
    if face_mode:
        face_list = _check_groups(polyhedra, "polyhedra", nd)
    else:
        for p in poly_draw:
            lig = list(p.ligands)
            colour = _tag_colour(drawn_tags[p.center], colours, False)
            for f in _hull_faces(drawn_pts[lig]):
                face_list.append((tuple(lig[k] for k in f), colour, 0.42))
    if bonds is not None:
        bond_list = [tuple(b) for b in _check_index_list(bonds, "bonds", nd, width=(2, 3))]
        bonds_mode = "supplied"
    else:
        inside = {(min(p.center, j), max(p.center, j)) for p in poly_draw for j in p.ligands}
        if poly_draw:  # polyhedral: centres sit inside their glass; ionic contacts get no stick
            bond_list = [(i, j) for (i, j), k in zip(pair_list, pair_kinds) if (min(i, j), max(i, j)) not in inside and k == "covalent"]
        else:
            bond_list = [(i, j) for i, j in pair_list]
        bonds_mode = "derived"
    dashed = [(int(i), int(j), c if isinstance(c, str) else None) for i, j, c in _check_index_list(dashed_bonds or [], "dashed_bonds", nd, width=(3,))]
    rings = _check_groups(ring_fills or [], "ring_fills", nd)
    pores = _check_pores(pore_spheres or [])

    # ---- view --------------------------------------------------------------------------------
    zone: tuple[tuple[int, int, int], float] | None = None
    if zone_axis is not None and cell_mat is not None:
        uvw = _parse_uvw(zone_axis)
        az, el = _angles_toward(np.asarray(uvw, dtype=float) @ cell_mat)
        zone = (uvw, 0.0)
        view_method = "zone axis given"
    elif azim is None and elev is None:
        if uc is not None:
            view = _crystal_view(work.cell if ds is not None else cell_mat, drawn_pts, drawn_tags, style, rscale,
                                 [p.center for p in poly_draw])  # fmt: skip
            az, el = view.azim, view.elev
            uvw = view.zone_axis or (0, 0, 1)
            if ds is not None and reps != (1, 1, 1):  # chosen in the supercell's basis: say it in the cell's
                uvw = tuple(u * r for u, r in zip(uvw, reps, strict=True))
                uvw = tuple(u // math.gcd(*uvw) for u in uvw)
            zone = (uvw, view.offset_deg)  # type: ignore[assignment]
            view_method = "least-occluded low-index zone axis, tilted"
        elif nd >= 1:
            az, el = best_view(Structure(symbols=tuple(drawn_el), cart=drawn_pts))
            view_method = "normal to the best-fit molecular plane"
        else:
            az, el = legacy_default_view
            view_method = "default"
    else:
        az = as_float(azim, "azim") if azim is not None else legacy_default_view[0]
        el = as_float(elev, "elev") if elev is not None else legacy_default_view[1]
        view_method = "given"
    if zone is None and cell_mat is not None:
        zone = nearest_zone_axis(cell_mat, az, el, 20.0)
    if rl is None:
        rl = _auto_roll(az, el, cell_mat, drawn_pts) if view_method != "given" else 0.0

    # ---- facts -------------------------------------------------------------------------------
    fact_list: list[Fact] = []
    if uc is not None:
        formula = reduced_formula(uc)
        formula_method = "reduced, from one cell's atoms"
    else:
        formula = _formula(elements, None, reduce=False)
        formula_method = "from the atoms drawn"
    fact_list.append(Fact("formula", formula, method=formula_method, text=f"Formula {formula} ({formula_method})"))
    if sg:
        fact_list.append(Fact("space_group", sg, method="as given with the structure", provenance="supplied",
                              text=f"Space group {sg} (as given with the structure)"))  # fmt: skip
    species = sorted(set(elements), key=lambda s: (_chi(s), ELEMENT_Z[s]))
    fact_list.append(Fact("species", len(species), text=f"{len(species)} species: {', '.join(species)}"))
    if uc is not None:
        fact_list.append(Fact("atoms_per_cell", len(uc), text=f"{len(uc)} atoms per cell"))
        cp = _cell_parameters(cell_mat)
        for q, key_, unit in (("cell_a", "a", "Å"), ("cell_b", "b", "Å"), ("cell_c", "c", "Å"),
                              ("cell_alpha", "alpha", "°"), ("cell_beta", "beta", "°"), ("cell_gamma", "gamma", "°")):  # fmt: skip
            fact_list.append(Fact(q, round(cp[key_], 4), unit, method="from the cell vectors"))
        fact_list.append(Fact("cell_volume", round(cp["volume"], 3), "Å³", method="|det(cell)|"))
    else:
        mass = _molar_mass(elements)
        if mass is not None:
            fact_list.append(Fact("molar_mass", round(mass, 2), "g/mol", method="IUPAC 2021 standard atomic weights"))
    fact_list.append(Fact("atoms_drawn", nd, text=f"{nd} atoms drawn"))
    if uc is not None:
        fact_polys = find_polyhedra(uc, centers=centres)
        fact_src = uc
    else:
        fact_polys = tuple(poly_draw)
        fact_src = Structure(symbols=tuple(drawn_el), cart=drawn_pts)
    groups: dict[tuple[str, str, int, str], list[Any]] = {}
    for p in fact_polys:
        lig = "".join(sorted({fact_src.symbols[j] for j in p.ligands}))
        groups.setdefault((fact_src.symbols[p.center], lig, p.coordination, p.shape), []).append(p)
    poly_summary = []
    for (centre, lig, cn, shape), plist in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        dist = float(np.mean(np.concatenate([np.asarray(p.distances) for p in plist])))
        unit_name = f"{centre}{lig}{cn}" if len(lig) <= 2 else f"{centre}({lig}){cn}"
        where = "per cell" if uc is not None else "drawn"
        fact_list.append(Fact("coordination_number", cn, item=centre, method=f"{shape}, {len(plist)} {where}",
                              text=f"{unit_name} {shape}: {centre} coordination {cn}, {len(plist)} {where}"))  # fmt: skip
        fact_list.append(Fact("polyhedron_shape", shape, item=unit_name, method="ligand-angle match to ideal polyhedra"))
        fact_list.append(Fact("mean_bond_length", round(dist, 3), "Å", item=f"{centre}–{lig}",
                              method=f"mean centre–ligand distance over {sum(len(p.distances) for p in plist)} bonds"))  # fmt: skip
        poly_summary.append({"center": centre, "ligands": lig, "coordination": cn, "shape": shape, "count": len(plist),
                             "mean_distance": dist, "name": unit_name,
                             "distortion_deg": float(np.nanmean([p.distortion for p in plist]))})  # fmt: skip

    # ---- the in-panel box and key ------------------------------------------------------------
    drawn_species = sorted({t for t in drawn_tags}, key=lambda t: (_chi(_element_symbol(t.split("_", 1)[0]) or "X"), t))
    if formula_box is None:
        # A crystal drawn without a cell is a cluster: its atom count is not a compound formula.
        box_lines = [chem(formula, "mathtext")] if (uc is not None or kind == "molecule3d") else []
        if sg:
            box_lines.append(space_group(sg, "mathtext"))
    else:
        box_lines = [chem(line, "mathtext") for line in formula_box.split("\n") if line.strip()]
    if legend is None:
        key_items = [(t, t.split("_", 1)[0] if "_" not in t else t.replace("_", " ")) for t in drawn_species] if len(drawn_species) > 1 else []
    else:
        key_items = legend
    key_items = [(t, chem(lbl, "mathtext")) for t, lbl in key_items]

    # ---- header: what is shown and how it is encoded -----------------------------------------
    def word(tag: str) -> str:
        if colours and tag in colours:
            return _colour_word(colours[tag])
        if style == "clay":
            return "grey clay"
        return _FIXED_COLOUR_WORDS.get(tag) or _colour_word(_tag_colour(tag, None, False))

    # Headers draw Unicode subscripts (P4₂/mnm) but not a combining overbar, so a
    # rotoinversion stays in its ASCII form there (Pm-3m).
    sg_uni = space_group(sg, "unicode") if sg else ""
    shown_sg = f" ({sg_uni if chr(0x304) not in sg_uni else space_group(sg, 'plain')})" if sg else ""
    if kind == "crystal" and ds is not None:
        what = f"{formula}{shown_sg} unit cell" if reps == (1, 1, 1) else f"{formula}{shown_sg}, {reps[0]} × {reps[1]} × {reps[2]} cells"
    elif kind == "crystal":
        what = f"{formula}{shown_sg}, {nd} atoms"
    else:
        what = f"{formula}" + (", space-filling" if style == "cpk" else ", ball-and-stick")
    if zone is not None:
        what += f" viewed along {_fmt_uvw(zone[0])}" if zone[1] < 0.5 else f" viewed {zone[1]:.0f}° from {_fmt_uvw(zone[0])}"
    elif view_method.startswith("normal") and nd >= 3:
        sv = np.linalg.svd(drawn_pts - drawn_pts.mean(axis=0), compute_uv=False)
        if sv[-1] < 0.15 * sv[0]:  # planar enough for "face-on" to mean something
            what += " viewed face-on"
    parts = [what]
    if face_list:
        drawn_centres = {drawn_el[p.center] for p in poly_draw} if not face_mode else {s_["center"] for s_ in poly_summary}
        names = [_poly_phrase(s_["name"], s_["shape"]) for s_ in poly_summary if s_["center"] in drawn_centres]
        parts.append(", ".join(names) + " shaded" if names else "coordination polyhedra shaded")
    legend_words = [f"{t.replace('_', ' ')} {word(t)}" for t in drawn_species]
    if legend is not None and legend:
        legend_words = [f"{lbl} {word(t)}" for t, lbl in legend]
    if legend_words:
        parts.append(", ".join(legend_words))
    extras = []
    if dashed:
        extras.append("dashed: non-covalent contacts")
    if pores:
        extras.append("translucent sphere: pore")
    if show_cell and cell_mat is not None:
        extras.append("unit cell outlined")
    parts.extend(extras)
    note = "; ".join(parts)

    scene = _Scene(
        coords=drawn_pts, tags=tuple(drawn_tags), bonds=tuple(bond_list), dashed=tuple(dashed),
        faces=tuple(face_list), rings=tuple(rings), pores=tuple(pores),
        cell=cell_mat if (show_cell and cell_mat is not None) else None,
        axes_cell=cell_mat if show_axes else None, azim=float(az), elev=float(el), roll=rl,
        perspective=persp, style=style, radius_scale=rscale, bond_radius=brad, atom_colors=colours,
        ao=ao, shadow=sh, silhouette=sil, box_lines=tuple(box_lines), key=tuple(key_items),
        ground_shadow=cell_mat is None, outward_faces=not face_mode,
    )  # fmt: skip
    data: dict[str, Any] = {
        "symbols": list(drawn_tags),
        "coords": drawn_pts,
        "cell": cell_mat,
        "bonds": [tuple(b[:2]) for b in bond_list],
        "bond_orders": [float(b[2]) if len(b) > 2 else 1.0 for b in bond_list],
        "bonds_mode": bonds_mode,
        "dashed_bonds": [(i, j) for i, j, _ in dashed],
        "polyhedra": [{"center": int(p.center), "ligands": [int(j) for j in p.ligands], "coordination": int(p.coordination),
                       "shape": p.shape, "mean_distance": float(np.mean(p.distances))} for p in poly_draw],
        "polyhedron_faces": len(face_list),
        "polyhedra_summary": poly_summary,
        "formula": formula,
        "spacegroup": sg,
        "unit_cell": {"symbols": list(uc.symbols), "coords": np.asarray(uc.cart)} if uc is not None else None,
        "supercell": reps,
        "boundary_completed": ds is not None,
        "view": {"azim": float(az), "elev": float(el), "roll": rl, "method": view_method,
                 "zone_axis": list(zone[0]) if zone else None, "zone_axis_offset_deg": round(zone[1], 2) if zone else None},
        "render_style": style,
        "render": {},  # filled at draw time: layout, raster size and dpi, whether the key fitted
    }
    describe = ("Crystal structure" if kind == "crystal" else "Molecular structure") + f" of {formula} ({nd} atoms)"
    default_title = f"Crystal structure of {formula}" if kind == "crystal" else f"Structure of {formula}"

    def _draw(ax: Axes, m: MatterCtx) -> None:
        data["render"].update(_draw_scene(ax, m, scene))

    return matter_panel(kind, _draw, title=title or default_title, height_mm=height, describe=describe,
                        facts=fact_list, measure_note=note, data=data)  # fmt: skip


def _space_filling(polys: Sequence[Any]) -> bool:
    """True when polyhedra share each ligand five or more times on average (rock salt: six),
    so drawn as glass they would bury the structure; ball-and-stick reads better."""
    uses: dict[int, int] = {}
    for p in polys:
        for j in p.ligands:
            uses[j] = uses.get(j, 0) + 1
    return bool(uses) and sum(uses.values()) / len(uses) >= 5.0


def _auto_roll(azim: float, elev: float, cell: np.ndarray | None, coords: np.ndarray) -> float:
    """In-plane rotation for a derived view: c up for a crystal (when c is not along the line
    of sight), the long axis of the projected atoms horizontal for a molecule."""
    rot = rotation_matrix(azim, elev, 0.0)
    if cell is not None:
        pc = rot @ (cell[2] / np.linalg.norm(cell[2]))
        if math.hypot(pc[0], pc[1]) < 0.3:
            return 0.0
        return round((90.0 - math.degrees(math.atan2(pc[1], pc[0]))) % 360.0, 2)
    xy = (coords @ rot.T)[:, :2]
    if len(xy) < 3:
        return 0.0
    xy = xy - xy.mean(axis=0)
    major = np.linalg.svd(xy, full_matrices=False)[2][0]
    return round((-math.degrees(math.atan2(major[1], major[0]))) % 180.0, 2)


def _poly_phrase(name: str, shape: str) -> str:
    """How the measure line names shaded polyhedra: "CoO6 octahedra", but a shape that is an
    adjective reads before the unit: "square-planar FeN4 units", "trigonal-planar BO3 units"."""
    if shape.endswith(("planar", "linear", "bent", "shaped", "saw", "-coordinate")):
        return f"{shape.replace(' ', '-')} {name} units"
    return f"{name} {_plural(shape)}"


def _plural(shape: str) -> str:
    """octahedron -> octahedra, tetrahedron -> tetrahedra, trigonal prism -> trigonal prisms."""
    if shape.endswith("hedron"):
        return shape[:-2] + "a"
    return shape if shape.endswith(("s", "-coordinate")) else shape + "s"


@matter_kind("crystal", positional=("coords", "symbols"), example=_example_crystal, expand=_expand_structure)
def crystal(
    coords: Sequence[Sequence[float]],
    symbols: Sequence[str],
    *,
    cell: Sequence[Sequence[float]] | None = None,
    bonds: Sequence[tuple[int, int] | tuple[int, int, float]] | None = None,
    dashed_bonds: Sequence[tuple[int, int, str | None]] = (),
    polyhedra: Sequence[tuple[Sequence[int], str | None, float]] | Sequence[str] | str | bool | None = None,
    ring_fills: Sequence[tuple[Sequence[int], str | None, float]] = (),
    pore_spheres: Sequence[tuple[Sequence[float], float, str | None, float]] = (),
    azim: float | None = None,
    elev: float | None = None,
    roll: float | None = None,
    perspective: float = 0.0,
    render_style: RenderStyle | None = None,
    radius_scale: float = 0.60,
    bond_radius: float = 0.115,
    atom_colors: dict[str, str] | None = None,
    ao_strength: float = 0.42,
    shadow_strength: float = 0.24,
    silhouette_strength: float = 0.86,
    show_cell: bool = True,
    show_axes: bool = True,
    formula_box: str | None = None,
    legend_items: Sequence[tuple[str, str]] | None = None,
    title: str | None = None,
    height_mm: float = 64.0,
    spacegroup: str | None = None,
    boundary: bool | None = None,
    supercell: Sequence[int] | None = None,
    zone_axis: str | Sequence[int] | None = None,
) -> Any:
    """A crystal (or cluster) structure panel: ``mm.crystal("LiCoO2.cif")``.

    The first argument may be a :class:`mintmatter.Structure` or a structure file (CIF,
    POSCAR, XYZ); its atoms, cell and space group become the arguments recorded in the spec.
    What is not given is derived: with a cell and no index lists the unit cell is completed
    (atoms on faces repeated, ligands closing each polyhedron added; ``boundary=``), a very
    anisotropic cell is repeated along its short axes (``supercell=``), coordination
    polyhedra are found (``polyhedra=`` takes centre symbols, ``[]`` for none, or legacy
    face index lists), bonds are guessed from covalent radii (in polyhedral mode only
    covalent bonds outside the polyhedra get sticks), the view is the least-occluded
    low-index zone axis (``zone_axis=`` or ``azim``/``elev`` override), and a formula box
    and species key are drawn. Explicit arguments always win.

    Facts: formula, space group (as given), species, atoms per cell, cell parameters and
    volume, and per kind of coordination polyhedron its centre, coordination number, shape
    and mean centre-ligand distance.
    """
    resolved_style = render_style if render_style is not None else _config_matter_pref("render_style", "vesta")
    resolved_colors = atom_colors if atom_colors is not None else _config_matter_pref("atom_colors", None)
    return _structure_panel(
        "crystal", coords, symbols, cell=cell, spacegroup=spacegroup, bonds=bonds, dashed_bonds=dashed_bonds,
        polyhedra=polyhedra, ring_fills=ring_fills, pore_spheres=pore_spheres, azim=azim, elev=elev, roll=roll,
        perspective=perspective, render_style=resolved_style, radius_scale=radius_scale, bond_radius=bond_radius,
        atom_colors=resolved_colors, ao_strength=ao_strength, shadow_strength=shadow_strength,
        silhouette_strength=silhouette_strength, show_cell=show_cell, show_axes=show_axes,
        formula_box=formula_box, legend_items=legend_items, title=title, height_mm=height_mm,
        boundary=boundary, supercell_reps=supercell, zone_axis=zone_axis, legacy_default_view=(26.0, 18.0),
    )  # fmt: skip


def _expand_molecule(value: Any) -> dict[str, Any]:
    out = _expand_structure(value)
    if out.get("cell") is not None:
        fail("molecule3d draws a molecule, and this structure is periodic (it has a cell).",
             "Use mm.crystal(...) for a periodic structure.")  # fmt: skip
    out.pop("cell", None)
    out.pop("spacegroup", None)
    return out


@matter_kind("molecule3d", positional=("coords", "symbols"), example=_example_molecule3d, expand=_expand_molecule)
def molecule3d(
    coords: Sequence[Sequence[float]],
    symbols: Sequence[str],
    *,
    bonds: Sequence[tuple[int, int] | tuple[int, int, float]] | None = None,
    dashed_bonds: Sequence[tuple[int, int, str | None]] = (),
    ring_fills: Sequence[tuple[Sequence[int], str | None, float]] = (),
    pore_spheres: Sequence[tuple[Sequence[float], float, str | None, float]] = (),
    azim: float | None = None,
    elev: float | None = None,
    roll: float | None = None,
    perspective: float = 0.10,
    render_style: RenderStyle | None = None,
    radius_scale: float = 0.56,
    bond_radius: float = 0.125,
    atom_colors: dict[str, str] | None = None,
    ao_strength: float = 0.48,
    shadow_strength: float = 0.24,
    silhouette_strength: float = 0.90,
    formula_box: str | None = None,
    legend_items: Sequence[tuple[str, str]] | None = None,
    title: str | None = None,
    height_mm: float = 64.0,
) -> Any:
    """A molecule panel (ball-and-stick, or space-filling with ``render_style="cpk"``).

    The first argument may be a :class:`mintmatter.Structure` or a molecule file (XYZ).
    Bonds are guessed from covalent radii when not given (``bonds=[]`` for none; a third
    value per bond is its order, drawn as twin cylinders at 2), the view is normal to the
    best-fit molecular plane unless ``azim``/``elev`` are given, and a formula box and
    species key are drawn unless ``formula_box=""`` / ``legend_items=[]``.

    Facts: formula (Hill order), molar mass, species and atom count.
    """
    resolved_style = render_style if render_style is not None else _config_matter_pref("render_style", "chimerax")
    resolved_colors = atom_colors if atom_colors is not None else _config_matter_pref("atom_colors", None)
    return _structure_panel(
        "molecule3d", coords, symbols, cell=None, spacegroup=None, bonds=bonds, dashed_bonds=dashed_bonds,
        polyhedra=(), ring_fills=ring_fills, pore_spheres=pore_spheres, azim=azim, elev=elev, roll=roll,
        perspective=perspective, render_style=resolved_style, radius_scale=radius_scale, bond_radius=bond_radius,
        atom_colors=resolved_colors, ao_strength=ao_strength, shadow_strength=shadow_strength,
        silhouette_strength=silhouette_strength, show_cell=False, show_axes=False, formula_box=formula_box,
        legend_items=legend_items, title=title or None, height_mm=height_mm, boundary=False, supercell_reps=None,
        zone_axis=None, legacy_default_view=(28.0, 16.0),
    )  # fmt: skip


# --------------------------------------------------------------------------- #
# pymatgen / ASE objects (duck-typed, through mintmatter.io.adapters)
# --------------------------------------------------------------------------- #
def from_ase(atoms_obj: Any, **kwargs: Any) -> Any:
    """A :func:`crystal` panel from an ``ase.Atoms`` (a zero cell or no pbc gives a cluster)."""
    from .io.adapters import from_ase as _to_structure

    return crystal(_to_structure(atoms_obj), **kwargs)


def from_pymatgen(structure_obj: Any, **kwargs: Any) -> Any:
    """A :func:`crystal` panel from a ``pymatgen`` ``Structure`` or ``Molecule``."""
    from .io.adapters import from_pymatgen as _to_structure

    return crystal(_to_structure(structure_obj), **kwargs)
