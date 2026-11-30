"""Cross-panel consistency: the checks no general plotting tool can make.

* the cell of a ``crystal`` panel against the indexed reflections of an ``xrd`` panel at
  its stated wavelength, and against a ``micrograph``'s measured d-spacing;
* a micrograph's d-spacing against the XRD reflections;
* the band gap of a ``band_dos`` panel against an optical gap stated elsewhere;
* the same quantity of the same sample (R_ct, E½, ...) quoted by two panels.

A pair is compared only where the same phase is involved: an XRD panel whose label names a
formula is matched to the crystal panel of that formula; with one crystal panel and no
formula named, the two are taken to be the same phase.
"""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Iterable
from functools import reduce

import numpy as np
from mintfig.epistemic import _qty_unit_factor

from ._base import AxesView, FigureView, figure_texts, finding, plain, rule
from .diffraction import bragg_d, d_spacing, hkl, panel_wavelength, two_theta
from .electronic import band_gap

_FORMULA_RE = re.compile(r"(?:[A-Z][a-z]?\d*(?:\.\d+)?){2,}")


def reduced(formula: str) -> str | None:
    """A formula's reduced, sorted form ("Sr2Ti2O6" -> "O3SrTi"), None if not a formula."""
    parts = re.findall(r"([A-Z][a-z]?)(\d*(?:\.\d+)?)", plain(formula))
    if not parts or "".join(e + n for e, n in parts) != re.sub(r"[^A-Za-z0-9.]", "", plain(formula)):
        return None
    counts: dict[str, float] = {}
    for el, n in parts:
        counts[el] = counts.get(el, 0.0) + (float(n) if n else 1.0)
    if all(c == int(c) for c in counts.values()):
        g = reduce(math.gcd, (int(c) for c in counts.values()))
        counts = {k: c / g for k, c in counts.items()}
    return "".join(f"{k}{c:g}" for k, c in sorted(counts.items()))


def _formulas(text: str) -> set[str]:
    return {r for tok in _FORMULA_RE.findall(plain(text)) if (r := reduced(tok)) is not None}


def _pairs_same_phase(xrds: list[AxesView], crystals: list[AxesView]) -> Iterable[tuple[AxesView, AxesView]]:
    for x in xrds:
        named = _formulas(str(x.data.get("reference_label") or ""))
        for c in crystals:
            cf = reduced(str(c.data.get("formula") or ""))
            if named:
                if cf is not None and cf in named:
                    yield x, c
            elif len(crystals) == 1:
                yield x, c


def _cell(c: AxesView) -> object | None:
    cell = c.data.get("cell")
    return cell if cell is not None else None


@rule(
    "matter_cross_cell_xrd",
    tier="data",
    family="crosspanel",
    severity="error",
    blocks_ship=True,
    scope="figure",
    basis="Bragg's law: the cell of a phase fixes where its (hkl) reflections fall at a given wavelength",
    fix_hint="Make the structure and the pattern describe the same phase: check the cell (a, b, c), the "
    "wavelength and the (hkl) labels.",
)
def cross_cell_xrd(f: FigureView) -> tuple[int, list[str]] | None:
    pairs = list(_pairs_same_phase(f.of_kind("xrd"), [c for c in f.of_kind("crystal") if _cell(c) is not None]))
    out: list[str] = []
    used: set[int] = set()
    for x, c in pairs:
        lam = panel_wavelength(x)
        peaks = [(float(p), hkl(lbl), lbl) for p, lbl in x.data.get("peaks") or ()]
        peaks = [(p, h, lbl) for p, h, lbl in peaks if h is not None]
        if lam is None or not peaks:
            continue
        used |= {x.index, c.index}
        for p, h, lbl in peaks:
            d = d_spacing(_cell(c), h)
            tt = two_theta(d, lam) if d else None
            if tt is None:
                out.append(finding(f"{x.name} indexes {lbl} at 2θ = {p:.2f}°, which the cell of {c.name} cannot "
                                   f"diffract at λ = {lam:.4f} Å.", axes_compared=(x.index, c.index)))
            elif abs(tt - p) > max(0.2, 0.005 * p):
                out.append(finding(
                    f"{x.name} indexes {lbl} at 2θ = {p:.2f}°, but the cell of {c.name} puts it at {tt:.2f}° "
                    f"(d = {d:.4g} Å, λ = {lam:.4f} Å).", axes_compared=(x.index, c.index)
                ))
    return (len(used), out) if used else None


def _micro_d_angstrom(m: AxesView) -> float | None:
    d = m.data.get("d_spacing_nm")
    try:
        d = float(d) * 10.0
    except (TypeError, ValueError):
        return None
    return d if math.isfinite(d) and d > 0 else None


@rule(
    "matter_cross_cell_dspacing",
    tier="data",
    family="crosspanel",
    severity="warning",
    blocks_ship=False,
    scope="figure",
    basis="crystallography: a lattice fringe's spacing is a d_hkl of the phase's cell",
    fix_hint="Check the micrograph's pixel size and the structure's cell; index the fringe (hkl).",
)
def cross_cell_dspacing(f: FigureView) -> tuple[int, list[str]] | None:
    crystals = [c for c in f.of_kind("crystal") if _cell(c) is not None]
    micros = [(m, d) for m in f.of_kind("micrograph") if (d := _micro_d_angstrom(m)) is not None]
    if len(crystals) != 1 or not micros:
        return None  # which phase a fringe belongs to is not recorded: compare one structure only
    c = crystals[0]
    ds = []
    for h in itertools.product(range(-2, 3), repeat=3):
        if any(h) and (dd := d_spacing(_cell(c), h)) is not None:
            ds.append((dd, h))
    if not ds:
        return None
    out = []
    for m, d in micros:
        best = min(ds, key=lambda t: abs(t[0] - d))
        if abs(best[0] - d) > 0.03 * d:
            out.append(finding(
                f"{m.name} measures d = {d / 10:.4g} nm, but no low-index plane of the cell in {c.name} is within 3% "
                f"(nearest d{''.join(map(str, best[1]))} = {best[0] / 10:.4g} nm).", axes_compared=(m.index, c.index)
            ))
    return 1 + len(micros), out


@rule(
    "matter_cross_xrd_dspacing",
    tier="data",
    family="crosspanel",
    severity="warning",
    blocks_ship=False,
    scope="figure",
    basis="Bragg's law: a lattice fringe's spacing matches a reflection of the same phase",
    fix_hint="Check the micrograph's pixel size, and that the fringe and the pattern come from the same phase.",
)
def cross_xrd_dspacing(f: FigureView) -> tuple[int, list[str]] | None:
    micros = [(m, d) for m in f.of_kind("micrograph") if (d := _micro_d_angstrom(m)) is not None]
    xrds = []
    for x in f.of_kind("xrd"):
        lam = panel_wavelength(x)
        pos = [float(p) for p, _ in x.data.get("peaks") or ()] + [float(p) for p, _ in x.data.get("reference_sticks") or ()]
        if lam is not None and pos:
            tt = [float(t) for t in (x.data.get("two_theta") if x.data.get("two_theta") is not None else [])]
            span = (bragg_d(max(tt), lam), bragg_d(min(tt), lam)) if tt else (0.0, math.inf)
            xrds.append((x, lam, sorted({bragg_d(p, lam) for p in pos}), span))
    if not micros or len(xrds) != 1:
        return None
    x, lam, ds, (d_lo, d_hi) = xrds[0]
    out = []
    applied = 0
    for m, d in micros:
        if not (d_lo <= d <= d_hi):
            continue  # the fringe lies outside the pattern's 2θ range
        applied += 1
        best = min(ds, key=lambda dd: abs(dd - d))
        if abs(best - d) > 0.03 * d:
            out.append(finding(
                f"{m.name} measures d = {d / 10:.4g} nm, but no reflection marked in {x.name} is within 3% "
                f"(nearest {best / 10:.4g} nm at λ = {lam:.4f} Å).", axes_compared=(m.index, x.index)
            ))
    return (applied + 1, out) if applied else None


_OPTICAL_RE = re.compile(
    r"(?:optical|Tauc|absorption\s+onset|PL|photoluminescence)\s*(?:band\s*)?(?:gap|E_?\{?g\}?|onset|peak)?\s*"
    r"(?:=|:|≈|~|of|is|at)?\s*(\d+(?:\.\d+)?)\s*eV",
    re.IGNORECASE,
)


@rule(
    "matter_cross_band_gap",
    tier="data",
    family="crosspanel",
    severity="warning",
    blocks_ship=False,
    scope="figure",
    basis="consistency: a computed band gap and an optical gap shown together agree, or the difference is explained",
    fix_hint="Say why they differ (functional, excitons, indirect gap) in the caption, or check the band "
    "structure's Fermi level and the optical fit.",
)
def cross_band_gap(f: FigureView) -> tuple[int, list[str]] | None:
    bands = [(b, g) for b in f.of_kind("band_dos") if (g := band_gap(b)) is not None]
    if not bands:
        return None
    stated: list[tuple[float, str, str, int | None]] = []
    for a in f.axes:
        if a.kind == "band_dos":
            continue
        for fact in a.facts:
            if fact.quantity in {"optical_gap", "band_gap"} and isinstance(fact.value, (int, float)):
                stated.append((float(fact.value), f"{a.name} ({fact.quantity})", "", a.index))
        for t in [a.title, *a.texts()]:
            for m in _OPTICAL_RE.finditer(plain(t)):
                stated.append((float(m.group(1)), a.name, m.group(0), a.index))
    for t in figure_texts(f.fig):
        for m in _OPTICAL_RE.finditer(plain(t)):
            stated.append((float(m.group(1)), "the figure text", m.group(0), None))
    if not stated:
        return None
    out = []
    for b, g in bands:
        for val, where, text, idx in stated:
            if abs(val - g) > max(0.1, 0.05 * g):
                said = f" ({text.strip()!r})" if text else ""
                out.append(finding(f"{b.name} computes a {g:.3g} eV band gap; {where} states {val:.3g} eV{said}.",
                                   axes_compared=(b.index, *(() if idx is None else (idx,)))))
    return len(bands) + len({w for _, w, _, _ in stated}), out


@rule(
    "matter_cross_sample_value",
    tier="data",
    family="crosspanel",
    severity="warning",
    blocks_ship=False,
    scope="figure",
    basis="consistency: one sample has one value of a quantity (R_ct, E½, a band gap) wherever it is quoted",
    fix_hint="Quote one value per sample, or name the samples (or conditions) apart.",
)
def cross_sample_value(f: FigureView) -> tuple[int, list[str]] | None:
    seen: dict[tuple[str, str], list[tuple[AxesView, float, str]]] = {}
    for a in f.axes:
        if a.info is None:
            continue
        for fact in a.facts:
            if not fact.item or isinstance(fact.value, (str, bool)):
                continue
            try:
                val = float(fact.value)
            except (TypeError, ValueError):
                continue
            seen.setdefault((fact.quantity, plain(str(fact.item))), []).append((a, val, fact.unit))
    shared = {k: v for k, v in seen.items() if len({a.index for a, _, _ in v}) > 1}
    if not shared:
        return None
    out = []
    axes = set()
    for (quantity, item), rows in shared.items():
        axes |= {a.index for a, _, _ in rows}
        for (a1, v1, u1), (a2, v2, u2) in itertools.combinations(rows, 2):
            if a1.index == a2.index:
                continue
            f = 1.0 if u1 == u2 else _qty_unit_factor(plain(u2), plain(u1))  # "mV" beside "V"
            if f is None:
                continue
            if abs(v1 - v2 * f) > 0.1 * max(abs(v1), abs(v2 * f)):
                out.append(finding(f"{quantity} of {item} is {v1:.4g} {u1} in {a1.name} but {v2:.4g} {u2} in {a2.name}.",
                                   axes_compared=(a1.index, a2.index)))
    return len(axes), out


_BATTERY_KINDS = ("gcd", "cycling", "rate_capability", "dqdv")


@rule(
    "matter_cross_capacity_unit",
    tier="data",
    family="crosspanel",
    severity="warning",
    blocks_ship=False,
    scope="figure",
    basis="consistency: capacities compared in one figure share one normalisation (per gram, per cm², or absolute)",
    fix_hint="Normalise every panel the same way (the same mass_mg= or area_cm2= basis and capacity unit).",
)
def cross_capacity_unit(f: FigureView) -> tuple[int, list[str]] | None:
    panels = [(a, str(a.data.get("capacity_unit"))) for k in _BATTERY_KINDS for a in f.of_kind(k)
              if a.data.get("capacity_unit")]  # fmt: skip
    if len(panels) < 2:
        return None
    units = sorted({u for _, u in panels})
    if len(units) == 1:
        return len(panels), []
    shown = "; ".join(f"{a.name}: {u}" for a, u in panels)
    return len(panels), [finding(f"Capacities are normalised differently across panels ({shown}).",
                                 axes_compared=[a.index for a, _ in panels])]


def _cycle_capacity(cell: dict, cycle: int) -> float | None:
    cycles = np.asarray(cell.get("cycle", []))
    hit = np.nonzero(cycles == cycle)[0]
    if not hit.size:
        return None
    val = float(np.asarray(cell.get("discharge", []), dtype=float)[hit[0]])
    return val if math.isfinite(val) else None


@rule(
    "matter_cross_battery_capacity",
    tier="data",
    family="crosspanel",
    severity="warning",
    blocks_ship=False,
    scope="figure",
    basis="consistency: one cell has one discharge capacity at a given cycle, in the voltage profile and the cycling plot",
    fix_hint="Plot both panels from the same cell and cycle numbering (and the same mass), or name the cells apart.",
)
def cross_battery_capacity(f: FigureView) -> tuple[int, list[str]] | None:
    gcds = [g for g in f.of_kind("gcd") if g.data.get("capacities")]
    cycs = [c for c in f.of_kind("cycling") if len(c.data.get("cells") or {}) == 1]
    if not gcds or not cycs:
        return None  # a voltage profile names no cell: compare only against a one-cell cycling plot
    out: list[str] = []
    applied = 0
    for g in gcds:
        for c in cycs:
            if str(g.data.get("capacity_unit")) != str(c.data.get("capacity_unit")):
                continue
            name, cell = next(iter(c.data["cells"].items()))
            for cycle, caps in g.data["capacities"].items():
                other = _cycle_capacity(cell, int(cycle))
                mine = (caps or {}).get("discharge")
                if other is None or mine is None:
                    continue
                applied += 1
                if abs(float(mine) - other) > 0.05 * max(abs(float(mine)), abs(other)):
                    out.append(finding(f"Cycle {cycle} discharges {float(mine):.4g} {g.data.get('capacity_unit')} in "
                                       f"{g.name} but {other:.4g} in {c.name} ({name}).",
                                       axes_compared=(g.index, c.index)))  # fmt: skip
    return (2, out) if applied else None


@rule(
    "matter_cross_overpotential_scale",
    tier="data",
    family="crosspanel",
    severity="warning",
    blocks_ship=False,
    scope="figure",
    basis="consistency: overpotentials compared in one figure use one equilibrium potential and one reference scale",
    fix_hint="Pass the same equilibrium_potential= and reference_electrode= to the polarisation and Tafel panels.",
)
def cross_overpotential_scale(f: FigureView) -> tuple[int, list[str]] | None:
    panels = [a for k in ("lsv", "tafel") for a in f.of_kind(k)]
    if not f.of_kind("lsv") or not f.of_kind("tafel"):
        return None
    out = []
    eqs = {a.name: a.data.get("equilibrium_potential") for a in panels if a.data.get("equilibrium_potential") is not None}
    if len({round(float(e), 3) for e in eqs.values()}) > 1:
        out.append(finding("Overpotentials are measured from different equilibrium potentials: "
                           + "; ".join(f"{n}: {float(e):g} V" for n, e in eqs.items()) + ".",
                           axes_compared=[a.index for a in panels]))  # fmt: skip
    refs = {a.name: plain(str(a.data.get("reference_electrode") or "")) for a in panels}
    if len({r.replace("vs.", "").strip().lower() for r in refs.values() if r}) > 1:
        out.append(finding("Potentials are on different reference scales: "
                           + "; ".join(f"{n}: {r}" for n, r in refs.items()) + ".",
                           axes_compared=[a.index for a in panels]))
    return len(panels), out


_EDGE_EL_RE = re.compile(r"\b([A-Z][a-z]?)\s*(?:K|L[123]?|M\d?)[\s-]*edge\b")


def _exafs_shells(a: AxesView) -> list[tuple[str, str, float, str]]:
    """``(absorber, ligand, R in Å, how)`` per first shell an exafs panel states: fitted
    shells (a real distance) always; R-space peaks only when phase-corrected (an uncorrected
    peak sits 0.2–0.5 Å short of the bond)."""
    edge = _EDGE_EL_RE.search(plain(str(a.data.get("edge") or "")))
    out = []
    for shell in a.data.get("shells") or ():
        path, r = str(shell[0]), float(shell[2])
        els = re.findall(r"[A-Z][a-z]?", plain(path))
        if len(els) >= 2:
            out.append((els[0], els[1], r, "fitted shell"))
        elif len(els) == 1 and edge:
            out.append((edge.group(1), els[0], r, "fitted shell"))
    if not out and a.data.get("phase_corrected") is True and edge:
        for r, label in a.data.get("peaks") or ():
            els = re.findall(r"[A-Z][a-z]?", plain(str(label)))
            if len(els) >= 2:
                out.append((els[0], els[1], float(r), "phase-corrected R-space peak"))
    return out


def _structure_distances(a: AxesView, absorber: str, ligand: str) -> list[float]:
    """Drawn absorber–ligand distances (Å) of a crystal / molecule3d panel: its bonds and the
    centre–ligand contacts of its coordination polyhedra."""
    symbols = [re.sub(r"[^A-Za-z].*$", "", str(s)) for s in a.data.get("symbols") or ()]
    coords = np.asarray(a.data.get("coords") if a.data.get("coords") is not None else [], dtype=float)
    out = []
    for bond in a.data.get("bonds") or ():
        i, j = int(bond[0]), int(bond[1])
        if not (0 <= i < len(symbols) and 0 <= j < len(symbols)) or coords.shape[0] <= max(i, j):
            continue
        if {symbols[i], symbols[j]} == {absorber, ligand} and (absorber != ligand or symbols[i] == absorber):
            out.append(float(np.linalg.norm(coords[i] - coords[j])))
    # A polyhedral drawing leaves centre–ligand contacts out of its bonds: read its polyhedra.
    for poly in a.data.get("polyhedra") or ():
        centre = int(poly.get("center", -1))
        if not 0 <= centre < len(symbols) or symbols[centre] != absorber:
            continue
        ligs = [int(j) for j in poly.get("ligands") or () if 0 <= int(j) < len(symbols) and symbols[int(j)] == ligand]
        if ligs and coords.shape[0] > max(centre, *ligs):
            out.extend(float(np.linalg.norm(coords[centre] - coords[j])) for j in ligs)
        elif ligs and poly.get("mean_distance") is not None:
            out.append(float(poly["mean_distance"]))
    return out


@rule(
    "matter_cross_exafs_bond",
    tier="data",
    family="crosspanel",
    severity="warning",
    blocks_ship=False,
    scope="figure",
    basis="consistency: an EXAFS first-shell distance and the same absorber–ligand bond in a structure "
    "shown beside it describe one bond (within about 0.05 Å, or 3%)",
    fix_hint="Check the EXAFS fit (or its phase correction) and the structure model; if they describe "
    "different sites or states, say so in the caption.",
)
def cross_exafs_bond(f: FigureView) -> tuple[int, list[str]] | None:
    structures = [s for k in ("crystal", "molecule3d") for s in f.of_kind(k)]
    if not structures:
        return None
    out: list[str] = []
    used: set[int] = set()
    for x in f.of_kind("exafs"):
        for absorber, ligand, r, how in _exafs_shells(x):
            for s in structures:
                d = _structure_distances(s, absorber, ligand)
                if not d:
                    continue
                used |= {x.index, s.index}
                mean = float(np.mean(d))
                if abs(mean - r) > max(0.05, 0.03 * mean):
                    out.append(finding(
                        f"{x.name} puts the {absorber}–{ligand} shell at {r:.3f} Å ({how}), but the {absorber}–{ligand} "
                        f"bonds drawn in {s.name} average {mean:.3f} Å.", axes_compared=(x.index, s.index)))
    return (len(used), out) if used else None
