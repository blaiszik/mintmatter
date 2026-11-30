"""Thermodynamics rules: hull energies per atom with units; ternary fractions normalised."""

from __future__ import annotations

import re

import numpy as np

from ._base import AxesView, plain, rule

_HULL_LABEL_RE = re.compile(r"formation\s+energy|above\s+(?:the\s+)?hull|E_?\{?hull", re.IGNORECASE)
_HULL_SYMBOL_RE = re.compile(r"\bE_?\{?f\}?(?![A-Za-z])|ΔH_?\{?f")  # E_f, not E_F (Fermi)
_PER_ATOM_RE = re.compile(r"/\s*atom|atom\s*[⁻^]\s*-?¹?1?|per\s+atom", re.IGNORECASE)
_ENERGY_UNIT_RE = re.compile(r"\b(?:m?eV|kJ|kcal|J)\b")


@rule(
    "matter_hull_units",
    tier=("data", "heuristic"),
    family="thermo",
    severity="warning",
    blocks_ship=False,
    basis="convention: formation energies and energies above the hull are given per atom, with the unit",
    fix_hint="Give the energies per atom and say so: 'Formation energy (eV/atom)', 'E_hull (meV/atom)'.",
)
def hull_units(v: AxesView) -> list[str] | None:
    if v.info is not None:
        if v.kind != "convex_hull":
            return None
        units = {f.unit for f in v.facts if f.quantity in {"formation_energy", "energy_above_hull"}}
        bad = sorted(u for u in units if not _PER_ATOM_RE.search(plain(u)))
        return [f"{v.name} gives hull energies in {u!r}, not per atom." for u in bad]
    if not v.ax.axison:
        return None
    labels = [lab for lab in (v.xlabel, v.ylabel) if _HULL_LABEL_RE.search(plain(lab)) or _HULL_SYMBOL_RE.search(plain(lab))]
    if not labels:
        return None
    return [
        f"{v.name} labels {lab.strip()!r} without a per-atom energy unit (eV/atom)."
        for lab in labels
        if not (_PER_ATOM_RE.search(plain(lab)) and _ENERGY_UNIT_RE.search(plain(lab)))
    ]


@rule(
    "matter_ternary_not_normalised",
    tier="data",
    family="thermo",
    severity="error",
    blocks_ship=True,
    basis="definition: the mole fractions of a ternary composition sum to 1",
    fix_hint="Normalise each composition so its three fractions sum to 1 before plotting.",
)
def ternary_not_normalised(v: AxesView) -> list[str] | None:
    if v.kind != "ternary":
        return None
    comp = v.data.get("compositions")
    if comp is None:
        return None
    arr = np.asarray(comp, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 3:
        return None
    sums = arr.sum(axis=1)
    labels = list(v.data.get("labels") or [])
    bad = [i for i, s in enumerate(sums) if abs(s - 1.0) > 1e-3]
    return [
        f"{v.name}: composition {labels[i] if i < len(labels) else i} sums to {sums[i]:.3f}, not 1." for i in bad
    ]
