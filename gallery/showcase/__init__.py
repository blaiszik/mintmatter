"""The 17 prototype showcase plates, rebuilt on mintmatter at the widths they name.

One module per plate (``pNN_<subject>.py``), each exposing ``PLATES``: the plate records
(:class:`~showcase.common.Plate`) the runner builds in explain and manuscript mode. Plate
09 (one pair of panels for four journals) is :mod:`showcase.p09_journals`, which composes
its own sheet; :mod:`showcase.sheets` draws the before/after contact sheet.

Run ``python gallery/showcase.py`` (all plates) or with ``--plate 01``.
"""

from __future__ import annotations

import importlib

from .common import OUT, Plate, build

MODULES = (
    "p01_perovskite",
    "p02_catalysis",
    "p03_battery",
    "p04_xps_mlip",
    "p05_molecules",
    "p06_structures",
    "p07_dark_slide",
    "p08_periodic",
    "p10_mof5",
    "p11_coordination",
    "p12_basepair",
    "p13_dark_triptych",
    "p14_operando",
    "p15_moire",
    "p16_ashby_pareto",
    "p17_sar",
)


def plates() -> list[Plate]:
    out: list[Plate] = []
    for name in MODULES:
        out.extend(importlib.import_module(f"{__name__}.{name}").PLATES)
    return out


def select(numbers: list[str] | None) -> list[Plate]:
    """Plates whose number is in ``numbers`` ("03" picks "03a" and "03b" too); all if None."""
    every = plates()
    if not numbers:
        return every
    want = [n.zfill(2) if n.isdigit() else n for n in numbers]
    return [p for p in every if p.number in want or p.number[:2] in want]


__all__ = ["OUT", "Plate", "build", "plates", "select"]
