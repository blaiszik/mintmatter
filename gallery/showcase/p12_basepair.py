"""Plate 12, Science full width: the Watson–Crick G·C pair in 3D beside FTIR of free and
paired bases.

Geometry from ``mm.build_gc_basepair_3d``; the FTIR spectra are SYNTHETIC (pseudo-Voigt
bands; the paired spectrum has its N–H stretches moved to lower wavenumber and broadened,
and its C=O stretch lowered).

Corrections against the prototype: its headline and labels typed the shifts ("ν(N–H) by
290 cm⁻¹ and ν(C=O) by 47 cm⁻¹"). The panel computes the strongest band of each series,
the C=O stretch in both, so the C=O shift is stated from those two facts. The N–H shift is
no longer stated: the spectrum kind reports a labelled band for the highlighted series
only, so a shift between two series cannot be computed (reported as a library gap). The
prototype also wrote G≡C; the pair is drawn with three H-bonds, written G·C.
"""

from __future__ import annotations

import mintmatter as mm
import numpy as np

from .common import Figure, Plate, fact, pv

FREE, PAIR = "Free G and C", "G·C pair"


def basepair() -> object:
    gc = mm.build_gc_basepair_3d()
    kw = {"bonds": gc["bonds"], "dashed_bonds": gc["dashed_bonds"], "ring_fills": gc["ring_fills"], "azim": -6.0,
          "elev": 18.0, "perspective": 0.08, "render_style": "chimerax", "radius_scale": 0.58, "bond_radius": 0.135,
          "legend_items": [("C", "C"), ("N", "N"), ("O", "O"), ("H", "H")]}  # fmt: skip
    p = mm.molecule3d(gc["coords"], gc["symbols"], **kw)
    n_hb = len(gc["dashed_bonds"])
    return mm.molecule3d(gc["coords"], gc["symbols"], **kw,
                         title=f"G·C pair, {fact(p, 'formula')}, held by {n_hb} hydrogen bonds")  # fmt: skip


def ftir() -> object:
    wn = np.linspace(1450.0, 3750.0, 700)
    free = 0.04 + pv(wn, 3480.0, 76.0, 0.62) + pv(wn, 3390.0, 68.0, 0.44) + pv(wn, 1715.0, 44.0, 0.82) + pv(wn, 1620.0, 52.0, 0.48)
    pair = 0.04 + pv(wn, 3190.0, 150.0, 0.78) + pv(wn, 3330.0, 96.0, 0.42) + pv(wn, 1668.0, 52.0, 0.96) + pv(wn, 1590.0, 48.0, 0.56)
    series = {FREE: free, PAIR: pair}
    kw = {"modality": "ftir", "highlight": PAIR, "ylabel": "Absorbance (a.u.)"}
    p = mm.spectrum(wn, series, **kw)
    a, b = fact(p, "peak_position", FREE), fact(p, "peak_position", PAIR)
    return mm.spectrum(wn, series, **kw, title=f"Pairing lowers ν(C=O) from {a:.0f} to {b:.0f} cm⁻¹")


def make() -> Figure:
    pa, pb = basepair(), ftir()
    a, b = fact(pb, "peak_position", FREE), fact(pb, "peak_position", PAIR)
    return Figure(
        takeaway=f"Base pairing lowers the C=O stretch by {a - b:.0f} cm⁻¹ and broadens the N–H stretches",
        panels=[pa, pb],
        kicker="Supramolecular recognition",
        subtitle="The Watson–Crick G·C pair with its hydrogen bonds dashed, and FTIR of free and paired bases",
        source="Geometry: mintmatter example builder. FTIR: synthetic spectra, not measurements.",
        values={"c_o_free": a, "c_o_pair": b, "c_o_shift": a - b, "formula": fact(pa, "formula")},
    )  # fmt: skip


PLATES = [
    Plate("12", "science_basepair_ftir", "science", "full", make, "12_science_supramolecular_hbond_and_ftir.png", 184.0,
          "3D H-bonded pair beside a reversed-axis FTIR; the C=O shift computed from both series"),
]
