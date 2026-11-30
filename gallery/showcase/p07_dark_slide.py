"""Plate 07, a dark slide (``obsidian``, no journal): the perovskite structure and bands of
plate 01 on a presentation background. A screen figure at mintfig's ``slide`` width, so
it has no manuscript form.
"""

from __future__ import annotations

from .common import Figure, Plate, fact
from .p01_perovskite import PHASE, bands, crystal


def make() -> Figure:
    pa, pb = crystal(), bands()
    gap, kind = fact(pb, "band_gap"), fact(pb, "gap_type")
    return Figure(
        takeaway=f"Cubic {PHASE} has a {kind} {gap:.2f} eV gap at R between I 5p and Pb 6p states",
        panels=[pa, pb],
        kicker="Halide perovskites",
        subtitle="Corner-sharing PbI6 octahedra and the model band structure with projected DOS",
        source="Synthetic model bands (seeded); structure built from a = 6.29 Å. Not DFT results.",
        style="obsidian",
        values={"band_gap": gap, "gap_type": kind},
    )  # fmt: skip


PLATES = [
    Plate("07", "obsidian_slide", None, None, make, "07_obsidian_dark_presentation.png", None,
          "The same panels as plate 01 on a dark slide (screen figure, no journal)"),
]
