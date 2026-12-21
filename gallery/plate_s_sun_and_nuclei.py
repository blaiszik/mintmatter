"""Plate S. Two spectroscopic classics, redrawn from open data: sunlight and the nuclides.

Run with ``python gallery/plate_s_sun_and_nuclei.py``; add ``sun`` or ``nuclei`` for one.
"""

from __future__ import annotations

import sys
from typing import Any

import mintfig as mint
from iconic_common import credit, rows, ship

import mintmatter as mm

FOLDER = "plate_s_sun_and_nuclei"


def sun() -> dict[str, Any]:
    """The visible solar spectrum in 31 rows, with the lines named."""
    data = rows("sun_visible.csv")
    card = mint.poster(
        "Sunlight arrives with colours missing",
        mm.spectrum_strip(
            [float(r["wavelength_nm"]) for r in data], [float(r["irradiance"]) for r in data], rows=31,
            lines=mm.FRAUNHOFER_NM, wavelengths="vacuum",
        ),
        kicker="Solar spectrum / 390 to 700 nanometres",
        subtitle="Each dark line is a colour that atoms in the Sun's outer layers absorb. Read it like a page: "
                 "each row covers 10 nm.".replace("'", "\N{RIGHT SINGLE QUOTATION MARK}"),
        source=credit("sun_visible.csv") + ".", aspect="portrait", style="starlight", panel_titles=False,
    )  # fmt: skip
    return ship(card, FOLDER, "s1_missing_colours")


def nuclei() -> dict[str, Any]:
    """Every known nuclide, coloured by how long it lasts."""
    data = rows("nuclides.csv")
    stable = [r["stable"] == "1" for r in data]
    card = mint.poster(
        f"Of {len(data):,} nuclides ever measured, only {sum(stable)} are stable",
        mm.nuclides(
            [int(r["protons"]) for r in data], [int(r["neutrons"]) for r in data],
            [float(r["half_life_s"]) if r["half_life_s"] else None for r in data], stable=stable,
            ramp=mint.iconic.RAMPS["ember"], label_elements={"Ni": 28, "Sn": 50, "Pb": 82, "U": 92},
        ),
        kicker="Chart of the nuclides / 2020 evaluation",
        subtitle="The stable ones, in white, form a thin line. Everything beside it decays, in moments or in ages.",
        source=credit("nuclides.csv") + ".", aspect="square", style="starlight", panel_titles=False, strict_claims=True,
    )  # fmt: skip
    return ship(card, FOLDER, "s2_valley_of_stability")


PLATES = {f.__name__: f for f in (sun, nuclei)}

if __name__ == "__main__":
    for name in sys.argv[1:] or PLATES:
        PLATES[name]()
