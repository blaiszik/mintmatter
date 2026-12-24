"""Plate T: instrument files as panels of a ``mint.compose`` journal plate.

Run from the repository root with python gallery/plate_t_compose.py. Every file goes in as a
bare path: mintmatter reads it and picks the panel, mintfig solves the page and the legend.
Needs a mintfig with ``mint.compose`` (after 0.7.0).
"""

from pathlib import Path
from typing import Any

import mintfig as mint

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "tests" / "fixtures"
OUTPUT = HERE / "output"
FILES = ("LiCoO2.cif", "NaCl_CuKa.xye", "peis_biologic.mpt", "cv_biologic.mpt", "gcd_biologic_capacity.mpt")


def build(out: Path = OUTPUT, dpi: int = 300) -> Any:
    plate = mint.compose(
        "Five instrument files, read and drawn as one plate",
        *(str(DATA / name) for name in FILES),
        journal="nature",
        look="mineral",
        note="All files are synthetic test fixtures in instrument formats",
    )
    if not plate.ship:
        raise RuntimeError(plate.issues)
    plate.save(out / "plate_t_compose.png", dpi=dpi)
    return plate


if __name__ == "__main__":
    print(build())
