"""Readers that turn instrument and structure files into typed datasets (contract C10).

>>> s = read("LiCoO2.cif")          # Structure with symmetry applied
>>> p = read("pattern.xye")         # Pattern (x_kind two_theta / q / d)
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from pathlib import Path
from typing import Any

from mintfig import ExplainError

from ._errors import fail
from .adapters import (
    from_ase,
    from_pymatgen,
    from_pymatgen_bands_dos,
    from_pymatgen_chem_pot,
    from_pymatgen_phase_diagram,
    from_pymatgen_phonon,
    from_pymatgen_pourbaix,
    from_pymatgen_xrd,
    from_pymatviz_elements,
    from_pymatviz_spacegroups,
    from_pymatviz_trajectory_msd,
    from_pymatviz_trajectory_rdf,
)
from .cif import read_cif
from .datasets import Dataset, Echem, Image, Impedance, Pattern, SpaceGroup, Spectrum, Structure
from .echem import read_dta, read_mpt
from .fits import AstroImage, read_fits, write_fits_image
from .jcamp import read_jcamp
from .patterns import read_pattern
from .tiff import read_tiff
from .vasp_xyz import read_poscar, read_xyz

READERS: dict[str, Callable[..., Any]] = {
    "cif": read_cif,
    "poscar": read_poscar,
    "xyz": read_xyz,
    "pattern": read_pattern,
    "jcamp": read_jcamp,
    "mpt": read_mpt,
    "dta": read_dta,
    "tiff": read_tiff,
    "fits": read_fits,
}

_EXT = {
    ".cif": "cif", ".mcif": "cif", ".vasp": "poscar", ".poscar": "poscar", ".xyz": "xyz",
    ".extxyz": "xyz", ".xy": "pattern", ".xye": "pattern", ".csv": "pattern", ".tsv": "pattern",
    ".jdx": "jcamp", ".dx": "jcamp", ".jcamp": "jcamp", ".mpt": "mpt", ".dta": "dta",
    ".tif": "tiff", ".tiff": "tiff", ".fits": "fits", ".fit": "fits", ".fts": "fits",
}


def _sniff(path: Path) -> str | None:
    """Format from the file's first bytes, for files whose extension does not say."""
    with open(path, "rb") as fh:
        head = fh.read(4096)
    if head.startswith(b"SIMPLE  ="):
        return "fits"
    if head[:4] in (b"II*\x00", b"MM\x00*"):
        return "tiff"
    text = head.decode("latin-1", errors="replace")
    lines = [ln.strip() for ln in text.splitlines()]
    first = next((ln for ln in lines if ln), "")
    upper = first.upper()
    if upper.startswith("##TITLE"):
        return "jcamp"
    if "ASCII FILE" in upper and "LAB" in upper:
        return "mpt"
    if upper == "EXPLAIN":
        return "dta"
    low = text.lower()
    if "data_" in low and ("_cell_length" in low or "_atom_site" in low):
        return "cif"
    if first.isdigit() and len(lines) > 2:
        return "xyz"
    if len(lines) >= 8:
        try:
            [float(t) for t in lines[1].split()]
            if all(len([float(t) for t in lines[k].split()]) == 3 for k in (2, 3, 4)):
                return "poscar"
        except ValueError:
            pass
    return None


def detect_kind(path: str | Path) -> str:
    """The reader name :func:`read` would use for ``path``."""
    path = Path(path)
    name = path.name.upper()
    if name.startswith(("POSCAR", "CONTCAR")):
        return "poscar"
    kind = _EXT.get(path.suffix.lower())
    if kind is not None:
        return kind
    return _sniff(path) or "pattern"


def read(path: str | Path, kind: str | None = None, **options: Any) -> Dataset:
    """Read ``path`` into a typed dataset, choosing the reader by extension and content.

    ``kind`` forces a reader: one of ``cif``, ``poscar``, ``xyz``, ``pattern``, ``jcamp``,
    ``mpt``, ``dta``, ``tiff``. ``options`` go to that reader (``block=`` for CIF, ``frame=`` for
    XYZ and TIFF, ``x_kind=`` and ``wavelength=`` for patterns).
    """
    p = Path(path)
    if not p.is_file():
        fail(f"{p}: no such file.", fix_hint="Check the path (relative paths start from the "
             f"current directory, {Path.cwd()}).", rule="matter_file_missing")
    if kind is not None and kind not in READERS:
        fail(f"Unknown kind {kind!r}.", fix_hint="Use one of: " + ", ".join(READERS) + ".")
    k = kind or detect_kind(p)
    reader = READERS[k]
    allowed = [n for n, prm in inspect.signature(reader).parameters.items()
               if prm.kind is inspect.Parameter.KEYWORD_ONLY]
    bad = sorted(set(options) - set(allowed))
    if bad:
        fail(f"read(): option(s) {', '.join(bad)} do not apply to the {k} reader.",
             fix_hint=("Valid options: " + ", ".join(allowed) + ".") if allowed
             else f"The {k} reader takes no options.")
    try:
        return reader(p, **options)
    except ExplainError:
        raise
    except (ValueError, IndexError, KeyError, TypeError, ZeroDivisionError, OSError) as exc:
        # Safety net: a malformed file must surface as ExplainError, never a raw traceback.
        fail(f"{p}: could not be read as {k} ({type(exc).__name__}: {exc}).",
             fix_hint=f"Check that the file is a valid {k} file, or pass kind= to pick another "
                      "reader: " + ", ".join(READERS) + ".")


__all__ = [
    "READERS",
    "AstroImage",
    "Dataset",
    "Echem",
    "Image",
    "Impedance",
    "Pattern",
    "SpaceGroup",
    "Spectrum",
    "Structure",
    "detect_kind",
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
    "read",
    "read_cif",
    "read_dta",
    "read_fits",
    "read_jcamp",
    "read_mpt",
    "read_pattern",
    "read_poscar",
    "read_tiff",
    "read_xyz",
    "write_fits_image",
]
