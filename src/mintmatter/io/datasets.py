"""Typed datasets returned by :func:`mintmatter.io.read` (contract C10).

Every dataset is a frozen dataclass whose arrays are read-only copies. ``source`` is a dict that
always holds ``"path"`` (str or None) and ``"format"``; readers add format-specific extras there
(the header they parsed, selective-dynamics flags, column names, ...).

Units are fixed per class so downstream panels never guess:

* ``Structure``: Å. ``cell`` rows are the lattice vectors a, b, c, so ``cart = frac @ cell``.
* ``Pattern``: ``x`` in degrees 2θ, Å⁻¹ (Q) or Å (d) per ``x_kind``; ``wavelength`` in Å.
* ``Echem``: potential in V, current in mA, time in s, capacity in mA·h.
* ``Impedance``: frequency in Hz; ``z_real`` and ``z_imag`` in Ω, with ``z_imag`` the signed
  imaginary part Im(Z) (negative for a capacitive arc). A Nyquist plot shows ``-z_imag``.
* ``Image``: ``nm_per_px`` is None unless the file states a calibration.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, NamedTuple

import numpy as np

from ._errors import fail


class SpaceGroup(NamedTuple):
    """Hermann-Mauguin symbol and International Tables number, either may be None."""

    symbol: str | None
    number: int | None

    def __str__(self) -> str:
        if self.symbol and self.number:
            return f"{self.symbol} ({self.number})"
        return self.symbol or (f"No. {self.number}" if self.number else "")


def _frozen(value: Any, *, dtype: Any = float, ndim: int | None = None) -> np.ndarray | None:
    if value is None:
        return None
    arr = np.array(value, dtype=dtype, copy=True)
    if ndim is not None and arr.ndim != ndim:
        fail(
            f"Expected a {ndim}-D array, got shape {arr.shape}.",
            fix_hint="Pass one value per point (or one row per atom for coordinates).",
        )
    arr.flags.writeable = False
    return arr


def _set(obj: Any, name: str, value: Any) -> None:
    object.__setattr__(obj, name, value)


def _same_length(name: str, n: int, arr: np.ndarray | None, what: str) -> None:
    if arr is not None and len(arr) != n:
        fail(
            f"{name}: {what} has {len(arr)} values but x has {n}.",
            fix_hint=f"Give {what} one value per point, or leave it as None.",
        )


def _source(value: Any) -> dict[str, Any]:
    src = dict(value or {})
    src.setdefault("path", None)
    src.setdefault("format", None)
    return src


@dataclass(frozen=True, eq=False)
class Structure:
    """Atoms with optional periodic cell. ``cell`` None means a molecule (non-periodic).

    ``occupancy`` and ``labels`` extend C10 with trailing defaults: CIF site occupancies (1.0
    elsewhere) and site labels (``"Co1"``), so partial occupancy survives to the renderer.
    """

    symbols: tuple[str, ...]
    cart: np.ndarray
    cell: np.ndarray | None = None
    frac: np.ndarray | None = None
    spacegroup: SpaceGroup | None = None
    formula: str = ""
    source: dict[str, Any] = field(default_factory=dict)
    occupancy: np.ndarray | None = None
    labels: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        from ._elements import Z

        symbols = tuple(str(s) for s in self.symbols)
        bad = sorted({s for s in symbols if s not in Z})
        if bad:
            fail(
                f"Structure: unknown element symbol(s) {', '.join(bad)}.",
                fix_hint="Use element symbols such as 'Co' or 'O' (no charges or site labels).",
            )
        n = len(symbols)
        cart = _frozen(self.cart, ndim=2)
        cell = _frozen(self.cell, ndim=2)
        frac = _frozen(self.frac, ndim=2)
        if cart is None or cart.shape != (n, 3):
            fail(
                f"Structure: cart has shape {None if cart is None else cart.shape}, "
                f"expected ({n}, 3) for {n} symbols.",
                fix_hint="Give one (x, y, z) row in Å per symbol.",
            )
        if cell is not None:
            if cell.shape != (3, 3) or abs(float(np.linalg.det(cell))) < 1e-6:
                fail(
                    "Structure: cell must be a 3x3 matrix of non-coplanar lattice vectors.",
                    fix_hint="Pass the lattice vectors a, b, c as rows in Å, or cell=None.",
                )
            if frac is None:
                frac = _frozen(np.linalg.solve(cell.T, cart.T).T)
        elif frac is not None:
            fail(
                "Structure: frac was given without a cell.",
                fix_hint="Pass the cell with fractional coordinates, or cart only for a molecule.",
            )
        if frac is not None and frac.shape != (n, 3):
            fail(
                f"Structure: frac has shape {frac.shape}, expected ({n}, 3).",
                fix_hint="Give one fractional (x, y, z) row per symbol.",
            )
        if not np.all(np.isfinite(cart)):
            fail("Structure: coordinates contain NaN or inf.", fix_hint="Remove or fix those sites.")
        occ = _frozen(self.occupancy) if self.occupancy is not None else None
        if occ is not None and occ.shape != (n,):
            fail(
                f"Structure: occupancy has shape {occ.shape}, expected ({n},).",
                fix_hint="Give one occupancy per site, or None for fully occupied sites.",
            )
        labels = tuple(str(x) for x in self.labels) if self.labels is not None else None
        if labels is not None and len(labels) != n:
            fail("Structure: labels length differs from symbols.", fix_hint="One label per site.")
        sg = self.spacegroup
        if sg is not None and not isinstance(sg, SpaceGroup):
            sg = SpaceGroup(*sg) if isinstance(sg, (tuple, list)) else SpaceGroup(str(sg), None)
        _set(self, "symbols", symbols)
        _set(self, "cart", cart)
        _set(self, "cell", cell)
        _set(self, "frac", frac)
        _set(self, "occupancy", occ)
        _set(self, "labels", labels)
        _set(self, "spacegroup", sg)
        _set(self, "source", _source(self.source))
        if not self.formula:
            from .._geometry import _formula

            _set(self, "formula", _formula(symbols, occ, reduce=cell is not None))

    def __len__(self) -> int:
        return len(self.symbols)

    @property
    def periodic(self) -> bool:
        return self.cell is not None


XKind = Literal["two_theta", "q", "d"]


@dataclass(frozen=True, eq=False)
class Pattern:
    """A powder diffraction pattern. ``reflections`` is an optional (n,) array of tick positions
    in the same units as ``x``."""

    x: np.ndarray
    y: np.ndarray
    sigma: np.ndarray | None = None
    x_kind: XKind = "two_theta"
    wavelength: float | None = None
    calculated: np.ndarray | None = None
    background: np.ndarray | None = None
    reflections: np.ndarray | None = None
    source: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        x = _frozen(self.x, ndim=1)
        y = _frozen(self.y, ndim=1)
        n = len(x)
        if n == 0:
            fail("Pattern: no data points.", fix_hint="Check that the file holds a data table.")
        _same_length("Pattern", n, y, "y")
        if self.x_kind not in ("two_theta", "q", "d"):
            fail(f"Pattern: x_kind {self.x_kind!r} is not one of two_theta, q, d.",
                 fix_hint="Use x_kind='two_theta', 'q' or 'd'.")
        for name in ("sigma", "calculated", "background"):
            arr = _frozen(getattr(self, name), ndim=1)
            _same_length("Pattern", n, arr, name)
            _set(self, name, arr)
        _set(self, "x", x)
        _set(self, "y", y)
        _set(self, "reflections", _frozen(self.reflections, ndim=1))
        _set(self, "wavelength", None if self.wavelength is None else float(self.wavelength))
        _set(self, "source", _source(self.source))

    def __len__(self) -> int:
        return len(self.x)


@dataclass(frozen=True, eq=False)
class Spectrum:
    """A 1-D spectrum. ``x_kind`` is one of wavenumber, wavelength, energy, binding_energy,
    chemical_shift, frequency, mz, two_theta, other. Units use C9 markup (``cm^-1``)."""

    x: np.ndarray
    y: np.ndarray
    x_kind: str = "other"
    x_unit: str = ""
    y_unit: str = ""
    source: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        x = _frozen(self.x, ndim=1)
        y = _frozen(self.y, ndim=1)
        if len(x) == 0:
            fail("Spectrum: no data points.", fix_hint="Check that the file holds spectral data.")
        _same_length("Spectrum", len(x), y, "y")
        _set(self, "x", x)
        _set(self, "y", y)
        _set(self, "source", _source(self.source))

    def __len__(self) -> int:
        return len(self.x)


@dataclass(frozen=True, eq=False)
class Echem:
    """Electrochemistry time series. ``mode``: cv, gcd, ca, cp, lsv, ocv, peis or other.
    ``cycle`` is an int array (0-based where the instrument counts from 0)."""

    potential: np.ndarray
    current: np.ndarray | None = None
    time: np.ndarray | None = None
    cycle: np.ndarray | None = None
    capacity: np.ndarray | None = None
    mode: str = "other"
    reference: str | None = None
    source: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        e = _frozen(self.potential, ndim=1)
        n = len(e)
        if n == 0:
            fail("Echem: no data points.", fix_hint="Check that the file holds a data table.")
        for name in ("current", "time", "capacity"):
            arr = _frozen(getattr(self, name), ndim=1)
            if arr is not None and len(arr) != n:
                fail(f"Echem: {name} length {len(arr)} differs from potential ({n}).",
                     fix_hint="Give every column one value per point.")
            _set(self, name, arr)
        cyc = _frozen(self.cycle, dtype=int, ndim=1)
        if cyc is not None and len(cyc) != n:
            fail("Echem: cycle length differs from potential.", fix_hint="One value per point.")
        _set(self, "potential", e)
        _set(self, "cycle", cyc)
        _set(self, "source", _source(self.source))

    def __len__(self) -> int:
        return len(self.potential)


@dataclass(frozen=True, eq=False)
class Impedance:
    """Impedance spectrum; see the module docstring for the sign of ``z_imag``."""

    frequency: np.ndarray
    z_real: np.ndarray
    z_imag: np.ndarray
    source: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        f = _frozen(self.frequency, ndim=1)
        n = len(f)
        if n == 0:
            fail("Impedance: no data points.", fix_hint="Check that the file holds EIS data.")
        for name in ("z_real", "z_imag"):
            arr = _frozen(getattr(self, name), ndim=1)
            if len(arr) != n:
                fail(f"Impedance: {name} length differs from frequency.",
                     fix_hint="Give every column one value per frequency.")
            _set(self, name, arr)
        _set(self, "frequency", f)
        _set(self, "source", _source(self.source))

    def __len__(self) -> int:
        return len(self.frequency)


@dataclass(frozen=True, eq=False)
class Image:
    """A micrograph. ``data`` is (H, W) or (H, W, C); ``nm_per_px`` is None when uncalibrated."""

    data: np.ndarray
    nm_per_px: float | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    source: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        arr = np.array(self.data, copy=True)
        if arr.ndim not in (2, 3) or arr.size == 0:
            fail(f"Image: data has shape {arr.shape}, expected (H, W) or (H, W, C).",
                 fix_hint="Pass a single 2-D image (or one with a colour axis last).")
        arr.flags.writeable = False
        _set(self, "data", arr)
        if self.nm_per_px is not None:
            v = float(self.nm_per_px)
            if not np.isfinite(v) or v <= 0:
                fail(f"Image: nm_per_px {self.nm_per_px!r} must be a positive number.",
                     fix_hint="Pass the pixel size in nm, or None when it is unknown.")
            _set(self, "nm_per_px", v)
        _set(self, "meta", dict(self.meta or {}))
        _set(self, "source", _source(self.source))


Dataset = Structure | Pattern | Spectrum | Echem | Impedance | Image
