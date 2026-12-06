"""The core every mintmatter panel kind is built on.

* :class:`Fact`: one structured, computed (or supplied) quantity a panel states.
* :class:`MatterCtx`: what a draw callback gets: theme, type scale, sizes for the target.
* :func:`matter_kind`: registers a builder as the mintfig panel kind ``matter.<name>``,
  checks its arguments, decodes loaded specs and records the call as the panel's spec.
* :func:`matter_panel`: builds the data-carrying :class:`mintfig.Panel`.
* :func:`fail` and the ``as_*`` / :func:`same_length` validators: bad input becomes
  :class:`mintfig.ExplainError` with a ``fix_hint`` at construction.
* :func:`to_jsonable` / :func:`from_jsonable`: the JSON codec for panel arguments.
"""

from __future__ import annotations

import base64
import contextvars
import difflib
import functools
import hashlib
import inspect
import math
import os
import re
import zlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, NoReturn

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import to_rgb
from matplotlib.transforms import Bbox
from mintfig._explain.core import PT_TO_MM, ExplainError, Panel, _Ctx, _fit_axes, _Sizes
from mintfig.explainer import register_kind
from mintfig.themes import Theme

from ._text import chem

__all__ = [
    "ARRAY_INLINE_MAX",
    "CLAIM_ALIASES",
    "QUANTITY_LABELS",
    "Fact",
    "MatterCtx",
    "MatterInfo",
    "as_1d",
    "as_2d",
    "as_float",
    "as_pairs",
    "as_range",
    "check_supplied",
    "data",
    "fact_mismatch_issue",
    "fact_quantity",
    "facts",
    "fail",
    "from_jsonable",
    "is_dataset_series",
    "kind_arguments",
    "matter_kind",
    "matter_kinds",
    "matter_panel",
    "one_of",
    "rebuild",
    "same_length",
    "to_jsonable",
]

#: Arrays with more elements than this are stored compressed (``$array``) in a spec.
ARRAY_INLINE_MAX = 20_000

#: The shortest plot (screen mm, before the target's type scale) a stretching panel is
#: compressed to when no ``min_height_mm`` is given.
MIN_READABLE_MM = 30.0

_CURRENT_KIND: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "mintmatter_kind", default=None
)


# --------------------------------------------------------------------------- #
# Errors and validation
# --------------------------------------------------------------------------- #


def fail(message: str, fix_hint: str, *, rule: str = "matter_bad_input") -> NoReturn:
    """Raise :class:`mintfig.ExplainError`, prefixed with the kind being built.

    The one error helper for the package: ``fail(msg, hint)`` and the readers'
    ``fail(msg, fix_hint=hint)`` are the same call (``io._errors.fail`` is this function).
    """
    kind = _CURRENT_KIND.get()
    raise ExplainError(f"{kind}: {message}" if kind else message, fix_hint=fix_hint, rule=rule)


def _type_name(value: object) -> str:
    return type(value).__name__


def as_1d(
    value: Any,
    name: str,
    *,
    min_len: int = 2,
    allow_nan: bool = False,
    positive: bool = False,
) -> np.ndarray:
    """A 1-D float array of at least ``min_len`` values; ``allow_nan`` permits gaps (not all)."""
    if value is None:
        fail(f"{name} is required.", f"Pass {name}= as a list or 1-D array of numbers.")
    if isinstance(value, (str, bytes, Mapping)) or np.isscalar(value):
        fail(
            f"{name} must be a sequence of numbers, got {_type_name(value)}.",
            f"Pass {name}= as a list or 1-D NumPy array of numbers.",
        )
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        fail(
            f"{name} contains values that are not numbers.",
            f"Pass only numbers in {name}= (use NaN or None for a missing point).",
        )
    if arr.ndim != 1:
        fail(
            f"{name} must be one-dimensional, got shape {tuple(arr.shape)}.",
            f"Pass one value per point in {name}= (flatten it, or pass one column).",
        )
    if arr.size == 0:
        fail(f"{name} is empty.", f"Pass at least {min_len} values in {name}=.")
    if arr.size < min_len:
        fail(f"{name} has {arr.size} value(s); at least {min_len} are needed.", f"Pass at least {min_len} values in {name}=.")
    if np.isinf(arr).any():
        fail(f"{name} contains infinite values.", f"Replace inf in {name}= with finite numbers or NaN.")
    nan = np.isnan(arr)
    if nan.all():
        fail(f"{name} is all NaN.", f"Pass measured values in {name}=; every value is missing.")
    if nan.any() and not allow_nan:
        fail(
            f"{name} has {int(nan.sum())} NaN value(s).",
            f"Remove or fill the missing points in {name}= (every value must be finite).",
        )
    if positive and (arr[~nan] <= 0).any():
        fail(f"{name} must be positive.", f"Pass only values > 0 in {name}=.")
    return arr


def as_2d(
    value: Any,
    name: str,
    *,
    min_shape: tuple[int, int] = (1, 2),
    allow_nan: bool = False,
) -> np.ndarray:
    """A 2-D float array at least ``min_shape``; ``allow_nan`` permits gaps (not all)."""
    if value is None:
        fail(f"{name} is required.", f"Pass {name}= as a 2-D array (list of rows) of numbers.")
    if isinstance(value, (str, bytes, Mapping)) or np.isscalar(value):
        fail(
            f"{name} must be a 2-D array of numbers, got {_type_name(value)}.",
            f"Pass {name}= as a list of equal-length rows or a 2-D NumPy array.",
        )
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        fail(
            f"{name} is ragged or contains values that are not numbers.",
            f"Pass {name}= as equal-length rows of numbers.",
        )
    if arr.ndim != 2:
        fail(f"{name} must be 2-D, got shape {tuple(arr.shape)}.", f"Pass {name}= as a list of rows.")
    if arr.shape[0] < min_shape[0] or arr.shape[1] < min_shape[1]:
        fail(
            f"{name} has shape {tuple(arr.shape)}; at least {min_shape} is needed.",
            f"Pass at least {min_shape[0]} row(s) of {min_shape[1]} values in {name}=.",
        )
    if np.isinf(arr).any():
        fail(f"{name} contains infinite values.", f"Replace inf in {name}= with finite numbers or NaN.")
    nan = np.isnan(arr)
    if nan.all():
        fail(f"{name} is all NaN.", f"Pass measured values in {name}=.")
    if nan.any() and not allow_nan:
        fail(f"{name} has {int(nan.sum())} NaN value(s).", f"Fill or remove the missing values in {name}=.")
    return arr


def same_length(**arrays: Any) -> int:
    """The shared length of ``arrays`` (None entries skipped); mismatches fail naming each."""
    lengths = {k: len(v) for k, v in arrays.items() if v is not None}
    if len(set(lengths.values())) > 1:
        shown = ", ".join(f"{k}={n}" for k, n in lengths.items())
        fail(
            f"lengths differ ({shown}).",
            f"Pass one value per point: {', '.join(lengths)} must have the same length.",
            rule="matter_length_mismatch",
        )
    return next(iter(lengths.values()), 0)


def as_float(
    value: Any,
    name: str,
    *,
    positive: bool = False,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    """One finite number, optionally bounded."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        fail(f"{name} must be a number, got {_type_name(value)}.", f"Pass {name}= as a number.")
    out = float(value)
    if not math.isfinite(out):
        fail(f"{name} must be finite, got {out}.", f"Pass a finite number for {name}=.")
    if positive and out <= 0:
        fail(f"{name} must be positive, got {out:g}.", f"Pass {name}= > 0.")
    if minimum is not None and out < minimum:
        fail(f"{name} must be at least {minimum:g}, got {out:g}.", f"Pass {name}= >= {minimum:g}.")
    if maximum is not None and out > maximum:
        fail(f"{name} must be at most {maximum:g}, got {out:g}.", f"Pass {name}= <= {maximum:g}.")
    return out


def as_range(value: Any, name: str, *, increasing: bool = True) -> tuple[float, float]:
    """A ``(low, high)`` pair of finite, distinct numbers (``increasing=False``: any order)."""
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Iterable):
        fail(f"{name} must be a (low, high) pair, got {_type_name(value)}.", f"Pass {name}=(low, high).")
    items = list(value)
    if len(items) != 2:
        fail(f"{name} must have two values, got {len(items)}.", f"Pass {name}=(low, high).")
    lo, hi = (as_float(v, name) for v in items)
    if lo == hi or (increasing and lo > hi):
        fail(f"{name}=({lo:g}, {hi:g}) is not an increasing range.", f"Pass {name}=(low, high) with low < high.")
    return lo, hi


def as_pairs(
    value: Any,
    name: str,
    *,
    second: type = str,
    within: tuple[float, float] | None = None,
) -> list[tuple[float, Any]]:
    """``[(position, label_or_number), ...]``: each position a finite number.

    ``second=str`` takes a label, ``second=float`` a finite number. ``within`` fails a
    position outside ``(low, high)``.
    """
    if value is None:
        return []
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        fail(
            f"{name} must be a list of (position, {second.__name__}) pairs, got {_type_name(value)}.",
            f"Pass {name}=[(x1, ...), (x2, ...)].",
        )
    items = list(value.items()) if isinstance(value, Mapping) else list(value)
    out: list[tuple[float, Any]] = []
    for i, item in enumerate(items):
        if isinstance(item, (str, bytes)) or not isinstance(item, Sequence) or len(item) != 2:
            fail(
                f"{name}[{i}] must be a (position, {second.__name__}) pair, got {item!r}.",
                f"Pass {name}=[(x1, ...), (x2, ...)].",
            )
        pos = as_float(item[0], f"{name}[{i}] position")
        if second is str:
            if not isinstance(item[1], str) or not item[1].strip():
                fail(f"{name}[{i}] needs a text label, got {item[1]!r}.", f"Pass {name}=[(x, 'label'), ...].")
            other: Any = item[1]
        else:
            other = as_float(item[1], f"{name}[{i}] value")
        if within is not None and not (min(within) <= pos <= max(within)):
            fail(
                f"{name}[{i}] at {pos:g} lies outside the data range {min(within):g} to {max(within):g}.",
                f"Drop it, or extend the data to cover {pos:g}.",
            )
        out.append((pos, other))
    return out


def one_of(value: Any, name: str, choices: Sequence[str]) -> str:
    """``value`` if it is one of ``choices``; otherwise fail naming them."""
    if not isinstance(value, str) or value not in choices:
        close = difflib.get_close_matches(str(value), list(choices), n=1)
        hint = f"Did you mean {close[0]!r}? " if close else ""
        fail(f"{name}={value!r} is not one of {', '.join(map(repr, choices))}.", f"{hint}Use one of: {', '.join(choices)}.")
    return value


# --------------------------------------------------------------------------- #
# JSON codec
# --------------------------------------------------------------------------- #


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _encode_array(arr: np.ndarray) -> dict[str, Any]:
    little = arr.astype(arr.dtype.newbyteorder("<"), copy=False)
    return {
        "$array": {
            "dtype": little.dtype.str,
            "shape": list(arr.shape),
            "zlib_b64": base64.b64encode(zlib.compress(np.ascontiguousarray(little).tobytes(), 6)).decode("ascii"),
        }
    }


def to_jsonable(value: Any) -> Any:
    """Plain JSON for a panel argument (C7).

    Arrays up to :data:`ARRAY_INLINE_MAX` elements become nested lists (NaN -> None);
    larger numeric arrays become an exact ``{"$array": ...}``; a :class:`os.PathLike`
    becomes ``{"$file": {"path", "sha256"}}``. Raises ``TypeError`` for anything else.
    """
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        out = float(value)
        return out if math.isfinite(out) else None
    if isinstance(value, os.PathLike):
        path = Path(value)
        if not path.is_file():
            fail(f"file {str(path)!r} does not exist.", "Pass the path of an existing file.", rule="matter_file_missing")
        return {"$file": {"path": os.fspath(value), "sha256": _sha256(path)}}
    if isinstance(value, Mapping):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        if value.dtype.kind in "biuf" and value.size > ARRAY_INLINE_MAX:
            return _encode_array(value)
        return to_jsonable(value.tolist())
    if isinstance(value, (list, tuple)):
        if len(value) > ARRAY_INLINE_MAX:
            try:
                arr = np.asarray(value)
            except (TypeError, ValueError):
                arr = None
            if arr is not None and arr.dtype.kind in "biuf":
                return _encode_array(arr)
        return [to_jsonable(v) for v in value]
    if hasattr(value, "tolist") and not isinstance(value, type):
        return to_jsonable(value.tolist())
    raise TypeError(f"{_type_name(value)} is not JSON-serialisable")


def from_jsonable(value: Any) -> Any:
    """Inverse of :func:`to_jsonable`: ``$array`` -> ndarray, ``$file`` -> verified Path."""
    if isinstance(value, Mapping):
        if set(value) == {"$array"}:
            meta = value["$array"]
            try:
                raw = zlib.decompress(base64.b64decode(meta["zlib_b64"]))
                arr = np.frombuffer(raw, dtype=np.dtype(meta["dtype"])).reshape(meta["shape"])
            except (KeyError, TypeError, ValueError, zlib.error) as exc:
                fail(
                    f"a $array value could not be decoded ({exc}).",
                    "Re-export the spec with Explanation.to_spec(); do not edit $array payloads.",
                    rule="matter_bad_spec",
                )
            return arr.astype(arr.dtype.newbyteorder("="))
        if set(value) == {"$file"}:
            meta = value["$file"]
            path = Path(str(meta.get("path", "")))
            if not path.is_file():
                fail(
                    f"the spec references {str(path)!r}, which does not exist.",
                    "Restore the file at that path (relative paths are read from the working directory).",
                    rule="matter_file_missing",
                )
            if meta.get("sha256") and _sha256(path) != meta["sha256"]:
                fail(
                    f"{str(path)!r} changed since the spec was written (SHA-256 differs).",
                    "Restore the original file, or rebuild the panel from the new file to record its hash.",
                    rule="matter_file_changed",
                )
            return path
        if set(value) == {"$repr"}:
            fail(
                f"the spec holds an argument that was not serialisable ({value['$repr']}).",
                "Rebuild the panel from arrays, numbers, strings or file paths.",
                rule="matter_bad_spec",
            )
        return {k: from_jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [from_jsonable(v) for v in value]
    return value


# --------------------------------------------------------------------------- #
# Facts
# --------------------------------------------------------------------------- #

#: How a fact's ``quantity`` is read out in its sentence (plain text). Kinds add theirs.
QUANTITY_LABELS: dict[str, str] = {
    "band_gap": "Band gap",
    "r_wp": "Rwp",
    "r_p": "Rp",
    "chi2": "χ²",
    "gof": "GOF",
    "mae": "MAE",
    "rmse": "RMSE",
    "r2": "R²",
    "activation_energy": "Activation energy",
    "two_theta": "2θ",
    "d_spacing": "d-spacing",
    "fwhm": "FWHM",
    "strongest_reflection": "Strongest reflection",
    "indexed_reflections": "Indexed reflections",
}


def _with_unit(text: str, unit: str) -> str:
    """``text`` and a plain-form ``unit`` with the SI space ("3520 m² g⁻¹"), none before % or °."""
    if not unit:
        return text
    return f"{text}{unit}" if unit in {"%", "°"} or unit.startswith("%") else f"{text} {unit}"


def _fmt_value(value: float | str) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return str(int(value))
    v = float(value)
    if not math.isfinite(v):
        return "n/a"
    text = f"{v:.4g}" if abs(v) < 1e5 else f"{v:.3e}"
    return text.replace("-", "\N{MINUS SIGN}")


@dataclass(frozen=True)
class Fact:
    """One quantity a panel states, with where it came from (C5)."""

    quantity: str
    value: float | str
    unit: str = ""
    item: str | None = None
    method: str = ""
    provenance: Literal["computed", "supplied"] = "computed"
    text: str | None = None

    def sentence(self) -> str:
        """The plain-text sentence mintfig reads out (``panel.facts``)."""
        if self.text:
            return chem(self.text, "plain")
        label = QUANTITY_LABELS.get(self.quantity, self.quantity.replace("_", " "))
        head = chem(label, "plain") + (f" of {chem(self.item, 'plain')}" if self.item else "")
        out = f"{head}: {_with_unit(_fmt_value(self.value), chem(self.unit, 'plain'))}"
        notes = [chem(self.method, "plain")] if self.method else []
        if self.provenance == "supplied":
            notes.append("supplied, not computed from the plotted data")
        return out + (f" ({'; '.join(notes)})" if notes else "")

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        if isinstance(out["value"], (np.floating, np.integer)):
            out["value"] = out["value"].item()
        out["sentence"] = self.sentence()
        return out


def fact_mismatch_issue(computed: Fact, supplied: Fact, tolerance: str) -> dict[str, Any]:
    """The ``matter_fact_mismatch`` warning for a supplied value the data contradicts."""
    label = chem(QUANTITY_LABELS.get(computed.quantity, computed.quantity), "plain")
    unit = chem(computed.unit, "plain")
    return {
        "rule": "matter_fact_mismatch",
        "severity": "warning",
        "blocks_ship": False,
        "message": (
            f"Supplied {label} = {_with_unit(_fmt_value(supplied.value), unit)} disagrees with "
            f"{_with_unit(_fmt_value(computed.value), unit)} computed from the plotted data "
            f"({computed.method or 'computed'}; tolerance {tolerance})."
        ),
        "fix_hint": (
            f"Quote the computed {label}, or check the supplied value comes from the same "
            "data and definition (weighting, background, excluded regions)."
        ),
    }


def check_supplied(
    computed: Fact,
    value: Any,
    *,
    rel_tol: float = 0.1,
    abs_tol: float = 0.0,
    method: str = "supplied by the caller",
) -> tuple[Fact, dict[str, Any] | None]:
    """The supplied twin of ``computed``, plus a ``matter_fact_mismatch`` issue if they
    disagree by more than ``max(rel_tol * |computed|, abs_tol)``."""
    supplied = replace(computed, value=value, method=method, provenance="supplied", text=None)
    try:
        sv, cv = float(value), float(computed.value)
    except (TypeError, ValueError):
        return supplied, None
    tol = max(rel_tol * abs(cv), abs_tol)
    if math.isfinite(sv) and math.isfinite(cv) and abs(sv - cv) <= tol:
        return supplied, None
    shown = f"±{rel_tol:.0%}" + (f" or ±{_with_unit(_fmt_value(abs_tol), chem(computed.unit, 'plain'))}" if abs_tol else "")
    return supplied, fact_mismatch_issue(computed, supplied, shown)


def data(obj: Any) -> dict[str, Any]:
    """The validated arrays and derived values a mintmatter panel computed (what the audit
    reads), as a new dict. For a figure (``mm.render`` / ``mint.explain`` result, or a
    ``Manuscript``): ``{panel key: data}``, ``{}`` for a panel that is not a mintmatter kind.
    Internal entries (names starting with ``_``) are left out."""

    def one(panel: Any) -> dict[str, Any]:
        return {k: v for k, v in dict(getattr(panel, "matter_data", None) or {}).items() if not str(k).startswith("_")}

    exp = getattr(obj, "explanation", obj)
    panels = getattr(exp, "panels", None)
    if isinstance(panels, Mapping):
        return {key: one(p) for key, p in panels.items()}
    if isinstance(obj, Panel):
        return one(obj)
    raise ExplainError(
        f"data() needs a mintmatter panel or a figure, got {_type_name(obj)}.",
        fix_hint="Pass the panel (mm.xrd(...)) or the figure returned by mm.render(...).",
    )


def facts(exp: Any) -> dict[str, list[Fact]]:
    """Every panel's structured facts, keyed by panel key (``[]`` for non-matter panels)."""
    panels = getattr(exp, "panels", None)
    if not isinstance(panels, Mapping):
        raise ExplainError(
            f"facts() needs a mint.Explanation, got {_type_name(exp)}.",
            fix_hint="Pass the figure returned by mm.render(...) or mint.explain(...).",
        )
    return {key: list(getattr(p, "matter_facts", ())) for key, p in panels.items()}


#: Words a takeaway uses for a quantity, beyond its label (``QUANTITY_LABELS``): mintfig's
#: claim check binds a number to the quantity its clause names by any of them. Kinds may
#: add theirs. A one-letter word ("a", "n") binds only when "=" follows it.
CLAIM_ALIASES: dict[str, tuple[str, ...]] = {
    # electronic structure
    "band_gap": ("band gap", "bandgap", "gap", "Eg", "E_g", "semiconductor with"),
    "direct_gap": ("direct gap",),
    "vbm": ("VBM", "valence-band maximum", "valence band maximum", "valence band top"),
    "cbm": ("CBM", "conduction-band minimum", "conduction band minimum", "conduction band bottom"),
    # diffraction
    "r_wp": ("Rwp", "R_wp", "R-wp", "weighted-profile R", "weighted residual", "weighted R-factor"),
    "r_p": ("Rp", "R_p", "profile R", "profile residual"),
    "chi2": ("χ²", "χ2", "chi2", "chi-squared", "chi squared", "goodness of fit"),
    "strongest_reflection": ("strongest reflection", "strongest peak", "most intense peak", "main peak",
                             "most intense", "dominated by", "strongest line"),
    "indexed_reflections": ("indexed reflections", "reflections"),
    # structures
    "cell_a": ("a", "lattice parameter", "lattice constant", "cell edge", "cell parameter", "edge length", "on a side"),
    "cell_b": ("b",),
    "cell_c": ("c",),
    "cell_volume": ("cell volume", "unit-cell volume", "V", "volume"),
    "mean_bond_length": ("bond length", "mean bond length", "distance", "bond distance", "bonds"),
    "coordination_number": ("coordination number", "CN", "coordination", "coordinated"),
    "molar_mass": ("molar mass", "molecular weight", "molecular mass", "weighs", "mass", "MW"),
    # parity / ML
    "mae": ("MAE", "mean absolute error", "off by", "error", "typical error", "average error"),
    "rmse": ("RMSE", "root-mean-square error", "RMS error", "RMS"),
    "r2": ("R²", "R2", "R^2", "coefficient of determination"),
    "max_abs_error": ("max error", "maximum error", "largest error", "worst-case error", "worst error"),
    "n_points": ("n", "pairs", "data points"),
    # kinetics and transport
    "activation_energy": ("activation energy", "Ea", "E_a", "activation barrier", "barrier", "migration barrier"),
    "conductivity": ("conductivity", "σ", "conducts", "ionic conductivity"),
    "tafel_slope": ("Tafel slope", "Tafel", "per decade", "dec⁻¹"),
    "exchange_current_density": ("exchange current", "exchange current density", "j0", "i0"),
    # electrochemistry
    "e_half": ("E½", "E1/2", "E_1/2", "E_{1/2}", "half-wave potential", "half-wave", "midpoint potential",
               "formal potential", "redox potential", "centred at", "centered at"),
    "delta_e_p": ("ΔEp", "ΔE_p", "peak separation", "peak-to-peak separation", "separated by", "apart"),
    "e_pa": ("Epa", "E_pa", "anodic peak potential", "anodic peak"),
    "e_pc": ("Epc", "E_pc", "cathodic peak potential", "cathodic peak"),
    "i_pa": ("ipa", "i_pa", "anodic peak current"),
    "i_pc": ("ipc", "i_pc", "cathodic peak current"),
    "r_ct": ("Rct", "R_ct", "charge-transfer resistance", "charge transfer resistance", "charge transfer",
             "semicircle", "arc"),
    "rct_change": ("Rct", "R_ct", "charge-transfer resistance", "charge transfer resistance"),
    "r_s": ("Rs", "R_s", "series resistance", "solution resistance", "ohmic resistance", "high-frequency intercept"),
    "apex_frequency": ("apex frequency", "characteristic frequency", "relaxation frequency", "peak frequency"),
    "overpotential": ("overpotential", "η", "driving force", "beyond the equilibrium potential", "beyond equilibrium"),
    "overpotential_difference": ("overpotential difference", "lower overpotential", "less overpotential"),
    "potential_at_benchmark": ("benchmark current", "benchmark", "reaches 10 mA cm⁻²"),
    # batteries
    "capacity_retention": ("retention", "capacity retention", "retains", "keeps", "of its capacity", "capacity retained"),
    "discharge_capacity": ("discharge capacity", "discharge", "delivers", "gives back"),
    "charge_capacity": ("charge capacity", "charges to"),
    "initial_capacity": ("initial capacity", "first-cycle capacity", "initial discharge capacity"),
    "coulombic_efficiency": ("coulombic efficiency", "CE", "efficiency", "comes back"),
    "mean_coulombic_efficiency": ("mean coulombic efficiency", "average CE", "mean CE", "average efficiency"),
    "rate_capacity": ("capacity", "stores", "delivers"),
    "high_rate_retention": ("retains", "keeps", "retention", "top rate", "fastest rate", "highest rate"),
    "capacity_recovery": ("recovers", "recovery", "capacity recovered"),
    "dqdv_peak": ("dQ/dV peak", "redox peak", "transition"),
    "dqdv_peak_shift": ("dQ/dV peak shift", "peak shift", "shifts"),
    "average_discharge_voltage": ("average voltage", "mean voltage", "discharge voltage", "average discharge voltage"),
    "voltage_hysteresis": ("hysteresis", "polarisation", "polarization", "voltage gap"),
    # catalysis
    "limiting_step_dg": ("ΔG", "limiting-step ΔG", "limiting step", "uphill", "hardest step", "rate-limiting step"),
    "volcano_apex": ("apex", "volcano apex", "volcano peak", "activity peaks", "optimum", "best catalysts"),
    # thermodynamics and sorption
    "formation_energy": ("formation energy", "ΔHf", "ΔH_f", "Ef", "E_f", "formation enthalpy", "enthalpy of formation",
                         "deepest", "most stable"),
    "energy_above_hull": ("energy above hull", "energy above the hull", "above the hull", "above hull", "E_hull",
                          "Ehull", "E_above_hull", "metastable by", "unstable by", "decomposition energy",
                          "decompose"),
    "bet_area": ("BET area", "BET surface area", "surface area", "specific surface area", "BET", "surface"),
    "pore_volume": ("pore volume",),
    "uptake": ("uptake", "adsorbs", "holds", "takes up"),
    "uptake_ratio": ("uptake", "uptake ratio"),
    "temperature": ("temperature",),
    # microscopy
    "d_spacing": ("d-spacing", "d spacing", "interplanar spacing", "lattice spacing", "fringe spacing", "d",
                  "repeat every", "fringes", "spacing", "period"),
    "caliper_length": ("caliper",),
    "scale_bar": ("scale bar",),
    # spectroscopy
    "peak_position": ("peak position", "peak", "band position", "stretch", "line", "appears at", "found at",
                      "sits at"),
    "fwhm": ("FWHM", "full width at half maximum", "linewidth", "width"),
    "area_fraction": ("area fraction", "fraction of the area", "makes up", "share", "of the signal", "comes from"),
    "doublet_splitting": ("splitting", "spin-orbit splitting", "doublet splitting", "split by"),
    "doublet_area_ratio": ("area ratio", "doublet ratio", "branching ratio"),
    "peak_shift": ("shift", "peak shift", "moves", "drifts", "shifts"),
    # screening, maps
    "maximum": ("highest", "maximum", "tops", "largest"),
    "minimum": ("lowest", "minimum", "smallest"),
    "extreme": ("highest", "lowest", "top", "stiffest", "lightest", "heaviest", "densest", "strongest", "reach"),
    "pareto_front": ("Pareto front", "Pareto-optimal", "Pareto optimal", "non-dominated", "on the front"),
    "candidates": ("candidates", "screened"),
    # ---- kinds added in round 3 (xas, insitu, eds, dynamics, ml, phase) -----------
    # xas
    "edge_shift": ("edge shift", "edge sits", "edge moves", "absorption edge", "shift"),
    "oxidation_state": ("oxidation state", "valence", "average valence"),
    "e0": ("E0", "E_0", "edge energy", "edge position"),
    "white_line_energy": ("white line", "white-line energy"),
    "white_line_intensity": ("white-line intensity", "white-line height"),
    "pre_edge_energy": ("pre-edge", "pre-edge peak"),
    "r_peak": ("R-space peak", "|χ(R)|", "shell", "feature"),
    "exafs_r_factor": ("R-factor", "EXAFS R-factor", "fit quality"),
    "path_length": ("path length", "path distance", "distance", "bond length"),
    "sigma2": ("σ²", "Debye–Waller", "Debye-Waller"),
    # insitu
    "reflection_first": ("first scan", "starts at"),
    "reflection_last": ("last scan", "ends at"),
    "appears_at": ("appears", "first appears", "emerges", "onset"),
    # eds
    "mean_intensity": ("mean intensity", "counts", "averages"),
    "correlation": ("correlation", "correlate", "correlates", "tracks", "r"),
    "plateau_left": ("plateau", "sits at", "holds", "far from the interface"),
    "plateau_right": ("plateau", "sits at", "holds", "far from the interface"),
    "interface_width": ("interface width", "wide", "falls off across", "width"),
    "interface_position": ("interface position", "interface at"),
    "profile_length": ("profile length", "line length"),
    "pixel_size": ("pixel size", "nm per pixel", "per pixel"),
    # dynamics
    "diffusion_coefficient": ("diffusion coefficient", "diffusivity", "D", "diffuses"),
    "msd_exponent": ("exponent", "α", "log–log slope", "slope", "grows as"),
    "ne_conductivity": ("Nernst–Einstein", "Nernst-Einstein", "would conduct"),
    "max_frequency": ("highest frequency", "maximum frequency", "top of the spectrum"),
    "acoustic_optical_gap": ("acoustic–optical gap", "acoustic-optical gap", "phonon gap",
                             "between acoustic and optical", "separates acoustic and optical"),
    "max_imaginary_frequency": ("imaginary frequency", "imaginary mode", "soft mode", "imaginary", "unstable"),
    "rms_frequency_difference": ("RMS difference", "RMS frequency difference", "differ by"),
    "max_frequency_difference": ("largest frequency difference", "largest difference"),
    "first_peak_position": ("first peak", "first-shell peak", "first shell", "neighbours sit at",
                            "nearest-neighbour distance", "nearest neighbour"),
    "first_peak_height": ("first-peak height", "peak height"),
    "first_minimum": ("first minimum", "cutoff"),
    "peak_position_difference": ("peak position difference", "peaks differ by"),
    # ml
    "final_error": ("error", "final error", "ends at", "falls to"),
    "learning_exponent": ("learning exponent", "scaling exponent", "power law"),
    "target_training_size": ("training points", "training structures", "training-set size", "to reach"),
    "data_efficiency_ratio": ("data-efficient", "data efficiency", "times fewer", "factor of", "less data"),
    "p95_abs_error": ("95th percentile", "P95", "p95"),
    "fraction_beyond_tolerance": ("beyond", "outside the tolerance", "miss by more than", "outliers", "past"),
    # phase diagrams
    "invariant_temperature": ("eutectic temperature", "peritectic temperature", "eutectic", "peritectic",
                              "melts at", "invariant"),
    "invariant_composition": ("eutectic composition", "peritectic composition", "lies at"),
    "phase_fraction": ("phase fraction", "lever rule", "fraction"),
}

#: The table above as written here; ``fact_quantity`` reads it beside ``CLAIM_ALIASES`` so a
#: kind's own ``CLAIM_ALIASES.update`` adds words without dropping these.
_CORE_ALIASES: dict[str, tuple[str, ...]] = dict(CLAIM_ALIASES)

#: How a quantity is read when it is not a level (mintfig ``Panel.quantities`` ``how``).
_QUANTITY_HOW = {
    "rct_change": "relative",
    "uptake_ratio": "ratio",
    "data_efficiency_ratio": "ratio",
    "peak_shift": "difference",
    "dqdv_peak_shift": "difference",
    "edge_shift": "difference",
    "overpotential_difference": "difference",
    "peak_position_difference": "difference",
}
_SYMBOL_TAIL = re.compile(r"^(?P<head>.+?)\s+(?P<sym>\S*(?:[A-Z].*[A-Za-z0-9½²]|[α-ωΑ-ΩΔη½]\S*))$")


def fact_quantity(fact: Fact) -> dict[str, Any] | None:
    """The ``Panel.quantities`` entry mintfig's claim check reads for a numeric ``fact``
    (None for a text-valued one): its label, value, unit, item, the words a takeaway
    uses for it and whether it was computed or supplied."""
    value = fact.value
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        return None
    v = float(value)
    if not math.isfinite(v):
        return None
    label = chem(QUANTITY_LABELS.get(fact.quantity, fact.quantity.replace("_", " ")), "plain")
    words = [label]
    m = _SYMBOL_TAIL.match(label)
    if m:  # "Charge-transfer resistance Rct": the phrase and the symbol
        words += [m.group("head"), m.group("sym")]
    words += list(CLAIM_ALIASES.get(fact.quantity, ())) + list(_CORE_ALIASES.get(fact.quantity, ()))
    if len(fact.quantity) <= 5 and "_" in fact.quantity:
        words.append(fact.quantity.replace("_", ""))  # "r_wp" -> "rwp"
    return {
        "name": label,
        "value": v,
        "unit": chem(fact.unit, "plain"),
        "item": chem(fact.item, "plain") if fact.item else None,
        "aliases": list(dict.fromkeys(w for w in words[1:] if w and w != label)),
        "provenance": fact.provenance,
        "how": _QUANTITY_HOW.get(fact.quantity, "value"),
        "quantity": fact.quantity,
    }


# --------------------------------------------------------------------------- #
# Drawing context
# --------------------------------------------------------------------------- #


def _is_dark(theme: Theme) -> bool:
    r, g, b = to_rgb(theme.background)
    return (0.299 * r + 0.587 * g + 0.114 * b) < 0.45


def _text_width_mm(measure: Any, text: str, pt: float, weight: str = "normal") -> float:
    """Width in mm of ``text`` at ``pt`` on mintfig's measuring renderer (mathtext as drawn)."""
    from matplotlib import cbook
    from matplotlib.font_manager import FontProperties

    ismath = bool(cbook.is_math_text(text))
    width, _, _ = measure._renderer.get_text_width_height_descent(
        text, FontProperties(size=pt, weight=weight), ismath=ismath
    )
    return float(width) * 72.0 / measure._DPI * PT_TO_MM


@dataclass(frozen=True)
class MatterCtx:
    """What a draw callback ``draw(ax, m)`` gets (C4). Sizes follow the active target."""

    theme: Theme
    sizes: _Sizes
    ctx: _Ctx
    width_mm: float
    dark: bool
    label_pt: float
    tick_pt: float
    annot_pt: float
    fine_pt: float
    #: Thinnest stroke the target accepts (``JournalSpec.min_linewidth_pt``).
    min_lw: float = 0.25
    #: The panel's cell in pixels (axes plus its labels), for :meth:`refit`.
    cell_rect: Bbox | None = None

    @classmethod
    def from_ctx(cls, ctx: _Ctx, cell_rect: Bbox | None = None) -> MatterCtx:
        sizes = ctx.sizes
        spec = getattr(ctx, "spec", None)
        return cls(
            theme=ctx.theme,
            sizes=sizes,
            ctx=ctx,
            width_mm=float(ctx.cell_width_mm) * float(sizes.scale),
            dark=_is_dark(ctx.theme),
            label_pt=float(sizes.body),
            tick_pt=float(sizes.small),
            annot_pt=float(sizes.small),
            fine_pt=float(sizes.foot),
            min_lw=float(spec.min_linewidth_pt) if spec is not None else 0.25,
            cell_rect=cell_rect,
        )

    @property
    def scale(self) -> float:
        """Target type scale relative to the screen (body pt / 8.5)."""
        return float(self.sizes.scale)

    @property
    def width_em(self) -> float:
        """Cell width in label-size ems: about 44 in a chat figure, 36 at Nature 89 mm,
        20 at Science 55 mm. Simplify a panel below ~30."""
        return self.width_mm / (self.label_pt * PT_TO_MM)

    def lw(self, pt: float) -> float:
        """A line width authored at screen scale, scaled to the target and floored."""
        return max(float(pt) * self.scale, self.min_lw)

    def ms(self, pt: float) -> float:
        """A marker size (points) authored at screen scale."""
        return max(float(pt) * self.scale, 1.0)

    def area(self, pt2: float) -> float:
        """A scatter area (points squared) authored at screen scale."""
        return max(float(pt2) * self.scale**2, 1.0)

    def chem(self, text: str) -> str:
        """``text`` with chemical markup as mathtext, for text drawn inside the axes."""
        return chem(text, "mathtext")

    def advise(
        self,
        message: str,
        fix_hint: str,
        *,
        rule: str = "matter_advisory",
        severity: Literal["warning", "info"] = "warning",
    ) -> None:
        """Add an advisory from a draw callback (a label dropped for room, an inset left
        out): it reaches the figure's issues and never blocks ``ship``."""
        self.ctx.issues.append(
            {"rule": rule, "severity": severity, "blocks_ship": False, "message": message, "fix_hint": fix_hint}
        )

    def accent(self, i: int = 0) -> str:
        """The theme's i-th accent colour (wrapping)."""
        cols = self.theme.accent_colors or self.theme.series_colors
        return cols[i % len(cols)]

    def text_mm(self, text: str, pt: float, weight: str = "normal") -> float:
        """Width in mm of ``text`` drawn as given at ``pt`` (mathtext laid out as drawn)."""
        return _text_width_mm(self.ctx.measure, text, pt, weight)

    def refit(self, ax: Axes) -> None:
        """Shrink ``ax`` so it and its tick and axis labels fill the cell again.

        Call it after setting labels and ticks and before placing text by measured
        size: :meth:`axes_mm` then reports the plot box the figure will have.
        """
        if self.cell_rect is not None:
            _fit_axes(ax.figure, ax, self.cell_rect)

    def axes_mm(self, ax: Axes) -> tuple[float, float]:
        """Width and height of ``ax``'s plot box in mm."""
        fig = ax.figure
        pos = ax.get_position()
        w_in, h_in = fig.get_size_inches()
        return pos.width * w_in * 25.4, pos.height * h_in * 25.4


@dataclass(frozen=True)
class MatterInfo:
    """``ax._mintmatter``: what the audit reads for a mintmatter panel (C6)."""

    kind: str
    data: Mapping[str, Any]
    facts: tuple[Fact, ...]
    #: Issues raised at build time (``matter_fact_mismatch`` ...), so an audit of the bare
    #: Matplotlib figure still sees them.
    issues: tuple[Mapping[str, Any], ...] = ()


# --------------------------------------------------------------------------- #
# Panels and kinds
# --------------------------------------------------------------------------- #


def matter_panel(
    kind: str,
    draw: Callable[[Axes, MatterCtx], None],
    *,
    title: str | None = None,
    label: str | None = None,
    unit: str | None = None,
    height_mm: float | Callable[..., float] = 64.0,
    min_height_mm: float | Callable[..., float] | None = None,
    describe: str = "Materials and chemistry panel",
    facts: Sequence[Fact] = (),
    measure_note: str | None = None,
    data: Mapping[str, Any] | None = None,
    issues: Sequence[Mapping[str, Any]] = (),
    stretch: bool = True,
    frames: Callable[[_Ctx, Axes, Bbox], list[tuple[Axes, Bbox]]] | None = None,
) -> Panel:
    """Build the data-carrying panel for kind ``matter.<kind>``.

    Header text (title, label, unit, measure note) may use chem markup: it is drawn in
    the Unicode form, which mintfig measures and wraps. ``describe`` and fact sentences
    use the plain form. ``data`` is the validated arrays and derived values the audit
    reads from ``ax._mintmatter.data``. The spec is recorded by :func:`matter_kind`.
    """
    full = kind if kind.startswith("matter.") else f"matter.{kind}"
    fact_list = tuple(facts)
    frozen_data = dict(data or {})
    issue_list = tuple(dict(i) for i in issues)

    def _draw(ctx: _Ctx, ax: Axes) -> None:
        cell = ax.get_tightbbox(ctx.fig.canvas.get_renderer())
        draw(ax, MatterCtx.from_ctx(ctx, cell_rect=cell))
        ax._mintmatter = MatterInfo(kind=full, data=frozen_data, facts=fact_list, issues=issue_list)  # type: ignore[attr-defined]

    def _uni(text: str | None) -> str | None:
        return chem(text, "unicode") if text else None

    height_fn = _height_fn(height_mm, "height_mm")
    floor_fn = _height_fn(min_height_mm, "min_height_mm") if min_height_mm is not None else None
    if floor_fn is None and stretch:
        # A plot that stretches still reads at half its natural height, down to mintfig's own
        # scatter floor; a figure too tall for its target is compressed toward this before it
        # is reported (a slide's room type scale makes every panel tall).
        def floor_fn(w: float, mz: Any, s: Any, t: Any) -> float:
            natural = height_fn(w, mz, s, t)
            return min(natural, max(MIN_READABLE_MM, 0.5 * natural))
    panel = Panel(
        kind=full,
        title=_uni(title),
        label=_uni(label),
        unit=_uni(unit),
        spec={"title": title, "label": label, "unit": unit},
        facts=[f.sentence() for f in fact_list],
        describe=chem(describe, "plain"),
        _height_mm=height_fn,
        _min_height_mm=floor_fn,
        _frames=frames,
        stretch=stretch,
        _draw=_draw,
        measure_note=_uni(measure_note),
        issues=[dict(i) for i in issues],
        quantities=[q for q in map(fact_quantity, fact_list) if q is not None],
    )
    panel.matter_facts = fact_list  # type: ignore[attr-defined]
    panel.matter_data = frozen_data  # type: ignore[attr-defined]
    return panel


def _height_fn(value: float | Callable[..., float], name: str) -> Callable[..., float]:
    """mintfig's ``(width_mm, measure, sizes, theme) -> mm`` from a number, or from a callable
    of the cell width ``f(width_mm)``, of width and type scale ``f(width_mm, sizes)``, or of
    those and a text measurer ``f(width_mm, sizes, text_mm)``.

    ``width_mm`` and the returned height are screen mm (multiply by ``sizes.scale`` for the
    printed size); ``text_mm(text, pt, weight="normal")`` is the printed width in mm of
    ``text`` at ``pt``, measured as :meth:`MatterCtx.text_mm` measures it.
    """
    if not callable(value):
        fixed = float(value)
        return lambda _w, _m, _s, _t: fixed
    try:
        n = len([p for p in inspect.signature(value).parameters.values()
                 if p.default is inspect.Parameter.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)])
    except (TypeError, ValueError):
        n = 1
    if n >= 3:
        return lambda w, mz, s, _t: float(value(w, s, functools.partial(_text_width_mm, mz)))
    if n >= 2:
        return lambda w, _m, s, _t: float(value(w, s))
    return lambda w, _m, _s, _t: float(value(w))


@dataclass
class _KindInfo:
    name: str
    builder: Callable[..., Panel]
    positional: tuple[str, ...]
    example: Callable[[], dict[str, Any]] | None
    module: str
    valid: tuple[str, ...] = field(default_factory=tuple)
    #: ``matter_kind(expand=...)``: turns a dataset, a path, or a list of them into arguments
    expand: Callable[[Any], dict[str, Any] | None] | None = None
    #: ``matter_kind(spec=...)``: rewrites the recorded spec (a compact form for large inputs)
    spec: Callable[[dict[str, Any], Panel], dict[str, Any]] | None = None
    #: The positional arguments without a default: the keys a figure spec must carry
    required: tuple[str, ...] = ()


_MATTER_KINDS: dict[str, _KindInfo] = {}


def is_dataset_like(value: Any) -> bool:
    """True for a file path or a :mod:`mintmatter.io` dataset (what ``expand=`` receives)."""
    if isinstance(value, (str, os.PathLike)):
        return True
    return type(value).__module__ in ("mintmatter.io.datasets", "mintmatter.io.fits")


def load_dataset(value: Any, expected: type | tuple[type, ...], name: str) -> Any:
    """Return ``value`` as an io dataset of type ``expected``, reading it when it is a path.

    Raises :class:`mintfig.ExplainError` naming the argument when the file holds another
    kind of data.
    """
    from .io import read

    data = read(value) if isinstance(value, (str, os.PathLike)) else value
    if not isinstance(data, expected):
        want = (
            " or ".join(t.__name__ for t in expected)
            if isinstance(expected, tuple)
            else expected.__name__
        )
        fail(
            f"{name} holds a {_type_name(data)}, not a {want}.",
            f"Pass a {want} (or a file mm.read() turns into one) as {name}.",
        )
    return data


def is_dataset_series(value: Any) -> bool:
    """True for a non-empty list or tuple of :mod:`mintmatter.io` datasets, path objects or
    names of existing files (what ``expand=`` receives for a series of scans)."""
    if not isinstance(value, (list, tuple)) or not value:
        return False
    for v in value:
        if isinstance(v, str):
            if not Path(v).is_file():
                return False
        elif not (isinstance(v, os.PathLike) or type(v).__module__ == "mintmatter.io.datasets"):
            return False
    return True


def matter_kinds() -> dict[str, Callable[..., Panel]]:
    """Every registered ``matter.*`` builder by full kind name, sorted."""
    return {k: _MATTER_KINDS[k].builder for k in sorted(_MATTER_KINDS)}


def _full_kind(kind: str) -> str:
    full = kind if kind.startswith("matter.") else f"matter.{kind}"
    if full not in _MATTER_KINDS:
        close = difflib.get_close_matches(full, list(_MATTER_KINDS), n=1)
        raise ExplainError(
            f"Unknown mintmatter kind {kind!r}.",
            fix_hint=(f"Did you mean {close[0]!r}? " if close else "") + f"Kinds: {', '.join(sorted(_MATTER_KINDS))}.",
            rule="unknown_kind",
        )
    return full


def kind_arguments(kind: str) -> tuple[str, ...]:
    """The argument names ``matter.<kind>``'s builder accepts ("xrd" or "matter.xrd")."""
    return _MATTER_KINDS[_full_kind(kind)].valid


def rebuild(kind: str, arguments: Mapping[str, Any]) -> Panel:
    """Build ``matter.<kind>`` again from stored keyword arguments (a panel spec without its
    ``kind``, possibly patched): JSON ``$array`` / ``$file`` values are decoded, unknown
    names raise :class:`mintfig.ExplainError` naming the valid ones."""
    full = _full_kind(kind)
    args = {k: v for k, v in dict(arguments).items() if k != "kind"}
    return _MATTER_KINDS[full].builder(**args)


def _unknown_argument(name: str, kind: str, valid: Sequence[str]) -> ExplainError:
    close = difflib.get_close_matches(name, list(valid), n=1, cutoff=0.6)
    hint = f"Did you mean {close[0]}=? " if close else ""
    return ExplainError(
        f"{kind}() got an unexpected argument {name!r}.",
        fix_hint=f"{hint}Valid arguments of {kind}(): {', '.join(valid)}.",
        rule="unknown_argument",
    )


def matter_kind(
    name: str,
    *,
    positional: Sequence[str] = (),
    example: Callable[[], dict[str, Any]] | None = None,
    expand: Callable[[Any], dict[str, Any] | None] | None = None,
    spec: Callable[[dict[str, Any], Panel], dict[str, Any]] | None = None,
) -> Callable[[Callable[..., Panel]], Callable[..., Panel]]:
    """Register a builder as mintfig panel kind ``matter.<name>`` (C3).

    ``expand`` lets the builder take a file path or a :mod:`mintmatter.io` dataset as its
    first positional argument: it receives that object and returns the keyword arguments
    it stands for (arrays, wavelength, ...), or ``None`` to leave the call untouched.
    Explicit keyword arguments win over expanded ones, and the recorded spec holds the
    expanded arrays, so a saved figure does not depend on the file. ``expand`` also
    receives a list of datasets or file paths (:func:`is_dataset_series`), for kinds that
    plot a series of scans.

    ``spec(recorded, panel)`` may rewrite the recorded spec (the JSON form of the arguments
    passed) once the panel is built, for a compact record of large inputs; it must return
    keyword arguments the builder accepts, so ``mint.load`` still rebuilds the panel.

    The wrapped builder turns unknown or mis-passed arguments (and any non-ExplainError
    raised while building) into :class:`mintfig.ExplainError`, decodes ``$array`` /
    ``$file`` arguments of a loaded spec, and records the arguments passed as the
    panel's spec so ``panel.to_spec()`` round-trips. ``example`` returns small,
    deterministic keyword arguments that build a valid panel.
    """
    full = f"matter.{name}"
    spec_fn = spec

    def deco(fn: Callable[..., Panel]) -> Callable[..., Panel]:
        sig = inspect.signature(fn)
        valid = tuple(
            p.name
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        )
        required = tuple(
            p.name
            for p in sig.parameters.values()
            if p.default is inspect.Parameter.empty
            and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        )
        shown = ", ".join(required) or "..."
        # A positional argument with a default has an alternative (parity_density's binned=,
        # line_profile's maps=), so a spec need not carry it: mintfig and schema() require
        # only the positional arguments without one.
        required_pos = tuple(p for p in positional if p in required)

        @functools.wraps(fn)
        def builder(*args: Any, **kwargs: Any) -> Panel:
            token = _CURRENT_KIND.set(full)
            try:
                for key in kwargs:
                    if key not in valid:
                        raise _unknown_argument(key, full, valid)
                args = tuple(from_jsonable(a) for a in args)
                kwargs = {k: from_jsonable(v) for k, v in kwargs.items()}
                if expand is not None and args and (is_dataset_like(args[0]) or is_dataset_series(args[0])):
                    extra = expand(args[0])
                    if extra is not None:
                        for key in extra:
                            if key not in valid:
                                raise _unknown_argument(key, full, valid)
                        args = args[1:]
                        kwargs = {**extra, **kwargs}
                try:
                    bound = sig.bind(*args, **kwargs)
                except TypeError as exc:
                    raise ExplainError(
                        f"{full}(): {exc}.",
                        fix_hint=f"Call it as mm.{name}({shown}, keyword=...). Valid arguments: {', '.join(valid)}.",
                        rule="unknown_argument",
                    ) from exc
                try:
                    panel = fn(*bound.args, **bound.kwargs)
                except ExplainError:
                    raise
                except (TypeError, ValueError, IndexError, KeyError, ArithmeticError) as exc:
                    raise ExplainError(
                        f"{full}: these arguments could not build a panel ({_type_name(exc)}: {exc}).",
                        fix_hint=f"Check each argument against help(mm.{name}); valid arguments: {', '.join(valid)}.",
                        rule="matter_bad_input",
                    ) from exc
                spec: dict[str, Any] = {}
                for key, val in bound.arguments.items():
                    try:
                        spec[key] = to_jsonable(val)
                    except TypeError:
                        spec[key] = {"$repr": _type_name(val)}
                        panel.issues.append(
                            {
                                "rule": "matter_spec_not_serialisable",
                                "severity": "warning",
                                "message": f"{full}({key}=...) is a {_type_name(val)}, which a JSON spec cannot hold; mint.load cannot rebuild this panel.",
                                "fix_hint": f"Pass {key}= as arrays, numbers, strings or a file path.",
                            }
                        )
                panel.kind = full
                panel.spec = spec_fn(dict(spec), panel) if spec_fn is not None else spec
                return panel
            finally:
                _CURRENT_KIND.reset(token)

        builder.matter_kind = full  # type: ignore[attr-defined]
        builder.example = example  # type: ignore[attr-defined]
        builder.positional = tuple(positional)  # type: ignore[attr-defined]
        builder.required = required_pos  # type: ignore[attr-defined]
        prior = _MATTER_KINDS.get(full)
        if prior is not None and prior.module != fn.__module__:
            raise ExplainError(
                f"Panel kind {full!r} is defined in both {prior.module} and {fn.__module__}.",
                fix_hint="Give one of the builders another name.",
                rule="kind_taken",
            )
        _MATTER_KINDS[full] = _KindInfo(full, builder, tuple(positional), example, fn.__module__, valid, expand,
                                        spec_fn, required_pos)
        register_kind(full, builder, positional=required_pos, replace=True)
        return builder

    return deco
