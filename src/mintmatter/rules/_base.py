"""The rule registry behind :func:`mintmatter.check_matter`, and what a rule reads.

A rule has an id, a tier, a severity, whether it blocks ``ship``, a one-line basis and a
``fix_hint``. Two tiers:

* ``data``: axes that carry ``ax._mintmatter`` (a mintmatter panel). The rule reads the
  panel's ``kind``, ``data`` and ``facts`` and the axes as drawn; nothing is taken on trust
  from a flag.
* ``heuristic``: any other axes (a third-party Matplotlib figure). The rule reads labels,
  text, limits and the plotted artists.

An axes rule returns ``None`` when it does not apply to an axes, ``[]`` when it applied and
found nothing, and one message per finding otherwise. A figure rule (cross-panel) returns
``None`` or ``(axes it compared, messages)``. Only rules that applied are reported as
passed.

Where a finding points: a rule registered with ``part=`` (the colour bar, the x axis) gives
every finding ``where = {"part": part}``; a message built with :func:`finding` carries its
own ``where`` (which axis, the text concerned, the axes a cross-panel rule compared). The
review sheet reads ``where`` and falls back to the message when it is absent.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

Tier = Literal["data", "heuristic"]
Scope = Literal["axes", "figure"]
#: The part of an axes a finding concerns (``where["part"]``).
Part = Literal["xaxis", "yaxis", "image", "colorbar", "text", "inset", "axes"]
PARTS: tuple[str, ...] = ("xaxis", "yaxis", "image", "colorbar", "text", "inset", "axes")

__all__ = [
    "PARTS",
    "RULES",
    "AxesView",
    "FigureView",
    "Finding",
    "Rule",
    "finding",
    "rule",
]


class Finding(str):
    """A rule's message that also says where on the figure it points (``.where``).

    A ``str``, so every rule may keep returning messages; :func:`run_rules` copies ``where``
    into the issue.
    """

    where: dict[str, Any]

    def __new__(cls, message: str, where: Mapping[str, Any]) -> Finding:  # noqa: PYI034 - 3.10 has no Self
        out = super().__new__(cls, message)
        out.where = dict(where)
        return out


def finding(
    message: str,
    *,
    part: Part | None = None,
    text: str | None = None,
    axes_compared: Iterable[int] | None = None,
) -> Finding:
    """``message`` with a structured location: ``part`` of the axes ("xaxis", "yaxis",
    "image", "colorbar", "text", "inset", "axes"), the ``text`` concerned (an axis label, a
    raw-markup run), and for a cross-panel rule the indices of the ``axes_compared``."""
    if part is not None and part not in PARTS:
        raise ValueError(f"finding(part={part!r}): use one of {', '.join(PARTS)}")
    where: dict[str, Any] = {}
    if part is not None:
        where["part"] = part
    if text is not None:
        where["text"] = text
    if axes_compared is not None:
        where["axes_compared"] = sorted({int(i) for i in axes_compared})
    return Finding(message, where)


@dataclass
class AxesView:
    """One axes as a rule sees it."""

    index: int
    ax: Axes
    fig: Figure
    #: ``ax._mintmatter`` (kind, data, facts, issues), or None for a third-party axes
    info: Any = None
    #: base issue messages already reported (so a build-time issue is not repeated)
    known: frozenset[str] = frozenset()
    #: the first audited axes: figure-level text is checked once, with it
    first: bool = False
    _cache: dict[str, Any] = field(default_factory=dict)

    @property
    def kind(self) -> str:
        """Short kind name ("xrd"), "" for a third-party axes."""
        k = str(getattr(self.info, "kind", "") or "")
        return k.split(".", 1)[1] if k.startswith("matter.") else k

    @property
    def data(self) -> Mapping[str, Any]:
        return getattr(self.info, "data", None) or {}

    @property
    def facts(self) -> tuple[Any, ...]:
        return tuple(getattr(self.info, "facts", ()) or ())

    def fact(self, quantity: str, *, computed: bool = True) -> list[Any]:
        """Facts of ``quantity`` (computed ones only by default)."""
        return [f for f in self.facts if f.quantity == quantity and (not computed or f.provenance == "computed")]

    @property
    def name(self) -> str:
        """How messages name the axes: "axes 1 (matter.xrd)"."""
        return f"axes {self.index}" + (f" (matter.{self.kind})" if self.kind else "")

    @property
    def xlabel(self) -> str:
        return self.ax.get_xlabel() or ""

    @property
    def ylabel(self) -> str:
        return self.ax.get_ylabel() or ""

    @property
    def title(self) -> str:
        return " ".join(t for t in (self.ax.get_title(loc) for loc in ("left", "center", "right")) if t)

    def texts(self) -> list[str]:
        """Text drawn in the axes and its insets (labels, titles, annotations, legend)."""
        if "texts" not in self._cache:
            self._cache["texts"] = list(_axes_texts(self.ax))
        return self._cache["texts"]

    @property
    def ax_text(self) -> str:
        return " ".join([self.xlabel, self.ylabel, self.title, *self.texts()])

    @property
    def fig_text(self) -> str:
        """Figure-level text: suptitle, mintfig headers, captions drawn on the figure."""
        return " ".join(figure_texts(self.fig))

    @property
    def all_text(self) -> str:
        return self.ax_text + " " + self.fig_text


@dataclass
class FigureView:
    """The whole figure, for cross-panel rules."""

    fig: Figure
    axes: list[AxesView]
    known: frozenset[str] = frozenset()

    def of_kind(self, kind: str) -> list[AxesView]:
        return [a for a in self.axes if a.kind == kind]


@dataclass(frozen=True)
class Rule:
    """One audit rule (see the module docstring for the contract of ``check``)."""

    id: str
    tier: Tier
    family: str
    severity: Literal["error", "warning"]
    blocks_ship: bool
    basis: str
    fix_hint: str
    check: Callable[..., Any]
    scope: Scope = "axes"
    #: The part every finding of this rule concerns (``where["part"]``), when fixed.
    part: Part | None = None

    def row(self) -> dict[str, Any]:
        """The rule as a table row (docs, the bench report)."""
        return {
            "id": self.id,
            "tier": self.tier,
            "family": self.family,
            "severity": self.severity,
            "blocks_ship": self.blocks_ship,
            "scope": self.scope,
            "basis": self.basis,
        }


#: Every registered rule, in registration order (family modules import order).
RULES: list[Rule] = []


def rule(
    id: str,
    *,
    tier: Tier | tuple[Tier, ...],
    family: str,
    severity: Literal["error", "warning"],
    blocks_ship: bool,
    basis: str,
    fix_hint: str,
    scope: Scope = "axes",
    part: Part | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Register ``check`` under ``id`` for one tier or both (one entry per tier). ``part``:
    the part of the axes every finding concerns, when the rule fixes it (see :func:`finding`)."""
    tiers = (tier,) if isinstance(tier, str) else tuple(tier)
    if part is not None and part not in PARTS:
        raise ValueError(f"rule {id!r}: part={part!r} is not one of {', '.join(PARTS)}")

    def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
        for t in tiers:
            if any(r.id == id and r.tier == t for r in RULES):
                raise ValueError(f"rule {id!r} ({t}) is registered twice")
            RULES.append(Rule(id, t, family, severity, blocks_ship, basis, fix_hint, fn, scope, part))
        return fn

    return deco


# --------------------------------------------------------------------------- #
# Shared readers
# --------------------------------------------------------------------------- #


def _visible_text(t: Any) -> str:
    try:
        if not t.get_visible():
            return ""
        return str(t.get_text() or "")
    except Exception:  # noqa: BLE001 - any artist that cannot report text has none
        return ""


def _axes_texts(ax: Axes) -> Iterable[str]:
    for t in ax.texts:
        s = _visible_text(t)
        if s:
            yield s
    leg = ax.get_legend()
    if leg is not None:
        for t in leg.get_texts():
            s = _visible_text(t)
            if s:
                yield s
    for child in getattr(ax, "child_axes", ()):
        for getter in ("get_xlabel", "get_ylabel", "get_title"):
            s = getattr(child, getter, lambda: "")()
            if s:
                yield s
        yield from _axes_texts(child)


def figure_texts(fig: Figure) -> list[str]:
    out = [_visible_text(t) for t in fig.texts]
    sup = getattr(fig, "_suptitle", None)
    if sup is not None:
        out.append(_visible_text(sup))
    return [s for s in out if s]


def plain(text: str) -> str:
    """Rendered text read as plain text: mathtext markup and script forms dropped."""
    s = re.sub(r"\\mathregular\{([^{}]*)\}", r"\1", text)
    s = re.sub(r"\\(?:mathrm|rm|text|bar)\{([^{}]*)\}", r"\1", s)
    s = s.replace("$", "").replace("{", "").replace("}", "").replace("\\", "")
    s = re.sub(r"[_^](?=[A-Za-z0-9+\-−])", "", s)
    return s.replace("\N{MINUS SIGN}", "-")


def is_colorbar(ax: Axes) -> bool:
    return bool(getattr(ax, "_colorbar", None)) or ax.get_label() == "<colorbar>"


def mappables(ax: Axes) -> list[Any]:
    """Images and collections in ``ax`` that map scalars through a colour map."""
    out = []
    for artist in [*ax.images, *ax.collections]:
        if getattr(artist, "cmap", None) is not None and artist.get_array() is not None:
            out.append(artist)
    return out


def scalar_array(artist: Any) -> np.ndarray | None:
    """The finite scalar values ``artist`` maps through its colour map (None for RGB)."""
    arr = artist.get_array()
    if arr is None:
        return None
    a = np.ma.asarray(arr)
    if a.ndim == 3:
        return None
    vals = np.asarray(a.filled(np.nan) if np.ma.isMaskedArray(a) else a, dtype=float).ravel()
    vals = vals[np.isfinite(vals)]
    return vals if vals.size else None


def numeric_axis(ax: Axes, axis: str) -> bool:
    """True when ``axis`` ("x"/"y") shows numeric ticks (a value axis)."""
    from matplotlib.ticker import NullFormatter, NullLocator

    xa = ax.xaxis if axis == "x" else ax.yaxis
    if not ax.axison or not xa.get_visible():
        return False
    if isinstance(xa.get_major_formatter(), NullFormatter) or isinstance(xa.get_major_locator(), NullLocator):
        return False
    ticks = xa.get_ticklocs()
    if len(ticks) == 0:
        return False
    labels = [t.get_text() for t in xa.get_ticklabels() if t.get_text()]
    # category ticks ("Γ", "X", sample names) are not a value axis
    return not labels or any(re.search(r"\d", plain(t)) for t in labels)


_UNIT_TOKENS = (
    r"eV|meV|keV|V|mV|A|mA|µA|μA|nA|Ω|ohm|S|mS|Hz|kHz|MHz|s|ms|min|h|K|°C|°|%|Å|nm|µm|μm|um|pm|mm|cm|m|"
    r"g|mg|kg|mol|M|mM|Pa|kPa|MPa|GPa|bar|atm|J|kJ|W|mW|ppm|a\.u\.|arb|counts?|cps|cm⁻¹|cm-1|cm\^-1|T|mT|"
    r"atom|f\.u\.|L|mL|cd|lm|rad"
)
_UNIT_IN_LABEL = re.compile(
    rf"\([^()]*\)\s*$|\[[^\[\]]*\]\s*$|\s/\s*\S+|(?<![A-Za-z])(?:{_UNIT_TOKENS})(?![A-Za-z])"
)
_DIMENSIONLESS = re.compile(
    r"\b(?:a\.u\.|arb|normali[sz]ed|relative|fraction|ratio|count|counts|index|probability|"
    r"efficiency|score|R²|R2|correlation|occupancy|frequency of|share|yield|selectivity|"
    r"coordination|coordinate|number|rank|step|cycle|epoch|iteration|round|trial|generation|replicate|"
    r"seed|repeat|batch|fold|occurrences|no\.|x|y|z|pH|"
    r"(?:set|sample|batch|population|ensemble)\s+size)\b"  # a count of items, not "particle size"
    r"|^\s*[Nn#]\s*$"  # a bare count symbol
    r"|\b([A-Za-z])\w*\s*/\s*\1\w*",  # a ratio of like quantities: P/P0, I/I0
    re.IGNORECASE,
)


def label_has_unit(label: str) -> bool:
    """True when an axis label states a unit, or names a dimensionless quantity."""
    p = plain(label).strip()
    if not p:
        return True
    return bool(_UNIT_IN_LABEL.search(p) or _DIMENSIONLESS.search(p))


_NUM = r"(\d+(?:\.\d+)?)"


def numbers_with(text: str, pattern: str) -> list[float]:
    """Numbers ``pattern`` (a regex with one group around ``_NUM``) finds in ``text``."""
    out = []
    for m in re.finditer(pattern, plain(text), re.IGNORECASE):
        try:
            out.append(float(m.group(1)))
        except (TypeError, ValueError):
            continue
    return out


def close(a: float, b: float, *, rel: float, abs_: float = 0.0) -> bool:
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= max(rel * max(abs(a), abs(b)), abs_)


def aspect_equal(ax: Axes, tol: float = 0.03) -> bool:
    """True when one data unit is as long on x as on y, as drawn."""
    try:
        ax.apply_aspect()
    except Exception:  # noqa: BLE001 - an axes that cannot apply its aspect is not equal
        return False
    pos = ax.get_position()
    w_in, h_in = ax.figure.get_size_inches()
    w, h = pos.width * w_in, pos.height * h_in
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    if w <= 0 or h <= 0 or x1 == x0 or y1 == y0:
        return False
    per_x = abs(x1 - x0) / w
    per_y = abs(y1 - y0) / h
    if ax.get_xscale() != "linear" or ax.get_yscale() != "linear":
        return False
    return abs(per_x - per_y) <= tol * max(per_x, per_y)


def fmt(v: float) -> str:
    if not math.isfinite(v):
        return str(v)
    return f"{v:.4g}"


def as_float_or_none(v: Any) -> float | None:
    try:
        out = float(v)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def seq(v: Any) -> Sequence[Any]:
    return v if isinstance(v, (list, tuple)) else ()
