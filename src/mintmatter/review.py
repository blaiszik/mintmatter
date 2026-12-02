"""``mm.review``: the audit drawn on the figure.

:func:`review` runs :func:`~mintmatter.check_matter` and renders a review sheet: the figure
reproduced as it is (rasterised, not restyled), each finding pinned by a numbered marker to
what it concerns (the axis that runs the wrong way, the image with no scale bar, the colour
bar of a rainbow map, the panel as a whole), and a numbered list giving each finding's
severity, a one-line statement and the fix. With ``fixed=True`` the sheet is a before/after:
on the right a copy of the figure with :func:`mintmatter.fix` applied and re-audited, showing
what was repaired and what still needs a person. :func:`review_text` gives the same numbered
list as plain text.

Encoding (never colour alone): a filled circle blocks shipping, an open ring is a warning, a
rounded tag with a check mark was repaired; outlines around the marked region are solid,
dashed and dotted in the same order. Markers sit outside every axes frame, so they never
cover plotted data; a thin leader joins a marker to its region when it cannot sit beside it.
"""

from __future__ import annotations

import io
import math
import pickle
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mintfig as mint
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
from matplotlib.text import Text
from matplotlib.transforms import Bbox
from mintfig.specs import get_spec
from mintfig.style import pin_text_fonts
from mintfig.themes import get_theme, relative_luminance
from PIL import Image

from .audit import SAME_DEFECT, check_matter  # noqa: F401 - SAME_DEFECT kept importable from here
from .fix import fix as _apply_fix
from .rules._base import is_colorbar, plain

__all__ = ["review", "review_brief", "review_sheet", "review_text"]

# --------------------------------------------------------------------------- #
# What each rule is about, and where on the figure it is anchored
# --------------------------------------------------------------------------- #

#: Short reader-facing title per rule; anything else falls back to the humanised id.
TITLES: dict[str, str] = {
    "matter_banned_colormap": "Rainbow colour map",
    "matter_diverging_not_centred": "Diverging map not centred on 0",
    "matter_axis_missing_unit": "Axis without a unit",
    "matter_raw_markup": "Raw markup in drawn text",
    "matter_fact_mismatch": "Supplied value disagrees with the data",
    "matter_micrograph_missing_scalebar": "No scale bar",
    "matter_scalebar_length": "Scale bar is the wrong length",
    "matter_image_stretched": "Image stretched",
    "matter_image_clipped": "Image intensities clipped",
    "matter_inset_unlabelled": "Inset not labelled",
    "matter_axis_not_reversed": "Axis runs the wrong way",
    "matter_xps_missing_calibration": "No binding-energy reference",
    "matter_xps_doublet_ratio": "Doublet area ratio off",
    "matter_xps_doublet_splitting": "Doublet splitting off",
    "matter_parity_not_square": "Parity plot not square",
    "matter_parity_missing_n": "No n beside the metric",
    "matter_parity_missing_units": "Parity axis without a unit",
    "matter_parity_r2_only": "R² without an error metric",
    "matter_cv_missing_reference": "No reference electrode",
    "matter_cv_missing_scan_rate": "No scan rate",
    "matter_cv_missing_electrolyte": "No electrolyte",
    "matter_nyquist_not_equal": "Nyquist axes not equal",
    "matter_nyquist_missing_freq": "No frequency range",
    "matter_nyquist_fit_method": "Fit without its circuit",
    "matter_xrd_missing_radiation": "No X-ray wavelength",
    "matter_rietveld_missing_diff": "Rietveld fit without difference curve",
    "matter_rietveld_missing_rfactors": "Rietveld fit without R factors",
    "matter_xrd_index_inconsistent": "Indexing disagrees with the cell",
    "matter_band_missing_fermi": "No Fermi level",
    "matter_band_gap_text": "Band-gap text disagrees with the bands",
    "matter_hull_units": "Hull energies not per atom",
    "matter_ternary_not_normalised": "Compositions do not sum to 1",
    "matter_cross_cell_xrd": "Cell and pattern disagree",
    "matter_cross_cell_dspacing": "Fringe spacing not a d of the cell",
    "matter_cross_xrd_dspacing": "Fringe spacing not in the pattern",
    "matter_cross_band_gap": "Band gaps disagree across panels",
    "matter_cross_sample_value": "Sample values disagree across panels",
    "claim_number_mismatch": "Claim contradicts the data",
    "rainbow_colormap": "Rainbow colour map",
    "text_too_small": "Text too small to read",
    "text_overlaps": "Text overlaps",
}

#: Anchor per rule: the part of the axes a finding concerns. "axis?" means "the x or y
#: axis the message names"; rules not listed anchor to an axis the message names, else
#: the axes as a whole.
ANCHORS: dict[str, str] = {
    "matter_axis_not_reversed": "xaxis",
    "matter_xps_missing_calibration": "xaxis",
    "matter_cv_missing_reference": "xaxis",
    "matter_xrd_missing_radiation": "xaxis",
    "matter_band_missing_fermi": "yaxis",
    "matter_axis_missing_unit": "axis?",
    "matter_parity_missing_units": "axis?",
    "matter_banned_colormap": "colorbar",
    "matter_diverging_not_centred": "colorbar",
    "matter_micrograph_missing_scalebar": "image",
    "matter_scalebar_length": "image",
    "matter_image_stretched": "image",
    "matter_image_clipped": "image",
    "matter_inset_unlabelled": "inset",
    "matter_parity_r2_only": "metrics",
    "matter_parity_missing_n": "metrics",
    "matter_raw_markup": "text",
}
_FALLBACK = {"colorbar": ("image", "axes"), "image": ("axes",), "inset": ("axes",), "metrics": ("axes",),
             "text": ("axes",), "legend": ("axes",), "xaxis": ("axes",), "yaxis": ("axes",)}


_NAME_PREFIX = re.compile(r"^axes \d+(?: \(matter\.[\w.]+\))?(?: \(or its figure\))?[:,]?\s*")
_METRIC_RE = re.compile(r"\bR\s*(?:²|\^?\{?2\}?)|\bR2\b|\bMAE\b|\bRMSE\b|\b[nN]\s*=", re.IGNORECASE)

# --------------------------------------------------------------------------- #
# Sheet geometry (mm and pt) and colours
# --------------------------------------------------------------------------- #

_PT = 25.4 / 72.0  # mm per point
SHEET_DPI = 220
_HEAD_PT = 11.0
_CARD_PT = 8.5
_BODY_PT = 7.5  # smallest sheet text: legible with the PNG shown at half size (see review())
_LEAD = 1.28
_R = 2.05  # badge radius, mm
_PAD = 4.5  # sheet padding, mm
_GAP = 4.0  # between cards, mm
_MARGIN = 5.2  # around the reproduced figure, room for markers, mm

_LIGHT = {"block": "#B91C1C", "warn": "#B45309", "fixed": "#15803D"}
_DARK = {"block": "#F87171", "warn": "#FBBF24", "fixed": "#4ADE80"}
_LINESTYLE = {"block": "-", "warn": (0, (3.2, 1.8)), "fixed": (0, (0.9, 1.4))}
_TAG = {"block": "BLOCKS SHIP", "warn": "WARNING", "fixed": "REPAIRED"}


def _blocks(f: dict[str, Any]) -> bool:
    return bool(f.get("blocks_ship", f.get("severity") == "error"))


def _title(rule_id: str) -> str:
    if rule_id in TITLES:
        return TITLES[rule_id]
    words = rule_id.removeprefix("matter_").replace("_", " ").strip()
    return words[:1].upper() + words[1:]


def _statement(message: str) -> str:
    """The message without its "axes 2 (matter.xps)" prefix, as a sentence about the panel."""
    message = message.strip()
    m = _NAME_PREFIX.match(message)
    if not m:
        return message[:1].upper() + message[1:]
    rest = message[m.end():]
    if m.group(0).rstrip().endswith(":"):
        return rest[:1].upper() + rest[1:]
    return f"This panel {rest}" if rest else message


# --------------------------------------------------------------------------- #
# Audit and numbering
# --------------------------------------------------------------------------- #


def _number(issues: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order (panel by panel, blocking first, then the whole figure) and number. check_matter
    has already folded a mintfig finding that repeats a mintmatter one into its ``duplicates``."""
    kept = [dict(i) for i in issues]
    order = sorted(
        range(len(kept)),
        key=lambda n: (kept[n].get("axes") is None, kept[n].get("axes") or 0, not _blocks(kept[n]), n),
    )
    out = []
    for num, n in enumerate(order, 1):
        f = kept[n]
        out.append({
            "number": num,
            **f,
            "blocks_ship": _blocks(f),
            "title": _title(str(f.get("rule", ""))),
            "statement": _statement(str(f.get("message", ""))),
        })
    return out


class _ExpView:
    """An Explanation's summary over another figure (the fixed copy), for check_matter."""

    def __init__(self, exp: Any, fig: Figure) -> None:
        self.fig = fig
        self.panels = getattr(exp, "panels", {})
        self._exp = exp

    def summary(self) -> dict[str, Any]:
        return self._exp.summary()


def _figure_of(obj: Any, name: str) -> Figure:
    fig = obj.fig if hasattr(obj, "fig") else obj
    if not isinstance(fig, Figure):
        raise mint.ExplainError(
            f"review() needs a Matplotlib Figure, Plotly Figure, or mint.Explanation for {name}, "
            f"got {type(obj).__name__}.",
            fix_hint="Pass the figure (plt.gcf(), exp.fig, Plotly go.Figure) or the result of mm.render(...).",
        )
    return fig


class _Agg:
    """Draw with Agg when the figure lives on a GUI or pyplot canvas, then put it back."""

    def __init__(self, fig: Figure, *, detach: bool = False) -> None:
        self.fig, self.original, self.detach = fig, None, detach

    def __enter__(self) -> FigureCanvasAgg:
        # detach: a bare canvas even when pyplot's own is Agg, so a pickle of the figure does
        # not ask to rejoin pyplot when it is loaded
        if self.detach or type(self.fig.canvas) is not FigureCanvasAgg:
            self.original = self.fig.canvas
            FigureCanvasAgg(self.fig)
        return self.fig.canvas  # type: ignore[return-value]

    def __exit__(self, *exc: object) -> None:
        if self.original is not None:
            self.fig.set_canvas(self.original)


def _copy(fig: Figure) -> Figure:
    """A detached deep copy (pickle round trip on a bare Agg canvas, so pyplot never sees it)."""
    try:
        with _Agg(fig, detach=True):
            blob = pickle.dumps(fig)
    except Exception as exc:
        raise mint.ExplainError(
            f"review(fixed=True) copies the figure before mm.fix changes it, and this figure cannot be "
            f"copied ({type(exc).__name__}: {exc}).",
            fix_hint="Build the figure twice and pass the second one, already fixed: review(fig, fixed=fig2) "
            "after mm.fix(fig2).",
        ) from exc
    copy = pickle.loads(blob)
    FigureCanvasAgg(copy)
    # Pickling drops callback subscriptions (image <- colorizer <- norm, colour bar <- image);
    # without them a colour map swapped by mm.fix would leave the bar in the old map.
    seen: set[int] = set()
    for artist in copy.findobj(lambda a: hasattr(a, "_colorizer")):
        colorizer = artist._colorizer
        if id(colorizer) not in seen and hasattr(colorizer, "norm") and hasattr(colorizer, "changed"):
            seen.add(id(colorizer))
            colorizer._id_norm = colorizer.norm.callbacks.connect("changed", colorizer.changed)
        artist._id_colorizer = colorizer.callbacks.connect("changed", artist.changed)
    for cax in copy.axes:
        cb = getattr(cax, "_colorbar", None)
        mappable = getattr(cb, "mappable", None)
        if cb is not None and mappable is not None:
            mappable.colorbar = cb
            mappable.colorbar_cid = mappable.callbacks.connect("changed", cb.update_normal)
    return copy


# --------------------------------------------------------------------------- #
# Reading the figure: raster, frames, drawn text, anchors
# --------------------------------------------------------------------------- #


@dataclass
class _Side:
    """One reproduced figure on the sheet, geometry in figure-fraction units."""

    rgb: np.ndarray
    aspect: float  # height / width
    frames: list[tuple[float, float, float, float]]
    texts: list[tuple[float, float, float, float]]
    anchors: dict[int, dict[str, Any]] = field(default_factory=dict)
    axes_frames: dict[int, tuple[float, float, float, float]] = field(default_factory=dict)


def _frac(fig: Figure, bb: Bbox | None) -> tuple[float, float, float, float] | None:
    if bb is None or not np.all(np.isfinite(bb.extents)) or bb.width < 0 or bb.height < 0:
        return None
    w, h = fig.bbox.width, fig.bbox.height
    return (bb.x0 / w, bb.y0 / h, bb.x1 / w, bb.y1 / h)


def _union(boxes: Sequence[Bbox]) -> Bbox | None:
    boxes = [b for b in boxes if b is not None and b.width > 0 and b.height > 0]
    return Bbox.union(boxes) if boxes else None


def _ext(artist: Any, r: Any) -> Bbox | None:
    try:
        return artist.get_window_extent(r)
    except Exception:  # noqa: BLE001 - an artist that cannot place itself has no anchor
        return None


def _bb_xaxis(fig: Figure, ax: Any, r: Any, f: dict) -> Bbox | None:
    return ax.xaxis.get_tightbbox(r) if ax.xaxis.get_visible() and ax.axison else None


def _bb_yaxis(fig: Figure, ax: Any, r: Any, f: dict) -> Bbox | None:
    return ax.yaxis.get_tightbbox(r) if ax.yaxis.get_visible() and ax.axison else None


def _mappable_ids(ax: Any) -> set[int]:
    out = set()
    for a in [ax, *getattr(ax, "child_axes", ())]:
        out |= {id(m) for m in [*a.images, *a.collections]}
    return out


def _bb_colorbar(fig: Figure, ax: Any, r: Any, f: dict) -> Bbox | None:
    ids = _mappable_ids(ax)
    for cax in fig.axes:
        cb = getattr(cax, "_colorbar", None)
        if cax.get_visible() and cb is not None and id(getattr(cb, "mappable", None)) in ids:
            return cax.get_tightbbox(r)
    return None


def _bb_image(fig: Figure, ax: Any, r: Any, f: dict) -> Bbox | None:
    if not ax.images:
        return None
    bb = _ext(ax.images[0], r)
    frame = ax.get_window_extent(r)
    return Bbox.intersection(bb, frame) if bb is not None else None


def _bb_inset(fig: Figure, ax: Any, r: Any, f: dict) -> Bbox | None:
    frame = ax.get_window_extent(r)
    cands = [c for c in getattr(ax, "child_axes", ()) if c.images]
    for other in fig.axes:
        if other is not ax and other.images:
            b = other.get_window_extent(r)
            if frame.x0 <= b.x0 and b.x1 <= frame.x1 and frame.y0 <= b.y0 and b.y1 <= frame.y1:
                cands.append(other)
    unlabelled = [c for c in cands if not (c.get_title() or c.get_xlabel() or c.get_ylabel() or c.texts)]
    pick = (unlabelled or cands)[:1]
    return pick[0].get_window_extent(r) if pick else None


def _bb_metrics(fig: Figure, ax: Any, r: Any, f: dict) -> Bbox | None:
    texts = list(ax.texts)
    leg = ax.get_legend()
    if leg is not None:
        texts += list(leg.get_texts())
    hits = [t for t in texts if t.get_visible() and _METRIC_RE.search(plain(t.get_text() or ""))]
    return _union([_ext(t, r) for t in hits])


def _bb_text(fig: Figure, ax: Any, r: Any, f: dict) -> Bbox | None:
    hit = (f.get("where") or {}).get("text")
    if not hit:  # an issue without ``where``: read the text out of the message
        m = re.search(r"markup '([^']+)'", str(f.get("message", "")))
        if not m:
            return None
        hit = m.group(1)
    texts = [*ax.texts, ax.xaxis.label, ax.yaxis.label, ax.title, ax._left_title, ax._right_title,
             *ax.get_xticklabels(), *ax.get_yticklabels(), *fig.texts]
    leg = ax.get_legend()
    if leg is not None:
        texts += list(leg.get_texts())
    for t in texts:
        if t.get_visible() and hit in (t.get_text() or ""):
            return _ext(t, r)
    return None


def _bb_legend(fig: Figure, ax: Any, r: Any, f: dict) -> Bbox | None:
    leg = ax.get_legend()
    return _ext(leg, r) if leg is not None else None


def _bb_axes(fig: Figure, ax: Any, r: Any, f: dict) -> Bbox | None:
    return ax.get_window_extent(r)


_FINDERS: dict[str, Callable[..., Bbox | None]] = {
    "xaxis": _bb_xaxis, "yaxis": _bb_yaxis, "colorbar": _bb_colorbar, "image": _bb_image,
    "inset": _bb_inset, "metrics": _bb_metrics, "text": _bb_text, "legend": _bb_legend, "axes": _bb_axes,
}


def _anchor(fig: Figure, r: Any, f: dict[str, Any]) -> dict[str, Any]:
    """Where a finding points: kind, figure-fraction box, and how it was located.

    ``located_by`` is "where" (the finding's structured ``where["part"]``), "rule" (the
    rule's id fixes the anchor), "message" (the axis or the text is read out of the message,
    for issues without ``where``) or "fallback" (the intended part was not found, so the axes
    as a whole).
    """
    idx = f.get("axes")
    if not isinstance(idx, int) or not 0 <= idx < len(fig.axes):
        return {"kind": "figure", "box": None, "located_by": "rule"}
    ax = fig.axes[idx]
    part = (f.get("where") or {}).get("part")
    want, by = ANCHORS.get(str(f.get("rule"))), "rule"
    if part in _FINDERS:
        want, by = part, "where"
    elif want in (None, "axis?"):
        m = re.search(r"\b([xy])[ -]axis\b", str(f.get("message", "")))
        if m:
            want, by = m.group(1) + "axis", "message"
        else:
            want, by = "axes", ("fallback" if want else "rule")
    elif want == "text":
        by = "message"
    for kind in (want, *_FALLBACK.get(want, ())):
        box = _frac(fig, _FINDERS[kind](fig, ax, r, f))
        if box is not None:
            return {"kind": kind, "box": box, "located_by": by if kind == want else "fallback"}
    return {"kind": "figure", "box": None, "located_by": "fallback"}


def _data_axes(ax: Any) -> bool:
    return bool(ax.get_visible() and (ax.axison or ax.images or ax.collections or ax.lines or is_colorbar(ax)))


def _read(fig: Figure, findings: Sequence[dict[str, Any]], display_w_mm: float) -> _Side:
    """Rasterise ``fig`` as it is and locate every finding on it."""
    drawn: list[Text] = []
    original = Text.draw

    def spy(self: Text, renderer: Any) -> None:
        original(self, renderer)
        if self.get_visible() and (self.get_text() or "").strip():
            drawn.append(self)

    with _Agg(fig) as canvas:
        Text.draw = spy  # type: ignore[method-assign]
        try:
            canvas.draw()
        finally:
            Text.draw = original  # type: ignore[method-assign]
        r = canvas.get_renderer()
        axes_frames = {i: b for i, ax in enumerate(fig.axes) if _data_axes(ax)
                       if (b := _frac(fig, ax.get_window_extent(r)))}
        frames = list(axes_frames.values())
        texts = [b for t in drawn if (b := _frac(fig, _ext(t, r)))]
        anchors = {f["number"]: _anchor(fig, r, f) for f in findings}
        w_in = fig.get_figwidth()
        dpi = max(72.0, min(400.0, 1.6 * SHEET_DPI * display_w_mm / 25.4 / max(w_in, 1e-6)))
        face = fig.get_facecolor()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi, bbox_inches=None,
                    facecolor=face if face[3] > 0 else "white")
    buf.seek(0)
    with Image.open(buf) as img:
        rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    return _Side(rgb, fig.get_figheight() / fig.get_figwidth(), frames, texts, anchors, axes_frames)


# --------------------------------------------------------------------------- #
# The sheet
# --------------------------------------------------------------------------- #


class _Typesetter:
    """Measures and wraps text with the sheet's own renderer (exact, no estimates)."""

    def __init__(self, fig: Figure) -> None:
        self.r = fig.canvas.get_renderer()
        self.dpi = fig.dpi

    def width(self, s: str, pt: float, bold: bool = False) -> float:
        prop = FontProperties(size=pt, weight="bold" if bold else "normal")
        w, _, _ = self.r.get_text_width_height_descent(_esc(s), prop, ismath=False)
        return w / self.dpi * 25.4

    def wrap(self, s: str, width_mm: float, pt: float, *, bold: bool = False, max_lines: int = 3) -> list[str]:
        lines: list[str] = []
        cur = ""
        for word in s.split():
            trial = f"{cur} {word}".strip()
            if not cur or self.width(trial, pt, bold) <= width_mm:
                cur = trial
            else:
                lines.append(cur)
                cur = word
        if cur:
            lines.append(cur)
        if len(lines) > max_lines:
            lines = lines[:max_lines]
            last = lines[-1]
            while last and self.width(last + "\N{HORIZONTAL ELLIPSIS}", pt, bold) > width_mm:
                last = last.rsplit(" ", 1)[0] if " " in last else last[:-1]
            lines[-1] = last + "\N{HORIZONTAL ELLIPSIS}"
        return lines or [""]


def _esc(s: str) -> str:
    return s.replace("$", r"\$")


def _line(pt: float) -> float:
    return pt * _PT * _LEAD


@dataclass
class _Row:
    number: int | None  # None: a section heading
    status: str  # block | warn | fixed | heading | note
    title: str
    lines: list[str]
    tag: str = ""

    def height(self) -> float:
        if self.status == "heading":
            return _line(_BODY_PT) + 1.2
        if self.status == "note":
            return len(self.lines) * _line(_BODY_PT) + 1.5
        return 2 * _R + 0.2 + len(self.lines) * _line(_BODY_PT) + 1.6


class _Sheet:
    def __init__(self, width_mm: float, theme: Any) -> None:
        self.W = float(width_mm)
        self.theme = theme
        dark = relative_luminance(theme.background) < 0.3
        self.c = _DARK if dark else _LIGHT
        self.fig = Figure(figsize=(self.W / 25.4, 4.0), dpi=SHEET_DPI, facecolor=theme.background)
        FigureCanvasAgg(self.fig)
        self.ts = _Typesetter(self.fig)
        self.markers: list[dict[str, Any]] = []
        self._ops: list[Callable[[], None]] = []

    # -- deferred drawing: the height is known only once every block is measured --
    def defer(self, op: Callable[[], None]) -> None:
        self._ops.append(op)

    def finish(self, height_mm: float) -> Figure:
        self.H = float(height_mm)
        self.fig.set_size_inches(self.W / 25.4, self.H / 25.4)
        self.bg = self.fig.add_axes((0, 0, 1, 1), zorder=0)
        self.ui = self.fig.add_axes((0, 0, 1, 1), zorder=3)
        for a in (self.bg, self.ui):
            a.set_xlim(0, self.W)
            a.set_ylim(0, self.H)
            a.set_axis_off()
            a.patch.set_alpha(0)
        for op in self._ops:
            op()
        pin_text_fonts(self.fig)  # draws in the theme's fonts outside its rc_context too
        return self.fig

    # -- primitives (y measured from the top in mm; converted here) --
    def y(self, from_top: float) -> float:
        return self.H - from_top

    def text(self, x: float, top: float, s: str, pt: float, *, bold: bool = False, color: str | None = None,
             ha: str = "left", va: str = "top", fig_text: bool = False) -> None:
        kw = {"fontsize": pt, "fontweight": "bold" if bold else "normal", "color": color or self.theme.ink,
              "ha": ha, "va": va}
        if fig_text:
            self.fig.text(x / self.W, self.y(top) / self.H, _esc(s), **kw)
        else:
            self.ui.text(x, self.y(top), _esc(s), **kw, zorder=6)

    def card(self, x: float, top: float, w: float, h: float, accent: str | None) -> None:
        self.bg.add_patch(FancyBboxPatch(
            (x, self.y(top + h)), w, h, boxstyle="round,pad=0,rounding_size=1.6",
            facecolor=self.theme.background, edgecolor=self.theme.grid, linewidth=0.8, zorder=1,
        ))
        if accent:
            self.bg.add_patch(Rectangle((x + 1.6, self.y(top) - 0.7), w - 3.2, 0.7, facecolor=accent,
                                        edgecolor="none", zorder=2))

    def badge(self, cx: float, cy: float, number: int, status: str, *, gid: str | None = None) -> float:
        """Draw one marker centred at (cx, cy) in sheet mm (y up); returns its width."""
        col = self.c[status]
        if status == "fixed":
            w = self.badge_w(number, status)
            patch = FancyBboxPatch((cx - w / 2, cy - _R), w, 2 * _R, boxstyle=f"round,pad=0,rounding_size={_R * 0.55}",
                                   facecolor=col, edgecolor="none", zorder=7)
            label, ink = f"\N{CHECK MARK}{number}", self.theme.background
        elif status == "block":
            w = 2 * _R
            patch = Circle((cx, cy), _R, facecolor=col, edgecolor="none", zorder=7)
            label, ink = str(number), self.theme.background
        else:
            w = 2 * _R
            patch = Circle((cx, cy), _R - 0.25, facecolor=self.theme.background, edgecolor=col, linewidth=1.3,
                           zorder=7)
            label, ink = str(number), col
        if gid:
            patch.set_gid(gid)
        self.ui.add_patch(patch)
        self.ui.text(cx, cy, label, fontsize=_BODY_PT, fontweight="bold", color=ink, ha="center",
                     va="center_baseline", zorder=8)
        return w

    def badge_w(self, number: int, status: str) -> float:
        if status != "fixed":
            return 2 * _R
        return max(2 * _R, self.ts.width(f"\N{CHECK MARK}{number}", _BODY_PT, True) + 1.6)

    # -- the numbered list --
    def rows_height(self, rows: Sequence[_Row]) -> float:
        return sum(r.height() for r in rows)

    def draw_rows(self, x: float, top: float, w: float, rows: Sequence[_Row], side: str) -> None:
        cur = top
        for row in rows:
            if row.status == "heading":
                self.text(x, cur + 0.3, row.title, _BODY_PT, bold=True, color=self.theme.muted)
                cur += row.height()
                continue
            if row.status == "note":
                for i, ln in enumerate(row.lines):
                    self.text(x, cur + i * _line(_BODY_PT), ln, _BODY_PT, color=self.theme.muted)
                cur += row.height()
                continue
            bw = self.badge_w(row.number or 0, row.status)
            cy = self.y(cur + _R)
            self.badge(x + bw / 2, cy, row.number or 0, row.status)
            tx = x + max(bw, 2 * _R) + 1.6
            self.text(tx, cur + _R, row.title, _BODY_PT, bold=True, va="center_baseline")
            if row.tag:
                self.text(x + w, cur + _R, row.tag, _BODY_PT, bold=True, color=self.c[row.status], ha="right",
                          va="center_baseline")
            for i, ln in enumerate(row.lines):
                self.text(tx, cur + 2 * _R + 0.2 + i * _line(_BODY_PT), ln, _BODY_PT, color=self.theme.muted)
            cur += row.height()

    # -- the reproduced figure with its markers --
    def figure(self, side: _Side, x: float, top: float, w: float, groups: list[dict[str, Any]], name: str) -> None:
        """Place the raster at (x, top) with width w and pin ``groups`` of markers on it."""
        h = w * side.aspect
        y0 = self.y(top + h)
        ax = self.fig.add_axes((x / self.W, y0 / self.H, w / self.W, h / self.H), zorder=1)
        ax.imshow(side.rgb, aspect="auto", interpolation="antialiased")
        ax.set_axis_off()
        self.ui.add_patch(Rectangle((x, y0), w, h, facecolor="none", edgecolor=self.theme.grid, linewidth=0.6,
                                    zorder=4))

        def mm(box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
            return (x + box[0] * w, y0 + box[1] * h, x + box[2] * w, y0 + box[3] * h)

        frames = [mm(b) for b in side.frames]
        own_frames = {i: mm(b) for i, b in side.axes_frames.items()}
        texts = [mm(b) for b in side.texts]
        region = (x - _MARGIN + 0.6, y0 - _MARGIN + 0.6, x + w + _MARGIN - 0.6, y0 + h + _MARGIN - 0.6)
        placed: list[tuple[float, float, float, float]] = []
        for g in groups:
            box = mm(g["box"]) if g["box"] is not None else None
            if box is not None:  # text past the canvas edge is cut off in the raster too
                box = (max(box[0], x), max(box[1], y0), min(box[2], x + w), min(box[3], y0 + h))
            widths = [self.badge_w(n, s) for n, s in g["members"]]
            k = len(widths)
            row = (sum(widths) + 0.7 * (k - 1), 2 * _R)
            col = (max(widths), 2 * _R * k + 0.7 * (k - 1))
            layouts = [row] if k == 1 else [row, col]
            prefs = [_preferred(g["kind"], box, lw, lh, (x, y0, x + w, y0 + h)) for lw, lh in layouts]
            own = own_frames.get(g["axes"]) if g["axes"] is not None else None
            target = box or own
            others = [f for f in frames if own is None or f != own]
            if target is not None:
                others = [f for f in others if not _touches(f, target)]
            which, (cx, cy), covers = _place(prefs, layouts, region, frames, texts, placed, target, others)
            gw, gh = layouts[which]
            rect = (cx - gw / 2, cy - gh / 2, cx + gw / 2, cy + gh / 2)
            placed.append(rect)
            worst = g["members"][0][1]
            colour = self.c[worst]
            if box is not None and g["kind"] != "figure":
                p = 0.7
                ob = (box[0] - p, box[1] - p, box[2] + p, box[3] + p)
                self.ui.add_patch(Rectangle((ob[0], ob[1]), ob[2] - ob[0], ob[3] - ob[1], facecolor="none",
                                            edgecolor=colour, linewidth=1.1, linestyle=_LINESTYLE[worst], zorder=5))
                (ax_, ay_), (bx_, by_) = _nearest(rect, ob)
                if math.hypot(ax_ - bx_, ay_ - by_) > 0.6:
                    self.ui.plot([ax_, bx_], [ay_, by_], color=colour, linewidth=0.8, zorder=5,
                                 solid_capstyle="round")
            for i, ((num, status), bw) in enumerate(zip(g["members"], widths, strict=True)):
                if which == 0:
                    bx = rect[0] + sum(widths[:i]) + 0.7 * i + bw / 2
                    by = cy
                else:
                    bx, by = cx, rect[3] - _R - i * (2 * _R + 0.7)
                gid = f"mintmatter-review:{name}:{num}"
                self.badge(bx, by, num, status, gid=gid)
                self.markers.append({
                    "number": num, "side": name, "status": status, "anchor": g["kind"],
                    "center_mm": [round(bx, 2), round(self.H - by, 2)],
                    "covers_data": covers, "gid": gid,
                })


def _preferred(kind: str, box: tuple | None, gw: float, gh: float, raster: tuple) -> tuple[float, float]:
    """Where a group of markers (gw x gh mm) would ideally sit, by what it points at."""
    if box is None:
        return (raster[0] + gw / 2, raster[3] + gh / 2 + 0.6)
    x0, y0, x1, y1 = box
    if kind in ("xaxis", "metrics", "text", "legend", "inset"):
        return (x1 + gw / 2 + 1.2, (y0 + y1) / 2)
    if kind in ("yaxis", "colorbar"):
        return ((x0 + x1) / 2, y1 + gh / 2 + 1.2)
    if kind == "image":
        return (x1 - gw / 2, y0 - gh / 2 - 1.2)
    return (x1 - gw / 2, y1 + gh / 2 + 1.2)


def _overlap(rects: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    w = np.clip(np.minimum(rects[:, 2], box[2]) - np.maximum(rects[:, 0], box[0]), 0, None)
    h = np.clip(np.minimum(rects[:, 3], box[3]) - np.maximum(rects[:, 1], box[1]), 0, None)
    return w * h


def _touches(a: tuple, b: tuple) -> bool:
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def _gap(rects: np.ndarray, box: tuple) -> np.ndarray:
    """Distance from each candidate rectangle to ``box`` (0 where they touch)."""
    dx = np.maximum.reduce([np.zeros(len(rects)), box[0] - rects[:, 2], rects[:, 0] - box[2]])
    dy = np.maximum.reduce([np.zeros(len(rects)), box[1] - rects[:, 3], rects[:, 1] - box[3]])
    return np.hypot(dx, dy)


def _place(prefs: list, layouts: list, region: tuple, frames: list, texts: list,
           placed: list, target: tuple | None = None, others: Sequence[tuple] = ()) -> tuple[int, tuple[float, float], bool]:
    """The free spot nearest the preferred one, over the group's layouts (row, column).

    Never on an axes frame (the data) or another marker, and off the figure's own text
    wherever there is room. Returns the layout, the centre, and whether the group had to sit
    on a frame because nothing else was free.
    """
    best: tuple[float, int, tuple[float, float], bool] | None = None
    for which, ((gw, gh), pref) in enumerate(zip(layouts, prefs, strict=True)):
        xs = np.arange(region[0] + gw / 2, region[2] - gw / 2 + 1e-9, 0.35)
        ys = np.arange(region[1] + gh / 2, region[3] - gh / 2 + 1e-9, 0.35)
        if xs.size == 0 or ys.size == 0:
            continue
        cx, cy = (a.ravel() for a in np.meshgrid(xs, ys))
        rects = np.stack([cx - gw / 2, cy - gh / 2, cx + gw / 2, cy + gh / 2], axis=1)
        hard = np.zeros(cx.size)
        for b in frames:
            hard += _overlap(rects, (b[0] - 0.35, b[1] - 0.35, b[2] + 0.35, b[3] + 0.35))
        for b in placed:
            hard += _overlap(rects, (b[0] - 0.5, b[1] - 0.5, b[2] + 0.5, b[3] + 0.5))
        soft = np.zeros(cx.size)
        for b in texts:
            soft += _overlap(rects, (b[0] - 0.2, b[1] - 0.2, b[2] + 0.2, b[3] + 0.2))
        # near what it points at, nearer to it than to any other panel, off the figure's
        # text; a column is a little less natural to read than a row
        cost = 0.5 * np.hypot(cx - pref[0], cy - pref[1]) + 12.0 * soft + 6.0 * (soft > 0) + 1.5 * which
        if target is not None:
            d_own = _gap(rects, target)
            cost = cost + 2.0 * d_own
            if others:
                d_other = np.min(np.stack([_gap(rects, o) for o in others]), axis=0)
                cost = cost + 4.0 * np.clip(d_own + 0.8 - d_other, 0, None)
        free = hard <= 1e-9
        covers = not free.any()
        cost = cost + 1e3 * hard if covers else np.where(free, cost, np.inf)
        i = int(np.argmin(cost))
        cand = (float(cost[i]) + (1e6 if covers else 0.0), which, (float(cx[i]), float(cy[i])), covers)
        if best is None or cand[0] < best[0]:
            best = cand
    if best is None:
        return 0, prefs[0], False
    return best[1], best[2], best[3]


def _nearest(a: tuple, b: tuple) -> tuple[tuple[float, float], tuple[float, float]]:
    """Closest points of two axis-aligned rectangles (x0, y0, x1, y1)."""

    def axis(a0: float, a1: float, b0: float, b1: float) -> tuple[float, float]:
        if a1 < b0:
            return a1, b0
        if b1 < a0:
            return a0, b1
        m = (max(a0, b0) + min(a1, b1)) / 2
        return m, m

    ax_, bx_ = axis(a[0], a[2], b[0], b[2])
    ay_, by_ = axis(a[1], a[3], b[1], b[3])
    return (ax_, ay_), (bx_, by_)


def _groups(findings: Sequence[dict[str, Any]], anchors: dict[int, dict], status: dict[int, str]) -> list[dict]:
    """Findings that point at the same region share one outline and a row of markers."""
    out: dict[tuple, dict] = {}
    rank = {"block": 0, "warn": 1, "fixed": 2}
    for f in findings:
        n = f["number"]
        a = anchors[n]
        key = (f.get("axes"), a["kind"], a["box"])
        g = out.setdefault(key, {"kind": a["kind"], "box": a["box"], "axes": f.get("axes"), "members": []})
        g["members"].append((n, status[n]))
    for g in out.values():
        g["members"].sort(key=lambda m: (rank[m[1]], m[0]))
    return list(out.values())


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #


def _status(f: dict[str, Any]) -> str:
    return "block" if f["blocks_ship"] else "warn"


def _match(before: list[dict], after: list[dict]) -> tuple[dict[int, dict], list[dict]]:
    """Pair after-findings with the before-finding they repeat (same rule and axes)."""
    pool = list(after)
    pairs: dict[int, dict] = {}
    for f in before:
        for g in pool:
            if g.get("rule") == f.get("rule") and g.get("axes") == f.get("axes"):
                pairs[f["number"]] = g
                pool.remove(g)
                break
    return pairs, pool


def _plan(fig_or_exp: Any, claim: str | None, fixed: Any, *, render_preview: bool = True) -> dict[str, Any]:
    """Audit, number, and (for a before/after) fix a copy and re-audit it."""
    from ._plotly_audit import _copy_plotly, _plotly_to_preview_figure, is_plotly_figure

    is_plotly = is_plotly_figure(fig_or_exp)
    if is_plotly:
        fig: Any = _plotly_to_preview_figure(fig_or_exp) if render_preview else None
    else:
        fig = _figure_of(fig_or_exp, "the figure")
    report = check_matter(fig_or_exp, claim)
    findings = _number(report["issues"])
    rules_passed = sum(1 for c in report.get("matter_rules_checked", ()) if c.get("status") == "passed")
    plan: dict[str, Any] = {"fig": fig, "report": report, "findings": findings, "ship": bool(report["ship"]),
                            "rules_passed": rules_passed, "fixed": None}
    if fixed is None or fixed is False:
        return plan
    is_exp = hasattr(fig_or_exp, "summary") and hasattr(fig_or_exp, "fig")
    if is_plotly:
        if fixed is True:
            after_plotly = _copy_plotly(fig_or_exp)
            fix_report = _apply_fix(after_plotly)
            after_report = check_matter(after_plotly, claim)
            after_fig: Any = _plotly_to_preview_figure(after_plotly) if render_preview else None
            method = "mm.fix on a copy (Plotly deep copy)"
        elif is_plotly_figure(fixed):
            fix_report = None
            after_report = check_matter(fixed, claim)
            after_fig = _plotly_to_preview_figure(fixed) if render_preview else None
            method = "a fixed Plotly figure supplied by the caller"
        else:
            after_fig = _figure_of(fixed, "fixed=")
            fix_report = None
            after_report = check_matter(after_fig, claim)
            method = "a fixed figure supplied by the caller"
    else:
        if fixed is True:
            after_fig = _copy(fig)
            fix_report = _apply_fix(after_fig)
            method = "mm.fix on a copy (pickle round trip)"
        else:
            after_fig = _figure_of(fixed, "fixed=")
            fix_report = None
            method = "a fixed figure supplied by the caller"
        after_report = check_matter(_ExpView(fig_or_exp, after_fig) if is_exp else after_fig, claim)
    after_all = _number(after_report["issues"])
    pairs, introduced = _match(findings, after_all)
    next_n = len(findings) + 1
    for g in introduced:
        g["number"], next_n = next_n, next_n + 1
    changed_by: dict[tuple, str] = {}
    for c in (fix_report or {}).get("changed", ()):
        changed_by[(c["rule"], c["axes"])] = c["action"]
    repaired, needs = [], []
    for f in findings:
        if f["number"] in pairs:
            g = pairs[f["number"]]
            g["number"] = f["number"]
            f["status"] = "needs_human"
            needs.append(g)
        else:
            f["status"] = "repaired"
            action = changed_by.get((f.get("rule"), f.get("axes")))
            if action is None:
                action = ("no longer found after the other repairs" if fix_report is not None
                          else "not found in the supplied figure")
            f["action"] = action
            repaired.append(f)
    changed = [dict(c, numbers=[f["number"] for f in repaired if (f.get("rule"), f.get("axes")) ==
                                (c["rule"], c["axes"])]) for c in (fix_report or {}).get("changed", ())]
    if fix_report is None:
        changed = [{"rule": f["rule"], "axes": f.get("axes"), "action": f["action"], "numbers": [f["number"]]}
                   for f in repaired]
    keys = ("number", "rule", "axes", "severity", "blocks_ship", "message", "fix_hint", "title", "statement")
    plan["fixed"] = {
        "changed": changed,
        "needs_human": [{k: g.get(k) for k in keys} for g in needs],
        "introduced": [{k: g.get(k) for k in keys} for g in introduced],
        "ship": bool(after_report["ship"]),
        "method": method,
    }
    plan["after_fig"] = after_fig
    plan["after_findings"] = needs + introduced
    plan["repaired"] = repaired
    return plan


def _counts(findings: Sequence[dict]) -> tuple[int, int]:
    return len(findings), sum(1 for f in findings if f["blocks_ship"])


def _plural(n: int, one: str, many: str | None = None) -> str:
    return f"{n} {one if n == 1 else (many or one + 's')}"


def _headline(plan: dict[str, Any]) -> tuple[str, str]:
    n, b = _counts(plan["findings"])
    fx = plan["fixed"]
    if fx is None:
        if n == 0:
            return ("No findings: nothing a reviewer would flag",
                    f"mm.check_matter applied {_plural(plan['rules_passed'], 'rule')} to this figure; all passed.")
        verdict = f"{b} block{'s' if b == 1 else ''} shipping" if b else "none blocks shipping"
        return (f"{_plural(n, 'finding')} a reviewer would raise; {verdict}",
                "Audited with mm.check_matter. Each number sits beside the part of the figure it concerns.")
    r, h = len(plan["repaired"]), len(fx["needs_human"]) + len(fx["introduced"])
    if n == 0:
        return ("No findings, so nothing to repair", "mm.check_matter found nothing on this figure.")
    tail = f"{_plural(h, 'needs', 'need')} a person" if h else "nothing is left"
    if fx["ship"] and not plan["ship"]:
        tail += " and the copy now ships"
    return (f"mm.fix repaired {r} of {_plural(n, 'finding')}; {tail}",
            ("Left: as submitted, audited by mm.check_matter. Right: a copy after mm.fix, re-audited "
             "(your figure is not changed)."))


def review_sheet(
    fig_or_exp: Figure | mint.Explanation,
    *,
    claim: str | None = None,
    fixed: bool | Figure | mint.Explanation | None = None,
    title: str | None = None,
    width_mm: float = 183,
    style: str | None = None,
) -> tuple[Figure, dict[str, Any]]:
    """Build the review sheet without saving it: ``(sheet Figure, result)``.

    ``result`` is :func:`review`'s return value without ``paths`` or the sheet's own check.
    Every marker drawn carries the gid ``"mintmatter-review:<side>:<number>"``.
    """
    width_mm = float(width_mm)
    if not 120 <= width_mm <= 400:
        raise mint.ExplainError(
            f"review() width_mm={width_mm:g} is outside 120 to 400 mm.",
            fix_hint="Use a full page width, e.g. mintfig.specs.JOURNALS['science'].widths_mm['full'].",
        )
    plan = _plan(fig_or_exp, claim, fixed)
    two = plan["fixed"] is not None
    col_w = (width_mm - 2 * _PAD - _GAP) / 2
    fig_w = (col_w if two else (width_mm - 2 * _PAD - _GAP) * 0.6) - 2 * _MARGIN
    before = _read(plan["fig"], plan["findings"], fig_w)
    after = _read(plan["after_fig"], plan["after_findings"] + plan["repaired"], fig_w) if two else None

    theme = get_theme(style or "mintfig")
    with theme.rc_context(get_spec("screen")):
        sheet = _Sheet(width_mm, theme)
        head, sub = _headline(plan)
        head = title or head
        text_w = width_mm - 2 * _PAD
        sub_lines = sheet.ts.wrap(sub, text_w, _BODY_PT, max_lines=2)
        top = _PAD
        sheet.defer(lambda: sheet.text(_PAD, _PAD, head, _HEAD_PT, bold=True, fig_text=True))
        y_sub = top + _line(_HEAD_PT) + 0.4
        for i, ln in enumerate(sub_lines):
            sheet.defer(lambda i=i, ln=ln: sheet.text(_PAD, y_sub + i * _line(_BODY_PT), ln, _BODY_PT,
                                                      color=theme.muted))
        y_key = y_sub + len(sub_lines) * _line(_BODY_PT) + 0.8
        _key(sheet, _PAD, y_key, two)
        body_top = y_key + 2 * _R + 3.0

        if two:
            rows_l = _rows(sheet, plan, "before", col_w - 4.0)
            rows_r = _rows(sheet, plan, "after", col_w - 4.0)
            fig_h = max(before.aspect, after.aspect) * fig_w + 2 * _MARGIN  # type: ignore[union-attr]
            head_h = _line(_CARD_PT) + 2.5
            list_h = max(sheet.rows_height(rows_l), sheet.rows_height(rows_r))
            card_h = head_h + fig_h + list_h + 2.5
            _, b = _counts(plan["findings"])
            fx = plan["fixed"]
            left_x, right_x = _PAD, _PAD + col_w + _GAP
            after_block = sum(1 for g in plan["after_findings"] if g["blocks_ship"])
            r_status = ("SHIPS" if fx["ship"] else
                        f"{after_block} STILL BLOCK{'S' if after_block == 1 else ''}" if after_block else "DOES NOT SHIP")
            l_status = _status_text(plan["ship"], b)
            r_col = sheet.c["fixed"] if fx["ship"] else (sheet.c["block"] if after_block else sheet.c["warn"])
            l_col = sheet.c["fixed"] if plan["ship"] else sheet.c["block"]
            for (cx, label, status, colr, side, rows, name, findings, statuses) in (
                (left_x, "As submitted", l_status, l_col, before, rows_l, "before", plan["findings"],
                 {f["number"]: _status(f) for f in plan["findings"]}),
                (right_x, "After mm.fix", r_status, r_col, after, rows_r, "after",
                 plan["after_findings"] + plan["repaired"],
                 {**{g["number"]: _status(g) for g in plan["after_findings"]},
                  **{f["number"]: "fixed" for f in plan["repaired"]}}),
            ):
                _card(sheet, cx, body_top, col_w, card_h, label, status, colr, side, rows, name, findings,
                      statuses, fig_w, head_h)
            height = body_top + card_h + _PAD
        else:
            height = _single(sheet, plan, before, body_top, fig_w)
        fig = sheet.finish(height)

    fx = plan["fixed"]
    findings_out = []
    for f in plan["findings"]:
        a = before.anchors[f["number"]]
        findings_out.append({**f, "anchor": {"kind": a["kind"], "located_by": a["located_by"]}})
    result = {
        "ship": plan["ship"],
        "findings": findings_out,
        "fixed": None if fx is None else {k: fx[k] for k in ("changed", "needs_human", "introduced", "ship", "method")},
        "paths": [],
        "size_mm": [round(float(width_mm), 1), round(float(height), 1)],
        "markers": sheet.markers,
    }
    return fig, result



def _status_text(ship: bool, blocking: int) -> str:
    if ship:
        return "SHIPS"
    return f"DOES NOT SHIP \N{MIDDLE DOT} {blocking} BLOCKING" if blocking else "DOES NOT SHIP"


def _single(sheet: _Sheet, plan: dict[str, Any], side: _Side, top: float, fig_w: float) -> float:
    """One card: the figure at the left, the list beside it, the rest of the list flowing
    below in two columns. Returns the sheet height."""
    card_x, card_w = _PAD, sheet.W - 2 * _PAD
    head_h = _line(_CARD_PT) + 2.5
    block_w = fig_w + 2 * _MARGIN
    block_h = side.aspect * fig_w + 2 * _MARGIN
    rx = card_x + block_w + 1.5
    rw = card_x + card_w - 2.0 - rx
    beside = _rows(sheet, plan, "before", rw)
    k, used = 0, 0.0
    while k < len(beside) and used + beside[k].height() <= block_h:
        used += beside[k].height()
        k += 1
    bw = (card_w - 4.0 - _GAP) / 2
    below = _rows(sheet, plan, "before", bw)[k:]
    heights = [r.height() for r in below]
    split = min(range(len(below) + 1), key=lambda i: max(sum(heights[:i]), sum(heights[i:])))
    cols = (below[:split], below[split:])
    below_h = max((sum(r.height() for r in c) for c in cols), default=0.0)
    card_h = head_h + max(block_h, used) + (below_h + 1.0 if below else 0.0) + 1.5
    _, b = _counts(plan["findings"])
    colour = sheet.c["fixed"] if plan["ship"] else sheet.c["block"]
    status = _status_text(plan["ship"], b)
    statuses = {f["number"]: _status(f) for f in plan["findings"]}
    groups = _groups(plan["findings"], side.anchors, statuses)
    sheet.defer(lambda: sheet.card(card_x, top, card_w, card_h, colour))
    sheet.defer(lambda: sheet.text(card_x + 2.0, top + 2.0, "As submitted", _CARD_PT, bold=True))
    sheet.defer(lambda: sheet.text(card_x + card_w - 2.0, top + 2.0, status, _BODY_PT, bold=True, color=colour,
                                   ha="right"))
    sheet.defer(lambda: sheet.figure(side, card_x + _MARGIN, top + head_h + _MARGIN, fig_w, groups, "before"))
    sheet.defer(lambda: sheet.draw_rows(rx, top + head_h + 0.8, rw, beside[:k], "before"))
    below_top = top + head_h + max(block_h, used) + 1.0
    for i, c in enumerate(cols):
        if c:
            cx = card_x + 2.0 + i * (bw + _GAP)
            sheet.defer(lambda cx=cx, c=c: sheet.draw_rows(cx, below_top, bw, c, "before"))
    return top + card_h + _PAD

def _key(sheet: _Sheet, x: float, top: float, two: bool) -> None:
    """The marker key under the headline: filled, open, check."""
    items = [("block", "blocks shipping"), ("warn", "warning")]
    if two:
        items.append(("fixed", "repaired by mm.fix"))
    cur = x
    cy_top = top + _R
    for status, label in items:
        bw = sheet.badge_w(1, status)
        sheet.defer(lambda cur=cur, bw=bw, status=status: sheet.badge(cur + bw / 2, sheet.y(cy_top), 1, status))
        sheet.defer(lambda cur=cur, bw=bw, label=label: sheet.text(cur + bw + 1.2, cy_top, label, _BODY_PT,
                                                                   color=sheet.theme.muted, va="center_baseline"))
        cur += bw + 1.2 + sheet.ts.width(label, _BODY_PT) + 4.5


def _card(sheet: _Sheet, x: float, top: float, w: float, h: float, label: str, status: str, colour: str,
          side: _Side | None, rows: list[_Row], name: str, findings: list[dict], statuses: dict[int, str],
          fig_w: float, head_h: float) -> None:
    sheet.defer(lambda: sheet.card(x, top, w, h, colour))
    sheet.defer(lambda: sheet.text(x + 2.0, top + 2.0, label, _CARD_PT, bold=True))
    if status:
        sheet.defer(lambda: sheet.text(x + w - 2.0, top + 2.0, status, _BODY_PT, bold=True, color=colour, ha="right"))
    assert side is not None
    groups = _groups(findings, side.anchors, statuses)
    fx = x + (w - fig_w) / 2
    sheet.defer(lambda: sheet.figure(side, fx, top + head_h + _MARGIN, fig_w, groups, name))
    if rows:
        list_top = top + head_h + side.aspect * fig_w + 2 * _MARGIN
        sheet.defer(lambda: sheet.draw_rows(x + 2.0, list_top, w - 4.0, rows, name))


def _rows(sheet: _Sheet, plan: dict[str, Any], which: str, width: float) -> list[_Row]:
    """The numbered list for one side, wrapped to ``width`` mm."""
    ts = sheet.ts
    text_w = width - 2 * _R - 1.6
    two = plan["fixed"] is not None
    rows: list[_Row] = []

    def finding_row(f: dict, status: str, lines: list[str]) -> _Row:
        return _Row(f["number"], status, f["title"], lines, _TAG[status] if status != "fixed" else "")

    if which == "before":
        if not plan["findings"]:
            return [_Row(None, "note", "", ts.wrap(
                f"No findings. mm.check_matter applied {_plural(plan['rules_passed'], 'rule')}; none fired.",
                width, _BODY_PT))]
        panel = [f for f in plan["findings"] if f.get("axes") is not None]
        whole = [f for f in plan["findings"] if f.get("axes") is None]
        for group, heading in ((panel, None), (whole, "Whole figure")):
            if group and heading and panel:
                rows.append(_Row(None, "heading", heading, []))
            for f in group:
                lines = ts.wrap(f["statement"], text_w, _BODY_PT, max_lines=2)
                if not two:
                    lines += ts.wrap("Fix: " + str(f.get("fix_hint") or ""), text_w, _BODY_PT, max_lines=3)
                rows.append(finding_row(f, _status(f), lines))
        return rows
    fx = plan["fixed"]
    if not plan["findings"]:
        return [_Row(None, "note", "", ["Nothing to repair."])]
    if plan["repaired"]:
        rows.append(_Row(None, "heading", "Repaired by mm.fix", []))
        for f in plan["repaired"]:
            rows.append(_Row(f["number"], "fixed", f["title"],
                             ts.wrap(_sentence(f["action"]), text_w, _BODY_PT, max_lines=2), ""))
    needs = plan["after_findings"]
    if needs:
        rows.append(_Row(None, "heading", "Still needs a person", []))
        intro = {g["number"] for g in fx["introduced"]}
        for g in needs:
            hint = ("New after the fix. " if g["number"] in intro else "") + str(g.get("fix_hint") or "")
            rows.append(finding_row(g, _status(g), ts.wrap(hint, text_w, _BODY_PT, max_lines=3)))
    else:
        rows.append(_Row(None, "note", "", ["Nothing left for a person."]))
    return rows


def _sentence(s: str) -> str:
    s = s.strip()
    s = s[:1].upper() + s[1:]
    return s if s.endswith(".") else s + "."


def review(
    fig_or_exp: Figure | mint.Explanation,
    *,
    claim: str | None = None,
    out: str | Path | None = None,
    fixed: bool | Figure | mint.Explanation | None = None,
    title: str | None = None,
    width_mm: float = 183,
    style: str | None = None,
) -> dict[str, Any]:
    """Audit a figure and draw the findings on it.

    Parameters
    ----------
    fig_or_exp
        A Matplotlib figure (anyone's: it is reproduced as drawn, not restyled) or a
        ``mint.Explanation`` / ``mm.render`` result.
    claim
        The sentence the figure supports; checked against the panels' computed facts.
    out
        ``.png`` or ``.pdf`` path for the sheet. Without it nothing is written.
    fixed
        ``True``: a before/after sheet; the right side is a copy of the figure (pickle round
        trip) with :func:`mintmatter.fix` applied and re-audited. The caller's figure is not
        changed. A Figure or Explanation: use it as the "after" side.
    title
        Replaces the computed headline.
    width_mm
        Sheet width; resolve journal widths from ``mintfig.specs.JOURNALS``.
    style
        A mintfig style for the sheet (the reproduced figure keeps its own look).

    Returns
    -------
    dict
        ``ship`` (the original figure's), ``findings`` (numbered as on the sheet, each with
        ``number``, ``rule``, ``severity``, ``blocks_ship``, ``message``, ``fix_hint``,
        ``axes``, ``tier``, ``basis``, ``title``, ``statement`` and ``anchor``), ``fixed``
        (``None``, or ``changed`` (what mm.fix did), ``needs_human`` (what the re-audit still
        finds), ``introduced``, ``ship``, ``method``), ``paths``, ``size_mm``, ``markers``
        (one per marker drawn: ``number``, ``side``, ``status``, ``anchor``, ``center_mm``
        from the top-left, ``covers_data``) and ``sheet`` (mintfig's ship gate run on the
        sheet itself, read with the PNG shown at half its pixel width).
    """
    if out is not None:
        out = Path(out)
        if out.suffix.lower() not in (".png", ".pdf"):
            raise mint.ExplainError(
                f"review(out=...) writes .png or .pdf, not {out.suffix or 'a path with no suffix'!r}.",
                fix_hint="Name the sheet 'review.png' or 'review.pdf'.",
            )
    sheet, result = review_sheet(fig_or_exp, claim=claim, fixed=fixed, title=title, width_mm=width_mm, style=style)
    half_px = max(1, round(sheet.get_figwidth() * SHEET_DPI / 2))
    gate = mint.check(sheet, width=half_px, dpi=SHEET_DPI)
    result["sheet"] = {"ship": bool(gate["ship"]), "issues": list(gate["issues"]), "read_at_px": half_px}
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        sheet.savefig(out, dpi=SHEET_DPI, facecolor=sheet.get_facecolor())
        result["paths"] = [str(out)]
    return result


def review_brief(result: dict[str, Any]) -> dict[str, Any]:
    """What a command line or a tool reports of a :func:`review` result: the sheet's path,
    the verdict, the numbered findings (number, rule, title, blocks_ship, statement, fix_hint,
    axes, where), what ``fixed=True`` repaired and what still needs a person, and the text list."""
    keys = ("number", "rule", "title", "blocks_ship", "statement", "fix_hint", "axes", "where")
    fx = result.get("fixed")
    return {
        "path": (result.get("paths") or [None])[0],
        "ship": bool(result["ship"]),
        "findings": [{k: f.get(k) for k in keys if f.get(k) is not None} for f in result["findings"]],
        "fixed": None if fx is None else {
            "changed": [{k: c.get(k) for k in ("rule", "axes", "action", "numbers")} for c in fx["changed"]],
            "needs_human": [g.get("number") for g in [*fx["needs_human"], *fx["introduced"]]],
            "ship": bool(fx["ship"]),
        },
        "text": review_text(result),
    }


def review_text(
    fig_or_result: Figure | mint.Explanation | dict[str, Any],
    *,
    claim: str | None = None,
    fixed: bool | Figure | mint.Explanation | None = None,
) -> str:
    """The review sheet's numbered list as plain text, for terminals and chat.

    Pass a figure (audited here, with ``claim`` and ``fixed`` as in :func:`review`) or the
    dict :func:`review` returned (formatted as is). Numbers and order match the sheet.
    """
    if isinstance(fig_or_result, dict):
        res = fig_or_result
        findings, fx = res["findings"], res.get("fixed")
        ship = res["ship"]
    else:
        plan = _plan(fig_or_result, claim, fixed, render_preview=False)
        findings, ship = plan["findings"], plan["ship"]
        fx = plan["fixed"]
        if fx is not None:
            fx = dict(fx)
            fx["repaired"] = [{k: f.get(k) for k in ("number", "rule", "title", "action")} for f in plan["repaired"]]
    n, b = _counts(findings)
    verdict = "ships" if ship else "does not ship"
    if n == 0:
        return f"mintmatter review: no findings; the figure {verdict}."
    lines = [f"mintmatter review: {_plural(n, 'finding')}, {b} blocking; the figure {verdict}."]
    whole_started = False
    for f in findings:
        if f.get("axes") is None and not whole_started:
            lines.append("Whole figure:")
            whole_started = True
        compared = (f.get("where") or {}).get("axes_compared")
        where = (f"axes {f['axes']}" if f.get("axes") is not None
                 else f"axes {' and '.join(map(str, compared))}" if compared else "figure")
        tag = "BLOCKS SHIP" if f["blocks_ship"] else "WARNING"
        lines.append(f"{f['number']:>2}. [{tag}] {f['title']} ({where}): {f['statement']}")
        lines.append(f"    Fix: {f.get('fix_hint') or ''}")
    if fx is not None:
        repaired = fx.get("repaired")
        if repaired is None:
            needs = {g["number"] for g in fx["needs_human"]}
            actions = {}
            for c in fx["changed"]:
                for num in c.get("numbers", ()):
                    actions[num] = c["action"]
            repaired = [{"number": f["number"], "title": f["title"],
                         "action": f.get("action") or actions.get(f["number"], "no longer found")}
                        for f in findings if f["number"] not in needs]
        left = len(fx["needs_human"]) + len(fx["introduced"])
        lines.append(f"After {fx['method']}: {len(repaired)} repaired, {left} need a person; "
                     f"the copy {'ships' if fx['ship'] else 'does not ship'}.")
        for f in repaired:
            lines.append(f"{f['number']:>2}. [REPAIRED] {f['title']}: {_sentence(str(f['action']))}")
        for g in [*fx["needs_human"], *fx["introduced"]]:
            tag = "BLOCKS SHIP" if g["blocks_ship"] else "WARNING"
            lines.append(f"{g['number']:>2}. [{tag}] {g['title']}: still needs a person. Fix: {g.get('fix_hint') or ''}")
    return "\n".join(lines)
