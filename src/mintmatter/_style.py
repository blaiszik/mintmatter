"""Helpers shared by every panel module: axes, label placement, peak tags, units.

Converted kinds pass a :class:`~mintmatter._core.MatterCtx`, so sizes follow the target.
The legacy call shapes (``clean_axes(ax, theme)``, ``annotate_box(ax, text, xy, theme)``
and ``make_matter_panel(draw_with_theme, ...)``) stay until every module converts;
panels built through ``make_matter_panel`` are ``kind="custom"``.

Shared drawing helpers (one implementation each; modules import them from here):

* :data:`NARROW_EM`: below this many label ems (``m.width_em``) a panel simplifies.
* :class:`LabelPlacer` with :class:`Label`, :class:`Spot` and :func:`draw_label`: direct
  labels measured in mm on the final plot box, kept clear of marks and of each other, with
  a leader only when a label has to move away from its point. ``LabelPlacer.place_offsets``
  with :func:`ring_offsets` tries caller-ordered offsets instead. A label that finds no
  clear spot is reported with :func:`advise_dropped` (``m.advise`` with
  :func:`dropped_label_issue`).
* :func:`place_peak_tags` with :class:`PeakTag`: reflection and impurity labels above
  peaks (horizontal when they fit, all vertical when any would stack).
* Units: :func:`split_unit`, :data:`NM_PER_UNIT`, :func:`nice_number`; argument checks:
  :func:`text_arg`.
"""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.transforms import offset_copy
from mintfig._explain.core import PT_TO_MM, Panel
from mintfig.themes import Theme, contrast_ratio, get_theme

from ._core import MatterCtx, fail

__all__ = [
    "ALL_DIRS",
    "FAR_TIERS",
    "LABEL_DIRS",
    "NARROW_EM",
    "NM_PER_UNIT",
    "TAG_FIT_ROUNDS",
    "WIDE_DIRS",
    "Label",
    "LabelPlacer",
    "PeakTag",
    "PlacedTag",
    "Spot",
    "advise_dropped",
    "annotate_box",
    "clean_axes",
    "draw_label",
    "dropped_label_issue",
    "is_dark_theme",
    "make_matter_panel",
    "nice_number",
    "pick_contrast_ink",
    "place_peak_tags",
    "resolve_theme",
    "ring_offsets",
    "seq_cmap",
    "split_unit",
    "text_arg",
]

# Screen-scale sizes of the legacy path (unconverted modules only).
_LEGACY_TICK_PT = 8.5
_LEGACY_ANNOT_PT = 8.0
_LEGACY_BOX_LW = 0.7


def resolve_theme(style: str | Theme = "folio") -> Theme:
    return style if isinstance(style, Theme) else get_theme(style)


def is_dark_theme(theme: Theme) -> bool:
    r, g, b = to_rgb(theme.background)
    return (0.299 * r + 0.587 * g + 0.114 * b) < 0.45


def seq_cmap(theme: Theme | MatterCtx, name: str = "mintmatter_seq") -> LinearSegmentedColormap:
    """Build a CVD-safe sequential colormap matching the active mintfig theme."""
    th = theme.theme if isinstance(theme, MatterCtx) else theme
    return LinearSegmentedColormap.from_list(name, list(th.seq_stops), N=256)


def clean_axes(ax: Axes, theme: Theme | MatterCtx, *, grid_x: bool = False, grid_y: bool = True) -> None:
    """Despine and theme the ticks and gridlines; tick labels at ``m.tick_pt``."""
    m = theme if isinstance(theme, MatterCtx) else None
    th = m.theme if m is not None else theme
    ax.set_facecolor(th.background)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    # Axis and grid strokes follow the target's scale like data lines do (0.6 pt on screen,
    # ~0.46 pt at Nature, ~1.27 pt on a slide), floored at the target's thinnest stroke.
    axis_lw = m.lw(th.axis_lw) if m is not None else th.axis_lw
    grid_lw = m.lw(th.grid_lw) if m is not None else th.grid_lw
    for side in ("left", "bottom"):
        ax.spines[side].set_color(th.axis)
        ax.spines[side].set_linewidth(axis_lw)
    if m is not None:
        ax.tick_params(
            colors=th.ink,
            labelsize=m.tick_pt,
            length=th.tick_length * m.scale if th.tick_length else m.lw(3.0),
            width=axis_lw,
        )
        ax.xaxis.label.set_fontsize(m.label_pt)
        ax.yaxis.label.set_fontsize(m.label_pt)
    else:
        ax.tick_params(colors=th.ink, labelsize=_LEGACY_TICK_PT, length=3.0, width=th.axis_lw)
    ax.xaxis.label.set_color(th.ink)
    ax.yaxis.label.set_color(th.ink)
    ax.grid(False)
    if grid_y:
        ax.yaxis.grid(True, color=th.grid, linewidth=grid_lw, linestyle=th.grid_style)
    if grid_x:
        ax.xaxis.grid(True, color=th.grid, linewidth=grid_lw, linestyle=th.grid_style)
    ax.set_axisbelow(True)


def annotate_box(
    ax: Axes,
    text: str,
    xy: tuple[float, float],
    theme: Theme | MatterCtx,
    *,
    ha: str = "left",
    va: str = "top",
    fontsize: float | None = None,
    color: str | None = None,
    bold: bool = False,
) -> None:
    """Place a high-contrast callout box in axes-fraction coordinates.

    With a :class:`MatterCtx` the text may use chem markup and is drawn at ``m.annot_pt``.
    """
    m = theme if isinstance(theme, MatterCtx) else None
    th = m.theme if m is not None else theme
    size = fontsize if fontsize is not None else (m.annot_pt if m is not None else _LEGACY_ANNOT_PT)
    if m is not None:
        size = max(size, m.fine_pt)
    ax.text(
        xy[0],
        xy[1],
        m.chem(text) if m is not None else text,
        transform=ax.transAxes,
        ha=ha,
        va=va,
        fontsize=size,
        fontweight="bold" if bold else "normal",
        color=color or th.ink,
        bbox={
            "boxstyle": "round,pad=0.32",
            "facecolor": th.background,
            "edgecolor": th.grid,
            "linewidth": m.lw(_LEGACY_BOX_LW) if m is not None else _LEGACY_BOX_LW,
            "alpha": 0.94,
        },
        zorder=8,
    )


def pick_contrast_ink(bg_hex: str, theme: Theme | MatterCtx) -> str:
    """Choose white or theme ink for maximum WCAG contrast over a colored fill."""
    th = theme.theme if isinstance(theme, MatterCtx) else theme
    return "#FFFFFF" if contrast_ratio("#FFFFFF", bg_hex) >= contrast_ratio(th.ink, bg_hex) else th.ink


def make_matter_panel(
    draw_with_theme: Callable[[Axes, Theme], None],
    *,
    title: str | None = None,
    label: str | None = None,
    unit: str | None = None,
    height_mm: float = 64.0,
    describe: str = "Materials & chemistry panel",
    facts: list[str] | None = None,
    measure_note: str | None = None,
) -> Panel:
    """Legacy: a ``kind="custom"`` panel whose draw callback receives ``ctx.theme`` live.

    Unconverted modules use this until they move to ``matter_kind`` / ``matter_panel``.
    """

    def _draw(ctx: Any, ax: Axes) -> None:
        draw_with_theme(ax, ctx.theme)

    return Panel(
        kind="custom",
        title=title,
        label=label,
        unit=unit,
        spec={"title": title, "label": label, "unit": unit},
        facts=list(facts or []),
        describe=describe,
        _height_mm=lambda _w, _m, _s, _t: float(height_mm),
        stretch=True,
        _draw=_draw,
        measure_note=measure_note,
    )


# --------------------------------------------------------------------------- #
# Narrow cells, units and argument checks
# --------------------------------------------------------------------------- #

#: Narrow cell: below this many label ems (``m.width_em``: ~36 at 89 mm, ~20 at 57 mm) a
#: panel drops insets and secondary annotations and shortens labels (CONTRACTS C11.10).
NARROW_EM = 24.0

#: Nanometres per length unit, for scale bars and pixel sizes.
NM_PER_UNIT: dict[str, float] = {"nm": 1.0, "µm": 1e3, "μm": 1e3, "um": 1e3, "Å": 0.1, "A": 0.1, "pm": 1e-3, "mm": 1e6}


def nice_number(value: float) -> float:
    """The 1-2-5 number nearest ``value`` (a scale-bar length, a tick step)."""
    exp = math.floor(math.log10(value))
    return min((m * 10.0**e for e in (exp - 1, exp, exp + 1) for m in (1.0, 2.0, 5.0)), key=lambda v: abs(math.log(v / value)))


def split_unit(label: str) -> tuple[str, str]:
    """``"Density ρ (Mg m⁻³)"`` -> ``("Density ρ", "Mg m⁻³")``; no trailing unit -> ``(label, "")``."""
    mt = re.match(r"^(.*?)\s*\(([^()]*)\)\s*$", label.strip())
    return (mt.group(1).strip(), mt.group(2).strip()) if mt else (label.strip(), "")


def text_arg(value: Any, name: str, *, empty_ok: bool = False) -> str:
    """``value`` when it is text (non-empty unless ``empty_ok``); else ``ExplainError``."""
    if not isinstance(value, str) or (not empty_ok and not value.strip()):
        fail(f"{name} must be text, got {value!r}.", f"Pass {name}= as a non-empty string.")
    return value


def dropped_label_issue(label: str, what: str) -> dict[str, Any]:
    """Advisory for a caller's label that found no spot clear of the data at this size."""
    return {
        "rule": "matter_label_dropped",
        "severity": "warning",
        "blocks_ship": False,
        "message": f"The {what} {label!r} was not drawn: no place clear of the data fits it at this width.",
        "fix_hint": "Use a wider column, a taller panel (height_mm=), or fewer labels.",
    }


def _plain_mathtext(text: str) -> str:
    """``Ni$_{\\mathregular{3}}$MoN`` -> ``Ni3MoN``: a drawn label as plain text for a message."""
    out = re.sub(r"\\mathregular\{([^}]*)\}", r"\1", text)
    return re.sub(r"[$_^{}]", "", out)


def advise_dropped(m: MatterCtx, label: str, what: str) -> None:
    """Report a dropped label from a draw callback (:func:`dropped_label_issue` via ``m.advise``)."""
    issue = dropped_label_issue(label, what)
    m.advise(issue["message"], issue["fix_hint"], rule=issue["rule"])


# --------------------------------------------------------------------------- #
# Direct labels with leaders
# --------------------------------------------------------------------------- #

#: Direction name -> (unit dx, unit dy, ha, va) of a label placed off its point.
LABEL_DIRS: dict[str, tuple[float, float, str, str]] = {
    "below": (0.0, -1.0, "center", "top"),
    "above": (0.0, 1.0, "center", "bottom"),
    "right": (1.0, 0.0, "left", "center"),
    "left": (-1.0, 0.0, "right", "center"),
    "below_right": (0.75, -0.75, "left", "top"),
    "below_left": (-0.75, -0.75, "right", "top"),
    "above_right": (0.75, 0.75, "left", "bottom"),
    "above_left": (-0.75, 0.75, "right", "bottom"),
    "right_up": (0.94, 0.34, "left", "bottom"),
    "right_down": (0.94, -0.34, "left", "top"),
    "left_up": (-0.94, 0.34, "right", "bottom"),
    "left_down": (-0.94, -0.34, "right", "top"),
}
ALL_DIRS = ("above", "right", "left", "below", "above_right", "above_left", "below_right", "below_left")
WIDE_DIRS = (*ALL_DIRS, "right_up", "right_down", "left_up", "left_down")
#: Distances (in multiples of a label's gap) tried for a label that must move far.
FAR_TIERS = (1.0, 2.2, 3.6, 5.0, 7.0)


@dataclass
class Label:
    """A label for the data point ``(x, y)``; ``text`` is drawn as given (mathtext allowed).

    ``prefs`` are direction names of :data:`LABEL_DIRS` in order of preference; ``gap_mm``
    the distance from the point at the nearest tier; an ``optional`` label is skipped
    rather than drawn badly; ``leaders=False`` keeps it at the nearest tier.
    """

    x: float
    y: float
    text: str
    color: str
    weight: str = "normal"
    prefs: Sequence[str] = ALL_DIRS
    gap_mm: float = 1.0
    optional: bool = False
    leaders: bool = True


@dataclass
class Spot:
    """Where :meth:`LabelPlacer.place` put a :class:`Label` (offsets in mm)."""

    label: Label
    dx_mm: float
    dy_mm: float
    ha: str
    va: str
    leader: bool
    clear: bool
    box: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)  # text box, mm on the canvas
    anchor: tuple[float, float] = (0.0, 0.0)  # the labelled point, mm on the canvas


def _dense_path(p: np.ndarray, step_mm: float = 0.4) -> np.ndarray:
    """Points every ``step_mm`` along a polyline (mm), its first point included."""
    dense = [p[:1]]
    for a, b in itertools.pairwise(p):
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            continue
        n = max(1, int(np.hypot(*(b - a)) / step_mm))
        t = np.linspace(0.0, 1.0, n + 1)[1:, None]
        dense.append(a + t * (b - a))
    q = np.vstack(dense)
    return q[np.isfinite(q).all(axis=1)]


class LabelPlacer:
    """Place text clear of registered obstacles, measured in mm on the final plot box.

    Build it after limits (and aspect) are final and ``m.refit(ax)`` has run. Obstacles
    are points with a radius (markers), densified polylines (curves, tie-lines) and boxes
    (other text). Two strategies share them:

    * :meth:`place` (``Label`` in, ``Spot`` out, draw with :func:`draw_label`): tries
      ``label.prefs`` at growing distances and draws a leader once the label has moved
      off its point; a crowded label takes the clear spot whose leader crosses fewest marks.
    * :meth:`place_offsets`: the first caller-ordered offset (see :func:`ring_offsets`)
      whose box is clear by ``margin_mm``, with an optional clear leader.

    ``pt`` is the text size :meth:`size` measures at.
    """

    def __init__(self, ax: Axes, m: MatterCtx, pt: float | None = None, *, margin_mm: float = 0.5,
                 apply_aspect: bool = False) -> None:
        if apply_aspect:
            ax.apply_aspect()
        self.ax, self.m = ax, m
        self.pt = m.annot_pt if pt is None else pt
        self.margin = margin_mm
        self.k = 25.4 / float(ax.figure.dpi)
        bb = ax.get_window_extent()
        self.frame = (bb.x0 * self.k, bb.y0 * self.k, bb.x1 * self.k, bb.y1 * self.k)
        self.pts = np.empty((0, 3))  # x mm, y mm, radius mm
        self.boxes: list[tuple[float, float, float, float]] = []

    # -- coordinates and obstacles ------------------------------------------------------

    def mm(self, x: Any, y: Any) -> np.ndarray:
        """Data coordinates -> mm on the canvas, one row per point."""
        xy = np.column_stack([np.ravel(np.asarray(x, float)), np.ravel(np.asarray(y, float))])
        return self.ax.transData.transform(xy) * self.k

    def data(self, x_mm: float, y_mm: float) -> tuple[float, float]:
        """mm on the canvas -> data coordinates."""
        out = self.ax.transData.inverted().transform([[x_mm / self.k, y_mm / self.k]])[0]
        return float(out[0]), float(out[1])

    def add_points(self, x: Any, y: Any, r_mm: float) -> None:
        """Markers of radius ``r_mm`` at the data points."""
        xy = self.mm(x, y)
        ok = np.isfinite(xy).all(axis=1)
        self.pts = np.vstack([self.pts, np.column_stack([xy[ok], np.full(int(ok.sum()), r_mm)])])

    def add_line(self, x: Any, y: Any, r_mm: float, step_mm: float = 0.35) -> None:
        """A polyline, sampled every ``step_mm`` along each segment, of half-width ``r_mm``."""
        xy = self.mm(x, y)
        out = []
        for (x0, y0), (x1, y1) in itertools.pairwise(xy):
            if not (math.isfinite(x0) and math.isfinite(y0) and math.isfinite(x1) and math.isfinite(y1)):
                continue
            n = max(2, int(math.hypot(x1 - x0, y1 - y0) / step_mm) + 1)
            t = np.linspace(0.0, 1.0, n)
            out.append(np.column_stack([x0 + (x1 - x0) * t, y0 + (y1 - y0) * t]))
        if out:
            seg = np.vstack(out)
            self.pts = np.vstack([self.pts, np.column_stack([seg, np.full(len(seg), r_mm)])])

    def add_path(self, x: Any, y: Any, width_mm: float = 0.3) -> None:
        """A polyline of stroke ``width_mm``, sampled every 0.4 mm along its length."""
        q = _dense_path(self.mm(x, y))
        self.pts = np.vstack([self.pts, np.column_stack([q, np.full(len(q), width_mm / 2)])])

    def add_zero_line(self) -> None:
        """The y = 0 reference line, which text must not sit on (gridlines may)."""
        x0, x1 = self.ax.get_xlim()
        y0, y1 = sorted(self.ax.get_ylim())
        if y0 <= 0.0 <= y1:
            self.add_path([x0, x1], [0.0, 0.0], width_mm=0.3)

    def add_box_mm(self, box: tuple[float, float, float, float]) -> None:
        """Reserve a text box (x0, y0, x1, y1 in canvas mm)."""
        self.boxes.append(box)

    # -- strategy 1: preferred directions, leaders ---------------------------------------

    def size(self, text: str, weight: str = "normal") -> tuple[float, float]:
        """Width and height (mm) of ``text`` at ``self.pt``; newlines make lines."""
        lines = text.split("\n")
        w = max(self.m.text_mm(line, self.pt, weight) for line in lines)
        line_h = self.pt * PT_TO_MM * (1.35 if "$" in text else 1.2)
        return w + 0.3, line_h * len(lines)

    def _box(self, ax_: float, ay_: float, w: float, h: float, ha: str, va: str) -> tuple[float, float, float, float]:
        x0 = ax_ - (w if ha == "right" else w / 2 if ha == "center" else 0.0)
        y0 = ay_ - (h if va == "top" else h / 2 if va == "center" else 0.0)
        return x0, y0, x0 + w, y0 + h

    def _hits(self, box: tuple[float, float, float, float], skip: np.ndarray | None = None) -> int:
        x0, y0, x1, y1 = box
        p = self.pts
        if not len(p):
            return 0
        inside = (p[:, 0] >= x0 - p[:, 2]) & (p[:, 0] <= x1 + p[:, 2]) & (p[:, 1] >= y0 - p[:, 2]) & (p[:, 1] <= y1 + p[:, 2])
        if skip is not None:
            inside &= ~skip
        return int(inside.sum())

    def _overlaps(self, box: tuple[float, float, float, float], pad: float = 0.3) -> int:
        x0, y0, x1, y1 = box
        return sum(1 for b in self.boxes if x0 < b[2] + pad and b[0] - pad < x1 and y0 < b[3] + pad and b[1] - pad < y1)

    def _outside(self, box: tuple[float, float, float, float], margin: float = 0.4) -> bool:
        fx0, fy0, fx1, fy1 = self.frame
        return box[0] < fx0 + margin or box[2] > fx1 - margin or box[1] < fy0 + margin or box[3] > fy1 - margin

    def try_offset(self, lab: Label, dx_mm: float, dy_mm: float) -> Spot | None:
        """A caller-chosen label offset (mm), used when it is clear; None otherwise."""
        ha = "center" if abs(dx_mm) < 0.5 else ("left" if dx_mm > 0 else "right")
        va = "bottom" if dy_mm >= 0 else "top"
        (axm, aym), = self.mm([lab.x], [lab.y])
        w, h = self.size(lab.text, lab.weight)
        box = self._box(axm + dx_mm, aym + dy_mm, w, h, ha, va)
        if self._hits(box) or self._overlaps(box) or self._outside(box):
            return None
        return self._commit(Spot(lab, dx_mm, dy_mm, ha, va, math.hypot(dx_mm, dy_mm) > 2.5 * lab.gap_mm, True, box, (axm, aym)))

    def _commit(self, spot: Spot) -> Spot:
        """Reserve the spot's text box and, for a leader, its line."""
        self.boxes.append(spot.box)
        if spot.leader:
            ax_, ay_ = spot.anchor
            x0, y0, x1, y1 = spot.box
            ex, ey = min(max(ax_, x0), x1), min(max(ay_, y0), y1)
            t = np.linspace(0.0, 1.0, max(2, int(math.hypot(ex - ax_, ey - ay_) / 0.35) + 1))
            seg = np.column_stack([ax_ + (ex - ax_) * t, ay_ + (ey - ay_) * t, np.full(len(t), 0.3)])
            self.pts = np.vstack([self.pts, seg[2:]])
        return spot

    def place(self, lab: Label, *, tiers: Sequence[float] = (1.0, 2.2, 3.6)) -> Spot | None:
        """The first clear position in ``lab.prefs`` order, nearer tiers first.

        None for an ``optional`` label with no clear spot, and for any label whose least-bad
        spot would cover another label (reported as ``matter_label_dropped``); otherwise the
        least-bad spot (``spot.clear`` False), which a caller may report with
        :func:`dropped_label_issue` instead of drawing.
        """
        (axm, aym), = self.mm([lab.x], [lab.y])
        w, h = self.size(lab.text, lab.weight)
        near = None
        if len(self.pts):
            near = np.hypot(self.pts[:, 0] - axm, self.pts[:, 1] - aym) <= max(lab.gap_mm, 0.8)
        # Fully clear first; failing that, clear text whose leader crosses the fewest marks
        # (a crowded cluster); failing that, the least-bad spot unless the label is optional.
        best: tuple[float, Spot, tuple[float, float, float, float]] | None = None
        crossing: tuple[float, Spot, tuple[float, float, float, float]] | None = None
        near_tiers = list(tiers if lab.leaders else tiers[:1])
        # With nothing clear nearby, a leader may reach further: up to three label heights past
        # the last tier (type that is large against the marks, as on a slide, needs the room).
        far_tiers = [tiers[-1] + k * h / max(lab.gap_mm, 0.1) for k in (1.0, 2.0, 3.0)] if lab.leaders else []
        for tier_i, tier in enumerate(near_tiers + far_tiers):
            if tier_i == len(near_tiers) and crossing is not None:
                break  # the far tiers are tried only when nothing near was usable
            for name in lab.prefs:
                ux, uy, ha, va = LABEL_DIRS[name]
                d = lab.gap_mm * tier
                dx, dy = ux * d, uy * d
                box = self._box(axm + dx, aym + dy, w, h, ha, va)
                hits = self._hits(box)
                leader = tier_i > 0
                crossed = through_text = 0
                if leader:
                    t = np.linspace(0.0, 1.0, 24)
                    for sx, sy in np.column_stack([axm + dx * t, aym + dy * t])[2:-2]:
                        crossed += self._hits((sx, sy, sx, sy), skip=near)
                        through_text += self._overlaps((sx, sy, sx, sy), pad=0.2)
                overlaps, outside = self._overlaps(box), self._outside(box)
                spot = Spot(lab, dx, dy, ha, va, leader, False, box, (axm, aym))
                if hits == 0 and crossed == 0 and not through_text and not overlaps and not outside:
                    spot.clear = True
                    return self._commit(spot)
                if hits == 0 and not through_text and not overlaps and not outside:
                    cost = crossed + 2.0 * tier_i
                    if crossing is None or cost < crossing[0]:
                        crossing = (cost, spot, box)
                score = hits + crossed + 6 * (overlaps + through_text) + (50 if outside else 0) + 0.5 * tier_i
                if tier_i < len(near_tiers) and (best is None or score < best[0]):
                    best = (score, spot, box)
        if crossing is not None:
            crossing[1].clear = True
            return self._commit(crossing[1])
        if lab.optional or best is None:
            return None
        if self._overlaps(best[2]):
            # The least-bad spot would cover another label: leave this one out and say so.
            advise_dropped(self.m, _plain_mathtext(lab.text), "label")
            return None
        return self._commit(best[1])

    # -- strategy 2: caller-ordered offsets ----------------------------------------------

    def lines_size(self, lines: Sequence[str], pt: float, weight: str = "normal") -> tuple[float, float]:
        """Width and height (mm) of a block of ``lines`` at ``pt``."""
        w = max(self.m.text_mm(s, pt, weight) for s in lines)
        return w, len(lines) * pt * PT_TO_MM * 1.25

    @staticmethod
    def box_at(x: float, y: float, w: float, h: float, ha: str, va: str) -> tuple[float, float, float, float]:
        """The box of a ``w`` x ``h`` text anchored at ``(x, y)`` (mm) with ``ha``/``va``."""
        x0 = x - w / 2 if ha == "center" else (x - w if ha == "right" else x)
        y0 = y - h / 2 if va == "center" else (y - h if va == "top" else y)
        return (x0, y0, x0 + w, y0 + h)

    def is_clear(self, box: tuple[float, float, float, float]) -> bool:
        """True when ``box`` (mm) is inside the frame and ``margin_mm`` from every obstacle."""
        x0, y0, x1, y1 = box
        f = self.frame
        if x0 < f[0] + 0.3 or y0 < f[1] + 0.3 or x1 > f[2] - 0.3 or y1 > f[3] - 0.3:
            return False
        if len(self.pts):
            r = self.pts[:, 2] + self.margin
            hit = ((self.pts[:, 0] > x0 - r) & (self.pts[:, 0] < x1 + r)
                   & (self.pts[:, 1] > y0 - r) & (self.pts[:, 1] < y1 + r))  # fmt: skip
            if hit.any():
                return False
        g = self.margin
        return not any(a < x1 + g and x0 < c + g and b < y1 + g and y0 < d + g for a, b, c, d in self.boxes)

    def segment_clear(self, a: np.ndarray, b: np.ndarray, skip_mm: float) -> bool:
        """True when the leader a->b passes no obstacle point (beyond ``skip_mm`` of a)."""
        if not len(self.pts):
            return True
        d = b - a
        length = float(np.hypot(*d))
        if length < 1e-9:
            return True
        xy, rad = self.pts[:, :2], self.pts[:, 2]
        t = np.clip(((xy - a) @ d) / length**2, 0.0, 1.0)
        near = a + t[:, None] * d
        dist = np.hypot(*(xy - near).T)
        far = t * length > skip_mm
        return not (far & (dist < rad + 0.25)).any()

    def place_offsets(
        self,
        anchor: tuple[float, float],
        lines: Sequence[str],
        pt: float,
        offsets: Sequence[tuple[float, float, str, str]],
        *,
        weight: str = "normal",
        leader_from: tuple[float, float] | None = None,
    ) -> tuple[float, float, str, str, bool] | None:
        """First offset (dx mm, dy mm, ha, va) from ``anchor`` whose box is clear.

        Returns (x, y, ha, va, leader) in data units; ``leader`` is True when the box
        sits far enough from ``leader_from`` to need a line, which is then also clear.
        None when no offset is clear (report it with :func:`dropped_label_issue`).
        """
        w, h = self.lines_size(lines, pt, weight)
        a = self.mm(*anchor)[0]
        src = self.mm(*leader_from)[0] if leader_from is not None else None
        for dx, dy, ha, va in offsets:
            x, y = a[0] + dx, a[1] + dy
            box = self.box_at(x, y, w, h, ha, va)
            if not self.is_clear(box):
                continue
            leader = False
            if src is not None:
                cx = min(max(src[0], box[0]), box[2])
                cy = min(max(src[1], box[1]), box[3])
                end = np.array([cx, cy])
                if np.hypot(*(end - src)) > 1.6:
                    if not self.segment_clear(src, end, skip_mm=0.9):
                        continue
                    leader = True
            self.add_box_mm(box)
            xd, yd = self.data(x, y)
            return xd, yd, ha, va, leader
        return None


def ring_offsets(step_mm: float, rings: int = 3) -> list[tuple[float, float, str, str]]:
    """Offsets for :meth:`LabelPlacer.place_offsets`: above, beside, below, diagonals,
    then the same ``rings`` times farther out."""
    out: list[tuple[float, float, str, str]] = []
    for k in range(1, rings + 1):
        d = step_mm * k
        out += [(0.0, d, "center", "bottom"), (d, d * 0.6, "left", "bottom"), (-d, d * 0.6, "right", "bottom"),
                (d, 0.0, "left", "center"), (-d, 0.0, "right", "center"), (0.0, -d, "center", "top"),
                (d, -d * 0.6, "left", "top"), (-d, -d * 0.6, "right", "top")]  # fmt: skip
    return out


def draw_label(ax: Axes, m: MatterCtx, spot: Spot, pt: float, *, shrink_pt: float = 2.0, zorder: float = 8) -> None:
    """Draw a placed label: text offset from its point in points (so it keeps its distance
    if the plot box is refitted), and, when it moved away, a leader that stops short of both
    the marker and the text (a separate line, so text checks see the text alone)."""
    lab = spot.label
    fig = ax.figure
    ax.text(
        lab.x,
        lab.y,
        lab.text,
        transform=offset_copy(ax.transData, fig=fig, x=spot.dx_mm / PT_TO_MM, y=spot.dy_mm / PT_TO_MM, units="points"),
        ha=spot.ha,
        va=spot.va,
        fontsize=pt,
        fontweight=lab.weight,
        color=lab.color,
        zorder=zorder,
    )
    if not spot.leader:
        return
    ax_, ay_ = spot.anchor
    x0, y0, x1, y1 = spot.box
    ex, ey = min(max(ax_, x0), x1), min(max(ay_, y0), y1)
    dist = math.hypot(ex - ax_, ey - ay_)
    start, stop = shrink_pt * PT_TO_MM + 0.3, 0.6
    if dist <= start + stop + 0.3:
        return
    ux, uy = (ex - ax_) / dist, (ey - ay_) / dist
    k = float(fig.dpi) / 25.4
    pts = np.array([[ax_ + ux * start, ay_ + uy * start], [ex - ux * stop, ey - uy * stop]]) * k
    (lx0, ly0), (lx1, ly1) = ax.transData.inverted().transform(pts)
    ax.plot([lx0, lx1], [ly0, ly1], color=lab.color, lw=m.lw(0.6), solid_capstyle="butt", zorder=zorder - 1)


# --------------------------------------------------------------------------- #
# Peak tags (diffraction, spectroscopy, XAS, in-situ stacks)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class PeakTag:
    """A label above a peak; ``marker`` tags (impurities) stand vertically over a ▼."""

    pos: float
    text: str
    colour: str
    marker: bool = False


@dataclass(frozen=True)
class PlacedTag:
    """Where :func:`place_peak_tags` put a :class:`PeakTag` (data units)."""

    tag: PeakTag
    base: float  # data y of the marker (marker tags) or of the text bottom
    y0: float  # data y of the text bottom
    vertical: bool
    leader: tuple[float, float] | None = None  # data y span of a marker-to-text leader


#: Rounds of "place the tags, raise the y-limit to hold them" before giving up. Each round
#: closes most of the gap; large type (a slide), where the tags are a big share of the
#: plot, needs more than the three a journal column does.
TAG_FIT_ROUNDS = 12


def place_peak_tags(
    ax: Axes,
    m: MatterCtx,
    x: np.ndarray,
    curves: Sequence[np.ndarray],
    tags: Sequence[PeakTag],
    ylim: tuple[float, float],
    xlim: tuple[float, float],
) -> tuple[list[PlacedTag], float]:
    """Place peak labels clear of the curves and of each other.

    Reflection labels sit horizontally above their peaks when each fits beside its
    neighbours; if any would have to stack, all are drawn vertically (the diffraction
    convention for dense patterns). Impurity tags are vertical, over a marker on their
    own peak, with a leader when a neighbour pushes the text higher.
    Returns the placements and the highest y a label reaches (raise the y limit to it).
    """
    w_mm, h_mm = m.axes_mm(ax)
    x_per_mm = (xlim[1] - xlim[0]) / max(w_mm, 1e-6)
    y_per_mm = (ylim[1] - ylim[0]) / max(h_mm, 1e-6)
    line_mm = m.annot_pt * PT_TO_MM * 1.2
    marker_mm = m.ms(5.0) * PT_TO_MM
    # Clearances grow with type larger than the screen's (a slide); journal sizes keep 0.6 mm.
    u = max(1.0, m.scale)
    gap = 0.6 * u * y_per_mm

    def _ceiling(lo: float, hi: float) -> float:
        sel = (x >= lo) & (x <= hi)
        tops = [float(np.nanmax(c[sel])) for c in curves if sel.any() and np.isfinite(c[sel]).any()]
        return max(tops, default=0.0)

    def _place(all_vertical: bool) -> tuple[list[PlacedTag], list[tuple[float, float, float, float]], bool]:
        boxes: list[tuple[float, float, float, float]] = []
        placed: list[PlacedTag] = []
        lifted = False
        # Marker tags first: their marker and leader cannot move, so the rest avoid them.
        for tag in sorted(tags, key=lambda t: (not t.marker, t.pos)):
            vertical = all_vertical or tag.marker
            long_mm = m.text_mm(m.chem(tag.text), m.annot_pt, "bold")
            half_x = ((line_mm if vertical else long_mm) / 2 + 0.6 * u) * x_per_mm
            text_h = (long_mm if vertical else line_mm) * y_per_mm
            floor = _ceiling(tag.pos - half_x, tag.pos + half_x) + gap
            if tag.marker:
                bottom = _ceiling(tag.pos - (marker_mm / 2 + 0.2 * u) * x_per_mm,
                                  tag.pos + (marker_mm / 2 + 0.2 * u) * x_per_mm) + gap  # fmt: skip
                lead = (marker_mm + 0.3 * u) * y_per_mm
                y0 = max(bottom + lead, floor)
            else:
                bottom = y0 = floor
            moved = True
            while moved:
                moved = False
                for bx0, bx1, by0, by1 in boxes:
                    if bx0 < tag.pos + half_x and tag.pos - half_x < bx1 and by0 < y0 + text_h and y0 < by1:
                        y0, moved = by1 + 0.4 * gap, True
            if not tag.marker:
                lifted = lifted or (y0 - floor > 0.5 * line_mm * y_per_mm)
            boxes.append((tag.pos - half_x, tag.pos + half_x, min(bottom, y0), y0 + text_h))
            leader = None
            if tag.marker and y0 - (bottom + lead) > 0.5 * gap:
                leader = (bottom + marker_mm * y_per_mm, y0 - 0.4 * gap)
            placed.append(PlacedTag(tag, bottom, y0, vertical, leader))
        return placed, boxes, lifted

    placed, boxes, lifted = _place(False)
    h_reach = max((b[3] for b in boxes), default=0.0)
    if lifted:
        v_placed, v_boxes, _ = _place(True)
        v_reach = max((b[3] for b in v_boxes), default=0.0)
        if v_reach < h_reach:
            placed, boxes, h_reach = v_placed, v_boxes, v_reach
    return placed, h_reach
