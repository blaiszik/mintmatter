"""Slide targets: figures built for a 16:9 or 4:3 slide the way journal targets are built for a column.

A slide target is a :class:`mintfig.specs.JournalSpec` built here and registered as a journal
profile in :mod:`mintmatter.journals`, so ``mm.render(journal="slide_16x9", columns="half")``,
``mm.figure``, ``mm.edit``, the CLI and the MCP tools take it through ``journal`` / ``columns``.

Regions (the width presets) are computed from the slide, not typed per target: a side margin of
4% of the slide width on each side and a gutter of 3% between regions. ``full`` is the slide
width less both margins; ``two_thirds``, ``half`` and ``third`` divide ``full`` with gutters.
A figure on a slide usually sits beside or above text, so the default region is ``two_thirds``:
``double`` (the default ``columns``) is an alias of ``two_thirds`` and ``single`` of ``half``;
``full`` is used only when named. The tallest figure
(``max_height_mm``) is the slide height less a 20% title band and a 6% bottom margin;
``max_page_height_mm`` (a slide with no title) is the height less two 6% margins.

The room type scale and stroke weights below are house defaults chosen for reading from the back
of a room (minimum text about 1/40 of the slide height), not a published standard.

:func:`slide_findings` is the slide part of the ship gate that :func:`mintmatter.check_matter`
applies to a figure on a slide target: a figure taller than its limit is a blocking
``matter_slide_overflow`` (text is never shrunk to fit), a stroke under the minimum line width
blocks, and more than three panels is a ``matter_slide_many_panels`` warning.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from mintfig._explain.core import ExplainError
from mintfig.specs import JournalSpec

__all__ = [
    "SLIDE_ALIASES",
    "SLIDE_TARGETS",
    "SlideTarget",
    "pixel_size",
    "slide_findings",
    "slide_regions",
    "slide_target",
]

MM_PER_IN = 25.4

#: Region names in order, widest first; ``double`` / ``single`` are aliases (see module doc):
#: the default region is two_thirds, since a slide figure usually shares the slide with text.
REGIONS = ("full", "two_thirds", "half", "third")
REGION_ALIASES = {"double": "two_thirds", "single": "half"}

# Geometry fractions (house defaults, see the module docstring).
MARGIN_FRAC = 0.04  # side margin, each side, of the slide width
GUTTER_FRAC = 0.03  # gutter between regions, of the slide width
TITLE_BAND_FRAC = 0.20  # title band, of the slide height
BOTTOM_MARGIN_FRAC = 0.06  # bottom margin (and the top margin of a slide with no title)

#: Panels beyond which one slide is crowded (``matter_slide_many_panels``).
MAX_SLIDE_PANELS = 3


@dataclass(frozen=True)
class SlideTarget:
    """One slide format: its physical size and its 1x pixel width."""

    name: str
    display_name: str
    width_mm: float
    height_mm: float
    width_px: int  # the slide's pixel width at 1x (PowerPoint/Keynote export at 100%)

    @property
    def margin_mm(self) -> float:
        return MARGIN_FRAC * self.width_mm

    @property
    def gutter_mm(self) -> float:
        return GUTTER_FRAC * self.width_mm

    @property
    def px_per_mm(self) -> float:
        return self.width_px / self.width_mm

    @property
    def dpi_1x(self) -> float:
        """Pixels per inch at 1x (144 for both formats)."""
        return self.px_per_mm * MM_PER_IN

    @property
    def regions_mm(self) -> dict[str, float]:
        full = self.width_mm - 2.0 * self.margin_mm
        g = self.gutter_mm
        third = (full - 2.0 * g) / 3.0
        return {
            "full": round(full, 2),
            "two_thirds": round(2.0 * third + g, 2),
            "half": round((full - g) / 2.0, 2),
            "third": round(third, 2),
        }

    @property
    def max_height_mm(self) -> float:
        return round(self.height_mm * (1.0 - TITLE_BAND_FRAC - BOTTOM_MARGIN_FRAC), 2)

    @property
    def max_page_height_mm(self) -> float:
        return round(self.height_mm * (1.0 - 2.0 * BOTTOM_MARGIN_FRAC), 2)

    @property
    def title_band_mm(self) -> float:
        return round(self.height_mm * TITLE_BAND_FRAC, 2)

    @property
    def spec(self) -> JournalSpec:
        """The registered spec: ``max_height_mm`` leaves room for the slide's title band."""
        return _SPECS[self.name]

    @property
    def headline_spec(self) -> JournalSpec:
        """The spec an explain-mode figure is laid out on: its headline is the slide's title,
        so it may use the page height (``max_height_mm`` = ``max_page_height_mm``)."""
        return replace(_SPECS[self.name], max_height_mm=self.max_page_height_mm)

    def build_spec(self) -> JournalSpec:
        regions = self.regions_mm
        widths = {**regions, **{alias: regions[target] for alias, target in REGION_ALIASES.items()}}
        dpi_2x = round(2 * self.dpi_1x)
        # The room type scale and strokes: house defaults for a projected slide, not a standard.
        return JournalSpec(
            name=self.name,
            display_name=self.display_name,
            widths_mm=widths,
            max_height_mm=self.max_height_mm,
            max_page_height_mm=self.max_page_height_mm,
            font_family=("Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"),
            font_min_pt=14.0,  # about 1/40 of the slide height
            font_max_pt=28.0,
            body_pt=18.0,
            tick_pt=16.0,
            legend_pt=16.0,
            panel_label_pt=20.0,
            panel_label_case="lower",
            panel_label_weight="bold",
            panel_label_style="plain",
            axes_linewidth_pt=1.25,
            data_linewidth_pt=2.5,
            min_linewidth_pt=0.75,
            tick_length_pt=6.0,
            dpi_photo=dpi_2x,
            dpi_combo=dpi_2x,  # PNGs at 2x the slide's pixel density by default
            dpi_line=dpi_2x,
            default_palette="nature",
            spec_version="mintmatter-slides-1",
            last_verified="",  # house defaults: nothing to verify against
            source_url="",
        )


SLIDE_TARGETS: dict[str, SlideTarget] = {
    "slide_16x9": SlideTarget("slide_16x9", "Slide 16:9 (13.333 x 7.5 in)", 338.67, 190.5, 1920),
    "slide_4x3": SlideTarget("slide_4x3", "Slide 4:3 (10 x 7.5 in)", 254.0, 190.5, 1440),
}

#: Not ``slide``: ``width="slide"`` is mintfig's 240 mm screen preset.
SLIDE_ALIASES: dict[str, str] = {
    "16x9": "slide_16x9",
    "16:9": "slide_16x9",
    "widescreen": "slide_16x9",
    "4x3": "slide_4x3",
    "4:3": "slide_4x3",
    "standard": "slide_4x3",
}

_SPECS: dict[str, JournalSpec] = {name: t.build_spec() for name, t in SLIDE_TARGETS.items()}


def slide_target(target: Any) -> SlideTarget | None:
    """The :class:`SlideTarget` for a name, alias, slide spec, or a figure/Explanation/Manuscript
    built on one; ``None`` for anything else."""
    if isinstance(target, SlideTarget):
        return target
    if isinstance(target, JournalSpec):
        return SLIDE_TARGETS.get(target.name)
    if isinstance(target, str):
        key = target.strip().lower().replace("-", "_").replace(" ", "_")
        return SLIDE_TARGETS.get(SLIDE_ALIASES.get(key, key))
    spec = getattr(target, "spec", None)
    if isinstance(spec, JournalSpec):
        return slide_target(spec)
    fig = getattr(target, "fig", target)
    name = getattr(fig, "_mintfig_journal", None)
    return SLIDE_TARGETS.get(name) if isinstance(name, str) else None


def _require(target: Any) -> SlideTarget:
    t = slide_target(target)
    if t is None:
        raise ExplainError(
            f"{target!r} is not a slide target.",
            fix_hint=f"Use one of: {', '.join([*SLIDE_TARGETS, *SLIDE_ALIASES])}.",
            rule="unknown_journal",
        )
    return t


def slide_regions(target: Any = "slide_16x9") -> dict[str, Any]:
    """Each region's width (mm and 1x px), the height limits and the slide geometry.

    ``{"slide": {...}, "regions": {"full": {"width_mm", "width_px"}, ...},
    "max_height_mm", "max_height_px", "max_page_height_mm", "max_page_height_px",
    "aliases": {"double": "full", "single": "half"}}``. Pixel sizes are at 1x
    (a 1920 px wide 16:9 slide, 1440 px 4:3); saved PNGs are 2x by default.
    """
    t = _require(target)
    px = t.px_per_mm
    return {
        "slide": {
            "name": t.name,
            "width_mm": t.width_mm,
            "height_mm": t.height_mm,
            "width_px": t.width_px,
            "height_px": round(t.height_mm * px),
            "margin_mm": round(t.margin_mm, 2),
            "gutter_mm": round(t.gutter_mm, 2),
            "title_band_mm": t.title_band_mm,
            "dpi_1x": round(t.dpi_1x, 3),
        },
        "regions": {name: {"width_mm": w, "width_px": round(w * px)} for name, w in t.regions_mm.items()},
        "aliases": dict(REGION_ALIASES),
        "max_height_mm": t.max_height_mm,
        "max_height_px": round(t.max_height_mm * px),
        "max_page_height_mm": t.max_page_height_mm,
        "max_page_height_px": round(t.max_page_height_mm * px),
    }


def pixel_size(obj: Any) -> tuple[int, int]:
    """The 1x pixel size (width, height) of a figure on a slide target, for placing it on the
    slide: the figure's millimetre size at the slide's pixel density."""
    t = _require(obj)
    fig = getattr(obj, "fig", obj)
    w_in, h_in = fig.get_size_inches()
    return round(float(w_in) * t.dpi_1x), round(float(h_in) * t.dpi_1x)


def _region_name(t: SlideTarget, width_mm: float) -> str:
    for name, w in t.regions_mm.items():
        if abs(w - width_mm) < 0.2:
            return name
    return f"{width_mm:.0f} mm"


def _panel_count(fig_or_exp: Any, fig: Any) -> int:
    panels = getattr(fig_or_exp, "panels", None)
    if isinstance(panels, Mapping):
        return len(panels)
    return sum(1 for t in fig.texts if getattr(t, "_mintfig_panel_label", False))


#: How a stroke under the minimum reads on a slide target: it blocks there.
_THIN_STROKE_HINT = (
    "Strokes come from the panel's line widths (MatterCtx.lw) scaled to the slide; a stroke under "
    "{min:.2f} pt vanishes on a projector. Draw it at m.lw(...) of at least the minimum, or drop the element."
)


def slide_findings(fig_or_exp: Any, fig: Any, issues: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The slide gate for a figure on a slide target: ``(issues, added)``.

    ``issues`` comes back with mintfig's ``hairline_strokes`` made blocking (a stroke under the
    target's minimum vanishes on a projector) and its chat-worded ``too_tall`` and
    ``many_panels`` left out (judged here, once, and listed under ``duplicates``); ``added`` holds ``matter_slide_overflow`` (blocking: the
    figure is taller than its limit: ``max_page_height_mm`` for an explain figure, whose
    headline is the slide's title, else ``max_height_mm``; the height the content needs,
    never met by shrinking text) and ``matter_slide_many_panels`` (warning, more than three
    panels). A figure on any other target returns both unchanged / empty.
    """
    t = slide_target(fig_or_exp) or slide_target(fig)
    if t is None:
        return issues, []
    spec = t.spec
    out: list[dict[str, Any]] = []
    too_tall = chat_many = None
    for issue in issues:
        rule = issue.get("rule")
        if rule == "too_tall":
            too_tall = issue
            continue
        if rule == "many_panels":  # mintfig's, worded for a chat window
            chat_many = issue
            continue
        if rule == "hairline_strokes":
            issue = {**issue, "severity": "error", "blocks_ship": True,
                     "fix_hint": _THIN_STROKE_HINT.format(min=spec.min_linewidth_pt)}  # fmt: skip
        out.append(issue)
    added: list[dict[str, Any]] = []
    width_mm = float(fig.get_figwidth()) * MM_PER_IN
    height_mm = float(getattr(fig, "_mintmatter_natural_height_mm", 0.0) or fig.get_figheight() * MM_PER_IN)
    # An explain figure (laid out on headline_spec) is its own title: the page height less margins.
    # Anything else sits under the slide's title band.
    laid_out = getattr(fig_or_exp, "spec", None)
    limit = laid_out.max_height_mm if isinstance(laid_out, JournalSpec) and laid_out.name == t.name else spec.max_height_mm
    room = ("with its headline as the slide title, the slide holds" if limit >= t.max_page_height_mm - 0.01
            else "under the title band the slide holds")  # fmt: skip
    region = _region_name(t, width_mm)
    n = _panel_count(fig_or_exp, fig)
    if height_mm > limit + 0.5:
        px = t.px_per_mm
        finding: dict[str, Any] = {
            "rule": "matter_slide_overflow",
            "severity": "error",
            "blocks_ship": True,
            "message": (
                f"The figure needs {height_mm:.0f} mm ({height_mm * px:.0f} px at 1x) of height; {room} "
                f"{limit:.0f} mm ({limit * px:.0f} px) on {t.name}. Region {region}, {width_mm:.0f} mm wide, "
                f"{n} panel(s). Text is not shrunk to fit."
            ),
            "fix_hint": (
                "Use fewer panels (drop= or split them across slides, each with its own takeaway), a wider "
                "region (columns='full', where panels sit side by side), or mode='manuscript' (the takeaway "
                "becomes the slide title and leaves the image)."
            ),
            "where": {"part": "axes"},
            "details": {"height_mm": round(height_mm, 1), "max_height_mm": limit, "region": region},
        }
        if too_tall is not None:
            finding["duplicates"] = [{"rule": "too_tall", "message": too_tall.get("message", "")}]
        added.append(finding)
    if n > MAX_SLIDE_PANELS:
        added.append({
            "rule": "matter_slide_many_panels",
            "severity": "warning",
            "blocks_ship": False,
            "message": f"{n} panels on one slide; past {MAX_SLIDE_PANELS} a room cannot read them while you talk.",
            "fix_hint": "Keep the panels this slide's point needs and move the rest to the next slide.",
            **({"duplicates": [{"rule": "many_panels", "message": chat_many.get("message", "")}]} if chat_many else {}),
        })
    return out, added
