"""Elemental mapping (EDS / EELS / EDX): ``matter.eds_map`` and ``matter.line_profile``.

- ``eds_map``: maps of one field of view, as a row of single-element panels plus their
  overlay, or the overlay alone. Each element has one hue with intensity as lightness on
  black; hues are chosen so the additive overlay stays readable with colour-vision
  deficiency (no red/green pairing). Field of view, pixel size, per-element mean and area
  above a stated threshold, and the pixel correlation of each pair are computed.
- ``line_profile``: intensity or composition against distance for one or more elements,
  given as profiles or extracted from 2-D maps along a line with a stated integration
  width; interfaces are fitted with an error function (plateaus, 10–90% width, position).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import rgb_to_hsv, to_rgb
from matplotlib.patches import Rectangle
from mintfig._explain.core import PT_TO_MM

from ._core import (
    QUANTITY_LABELS,
    Fact,
    MatterCtx,
    as_1d,
    as_2d,
    as_float,
    fail,
    matter_kind,
    matter_panel,
    one_of,
    same_length,
)
from ._style import (
    NM_PER_UNIT,
    Label,
    LabelPlacer,
    clean_axes,
    draw_label,
    nice_number,
    split_unit,
    text_arg,
)
from ._text import chem

# Shared helpers (mintmatter._style) under the names this module was written with.
_Label = Label
_NM_PER_UNIT = NM_PER_UNIT
_Placer = LabelPlacer
_draw_spot = draw_label
_nice = nice_number
_split_unit = split_unit
_text_arg = text_arg

__all__ = ["eds_map", "line_profile"]

QUANTITY_LABELS.update(
    {
        "field_of_view": "Field of view",
        "pixel_size": "Pixel size",
        "mean_intensity": "Mean intensity",
        "area_fraction": "Area fraction",
        "correlation": "Pixel correlation",
        "profile_length": "Profile length",
        "integration_width": "Integration width",
        "plateau_left": "Plateau level, left",
        "plateau_right": "Plateau level, right",
        "interface_width": "Interface width (10–90%)",
        "interface_position": "Interface position",
    }
)

#: Bright hues for maps on black, named for the key. Sets by element count keep the
#: additive overlay readable with colour-vision deficiency: magenta/green for two
#: (never red/green), magenta/cyan/yellow for three (they also differ in lightness).
_HUES = {
    "magenta": "#FF40F2",
    "green": "#40F24D",
    "cyan": "#00D9FF",
    "yellow": "#FFD900",
    "orange": "#FF8C1A",
    "blue": "#5980FF",
}
_SETS = {1: ("cyan",), 2: ("magenta", "green"), 3: ("magenta", "cyan", "yellow")}
_SIX = ("magenta", "cyan", "yellow", "green", "orange", "blue")
_MAX_ELEMENTS = 6
_MAX_OVERLAY = 3
_PCTL = 99.5  # each map is scaled to this percentile
_TILE_MIN_MM = 16.0  # below this tile width the row layout falls back to the overlay alone
_TILE_MIN_EM = 8.0  # ... or below this many annotation ems (large type on a single column)
_TILE_GAP_MM = 1.2
#: Dark backing behind labels drawn over a map, so the hue key stays legible on bright pixels.
_BACKING = {"boxstyle": "square,pad=0.15", "facecolor": "#000000", "edgecolor": "none", "alpha": 0.6}
_ERF_K = 2.0 * 1.2815515655446004  # 10–90% width of an error-function step, in σ


def _fmt(v: float, digits: int = 3) -> str:
    return f"{v:.{digits}g}".replace("-", "\N{MINUS SIGN}")


def _is_redgreen(a: str, b: str) -> bool:
    """True for a saturated red-and-green pair (the pairing colour-deficient readers merge)."""
    def kind(c: str) -> str | None:
        h, s, v = rgb_to_hsv(np.array(to_rgb(c)))
        deg = 360.0 * float(h)
        if s < 0.45 or v < 0.3:
            return None
        if deg <= 22.0 or deg >= 338.0:
            return "red"
        if 80.0 <= deg <= 160.0:
            return "green"
        return None

    return {kind(a), kind(b)} == {"red", "green"}


def _maps(value: Any, name: str = "maps") -> dict[str, np.ndarray]:
    if not isinstance(value, Mapping) or not value:
        fail(f"{name} must map element names to 2-D arrays of the same field of view.",
             f"Pass {name}={{'Ni': ni_counts, 'Co': co_counts}}.")  # fmt: skip
    out: dict[str, np.ndarray] = {}
    shape = None
    for el, arr in value.items():
        if not isinstance(el, str) or not el.strip():
            fail(f"{name} key {el!r} is not an element or line name.", "Use names such as 'Ni' or 'O Kα' as keys.")
        a = as_2d(arr, f"{name}[{el!r}]", min_shape=(8, 8))
        if shape is not None and a.shape != shape:
            fail(f"{name}[{el!r}] has shape {a.shape}, the first map {shape}.",
                 "Pass maps of one field of view, all with the same pixel grid.", rule="matter_length_mismatch")  # fmt: skip
        shape = a.shape
        out[el] = a
    if len(out) > _MAX_ELEMENTS:
        fail(f"{len(out)} element maps are too many for one figure.", f"Show at most {_MAX_ELEMENTS}; split the rest into a second figure.")
    return out


def _calibration(nm_per_px: Any) -> float:
    if nm_per_px is None:
        fail("the maps have no pixel calibration, so no scale bar can be drawn.",
             "Pass nm_per_px= (the pixel size in nm, from the instrument).", rule="matter_uncalibrated")  # fmt: skip
    return as_float(nm_per_px, "nm_per_px", positive=True)


def _scaled(a: np.ndarray) -> tuple[np.ndarray, float]:
    top = float(np.percentile(a, _PCTL))
    if top <= 0:
        top = float(np.max(a))
    if top <= 0:
        return np.zeros_like(a), 0.0
    return np.clip(a / top, 0.0, 1.0), top


# --------------------------------------------------------------------------- #
# Elemental maps
# --------------------------------------------------------------------------- #


def _example_eds_map() -> dict[str, Any]:
    """Synthetic STEM-EDS of Ni-core/Co-shell particles on a carbon film: 96 × 96 px at
    2 nm per px; Ni discs of radius 9 px inside Co shells to 13 px, O over every particle;
    Poisson counts (60 in a core, 40 in a shell, 1 on the film)."""
    rng = np.random.default_rng(31)
    n = 96
    yy, xx = np.mgrid[0:n, 0:n]
    centres = [(25, 24), (20, 72), (46, 46), (74, 74), (46, 82)]  # lower left kept clear for the scale bar
    ni = np.ones((n, n))
    co = np.ones((n, n))
    o = np.ones((n, n))
    for cy, cx in centres:
        r = np.hypot(yy - cy, xx - cx)
        ni += 59.0 * (r <= _SYN_CORE_PX)
        co += 39.0 * ((r > _SYN_CORE_PX) & (r <= _SYN_SHELL_PX))
        o += 14.0 * (r <= _SYN_SHELL_PX)
    return {
        "maps": {el: rng.poisson(lam).astype(int).tolist() for el, lam in (("Ni", ni), ("Co", co), ("O", o))},
        "nm_per_px": 2.0,
        "scalebar_nm": 50.0,
        "title": "Ni cores sit inside Co shells",
    }


#: The synthetic example: five particles, Ni core and Co shell radii in px.
_SYN_CORE_PX, _SYN_SHELL_PX, _SYN_PARTICLES = 9.0, 13.0, 5


@matter_kind("eds_map", positional=("maps",), example=_example_eds_map)
def eds_map(
    maps: Mapping[str, Any],
    *,
    nm_per_px: float | None = None,
    layout: str = "row",
    colors: Mapping[str, str] | None = None,
    overlay: Sequence[str] | None = None,
    threshold: float = 0.5,
    scalebar_nm: float | None = None,
    scalebar_unit: str = "nm",
    unit: str = "counts",
    title: str | None = None,
    height_mm: float = 60.0,
    line: tuple[tuple[float, float], tuple[float, float]] | None = None,
) -> Any:
    """Elemental maps of one field of view, each in one hue with intensity as lightness.

    ``maps`` maps an element (or line, ``"O Kα"``) to a 2-D count map; ``nm_per_px`` is
    required. ``layout="row"`` shows each element beside the overlay, ``"overlay"`` the
    overlay alone; a row whose tiles would be narrower than 16 mm (or eight ems of the
    annotation type) falls back to the overlay.
    Each map is scaled to its 99.5th percentile; the overlay screen-blends the ``overlay``
    elements (default all, at most three) on black. Hues default to magenta/green (two),
    magenta/cyan/yellow (three); ``colors=`` may override them but not with a red/green
    pair. Facts: field of view and pixel size; per element the mean (in ``unit``) and the
    share of pixels at or above ``threshold`` of its 99.5th percentile; and the Pearson
    correlation of the pixel values of every pair.
    """
    mp = _maps(maps)
    px = _calibration(nm_per_px)
    lay = one_of(layout, "layout", ("row", "overlay"))
    thr = as_float(threshold, "threshold", positive=True, maximum=1.0)
    unit = _text_arg(unit, "unit")
    s_unit = _text_arg(scalebar_unit, "scalebar_unit")
    if s_unit not in _NM_PER_UNIT:
        fail(f"scalebar_unit={s_unit!r} is not a length unit.", f"Use one of: {', '.join(_NM_PER_UNIT)}.")
    if title is not None:
        _text_arg(title, "title")
    height = as_float(height_mm, "height_mm", positive=True)
    els = list(mp)
    if overlay is None:
        if len(els) > _MAX_OVERLAY:
            fail(f"{len(els)} elements cannot share one readable overlay.",
                 f"Pass overlay=[...] naming at most {_MAX_OVERLAY} of {', '.join(els)}.")  # fmt: skip
        ov = els
    else:
        if isinstance(overlay, (str, bytes)) or not isinstance(overlay, Sequence) or not overlay:
            fail("overlay must list element names.", f"Pass overlay=['{els[0]}', ...] from {', '.join(els)}.")
        ov = [str(e) for e in overlay]
        missing = [e for e in ov if e not in mp]
        if missing:
            fail(f"overlay names {', '.join(missing)}, which have no map.", f"Use names from: {', '.join(els)}.")
        if len(ov) > _MAX_OVERLAY or len(set(ov)) != len(ov):
            fail(f"overlay must name up to {_MAX_OVERLAY} distinct elements.", f"Pick up to three of {', '.join(els)}.")
    names = list(_SETS.get(len(els), _SIX[: len(els)]))
    cols = {el: _HUES[nm] for el, nm in zip(els, names, strict=True)}
    col_names = dict(zip(els, names, strict=True))
    if colors is not None:
        if not isinstance(colors, Mapping):
            fail("colors must map element names to colours.", "Pass colors={'Ni': '#FF40F2', 'Co': '#40F24D'}.")
        for el, c in colors.items():
            if el not in mp:
                fail(f"colors names {el!r}, which has no map.", f"Use names from: {', '.join(els)}.")
            try:
                to_rgb(c)
            except (TypeError, ValueError):
                fail(f"colors[{el!r}] = {c!r} is not a colour.", "Pass a hex colour such as '#00D9FF'.")
            cols[el] = str(c)
            col_names[el] = str(c)
        for a, b in itertools.combinations(ov, 2):
            if _is_redgreen(cols[a], cols[b]):
                fail(f"{a} and {b} are coloured red and green, which colour-deficient readers cannot tell apart.",
                     "Use magenta and green, or magenta, cyan and yellow (the defaults).", rule="matter_cvd_colours")  # fmt: skip

    h_px, w_px = next(iter(mp.values())).shape
    fov_w, fov_h = w_px * px, h_px * px
    bar_nm = as_float(scalebar_nm, "scalebar_nm", positive=True) if scalebar_nm is not None else _nice(0.25 * fov_w)
    bar_px = bar_nm / px
    if not (0.05 * w_px <= bar_px <= 0.7 * w_px):
        fail(f"a {bar_nm:g} nm scale bar is {100 * bar_px / w_px:.0f}% of the {fov_w:.3g} nm field.",
             f"Use scalebar_nm={_nice(0.25 * fov_w):g}, or scalebar_nm=None.")  # fmt: skip
    bar_text = f"{bar_nm / _NM_PER_UNIT[s_unit]:g} {s_unit}"

    scaled: dict[str, np.ndarray] = {}
    tops: dict[str, float] = {}
    for el, a in mp.items():
        scaled[el], tops[el] = _scaled(a)

    # ---- facts --------------------------------------------------------------------------
    unit_plain = chem(unit, "plain")
    fact_list: list[Fact] = [
        Fact("field_of_view", f"{fov_w:.4g} × {fov_h:.4g} nm",
             text=f"Field of view: {fov_w:.4g} × {fov_h:.4g} nm ({w_px} × {h_px} px)"),
        Fact("pixel_size", px, "nm", method="calibration supplied with the maps"),
    ]  # fmt: skip
    means: dict[str, float] = {}
    fracs: dict[str, float] = {}
    for el, a in mp.items():
        means[el] = float(np.mean(a))
        fracs[el] = float(np.mean(a >= thr * tops[el])) if tops[el] > 0 else 0.0
        fact_list.append(Fact("mean_intensity", float(_fmt(means[el], 4).replace("\N{MINUS SIGN}", "-")), unit_plain, item=el,
                              method="mean over the field"))  # fmt: skip
        fact_list.append(Fact("area_fraction", round(100 * fracs[el], 2), "%", item=el,
                              method=f"pixels at or above {_fmt(thr * tops[el])} {unit_plain}, {thr:.0%} of the {el} 99.5th percentile"))  # fmt: skip
    corr: dict[tuple[str, str], float] = {}
    for a, b in itertools.combinations(els, 2):
        xa, xb = mp[a].ravel(), mp[b].ravel()
        r = float(np.corrcoef(xa, xb)[0, 1]) if np.std(xa) > 0 and np.std(xb) > 0 else float("nan")
        corr[(a, b)] = r
        fact_list.append(Fact("correlation", round(r, 3) if math.isfinite(r) else "undefined", item=f"{a} and {b}",
                              method="Pearson r of the pixel values over the field"))  # fmt: skip

    def _overlay_rgb() -> np.ndarray:
        out = np.ones((h_px, w_px, 3))
        for el in ov:
            out *= 1.0 - scaled[el][..., None] * np.asarray(to_rgb(cols[el]))[None, None, :]
        return 1.0 - out

    def _tiles(width_mm: float, annot_pt: float) -> list[str | None]:
        """Element names for the tiles left to right (None: the overlay)."""
        if lay == "overlay":
            return [None]
        n = len(els) + 1
        tile = (width_mm - (n - 1) * _TILE_GAP_MM) / n
        return [*els, None] if tile >= max(_TILE_MIN_MM, _TILE_MIN_EM * annot_pt * PT_TO_MM) else [None]

    path: tuple[tuple[float, float], tuple[float, float]] | None = None
    if line is not None:
        if isinstance(line, (str, bytes)) or not isinstance(line, Sequence) or len(line) != 2:
            fail("line must be (start, end) in pixels, ((x0, y0), (x1, y1)).", "Pass line=((10, 10), (70, 10)).")
        if any(isinstance(pt, (str, bytes)) or not isinstance(pt, Sequence) or len(pt) != 2 for pt in line):
            fail("each end of line must be (x, y) in pixels.", "Pass line=((10, 10), (70, 10)).")
        ends = [(as_float(pt[0], "line x"), as_float(pt[1], "line y")) for pt in line]
        for x_, y_ in ends:
            if not (0 <= x_ <= w_px and 0 <= y_ <= h_px):
                fail(f"line end ({x_:g}, {y_:g}) lies outside the {w_px} × {h_px} px map.", "Pass ends inside the map.")
        path = (ends[0], ends[1])  # type: ignore[assignment]

    # ---- drawing (one axes; tiles side by side in pixel units) ------------------------
    def _draw(ax: Axes, m: MatterCtx) -> None:
        tiles = _tiles(m.width_mm, m.annot_pt)
        n = len(tiles)
        ax.set_facecolor(m.theme.background)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")
        w_cell = m.width_mm
        tile_mm = (w_cell - (n - 1) * _TILE_GAP_MM * m.scale) / n if n > 1 else w_cell
        gap_px = _TILE_GAP_MM * m.scale * w_px / max(tile_mm, 1e-6) if n > 1 else 0.0
        total_w = n * w_px + (n - 1) * gap_px
        ax.set_xlim(0.0, total_w)
        ax.set_ylim(h_px, 0.0)
        ax.apply_aspect()
        w_mm, _h_mm = m.axes_mm(ax)
        px_per_mm = total_w / max(w_mm, 1e-6)
        line_mm = m.annot_pt * PT_TO_MM * 1.25
        for k, el in enumerate(tiles):
            x0 = k * (w_px + gap_px)
            rgb = _overlay_rgb() if el is None else scaled[el][..., None] * np.asarray(to_rgb(cols[el]))[None, None, :]
            ax.imshow(rgb, extent=(x0, x0 + w_px, h_px, 0.0), interpolation="nearest", zorder=2)
            ax.add_patch(Rectangle((x0, 0.0), w_px, h_px, facecolor="none", edgecolor=m.theme.axis,
                                   linewidth=max(m.theme.axis_lw, m.min_lw), zorder=3))  # fmt: skip
            if path is not None:  # the line profile's path, white over a dark casing, start marked
                (lx0, ly0), (lx1, ly1) = path
                for colour, lw_ in (("#000000", m.lw(2.2)), ("#FFFFFF", m.lw(1.0))):
                    ax.plot([x0 + lx0, x0 + lx1], [ly0, ly1], color=colour, lw=lw_, solid_capstyle="round", zorder=4)
                ax.plot([x0 + lx0], [ly0], "o", ms=m.ms(3.6), mfc="#FFFFFF", mec="#000000", mew=m.lw(0.7), zorder=4)
            pad = 0.9 * px_per_mm
            labels = [(e, cols[e]) for e in ov] if el is None else [(el, cols[el])]
            if el is None and len(tiles) > 1:
                labels = [("Overlay", "#FFFFFF")]
            if el is None and len(tiles) == 1:
                # The key: each overlay element in its hue, in one row, upper left.
                xt = x0 + pad
                for e, c in labels:
                    t = ax.text(xt, pad, m.chem(e), ha="left", va="top", fontsize=m.annot_pt, fontweight="bold", color=c,
                                bbox=_BACKING, zorder=6)  # fmt: skip
                    t._mintfig_heatmap_text = True  # type: ignore[attr-defined]
                    xt += (m.text_mm(m.chem(e), m.annot_pt, "bold") + 1.8) * px_per_mm
            else:
                for e, c in labels:
                    t = ax.text(x0 + pad, pad, m.chem(e), ha="left", va="top", fontsize=m.annot_pt, fontweight="bold", color=c,
                                bbox=_BACKING, zorder=6)  # fmt: skip
                    t._mintfig_heatmap_text = True  # type: ignore[attr-defined]
        # Scale bar on the overlay (last tile), lower left, on a dark backing.
        x_t = (n - 1) * (w_px + gap_px)
        bar_lw = m.lw(2.2)
        pad = 1.2 * px_per_mm
        txt_w = m.text_mm(bar_text, m.annot_pt, "bold") * px_per_mm
        back_w = max(bar_px, txt_w) + 1.6 * px_per_mm
        back_h = (line_mm + 0.5 + bar_lw * PT_TO_MM + 1.4) * px_per_mm
        yb = h_px - pad
        ax.add_patch(Rectangle((x_t + pad, yb - back_h), back_w, back_h, facecolor="#000000", edgecolor="none", alpha=0.6, zorder=5))
        cx = x_t + pad + back_w / 2
        y_bar = yb - 0.7 * px_per_mm - bar_lw * PT_TO_MM * px_per_mm / 2
        ax.plot([cx - bar_px / 2, cx + bar_px / 2], [y_bar, y_bar], color="#FFFFFF", lw=bar_lw, solid_capstyle="butt", zorder=6)
        t = ax.text(cx, y_bar - (bar_lw * PT_TO_MM / 2 + 0.4) * px_per_mm, bar_text, ha="center", va="bottom",
                    fontsize=m.annot_pt, fontweight="bold", color="#FFFFFF", zorder=7)  # fmt: skip
        t._mintfig_scalebar = True  # type: ignore[attr-defined]
        ax._mintfig_has_scalebar = True  # type: ignore[attr-defined]

    key = ", ".join(f"{chem(el, 'unicode')} ({col_names[el]})" for el in els)
    note = (f"{key}; intensity as lightness, each map scaled to its 99.5th percentile; overlay: "
            f"{', '.join(chem(e, 'unicode') for e in ov)} screen-blended on black; scale bar {bar_text}")  # fmt: skip
    if path is not None:
        note += "; white line: line-profile path (dot at its start)"
    data = {
        "maps": mp,
        "elements": els,
        "overlay": ov,
        "colors": cols,
        "nm_per_px": px,
        "fov_nm": (fov_w, fov_h),
        "scalebar_nm": bar_nm,
        "scalebar_px": bar_px,
        "has_scalebar": True,
        "layout": lay,
        "threshold": thr,
        "scale_to": tops,
        "mean": means,
        "area_fraction": fracs,
        "correlation": corr,
        "line": path,
    }

    def _height(w: float, sizes: Any) -> float:
        """Plot height (screen mm) for a cell ``w`` screen mm wide: the tile row's height."""
        s = float(sizes.scale)
        tiles = _tiles(w * s, float(sizes.small))
        n = len(tiles)
        if n == 1:
            return min(height, w * h_px / w_px)
        tile = (w - (n - 1) * _TILE_GAP_MM) / n
        return tile * h_px / w_px

    def _min_height(w: float, sizes: Any) -> float:
        """A lone map may shrink (it keeps its aspect and centres); a row of tiles may not."""
        h = _height(w, sizes)
        return 0.6 * h if len(_tiles(w * float(sizes.scale), float(sizes.small))) == 1 else h

    return matter_panel(
        "eds_map",
        _draw,
        title=title or "Elemental maps",
        height_mm=_height,
        min_height_mm=_min_height,
        describe=f"Elemental maps of {', '.join(chem(e, 'plain') for e in els)}, {w_px} × {h_px} px at {px:.4g} nm per px",
        facts=fact_list,
        measure_note=note,
        data=data,
        stretch=False,
    )


# --------------------------------------------------------------------------- #
# Line profiles
# --------------------------------------------------------------------------- #


def _erf(x: np.ndarray) -> np.ndarray:
    """Error function (Abramowitz and Stegun 7.1.26, |error| < 1.5e-7)."""
    s = np.sign(x)
    a = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * a)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    return s * (1.0 - poly * np.exp(-a * a))


def _fit_step(x: np.ndarray, y: np.ndarray, x0_guess: float | None) -> dict[str, float]:
    """Least-squares y = a + (b − a)·½[1 + erf((x − x0)/(√2 σ))]: grid search over (x0, σ),
    linear in (a, b), then a finer grid around the best."""
    span = float(x[-1] - x[0])
    step = float(np.median(np.diff(x)))
    lo_s, hi_s = max(0.3 * step, 1e-6), max(0.5 * span, 2 * step)

    def search(x0s: np.ndarray, sigs: np.ndarray) -> tuple[float, float, float, float, float]:
        X0, S = np.meshgrid(x0s, sigs, indexing="ij")
        basis = 0.5 * (1.0 + _erf((x[None, None, :] - X0[..., None]) / (math.sqrt(2.0) * S[..., None])))
        n = x.size
        sb, sbb = basis.sum(-1), (basis**2).sum(-1)
        sy, sby = y.sum(), (basis * y).sum(-1)
        det = n * sbb - sb**2
        det = np.where(np.abs(det) < 1e-12, np.nan, det)
        c = (n * sby - sb * sy) / det
        a = (sy - c * sb) / n
        sse = ((a[..., None] + c[..., None] * basis - y) ** 2).sum(-1)
        sse = np.where(np.isfinite(sse), sse, np.inf)
        i, j = np.unravel_index(int(np.argmin(sse)), sse.shape)
        return float(X0[i, j]), float(S[i, j]), float(a[i, j]), float(a[i, j] + c[i, j]), float(sse[i, j])

    centre = x0_guess if x0_guess is not None else 0.5 * (x[0] + x[-1])
    x0s = np.linspace(x[0] + 0.05 * span, x[-1] - 0.05 * span, 61)
    if x0_guess is not None:
        x0s = np.linspace(max(x[0], centre - 0.35 * span), min(x[-1], centre + 0.35 * span), 61)
    sigs = np.geomspace(lo_s, hi_s, 40)
    x0, sg, a, b, _ = search(x0s, sigs)
    dx = (x0s[1] - x0s[0]) * 2
    x0, sg, a, b, sse = search(np.linspace(x0 - dx, x0 + dx, 41), np.geomspace(max(lo_s, sg / 1.6), min(hi_s, sg * 1.6), 41))
    resid = math.sqrt(sse / max(x.size - 4, 1))
    return {"x0": x0, "sigma": sg, "left": a, "right": b, "noise": resid}


def _bilinear(img: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    h, w = img.shape
    xc = np.clip(xs, 0.0, w - 1.0)
    yc = np.clip(ys, 0.0, h - 1.0)
    x0 = np.floor(xc).astype(int)
    y0 = np.floor(yc).astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    fx, fy = xc - x0, yc - y0
    return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x1] * fx * (1 - fy)
            + img[y1, x0] * (1 - fx) * fy + img[y1, x1] * fx * fy)  # fmt: skip


def _extract(maps: dict[str, np.ndarray], start: tuple[float, float], end: tuple[float, float],
             width_px: float) -> tuple[np.ndarray, dict[str, np.ndarray]]:  # fmt: skip
    """Profiles along start→end (pixel x, y), one sample per pixel of length, each the mean
    of bilinear samples across ``width_px`` at 1 px spacing."""
    (xa, ya), (xb, yb) = start, end
    length = math.hypot(xb - xa, yb - ya)
    n = math.floor(length) + 1
    t = np.linspace(0.0, 1.0, n)
    ux, uy = (xb - xa) / length, (yb - ya) / length
    nx, ny = -uy, ux
    k = max(1, round(width_px))
    offs = np.linspace(-(k - 1) / 2.0, (k - 1) / 2.0, k)
    px_ = xa + (xb - xa) * t
    py_ = ya + (yb - ya) * t
    out = {}
    for el, img in maps.items():
        samples = [_bilinear(img, px_ + o * nx, py_ + o * ny) for o in offs]
        out[el] = np.mean(samples, axis=0)
    return t * length, out


#: The synthetic example: interface at 24.0 nm with a 10–90% width of 3.0 nm.
_SYN_X0_NM, _SYN_W1090_NM = 24.0, 3.0


def _example_line_profile() -> dict[str, Any]:
    """Synthetic EDS profile across a LaAlO3/SrTiO3 interface: error-function steps at
    24.0 nm with a 10–90% width of 3.0 nm (σ = 1.17 nm); La 19.5 → 0.5 at.%, Sr 0.5 → 19.5
    at.%; Gaussian noise σ = 0.6 at.%."""
    d = np.round(np.arange(0.0, 48.0 + 1e-9, 0.25), 2)
    sig = _SYN_W1090_NM / _ERF_K
    s = 0.5 * (1.0 + _erf((d - _SYN_X0_NM) / (math.sqrt(2.0) * sig)))
    rng = np.random.default_rng(41)
    la = 19.5 - 19.0 * s + rng.normal(0.0, 0.6, d.size)
    sr = 0.5 + 19.0 * s + rng.normal(0.0, 0.6, d.size)
    return {
        "distance": d.tolist(),
        "profiles": {"La": np.round(la, 3).tolist(), "Sr": np.round(sr, 3).tolist()},
        "ylabel": "Composition (at.%)",
        "title": "La and Sr intermix over 3 nm at the interface",
    }


@matter_kind("line_profile", positional=("distance", "profiles"), example=_example_line_profile)
def line_profile(
    distance: Sequence[float] | None = None,
    profiles: Mapping[str, Sequence[float]] | None = None,
    *,
    maps: Mapping[str, Any] | None = None,
    nm_per_px: float | None = None,
    start: tuple[float, float] | None = None,
    end: tuple[float, float] | None = None,
    width_px: float = 1.0,
    interfaces: Sequence[float] | None = None,
    ylabel: str = "Intensity (counts)",
    distance_unit: str = "nm",
    title: str | None = None,
    height_mm: float = 56.0,
) -> Any:
    """Intensity or composition against distance along a line, per element.

    Pass ``distance`` and ``profiles`` (element → values), or ``maps`` (element → 2-D map)
    with ``nm_per_px``, ``start`` and ``end`` (pixel x, y; origin top left) to extract the
    profiles: one sample per pixel of length, each the mean of bilinear samples across a
    strip ``width_px`` wide. Each interface (``interfaces``: approximate positions; default
    one, found by the fit) is fitted per element, between the neighbouring interfaces, with
    an error-function step: plateaus on either side, the 50% point and the 10–90% width
    (2.563 σ). An element whose step is under three times the fit residual has no interface
    there. The interface position is the median 50% point of the elements that step.
    """
    if not isinstance(distance_unit, str) or distance_unit not in _NM_PER_UNIT:
        fail(f"distance_unit={distance_unit!r} is not a length unit.", f"Use one of: {', '.join(_NM_PER_UNIT)}.")
    ylabel = _text_arg(ylabel, "ylabel")
    if title is not None:
        _text_arg(title, "title")
    height = as_float(height_mm, "height_mm", positive=True)
    extracted = None
    if maps is not None:
        if distance is not None or profiles is not None:
            fail("pass either distance= and profiles=, or maps= with start= and end=, not both.",
                 "Drop distance= and profiles= to extract the profiles from the maps.")  # fmt: skip
        mp = _maps(maps)
        px = _calibration(nm_per_px)
        h_px, w_px = next(iter(mp.values())).shape
        ends = []
        for nm, pt in (("start", start), ("end", end)):
            if pt is None or isinstance(pt, (str, bytes)) or not isinstance(pt, Sequence) or len(pt) != 2:
                fail(f"{nm} must be an (x, y) pixel position.", "Pass start=(x0, y0) and end=(x1, y1) in pixels (origin top left).")
            x_, y_ = as_float(pt[0], f"{nm} x"), as_float(pt[1], f"{nm} y")
            if not (0 <= x_ <= w_px - 1 and 0 <= y_ <= h_px - 1):
                fail(f"{nm}=({x_:g}, {y_:g}) lies outside the {w_px} × {h_px} px maps.", "Pass pixel positions inside the maps.")
            ends.append((x_, y_))
        if math.hypot(ends[1][0] - ends[0][0], ends[1][1] - ends[0][1]) < 4:
            fail("start and end are under 4 px apart.", "Draw the line across the feature, at least a few pixels long.")
        wpx = as_float(width_px, "width_px", minimum=1.0)
        dist_px, prof = _extract(mp, ends[0], ends[1], wpx)
        dist = dist_px * px / _NM_PER_UNIT[distance_unit]
        extracted = {"start": ends[0], "end": ends[1], "width_px": wpx, "width": wpx * px / _NM_PER_UNIT[distance_unit], "nm_per_px": px}
    else:
        if distance is None or profiles is None:
            fail("pass distance= and profiles= (element → values), or maps= with nm_per_px=, start= and end=.",
                 "Pass line_profile(distance, {'La': [...], 'Sr': [...]}).")  # fmt: skip
        dist = as_1d(distance, "distance", min_len=8)
        if not isinstance(profiles, Mapping) or not profiles:
            fail("profiles must map element names to values along the line.", "Pass profiles={'La': [...], 'Sr': [...]}.")
        prof = {}
        for el, v in profiles.items():
            if not isinstance(el, str) or not el.strip():
                fail(f"profiles key {el!r} is not an element name.", "Use element names such as 'La' as keys.")
            prof[el] = as_1d(v, f"profiles[{el!r}]", min_len=8)
            same_length(distance=dist, **{f"profiles[{el!r}]": prof[el]})
    if np.any(np.diff(dist) <= 0):
        fail("distance must increase strictly.", "Sort the profile by distance.")
    if len(prof) > _MAX_ELEMENTS:
        fail(f"{len(prof)} profiles are too many for one panel.", f"Show at most {_MAX_ELEMENTS} elements.")
    d_rng = (float(dist[0]), float(dist[-1]))
    guesses: list[float | None]
    if interfaces is None:
        guesses = [None]
    else:
        g = as_1d(interfaces, "interfaces", min_len=1)
        if np.any((g <= d_rng[0]) | (g >= d_rng[1])):
            fail(f"interfaces must lie inside the profile ({d_rng[0]:g}–{d_rng[1]:g}).", "Pass approximate interface positions along the line.")
        guesses = [float(v) for v in np.sort(g)]
    du = chem(distance_unit, "plain")
    y_name, y_unit = _split_unit(ylabel)
    yu = chem(y_unit, "plain")

    # ---- fits ---------------------------------------------------------------------------
    bounds = [d_rng[0]]
    if guesses[0] is not None:
        bounds += [0.5 * (a + b) for a, b in itertools.pairwise(guesses)]  # type: ignore[operator]
    bounds.append(d_rng[1])
    fits: list[dict[str, Any]] = []
    for k, gs in enumerate(guesses):
        sel = (dist >= bounds[k]) & (dist <= bounds[k + 1])
        if sel.sum() < 8:
            fail(f"interface {k + 1} has fewer than 8 points between its neighbours.", "Pass interfaces further apart, or a finer profile.")
        xs = dist[sel]
        per: dict[str, dict[str, float]] = {}
        for el, y in prof.items():
            f = _fit_step(xs, y[sel], gs)
            f["step"] = abs(f["right"] - f["left"]) > 3.0 * f["noise"]
            per[el] = f
        stepping = [f["x0"] for f in per.values() if f["step"]]
        pos = float(np.median(stepping)) if stepping else None
        fits.append({"window": (bounds[k], bounds[k + 1]), "elements": per, "position": pos})

    fact_list: list[Fact] = [Fact("profile_length", round(d_rng[1] - d_rng[0], 4), du, method="end to end along the line")]
    if extracted is not None:
        fact_list.append(Fact("integration_width", round(extracted["width"], 4), du,
                              text=f"Integration width: {_fmt(extracted['width'])} {du} ({extracted['width_px']:g} px across the line)"))  # fmt: skip
    multi = len(fits) > 1
    for k, fit in enumerate(fits):
        tag = f"interface {k + 1}" if multi else "the interface"
        if fit["position"] is None:
            fact_list.append(Fact("interface_position", "none", item=tag, text=f"No element steps at {tag} (steps below three times the fit residual)"))
            continue
        fact_list.append(Fact("interface_position", round(fit["position"], 3), du, item=tag,
                              text=f"{'Interface ' + str(k + 1) if multi else 'Interface'} at {fit['position']:.2f} {du} (median 50% point of the error-function fits)"))  # fmt: skip
        for el, f in fit["elements"].items():
            if not f["step"]:
                fact_list.append(Fact("plateau_left", round(0.5 * (f["left"] + f["right"]), 4), yu, item=el,
                                      text=f"{chem(el, 'plain')}: no step at {tag}, level {_fmt(0.5 * (f['left'] + f['right']))} {yu}"))  # fmt: skip
                continue
            w = _ERF_K * f["sigma"]
            item = f"{el}, {tag}" if multi else el
            name = chem(el, "plain")
            fact_list.append(Fact("plateau_left", round(f["left"], 4), yu, item=item,
                                  text=f"{name} plateau left of {tag}: {_fmt(f['left'])} {yu} (error-function fit)"))  # fmt: skip
            fact_list.append(Fact("plateau_right", round(f["right"], 4), yu, item=item,
                                  text=f"{name} plateau right of {tag}: {_fmt(f['right'])} {yu} (error-function fit)"))  # fmt: skip
            fact_list.append(Fact("interface_width", round(w, 4), du, item=item,
                                  text=f"{name} 10–90% width at {tag}: {_fmt(w)} {du} (error-function fit, 2.563σ; 50% point at {_fmt(f['x0'], 4)} {du})"))  # fmt: skip

    # ---- drawing ------------------------------------------------------------------------
    names = list(prof)

    def _draw(ax: Axes, m: MatterCtx) -> None:
        clean_axes(ax, m, grid_x=False, grid_y=False)
        series = m.theme.series_colors or m.theme.accent_colors
        cols = {el: series[i % len(series)] for i, el in enumerate(names)}
        hi = max(float(np.max(v)) for v in prof.values())
        lo = min(float(np.min(v)) for v in prof.values())
        span = max(hi - lo, 1e-12)
        ax.set_xlim(*d_rng)
        ax.set_ylim(min(0.0, lo - 0.05 * span), hi + 0.22 * span)
        ax.set_xlabel(m.chem(f"Distance ({distance_unit})"), fontsize=m.label_pt)
        ax.set_ylabel(m.chem(ylabel), fontsize=m.label_pt)
        m.refit(ax)
        for fit in fits:
            if fit["position"] is None:
                continue
            ws = [_ERF_K * f["sigma"] for f in fit["elements"].values() if f["step"]]
            half = 0.5 * float(np.median(ws))
            ax.axvspan(fit["position"] - half, fit["position"] + half, facecolor=m.theme.grid, edgecolor="none",
                       alpha=0.55 if not m.dark else 0.35, zorder=1)  # fmt: skip
            ax.axvline(fit["position"], color=m.theme.muted, lw=m.lw(0.8), ls=(0, (3, 2)), zorder=2)
        place = _Placer(ax, m, m.annot_pt)
        for el in names:
            ax.plot(dist, prof[el], color=cols[el], lw=m.lw(1.3), zorder=4)
            ax.plot(dist, prof[el], "o", ms=m.ms(2.2), color=cols[el], zorder=4)
            place.add_line(dist, prof[el], 0.4)
        for fit in fits:
            if fit["position"] is not None:
                y0, y1 = ax.get_ylim()
                place.add_line([fit["position"]] * 2, [y0, y1], 0.3)
        # Names on each element's higher plateau, above the trace (in its colour).
        for el in names:
            f0 = fits[0]["elements"][el]
            right = f0["right"] >= f0["left"]
            idx = np.arange(dist.size)[::-1] if right else np.arange(dist.size)
            span_pts = max(1, dist.size // 5)
            done = False
            for i in idx[:span_pts:max(1, span_pts // 6)]:
                lab = _Label(float(dist[i]), float(prof[el][i]), m.chem(el), m.ctx.text_color(cols[el]), "bold",
                             ("above", "above_left" if right else "above_right"), 1.0, optional=True, leaders=False)  # fmt: skip
                spot = place.place(lab)
                if spot is not None:
                    _draw_spot(ax, m, spot, m.annot_pt)
                    done = True
                    break
            if not done:
                ok = place.place(_Label(float(dist[idx[0]]), float(prof[el][idx[0]]), m.chem(el), m.ctx.text_color(cols[el]),
                                        "bold", ("below", "below_left", "below_right"), 1.0, optional=True, leaders=False))  # fmt: skip
                if ok is not None:
                    _draw_spot(ax, m, ok, m.annot_pt)

    parts = []
    if extracted is not None:
        parts.append(f"extracted from the maps along ({extracted['start'][0]:g}, {extracted['start'][1]:g}) → "
                     f"({extracted['end'][0]:g}, {extracted['end'][1]:g}) px, averaged across {_fmt(extracted['width'])} {du} "
                     f"({extracted['width_px']:g} px)")  # fmt: skip
    if any(f["position"] is not None for f in fits):
        parts.append("dashed: interface (50% point); shaded: 10–90% width, error-function fits")
    data = {
        "distance": dist,
        "profiles": prof,
        "distance_unit": distance_unit,
        "ylabel": ylabel,
        "interfaces": fits,
        "extraction": extracted,
    }
    return matter_panel(
        "line_profile",
        _draw,
        title=title or "Line profile",
        label=y_name,
        unit=y_unit or None,
        height_mm=height,
        describe=f"Line profile of {', '.join(chem(e, 'plain') for e in names)} over {_fmt(d_rng[1] - d_rng[0])} {du}",
        facts=fact_list,
        measure_note="; ".join(parts),
        data=data,
    )
