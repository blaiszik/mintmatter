"""Signature scientific forms that hold a poster: ``specimens``, ``spectrum_strip``, ``nuclides``.

Each is one bold, data-carrying shape for :func:`mintfig.poster`, and still an ordinary
panel kind with facts, a schema and a JSON round trip:

* :func:`specimens`: a cabinet of molecules and clusters, all drawn at one scale.
* :func:`spectrum_strip`: a spectrum folded into rows of its own colours.
* :func:`nuclides`: every nuclide by neutron and proton number, coloured by half-life.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_hex
from mintfig._explain.core import PT_TO_MM

from ._core import (
    CLAIM_ALIASES,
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
from ._geometry import best_view, guess_bonds
from ._render3d import ALL_RENDER_STYLES, display_radii, projected_extent, render_structure_3d, rotation_matrix
from ._text import chem
from .io import Structure
from .structures import _auto_roll, _cached_render, _check_colours, _element_tags, _raster_dpi

__all__ = ["FRAUNHOFER_NM", "nuclides", "specimens", "spectrum_strip"]

QUANTITY_LABELS.update(
    {
        "specimens": "Specimens",
        "specimen_atoms": "Atoms",
        "largest_specimen": "Largest specimen",
        "deep_lines": "Lines deeper than half",
        "darkest_wavelength": "Darkest point",
        "spectral_range": "Spectral range",
        "nuclides_shown": "Nuclides",
        "stable_nuclides": "Stable nuclides",
        "stable_share": "Stable share",
        "elements_shown": "Elements",
        "heaviest_stable": "Heaviest stable nuclide",
    }
)
CLAIM_ALIASES.update(
    {
        "specimens": ("molecules", "clusters", "complexes", "polymers"),
        "deep_lines": ("lines", "dark lines", "deeper than half"),
        "nuclides_shown": ("nuclides", "isotopes", "known"),
        "stable_nuclides": ("stable", "last forever", "never decay"),
        "stable_share": ("stable", "share"),
    }
)


def _hand(m: MatterCtx) -> dict[str, Any]:
    """Text options for a note in the theme's handwriting, if it has one."""
    try:
        from mintfig.style import hand_text
    except ImportError:  # mintfig 0.6 has no handwritten themes
        return {}
    return dict(hand_text(m.theme))


# --------------------------------------------------------------------------- #
# specimens
# --------------------------------------------------------------------------- #


def _example_specimens() -> dict[str, Any]:
    """Water, methane and carbon dioxide at their experimental geometries (NIST CCCBDB)."""
    t = 0.6276
    return {
        "items": [
            {"name": "water", "symbols": ["O", "H", "H"],
             "coords": [[0.0, 0.0, 0.0], [0.7572, 0.5865, 0.0], [-0.7572, 0.5865, 0.0]]},
            {"name": "methane", "symbols": ["C", "H", "H", "H", "H"],
             "coords": [[0.0, 0.0, 0.0], [t, t, t], [t, -t, -t], [-t, t, -t], [-t, -t, t]]},
            {"name": "carbon dioxide", "symbols": ["C", "O", "O"],
             "coords": [[0.0, 0.0, 0.0], [1.162, 0.0, 0.0], [-1.162, 0.0, 0.0]]},
        ],
        "atom_colors": {"O": "#2C5A87"},
        "render_style": "clay",
    }  # fmt: skip


@matter_kind("specimens", positional=("items",), example=_example_specimens)
def specimens(
    items: Sequence[Mapping[str, Any]],
    *,
    columns: int | None = None,
    render_style: str = "clay",
    atom_colors: dict[str, str] | None = None,
    radius_scale: float = 0.60,
    bond_radius: float = 0.13,
    hide_hydrogen: bool = False,
    scale_bar: float | None = None,
    title: str | None = None,
    height_mm: float | None = None,
) -> Any:
    """A cabinet of molecules and clusters, every one drawn at the same scale.

    Each item is ``{"name": ..., "symbols": [...], "coords": [[x, y, z], ...]}`` in Å, with
    optional ``note`` (second caption line), ``bonds`` (index pairs; guessed from covalent
    radii when absent), ``dashed`` (index pairs drawn as dashed contacts), ``atom_colors``
    (that item's own colours) and ``azim``/``elev``/``roll`` (when absent, the angle that shows
    the coloured atoms best). ``render_style="clay"`` leaves atoms grey except the elements in ``atom_colors``,
    so one element carries the eye. A scale bar states the shared scale.

    Facts: how many specimens, each one's formula and atom count, and the largest one's extent.
    """
    if isinstance(items, (str, Mapping)) or not isinstance(items, Sequence) or not 1 <= len(items) <= 24:
        fail("items must be a list of 1 to 24 specimens.", 'e.g. [{"name": "water", "symbols": ["O", "H", "H"], "coords": [...]}].')
    style = one_of(render_style, "render_style", ALL_RENDER_STYLES)
    rscale = as_float(radius_scale, "radius_scale", positive=True)
    brad = as_float(bond_radius, "bond_radius", positive=True)
    shared = _check_colours(atom_colors) or {}
    if columns is not None and (not isinstance(columns, int) or columns < 1):
        fail(f"columns={columns!r} is not a positive integer.", "Pass columns=3, or omit it.")
    known = {"name", "note", "symbols", "coords", "bonds", "dashed", "atom_colors", "azim", "elev", "roll"}
    cabinet: list[dict[str, Any]] = []
    for i, raw in enumerate(items):
        where = f"items[{i}]"
        if not isinstance(raw, Mapping) or "symbols" not in raw or "coords" not in raw:
            fail(f"{where} needs symbols and coords.", 'Pass {"name": ..., "symbols": [...], "coords": [[x, y, z], ...]}.')
        extra = sorted(set(raw) - known)
        if extra:
            fail(f"{where} has unknown keys: {', '.join(extra)}.", f"Use {', '.join(sorted(known))}.")
        pts = as_2d(raw["coords"], f"{where}.coords", min_shape=(1, 3))
        if pts.shape[1] != 3:
            fail(f"{where}.coords must have three columns.", "Pass one [x, y, z] row per atom, in Å.")
        tags, elements = _element_tags(raw["symbols"], f"{where}.symbols")
        same_length(coords=pts, symbols=tags)
        given = raw.get("bonds")
        if given is None:
            pairs = [(int(a), int(b)) for a, b in guess_bonds(Structure(symbols=tuple(elements), cart=pts)).pairs]
        else:
            pairs = [(int(b[0]), int(b[1])) for b in given]
        dashed = [(int(b[0]), int(b[1])) for b in raw.get("dashed") or ()]
        if any(not 0 <= k < len(pts) for pair in (*pairs, *dashed) for k in pair):
            fail(f"{where} has a bond to an atom that is not there.", f"Indices run from 0 to {len(pts) - 1}.")
        full = "".join(f"{el}{n if n > 1 else ''}" for el, n in _hill(elements))
        cabinet.append({
            "name": str(raw.get("name") or full), "note": raw.get("note"), "tags": list(tags), "pts": pts, "pairs": pairs,
            "dashed": dashed, "colors": {**shared, **(_check_colours(raw.get("atom_colors")) or {})}, "formula": full,
            "atoms": len(pts), "view": (raw.get("azim"), raw.get("elev"), raw.get("roll")), "elements": list(elements),
        })  # fmt: skip

    for c in cabinet:
        keep = [k for k, e in enumerate(c["elements"]) if not (hide_hydrogen and e == "H")] or list(range(c["atoms"]))
        slot = {k: j for j, k in enumerate(keep)}
        c["tags"], c["pts"] = [c["tags"][k] for k in keep], c["pts"][keep]
        for part in ("pairs", "dashed"):
            c[part] = [(slot[a], slot[b]) for a, b in c[part] if a in slot and b in slot]
        az, el, rl = c["view"]
        shown = Structure(symbols=tuple(c["elements"][k] for k in keep), cart=c["pts"])
        c["radii"] = display_radii(c["tags"], style, rscale)  # type: ignore[arg-type]
        lit = np.array([t in c["colors"] or c["elements"][k] in c["colors"] for t, k in zip(c["tags"], keep, strict=True)])
        if az is None and el is None and len(c["pts"]) > 2:
            az, el = _revealing_view(c["pts"], c["radii"], lit) if lit.any() and not lit.all() else best_view(shown)
        az, el = float(az or 0.0), float(el or 0.0)
        rl = float(rl) if rl is not None else _auto_roll(az, el, None, c["pts"])
        c["view"] = (az, el, rl)
        c["rot"] = rotation_matrix(az, el, rl)
        c["extent"] = projected_extent(c["pts"], c["radii"], c["rot"])
        c["span"] = float(max(np.linalg.norm(c["pts"][:, None] - c["pts"][None], axis=-1).max(), 1e-3))

    big = max(cabinet, key=lambda c: c["span"])
    facts = [
        Fact("specimens", len(cabinet), text=f"{len(cabinet)} specimens at one scale"),
        Fact("largest_specimen", round(big["span"], 1), "Å", item=big["name"], method="largest distance between two atoms"),
        *(Fact("specimen_atoms", c["atoms"], item=c["name"], text=f"{c['name']}: {c['formula']}, {c['atoms']} atoms") for c in cabinet),
    ]
    data = {"specimens": [{k: c[k] for k in ("name", "formula", "atoms", "pts", "tags", "pairs", "span", "view")} for c in cabinet],
            "render_style": style}

    def _draw(ax: Axes, m: MatterCtx) -> None:
        ax.set_facecolor(m.theme.background)
        ax.set_axis_off()
        m.refit(ax)
        w, h = m.axes_mm(ax)
        ax.set_xlim(0.0, w)
        ax.set_ylim(0.0, h)
        ax.set_aspect("auto")
        hand = _hand(m)
        name_pt, note_pt = m.label_pt * (1.15 if hand else 1.0), m.tick_pt
        noted = any(c["note"] for c in cabinet)
        caption = (1.5 * name_pt + (1.35 * note_pt if noted else 0.0)) * PT_TO_MM + 1.0
        bar_row = 2.2 * note_pt * PT_TO_MM
        gap = 0.030 * w

        def _fit(cols: int) -> float:
            rows = math.ceil(len(cabinet) / cols)
            cw, ch = (w - gap * (cols - 1)) / cols, (h - bar_row - gap * (rows - 1)) / rows - caption
            return min(min(cw / c["extent"][0], ch / c["extent"][1]) for c in cabinet) if ch > 0 else -1.0

        cols = min(columns, len(cabinet)) if columns else max(range(1, len(cabinet) + 1), key=_fit)
        rows = math.ceil(len(cabinet) / cols)
        scale = 0.97 * _fit(cols)  # mm per Å, shared by every specimen
        if scale <= 0:
            m.advise("specimens_too_short", "The panel is too short for its captions.", "Give the figure more height, or show fewer specimens.")
            return
        cw, ch = (w - gap * (cols - 1)) / cols, (h - bar_row - gap * (rows - 1)) / rows
        dpi = min(_raster_dpi(m), 340.0)
        for i, c in enumerate(cabinet):
            r, k = divmod(i, cols)
            short = cols - (len(cabinet) - r * cols if r == rows - 1 else cols)  # centre a last row that is not full
            cx = (k + short / 2) * (cw + gap) + cw / 2
            top = h - r * (ch + gap)
            ew, eh = c["extent"][0] * scale, c["extent"][1] * scale
            pad = 1.2
            size = (max(16, round((ew + 2 * pad) / 25.4 * dpi)), max(16, round((eh + 2 * pad) / 25.4 * dpi)))
            margin = pad / 25.4 * dpi / min(size)
            px_pt = dpi / 72.0
            strokes = {"silhouette_px": m.lw(0.4) * px_pt / 0.7, "min_bond_px": 0.5 * m.lw(0.7) * px_pt,
                       "dash_px": (m.lw(1.0) * px_pt, 2.4 * m.scale * px_pt, 1.9 * m.scale * px_pt)}  # fmt: skip
            contact = m.accent(1)
            args = dict(
                bonds=c["pairs"], dashed_bonds=[(a, b, contact) for a, b in c["dashed"]], azim=c["view"][0], elev=c["view"][1],
                roll=c["view"][2], style=style, radius_scale=rscale, bond_radius=brad, atom_colors=c["colors"] or None,
                bg_hex=m.theme.background, ink_hex=m.theme.ink, dark=m.dark, ground_shadow=False, size_px=size,
                supersample=2, margin=margin, **strokes,
            )
            img = _cached_render((c["pts"], c["tags"], sorted((k_, repr(v)) for k_, v in args.items())),
                                 lambda c=c, args=args: render_structure_3d(c["pts"], c["tags"], **args)[0])
            mid = top - (ch - caption) / 2
            iw, ih = size[0] / dpi * 25.4, size[1] / dpi * 25.4
            ax.imshow(img, extent=(cx - iw / 2, cx + iw / 2, mid - ih / 2, mid + ih / 2), origin="upper",
                      interpolation="antialiased", zorder=1, aspect="auto")
            y = top - (ch - caption) - 1.0
            ax.text(cx, y, m.chem(c["name"]), ha="center", va="top", fontsize=name_pt, color=m.theme.ink, zorder=5, **hand)
            if c["note"]:
                ax.text(cx, y - 1.4 * name_pt * PT_TO_MM, m.chem(str(c["note"])), ha="center", va="top", fontsize=note_pt,
                        color=m.theme.muted, zorder=5, **hand)
        ax.set_xlim(0.0, w)
        ax.set_ylim(0.0, h)
        length = float(scale_bar) if scale_bar else next((v for v in (20.0, 10.0, 5.0, 2.0, 1.0) if v * scale <= 0.16 * w), 1.0)
        words = f"{length:g} Å" if length < 10 else f"{length / 10:g} nm"
        y = 0.35 * bar_row
        text_w = m.text_mm(words, note_pt) + 1.6
        ax.plot([w - text_w - length * scale, w - text_w], [y, y], color=m.theme.ink, lw=m.lw(1.2), solid_capstyle="butt", zorder=5)
        ax.text(w, y, words, ha="right", va="center", fontsize=note_pt, color=m.theme.ink, zorder=5, **hand)

    tinted = sorted({t for c in cabinet for t in c["colors"] if t in c["elements"]})
    note = "drawn at one scale" + (f"; coloured: {', '.join(tinted)}" if style == "clay" and tinted else "")
    return matter_panel(
        "specimens", _draw, title=title or f"{len(cabinet)} structures at one scale", describe=f"{len(cabinet)} structures drawn at one scale: " + ", ".join(c["name"] for c in cabinet),
        facts=facts, measure_note=note, data=data,
        height_mm=float(height_mm) if height_mm else (lambda w, _s, _t: max(46.0, 0.72 * w)),
    )  # fmt: skip


def _revealing_view(pts: np.ndarray, radii: np.ndarray, lit: np.ndarray) -> tuple[float, float]:
    """The ``(azim, elev)`` that hides the coloured atoms least, then spreads the shape widest."""
    centred = pts - pts.mean(axis=0)
    breadth = max(float(np.linalg.norm(centred, axis=1).max()), 1e-6)
    own = np.flatnonzero(lit)
    touch = radii[own][:, None] + radii[None, :]
    best, chosen = -math.inf, (0.0, 0.0)
    for el in range(-75, 90, 15):
        for az in range(0, 360, 15):
            at = centred @ rotation_matrix(float(az), float(el), 0.0).T
            ahead = at[None, :, 2] > at[own][:, None, 2] + 1e-6
            apart = np.linalg.norm(at[own][:, None, :2] - at[None, :, :2], axis=-1) / touch
            clear = np.where(ahead, np.clip(apart, 0.0, 1.0), 1.0).min(axis=1)
            spread = np.sqrt(np.linalg.eigvalsh(np.cov(at[:, :2].T)).clip(0.0))
            score = float(clear.mean()) + 0.35 * float(spread.sum()) / breadth
            if score > best + 1e-9:
                best, chosen = score, (float(az), float(el))
    return chosen


def _hill(elements: Sequence[str]) -> list[tuple[str, int]]:
    """Element counts in Hill order: carbon, hydrogen, then alphabetical."""
    count = {e: list(elements).count(e) for e in set(elements)}
    lead = [e for e in ("C", "H") if "C" in count and e in count]
    return [(e, count[e]) for e in [*lead, *sorted(set(count) - set(lead))]]


# --------------------------------------------------------------------------- #
# spectrum_strip
# --------------------------------------------------------------------------- #

#: The strongest dark lines the Sun itself makes in visible light, by air wavelength (nm).
#: Pass ``wavelengths="vacuum"`` to :func:`spectrum_strip` for a spectrum in vacuum wavelengths.
FRAUNHOFER_NM: dict[str, float] = {
    "Ca K": 393.37, "Ca H": 396.85, "Hδ": 410.17, "Ca g": 422.67, "Hγ": 434.05, "Fe": 438.36, "Hβ": 486.13,
    "Mg": 518.36, "Na D₂": 589.00, "Na D₁": 589.59, "Hα": 656.28,
}  # fmt: skip


def _air_to_vacuum(nm: float) -> float:
    """Vacuum wavelength of a line listed in air (Ciddor 1996, standard air)."""
    s2 = (1e3 / nm) ** 2
    return nm * (1.0 + 0.05792105 / (238.0185 - s2) + 0.00167917 / (57.362 - s2))


def _light_rgb(nm: np.ndarray) -> np.ndarray:
    """Linear sRGB of monochromatic light, each hue scaled to full strength.

    CIE 1931 colour matching functions in the multi-lobe fit of Wyman, Sloan and Shirley
    (JCGT 2, 2013), desaturated toward grey just enough to fit inside sRGB.
    """

    # Past these ends the hue no longer changes to the eye, but the fit's tails would swing it.
    hue = np.clip(nm, 418.0, 614.0)

    def lobe(mu: float, left: float, right: float) -> np.ndarray:
        s = np.where(hue < mu, left, right)
        return np.exp(-0.5 * ((hue - mu) / s) ** 2)

    x = 1.056 * lobe(599.8, 37.9, 31.0) + 0.362 * lobe(442.0, 16.0, 26.7) - 0.065 * lobe(501.1, 20.4, 26.2)
    y = 0.821 * lobe(568.8, 46.9, 40.5) + 0.286 * lobe(530.9, 16.3, 31.1)
    z = 1.217 * lobe(437.0, 11.8, 36.0) + 0.681 * lobe(459.0, 26.0, 13.8)
    rgb = np.stack([3.2406 * x - 1.5372 * y - 0.4986 * z, -0.9689 * x + 1.8758 * y + 0.0415 * z,
                    0.0557 * x - 0.2040 * y + 1.0570 * z], axis=-1)  # fmt: skip
    rgb -= np.minimum(rgb.min(axis=-1, keepdims=True), 0.0)
    rgb /= np.maximum(rgb.max(axis=-1, keepdims=True), 1e-9)
    # The eye fades at both ends of the visible range; keep a visible glow there.
    ends = np.clip(np.minimum((nm - 372.0) / 45.0, (742.0 - nm) / 60.0), 0.32, 1.0)
    return rgb * ends[..., None]


def _envelope(nm: np.ndarray, y: np.ndarray, width: float) -> np.ndarray:
    """Upper envelope: the brightest value in each ``width`` nm window, joined and smoothed."""
    edges = np.arange(nm[0], nm[-1] + width, width)
    cell = np.clip(np.digitize(nm, edges) - 1, 0, len(edges) - 1)
    peak = np.array([np.percentile(y[cell == k], 99.0) if (cell == k).any() else np.nan for k in range(len(edges))])
    ok = np.isfinite(peak)
    centre = edges + width / 2
    pad = np.pad(peak[ok], 1, mode="edge")
    smooth = np.maximum(np.convolve(pad, [0.25, 0.5, 0.25], mode="valid"), 1e-12)
    return np.interp(nm, centre[ok], smooth)


def _example_spectrum_strip() -> dict[str, Any]:
    """Synthetic continuum with Gaussian absorption at five Fraunhofer wavelengths."""
    nm = np.linspace(400.0, 700.0, 1201)
    y = np.ones_like(nm)
    for name in ("Hγ", "Hβ", "Mg", "Na D₂", "Hα"):
        y -= 0.8 * np.exp(-0.5 * ((nm - FRAUNHOFER_NM[name]) / 0.4) ** 2)
    return {"wavelength_nm": nm.round(3).tolist(), "intensity": y.round(4).tolist(), "rows": 6,
            "lines": {"Hγ": 434.05, "Hβ": 486.13, "Na D₂": 589.00, "Hα": 656.28}}  # fmt: skip


@matter_kind("spectrum_strip", positional=("wavelength_nm", "intensity"), example=_example_spectrum_strip)
def spectrum_strip(
    wavelength_nm: Sequence[float],
    intensity: Sequence[float],
    *,
    rows: int = 24,
    lines: Mapping[str, float] | None = None,
    wavelengths: str = "air",
    envelope_nm: float = 8.0,
    title: str | None = None,
    height_mm: float | None = None,
) -> Any:
    """A visible spectrum folded into rows of its own colours, shortest wavelength first.

    ``intensity`` (any linear unit) is divided by its upper envelope over ``envelope_nm``
    windows, so continuum glows at full strength and absorption lines go dark. ``rows``
    sets the fold and ``lines={"Hα": 656.28}`` names wavelengths, in air as line lists give
    them; ``wavelengths="vacuum"`` says the spectrum itself is in vacuum wavelengths, so the
    lines are shifted (by about 0.03%) to match. The hues are those of
    monochromatic light, desaturated to what a screen can show.

    Facts: the range, the number of absorption lines deeper than half the envelope, and the
    darkest wavelength.
    """
    nm = as_1d(wavelength_nm, "wavelength_nm", min_len=50, positive=True)
    y = as_1d(intensity, "intensity", min_len=50)
    same_length(wavelength_nm=nm, intensity=y)
    if not np.all(np.diff(nm) > 0):
        fail("wavelength_nm must increase.", "Sort the spectrum by wavelength.")
    if nm[0] < 370.0 or nm[-1] > 750.0:
        fail(f"wavelength_nm runs {nm[0]:.0f} to {nm[-1]:.0f} nm.", "Cut the spectrum to visible light, 370 to 750 nm.")
    if (y < 0).any() or not (y > 0).any():
        fail("intensity must be zero or more, and not all zero.", "Pass a linear intensity, not absorbance or a log.")
    if not isinstance(rows, int) or not 2 <= rows <= 60:
        fail(f"rows={rows!r} is not between 2 and 60.", "Pass rows=24, or omit it.")
    named = {str(k): as_float(v, f"lines[{k!r}]", positive=True) for k, v in (lines or {}).items()}
    if one_of(wavelengths, "wavelengths", ("air", "vacuum")) == "vacuum":
        named = {k: _air_to_vacuum(v) for k, v in named.items()}
    lost = [k for k, v in named.items() if not nm[0] <= v <= nm[-1]]
    if lost:
        fail(f"lines outside the spectrum: {', '.join(lost)}.", "Drop them, or widen the spectrum.")
    rel = np.clip(y / _envelope(nm, y, as_float(envelope_nm, "envelope_nm", positive=True)), 0.0, 1.0)
    # A line is a dip below half that comes back above 0.6 before the next one starts.
    deep, inside = 0, False
    for v in rel:
        if not inside and v < 0.5:
            deep, inside = deep + 1, True
        elif inside and v > 0.6:
            inside = False
    dark = int(np.argmin(rel))
    facts = [
        Fact("spectral_range", round(float(nm[-1] - nm[0]), 1), "nm", text=f"{nm[0]:.0f} to {nm[-1]:.0f} nm in {rows} rows"),
        Fact("deep_lines", deep, method="dips below half the envelope that recover above 0.6",
             text=f"{deep} absorption lines deeper than half the surrounding light"),
        Fact("darkest_wavelength", round(float(nm[dark]), 2), "nm", text=f"darkest at {nm[dark]:.2f} nm, {100 * rel[dark]:.0f}% of the envelope"),
    ]  # fmt: skip

    def _draw(ax: Axes, m: MatterCtx) -> None:
        ax.set_facecolor(m.theme.background)
        ax.set_axis_off()
        m.refit(ax)
        w, h = m.axes_mm(ax)
        pt = m.tick_pt
        side = m.text_mm("000", pt) + 1.6
        pitch = h / rows
        band = pitch * (0.74 if named else 0.90)
        step = (nm[-1] - nm[0]) / rows
        by_row: dict[int, list[tuple[float, str]]] = {}
        for name, at in sorted(named.items(), key=lambda kv: kv[1]):
            by_row.setdefault(min(int((at - nm[0]) / step), rows - 1), []).append((at, name))
        tags = {r: ", ".join(name for _, name in found) for r, found in by_row.items()}
        x0, x1 = side, w - (max(m.text_mm(t, pt, "bold") for t in tags.values()) + 2.0 if tags else 0.0)
        ax.set_xlim(0.0, w)
        ax.set_ylim(0.0, h)
        px = min(3200, round((x1 - x0) / 25.4 * min(_raster_dpi(m), 400.0)))
        edges = np.linspace(nm[0], nm[-1], rows * px + 1)
        # Mean light in each pixel, so a line narrower than a pixel dims it by the right amount.
        total = np.concatenate([[0.0], np.cumsum(0.5 * (rel[1:] + rel[:-1]) * np.diff(nm))])
        mean = np.diff(np.interp(edges, nm, total)) / np.diff(edges)
        light = _light_rgb(0.5 * (edges[1:] + edges[:-1])) * np.clip(mean, 0.0, 1.0)[:, None] ** 1.35
        srgb = np.where(light <= 0.0031308, 12.92 * light, 1.055 * np.power(np.maximum(light, 1e-9), 1 / 2.4) - 0.055)
        for r in range(rows):
            top = h - r * pitch - (pitch - band)
            ax.imshow(np.clip(srgb[r * px : (r + 1) * px], 0, 1)[None, :, :], extent=(x0, x1, top - band, top), aspect="auto",
                      interpolation="antialiased", zorder=2)
            if r % max(1, math.ceil(1.5 * pt * PT_TO_MM / pitch)) == 0:
                ax.text(side - 1.4, top - band / 2, f"{nm[0] + r * step:.0f}", ha="right", va="center", fontsize=pt, color=m.theme.muted)
        # Named lines: a notch above each one, and the names at the end of its row.
        notch = 0.85 * (pitch - band)
        for r, found in by_row.items():
            top = h - r * pitch - (pitch - band)
            for at, _ in found:
                x = x0 + (at - nm[0] - r * step) / step * (x1 - x0)
                ax.fill([x - 0.62 * notch, x + 0.62 * notch, x], [top + notch, top + notch, top + 0.08 * notch], color=m.theme.ink,
                        linewidth=m.lw(0.1), zorder=5)
            ax.text(x1 + 1.6, top - band / 2, tags[r], ha="left", va="center", fontsize=pt, fontweight="bold", color=m.theme.ink, zorder=5)
        ax.set_xlim(0.0, w)
        ax.set_ylim(0.0, h)

    return matter_panel(
        "spectrum_strip", _draw, title=title or "Visible spectrum", describe=f"Visible spectrum, {nm[0]:.0f} to {nm[-1]:.0f} nm, folded into {rows} rows",
        facts=facts, measure_note=f"each row spans {(nm[-1] - nm[0]) / rows:.3g} nm; numbers give its first wavelength in nm",
        data={"wavelength_nm": nm, "relative_intensity": rel, "rows": rows, "lines": named},
        height_mm=float(height_mm) if height_mm else (lambda w, _s, _t: max(46.0, 0.8 * w)),
    )  # fmt: skip


# --------------------------------------------------------------------------- #
# nuclides
# --------------------------------------------------------------------------- #

_MAGIC = (2, 8, 20, 28, 50, 82, 126)
_YEAR_S = 365.25 * 86400.0


def _example_nuclides() -> dict[str, Any]:
    """The hydrogen to beryllium nuclides that live longer than a millisecond (NUBASE2020)."""
    return {
        "protons": [1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4],
        "neutrons": [0, 1, 2, 1, 2, 4, 6, 3, 4, 5, 6, 3, 5, 6, 7],
        "half_life_s": [None, None, 3.888e8, None, None, 0.80692, 0.1191, None, None, 0.8387, 0.1782, 4.5982e6, None, 4.38e13, 13.76],
        "stable": [True, True, False, True, True, False, False, True, True, False, False, False, True, False, False],
    }


@matter_kind("nuclides", positional=("protons", "neutrons", "half_life_s"), example=_example_nuclides)
def nuclides(
    protons: Sequence[int],
    neutrons: Sequence[int],
    half_life_s: Sequence[float | None],
    *,
    stable: Sequence[bool],
    magic: bool = True,
    ramp: Sequence[str] | None = None,
    label_elements: Mapping[str, int] | None = None,
    title: str | None = None,
    height_mm: float | None = None,
) -> Any:
    """Every nuclide as one square: neutrons across, protons up, colour by half-life.

    ``stable`` marks nuclides that do not decay; they are drawn in the ink colour.
    ``half_life_s`` is in seconds (``None`` when stable or not known; unknown squares stay
    grey). ``magic=True`` rules the closed shells at 2, 8, 20, 28, 50, 82 and 126.
    ``label_elements={"Fe": 26}`` names rows at the left edge of the chart.

    Facts: how many nuclides and elements, how many are stable, and the heaviest stable one.
    """
    z = as_1d(protons, "protons", min_len=2)
    n = as_1d(neutrons, "neutrons", min_len=2)
    if isinstance(half_life_s, (str, bytes)) or len(half_life_s) != len(z) or len(n) != len(z) or len(stable) != len(z):
        fail("protons, neutrons, half_life_s and stable must have one entry per nuclide.", f"Pass {len(z)} of each.")
    if (z < 0).any() or (n < 0).any() or not (np.all(z == np.round(z)) and np.all(n == np.round(n))):
        fail("protons and neutrons must be whole numbers, zero or more.", "Pass Z and N, not the mass number.")
    if len({(int(a), int(b)) for a, b in zip(z, n, strict=True)}) != len(z):
        fail("a nuclide appears twice.", "Keep the ground state of each (Z, N) and drop isomers.")
    life = np.array([np.nan if t is None else as_float(t, "half_life_s", positive=True) for t in half_life_s])
    fixed = np.array([bool(s) for s in stable])
    if not fixed.any() and not np.isfinite(life).any():
        fail("no nuclide is stable or has a half-life.", "Pass half-lives in seconds, or mark stable ones.")
    ramp_stops = None if ramp is None else [str(c) for c in ramp]
    if ramp_stops is not None and len(ramp_stops) < 2:
        fail("ramp needs two or more colours.", 'Pass e.g. ramp=["#1A2140", "#FBAA48"].')
    marks = {str(k): int(v) for k, v in (label_elements or {}).items()}
    heavy = int(np.argmax(np.where(fixed, z + n, -1)))
    facts = [
        Fact("nuclides_shown", len(z), text=f"{len(z):,} nuclides of {len(set(z.astype(int)) - {0})} elements"),
        Fact("stable_nuclides", int(fixed.sum()), text=f"{int(fixed.sum())} are stable"),
        Fact("stable_share", round(100 * float(fixed.mean()), 1), "%", text=f"{100 * fixed.mean():.1f}% are stable"),
        Fact("elements_shown", len(set(z.astype(int)) - {0})),
    ]
    if fixed.any():
        facts.append(Fact("heaviest_stable", int((z + n)[heavy]), text=f"heaviest stable: {int(z[heavy])} protons, {int(n[heavy])} neutrons"))

    def _draw(ax: Axes, m: MatterCtx) -> None:
        ax.set_facecolor(m.theme.background)
        ax.set_axis_off()
        m.refit(ax)
        w, h = m.axes_mm(ax)
        pt = m.tick_pt
        em = pt * PT_TO_MM
        foot = 2.7 * em
        n_hi, z_hi = float(n.max()) + 1.0, float(z.max()) + 1.0
        kw, key_h = min(max(0.30 * w, m.text_mm("1 ns  3 Gyr", pt)), 62.0), 4.4 * em

        def _fit(top: float) -> tuple[float, float, float]:
            """Millimetres per nucleon on both axes, and the chart's lower-left corner."""
            per = min((w - 2.0) / n_hi, (top - foot - 0.5) / z_hi)
            return per, (w - per * n_hi) / 2, foot + (top - foot - per * z_hi) / 2

        # The key sits in the empty upper left; a chart that reaches there makes room for it.
        top = h
        s, x0, y0 = _fit(top)
        under = n * s < kw + 2.0 * em
        if under.any() and y0 + (float(z[under].max()) + 5.0) * s > h - key_h:
            top = h - key_h
            s, x0, y0 = _fit(top)
        ax.set_xlim(0.0, w)
        ax.set_ylim(0.0, h)
        ax.set_aspect("auto")
        cmap = LinearSegmentedColormap.from_list("half_life", ramp_stops or list(m.theme.seq_stops), N=512)
        norm = Normalize(-9.0, 17.0, clip=True)  # a nanosecond to about the age of the universe
        side = s * (0.86 if s > 0.5 else 0.94)
        polys, shades = [], []
        for a, b, t, keep in zip(n, z, life, fixed, strict=True):
            x, y = x0 + a * s, y0 + b * s
            polys.append([(x, y), (x + side, y), (x + side, y + side), (x, y + side)])
            shades.append(m.theme.ink if keep else to_hex(cmap(norm(math.log10(t)))) if math.isfinite(t) else m.theme.context_fill)
        ax.add_collection(PolyCollection(polys, facecolors=shades, edgecolors="none", zorder=3), autolim=False)
        if magic:
            for k in _MAGIC:
                for along, across, vertical in ((n, z, True), (z, n, False)):
                    on = across[along == k]
                    if not len(on):
                        continue
                    lo = float(on.min()) - 3.0
                    hi = float(on.max()) + (4.0 if vertical else 1.2)
                    c = k * s + side / 2
                    if vertical:
                        ax.plot([x0 + c, x0 + c], [y0 + max(lo, 0) * s, min(y0 + hi * s, top)], color=m.theme.muted, lw=m.lw(0.5), alpha=0.7, zorder=2)
                        if k >= 20 and s * 8 > 1.1 * em:
                            ax.text(x0 + c, y0 + max(lo, 0) * s - 0.35 * em, f"{k}", ha="center", va="top", fontsize=pt, color=m.theme.muted, zorder=4)
                    else:
                        ax.plot([x0 + max(lo, 0) * s, x0 + hi * s], [y0 + c, y0 + c], color=m.theme.muted, lw=m.lw(0.5), alpha=0.7, zorder=2)
                        if k >= 20 and s * 8 > 1.1 * em:
                            ax.text(x0 + max(lo, 0) * s - 0.35 * em, y0 + c, f"{k}", ha="right", va="center", fontsize=pt, color=m.theme.muted, zorder=4)
        for name, row in marks.items():
            mine = n[z == row]
            if len(mine):
                ax.text(x0 + float(mine.max() + 3.0) * s, y0 + row * s + side / 2, chem(name, "mathtext"), ha="left", va="center", fontsize=pt, color=m.theme.ink, zorder=4)
        kx, ky = x0, h - 1.4 * em
        cuts = kx + kw * np.linspace(0.0, 1.0, 129)
        bar = [[(a, ky - 0.75 * em), (b, ky - 0.75 * em), (b, ky), (a, ky)] for a, b in zip(cuts[:-1], cuts[1:] + 0.02 * em, strict=True)]
        ax.add_collection(PolyCollection(bar, facecolors=cmap((np.arange(128) + 0.5) / 128), edgecolors="none", zorder=4), autolim=False)
        ax.text(kx, ky + 0.35 * em, "Half-life", ha="left", va="bottom", fontsize=pt, color=m.theme.ink, zorder=4)
        ticks = [(-9.0, "1 ns"), (0.0, "1 s"), (math.log10(_YEAR_S), "1 yr"), (17.0, "3 Gyr")]
        if sum(m.text_mm(words + "  ", pt) for _, words in ticks) > kw:
            ticks = [ticks[0], ticks[-1]]
        for exp, words in ticks:
            at = kx + float(norm(exp)) * kw
            ax.text(at, ky - 1.05 * em, words, ha="left" if exp == -9.0 else "right" if exp == 17.0 else "center", va="top",
                    fontsize=pt, color=m.theme.muted, zorder=4)
        ax.fill([kx, kx + 0.75 * em, kx + 0.75 * em, kx], [ky - 3.6 * em] * 2 + [ky - 2.85 * em] * 2, color=m.theme.ink, zorder=4)
        ax.text(kx + 1.2 * em, ky - 3.22 * em, "stable", ha="left", va="center", fontsize=pt, color=m.theme.ink, zorder=4)
        across = "Neutrons run across, protons run up"
        wordings = [across + "; lines mark the magic numbers"] * bool(magic) + [across, "Neutrons across, protons up", "N across, Z up"]
        foot_words = next((words for words in wordings if m.text_mm(words, pt) < 0.96 * w), wordings[-1])
        ax.text(w / 2, 0.15 * em, foot_words, ha="center", va="bottom", fontsize=pt, color=m.theme.muted, zorder=4)
        ax.set_xlim(0.0, w)
        ax.set_ylim(0.0, h)

    return matter_panel(
        "nuclides", _draw, title=title or "Chart of the nuclides", describe=f"Chart of {len(z)} nuclides by neutron and proton number, coloured by half-life",
        facts=facts, measure_note="one square per nuclide; ruled lines: closed shells" if magic else "one square per nuclide",
        data={"protons": z.astype(int), "neutrons": n.astype(int), "half_life_s": life, "stable": fixed},
        height_mm=float(height_mm) if height_mm else (lambda w, _s, _t: max(46.0, 0.70 * w)),
    )  # fmt: skip
