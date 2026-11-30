"""Microscopy rules: scale bar present and true to the pixel size, no stretching or
clipping, insets labelled."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from ._base import AxesView, plain, rule

_MICROGRAPH_RE = re.compile(r"\b(?:hrtem|haadf|stem|tem|sem|afm|stm|eds|edx|micrograph|saed|lattice fringes?)\b", re.IGNORECASE)
_SCALEBAR_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(nm|µm|μm|um|pm|Å|mm)\s*$")
_SCALEBAR_ANY_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:nm|µm|μm|um|pm|Å|mm)\b")
_NM_PER = {"nm": 1.0, "µm": 1e3, "μm": 1e3, "um": 1e3, "pm": 1e-3, "Å": 0.1, "mm": 1e6}
#: Share of pixels at the darkest or brightest level above which an image is clipped.
CLIP_FRACTION = 0.02


def _artist_texts(ax: Any) -> list[str]:
    """Text of scale-bar artists (AnchoredSizeBar and similar keep a ``txt_label``)."""
    out = []
    for a in getattr(ax, "artists", ()):
        lab = getattr(a, "txt_label", None)
        if lab is not None:
            try:
                out.append(str(lab.get_text() if hasattr(lab, "get_text") else lab._text.get_text()))
            except AttributeError:
                continue
    return out


def micrograph_like(v: AxesView) -> bool:
    """A third-party axes showing a micrograph: an image, and microscopy words or no axis."""
    if v.info is not None or not v.ax.images:
        return False
    words = plain(" ".join([v.title, v.xlabel, v.ylabel, *v.texts()]))
    return bool(_MICROGRAPH_RE.search(words)) or not v.ax.axison


def _scope(v: AxesView) -> bool:
    return v.kind == "micrograph" if v.info is not None else micrograph_like(v)


@rule(
    "matter_micrograph_missing_scalebar",
    part="image",
    tier=("data", "heuristic"),
    family="microscopy",
    severity="error",
    blocks_ship=True,
    basis="journal figure guidelines: micrographs carry a calibrated scale bar, not a magnification",
    fix_hint="Draw a calibrated scale bar: mm.micrograph(image, nm_per_px=..., scalebar_nm=...).",
)
def micrograph_missing_scalebar(v: AxesView) -> list[str] | None:
    if not _scope(v):
        return None
    texts = [*v.texts(), *_artist_texts(v.ax)]
    if v.info is not None:
        drawn = any(_SCALEBAR_RE.match(plain(t)) for t in texts)
        calibrated = v.data.get("nm_per_px") is not None and v.data.get("scalebar_nm") is not None
        return [] if (drawn and calibrated) else [f"{v.name} shows the image without a calibrated scale bar."]
    if any(_SCALEBAR_ANY_RE.search(plain(t)) for t in texts) or any(
        getattr(t, "_mintfig_scalebar", False) for t in v.ax.texts
    ):
        return []
    return [f"{v.name} shows a micrograph without a scale bar (no length such as '50 nm' is drawn on it)."]


def _bar_line(v: AxesView, near_x: float) -> float | None:
    """Length (image px) of the horizontal two-point line nearest ``near_x``: the bar."""
    best = None
    for ln in v.ax.get_lines():
        x, y = np.asarray(ln.get_xdata(), dtype=float), np.asarray(ln.get_ydata(), dtype=float)
        if x.size != 2 or y.size != 2 or abs(y[1] - y[0]) > 1e-6 * max(1.0, abs(y[0])) or x[1] == x[0]:
            continue
        d = abs(0.5 * (x[0] + x[1]) - near_x)
        if best is None or d < best[0]:
            best = (d, abs(x[1] - x[0]))
    return best[1] if best else None


@rule(
    "matter_scalebar_length",
    part="image",
    tier="data",
    family="microscopy",
    severity="error",
    blocks_ship=True,
    basis="journal image-integrity policies: a scale bar's drawn length equals its stated value",
    fix_hint="Rebuild the panel from the instrument's pixel size (nm_per_px=); never edit a scale-bar label.",
)
def scalebar_length(v: AxesView) -> list[str] | None:
    if v.kind != "micrograph":
        return None
    px = v.data.get("nm_per_px")
    for t in v.ax.texts:
        m = _SCALEBAR_RE.match(plain(t.get_text()))
        if not m or px is None:
            continue
        drawn_px = _bar_line(v, float(t.get_position()[0]))
        if drawn_px is None:
            return None
        stated_nm = float(m.group(1)) * _NM_PER[m.group(2)]
        drawn_nm = drawn_px * float(px)
        if abs(drawn_nm - stated_nm) > 0.03 * stated_nm:
            said = m.group(0).strip()
            return [f"{v.name}: the scale bar says {said} but is {drawn_px:.0f} px × {float(px):.4g} nm/px = {drawn_nm:.3g} nm long."]
        return []
    return None


def _pixel_aspect(ax: Any, im: Any) -> float | None:
    arr = im.get_array()
    if arr is None or np.ndim(arr) < 2:
        return None
    h, w = np.shape(arr)[:2]
    x0, x1, y0, y1 = im.get_extent()
    try:
        ax.apply_aspect()
    except Exception:  # noqa: BLE001
        return None
    bbox = ax.get_window_extent()
    xs, ys = ax.get_xlim(), ax.get_ylim()
    if not (w and h and bbox.width and bbox.height and xs[1] != xs[0] and ys[1] != ys[0]):
        return None
    px_w = abs(x1 - x0) / w * bbox.width / abs(xs[1] - xs[0])
    px_h = abs(y1 - y0) / h * bbox.height / abs(ys[1] - ys[0])
    return px_w / px_h if px_h else None


@rule(
    "matter_image_stretched",
    part="image",
    tier=("data", "heuristic"),
    family="microscopy",
    severity="error",
    blocks_ship=True,
    basis="journal image-integrity policies: an image is shown at its true aspect ratio",
    fix_hint="Draw it with square pixels: ax.imshow(..., aspect='equal') (or ax.set_aspect('equal')).",
)
def image_stretched(v: AxesView) -> list[str] | None:
    if not _scope(v) or not v.ax.images:
        return None
    out = []
    for im in v.ax.images:
        r = _pixel_aspect(v.ax, im)
        if r is not None and abs(r - 1.0) > 0.02:
            out.append(f"{v.name} draws its image stretched: a pixel is {r:.2f}× as wide as it is tall.")
    return out


def _clipped(values: np.ndarray, lo: float, hi: float) -> tuple[float, float]:
    span = max(hi - lo, 1e-12)
    return float(np.mean(values <= lo + 1e-6 * span)), float(np.mean(values >= hi - 1e-6 * span))


@rule(
    "matter_image_clipped",
    part="image",
    tier=("data", "heuristic"),
    family="microscopy",
    severity="warning",
    blocks_ship=False,
    basis="journal image-integrity policies: contrast adjustments must not obscure or eliminate information",
    fix_hint="Re-export without saturating: keep the full intensity range (no clipping at black or white).",
)
def image_clipped(v: AxesView) -> list[str] | None:
    if not _scope(v):
        return None
    if v.info is not None:
        img = v.data.get("image")
        if img is None:
            return None
        vals = np.asarray(img, dtype=float).ravel()
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            return None
        limits = v.data.get("contrast_limits") or (float(vals.min()), float(vals.max()))
        low, high = _clipped(vals, float(limits[0]), float(limits[1]))
    else:
        if not v.ax.images:
            return None
        im = v.ax.images[0]
        arr = np.asarray(np.ma.filled(np.ma.asarray(im.get_array()), np.nan), dtype=float)
        if arr.ndim == 3:
            vals = arr[..., :3].mean(axis=2).ravel()
            top = 255.0 if np.nanmax(vals) > 1.0 else 1.0
            lo, hi = 0.0, top
        else:
            vals = arr.ravel()
            lo = im.norm.vmin if im.norm.vmin is not None else float(np.nanmin(vals))
            hi = im.norm.vmax if im.norm.vmax is not None else float(np.nanmax(vals))
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            return None
        low, high = _clipped(vals, float(lo), float(hi))
    out = []
    for share, end in ((low, "black"), (high, "white")):
        if share > CLIP_FRACTION:
            out.append(f"{v.name}: {share:.1%} of the image's pixels are clipped at {end}.")
    return out


def _insets(v: AxesView) -> list[Any]:
    """Inset axes holding an image: child axes, or figure axes drawn inside this one."""
    out = [c for c in getattr(v.ax, "child_axes", ()) if c.images]
    pos = v.ax.get_position()
    for other in v.fig.axes:
        if other is v.ax or not other.images:
            continue
        p = other.get_position()
        if p.x0 >= pos.x0 and p.x1 <= pos.x1 and p.y0 >= pos.y0 and p.y1 <= pos.y1 and p.width < pos.width:
            out.append(other)
    return out


@rule(
    "matter_inset_unlabelled",
    part="inset",
    tier=("data", "heuristic"),
    family="microscopy",
    severity="warning",
    blocks_ship=False,
    basis="convention: an inset (FFT, diffraction pattern, enlarged region) says what it shows",
    fix_hint="Label the inset ('FFT', 'SAED', 'boxed region ×4') inside or beside it.",
)
def inset_unlabelled(v: AxesView) -> list[str] | None:
    if not _scope(v):
        return None
    insets = _insets(v)
    if not insets:
        return None
    out = []
    for ins in insets:
        words = [ins.get_title(), ins.get_xlabel(), ins.get_ylabel(), *(t.get_text() for t in ins.texts)]
        if not any(w.strip() for w in words):
            out.append(f"{v.name} has an image inset with no label saying what it shows.")
    return out
