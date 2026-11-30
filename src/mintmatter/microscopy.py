"""Microscopy image panel (HRTEM / STEM / SEM / AFM / STM): ``matter.micrograph``.

The pixel size is required (from ``nm_per_px=`` or the file's calibration); the scale bar,
field of view and, when an FFT inset or a caliper is requested, the lattice d-spacing are
computed from it and from the image itself.
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle
from mintfig._explain.core import PT_TO_MM

from ._core import (
    QUANTITY_LABELS,
    Fact,
    MatterCtx,
    as_2d,
    as_float,
    as_range,
    check_supplied,
    fail,
    from_jsonable,
    matter_kind,
    matter_panel,
    to_jsonable,
)
from ._style import NM_PER_UNIT, nice_number
from ._style import text_arg as _text_arg
from ._text import chem

__all__ = ["micrograph"]

QUANTITY_LABELS.update(
    {
        "field_of_view": "Field of view",
        "scale_bar": "Scale bar",
        "caliper_length": "Caliper length",
        "pixel_size": "Pixel size",
    }
)

_BANNED_CMAPS = frozenset({"jet", "rainbow", "hsv", "gist_rainbow", "nipy_spectral", "turbo", "gist_ncar"})
_NM_PER_UNIT = NM_PER_UNIT  # shared with eds.py through _style
_RASTER = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"}
_INSET_MIN_MM = 32.0  # image width below which the FFT / zoom inset is dropped
_D_TOL = 0.05  # supplied d-spacing or caliper length against the measured one
_FFT_MIN_PERIODS = 3.0  # a lattice must repeat this often across the field to count
_FFT_MIN_CONTRAST = 25.0  # spot power over the median power of the searched ring
_FFT_SPOT_FRAC = 0.15  # a spot counts when it holds this share of the strongest spot's power


def _read_raster(value: Any) -> np.ndarray:
    from PIL import Image as PILImage
    from PIL import UnidentifiedImageError

    try:
        with PILImage.open(value) as im:
            return np.asarray(im.convert("L"))
    except (UnidentifiedImageError, OSError) as exc:
        fail(f"cannot read {str(value)!r} as an image ({exc}).", "Pass a TIFF, PNG or JPEG file, or a 2-D array.")


def _expand_image(value: Any) -> dict[str, Any]:
    """Arguments for :func:`micrograph` from an ``Image`` or an image file (C11)."""
    from ._core import load_dataset
    from .io import Image as ImageData

    if isinstance(value, (str, os.PathLike)) and Path(value).suffix.lower() in _RASTER:
        return {"image": _read_raster(value)}
    img = load_dataset(value, ImageData, "image")
    out: dict[str, Any] = {"image": np.asarray(img.data)}
    if img.nm_per_px is not None:
        out["nm_per_px"] = img.nm_per_px
    return out


def _lut_index(arr: np.ndarray, n: int = 256) -> np.ndarray:
    """The colour-map entry each pixel is drawn with (the image is drawn through a LUT)."""
    a = np.asarray(arr, float)
    lo, hi = float(np.min(a)), float(np.max(a))
    norm = np.clip((a - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
    return np.minimum((norm * n).astype(int), n - 1)


def _compact(arr: np.ndarray) -> np.ndarray:
    """A float64 image as float32 when every pixel is drawn with the same colour-map entry
    (so the figure is unchanged and the stored spec is half the size); else as given."""
    if arr.dtype != np.float64 or arr.ndim != 2 or not np.isfinite(arr).all():
        return arr
    small = arr.astype(np.float32)
    return small if np.array_equal(_lut_index(arr), _lut_index(small)) else arr


_INT_TYPES = (np.uint8, np.int8, np.uint16, np.int16, np.uint32, np.int32)


def _natural_width(value: Any) -> Any:
    """``value`` (an image as passed) at the narrowest integer type that holds it exactly, when
    every pixel is a whole number (8/16-bit detector data, counts, an int64 array or nested
    lists of ints); anything else unchanged. Non-integer floats are never down-cast: float32
    moves a few rendered pixels by one colour-map level."""
    if isinstance(value, (str, bytes, os.PathLike, Mapping)) or value is None:
        return value
    try:
        arr = np.asarray(value)
    except (TypeError, ValueError):
        return value
    if arr.dtype.kind not in "biuf" or arr.size == 0:
        return value
    if arr.dtype.kind == "f" and not (np.isfinite(arr).all() and np.array_equal(arr, np.round(arr))):
        return value
    lo, hi = float(arr.min()), float(arr.max())
    for t in _INT_TYPES:
        info = np.iinfo(t)
        if info.min <= lo and hi <= info.max:
            return arr if arr.dtype == t else arr.astype(t)
    return value


def _compact_spec(recorded: dict[str, Any], panel: Any) -> dict[str, Any]:
    """``matter_kind(spec=...)``: the recorded image at its natural integer width (lossless,
    see :func:`_natural_width`), so an 8-bit image costs one byte per pixel in the spec."""
    if "image" in recorded:
        img = from_jsonable(recorded["image"])
        small = _natural_width(img)
        if small is not img:
            recorded["image"] = to_jsonable(small)
    return recorded


def _level(v: float) -> str:
    return f"{v:.4g}".replace("-", "\N{MINUS SIGN}")


def _pct(share: float) -> str:
    return "0%" if share == 0 else ("<0.1%" if share < 0.001 else f"{100 * share:.1f}%")


def _grey(value: Any) -> np.ndarray:
    if isinstance(value, (str, os.PathLike)):
        if Path(value).suffix.lower() in _RASTER:
            return _read_raster(value).astype(float)
        from ._core import load_dataset
        from .io import Image as ImageData

        value = load_dataset(value, ImageData, "image").data
    if isinstance(value, (bytes, dict)) or np.isscalar(value) or value is None:
        fail(f"image must be a 2-D array or an image file, got {type(value).__name__}.",
             "Pass image= as a 2-D array, an mm.Image, or a TIFF/PNG path.")  # fmt: skip
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        fail("image contains values that are not numbers.", "Pass a 2-D array of intensities.")
    if arr.ndim == 3 and arr.shape[-1] in (3, 4):
        arr = arr[..., :3] @ np.array([0.2126, 0.7152, 0.0722])
    return as_2d(arr, "image", min_shape=(8, 8))


_nice = nice_number


def _fft_spot(arr: np.ndarray, px_nm: float) -> dict[str, Any] | None:
    """Lowest-order lattice spot of the Hann-windowed, 2× zero-padded FFT (sub-pixel, parabolic)."""
    h, w = arr.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    big_h, big_w = 2 * h, 2 * w
    power = np.abs(np.fft.fftshift(np.fft.fft2((arr - arr.mean()) * win, s=(big_h, big_w)))) ** 2
    fy = (np.arange(big_h) - big_h // 2) / (big_h * px_nm)
    fx = (np.arange(big_w) - big_w // 2) / (big_w * px_nm)
    rad = np.hypot(fx[None, :], fy[:, None])
    ring = (rad >= _FFT_MIN_PERIODS / (min(h, w) * px_nm)) & (rad <= 0.45 / px_nm)
    if not ring.any():
        return None
    masked = np.where(ring, power, 0.0)
    top = float(masked.max())
    floor = max(float(np.median(power[ring])), 1e-300)
    if top / floor < _FFT_MIN_CONTRAST:
        return None
    # The lattice spacing is the lowest-order spot: of the local maxima holding at least
    # _FFT_SPOT_FRAC of the strongest spot's power, the one nearest the centre. (The
    # strongest spot can be a higher order, e.g. (110) of a square lattice.)
    peak = masked >= _FFT_SPOT_FRAC * top
    for sy in (-1, 0, 1):
        for sx in (-1, 0, 1):
            if sy or sx:
                peak &= masked >= np.roll(np.roll(masked, sy, axis=0), sx, axis=1)
    py, px_ = np.nonzero(peak)
    k = int(np.argmin(rad[py, px_]))
    iy, ix = int(py[k]), int(px_[k])
    contrast = float(power[iy, ix] / floor)

    def _sub(c: float, lo: float, hi: float) -> float:
        lo, c, hi = (math.log(max(v, 1e-300)) for v in (lo, c, hi))
        den = lo - 2 * c + hi
        return 0.0 if den == 0 else 0.5 * (lo - hi) / den

    dy = _sub(power[iy, ix], power[iy - 1, ix], power[(iy + 1) % big_h, ix])
    dx = _sub(power[iy, ix], power[iy, ix - 1], power[iy, (ix + 1) % big_w])
    f_y = (iy + dy - big_h // 2) / (big_h * px_nm)
    f_x = (ix + dx - big_w // 2) / (big_w * px_nm)
    freq = math.hypot(f_x, f_y)
    return {"d_nm": 1.0 / freq, "freq": freq, "angle_deg": math.degrees(math.atan2(-f_y, f_x)) % 180.0,
            "contrast": contrast, "power": power, "radius_px": math.hypot(iy - big_h // 2, ix - big_w // 2)}  # fmt: skip


_LABEL_RE = re.compile(
    r"(?:(?P<n>\d+)\s*[×x]\s*)?(?P<sym>[A-Za-zλΛ][\w₀-₉]*)?[^=≈]*[=≈]\s*(?P<v>\d+(?:\.\d+)?)\s*(?P<u>nm|Å|pm|µm|μm|um)\b"
)


def _example_micrograph() -> dict[str, Any]:
    """Synthetic [001] HRTEM of a cubic perovskite: 6.29 Å columns rotated 11°, Gaussian noise."""
    rng = np.random.default_rng(7)
    n, px = 128, 0.032
    yy, xx = np.mgrid[0:n, 0:n]
    th = math.radians(11.0)
    u = (xx - n / 2) * math.cos(th) + (yy - n / 2) * math.sin(th)
    v = -(xx - n / 2) * math.sin(th) + (yy - n / 2) * math.cos(th)
    d_px = 0.629 / px
    pb = (0.5 + 0.5 * np.cos(2 * np.pi * u / d_px)) * (0.5 + 0.5 * np.cos(2 * np.pi * v / d_px))
    cs = (0.5 - 0.5 * np.cos(2 * np.pi * u / d_px)) * (0.5 - 0.5 * np.cos(2 * np.pi * v / d_px))
    img = np.clip(0.14 + 0.72 * pb**1.35 + 0.34 * cs**1.5 + rng.normal(0.0, 0.03, (n, n)), 0.0, 1.0)
    x0, y0 = 14.0, 30.0
    return {
        "image": np.round(img * 255).astype(int).tolist(),
        "nm_per_px": px,
        "scalebar_nm": 1.0,
        "fft_inset": True,
        "fft_label": "FFT [001]",
        "d_spacing": ((x0, y0), (x0 + 3 * d_px * math.cos(th), y0 + 3 * d_px * math.sin(th)), "3×d_100 = 1.89 nm"),
        "title": "HRTEM resolves the 6.29 Å (100) fringes of a single crystal",
    }


@matter_kind("micrograph", positional=("image",), example=_example_micrograph, expand=_expand_image,
             spec=_compact_spec)
def micrograph(
    image: np.ndarray | str | Path,
    *,
    nm_per_px: float | None = None,
    scalebar_nm: float | None = 2.0,
    scalebar_unit: str = "nm",
    cmap: str = "gray",
    fft_inset: bool = False,
    fft_label: str = "FFT",
    d_spacing: tuple[tuple[float, float], tuple[float, float], str] | None = None,
    zoom_box: tuple[int, int, int, int] | None = None,
    title: str | None = None,
    height_mm: float = 66.0,
    phase: str | None = None,
    hkl: str | Sequence[int] | None = None,
    contrast_limits: tuple[float, float] | None = None,
) -> Any:
    """Calibrated micrograph with a scale bar; optional FFT inset, d-spacing caliper, zoom inset.

    ``image`` is a 2-D array (colour images are reduced to luminance), an ``mm.Image``, or a
    file (TIFF calibrations are read). ``nm_per_px`` is required unless the file states it.
    The scale bar is ``scalebar_nm`` nanometres, labelled in ``scalebar_unit`` (None picks a
    1-2-5 length near a fifth of the field). With ``fft_inset`` or ``d_spacing``, the
    d-spacing of the lowest-order FFT spot is measured; a number in the caliper label
    ("3×d_100 = 1.89 nm") is kept as supplied and checked against the caliper length and,
    for a d label, against the FFT. Rainbow colour maps are refused. ``phase`` and ``hkl``
    (``"(100)"`` or ``(1, 0, 0)``) name the lattice planes the measured d-spacing belongs to.
    Grey levels map linearly from the image minimum to its maximum, or between
    ``contrast_limits=(low, high)`` (values beyond them saturate); the measure note and the
    caption state the mapping and the share of pixels at either end.
    """
    if not isinstance(cmap, str) or cmap.lower() in _BANNED_CMAPS:
        fail(f"colormap {cmap!r} is banned for micrographs (not perceptually uniform).",
             "Use 'gray', 'viridis', 'cividis', 'inferno' or 'magma'.", rule="matter_banned_colormap")  # fmt: skip
    from matplotlib import colormaps

    if cmap not in colormaps:
        fail(f"cmap={cmap!r} is not a Matplotlib colormap.", "Use 'gray', 'viridis', 'cividis', 'inferno' or 'magma'.")
    arr = _grey(image)
    if nm_per_px is None:
        fail("the image has no pixel calibration, so no scale bar can be drawn.",
             "Pass nm_per_px= (the pixel size in nm, from the instrument), or a TIFF whose metadata states it.",
             rule="matter_uncalibrated")  # fmt: skip
    px = as_float(nm_per_px, "nm_per_px", positive=True)
    unit = _text_arg(scalebar_unit, "scalebar_unit")
    if unit not in _NM_PER_UNIT:
        fail(f"scalebar_unit={unit!r} is not a length unit.", f"Use one of: {', '.join(_NM_PER_UNIT)}.")
    for flag, name in ((fft_inset, "fft_inset"),):
        if not isinstance(flag, (bool, np.bool_)):
            fail(f"{name} must be True or False.", f"Pass {name}=True or False.")
    fft_label = _text_arg(fft_label, "fft_label")
    if phase is not None:
        phase = _text_arg(phase, "phase").strip()
    if hkl is not None:
        if isinstance(hkl, str):
            hkl = _text_arg(hkl, "hkl").strip()
        elif isinstance(hkl, Sequence) and len(hkl) == 3:
            hkl = "(" + "".join(str(int(as_float(v, "hkl index"))) for v in hkl) + ")"
        else:
            fail("hkl must be text such as '(100)' or three Miller indices.", "Pass hkl='(100)' or hkl=(1, 0, 0).")
    if title is not None:
        _text_arg(title, "title")
    height = as_float(height_mm, "height_mm", positive=True)
    h, w = arr.shape
    fov_w, fov_h = w * px, h * px
    bar_nm = as_float(scalebar_nm, "scalebar_nm", positive=True) if scalebar_nm is not None else _nice(0.2 * fov_w)
    bar_px = bar_nm / px
    if not (0.03 * w <= bar_px <= 0.7 * w):
        fail(f"a {bar_nm:g} nm scale bar is {bar_px:.0f} px on a {w} px wide image ({100 * bar_px / w:.0f}% of the field).",
             f"Use scalebar_nm={_nice(0.2 * fov_w):g} (about a fifth of the {fov_w:.3g} nm field), or scalebar_nm=None.")  # fmt: skip
    bar_val = bar_nm / _NM_PER_UNIT[unit]
    bar_text = f"{bar_val:g} {unit}"

    cal = None
    if d_spacing is not None:
        if isinstance(d_spacing, (str, bytes)) or not isinstance(d_spacing, Sequence) or len(d_spacing) != 3:
            fail("d_spacing must be ((x0, y0), (x1, y1), label) in pixels.", "Pass d_spacing=((36, 74), (115, 59), 'd = 0.63 nm').")
        ends = []
        for k in (0, 1):
            pt = d_spacing[k]
            if isinstance(pt, (str, bytes)) or not isinstance(pt, Sequence) or len(pt) != 2:
                fail(f"d_spacing end {k} must be an (x, y) pixel position.", "Pass d_spacing=((x0, y0), (x1, y1), label).")
            x_, y_ = as_float(pt[0], "d_spacing x"), as_float(pt[1], "d_spacing y")
            if not (0 <= x_ <= w and 0 <= y_ <= h):
                fail(f"d_spacing end ({x_:g}, {y_:g}) lies outside the {w}×{h} px image.", "Pass pixel positions inside the image.")
            ends.append((x_, y_))
        cal = (ends[0], ends[1], _text_arg(d_spacing[2], "d_spacing label"))
    zb = None
    if zoom_box is not None:
        if isinstance(zoom_box, (str, bytes)) or not isinstance(zoom_box, Sequence) or len(zoom_box) != 4:
            fail("zoom_box must be (x, y, width, height) in pixels.", "Pass zoom_box=(40, 40, 32, 32).")
        zx, zy, zw, zh = (int(as_float(v, "zoom_box")) for v in zoom_box)
        if zw < 4 or zh < 4 or zx < 0 or zy < 0 or zx + zw > w or zy + zh > h:
            fail(f"zoom_box={tuple(zoom_box)} does not fit the {w}×{h} px image.", "Pass a box of at least 4 px inside the image.")
        zb = (zx, zy, zw, zh)

    fact_list = [
        Fact("field_of_view", f"{fov_w:.3g} × {fov_h:.3g} nm",
             text=f"Field of view: {fov_w:.3g} × {fov_h:.3g} nm ({w} × {h} px at {px:.4g} nm per px)"),
        Fact("scale_bar", bar_val, unit, text=f"Scale bar: {bar_text} = {bar_px:.1f} px"),
    ]  # fmt: skip
    issues: list[dict[str, Any]] = []
    spot = _fft_spot(arr, px) if (fft_inset or cal is not None) else None
    d_fact = None
    if spot is not None:
        planes = " ".join(t for t in (phase, hkl) if t)
        d_fact = Fact("d_spacing", round(spot["d_nm"], 4), "nm",
                      item=f"{planes} (lowest-order FFT spot)" if planes else "lowest-order FFT spot",
                      method=f"2D FFT of the image (Hann window, 2× padding), {spot['freq']:.3f} nm⁻¹ at {spot['angle_deg']:.0f}°")  # fmt: skip
        fact_list.append(d_fact)
    elif fft_inset or cal is not None:
        fact_list.append(Fact("d_spacing", "none", text="No lattice spot found in the FFT (no periodic contrast above the noise)"))
    cal_len = None
    if cal is not None:
        (x0, y0), (x1, y1), lbl = cal
        cal_len = math.hypot(x1 - x0, y1 - y0) * px
        cal_fact = Fact("caliper_length", round(cal_len, 4), "nm", method="caliper end points × pixel size")
        fact_list.append(cal_fact)
        mt = _LABEL_RE.search(chem(lbl, "plain"))
        if mt:
            typed_nm = float(mt.group("v")) * _NM_PER_UNIT[mt.group("u").replace("um", "µm")]
            mult = int(mt.group("n") or 1)
            supplied, issue = check_supplied(cal_fact, round(typed_nm, 4), rel_tol=_D_TOL)
            fact_list.append(supplied)
            if issue is not None:
                issues.append(issue)
            sym = (mt.group("sym") or "").lower()
            if d_fact is not None and sym.startswith("d"):
                supplied, issue = check_supplied(d_fact, round(typed_nm / mult, 4), rel_tol=_D_TOL)
                fact_list.append(supplied)
                if issue is not None:
                    issues.append(issue)

    if contrast_limits is not None:
        lo, hi = as_range(contrast_limits, "contrast_limits")
        scaling = f"linear from {_level(lo)} to {_level(hi)} (limits given)"
    else:
        lo, hi = float(np.min(arr)), float(np.max(arr))
        scaling = f"linear from the image minimum ({_level(lo)}) to maximum ({_level(hi)})"
    norm = np.clip((arr - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
    frac_lo, frac_hi = float(np.mean(arr <= lo)), float(np.mean(arr >= hi))

    def _draw(ax: Axes, m: MatterCtx) -> None:
        from matplotlib import colormaps

        cm = colormaps[cmap]
        ax.set_facecolor(m.theme.background)
        # Drawn as RGB: the grey levels are the image, not a scalar map needing a colour bar.
        ax.imshow(cm(norm)[..., :3], origin="upper", interpolation="bicubic", aspect="equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(m.theme.axis)
            sp.set_linewidth(max(m.theme.axis_lw, m.min_lw))
        ax.apply_aspect()
        w_mm, _h_mm = m.axes_mm(ax)
        px_per_mm = w / max(w_mm, 1e-6)
        line_mm = m.annot_pt * PT_TO_MM * 1.2

        # Scale bar, lower left, on a dark backing sized to the bar and its label.
        pad = 1.4 * px_per_mm
        bar_lw = m.lw(2.4)
        txt_w = m.text_mm(bar_text, m.annot_pt, "bold") * px_per_mm
        back_w = max(bar_px, txt_w) + 2 * 0.8 * px_per_mm
        back_h = (line_mm + 0.6 + bar_lw * PT_TO_MM + 1.6) * px_per_mm
        x_b, y_b = pad, h - pad
        ax.add_patch(Rectangle((x_b, y_b - back_h), back_w, back_h, facecolor="#000000", edgecolor="none", alpha=0.58, zorder=5))
        cx = x_b + back_w / 2
        y_bar = y_b - 0.8 * px_per_mm - bar_lw * PT_TO_MM * px_per_mm / 2
        ax.plot([cx - bar_px / 2, cx + bar_px / 2], [y_bar, y_bar], color="#FFFFFF", lw=bar_lw, solid_capstyle="butt", zorder=6)
        # Flag the bar only when it was drawn inside the image.
        ax._mintfig_has_scalebar = bool(0.0 <= cx - bar_px / 2 and cx + bar_px / 2 <= w and 0.0 <= y_bar <= h)  # type: ignore[attr-defined]
        t = ax.text(cx, y_bar - (bar_lw * PT_TO_MM / 2 + 0.5) * px_per_mm, bar_text, ha="center", va="bottom",
                    fontsize=m.annot_pt, fontweight="bold", color="#FFFFFF", zorder=7)  # fmt: skip
        t._mintfig_scalebar = True  # type: ignore[attr-defined]

        if cal is not None:
            (x0, y0), (x1, y1), lbl = cal
            col = "#4FE3B8" if cmap in ("gray", "grey", "Greys_r") else "#FFFFFF"
            ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                        arrowprops={"arrowstyle": "<->", "color": col, "lw": m.lw(1.2), "shrinkA": 0, "shrinkB": 0}, zorder=7)  # fmt: skip
            td = ax.text(0.5 * (x0 + x1), min(y0, y1) - 1.0 * px_per_mm, m.chem(lbl), ha="center", va="bottom",
                         fontsize=m.annot_pt, fontweight="bold", color=col, zorder=8,
                         bbox={"boxstyle": "round,pad=0.18", "facecolor": "#0B0E11", "edgecolor": "none", "alpha": 0.78})  # fmt: skip
            td._mintfig_scalebar = True  # type: ignore[attr-defined]

        if w_mm < _INSET_MIN_MM:
            return  # an inset this small is unreadable; the facts still state the FFT result
        if fft_inset and spot is not None:
            p = spot["power"]
            ch, cw = p.shape[0] // 2, p.shape[1] // 2
            r = int(max(2.2 * spot["radius_px"], 10))
            crop = np.log1p(p[max(ch - r, 0) : ch + r, max(cw - r, 0) : cw + r] / np.median(p))
            ins = ax.inset_axes([0.64, 0.62, 0.34, 0.36])
            ins.imshow(crop, cmap="inferno", origin="upper", interpolation="bilinear", aspect="equal")
            _inset_frame(ins, m, "#FFFFFF")
            tf = ins.text(0.06, 0.94, m.chem(fft_label), transform=ins.transAxes, ha="left", va="top", fontsize=m.annot_pt,
                          fontweight="bold", color="#FFFFFF", zorder=8)  # fmt: skip
            tf._mintfig_scalebar = True  # type: ignore[attr-defined]
        elif zb is not None:
            zx, zy, zw, zh = zb
            col = "#4FE3B8"
            ax.add_patch(Rectangle((zx, zy), zw, zh, facecolor="none", edgecolor=col, linewidth=m.lw(1.0), zorder=6))
            ins = ax.inset_axes([0.64, 0.62, 0.34, 0.36])
            ins.imshow(cm(norm[zy : zy + zh, zx : zx + zw])[..., :3], origin="upper", interpolation="bicubic")
            _inset_frame(ins, m, col)

    insets = []
    if fft_inset:
        insets.append("inset: FFT power (log)")
    elif zb is not None:
        insets.append("inset: boxed region enlarged")
    contrast = f"grey levels {scaling}; {_pct(frac_lo)} of pixels at the low end, {_pct(frac_hi)} at the high end"
    note = (f"scale bar {bar_text}" + (f"; caliper: {chem(cal[2], 'unicode')}" if cal else "")
            + "".join(f"; {s}" for s in insets) + f"; {contrast}")  # fmt: skip
    data = {
        "image": _compact(arr),
        "nm_per_px": px,
        "fov_nm": (fov_w, fov_h),
        "scalebar_nm": bar_nm,
        "scalebar_px": bar_px,
        "scalebar_unit": unit,
        "cmap": cmap,
        # The bar is drawn whenever the panel builds (its length was checked to fit the
        # field above); the axes flag is set from the drawn bar.
        "has_scalebar": bool(0.03 * w <= bar_px <= 0.7 * w),
        "d_spacing_nm": spot["d_nm"] if spot else None,
        "fft_inset": bool(fft_inset),
        "fft_label": fft_label,
        "phase": phase,
        "hkl": hkl,
        "fft_contrast": spot["contrast"] if spot else None,
        "caliper_nm": cal_len,
        "contrast_limits": (lo, hi),
        "contrast_scaling": scaling,
        "fraction_low": frac_lo,
        "fraction_high": frac_hi,
    }
    return matter_panel(
        "micrograph",
        _draw,
        title=title or "Micrograph",
        height_mm=height,
        describe=f"Calibrated micrograph, {w} × {h} px at {px:.4g} nm per px ({bar_text} scale bar)",
        facts=fact_list,
        measure_note=note,
        data=data,
        issues=issues,
    )


def _inset_frame(ins: Axes, m: MatterCtx, colour: str) -> None:
    ins.set_xticks([])
    ins.set_yticks([])
    for sp in ins.spines.values():
        sp.set_color(colour)
        sp.set_linewidth(m.lw(0.8))
