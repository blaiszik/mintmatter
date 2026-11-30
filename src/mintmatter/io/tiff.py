"""TIFF micrographs via Pillow, with the pixel size read from the file, never guessed.

Calibration sources, in order: ImageJ metadata (``ImageJ=`` description with ``unit=``, plus
the X resolution as pixels per unit), then the TIFF resolution tags when ResolutionUnit is inch
or centimetre. A resolution of 1000 dpi or less, or a standard print value (1200, 2400, 4800 dpi),
is a print setting rather than a calibration and gives ``nm_per_px=None``. Vendor tags (FEI/
Thermo, Zeiss, Gatan) are not read.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ._errors import fail, where
from .datasets import Image

_NM_PER_UNIT = {
    "nm": 1.0, "nanometer": 1.0, "nanometers": 1.0, "µm": 1e3, "μm": 1e3, "um": 1e3,
    "micron": 1e3, "microns": 1e3, "micrometer": 1e3, "mm": 1e6, "cm": 1e7, "m": 1e9,
    "å": 0.1, "a": 0.1, "angstrom": 0.1, "pm": 1e-3, "inch": 2.54e7,
}
_PRINT_DPI = {1200.0, 2400.0, 4800.0}


def _imagej(desc: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in desc.splitlines():
        key, sep, value = line.partition("=")
        if sep:
            out[key.strip()] = value.strip()
    return out


def _unit_nm(unit: str) -> float | None:
    u = unit.replace("\\u00B5", "µ").replace("\\u00b5", "µ").strip().lower()
    return _NM_PER_UNIT.get(u)


def read_tiff(path: str | Path, *, frame: int = 0) -> Image:
    """Read one frame of a TIFF into :class:`Image` with ``nm_per_px`` from its metadata."""
    from PIL import Image as PILImage
    from PIL import UnidentifiedImageError

    path = Path(path)
    try:
        im = PILImage.open(path)
    except (UnidentifiedImageError, OSError) as exc:
        fail(f"{where(path)}: cannot open as an image ({exc}).",
             fix_hint="Pass an uncompressed or LZW TIFF; re-save it from the instrument software.")
    with im:
        n_frames = int(getattr(im, "n_frames", 1))
        if not 0 <= frame < n_frames:
            fail(f"{where(path)}: frame {frame} out of range ({n_frames} frames).",
                 fix_hint=f"Pass frame= between 0 and {n_frames - 1}.")
        im.seek(frame)
        data = np.asarray(im)
        tags = getattr(im, "tag_v2", {})
        desc = tags.get(270, "") or ""
        if isinstance(desc, bytes):
            desc = desc.decode("latin-1")
        xres, yres, unit_code = tags.get(282), tags.get(283), int(tags.get(296, 2) or 2)
        mode = im.mode
    meta: dict[str, Any] = {"n_frames": n_frames, "frame": frame, "mode": mode,
                            "dtype": str(data.dtype), "description": desc[:2000],
                            "calibration": None}
    nm_x = nm_y = None
    xr = float(xres) if xres else None
    yr = float(yres) if yres else xr
    if desc.startswith("ImageJ="):
        ij = _imagej(desc)
        meta["imagej"] = ij
        per = _unit_nm(ij.get("unit", ""))
        if per is not None and xr:
            nm_x, nm_y = per / xr, per / (yr or xr)
            meta["calibration"] = "imagej"
    if nm_x is None and xr and unit_code in (2, 3):
        dpi = xr if unit_code == 2 else xr * 2.54
        meta["dpi"] = dpi
        if dpi > 1000.0 and round(dpi, 3) not in _PRINT_DPI:
            per = 2.54e7 if unit_code == 2 else 1e7
            nm_x, nm_y = per / xr, per / (yr or xr)
            meta["calibration"] = "resolution_tags"
    if nm_y is not None and nm_x is not None and abs(nm_y - nm_x) > 1e-6 * nm_x:
        meta["nm_per_px_y"] = nm_y
    return Image(data=data, nm_per_px=nm_x, meta=meta,
                 source={"path": str(path), "format": "tiff"})
