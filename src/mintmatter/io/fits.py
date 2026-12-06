"""Zero-dependency FITS image reader and writer for astronomy cutouts.

Supports standard 2880-byte-blocked FITS primary and ``IMAGE`` extension HDUs with
``BITPIX`` 8, 16, 32, 64, -32, and -64, ``BSCALE``/``BZERO`` linear scaling, and
standard WCS / radio-beam header keywords (``CRVAL1/2``, ``CRPIX1/2``, ``CDELT1/2``,
``CD1_1..CD2_2``, ``PC1_1..PC2_2``, ``CTYPE1/2``, ``BUNIT``, ``BMAJ``, ``BMIN``,
``BPA``, ``OBJECT``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ._errors import fail, where

__all__ = ["AstroImage", "read_fits", "write_fits_image"]

_BLOCK_BYTES = 2880
_CARD_BYTES = 80
_CARDS_PER_BLOCK = _BLOCK_BYTES // _CARD_BYTES

_BITPIX_DTYPE: dict[int, np.dtype[Any]] = {
    8: np.dtype(">u1"),
    16: np.dtype(">i2"),
    32: np.dtype(">i4"),
    64: np.dtype(">i8"),
    -32: np.dtype(">f4"),
    -64: np.dtype(">f8"),
}

_DTYPE_TO_BITPIX: dict[np.dtype[Any], int] = {
    np.dtype("u1"): 8,
    np.dtype("i2"): 16,
    np.dtype("i4"): 32,
    np.dtype("i8"): 64,
    np.dtype("f4"): -32,
    np.dtype("f8"): -64,
}

_WCS_KEYS = (
    "CTYPE1",
    "CTYPE2",
    "CRVAL1",
    "CRVAL2",
    "CRPIX1",
    "CRPIX2",
    "CDELT1",
    "CDELT2",
    "CD1_1",
    "CD1_2",
    "CD2_1",
    "CD2_2",
    "PC1_1",
    "PC1_2",
    "PC2_1",
    "PC2_2",
    "CUNIT1",
    "CUNIT2",
    "CROTA2",
    "RADESYS",
    "EQUINOX",
)


def _set(obj: Any, name: str, value: Any) -> None:
    object.__setattr__(obj, name, value)


def _source(value: Any) -> dict[str, Any]:
    src = dict(value or {})
    src.setdefault("path", None)
    src.setdefault("format", "fits")
    return src


@dataclass(frozen=True, eq=False)
class AstroImage:
    """A 2-D astronomical image read from FITS (or constructed in memory).

    ``data`` is a read-only 2-D NumPy array ``(ny, nx)`` with FITS row-0 at index 0
    (``origin="lower"``). ``pixel_scale_arcsec`` is derived from WCS ``CD`` / ``CDELT``
    keywords when present, and ``beam_arcsec`` is ``(bmaj, bmin, bpa_deg)`` in arcseconds
    and degrees East of North when ``BMAJ`` and ``BMIN`` are present.
    """

    data: np.ndarray
    header: dict[str, Any] = field(default_factory=dict)
    wcs: dict[str, Any] = field(default_factory=dict)
    pixel_scale_arcsec: float | None = None
    unit: str | None = None
    beam_arcsec: tuple[float, float, float] | None = None
    object_name: str | None = None
    source: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        arr = np.array(self.data, copy=True)
        if arr.ndim != 2 or arr.size == 0:
            fail(
                f"AstroImage: data has shape {arr.shape}, expected a non-empty 2-D image (ny, nx).",
                fix_hint="Pass a 2-D astronomical image array or a FITS file containing a 2-D image HDU.",
            )
        arr.flags.writeable = False
        _set(self, "data", arr)
        _set(self, "header", dict(self.header or {}))
        _set(self, "wcs", dict(self.wcs or {}))
        if self.pixel_scale_arcsec is not None:
            px = float(self.pixel_scale_arcsec)
            if not math.isfinite(px) or px <= 0.0:
                fail(
                    f"AstroImage: pixel_scale_arcsec={self.pixel_scale_arcsec!r} must be positive.",
                    fix_hint="Pass pixel_scale_arcsec in arcseconds per pixel (> 0), or None.",
                )
            _set(self, "pixel_scale_arcsec", px)
        if self.beam_arcsec is not None:
            if len(self.beam_arcsec) != 3:
                fail(
                    f"AstroImage: beam_arcsec must be (bmaj, bmin, bpa_deg), got {self.beam_arcsec!r}.",
                    fix_hint="Pass beam_arcsec=(bmaj_arcsec, bmin_arcsec, bpa_deg) or None.",
                )
            bmaj, bmin, bpa = (float(v) for v in self.beam_arcsec)
            if not (math.isfinite(bmaj) and math.isfinite(bmin) and math.isfinite(bpa) and bmaj > 0 and bmin > 0):
                fail(
                    f"AstroImage: invalid beam_arcsec={self.beam_arcsec!r}.",
                    fix_hint="Beam major and minor axes must be positive finite numbers in arcseconds.",
                )
            _set(self, "beam_arcsec", (bmaj, bmin, bpa))
        _set(self, "unit", str(self.unit).strip() if self.unit is not None and str(self.unit).strip() else None)
        _set(
            self,
            "object_name",
            str(self.object_name).strip() if self.object_name is not None and str(self.object_name).strip() else None,
        )
        _set(self, "source", _source(self.source))

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.data.shape[0]), int(self.data.shape[1]))


def _parse_value(raw: str) -> Any:
    """Parse a FITS header card value field (bytes 10..80, before any ``/`` comment)."""
    s = raw.strip()
    if not s:
        return None
    if s[0] == "'":
        # FITS string: single-quoted; doubled single quotes represent a literal quote.
        chars: list[str] = []
        i = 1
        n = len(s)
        while i < n:
            if s[i] == "'":
                if i + 1 < n and s[i + 1] == "'":
                    chars.append("'")
                    i += 2
                    continue
                break
            chars.append(s[i])
            i += 1
        return "".join(chars).rstrip()
    # Non-string value: strip trailing "/ comment".
    val_part = s.split("/", 1)[0].strip()
    if not val_part:
        return None
    if val_part == "T":
        return True
    if val_part == "F":
        return False
    # Integer or float (FITS allows Fortran 'D' exponent).
    try:
        return int(val_part)
    except ValueError:
        pass
    try:
        return float(val_part.replace("D", "E").replace("d", "e"))
    except ValueError:
        return val_part


def _read_header(raw: bytes, offset: int, path: Path) -> tuple[dict[str, Any], int]:
    """Read one FITS HDU header starting at ``offset``; return ``(header_dict, next_offset)``."""
    header: dict[str, Any] = {}
    pos = offset
    total = len(raw)
    found_end = False
    while pos + _BLOCK_BYTES <= total:
        block = raw[pos : pos + _BLOCK_BYTES]
        pos += _BLOCK_BYTES
        for i in range(_CARDS_PER_BLOCK):
            card = block[i * _CARD_BYTES : (i + 1) * _CARD_BYTES]
            try:
                text = card.decode("ascii")
            except UnicodeDecodeError:
                text = card.decode("latin-1")
            key = text[:8].strip()
            if key == "END":
                found_end = True
                break
            if not key or key in ("COMMENT", "HISTORY") or text[8:10] != "= ":
                continue
            header[key] = _parse_value(text[10:])
        if found_end:
            break
    if not found_end:
        fail(
            f"{where(path)}: FITS header is truncated or missing an END card.",
            fix_hint="Verify that the FITS file is complete and not corrupted or truncated.",
            rule="matter_bad_input",
        )
    return header, pos


def _as_finite_float(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _extract_wcs(header: Mapping[str, Any]) -> tuple[dict[str, Any], float | None]:
    """Extract standard WCS keywords and derive ``pixel_scale_arcsec`` (arcsec/pixel)."""
    wcs = {k: header[k] for k in _WCS_KEYS if k in header and header[k] is not None}
    cd11 = _as_finite_float(header.get("CD1_1"))
    cd12 = _as_finite_float(header.get("CD1_2"))
    cd21 = _as_finite_float(header.get("CD2_1"))
    cd22 = _as_finite_float(header.get("CD2_2"))
    cdelt1 = _as_finite_float(header.get("CDELT1"))
    cdelt2 = _as_finite_float(header.get("CDELT2"))

    scale_deg: float | None = None
    if any(v is not None for v in (cd11, cd12, cd21, cd22)):
        c11, c12, c21, c22 = (v or 0.0 for v in (cd11, cd12, cd21, cd22))
        det = abs(c11 * c22 - c12 * c21)
        if det > 0.0:
            scale_deg = math.sqrt(det)
        else:
            norms = [math.hypot(c11, c21), math.hypot(c12, c22)]
            pos_norms = [n for n in norms if n > 0.0]
            if pos_norms:
                scale_deg = sum(pos_norms) / len(pos_norms)
    elif cdelt1 is not None or cdelt2 is not None:
        pc11 = _as_finite_float(header.get("PC1_1"))
        pc12 = _as_finite_float(header.get("PC1_2"))
        pc21 = _as_finite_float(header.get("PC2_1"))
        pc22 = _as_finite_float(header.get("PC2_2"))
        d1 = abs(cdelt1) if cdelt1 is not None else abs(cdelt2 or 0.0)
        d2 = abs(cdelt2) if cdelt2 is not None else d1
        if any(v is not None for v in (pc11, pc12, pc21, pc22)):
            p11 = pc11 if pc11 is not None else 1.0
            p12 = pc12 if pc12 is not None else 0.0
            p21 = pc21 if pc21 is not None else 0.0
            p22 = pc22 if pc22 is not None else 1.0
            det_pc = abs(p11 * p22 - p12 * p21)
            scale_deg = math.sqrt(d1 * d2 * det_pc) if det_pc > 0 else math.sqrt(d1 * d2)
        else:
            scale_deg = math.sqrt(d1 * d2)

    pixel_scale_arcsec = scale_deg * 3600.0 if (scale_deg is not None and scale_deg > 0.0) else None
    return wcs, pixel_scale_arcsec


def _extract_beam(header: Mapping[str, Any]) -> tuple[float, float, float] | None:
    """Extract restoring beam ``(bmaj_arcsec, bmin_arcsec, bpa_deg)`` from FITS header."""
    bmaj_deg = _as_finite_float(header.get("BMAJ"))
    bmin_deg = _as_finite_float(header.get("BMIN"))
    if bmaj_deg is None or bmin_deg is None or bmaj_deg <= 0.0 or bmin_deg <= 0.0:
        return None
    bpa_deg = _as_finite_float(header.get("BPA"))
    return (bmaj_deg * 3600.0, bmin_deg * 3600.0, 0.0 if bpa_deg is None else bpa_deg)


def _hdu_payload_bytes(header: Mapping[str, Any], path: Path) -> tuple[int, tuple[int, ...], int]:
    """Return ``(bitpix, dims_fits_order, data_nbytes)`` for one HDU header."""
    bitpix = header.get("BITPIX")
    naxis = header.get("NAXIS")
    if not isinstance(bitpix, int) or bitpix not in _BITPIX_DTYPE:
        fail(
            f"{where(path)}: unsupported or missing BITPIX={bitpix!r}.",
            fix_hint="FITS image HDUs must declare BITPIX as 8, 16, 32, 64, -32, or -64.",
        )
    if not isinstance(naxis, int) or naxis < 0:
        fail(
            f"{where(path)}: invalid or missing NAXIS={naxis!r}.",
            fix_hint="Verify the FITS header contains a non-negative integer NAXIS keyword.",
        )
    dims: list[int] = []
    for axis in range(1, naxis + 1):
        length = header.get(f"NAXIS{axis}")
        if not isinstance(length, int) or length < 0:
            fail(
                f"{where(path)}: invalid or missing NAXIS{axis}={length!r}.",
                fix_hint="Verify every FITS image axis length NAXIS1..NAXISk is a non-negative integer.",
            )
        dims.append(length)
    pcount = header.get("PCOUNT", 0)
    gcount = header.get("GCOUNT", 1)
    pcount_i = pcount if isinstance(pcount, int) and pcount >= 0 else 0
    gcount_i = gcount if isinstance(gcount, int) and gcount >= 1 else 1
    n_elem = int(math.prod(dims)) if dims else 0
    itemsize = abs(bitpix) // 8
    nbytes = itemsize * gcount_i * (pcount_i + n_elem)
    return bitpix, tuple(dims), nbytes


def _squeeze_to_2d(arr: np.ndarray, path: Path) -> np.ndarray:
    """Convert an N-D FITS array (e.g. ``(1, 1, ny, nx)`` radio cube) to 2-D if possible."""
    if arr.ndim == 2:
        return arr
    squeezed = np.squeeze(arr)
    if squeezed.ndim == 2:
        return squeezed
    fail(
        f"{where(path)}: FITS HDU has shape {arr.shape}; expected a 2-D image.",
        fix_hint="Pass a 2-D FITS image HDU, select another HDU via hdu=, or slice a 2-D plane first.",
    )


def read_fits(path: str | Path, *, hdu: int | None = None) -> AstroImage:
    """Read a standard 2-D image HDU from a FITS file into an :class:`AstroImage`.

    When ``hdu`` is ``None`` (the default), uses the primary HDU if it carries 2-D image
    data (``NAXIS >= 2``); otherwise scans subsequent ``IMAGE`` extension HDUs for the
    first 2-D image.
    """
    p = Path(path)
    if not p.is_file():
        fail(
            f"{p}: no such FITS file.",
            fix_hint=f"Check the path (relative paths start from {Path.cwd()}).",
            rule="matter_file_missing",
        )
    if hdu is not None and (isinstance(hdu, bool) or not isinstance(hdu, int) or hdu < 0):
        fail(
            f"read_fits: hdu={hdu!r} must be a non-negative integer or None.",
            fix_hint="Pass hdu=0 for the primary HDU, hdu=1 for the first extension, or hdu=None.",
        )

    raw = p.read_bytes()
    if len(raw) < _BLOCK_BYTES or not raw.startswith(b"SIMPLE  ="):
        fail(
            f"{where(p)}: file does not begin with a standard FITS primary header ('SIMPLE  =').",
            fix_hint="Pass an uncompressed standard FITS file (.fits/.fit/.fts).",
        )

    pos = 0
    idx = 0
    selected: tuple[int, dict[str, Any], int, tuple[int, ...], bytes] | None = None

    while pos < len(raw):
        if len(raw) - pos < _BLOCK_BYTES:
            fail(
                f"{where(p)}: trailing incomplete FITS block ({len(raw) - pos} bytes) at HDU {idx}.",
                fix_hint="Verify the FITS file is not truncated.",
            )
        header, data_start = _read_header(raw, pos, p)
        if idx == 0 and header.get("SIMPLE") is not True:
            fail(
                f"{where(p)}: FITS primary header has SIMPLE={header.get('SIMPLE')!r} (expected T).",
                fix_hint="Pass a standard FITS file with SIMPLE = T.",
            )
        bitpix, dims, nbytes = _hdu_payload_bytes(header, p)
        padded = ((nbytes + _BLOCK_BYTES - 1) // _BLOCK_BYTES) * _BLOCK_BYTES
        data_end = data_start + nbytes
        if data_start + padded > len(raw):
            fail(
                f"{where(p)}: HDU {idx} data payload is truncated (need {padded} bytes, have {len(raw) - data_start}).",
                fix_hint="Re-download or re-export the FITS file; the binary data section is incomplete.",
            )
        xtension = str(header.get("XTENSION", "")).strip().upper()
        is_image_hdu = idx == 0 or xtension == "IMAGE"

        if hdu is not None:
            if idx == hdu:
                if not is_image_hdu:
                    fail(
                        f"{where(p)}: HDU {idx} has XTENSION={xtension!r}, not an IMAGE HDU.",
                        fix_hint="Pass an image HDU index (hdu=0 or an IMAGE extension).",
                    )
                if not dims or nbytes == 0:
                    fail(
                        f"{where(p)}: HDU {idx} contains no image pixels (NAXIS={len(dims)}).",
                        fix_hint="Pass hdu=None to automatically locate the first image extension.",
                    )
                selected = (idx, header, bitpix, dims, raw[data_start:data_end])
                break
        elif is_image_hdu and len(dims) >= 2 and nbytes > 0:
            selected = (idx, header, bitpix, dims, raw[data_start:data_end])
            break

        pos = data_start + padded
        idx += 1

    if selected is None:
        if hdu is not None:
            fail(
                f"{where(p)}: HDU {hdu} does not exist (file has {idx} HDU(s)).",
                fix_hint=f"Pass hdu= between 0 and {max(idx - 1, 0)}, or hdu=None.",
            )
        fail(
            f"{where(p)}: no 2-D image HDU found in FITS file.",
            fix_hint="Pass a FITS file containing a 2-D primary or IMAGE extension HDU.",
        )

    hdu_idx, header, bitpix, dims, payload = selected
    # FITS stores NAXIS1 fastest (columns), NAXIS2 next (rows), so NumPy shape is reversed.
    np_shape = tuple(reversed(dims))
    raw_arr = np.frombuffer(payload, dtype=_BITPIX_DTYPE[bitpix]).reshape(np_shape)

    bscale = _as_finite_float(header.get("BSCALE"))
    bzero = _as_finite_float(header.get("BZERO"))
    scale = 1.0 if bscale is None else bscale
    zero = 0.0 if bzero is None else bzero
    if scale != 1.0 or zero != 0.0:
        arr = raw_arr.astype(np.float64) * scale + zero
    else:
        arr = raw_arr.astype(raw_arr.dtype.newbyteorder("="))

    arr_2d = _squeeze_to_2d(arr, p)
    wcs, px_scale = _extract_wcs(header)
    beam = _extract_beam(header)
    unit = header.get("BUNIT")
    obj_name = header.get("OBJECT")

    return AstroImage(
        data=arr_2d,
        header=header,
        wcs=wcs,
        pixel_scale_arcsec=px_scale,
        unit=str(unit) if unit is not None else None,
        beam_arcsec=beam,
        object_name=str(obj_name) if obj_name is not None else None,
        source={"path": str(p), "format": "fits", "hdu": hdu_idx, "bitpix": bitpix},
    )


def _format_card(key: str, value: Any) -> bytes:
    """Format one 80-byte ASCII FITS header card."""
    k = key.upper().strip()
    if len(k) > 8:
        fail(
            f"write_fits_image: FITS header keyword {key!r} exceeds 8 characters.",
            fix_hint="Use standard FITS keywords of at most 8 ASCII characters.",
        )
    if isinstance(value, bool):
        val_str = f"{'T' if value else 'F':>20}"
    elif isinstance(value, (int, np.integer)):
        val_str = f"{int(value):>20d}"
    elif isinstance(value, (float, np.floating)):
        v = float(value)
        if not math.isfinite(v):
            fail(
                f"write_fits_image: header keyword {k!r} has non-finite value {value!r}.",
                fix_hint="Pass finite numeric header values.",
            )
        val_str = f"{v:>20.12G}"
    elif isinstance(value, str):
        escaped = value.replace("'", "''")
        # FITS recommends minimum 8-char quoted string field
        padded_s = f"{escaped:<8}" if len(escaped) < 8 else escaped
        val_str = f"'{padded_s}'"
    else:
        fail(
            f"write_fits_image: unsupported header value type {type(value).__name__} for {k!r}.",
            fix_hint="Use bool, int, float, or str values in FITS header dictionaries.",
        )
    card = f"{k:<8}= {val_str}"
    if len(card) > _CARD_BYTES:
        card = card[:_CARD_BYTES]
    return card.ljust(_CARD_BYTES).encode("ascii", errors="replace")


def write_fits_image(
    path: str | Path,
    data: np.ndarray,
    *,
    header: Mapping[str, Any] | None = None,
    bitpix: int | None = None,
    bscale: float | None = None,
    bzero: float | None = None,
) -> Path:
    """Write a 2-D NumPy array and optional header keywords to a standard FITS file.

    Supports ``BITPIX`` 8, 16, 32, 64, -32, and -64 (inferred from ``data.dtype`` when
    ``bitpix`` is ``None``). If ``bscale`` or ``bzero`` is given, ``data`` is assumed to
    hold physical values and is inverse-transformed ``(data - bzero) / bscale`` before
    packing into the integer/float FITS payload.
    """
    arr = np.asarray(data)
    if arr.ndim != 2 or arr.size == 0:
        fail(
            f"write_fits_image: data has shape {arr.shape}, expected a non-empty 2-D array.",
            fix_hint="Pass a 2-D NumPy array (ny, nx).",
        )
    if bitpix is None:
        native = arr.dtype.newbyteorder("=")
        bp = _DTYPE_TO_BITPIX.get(native)
        if bp is None:
            bp = -64
    else:
        if bitpix not in _BITPIX_DTYPE:
            fail(
                f"write_fits_image: unsupported bitpix={bitpix!r}.",
                fix_hint="Use one of 8, 16, 32, 64, -32, -64.",
            )
        bp = int(bitpix)

    target_dtype = _BITPIX_DTYPE[bp]
    scale = 1.0 if bscale is None else float(bscale)
    zero = 0.0 if bzero is None else float(bzero)
    if not (math.isfinite(scale) and scale != 0.0 and math.isfinite(zero)):
        fail(
            f"write_fits_image: invalid bscale={scale!r} or bzero={zero!r}.",
            fix_hint="Pass a finite non-zero bscale and finite bzero.",
        )

    if bscale is not None or bzero is not None:
        stored = (arr.astype(np.float64) - zero) / scale
        if bp > 0:
            stored = np.rint(stored)
        payload_arr = np.ascontiguousarray(stored, dtype=target_dtype)
    else:
        payload_arr = np.ascontiguousarray(arr, dtype=target_dtype)

    ny, nx = arr.shape
    reserved = {"SIMPLE", "BITPIX", "NAXIS", "NAXIS1", "NAXIS2", "BSCALE", "BZERO", "END"}
    cards: list[bytes] = [
        _format_card("SIMPLE", True),
        _format_card("BITPIX", bp),
        _format_card("NAXIS", 2),
        _format_card("NAXIS1", nx),
        _format_card("NAXIS2", ny),
    ]
    if bscale is not None:
        cards.append(_format_card("BSCALE", scale))
    if bzero is not None:
        cards.append(_format_card("BZERO", zero))
    for k, v in (header or {}).items():
        if v is None or k.upper().strip() in reserved:
            continue
        cards.append(_format_card(k, v))
    cards.append(b"END".ljust(_CARD_BYTES))

    header_bytes = b"".join(cards)
    rem_h = len(header_bytes) % _BLOCK_BYTES
    if rem_h:
        header_bytes += b" " * (_BLOCK_BYTES - rem_h)

    data_bytes = payload_arr.tobytes()
    rem_d = len(data_bytes) % _BLOCK_BYTES
    if rem_d:
        data_bytes += b"\x00" * (_BLOCK_BYTES - rem_d)

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(header_bytes + data_bytes)
    return out
