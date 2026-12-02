"""Bidirectional bridges between ``mintmatter`` and ``pymatviz`` / MatterViz.

* :func:`from_pymatviz`: duck-types MatterViz widgets (``StructureWidget``,
  ``TrajectoryWidget``, ``ConvexHullWidget``, ``ChemPotDiagramWidget``,
  ``BrillouinZoneWidget``, ``BandStructureWidget``, ``DosWidget``, ``BandsAndDosWidget``,
  ``XrdWidget``, ``PeriodicTableWidget`` including 2/4-split and histogram modes), direct
  ``pymatgen`` / ``ase`` / ``phonopy`` domain objects, spacegroup sequences / structure lists,
  and recognizable ``pymatviz`` Plotly figures into native JSON-round-trippable ``mintmatter``
  panels.
* :func:`to_pymatviz_payload`: converts ``mintmatter`` datasets (``Structure``, ``Pattern``),
  panels, or figures (``Explanation`` / ``Manuscript``) into JSON-safe
  ``{"widget": "<WidgetClassName>", "kwargs": {...}}`` payloads matching ``pymatviz.widgets``
  schemas, with zero optional dependencies.
* :func:`to_pymatviz`: instantiates ``pymatviz.widgets.<WidgetClass>(**kwargs)`` when
  ``pymatviz`` is installed, or raises :class:`mintfig.ExplainError` with an install /
  fallback hint.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from mintfig._explain.core import Panel

from ._core import data as panel_data
from ._core import fail
from ._geometry import _angles_toward
from ._render3d import rotation_matrix
from .brillouin import brillouin_zone
from .chem_pot import chem_pot
from .diffraction import xrd
from .dynamics import msd, phonon, rdf
from .electronic import band_dos
from .io.adapters import (
    _norm_symbol,
    _parse_wavelength,
    from_ase,
    from_pymatgen,
    from_pymatgen_bands_dos,
    from_pymatgen_chem_pot,
    from_pymatgen_phase_diagram,
    from_pymatgen_phonon,
    from_pymatgen_pourbaix,
    from_pymatgen_xrd,
    from_pymatviz_elements,
    from_pymatviz_spacegroups,
    from_pymatviz_trajectory_msd,
    from_pymatviz_trajectory_rdf,
)
from .io.datasets import Pattern, Structure
from .mlip import parity
from .periodic import ELEMENTS as _PTABLE_ELEMENTS
from .periodic import periodic_table
from .phase import pourbaix
from .spectroscopy import spectrum
from .structures import crystal, molecule3d
from .thermo import convex_hull, ternary

__all__ = ["from_pymatviz", "to_pymatviz", "to_pymatviz_payload"]

_HTML_TAG = re.compile(r"<[^>]+>")
_HKL_RE = re.compile(r"\(\s*-?\d[\d\s,-]*\)")
_TWO_THETA_HINT = re.compile(r"(2\s*[θϑ]|2\s*theta|two[\s_]?theta|bragg|diffraction|xrd)", re.IGNORECASE)
_HULL_Y_HINT = re.compile(r"(formation|e[_\s]?form|e[_\s]?f\b|Δh|delta\s*h|hull|ev/atom)", re.IGNORECASE)
_HULL_X_HINT = re.compile(r"(composition|fraction|mole\s*frac|x[\s_]|at%)", re.IGNORECASE)
_PARITY_HINT = re.compile(r"(parity|dft|mlip|predict|actual|reference|true|target|mae|rmse|r2|r²|r\^2)", re.IGNORECASE)
_CUM_ERR_HINT = re.compile(r"(cumulative|ecdf|fraction|percentile|within|absolute\s*error|\|\s*e\s*\||error\s*[≤<])", re.IGNORECASE)
_UNIT_PAREN = re.compile(r"\(([^()]+)\)\s*$")
_SPG_HINT = re.compile(r"(space\s*group|spacegroup|international\s*table|\bspg\b)", re.IGNORECASE)
_CRYSTAL_SYSTEM_HINT = re.compile(
    r"\b(triclinic|monoclinic|orthorhombic|tetragonal|trigonal|hexagonal|cubic)\b", re.IGNORECASE
)
_PTABLE_GRID: dict[tuple[int, int], str] = {(r, c): sym for sym, _z, r, c in _PTABLE_ELEMENTS}


# --------------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------------- #


def _strip_html(text: Any) -> str:
    if not isinstance(text, str):
        return ""
    cleaned = text.replace("<br>", " ").replace("<br/>", " ").replace("<br />", " ")
    cleaned = _HTML_TAG.sub("", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _plotly_title(obj: Any) -> str:
    if isinstance(obj, Mapping):
        return _strip_html(obj.get("text", ""))
    return _strip_html(obj)


def _coerce_structure(obj: Any) -> Structure:
    """Convert a Structure, pymatgen Structure/Molecule, ASE Atoms, or dict to :class:`Structure`."""
    if isinstance(obj, Structure):
        return obj
    if hasattr(obj, "get_chemical_symbols") and hasattr(obj, "get_positions"):
        return from_ase(obj)
    if (isinstance(obj, Mapping) and "sites" in obj) or getattr(obj, "sites", None) is not None:
        return from_pymatgen(obj)
    fail(
        f"Cannot convert {type(obj).__name__} to a Structure.",
        fix_hint="Pass a mintmatter Structure, pymatgen Structure/Molecule, ASE Atoms, or pymatgen structure dict.",
    )


def _extract_camera_kwargs(widget: Any, *, periodic: bool) -> dict[str, Any]:
    """Extract 3D viewing orientation from a MatterViz ``StructureWidget`` / ``BrillouinZoneWidget``.

    Supports ``camera_position`` (3-vector, optional ``camera_target``), ``zone_axis``
    (3-vector or Miller string, crystals only), ``rotation`` (mapping ``{elev, azim, roll}``,
    object with ``.elev``/``.azim``, or 2/3-tuple), and standalone ``elev``/``azim``/``roll``.
    """
    cam_pos = getattr(widget, "camera_position", None)
    zone_axis = getattr(widget, "zone_axis", None)
    rotation = getattr(widget, "rotation", None)

    if cam_pos is not None:
        try:
            vec = np.asarray(cam_pos, dtype=float).ravel()
        except (TypeError, ValueError):
            fail(
                f"from_pymatviz: camera_position={cam_pos!r} must be a 3-element numeric vector.",
                fix_hint="Pass camera_position=[x, y, z] (non-zero 3D vector).",
            )
        if vec.size != 3 or not np.all(np.isfinite(vec)):
            fail(
                f"from_pymatviz: camera_position must have 3 finite numbers, got {cam_pos!r}.",
                fix_hint="Pass camera_position=[x, y, z] with 3 finite coordinates.",
            )
        target = getattr(widget, "camera_target", None)
        if target is not None:
            t_vec = np.asarray(target, dtype=float).ravel()
            if t_vec.size == 3 and np.all(np.isfinite(t_vec)):
                vec = vec - t_vec
        if float(np.linalg.norm(vec)) > 1e-9:
            az, el = _angles_toward(vec)
            return {"azim": round(float(az), 2), "elev": round(float(el), 2)}

    if zone_axis is not None and periodic:
        if isinstance(zone_axis, str):
            return {"zone_axis": zone_axis}
        if isinstance(zone_axis, Sequence) and len(zone_axis) == 3:
            return {"zone_axis": [round(float(v)) for v in zone_axis]}
        fail(
            f"from_pymatviz: zone_axis={zone_axis!r} must be a 3-element vector or string.",
            fix_hint="Pass zone_axis=[u, v, w] (e.g. [0, 0, 1]) or '[001]'.",
        )

    out: dict[str, Any] = {}
    if rotation is not None:
        if isinstance(rotation, Mapping):
            el_v = rotation.get("elev") if rotation.get("elev") is not None else rotation.get("elevation")
            az_v = rotation.get("azim") if rotation.get("azim") is not None else rotation.get("azimuth")
            rl_v = rotation.get("roll")
            if el_v is not None:
                out["elev"] = float(el_v)
            if az_v is not None:
                out["azim"] = float(az_v)
            if rl_v is not None:
                out["roll"] = float(rl_v)
        elif isinstance(rotation, Sequence) and not isinstance(rotation, (str, bytes)):
            if len(rotation) == 2:
                out["elev"] = float(rotation[0])
                out["azim"] = float(rotation[1])
            elif len(rotation) == 3:
                out["elev"] = float(rotation[0])
                out["azim"] = float(rotation[1])
                out["roll"] = float(rotation[2])
            else:
                fail(
                    f"from_pymatviz: rotation sequence must have 2 or 3 angles, got {len(rotation)}.",
                    fix_hint="Pass rotation=(elev, azim), (elev, azim, roll), or {'elev': ..., 'azim': ...}.",
                )
        else:
            el_v = getattr(rotation, "elev", None)
            if el_v is None:
                el_v = getattr(rotation, "elevation", None)
            az_v = getattr(rotation, "azim", None)
            if az_v is None:
                az_v = getattr(rotation, "azimuth", None)
            rl_v = getattr(rotation, "roll", None)
            if el_v is not None:
                out["elev"] = float(el_v)
            if az_v is not None:
                out["azim"] = float(az_v)
            if rl_v is not None:
                out["roll"] = float(rl_v)
        if out:
            return out

    for attr in ("azim", "elev", "roll"):
        val = getattr(widget, attr, None)
        if val is not None:
            out[attr] = float(val)
    return out


def _merge_view_kwargs(extracted: dict[str, Any], user_kwargs: dict[str, Any]) -> dict[str, Any]:
    """Merge extracted camera kwargs with user overrides without mixing zone_axis and azim/elev."""
    merged = dict(extracted)
    if "zone_axis" in user_kwargs:
        merged.pop("azim", None)
        merged.pop("elev", None)
    if "azim" in user_kwargs or "elev" in user_kwargs:
        merged.pop("zone_axis", None)
    merged.update(user_kwargs)
    return merged


def _structure_to_panel(struct: Structure, kwargs: dict[str, Any], *, widget: Any = None) -> Panel:
    cam_kw = _extract_camera_kwargs(widget, periodic=struct.periodic) if widget is not None else {}
    merged = _merge_view_kwargs(cam_kw, kwargs)
    if struct.periodic:
        return crystal(struct, **merged)
    merged.pop("zone_axis", None)
    return molecule3d(struct, **merged)


def _is_nested_seq(val: Any) -> bool:
    return (
        isinstance(val, Sequence)
        and not isinstance(val, (str, bytes))
        and len(val) >= 2
        and all(isinstance(sub, Sequence) and not isinstance(sub, (str, bytes)) for sub in val)
    )


def _normalize_periodic_values(raw: Any) -> tuple[dict[str, Any], list[str] | None, str | None]:
    """Normalize scalar, 2/4-way split, dict-of-dicts, histogram, or scatter periodic-table payloads.

    Returns ``(values_dict, inferred_split_labels, inferred_tile_mode)``.
    """
    if raw is None or isinstance(raw, (str, bytes)):
        fail(
            f"from_pymatviz: PeriodicTableWidget values must be a mapping, got {type(raw).__name__}.",
            fix_hint="Pass {element: value}, {element: (v1, v2)}, {element: [sample1, ...]}, or {element: (xs, ys)}.",
        )
    items_fn = getattr(raw, "items", None)
    if not callable(items_fn):
        return from_pymatviz_elements(raw), None, None
    pairs = list(items_fn())
    if not pairs:
        fail("from_pymatviz: PeriodicTableWidget values mapping is empty.", fix_hint="Provide at least one element.")

    # Detect multi-series dict-of-dicts: {"DFT": {"Fe": 170, ...}, "MLIP": {"Fe": 165, ...}}
    if len(pairs) in (2, 4) and all(
        _norm_symbol(k) is None and isinstance(v, Mapping) for k, v in pairs
    ):
        series_names = [str(k) for k, _ in pairs]
        per_series = [from_pymatviz_elements(v) for _, v in pairs]
        all_syms = sorted({sym for d in per_series for sym in d})
        combined = {sym: [d.get(sym) for d in per_series] for sym in all_syms}
        return combined, series_names, None

    # Detect scatter-in-tile data: {el: (x_seq, y_seq)} or {el: [(x1, y1), (x2, y2), ...]}
    non_null_vals = [v for _, v in pairs if v is not None]
    if non_null_vals and all(_is_nested_seq(v) for v in non_null_vals):
        # Determine whether entries are (x_seq, y_seq) 2-tuples or sequences of (x, y) pairs.
        all_two_seq = all(len(v) == 2 and len(v[0]) == len(v[1]) >= 2 for v in non_null_vals)
        any_long_sub = any(len(v[0]) > 2 for v in non_null_vals if len(v) == 2)
        all_pairs_list = all(all(len(pt) == 2 for pt in v) for v in non_null_vals)
        as_xy_tuple = all_two_seq and (any_long_sub or not all_pairs_list)

        scatter_out: dict[str, tuple[list[float], list[float]]] = {}
        for key, val in pairs:
            sym = _norm_symbol(key)
            if sym is None:
                fail(
                    f"from_pymatviz: {key!r} is not a recognized element symbol or atomic number (1–118).",
                    fix_hint="Use element symbols ('Fe', 'Li', 'O') or atomic numbers 1–118.",
                )
            if val is None:
                continue
            if as_xy_tuple:
                xs_raw, ys_raw = val[0], val[1]
            else:
                xs_raw = [pt[0] for pt in val]
                ys_raw = [pt[1] for pt in val]
            xs_clean: list[float] = []
            ys_clean: list[float] = []
            for xv, yv in zip(xs_raw, ys_raw, strict=True):
                if xv is None or yv is None:
                    continue
                xf, yf = float(xv), float(yv)
                if math.isfinite(xf) and math.isfinite(yf):
                    xs_clean.append(xf)
                    ys_clean.append(yf)
            if len(xs_clean) >= 2:
                scatter_out[sym] = (xs_clean, ys_clean)
        if not scatter_out:
            fail(
                "from_pymatviz: no elements have >= 2 finite (x, y) scatter points.",
                fix_hint="Provide at least two finite (x, y) points per mapped element.",
            )
        return scatter_out, None, "scatter"

    # Check whether element entries hold sequences (2/4 split or histogram distributions).
    has_seq = any(isinstance(v, Sequence) and not isinstance(v, (str, bytes)) for _, v in pairs)
    if not has_seq:
        return from_pymatviz_elements(raw), None, None

    out: dict[str, list[float | None]] = {}
    seq_lens: list[int] = []
    for key, val in pairs:
        sym = _norm_symbol(key)
        if sym is None:
            fail(
                f"from_pymatviz: {key!r} is not a recognized element symbol or atomic number (1–118).",
                fix_hint="Use element symbols ('Fe', 'Li', 'O') or atomic numbers 1–118.",
            )
        if val is None:
            continue
        if not isinstance(val, Sequence) or isinstance(val, (str, bytes)):
            fail(
                f"from_pymatviz: mixed scalar and sequence values for {sym!r}.",
                fix_hint="Pass either one scalar per element, a 2/4-tuple per element, or a numeric distribution per element.",
            )
        cleaned: list[float | None] = []
        for item in val:
            if item is None:
                cleaned.append(None)
                continue
            if isinstance(item, (bool, np.bool_)):
                fail(f"from_pymatviz: non-numeric bool in values[{sym!r}].", fix_hint="Pass numeric values or None/NaN.")
            fv = float(item)
            if math.isnan(fv):
                cleaned.append(None)
            elif not math.isfinite(fv):
                fail(f"from_pymatviz: infinite value in values[{sym!r}].", fix_hint="Pass finite numbers only.")
            else:
                cleaned.append(fv)
        if any(v is not None for v in cleaned):
            out[sym] = cleaned
            seq_lens.append(len(cleaned))

    if not out:
        fail("from_pymatviz: no finite element values found.", fix_hint="Provide finite values for at least one element.")

    # Histogram distribution mode when entries are numeric sequences of length >= 5 (or varying lengths).
    if max(seq_lens) >= 5 or len(set(seq_lens)) > 1:
        hist_out: dict[str, list[float]] = {}
        for sym, vals in out.items():
            fin = [v for v in vals if v is not None]
            if fin:
                hist_out[sym] = fin
        return hist_out, None, "hist"
    return out, None, None


def _extract_bz_cell(obj: Any) -> np.ndarray:
    """Extract a 3x3 real-space lattice matrix (Å) from a BrillouinZoneWidget or structure."""
    raw_cell = obj.get("cell") if isinstance(obj, Mapping) else getattr(obj, "cell", None)
    if raw_cell is not None:
        arr = np.asarray(raw_cell, dtype=float)
        if arr.shape == (3, 3) and abs(float(np.linalg.det(arr))) >= 1e-10:
            return arr
    raw_struct = obj.get("structure") if isinstance(obj, Mapping) else getattr(obj, "structure", None)
    if raw_struct is not None:
        # Handle minimal structure dict with lattice + empty sites (e.g. from to_pymatviz_payload).
        if isinstance(raw_struct, Mapping) and isinstance(raw_struct.get("lattice"), Mapping) and raw_struct["lattice"].get("matrix") is not None:
            arr = np.asarray(raw_struct["lattice"]["matrix"], dtype=float)
            if arr.shape == (3, 3) and abs(float(np.linalg.det(arr))) >= 1e-10:
                return arr
        st = _coerce_structure(raw_struct)
        if st.cell is None:
            fail(
                "from_pymatviz: BrillouinZoneWidget.structure is non-periodic (no lattice cell).",
                fix_hint="Pass a periodic crystal structure or explicit 3x3 cell matrix.",
            )
        return np.asarray(st.cell, dtype=float)
    raw_lat = obj.get("lattice") if isinstance(obj, Mapping) else getattr(obj, "lattice", None)
    if raw_lat is not None:
        mat = raw_lat.get("matrix") if isinstance(raw_lat, Mapping) else getattr(raw_lat, "matrix", raw_lat)
        arr = np.asarray(mat, dtype=float)
        if arr.shape == (3, 3) and abs(float(np.linalg.det(arr))) >= 1e-10:
            return arr
    raw_rec = obj.get("reciprocal_cell") if isinstance(obj, Mapping) else getattr(obj, "reciprocal_cell", None)
    if raw_rec is not None:
        rec = np.asarray(raw_rec, dtype=float)
        if rec.shape == (3, 3) and abs(float(np.linalg.det(rec))) >= 1e-10:
            return 2.0 * math.pi * np.linalg.inv(rec).T
    fail(
        f"from_pymatviz: {type(obj).__name__} provides no valid 3x3 lattice cell for Brillouin zone.",
        fix_hint="Attach .cell (3x3 Å), .structure (periodic), or .reciprocal_cell on BrillouinZoneWidget.",
    )


def _extract_bz_kpath(obj: Any) -> tuple[list[tuple[str, list[float]]] | None, list[list[int]] | None]:
    """Normalize optional k_path / segments from a BrillouinZoneWidget."""
    raw_kp = obj.get("k_path") if isinstance(obj, Mapping) else getattr(obj, "k_path", None)
    if raw_kp is None:
        raw_kp = obj.get("kpath") if isinstance(obj, Mapping) else getattr(obj, "kpath", None)
    raw_seg = obj.get("segments") if isinstance(obj, Mapping) else getattr(obj, "segments", None)
    if raw_kp is None:
        return None, None

    # Dict format: either pymatgen HighSymmKpath {"kpoints": {lbl: vec}, "path": [[lbl, ...], ...]}
    # or simple {lbl: [u, v, w], ...}.
    if isinstance(raw_kp, Mapping):
        if "kpoints" in raw_kp and isinstance(raw_kp["kpoints"], Mapping):
            kp_map = raw_kp["kpoints"]
            path_segs = raw_kp.get("path")
            k_list: list[tuple[str, list[float]]] = []
            segs_out: list[list[int]] = []
            if isinstance(path_segs, Sequence) and not isinstance(path_segs, (str, bytes)):
                for seg in path_segs:
                    if not isinstance(seg, Sequence) or isinstance(seg, (str, bytes)):
                        continue
                    idx_seg: list[int] = []
                    for lbl in seg:
                        if str(lbl) in kp_map:
                            idx_seg.append(len(k_list))
                            vec = [float(c) for c in kp_map[str(lbl)]]
                            k_list.append((str(lbl), vec))
                    if len(idx_seg) >= 2:
                        segs_out.append(idx_seg)
            else:
                k_list = [(str(lbl), [float(c) for c in vec]) for lbl, vec in kp_map.items()]
            return (k_list or None), (segs_out or None)
        k_list = [(str(lbl), [float(c) for c in vec]) for lbl, vec in raw_kp.items()]
        segs = [[int(i) for i in s] for s in raw_seg] if raw_seg else None
        return (k_list or None), segs

    if isinstance(raw_kp, Sequence) and not isinstance(raw_kp, (str, bytes)):
        k_list = [(str(lbl), [float(c) for c in vec]) for lbl, vec in raw_kp]
        segs = [[int(i) for i in s] for s in raw_seg] if raw_seg else None
        return (k_list or None), segs
    return None, None


def _call_spacegroup_bar(spgs: Any, kwargs: dict[str, Any]) -> Panel:
    from .symmetry import spacegroup_bar

    return spacegroup_bar(spgs, **kwargs)


def _call_cumulative_error(errors: Any, kwargs: dict[str, Any]) -> Panel:
    from .cumulative import cumulative_error

    return cumulative_error(errors, **kwargs)


def _trajectory_to_panel(traj_obj: Any, mode: str, kwargs: dict[str, Any]) -> Panel:
    """Dispatch a ``TrajectoryWidget`` or trajectory frame sequence to crystal, rdf, or msd."""
    m = mode.strip().lower()
    if m not in ("structure", "rdf", "msd"):
        fail(
            f"from_pymatviz: unsupported trajectory mode={mode!r}.",
            fix_hint="Use mode='structure', mode='rdf', or mode='msd'.",
        )
    if m == "rdf":
        r_max = float(kwargs.pop("r_max", 6.0))
        n_bins = int(kwargs.pop("n_bins", 120))
        pair = kwargs.pop("pair", None)
        rdf_kw = from_pymatviz_trajectory_rdf(traj_obj, r_max=r_max, n_bins=n_bins, pair=pair)
        rdf_kw.update(kwargs)
        return rdf(**rdf_kw)
    if m == "msd":
        dt_ps = float(kwargs.pop("dt_ps", 0.01))
        unwrap = bool(kwargs.pop("unwrap", True))
        sp = kwargs.pop("species", None)
        msd_kw = from_pymatviz_trajectory_msd(traj_obj, dt_ps=dt_ps, species=sp, unwrap=unwrap)
        msd_kw.update(kwargs)
        return msd(**msd_kw)

    # mode == "structure" (default)
    traj = getattr(traj_obj, "trajectory", None)
    if traj is None:
        traj = getattr(traj_obj, "frames", None)
    if traj is None:
        traj = getattr(traj_obj, "structures", traj_obj)
    if isinstance(traj, Mapping):
        frames = traj.get("frames") or traj.get("structures")
    else:
        frames = traj
    if not isinstance(frames, Sequence) or isinstance(frames, (str, bytes)) or not frames:
        fail(
            "from_pymatviz: TrajectoryWidget.trajectory is empty or not a sequence of frames.",
            fix_hint="Populate widget.trajectory with at least one structure frame.",
        )
    default_idx = (
        getattr(traj_obj, "current_step_idx", None)
        if getattr(traj_obj, "current_step_idx", None) is not None
        else getattr(traj_obj, "step_idx", None)
        if getattr(traj_obj, "step_idx", None) is not None
        else getattr(traj_obj, "frame_idx", None)
        if getattr(traj_obj, "frame_idx", None) is not None
        else getattr(traj_obj, "frame", 0)
    )
    frame_idx = int(kwargs.pop("frame", default_idx or 0))
    if not (-len(frames) <= frame_idx < len(frames)):
        fail(
            f"from_pymatviz: frame={frame_idx} is out of range for trajectory of length {len(frames)}.",
            fix_hint=f"Pass frame= between 0 and {len(frames) - 1}.",
        )
    frame_obj = frames[frame_idx]
    if isinstance(frame_obj, Mapping) and "structure" in frame_obj:
        frame_obj = frame_obj["structure"]
    return _structure_to_panel(_coerce_structure(frame_obj), kwargs, widget=traj_obj)


def _is_spacegroup_or_structure_sequence(obj: Any) -> bool:
    """True when ``obj`` is a non-empty sequence of spacegroup ints (1–230) or structures."""
    if not isinstance(obj, Sequence) or isinstance(obj, (str, bytes)) or not obj:
        return False
    first = obj[0]
    if isinstance(first, (int, np.integer)) and not isinstance(first, (bool, np.bool_)):
        return all(
            isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_)) and 1 <= int(x) <= 230
            for x in obj
        )
    if isinstance(first, Structure) or getattr(first, "sites", None) is not None or hasattr(first, "get_space_group_info"):
        return True
    return isinstance(first, Mapping) and any(
        k in first for k in ("spacegroup", "space_group", "spacegroup_number", "spg_number", "spg", "sites")
    )


def _broaden_stick_pattern(
    x: np.ndarray,
    y: np.ndarray,
    *,
    fwhm: float = 0.25,
    n_points: int = 601,
) -> tuple[list[float], list[float]]:
    """Synthesize a smooth pseudo-Voigt profile from discrete Bragg stick positions."""
    x_lo = max(2.0, float(x.min()) - 5.0)
    x_hi = min(175.0, float(x.max()) + 5.0)
    if x_hi <= x_lo + 1.0:
        x_lo, x_hi = max(1.0, float(x.min()) - 10.0), min(179.0, float(x.max()) + 10.0)
    grid = np.linspace(x_lo, x_hi, n_points)
    profile = np.zeros_like(grid)
    ln2_4 = 4.0 * math.log(2.0)
    for pos, amp in zip(x, y, strict=True):
        if amp <= 0:
            continue
        u = (grid - float(pos)) / fwhm
        profile += float(amp) * (0.65 * np.exp(-ln2_4 * u * u) + 0.35 / (1.0 + 4.0 * u * u))
    if float(profile.max()) <= 0:
        profile = np.ones_like(grid)
    return np.round(grid, 4).tolist(), np.round(profile, 4).tolist()


def _pattern_to_xrd_panel(
    pat: Pattern,
    kwargs: dict[str, Any],
    *,
    default_label: str | None = None,
    extra_radiation: Any = None,
    extra_wavelength: Any = None,
) -> Panel:
    """Build a JSON-round-trippable ``matter.xrd`` panel from a :class:`Pattern`."""
    x_arr = np.asarray(pat.x, dtype=float)
    y_arr = np.asarray(pat.y, dtype=float)
    src = pat.source or {}
    raw_peaks: list[tuple[float, str]] = list(src.get("peaks") or ())

    # Detect discrete stick patterns (e.g. pymatgen XRDCalculator output) and broaden cleanly.
    median_step = float(np.median(np.diff(x_arr))) if len(x_arr) >= 2 else 1.0
    is_sticks = (len(x_arr) < 3) or (len(x_arr) <= 80 and (bool(raw_peaks) or median_step > 0.25))

    xrd_kwargs: dict[str, Any] = {}
    if is_sticks:
        tt_list, inten_list = _broaden_stick_pattern(x_arr, y_arr)
        xrd_kwargs["two_theta"] = tt_list
        xrd_kwargs["intensity"] = inten_list
        xrd_kwargs["reference_sticks"] = [(round(float(p), 4), round(float(h), 4)) for p, h in zip(x_arr, y_arr, strict=True) if h >= 0]
        if raw_peaks:
            # Keep the strongest reflections (up to 8) so narrow Nature single-column renders stay crisp.
            inten_by_pos = {round(float(p), 4): float(h) for p, h in zip(x_arr, y_arr, strict=True)}
            ranked = sorted(raw_peaks, key=lambda pair: -inten_by_pos.get(round(float(pair[0]), 4), 0.0))
            top_peaks = sorted(ranked[:8], key=lambda pair: pair[0])
            xrd_kwargs["peaks"] = [(round(float(p), 4), str(lbl)) for p, lbl in top_peaks]
    else:
        xrd_kwargs["two_theta"] = x_arr.tolist()
        xrd_kwargs["intensity"] = y_arr.tolist()
        if raw_peaks:
            xrd_kwargs["peaks"] = [(round(float(p), 4), str(lbl)) for p, lbl in raw_peaks[:8]]
        if pat.reflections is not None:
            xrd_kwargs["reference_sticks"] = [(round(float(t), 4), 1.0) for t in pat.reflections]

    if pat.calculated is not None:
        xrd_kwargs["calculated"] = np.asarray(pat.calculated, dtype=float).tolist()
    if pat.sigma is not None:
        xrd_kwargs["sigma"] = np.asarray(pat.sigma, dtype=float).tolist()

    lam = pat.wavelength if pat.wavelength is not None else _parse_wavelength(extra_wavelength)
    if lam is None and extra_radiation is not None:
        lam = _parse_wavelength(extra_radiation)
    rad = src.get("radiation") or (extra_radiation if isinstance(extra_radiation, str) else None)
    if lam is not None:
        xrd_kwargs["wavelength"] = float(lam)
    if isinstance(rad, str) and rad.strip():
        # Only pass radiation text if compatible with wavelength (avoid radiation/wavelength clash).
        rad_lam = _parse_wavelength(rad)
        if lam is None or rad_lam is None or abs(lam - rad_lam) <= 0.002 * rad_lam:
            xrd_kwargs["radiation"] = rad.strip()

    if default_label:
        xrd_kwargs["reference_label"] = default_label
        xrd_kwargs["phase"] = default_label

    xrd_kwargs.update(kwargs)
    return xrd(**xrd_kwargs)


def _is_phonon_like(obj: Any, dos: Any = None, widget: Any = None) -> bool:
    """Heuristic to distinguish phonon dispersion/DOS from electronic band structure/DOS."""
    for target in (widget, obj, dos):
        if target is None:
            continue
        cls_name = type(target).__name__.lower()
        if "phonon" in cls_name:
            return True
    if widget is not None:
        units = getattr(widget, "units", None) or getattr(widget, "unit", None)
        if isinstance(units, str) and units.strip().lower() in ("thz", "cm^-1", "cm-1", "cm⁻¹", "mev"):
            return True
    if isinstance(obj, Mapping):
        if "qpoints" in obj or "frequencies" in obj or "q_ticks" in obj or "q_dist" in obj:
            return True
        if "distances" in obj and "frequencies" in obj:
            return True
    else:
        if getattr(obj, "qpoints", None) is not None or getattr(obj, "has_nac", None) is not None:
            return True
    if dos is not None:
        if isinstance(dos, Mapping):
            if "frequency_points" in dos or "total_dos" in dos or "frequencies" in dos:
                return True
        elif getattr(dos, "frequencies", None) is not None and getattr(dos, "energies", None) is None:
            return True
    return False


def _unwrap_single_or_named(container: Any) -> list[tuple[str, Any]]:
    """Unwrap a MatterViz dict ``{name: item}``, sequence, or single object into ``[(name, item)]``."""
    if container is None:
        return []
    if isinstance(container, Mapping):
        # Distinguish a single object serialized as a dict from a {name: object} mapping.
        single_keys = {
            "x", "y", "two_theta", "intensity", "bands", "frequencies", "distances",
            "energies", "densities", "frequency_points", "total_dos", "sites", "entries",
        }
        if any(k in container for k in single_keys):
            return [("", container)]
        return [(str(k), v) for k, v in container.items() if v is not None]
    if isinstance(container, Sequence) and not isinstance(container, (str, bytes)):
        return [(f"series {i + 1}", v) for i, v in enumerate(container) if v is not None]
    return [("", container)]


def _dos_only_panel(dos: Any, *, is_phonon: bool, kwargs: dict[str, Any]) -> Panel:
    """Convert a standalone DOS (e.g. ``DosWidget``) into a ``matter.spectrum`` panel."""
    is_map = isinstance(dos, Mapping)
    if is_phonon:
        x_raw = (
            dos.get("frequency_points") if is_map else None
        ) or (
            dos.get("frequencies") if is_map else getattr(dos, "frequencies", None)
        )
        y_raw = (
            dos.get("total_dos") if is_map else None
        ) or (
            dos.get("densities") if is_map else getattr(dos, "densities", None)
        )
        xlabel = "Frequency (THz)"
        ylabel = "Phonon DOS (states/THz)"
        title = "Phonon density of states"
    else:
        x_raw = dos.get("energies") if is_map else getattr(dos, "energies", None)
        ef = dos.get("efermi") if is_map else getattr(dos, "efermi", None)
        if x_raw is not None and ef is not None:
            x_raw = np.asarray(x_raw, dtype=float) - float(ef)
        y_raw = dos.get("pdos") if is_map and isinstance(dos.get("pdos"), Mapping) else None
        if y_raw is None:
            y_raw = dos.get("densities") if is_map else getattr(dos, "densities", None)
        xlabel = "E − E_F (eV)"
        ylabel = "DOS (states/eV)"
        title = "Electronic density of states"

    if x_raw is None or y_raw is None:
        fail(
            f"Cannot extract DOS curves from {type(dos).__name__}.",
            fix_hint="Pass a Dos / PhononDos object with energies/frequencies and densities.",
        )
    x_arr = np.asarray(x_raw, dtype=float)
    series: dict[str, list[float]] = {}
    if isinstance(y_raw, Mapping):
        for k, v in y_raw.items():
            arr = np.abs(np.asarray(v, dtype=float))
            if arr.ndim == 1 and len(arr) == len(x_arr):
                name = str(k)
                if name in ("1", "Spin.up"):
                    name = "Spin up"
                elif name in ("-1", "Spin.down"):
                    name = "Spin down"
                series[name] = arr.tolist()
    else:
        arr = np.abs(np.asarray(y_raw, dtype=float))
        series["Total DOS"] = arr.tolist()
    if not series:
        fail(
            "DOS contains no valid density curves matching the energy/frequency grid.",
            fix_hint="Provide matching 1-D energies and densities arrays.",
        )
    spec_kwargs: dict[str, Any] = {
        "x": x_arr.tolist(),
        "series": series,
        "modality": "other",
        "xlabel": xlabel,
        "ylabel": ylabel,
        "title": title,
    }
    spec_kwargs.update(kwargs)
    return spectrum(**spec_kwargs)


def _as_plotly_dict(obj: Any) -> dict[str, Any] | None:
    """Extract ``{"data": [...], "layout": {...}}`` from a Plotly Figure or dict without importing plotly."""
    to_json = getattr(obj, "to_plotly_json", None)
    if callable(to_json):
        res = to_json()
        if isinstance(res, Mapping) and "data" in res:
            return {"data": list(res.get("data") or ()), "layout": dict(res.get("layout") or {})}
    if hasattr(obj, "data") and hasattr(obj, "layout"):
        to_dict = getattr(obj, "to_dict", None)
        if callable(to_dict):
            res = to_dict()
            if isinstance(res, Mapping) and "data" in res:
                return {"data": list(res.get("data") or ()), "layout": dict(res.get("layout") or {})}
    if isinstance(obj, Mapping) and "data" in obj and "layout" in obj:
        data = obj["data"]
        layout = obj["layout"]
        if isinstance(data, Sequence) and not isinstance(data, (str, bytes)) and isinstance(layout, Mapping):
            return {"data": list(data), "layout": dict(layout)}
    return None


def _plotly_to_panel(fig_dict: Mapping[str, Any], kwargs: dict[str, Any]) -> Panel:
    """Recognize and convert pymatviz Plotly figures (periodic table, spacegroup bar, XRD, convex hull, parity)."""
    traces = [t for t in (fig_dict.get("data") or ()) if isinstance(t, Mapping)]
    layout = fig_dict.get("layout") if isinstance(fig_dict.get("layout"), Mapping) else {}
    if not traces:
        fail(
            "Plotly figure has no data traces.",
            fix_hint="Pass a populated pymatviz Plotly figure (periodic table, spacegroup bar, XRD, convex hull, or parity).",
        )

    title_txt = _plotly_title(layout.get("title"))
    xaxis = layout.get("xaxis") if isinstance(layout.get("xaxis"), Mapping) else {}
    yaxis = layout.get("yaxis") if isinstance(layout.get("yaxis"), Mapping) else {}
    xlabel = _plotly_title(xaxis.get("title"))
    ylabel = _plotly_title(yaxis.get("title"))

    # 1. Periodic table heatmap (ptable_heatmap_plotly)
    for tr in traces:
        if str(tr.get("type", "")).lower() == "heatmap" and tr.get("z") is not None:
            z_raw = tr["z"]
            values: dict[str, float] = {}
            text_grid = tr.get("text") if tr.get("text") is not None else tr.get("customdata")
            if isinstance(text_grid, Sequence) and len(text_grid) == len(z_raw):
                for z_row, t_row in zip(z_raw, text_grid, strict=True):
                    if not isinstance(z_row, Sequence) or not isinstance(t_row, Sequence):
                        continue
                    for zv, tv in zip(z_row, t_row, strict=True):
                        if zv is None:
                            continue
                        try:
                            fv = float(zv)
                        except (TypeError, ValueError):
                            continue
                        if not math.isfinite(fv):
                            continue
                        tok = _strip_html(tv).split()[0] if _strip_html(tv) else ""
                        sym = _norm_symbol(tok)
                        if sym is not None:
                            values[sym] = fv
            if not values:
                # Fallback: infer from (row, col) grid of shape (7|9|10, 18).
                n_rows = len(z_raw)
                n_cols = len(z_raw[0]) if n_rows and isinstance(z_raw[0], Sequence) else 0
                if n_cols == 18 and n_rows in (7, 9, 10):
                    # Detect inverted y-axis (row 0 at bottom in Plotly heatmaps).
                    top_has_h_he = (
                        z_raw[0][0] is not None or z_raw[0][17] is not None
                    ) and all(z_raw[0][c] is None for c in range(2, 12))
                    bot_has_h_he = (
                        z_raw[-1][0] is not None or z_raw[-1][17] is not None
                    ) and all(z_raw[-1][c] is None for c in range(2, 12))
                    rows_iter = list(reversed(z_raw)) if (bot_has_h_he and not top_has_h_he) else list(z_raw)
                    # Skip blank spacer row between period 7 and lanthanides when n_rows == 10.
                    row_map = [0, 1, 2, 3, 4, 5, 6, None, 7, 8] if n_rows == 10 else list(range(n_rows))
                    for z_row, pt_row in zip(rows_iter, row_map, strict=True):
                        if pt_row is None:
                            continue
                        for c, zv in enumerate(z_row):
                            if zv is None:
                                continue
                            try:
                                fv = float(zv)
                            except (TypeError, ValueError):
                                continue
                            if math.isfinite(fv) and (pt_row, c) in _PTABLE_GRID:
                                values[_PTABLE_GRID[(pt_row, c)]] = fv
            if values:
                pt_kwargs: dict[str, Any] = {"values": values}
                cbar = tr.get("colorbar") if isinstance(tr.get("colorbar"), Mapping) else {}
                cbar_title = _plotly_title(cbar.get("title"))
                if cbar_title:
                    pt_kwargs["label"] = cbar_title
                if title_txt:
                    pt_kwargs["title"] = title_txt
                pt_kwargs.update(kwargs)
                return periodic_table(**pt_kwargs)

    bar_traces = [t for t in traces if str(t.get("type", "")).lower() == "bar" and t.get("x") is not None and t.get("y") is not None]

    # 2. Spacegroup bar (pymatviz.spacegroup_bar)
    trace_names_txt = " ".join(_strip_html(t.get("name", "")) for t in bar_traces)
    ann_txt = " ".join(
        _strip_html(a.get("text", ""))
        for a in (layout.get("annotations") or ())
        if isinstance(a, Mapping)
    )
    spg_hint = bool(
        bar_traces
        and (
            _SPG_HINT.search(f"{xlabel} {title_txt}")
            or len(_CRYSTAL_SYSTEM_HINT.findall(f"{trace_names_txt} {ann_txt}")) >= 2
        )
    )
    if spg_hint:
        counts: dict[int, float] = {}
        valid_spg = True
        for tr in bar_traces:
            try:
                xs = np.asarray(tr["x"], dtype=float)
                ys = np.asarray(tr["y"], dtype=float)
            except (TypeError, ValueError):
                valid_spg = False
                break
            if xs.ndim != 1 or ys.ndim != 1 or xs.size != ys.size:
                valid_spg = False
                break
            for xi, yi in zip(xs, ys, strict=True):
                if not (math.isfinite(float(xi)) and math.isfinite(float(yi))):
                    continue
                if abs(float(xi) - round(float(xi))) > 1e-3 or not (1 <= round(float(xi)) <= 230):
                    valid_spg = False
                    break
                if float(yi) > 0:
                    spg_n = round(float(xi))
                    counts[spg_n] = counts.get(spg_n, 0.0) + float(yi)
            if not valid_spg:
                break
        if valid_spg and counts:
            sb_kwargs: dict[str, Any] = {}
            if str(yaxis.get("type", "")).lower() == "log":
                sb_kwargs["log_y"] = True
            if ylabel:
                sb_kwargs["ylabel"] = ylabel
            if title_txt:
                sb_kwargs["title"] = title_txt
            sb_kwargs.update(kwargs)
            return _call_spacegroup_bar(counts, sb_kwargs)

    # 3. XRD pattern (xrd_pattern)
    has_xrd_axis = bool(_TWO_THETA_HINT.search(xlabel) or _TWO_THETA_HINT.search(title_txt))
    if has_xrd_axis or (
        bar_traces
        and any(
            isinstance(t.get("text"), Sequence)
            and any(_HKL_RE.search(str(item)) for item in t.get("text", ()))
            for t in bar_traces
        )
    ):
        cand = bar_traces[0] if bar_traces else next(
            (t for t in traces if t.get("x") is not None and t.get("y") is not None), None
        )
        if cand is not None:
            xs = np.asarray(cand["x"], dtype=float)
            ys = np.asarray(cand["y"], dtype=float)
            if xs.ndim == 1 and ys.ndim == 1 and xs.size == ys.size and xs.size >= 1 and float(xs.min()) > 0 and float(xs.max()) < 180:
                hkls: list[str | None] | None = None
                raw_txt = cand.get("text") if cand.get("text") is not None else cand.get("hovertext")
                if isinstance(raw_txt, Sequence) and not isinstance(raw_txt, (str, bytes)) and len(raw_txt) == len(xs):
                    hkls = []
                    for item in raw_txt:
                        mt = _HKL_RE.search(_strip_html(item))
                        hkls.append(mt.group(0).replace(" ", "") if mt else None)
                lam = _parse_wavelength(xlabel) or _parse_wavelength(title_txt)
                pat = from_pymatgen_xrd({"x": xs, "y": ys, "hkls": hkls, "wavelength": lam})
                extra_kw = dict(kwargs)
                if title_txt and "title" not in extra_kw:
                    extra_kw["title"] = title_txt
                return _pattern_to_xrd_panel(pat, extra_kw, default_label=_strip_html(cand.get("name")) or None)

    # 4. Binary convex hull (convex_hull_plotly / phase_diagram_plotly)
    scatter_traces = [
        t for t in traces
        if str(t.get("type", "scatter")).lower() in ("scatter", "scattergl")
        and t.get("x") is not None
        and t.get("y") is not None
    ]
    hull_hint = bool(_HULL_Y_HINT.search(ylabel) and (_HULL_X_HINT.search(xlabel) or _HULL_Y_HINT.search(title_txt)))
    if not hull_hint and scatter_traces and _HULL_Y_HINT.search(ylabel):
        all_xs = np.concatenate([np.asarray(t["x"], dtype=float) for t in scatter_traces if len(t["x"])])
        if all_xs.size >= 3 and float(all_xs.min()) >= -1e-6 and float(all_xs.max()) <= 1.0 + 1e-6:
            hull_hint = True

    if hull_hint and scatter_traces:
        pts_map: dict[tuple[float, float], str] = {}
        for tr in scatter_traces:
            mode = str(tr.get("mode", "markers")).lower()
            xs = np.asarray(tr["x"], dtype=float)
            ys = np.asarray(tr["y"], dtype=float)
            if xs.size == 2 and mode == "lines" and np.allclose(ys, 0.0):
                continue  # skip y=0 reference line
            if xs.ndim != 1 or ys.ndim != 1 or xs.size != ys.size:
                continue
            raw_txt = tr.get("text") if tr.get("text") is not None else tr.get("hovertext")
            txts = list(raw_txt) if isinstance(raw_txt, Sequence) and not isinstance(raw_txt, (str, bytes)) and len(raw_txt) == len(xs) else [None] * len(xs)
            for xi, yi, ti in zip(xs, ys, txts, strict=True):
                if not (math.isfinite(float(xi)) and math.isfinite(float(yi))):
                    continue
                if float(xi) < -1e-6 or float(xi) > 1.0 + 1e-6:
                    continue
                key = (round(float(xi), 6), round(float(yi), 6))
                lbl = _strip_html(ti).split()[0] if ti else ""
                if key not in pts_map or (lbl and not pts_map[key]):
                    pts_map[key] = lbl
        if len(pts_map) >= 2:
            items = sorted(pts_map.items(), key=lambda kv: (kv[0][0], kv[0][1]))
            xs_out = [k[0] for k, _ in items]
            ys_out = [k[1] for k, _ in items]
            if min(xs_out) <= 1e-6 and max(xs_out) >= 1.0 - 1e-6:
                end_a = next((lbl for (x_v, _), lbl in items if x_v <= 1e-6 and lbl), "A")
                end_b = next((lbl for (x_v, _), lbl in reversed(items) if x_v >= 1.0 - 1e-6 and lbl), "B")
                labels_out = [lbl or f"x = {xv:.2f}" for (xv, _), lbl in items]
                ch_kwargs: dict[str, Any] = {
                    "x": xs_out,
                    "formation_energy": ys_out,
                    "labels": labels_out,
                    "endmembers": (end_a, end_b),
                }
                if title_txt:
                    ch_kwargs["title"] = title_txt
                ch_kwargs.update(kwargs)
                return convex_hull(**ch_kwargs)

    # 5. Cumulative error / ECDF plot (pymatviz.cumulative_error)
    if scatter_traces:
        cum_hint = bool(_CUM_ERR_HINT.search(f"{xlabel} {ylabel} {title_txt}"))
        thresh_val: float | None = None
        thresh_lbl: str | None = None
        for sh in layout.get("shapes") or ():
            if isinstance(sh, Mapping) and sh.get("type") == "line":
                x0, x1, y0, y1 = sh.get("x0"), sh.get("x1"), sh.get("y0"), sh.get("y1")
                if all(isinstance(v, (int, float)) for v in (x0, x1, y0, y1)) and abs(float(x0) - float(x1)) <= 1e-9 and y0 != y1:
                    thresh_val = float(x0)
        cum_series: dict[str, list[float]] = {}
        has_step_shape = False
        for idx_t, tr in enumerate(scatter_traces):
            xs = np.asarray(tr["x"], dtype=float)
            ys = np.asarray(tr["y"], dtype=float)
            if xs.ndim != 1 or ys.ndim != 1 or xs.size != ys.size or xs.size < 2:
                continue
            if not (np.all(np.isfinite(xs)) and np.all(np.isfinite(ys))):
                continue
            # Vertical threshold trace
            if xs.size == 2 and abs(float(xs[0]) - float(xs[1])) <= 1e-9:
                thresh_val = float(xs[0])
                nm = _strip_html(tr.get("name"))
                if nm:
                    thresh_lbl = nm
                continue
            line_cfg = tr.get("line") if isinstance(tr.get("line"), Mapping) else {}
            if str(line_cfg.get("shape", "")).lower() in ("hv", "vh", "hvh"):
                has_step_shape = True
            # Monotonically non-decreasing cumulative fraction in [0, 1] or [0, 100]
            if (
                np.all(np.diff(ys) >= -1e-6)
                and float(ys.min()) >= -1e-6
                and (float(ys.max()) <= 1.01 or (float(ys.max()) > 1.01 and float(ys.max()) <= 100.5))
                and float(ys[-1] - ys[0]) > 0.1 * max(float(ys.max()), 1e-9)
            ):
                nm = _strip_html(tr.get("name")) or f"Model {idx_t + 1}"
                # Drop a synthetic (0, 0) prepended origin if followed by positive errors.
                vals = xs[1:] if (len(xs) > 2 and xs[0] == 0.0 and ys[0] == 0.0 and xs[1] > 0.0) else xs
                cum_series[nm] = [float(v) for v in vals]
        if cum_series and (cum_hint or has_step_shape):
            ce_kw: dict[str, Any] = {}
            mt_u = _UNIT_PAREN.search(xlabel)
            if mt_u:
                ce_kw["unit"] = mt_u.group(1).strip()
            if thresh_val is not None:
                ce_kw["threshold"] = thresh_val
                if thresh_lbl:
                    ce_kw["threshold_label"] = thresh_lbl
            if str(xaxis.get("type", "")).lower() == "log":
                ce_kw["log_x"] = True
            if title_txt:
                ce_kw["title"] = title_txt
            ce_kw.update(kwargs)
            return _call_cumulative_error(cum_series, ce_kw)

    # 6. Parity plot (density_scatter / density_hexbin / parity)
    has_identity_shape = False
    for sh in layout.get("shapes") or ():
        if isinstance(sh, Mapping) and sh.get("type") == "line":
            x0, x1, y0, y1 = sh.get("x0"), sh.get("x1"), sh.get("y0"), sh.get("y1")
            if (
                all(isinstance(v, (int, float)) for v in (x0, x1, y0, y1))
                and abs(float(x0) - float(y0)) < 1e-6
                and abs(float(x1) - float(y1)) < 1e-6
                and x0 != x1
            ):
                has_identity_shape = True
    has_identity_trace = False
    data_candidates: list[Mapping[str, Any]] = []
    for tr in scatter_traces:
        xs = np.asarray(tr["x"], dtype=float)
        ys = np.asarray(tr["y"], dtype=float)
        if xs.ndim != 1 or ys.ndim != 1 or xs.size != ys.size or xs.size < 2:
            continue
        mode = str(tr.get("mode", "markers")).lower()
        if mode == "lines" and xs.size == 2 and np.allclose(xs, ys, atol=1e-6):
            has_identity_trace = True
            continue
        data_candidates.append(tr)

    parity_hint = bool(
        has_identity_shape
        or has_identity_trace
        or _PARITY_HINT.search(f"{xlabel} {ylabel} {title_txt}")
    )
    if parity_hint and data_candidates:
        # Pick the trace with the most data points.
        best_tr = max(data_candidates, key=lambda t: len(t["x"]))
        yt = np.asarray(best_tr["x"], dtype=float)
        yp = np.asarray(best_tr["y"], dtype=float)
        par_kwargs: dict[str, Any] = {
            "y_true": yt.tolist(),
            "y_pred": yp.tolist(),
        }
        if xlabel:
            par_kwargs["xlabel"] = xlabel
        if ylabel:
            par_kwargs["ylabel"] = ylabel
        if title_txt:
            par_kwargs["title"] = title_txt
        par_kwargs.update(kwargs)
        return parity(**par_kwargs)

    fail(
        "from_pymatviz: cannot recognize this Plotly figure as a periodic table, spacegroup bar, XRD, convex hull, or parity plot.",
        fix_hint=(
            "Pass a pymatviz MatterViz widget (StructureWidget, TrajectoryWidget, ConvexHullWidget, "
            "ChemPotDiagramWidget, BrillouinZoneWidget, BandStructureWidget, BandsAndDosWidget, "
            "XrdWidget, PeriodicTableWidget), a pymatgen/ASE/phonopy object, a spacegroup sequence, "
            "or a Plotly figure with recognizable parity/XRD/hull/spacegroup/periodic-table data."
        ),
    )


# --------------------------------------------------------------------------- #
# Public API: from_pymatviz
# --------------------------------------------------------------------------- #


def from_pymatviz(obj: Any, **kwargs: Any) -> Panel:
    """Convert a ``pymatviz`` widget, ``pymatgen``/``ASE``/``phonopy`` object, spacegroup list,
    or Plotly figure into a native JSON-round-trippable ``mintmatter`` :class:`~mintfig.Panel`.

    Supported inputs:
    * MatterViz widgets: ``StructureWidget`` (``.structure``, preserving ``camera_position`` /
      ``zone_axis`` / ``rotation``), ``TrajectoryWidget`` (``.trajectory``; pass ``frame=`` to
      override the active step), ``ConvexHullWidget`` (``.entries``), ``ChemPotDiagramWidget``
      (``.domains`` or ``.entries`` + element axes), ``BrillouinZoneWidget`` (``.structure`` /
      ``.cell`` + optional ``.k_path``), ``BandStructureWidget`` / ``DosWidget`` /
      ``BandsAndDosWidget`` (``.band_structs``, ``.dos``), ``XrdWidget`` (``.patterns``),
      ``PeriodicTableWidget`` (``.heatmap_values`` / ``.values``, scalar, 2/4-split, or
      histogram distributions).
    * Domain objects: ``pymatgen`` ``Structure``, ``Molecule``, ``PhaseDiagram``,
      ``ChempotDiagram``, ``DiffractionPattern``, ``BandStructureSymmLine``,
      ``PhononBandStructureSymmLine``, ``PourbaixDiagram``; ``ase.Atoms``; ``phonopy`` band/DOS
      dicts; ``mintmatter`` ``Structure`` / ``Pattern``; sequences of spacegroup numbers or
      structures (``matter.spacegroup_bar``).
    * Recognizable ``pymatviz`` Plotly figures (periodic table, spacegroup bar, XRD, convex
      hull, parity).
    """
    if obj is None:
        fail(
            "from_pymatviz: got None.",
            fix_hint="Pass a pymatviz widget, pymatgen/ASE/phonopy object, spacegroup list, or recognizable Plotly figure.",
        )

    explicit_kind = kwargs.pop("kind", None)
    if explicit_kind is not None:
        k_norm = str(explicit_kind).strip().lower().removeprefix("matter.")
        if k_norm == "cumulative_error":
            return _call_cumulative_error(obj, kwargs)
        if k_norm == "spacegroup_bar":
            return _call_spacegroup_bar(from_pymatviz_spacegroups(obj), kwargs)
        if k_norm in ("rdf", "msd"):
            return _trajectory_to_panel(obj, k_norm, kwargs)
        fail(
            f"from_pymatviz: unsupported explicit kind={explicit_kind!r}.",
            fix_hint="Omit kind= for automatic dispatch, or pass kind='cumulative_error', 'spacegroup_bar', 'rdf', or 'msd'.",
        )

    # Already a mintmatter Dataset
    if isinstance(obj, Structure):
        return _structure_to_panel(obj, kwargs)
    if isinstance(obj, Pattern):
        return _pattern_to_xrd_panel(obj, kwargs)

    is_map = isinstance(obj, Mapping)
    cls_lower = type(obj).__name__.lower()

    # (a) MatterViz widgets (duck-typed on non-mapping widget instances)
    if not is_map:
        # BrillouinZoneWidget (check BEFORE StructureWidget because BZ widgets also carry .structure)
        is_bz_widget = (
            "brillouin" in cls_lower
            or cls_lower.startswith("bz")
            or getattr(obj, "k_path", None) is not None
            or getattr(obj, "kpath", None) is not None
            or getattr(obj, "bz_vertices", None) is not None
            or getattr(obj, "reciprocal_cell", None) is not None
        )
        if is_bz_widget and any(
            getattr(obj, a, None) is not None for a in ("cell", "structure", "lattice", "reciprocal_cell")
        ):
            cell = _extract_bz_cell(obj)
            k_path, segments = _extract_bz_kpath(obj)
            bz_kw: dict[str, Any] = {"cell": cell.tolist()}
            if k_path is not None:
                bz_kw["k_path"] = k_path
            if segments is not None:
                bz_kw["segments"] = segments
            cam = _extract_camera_kwargs(obj, periodic=True)
            if "elev" in cam:
                bz_kw["elev"] = cam["elev"]
            if "azim" in cam:
                bz_kw["azim"] = cam["azim"]
            if getattr(obj, "view", None) is not None and "elev" not in bz_kw and "azim" not in bz_kw:
                bz_kw["view"] = tuple(float(v) for v in obj.view)
            bz_kw.update(kwargs)
            return brillouin_zone(**bz_kw)

        # ChemPotDiagramWidget / pymatgen ChempotDiagram (check BEFORE ConvexHullWidget & PourbaixDiagram)
        is_chempot = (
            "chempot" in cls_lower
            or "chem_pot" in cls_lower
            or (
                getattr(obj, "domains", None) is not None
                and getattr(obj, "get_pourbaix_domains", None) is None
                and "pourbaix" not in cls_lower
            )
        )
        if is_chempot and (
            getattr(obj, "domains", None) is not None
            or getattr(obj, "entries", None) is not None
            or getattr(obj, "pd_entries", None) is not None
        ):
            cp_kw = from_pymatgen_chem_pot(obj)
            cp_kw.update(kwargs)
            return chem_pot(**cp_kw)

        # TrajectoryWidget (supports .trajectory or .frames; mode="structure" | "rdf" | "msd")
        if getattr(obj, "trajectory", None) is not None or (
            getattr(obj, "frames", None) is not None and "traj" in cls_lower
        ):
            mode = str(kwargs.pop("mode", "structure"))
            return _trajectory_to_panel(obj, mode, kwargs)

        # StructureWidget (supports .structure or .structures; with 3D camera orientation handoff)
        if getattr(obj, "structure", None) is not None:
            return _structure_to_panel(_coerce_structure(obj.structure), kwargs, widget=obj)
        if getattr(obj, "structures", None) is not None:
            structs = obj.structures
            if isinstance(structs, Mapping) and structs:
                first_s = next(iter(structs.values()))
            elif isinstance(structs, Sequence) and not isinstance(structs, (str, bytes)) and structs:
                idx = int(kwargs.pop("frame", getattr(obj, "current_step_idx", 0) or 0))
                first_s = structs[idx]
            else:
                first_s = None
            if first_s is not None:
                return _structure_to_panel(_coerce_structure(first_s), kwargs, widget=obj)

        # XrdWidget (supports .patterns or singular .pattern)
        xrd_attr = getattr(obj, "patterns", None)
        if xrd_attr is None:
            xrd_attr = getattr(obj, "pattern", None)
        if xrd_attr is not None:
            items = _unwrap_single_or_named(xrd_attr)
            if not items:
                fail(
                    "from_pymatviz: XrdWidget.patterns is empty.",
                    fix_hint="Provide at least one diffraction pattern on widget.patterns.",
                )
            label, first_pat = items[0]
            pat = from_pymatgen_xrd(first_pat)
            return _pattern_to_xrd_panel(
                pat,
                kwargs,
                default_label=label or None,
                extra_radiation=getattr(obj, "radiation", None),
                extra_wavelength=getattr(obj, "wavelength", None),
            )

        # SpacegroupBarWidget (if an object carries .spacegroups)
        if getattr(obj, "spacegroups", None) is not None:
            spgs = from_pymatviz_spacegroups(obj.spacegroups)
            return _call_spacegroup_bar(spgs, kwargs)

        # CumulativeErrorWidget (if an object carries .errors)
        if getattr(obj, "errors", None) is not None:
            ce_kw: dict[str, Any] = {}
            for attr in ("unit", "threshold", "threshold_label", "highlight", "max_error", "log_x", "absolute"):
                val = getattr(obj, attr, None)
                if val is not None:
                    ce_kw[attr] = val
            ce_kw.update(kwargs)
            return _call_cumulative_error(obj.errors, ce_kw)

        # PeriodicTableWidget (scalar, 2/4-way split, histogram, and scatter distributions;
        # supports .heatmap_values, .element_values, or .values on periodic/ptable widgets)
        pt_vals = getattr(obj, "heatmap_values", None)
        if pt_vals is None:
            pt_vals = getattr(obj, "element_values", None)
        if pt_vals is None and ("periodic" in cls_lower or "ptable" in cls_lower):
            pt_vals = getattr(obj, "values", None)
        if pt_vals is not None:
            clean, inferred_split_labels, inferred_mode = _normalize_periodic_values(pt_vals)
            pt_kwargs: dict[str, Any] = {"values": clean}
            title_attr = (
                getattr(obj, "color_scale_title", None)
                or getattr(obj, "colorbar_title", None)
                or getattr(obj, "label", None)
            )
            if isinstance(title_attr, str) and title_attr.strip():
                pt_kwargs["label"] = title_attr.strip()
            rng = getattr(obj, "color_scale_range", None)
            if isinstance(rng, Sequence) and not isinstance(rng, (str, bytes)) and len(rng) == 2:
                if rng[0] is not None:
                    pt_kwargs["vmin"] = float(rng[0])
                if rng[1] is not None:
                    pt_kwargs["vmax"] = float(rng[1])
            w_split_labels = getattr(obj, "split_labels", None) or inferred_split_labels
            if w_split_labels is not None:
                pt_kwargs["split_labels"] = list(w_split_labels)
            w_mode = getattr(obj, "tile_mode", None) or inferred_mode
            if w_mode is not None:
                pt_kwargs["tile_mode"] = str(w_mode)
            w_bins = getattr(obj, "bins", None)
            if w_bins is not None:
                pt_kwargs["bins"] = int(w_bins)
            w_xrange = getattr(obj, "x_range", None)
            if isinstance(w_xrange, Sequence) and not isinstance(w_xrange, (str, bytes)) and len(w_xrange) == 2:
                pt_kwargs["x_range"] = (float(w_xrange[0]), float(w_xrange[1]))
            w_yrange = getattr(obj, "y_range", None)
            if isinstance(w_yrange, Sequence) and not isinstance(w_yrange, (str, bytes)) and len(w_yrange) == 2:
                pt_kwargs["y_range"] = (float(w_yrange[0]), float(w_yrange[1]))
            for attr in ("x_label", "y_label"):
                val = getattr(obj, attr, None)
                if isinstance(val, str) and val.strip():
                    pt_kwargs[attr] = val.strip()
            w_parity = getattr(obj, "parity_line", None)
            if w_parity is not None:
                pt_kwargs["parity_line"] = bool(w_parity)
            pt_kwargs.update(kwargs)
            return periodic_table(**pt_kwargs)

        # BandStructureWidget / BandsAndDosWidget / DosWidget / PhononBandsWidget
        bs_attr = getattr(obj, "band_structs", None)
        if bs_attr is None:
            bs_attr = getattr(obj, "band_struct", None)
        if bs_attr is None:
            bs_attr = getattr(obj, "band_structure", None)
        if bs_attr is None:
            bs_attr = getattr(obj, "phonon_bands", None)
        dos_attr = getattr(obj, "dos", None)
        if dos_attr is None:
            dos_attr = getattr(obj, "doses", None)
        if bs_attr is not None or dos_attr is not None:
            bs_items = _unwrap_single_or_named(bs_attr)
            dos_items = _unwrap_single_or_named(dos_attr)
            first_dos = dos_items[0][1] if dos_items else None
            if not bs_items:
                is_ph = _is_phonon_like(None, dos=first_dos, widget=obj)
                return _dos_only_panel(first_dos, is_phonon=is_ph, kwargs=kwargs)
            first_name, first_bs = bs_items[0]
            is_ph = _is_phonon_like(first_bs, dos=first_dos, widget=obj)
            if is_ph:
                ph_kwargs = from_pymatgen_phonon(first_bs, dos=first_dos)
                if first_name:
                    ph_kwargs["name"] = first_name
                if len(bs_items) >= 2:
                    second_name, second_bs = bs_items[1]
                    ov = from_pymatgen_phonon(second_bs)
                    if len(ov["q_dist"]) == len(ph_kwargs["q_dist"]) and len(ov["frequencies"]) == len(ph_kwargs["frequencies"]):
                        ph_kwargs["overlay"] = ov["frequencies"]
                        if second_name and second_name != ph_kwargs.get("name"):
                            ph_kwargs["overlay_name"] = second_name
                ph_kwargs.update(kwargs)
                return phonon(**ph_kwargs)
            bd_kwargs = from_pymatgen_bands_dos(first_bs, dos=first_dos)
            bd_kwargs.update(kwargs)
            return band_dos(**bd_kwargs)

        # ConvexHullWidget (widget with .entries or .pd_entries; check before generic PhaseDiagram)
        ch_entries = getattr(obj, "entries", None)
        if ch_entries is None:
            ch_entries = getattr(obj, "pd_entries", None)
        if ch_entries is not None and getattr(obj, "all_entries", None) is None:
            pd_res = from_pymatgen_phase_diagram(ch_entries)
            kind = pd_res.pop("kind")
            pd_res.update(kwargs)
            return convex_hull(**pd_res) if kind == "convex_hull" else ternary(**pd_res)

    # (b) Direct pymatgen / ASE / phonopy domain objects & spacegroup sequences
    # PourbaixDiagram
    if not is_map and any(
        getattr(obj, a, None) is not None
        for a in ("get_pourbaix_domains", "stable_domain_vertices", "_stable_domain_vertices", "stable_domains", "_stable_domains")
    ):
        pb_kwargs = from_pymatgen_pourbaix(obj)
        pb_kwargs.update(kwargs)
        return pourbaix(**pb_kwargs)

    # PhaseDiagram
    if not is_map and (
        getattr(obj, "all_entries", None) is not None
        or getattr(obj, "qhull_entries", None) is not None
        or (getattr(obj, "stable_entries", None) is not None and getattr(obj, "elements", None) is not None)
    ):
        pd_res = from_pymatgen_phase_diagram(obj)
        kind = pd_res.pop("kind")
        pd_res.update(kwargs)
        return convex_hull(**pd_res) if kind == "convex_hull" else ternary(**pd_res)

    # DiffractionPattern
    if not is_map and getattr(obj, "x", None) is not None and getattr(obj, "y", None) is not None and (
        getattr(obj, "hkls", None) is not None
        or getattr(obj, "d_hkls", None) is not None
        or "diffraction" in cls_lower
        or "xrd" in cls_lower
    ):
        return _pattern_to_xrd_panel(from_pymatgen_xrd(obj), kwargs)

    # PhononBandStructureSymmLine or phonopy band dict
    if (is_map and "distances" in obj and "frequencies" in obj) or (
        not is_map and getattr(obj, "qpoints", None) is not None and getattr(obj, "bands", None) is not None
    ):
        extra_dos = kwargs.pop("dos", None)
        ph_kwargs = from_pymatgen_phonon(obj, dos=extra_dos)
        ph_kwargs.update(kwargs)
        return phonon(**ph_kwargs)

    # BandStructureSymmLine
    if not is_map and getattr(obj, "bands", None) is not None and (
        getattr(obj, "kpoints", None) is not None or getattr(obj, "efermi", None) is not None
    ):
        extra_dos = kwargs.pop("dos", None)
        bd_kwargs = from_pymatgen_bands_dos(obj, dos=extra_dos)
        bd_kwargs.update(kwargs)
        return band_dos(**bd_kwargs)

    # pymatgen Structure / Molecule or ASE Atoms
    if not is_map and getattr(obj, "sites", None) is not None:
        return _structure_to_panel(from_pymatgen(obj), kwargs)
    if not is_map and hasattr(obj, "get_chemical_symbols") and hasattr(obj, "get_positions"):
        return _structure_to_panel(from_ase(obj), kwargs)

    # Sequence of frames with explicit mode="rdf" | "msd" | "structure" -> MD trajectory panel
    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)) and "mode" in kwargs:
        mode = str(kwargs.pop("mode"))
        return _trajectory_to_panel(obj, mode, kwargs)

    # Sequence of spacegroup numbers (1..230) or list of structures -> matter.spacegroup_bar
    if _is_spacegroup_or_structure_sequence(obj):
        spgs = from_pymatviz_spacegroups(obj)
        return _call_spacegroup_bar(spgs, kwargs)

    # (c) Plotly go.Figure or {"data": [...], "layout": {...}}
    plotly_dict = _as_plotly_dict(obj)
    if plotly_dict is not None:
        return _plotly_to_panel(plotly_dict, kwargs)

    # Dict-encoded chem_pot or pymatgen structure as final convenience
    if is_map and "domains" in obj:
        cp_kw = from_pymatgen_chem_pot(obj)
        cp_kw.update(kwargs)
        return chem_pot(**cp_kw)
    if is_map and "sites" in obj:
        return _structure_to_panel(from_pymatgen(obj), kwargs)

    fail(
        f"from_pymatviz: unsupported object of type {type(obj).__name__}.",
        fix_hint=(
            "Pass a pymatviz widget (StructureWidget, TrajectoryWidget, ConvexHullWidget, "
            "ChemPotDiagramWidget, BrillouinZoneWidget, BandStructureWidget, BandsAndDosWidget, "
            "DosWidget, XrdWidget, PeriodicTableWidget), a pymatgen/ASE/phonopy object, "
            "a spacegroup sequence / structure list, or a recognizable pymatviz Plotly figure."
        ),
    )


# --------------------------------------------------------------------------- #
# Public API: to_pymatviz_payload & to_pymatviz
# --------------------------------------------------------------------------- #


def _lattice_dict(cell: np.ndarray) -> dict[str, Any]:
    mat = np.asarray(cell, dtype=float)
    a, b, c = (float(np.linalg.norm(mat[i])) for i in range(3))

    def _ang(u: np.ndarray, v: np.ndarray) -> float:
        denom = float(np.linalg.norm(u) * np.linalg.norm(v))
        if denom <= 1e-12:
            return 90.0
        return math.degrees(math.acos(max(-1.0, min(1.0, float(u @ v) / denom))))

    return {
        "matrix": [[round(float(v), 6) for v in row] for row in mat],
        "a": round(a, 6),
        "b": round(b, 6),
        "c": round(c, 6),
        "alpha": round(_ang(mat[1], mat[2]), 4),
        "beta": round(_ang(mat[0], mat[2]), 4),
        "gamma": round(_ang(mat[0], mat[1]), 4),
        "volume": round(abs(float(np.linalg.det(mat))), 6),
        "pbc": [True, True, True],
    }


def _structure_to_pmg_dict(
    symbols: Sequence[str],
    coords: np.ndarray,
    cell: np.ndarray | None = None,
    occupancy: np.ndarray | None = None,
) -> dict[str, Any]:
    cart = np.asarray(coords, dtype=float)
    occ = np.asarray(occupancy, dtype=float) if occupancy is not None else np.ones(len(symbols), dtype=float)
    frac = np.linalg.solve(cell.T, cart.T).T if cell is not None else None
    sites: list[dict[str, Any]] = []
    for i, (sym, xyz, oc) in enumerate(zip(symbols, cart, occ, strict=True)):
        clean_sym = _norm_symbol(str(sym).split("_", 1)[0]) or str(sym)
        site: dict[str, Any] = {
            "species": [{"element": clean_sym, "occu": round(float(oc), 6)}],
            "xyz": [round(float(v), 6) for v in xyz],
            "label": str(sym),
        }
        if frac is not None:
            site["abc"] = [round(float(v), 6) for v in frac[i]]
        sites.append(site)
    out: dict[str, Any] = {"sites": sites}
    if cell is not None:
        out["lattice"] = _lattice_dict(cell)
    return out


def _camera_position_from_angles(azim: float, elev: float, radius: float = 12.0) -> list[float]:
    """Convert mintmatter ``(azim, elev)`` view angles into a 3D camera position vector."""
    v = rotation_matrix(float(azim), float(elev), 0.0)[2]
    return [round(float(radius * c), 5) for c in v]


def _panel_to_payload(panel: Panel, overrides: dict[str, Any]) -> dict[str, Any]:
    kind = str(getattr(panel, "kind", "") or "")
    pdata = panel_data(panel)

    if kind in ("matter.crystal", "matter.molecule3d"):
        uc = pdata.get("unit_cell")
        cell = pdata.get("cell")
        if uc is not None and cell is not None:
            symbols = uc["symbols"]
            coords = np.asarray(uc["coords"], dtype=float)
        else:
            symbols = pdata["symbols"]
            coords = np.asarray(pdata["coords"], dtype=float)
        struct_dict = _structure_to_pmg_dict(
            symbols,
            coords,
            cell=np.asarray(cell, dtype=float) if cell is not None else None,
        )
        kw: dict[str, Any] = {"structure": struct_dict}
        view = pdata.get("view")
        if isinstance(view, Mapping):
            if view.get("azim") is not None and view.get("elev") is not None:
                extent = float(np.ptp(coords)) if coords.size else 5.0
                dist = max(10.0, 2.5 * max(extent, 1.0))
                kw["camera_position"] = _camera_position_from_angles(view["azim"], view["elev"], radius=dist)
            if view.get("zone_axis") is not None:
                kw["zone_axis"] = [int(v) for v in view["zone_axis"]]
        kw.update(overrides)
        return {"widget": "StructureWidget", "kwargs": kw}

    if kind == "matter.chem_pot":
        doms = {
            str(k): [[round(float(x), 5), round(float(y), 5)] for x, y in np.asarray(v, dtype=float)]
            for k, v in pdata["domains"].items()
        }
        kw = {"domains": doms}
        el_a = pdata.get("xlabel")
        el_b = pdata.get("ylabel")
        if el_a and el_b:
            kw["elements"] = [str(el_a), str(el_b)]
        elif el_a:
            kw["xlabel"] = str(el_a)
        elif el_b:
            kw["ylabel"] = str(el_b)
        if pdata.get("limits") is not None:
            (x0, x1), (y0, y1) = pdata["limits"]
            kw["limits"] = [[float(x0), float(x1)], [float(y0), float(y1)]]
        if pdata.get("highlight") is not None:
            kw["highlight"] = str(pdata["highlight"])
        if pdata.get("unit"):
            kw["unit"] = str(pdata["unit"])
        kw.update(overrides)
        return {"widget": "ChemPotDiagramWidget", "kwargs": kw}

    if kind == "matter.brillouin_zone":
        cell = np.asarray(pdata["cell"], dtype=float)
        kw = {
            "structure": {"lattice": _lattice_dict(cell), "sites": []},
            "cell": [[round(float(v), 6) for v in row] for row in cell],
        }
        if pdata.get("k_labels") and pdata.get("k_frac") is not None:
            k_frac = np.asarray(pdata["k_frac"], dtype=float)
            kw["k_path"] = [
                [str(lbl), [round(float(c), 6) for c in vec]]
                for lbl, vec in zip(pdata["k_labels"], k_frac, strict=True)
            ]
        if pdata.get("segments"):
            kw["segments"] = [[int(i) for i in seg] for seg in pdata["segments"]]
        view = pdata.get("view")
        if isinstance(view, Sequence) and len(view) == 2:
            el_deg, az_deg = float(view[0]), float(view[1])
            kw["camera_position"] = _camera_position_from_angles(az_deg, el_deg, radius=6.0)
        kw.update(overrides)
        return {"widget": "BrillouinZoneWidget", "kwargs": kw}

    if kind == "matter.xrd":
        tt = np.asarray(pdata["two_theta"], dtype=float).tolist()
        inten = np.asarray(pdata.get("intensity_normalised", pdata["intensity"]), dtype=float).tolist()
        name = str(pdata.get("phase") or pdata.get("reference_label") or "XRD")
        pat_entry: dict[str, Any] = {"x": tt, "y": inten}
        if pdata.get("peaks"):
            pat_entry["peaks"] = [[float(p), str(lbl)] for p, lbl in pdata["peaks"]]
        if pdata.get("wavelength") is not None:
            pat_entry["wavelength"] = float(pdata["wavelength"])
        patterns: dict[str, Any] = {name: pat_entry}
        if pdata.get("calculated") is not None:
            calc = np.asarray(pdata["calculated"], dtype=float)
            top = float(np.nanmax(pdata["intensity"])) or 1.0
            patterns[f"{name} (calc)"] = {"x": tt, "y": (calc / (top / 100.0)).tolist()}
        kw = {"patterns": patterns}
        if pdata.get("wavelength") is not None:
            kw["wavelength"] = float(pdata["wavelength"])
        kw.update(overrides)
        return {"widget": "XrdWidget", "kwargs": kw}

    if kind == "matter.convex_hull":
        xs = np.asarray(pdata["x"], dtype=float)
        efs = np.asarray(pdata["formation_energy"], dtype=float)
        ehs = np.asarray(pdata["e_above_hull"], dtype=float)
        labels = list(pdata["labels"])
        el_a, el_b = pdata["endmembers"]
        entries: list[dict[str, Any]] = []
        for xi, efi, ehi, lbl in zip(xs, efs, ehs, labels, strict=True):
            comp: dict[str, float] = {}
            if 1.0 - float(xi) > 1e-9:
                comp[str(el_a)] = round(1.0 - float(xi), 6)
            if float(xi) > 1e-9:
                comp[str(el_b)] = round(float(xi), 6)
            entries.append(
                {
                    "composition": comp,
                    "energy": float(efi),
                    "e_form_per_atom": float(efi),
                    "e_above_hull": float(ehi),
                    "name": str(lbl),
                }
            )
        kw = {"entries": entries}
        kw.update(overrides)
        return {"widget": "ConvexHullWidget", "kwargs": kw}

    if kind == "matter.ternary":
        comps = np.asarray(pdata["compositions"], dtype=float)
        labels = list(pdata["labels"])
        stable = list(pdata["stable"])
        corners = tuple(str(c) for c in pdata["corners"])
        entries = []
        for comp_vec, lbl, st in zip(comps, labels, stable, strict=True):
            comp = {corners[k]: round(float(comp_vec[k]), 6) for k in range(3) if float(comp_vec[k]) > 1e-9}
            entries.append(
                {
                    "composition": comp,
                    "energy": 0.0 if st else 0.05,
                    "e_form_per_atom": 0.0 if st else 0.05,
                    "is_stable": bool(st),
                    "name": str(lbl),
                }
            )
        kw = {"entries": entries}
        kw.update(overrides)
        return {"widget": "ConvexHullWidget", "kwargs": kw}

    if kind == "matter.band_dos":
        ef = float(pdata["fermi"])
        k_dist = np.asarray(pdata["k_dist"], dtype=float).tolist()
        bands_abs = (np.asarray(pdata["bands"], dtype=float) + ef).tolist()
        k_ticks = [[float(p), str(lbl)] for p, lbl in pdata.get("k_ticks") or ()]
        bs_payload: dict[str, Any] = {
            "distance": k_dist,
            "bands": {"1": bands_abs},
            "efermi": ef,
            "k_ticks": k_ticks,
        }
        pdos = pdata.get("pdos") or {}
        dos_e = pdata.get("dos_energy")
        if dos_e is not None and pdos:
            dos_e_abs = (np.asarray(dos_e, dtype=float) + ef).tolist()
            total = np.sum([np.asarray(v, dtype=float) for v in pdos.values()], axis=0).tolist()
            dos_payload = {
                "energies": dos_e_abs,
                "efermi": ef,
                "densities": {"1": total},
                "pdos": {str(k): np.asarray(v, dtype=float).tolist() for k, v in pdos.items()},
            }
            kw = {"band_structs": {"Band structure": bs_payload}, "dos": dos_payload}
            kw.update(overrides)
            return {"widget": "BandsAndDosWidget", "kwargs": kw}
        kw = {"band_structs": {"Band structure": bs_payload}}
        kw.update(overrides)
        return {"widget": "BandStructureWidget", "kwargs": kw}

    if kind == "matter.phonon":
        q_dist = np.asarray(pdata["q_dist"], dtype=float).tolist()
        freqs = np.asarray(pdata["frequencies"], dtype=float).tolist()
        q_ticks = [[float(p), str(lbl)] for p, lbl in pdata.get("q_ticks") or ()]
        unit = str(pdata.get("unit") or "THz")
        names = list(pdata.get("names") or ["DFT"])
        band_structs: dict[str, Any] = {
            names[0]: {
                "distance": q_dist,
                "frequencies": freqs,
                "q_ticks": q_ticks,
                "unit": unit,
            }
        }
        if pdata.get("overlay") is not None and len(names) >= 2:
            band_structs[names[1]] = {
                "distance": q_dist,
                "frequencies": np.asarray(pdata["overlay"], dtype=float).tolist(),
                "q_ticks": q_ticks,
                "unit": unit,
            }
        dos_f = pdata.get("dos_frequency")
        dos_v = pdata.get("dos")
        if dos_f is not None and dos_v is not None:
            kw = {
                "band_structs": band_structs,
                "dos": {
                    "frequencies": np.asarray(dos_f, dtype=float).tolist(),
                    "densities": np.asarray(dos_v, dtype=float).tolist(),
                    "unit": unit,
                },
                "units": unit,
            }
            kw.update(overrides)
            return {"widget": "BandsAndDosWidget", "kwargs": kw}
        kw = {"band_structs": band_structs, "units": unit}
        kw.update(overrides)
        return {"widget": "BandStructureWidget", "kwargs": kw}

    if kind == "matter.periodic_table":
        split_mode = pdata.get("split_mode")
        tile_mode = pdata.get("tile_mode")
        raw_vals = pdata["values"]
        if tile_mode == "scatter":
            vals = {}
            for k, v in raw_vals.items():
                if isinstance(v, Mapping) and "x" in v and "y" in v:
                    xs_v, ys_v = v["x"], v["y"]
                elif isinstance(v, Sequence) and len(v) == 2 and isinstance(v[0], (Sequence, np.ndarray)):
                    xs_v, ys_v = v[0], v[1]
                else:
                    arr = np.asarray(v, dtype=float)
                    xs_v, ys_v = arr[:, 0], arr[:, 1]
                vals[str(k)] = [[float(x) for x in xs_v], [float(y) for y in ys_v]]
        elif tile_mode == "hist":
            vals = {str(k): [float(x) for x in v] for k, v in raw_vals.items()}
        elif split_mode in (2, 4):
            vals = {str(k): [None if x is None else float(x) for x in v] for k, v in raw_vals.items()}
        else:
            vals = {str(k): float(v) for k, v in raw_vals.items()}
        kw = {"heatmap_values": vals}
        label = str(pdata.get("label") or "")
        unit = str(pdata.get("unit") or "")
        if label:
            kw["color_scale_title"] = f"{label} ({unit})" if unit else label
        if pdata.get("vmin") is not None and pdata.get("vmax") is not None:
            kw["color_scale_range"] = [float(pdata["vmin"]), float(pdata["vmax"])]
        if pdata.get("split_labels"):
            kw["split_labels"] = [str(s) for s in pdata["split_labels"]]
        if tile_mode == "hist":
            kw["tile_mode"] = "hist"
            edges = pdata.get("hist_edges")
            if edges is not None and len(edges) >= 2:
                kw["bins"] = int(len(edges) - 1)
                kw["x_range"] = [float(edges[0]), float(edges[-1])]
            elif pdata.get("bins") is not None:
                kw["bins"] = int(pdata["bins"])
                if pdata.get("x_range") is not None:
                    xr = pdata["x_range"]
                    kw["x_range"] = [float(xr[0]), float(xr[1])]
        elif tile_mode == "scatter":
            kw["tile_mode"] = "scatter"
            pspec = getattr(panel, "spec", None) or {}
            xr = pdata.get("x_range") if pdata.get("x_range") is not None else pspec.get("x_range")
            yr = pdata.get("y_range") if pdata.get("y_range") is not None else pspec.get("y_range")
            if xr is not None:
                kw["x_range"] = [float(xr[0]), float(xr[1])]
            if yr is not None:
                kw["y_range"] = [float(yr[0]), float(yr[1])]
            xl = pdata.get("x_label") or pspec.get("x_label")
            yl = pdata.get("y_label") or pspec.get("y_label")
            if xl:
                kw["x_label"] = str(xl)
            if yl:
                kw["y_label"] = str(yl)
            pl = pdata.get("parity_line") if pdata.get("parity_line") is not None else pspec.get("parity_line")
            if pl is not None:
                kw["parity_line"] = bool(pl)
        kw.update(overrides)
        return {"widget": "PeriodicTableWidget", "kwargs": kw}

    if kind == "matter.cumulative_error":
        raw_errs = pdata.get("series") or pdata.get("errors") or {}
        if isinstance(raw_errs, Mapping):
            errs_out = {str(k): [float(v) for v in np.asarray(vals, dtype=float)] for k, vals in raw_errs.items()}
        else:
            errs_out = [float(v) for v in np.asarray(raw_errs, dtype=float)]
        kw = {"errors": errs_out}
        if pdata.get("unit"):
            kw["unit"] = str(pdata["unit"])
        if pdata.get("threshold") is not None:
            kw["threshold"] = float(pdata["threshold"])
        if pdata.get("threshold_label"):
            kw["threshold_label"] = str(pdata["threshold_label"])
        kw.update(overrides)
        return {"widget": "CumulativeErrorPlot", "kwargs": kw}

    fail(
        f"to_pymatviz_payload: panel kind {kind!r} has no matching pymatviz widget.",
        fix_hint=(
            "Supported panel kinds: matter.crystal, matter.molecule3d, matter.chem_pot, "
            "matter.brillouin_zone, matter.xrd, matter.convex_hull, matter.ternary, "
            "matter.band_dos, matter.phonon, matter.periodic_table, matter.cumulative_error."
        ),
    )


def to_pymatviz_payload(obj: Any, **overrides: Any) -> dict[str, Any]:
    """Convert a ``mintmatter`` dataset, panel, or figure into a ``pymatviz.widgets`` JSON payload.

    Returns ``{"widget": "<WidgetClassName>", "kwargs": {...}}`` for a dataset, panel, or
    single-panel figure, or ``{panel_key: {"widget": ..., "kwargs": ...}}`` for a multi-panel
    figure (``Explanation`` / ``Manuscript``). Requires zero optional dependencies.
    """
    if isinstance(obj, Structure):
        kw: dict[str, Any] = {
            "structure": _structure_to_pmg_dict(obj.symbols, obj.cart, cell=obj.cell, occupancy=obj.occupancy)
        }
        kw.update(overrides)
        return {"widget": "StructureWidget", "kwargs": kw}

    if isinstance(obj, Pattern):
        pat_entry: dict[str, Any] = {"x": obj.x.tolist(), "y": obj.y.tolist()}
        if obj.wavelength is not None:
            pat_entry["wavelength"] = float(obj.wavelength)
        if obj.source and obj.source.get("peaks"):
            pat_entry["peaks"] = [[float(p), str(lbl)] for p, lbl in obj.source["peaks"]]
        if obj.source and obj.source.get("d_hkls"):
            pat_entry["d_hkls"] = [float(d) for d in obj.source["d_hkls"]]
        kw = {"patterns": {"Pattern": pat_entry}}
        if obj.wavelength is not None:
            kw["wavelength"] = float(obj.wavelength)
        kw.update(overrides)
        return {"widget": "XrdWidget", "kwargs": kw}

    if isinstance(obj, Panel):
        return _panel_to_payload(obj, overrides)

    # Explanation or Manuscript
    exp = getattr(obj, "explanation", obj)
    panels = getattr(exp, "panels", None)
    if isinstance(panels, Mapping) and panels:
        if len(panels) == 1:
            return _panel_to_payload(next(iter(panels.values())), overrides)
        return {str(k): _panel_to_payload(p, overrides) for k, p in panels.items()}

    fail(
        f"to_pymatviz_payload: unsupported object of type {type(obj).__name__}.",
        fix_hint="Pass a mintmatter Structure, Pattern, supported Panel, or Explanation / Manuscript.",
    )


def to_pymatviz(obj: Any, **overrides: Any) -> Any:
    """Instantiate a live ``pymatviz.widgets`` widget from a ``mintmatter`` dataset, panel, or figure.

    Uses :func:`to_pymatviz_payload` and instantiates ``pymatviz.widgets.<WidgetClass>(**kwargs)``
    if ``pymatviz`` is installed; otherwise raises :class:`mintfig.ExplainError` with an install
    or version-upgrade hint and suggests :func:`to_pymatviz_payload`.
    """
    payload = to_pymatviz_payload(obj, **overrides)
    try:
        import pymatviz.widgets as pmv_widgets  # type: ignore[import-not-found]
    except (ImportError, AttributeError):
        fail(
            "to_pymatviz: optional dependency `pymatviz.widgets` is not available.",
            fix_hint=(
                "Install or upgrade it with `pip install -U 'mintmatter[pymatviz]'` (MatterViz widgets "
                "require pymatviz>=0.15), or call `mm.to_pymatviz_payload(...)` for the JSON payload with zero dependencies."
            ),
        )

    def _build(spec: Mapping[str, Any]) -> Any:
        widget_name = str(spec["widget"])
        cls = getattr(pmv_widgets, widget_name, None)
        if cls is None:
            fail(
                f"to_pymatviz: installed pymatviz.widgets has no {widget_name!r}.",
                fix_hint=(
                    f"{widget_name} is missing from this version of pymatviz; upgrade with "
                    "`pip install -U 'mintmatter[pymatviz]'` or call `mm.to_pymatviz_payload(...)` "
                    "to inspect/pass the widget payload directly."
                ),
            )
        try:
            return cls(**spec["kwargs"])
        except (TypeError, AttributeError) as exc:
            fail(
                f"to_pymatviz: installed pymatviz.widgets.{widget_name} rejected payload arguments ({exc}).",
                fix_hint=(
                    f"This pymatviz version may use a different {widget_name} signature; upgrade with "
                    "`pip install -U 'mintmatter[pymatviz]'` or use `mm.to_pymatviz_payload(...)`."
                ),
            )

    if "widget" in payload and "kwargs" in payload:
        return _build(payload)
    return {k: _build(v) for k, v in payload.items()}
