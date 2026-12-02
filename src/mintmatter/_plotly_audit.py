"""Materials & chemistry domain auditing and mechanical fixing for Plotly ``go.Figure`` objects.

Zero hard dependency on ``plotly``, ``kaleido``, or ``pymatviz``: inspects the
JSON-serializable ``fig.to_dict()`` representation (``data`` + ``layout``) using
the same rule IDs, severities, ``blocks_ship`` flags, ``basis``, ``fix_hint``,
and ``matter_rules_checked`` schema as :func:`mintmatter.check_matter` and
:func:`mintmatter.fix`.
"""

from __future__ import annotations

import contextlib
import copy
import html
import math
import pickle
import re
from collections.abc import Mapping, Sequence
from typing import Any

import mintfig as mint
import numpy as np
from mintfig._plotly_check import (
    _as_float,
    _axis_layout_key,
    _flatten_numeric,
    _layout_coloraxes,
    _paired_numeric,
    _subplot_groups,
    detect_colorscale_name,
    extract_plotly_text,
    is_banned_colorscale,
    is_plotly_figure,
    plotly_to_dict,
    strip_html,
)

from .rules import RULES
from .rules._base import fmt, label_has_unit, plain
from .rules.diffraction import _RADIATION_RE, _XRD_AXIS_RE
from .rules.electrochem import _NYQUIST_X_RE, _NYQUIST_Y_RE
from .rules.electronic import _FERMI_RE
from .rules.general import _RAW_MARKUP, DIVERGING_CMAPS
from .rules.parity import _ERROR_RE, _PARITY_RE, _R2_RE
from .rules.spectroscopy import _RAMAN, _REVERSED_AXIS_HINTS
from .rules.thermo import _ENERGY_UNIT_RE, _HULL_LABEL_RE, _HULL_SYMBOL_RE

__all__ = [
    "PLOTLY_REPLACEMENT_CMAP",
    "_copy_plotly",
    "_plotly_to_preview_figure",
    "check_plotly_matter",
    "fix_plotly_matter",
    "is_plotly_figure",
]

PLOTLY_REPLACEMENT_CMAP = "Viridis"

_PLOTLY_DIVERGING_CMAPS = frozenset(
    {c.lower() for c in DIVERGING_CMAPS}
    | {
        "balance",
        "delta",
        "curl",
        "tropic",
        "armyrose",
        "fall",
        "geyser",
        "temps",
        "tealrose",
        "earth",
        "edge",
        "picnic",
    }
)
_PARITY_PLOTLY_RE = re.compile(
    _PARITY_RE.pattern + r"|\b(?:actual|target)\b",
    re.IGNORECASE,
)
_N_PLOTLY_RE = re.compile(r"\b[nN]\s*=\s*\d")
_PER_ATOM_PLOTLY_RE = re.compile(r"/\s*atom|atom\s*(?:[⁻^]\s*-?¹?1?|-\s*1)|per\s+atom", re.IGNORECASE)
_BAND_DOS_RE = re.compile(r"\bband|\bDOS\b|density\s+of\s+states", re.IGNORECASE)
_ENERGY_AXIS_RE = re.compile(r"\beV\b|energy", re.IGNORECASE)
_HULL_TITLE_RE = re.compile(r"convex\s+hull|phase\s+diagram|formation\s+energy", re.IGNORECASE)

_RULE_IDS: tuple[str, ...] = (
    "matter_banned_colormap",
    "matter_diverging_not_centred",
    "matter_axis_missing_unit",
    "matter_raw_markup",
    "matter_axis_not_reversed",
    "matter_parity_not_square",
    "matter_parity_r2_only",
    "matter_parity_missing_n",
    "matter_xrd_missing_radiation",
    "matter_band_missing_fermi",
    "matter_hull_units",
    "matter_nyquist_not_equal",
)


def _rule_meta(rule_id: str) -> Any:
    for r in RULES:
        if r.id == rule_id and r.tier == "heuristic":
            return r
    for r in RULES:
        if r.id == rule_id:
            return r
    raise KeyError(f"Unknown mintmatter rule id: {rule_id!r}")


def _make_issue(
    rule_id: str,
    message: str,
    axes: int | None,
    *,
    where: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    r = _rule_meta(rule_id)
    out: dict[str, Any] = {
        "rule": r.id,
        "severity": r.severity,
        "blocks_ship": r.blocks_ship,
        "message": message,
        "fix_hint": r.fix_hint,
        "axes": axes,
        "tier": "heuristic",
        "basis": r.basis,
    }
    combined_where: dict[str, Any] = {}
    if r.part:
        combined_where["part"] = r.part
    if where:
        combined_where.update(where)
    if combined_where:
        out["where"] = combined_where
    return out


def _plain_plotly(text: str) -> str:
    """Plain text from Plotly HTML/mathtext string."""
    return plain(strip_html(text))


def _raw_markup_plotly(text: str) -> str | None:
    """Detect raw ``_`` / ``^`` markup while ignoring valid Plotly HTML tags and ``$...$`` math."""
    no_math = re.sub(r"(?<!\\)\$[^$]*(?<!\\)\$", " ", str(text or ""))
    # Strip HTML tags (<sub>, <sup>, <b>, <i>, <span>, <br>, etc.) so valid HTML never triggers.
    no_html = strip_html(no_math)
    m = _RAW_MARKUP.search(no_html)
    return m.group(0) if m else None


def _all_figure_texts(data: Sequence[Mapping[str, Any]], layout: Mapping[str, Any]) -> list[str]:
    texts: list[str] = []
    title = extract_plotly_text(layout.get("title"))
    if title.strip():
        texts.append(title)
    for k, v in layout.items():
        if re.match(r"^[xy]axis\d*$", str(k)) and isinstance(v, Mapping):
            t = extract_plotly_text(v.get("title"))
            if t.strip():
                texts.append(t)
            for tt in v.get("ticktext") or ():
                s = str(tt or "").strip()
                if s:
                    texts.append(s)
    for ann in layout.get("annotations") or ():
        if isinstance(ann, Mapping) and ann.get("visible") is not False:
            t = extract_plotly_text(ann)
            if t.strip():
                texts.append(t)
    for ca in _layout_coloraxes(layout).values():
        cb = ca.get("colorbar") if isinstance(ca.get("colorbar"), Mapping) else {}
        t = extract_plotly_text(cb.get("title"))
        if t.strip():
            texts.append(t)
    for tr in data:
        if not isinstance(tr, Mapping) or tr.get("visible") is False:
            continue
        name = str(tr.get("name") or "").strip()
        if name:
            texts.append(name)
        ttext = tr.get("text")
        if isinstance(ttext, str) and ttext.strip():
            texts.append(ttext)
        elif isinstance(ttext, Sequence) and not isinstance(ttext, (str, bytes)):
            for item in ttext:
                s = str(item or "").strip()
                if s:
                    texts.append(s)
    return list(dict.fromkeys(texts))


def _subplot_axis_cfgs(layout: Mapping[str, Any], xref: str, yref: str) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    xk = _axis_layout_key(xref)
    yk = _axis_layout_key(yref)
    xc = layout.get(xk)
    yc = layout.get(yk)
    return (xc if isinstance(xc, Mapping) else {}), (yc if isinstance(yc, Mapping) else {})


def _is_numeric_plotly_axis(
    axis: str,
    ax_cfg: Mapping[str, Any],
    traces: Sequence[Mapping[str, Any]],
) -> bool:
    if ax_cfg.get("visible") is False:
        return False
    ax_type = str(ax_cfg.get("type") or "").lower()
    if ax_type in {"category", "multicategory", "date"}:
        return False
    if ax_type in {"linear", "log"}:
        return True
    ax_range = ax_cfg.get("range")
    if (
        isinstance(ax_range, Sequence)
        and len(ax_range) == 2
        and _as_float(ax_range[0]) is not None
        and _as_float(ax_range[1]) is not None
    ):
        return True
    for tr in traces:
        ttype = str(tr.get("type") or "scatter").lower()
        orient = str(tr.get("orientation") or "v").lower()
        if ttype in {"bar", "box", "violin"} and (
            (orient == "v" and axis == "x") or (orient == "h" and axis == "y")
        ):
            # Check if category values are non-numeric strings
            raw = tr.get(axis)
            if (
                isinstance(raw, Sequence)
                and not isinstance(raw, (str, bytes))
                and raw
                and all(_as_float(v) is None for v in raw)
            ):
                return False
        raw = tr.get(axis)
        if raw is not None and not isinstance(raw, (str, bytes)):
            vals = _flatten_numeric(raw)
            if vals:
                return True
    return False


def _trace_scalar_values(trace: Mapping[str, Any]) -> list[float]:
    if trace.get("z") is not None:
        return _flatten_numeric(trace["z"])
    marker = trace.get("marker")
    if isinstance(marker, Mapping) and marker.get("color") is not None and not isinstance(marker["color"], (str, bytes)):
        return _flatten_numeric(marker["color"])
    return []


def _trace_color_info(
    trace: Mapping[str, Any],
    layout: Mapping[str, Any],
) -> list[tuple[Any, float | None, float | None, float | None]]:
    """Return ``[(colorscale, cmid, cmin, cmax), ...]`` for a trace (direct or via coloraxis)."""
    coloraxes = _layout_coloraxes(layout)
    entries: list[tuple[Any, float | None, float | None, float | None]] = []

    if trace.get("colorscale") is not None:
        entries.append((
            trace["colorscale"],
            _as_float(trace.get("zmid") if trace.get("zmid") is not None else trace.get("cmid")),
            _as_float(trace.get("zmin") if trace.get("zmin") is not None else trace.get("cmin")),
            _as_float(trace.get("zmax") if trace.get("zmax") is not None else trace.get("cmax")),
        ))
    marker = trace.get("marker")
    if isinstance(marker, Mapping):
        if marker.get("colorscale") is not None:
            entries.append((
                marker["colorscale"],
                _as_float(marker.get("cmid")),
                _as_float(marker.get("cmin")),
                _as_float(marker.get("cmax")),
            ))
        mca = marker.get("coloraxis")
        if isinstance(mca, str) and mca in coloraxes:
            ca = coloraxes[mca]
            if ca.get("colorscale") is not None:
                entries.append((
                    ca["colorscale"],
                    _as_float(ca.get("cmid")),
                    _as_float(ca.get("cmin")),
                    _as_float(ca.get("cmax")),
                ))
    tca = trace.get("coloraxis")
    if isinstance(tca, str) and tca in coloraxes:
        ca = coloraxes[tca]
        if ca.get("colorscale") is not None:
            entries.append((
                ca["colorscale"],
                _as_float(ca.get("cmid")),
                _as_float(ca.get("cmin")),
                _as_float(ca.get("cmax")),
            ))
    line = trace.get("line")
    if isinstance(line, Mapping) and line.get("colorscale") is not None:
        entries.append((line["colorscale"], _as_float(line.get("cmid")), _as_float(line.get("cmin")), _as_float(line.get("cmax"))))
    return entries


def _is_parity_subplot(x_plain: str, y_plain: str) -> bool:
    return bool(
        x_plain
        and y_plain
        and x_plain != y_plain
        and _PARITY_PLOTLY_RE.search(x_plain)
        and _PARITY_PLOTLY_RE.search(y_plain)
    )


def _is_nyquist_subplot(x_plain: str, y_plain: str) -> bool:
    return bool(_NYQUIST_X_RE.search(x_plain) and _NYQUIST_Y_RE.search(y_plain))


def _has_equal_aspect(x_cfg: Mapping[str, Any], y_cfg: Mapping[str, Any], xref: str, yref: str) -> bool:
    def _ratio_one(val: Any) -> bool:
        if val is None:
            return True
        f = _as_float(val)
        return f is not None and abs(f - 1.0) <= 0.03

    if str(y_cfg.get("scaleanchor") or "") == xref and _ratio_one(y_cfg.get("scaleratio")):
        return True
    return bool(str(x_cfg.get("scaleanchor") or "") == yref and _ratio_one(x_cfg.get("scaleratio")))


def _has_fermi_shape_or_trace(
    traces: Sequence[Mapping[str, Any]],
    layout: Mapping[str, Any],
    xref: str,
    yref: str,
) -> bool:
    for shp in layout.get("shapes") or ():
        if not isinstance(shp, Mapping) or shp.get("type", "line") != "line":
            continue
        y0, y1 = _as_float(shp.get("y0")), _as_float(shp.get("y1"))
        x0, x1 = _as_float(shp.get("x0")), _as_float(shp.get("x1"))
        s_yref = str(shp.get("yref") or "y")
        s_xref = str(shp.get("xref") or "x")
        if y0 is not None and y1 is not None and abs(y0) < 1e-9 and abs(y1) < 1e-9 and s_yref in {yref, "y"}:
            return True
        if x0 is not None and x1 is not None and abs(x0) < 1e-9 and abs(x1) < 1e-9 and s_xref in {xref, "x"}:
            return True
    for tr in traces:
        name = _plain_plotly(str(tr.get("name") or ""))
        if _FERMI_RE.search(name):
            return True
    return False


def _subplot_domains(
    groups: Sequence[tuple[str, str, list[Mapping[str, Any]]]],
    layout: Mapping[str, Any],
) -> tuple[list[tuple[float, float, float, float]], bool]:
    """Return ``([(x0, x1, y0, y1), ...], has_explicit_domains)`` for all subplots."""
    n = len(groups)
    has_explicit = False
    raw_domains: list[tuple[tuple[float, float] | None, tuple[float, float] | None]] = []
    for xref, yref, _ in groups:
        xc, yc = _subplot_axis_cfgs(layout, xref, yref)
        xd = xc.get("domain")
        yd = yc.get("domain")
        xd_pair: tuple[float, float] | None = None
        yd_pair: tuple[float, float] | None = None
        if isinstance(xd, Sequence) and len(xd) == 2:
            a, b = _as_float(xd[0]), _as_float(xd[1])
            if a is not None and b is not None and 0.0 <= a < b <= 1.0:
                xd_pair = (a, b)
                has_explicit = True
        if isinstance(yd, Sequence) and len(yd) == 2:
            a, b = _as_float(yd[0]), _as_float(yd[1])
            if a is not None and b is not None and 0.0 <= a < b <= 1.0:
                yd_pair = (a, b)
                has_explicit = True
        raw_domains.append((xd_pair, yd_pair))

    if has_explicit:
        return [
            (xd[0] if xd else 0.0, xd[1] if xd else 1.0, yd[0] if yd else 0.0, yd[1] if yd else 1.0)
            for xd, yd in raw_domains
        ], True

    # Synthesize uniform grid domains when none are explicitly given
    if n <= 1:
        return [(0.0, 1.0, 0.0, 1.0)], False
    ncols = 2
    nrows = math.ceil(n / ncols)
    out: list[tuple[float, float, float, float]] = []
    for idx in range(n):
        r, c = divmod(idx, ncols)
        x0 = c / ncols
        x1 = (c + 1) / ncols
        y1 = 1.0 - r / nrows
        y0 = 1.0 - (r + 1) / nrows
        out.append((x0, x1, y0, y1))
    return out, False


def _parse_axis_ref(ref: Any) -> tuple[str, bool]:
    """Return ``(axis_ref, is_domain)`` for Plotly refs like ``'x2'``, ``'x2 domain'``, ``'paper'``."""
    s = str(ref or "").strip()
    if s.endswith(" domain"):
        return s[: -len(" domain")].strip(), True
    return s, False


def _match_annotation_subplot(
    ann: Mapping[str, Any],
    groups: Sequence[tuple[str, str, list[Mapping[str, Any]]]],
    domains: Sequence[tuple[float, float, float, float]],
) -> tuple[int, bool, bool, float, float] | None:
    """Match a Plotly annotation to a subplot.

    Returns ``(subplot_idx, x_is_axes_frac, y_is_axes_frac, x_coord, y_coord)`` or ``None``.
    """
    if not isinstance(ann, Mapping) or ann.get("visible") is False:
        return None
    ax_x = _as_float(ann.get("x"))
    ax_y = _as_float(ann.get("y"))
    xr_base, xr_dom = _parse_axis_ref(ann.get("xref") or "x")
    yr_base, yr_dom = _parse_axis_ref(ann.get("yref") or "y")

    # 1. Explicit axis reference (e.g. 'x2', 'x2 domain', 'y2', 'y2 domain')
    for idx, (xref, yref, _) in enumerate(groups):
        if xr_base == xref or yr_base == yref:
            if ax_x is None or ax_y is None:
                return (idx, True, True, 0.05, 0.95)
            return (idx, xr_dom or xr_base == "paper", yr_dom or yr_base == "paper", ax_x, ax_y)

    # 2. Paper coordinates -> locate owning subplot by domain
    if xr_base == "paper" and yr_base == "paper":
        if ax_x is None or ax_y is None:
            return (0, True, True, 0.05, 0.95)
        if len(groups) == 1:
            return (0, True, True, ax_x, ax_y)
        best_idx = 0
        best_dist = float("inf")
        for idx, (xd0, xd1, yd0, yd1) in enumerate(domains):
            dx = 0.0 if xd0 <= ax_x <= xd1 else min(abs(ax_x - xd0), abs(ax_x - xd1))
            # Allow subplot titles sitting just above yd1
            dy = 0.0 if yd0 <= ax_y <= yd1 + 0.08 else min(abs(ax_y - yd0), abs(ax_y - yd1))
            dist = math.hypot(dx, dy)
            if dist < best_dist:
                best_dist = dist
                best_idx = idx
        xd0, xd1, yd0, yd1 = domains[best_idx]
        lx = (ax_x - xd0) / max(xd1 - xd0, 1e-6)
        ly = (ax_y - yd0) / max(yd1 - yd0, 1e-6)
        return (best_idx, True, True, lx, ly)

    return None


def _subplot_raw_texts(
    idx: int,
    xref: str,
    yref: str,
    traces: Sequence[Mapping[str, Any]],
    layout: Mapping[str, Any],
    groups: Sequence[tuple[str, str, list[Mapping[str, Any]]]],
    domains: Sequence[tuple[float, float, float, float]],
) -> list[str]:
    """Raw texts belonging specifically to subplot ``idx`` (labels, ticks, traces, annotations)."""
    texts: list[str] = []
    xc, yc = _subplot_axis_cfgs(layout, xref, yref)
    for cfg in (xc, yc):
        t = extract_plotly_text(cfg.get("title"))
        if t.strip():
            texts.append(t)
        for tt in cfg.get("ticktext") or ():
            s = str(tt or "").strip()
            if s:
                texts.append(s)
    for ann in layout.get("annotations") or ():
        matched = _match_annotation_subplot(ann, groups, domains)
        if matched is not None and matched[0] == idx:
            t = extract_plotly_text(ann)
            if t.strip():
                texts.append(t)
    coloraxes = _layout_coloraxes(layout)
    for tr in traces:
        name = str(tr.get("name") or "").strip()
        if name:
            texts.append(name)
        ttext = tr.get("text")
        if isinstance(ttext, str) and ttext.strip():
            texts.append(ttext)
        elif isinstance(ttext, Sequence) and not isinstance(ttext, (str, bytes)):
            for item in ttext:
                s = str(item or "").strip()
                if s:
                    texts.append(s)
        for cb_owner in (tr, tr.get("marker") if isinstance(tr.get("marker"), Mapping) else {}):
            cb = cb_owner.get("colorbar") if isinstance(cb_owner, Mapping) else None
            if isinstance(cb, Mapping):
                t = extract_plotly_text(cb.get("title"))
                if t.strip():
                    texts.append(t)
        ca_ref = tr.get("coloraxis") or (
            tr.get("marker", {}).get("coloraxis") if isinstance(tr.get("marker"), Mapping) else None
        )
        if isinstance(ca_ref, str) and ca_ref in coloraxes:
            cb = coloraxes[ca_ref].get("colorbar")
            if isinstance(cb, Mapping):
                t = extract_plotly_text(cb.get("title"))
                if t.strip():
                    texts.append(t)
    return list(dict.fromkeys(texts))


def _run_plotly_rules(fig: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run the 12 materials heuristic rules on a Plotly figure dict (per-subplot aware)."""
    fig_dict = plotly_to_dict(fig)
    data = fig_dict["data"]
    layout = fig_dict["layout"]
    groups = _subplot_groups(data, layout)
    domains, _ = _subplot_domains(groups, layout)
    title_raw = extract_plotly_text(layout.get("title"))
    title_plain = _plain_plotly(title_raw)
    coloraxes = _layout_coloraxes(layout)

    counts: dict[str, list[int]] = {rid: [0, 0] for rid in _RULE_IDS}  # [applied, found]
    issues: list[dict[str, Any]] = []

    def _record(rule_id: str, applied: bool, findings: list[tuple[str, int | None, Mapping[str, Any] | None]]) -> None:
        if applied:
            counts[rule_id][0] += 1
        for msg, ax_idx, where in findings:
            counts[rule_id][1] += 1
            issues.append(_make_issue(rule_id, msg, ax_idx, where=where))

    # Track which layout coloraxes are explicitly referenced by any trace
    all_referenced_ca: set[str] = set()
    for tr in data:
        if not isinstance(tr, Mapping):
            continue
        if isinstance(tr.get("coloraxis"), str):
            all_referenced_ca.add(tr["coloraxis"])
        if isinstance(tr.get("marker"), Mapping) and isinstance(tr["marker"].get("coloraxis"), str):
            all_referenced_ca.add(tr["marker"]["coloraxis"])

    for idx, (xref, yref, traces) in enumerate(groups):
        ax_name = f"axes {idx}"
        x_cfg, y_cfg = _subplot_axis_cfgs(layout, xref, yref)
        x_raw = extract_plotly_text(x_cfg.get("title"))
        y_raw = extract_plotly_text(y_cfg.get("title"))
        x_plain = _plain_plotly(x_raw).strip()
        y_plain = _plain_plotly(y_raw).strip()
        sub_raw_texts = _subplot_raw_texts(idx, xref, yref, traces, layout, groups, domains)
        if idx == 0 and title_raw.strip():
            sub_raw_for_markup = list(dict.fromkeys([title_raw, *sub_raw_texts]))
        else:
            sub_raw_for_markup = sub_raw_texts
        sub_plain = " ".join([title_plain, *(_plain_plotly(t) for t in sub_raw_texts)])

        # --- 1 & 2. Colormaps ---
        cscales: list[tuple[Any, float | None, float | None, float | None, list[float]]] = []
        for tr in traces:
            vals = _trace_scalar_values(tr)
            for cs, cmid, cmin, cmax in _trace_color_info(tr, layout):
                cscales.append((cs, cmid, cmin, cmax, vals))
        # On subplot 0, also include unreferenced layout coloraxes if defined
        if idx == 0:
            for ca_key, ca_cfg in coloraxes.items():
                if ca_key not in all_referenced_ca and ca_cfg.get("colorscale") is not None:
                    vals_all = [v for tr in traces for v in _trace_scalar_values(tr)]
                    cscales.append((
                        ca_cfg["colorscale"],
                        _as_float(ca_cfg.get("cmid")),
                        _as_float(ca_cfg.get("cmin")),
                        _as_float(ca_cfg.get("cmax")),
                        vals_all,
                    ))

        if cscales:
            bad_names = sorted({hit for cs, *_ in cscales if (hit := is_banned_colorscale(cs)) is not None})
            _record(
                "matter_banned_colormap",
                True,
                [
                    (f"{ax_name} uses the colour map {n!r}, which is not perceptually uniform.", idx, {"part": "colorbar"})
                    for n in bad_names
                ],
            )
            div_applied = False
            div_findings: list[tuple[str, int | None, Mapping[str, Any] | None]] = []
            for cs, cmid, cmin, cmax, vals in cscales:
                cname = detect_colorscale_name(cs)
                if cname is None or cname not in _PLOTLY_DIVERGING_CMAPS:
                    continue
                if not vals or not (min(vals) < 0 < max(vals)):
                    continue
                div_applied = True
                if cmid is not None:
                    if abs(cmid) > 1e-9:
                        div_findings.append((
                            (f"{ax_name} maps signed values ({fmt(min(vals))} to {fmt(max(vals))}) through "
                            f"the diverging map {cname!r} centred at {fmt(cmid)}, not 0."),
                            idx,
                            {"part": "colorbar"},
                        ))
                else:
                    lo = cmin if cmin is not None else min(vals)
                    hi = cmax if cmax is not None else max(vals)
                    centre = 0.5 * (lo + hi)
                    span = hi - lo
                    if span > 0 and abs(centre) > 0.05 * span:
                        div_findings.append((
                            (f"{ax_name} maps signed values ({fmt(min(vals))} to {fmt(max(vals))}) through "
                            f"the diverging map {cname!r} centred at {fmt(centre)}, not 0."),
                            idx,
                            {"part": "colorbar"},
                        ))
            if div_applied:
                _record("matter_diverging_not_centred", True, div_findings)

        # --- 3. matter_axis_missing_unit ---
        unit_applied = False
        unit_findings: list[tuple[str, int | None, Mapping[str, Any] | None]] = []
        for axis, ax_cfg, lbl_plain in (("x", x_cfg, x_plain), ("y", y_cfg, y_plain)):
            if not lbl_plain or not _is_numeric_plotly_axis(axis, ax_cfg, traces):
                continue
            unit_applied = True
            if not label_has_unit(lbl_plain):
                unit_findings.append((
                    f"{ax_name} labels its numeric {axis} axis {lbl_plain!r} with no unit.",
                    idx,
                    {"part": "xaxis" if axis == "x" else "yaxis", "text": lbl_plain},
                ))
        if unit_applied:
            _record("matter_axis_missing_unit", True, unit_findings)

        # --- 4. matter_raw_markup (scoped per subplot; figure title checked on subplot 0) ---
        markup_findings: list[tuple[str, int | None, Mapping[str, Any] | None]] = []
        for raw_t in sub_raw_for_markup:
            hit = _raw_markup_plotly(raw_t)
            if hit:
                markup_findings.append((
                    f"{ax_name} (or its figure) renders raw markup {hit!r} in {raw_t.strip()[:60]!r}.",
                    idx,
                    {"part": "text", "text": hit},
                ))
        _record("matter_raw_markup", True, markup_findings)

        # --- 5. matter_axis_not_reversed ---
        mod = next((name for name, pat in _REVERSED_AXIS_HINTS if pat.search(x_plain)), None)
        if mod is not None and not _RAMAN.search(sub_plain):
            autorange = str(x_cfg.get("autorange") or "").lower()
            x_range = x_cfg.get("range")
            is_reversed = autorange == "reversed"
            if not is_reversed and isinstance(x_range, Sequence) and len(x_range) == 2:
                r0, r1 = _as_float(x_range[0]), _as_float(x_range[1])
                if r0 is not None and r1 is not None and r0 > r1:
                    is_reversed = True
            rev_findings = []
            if not is_reversed:
                if isinstance(x_range, Sequence) and len(x_range) == 2 and _as_float(x_range[0]) is not None and _as_float(x_range[1]) is not None:
                    r0, r1 = float(x_range[0]), float(x_range[1])
                    rng_desc = f" ({fmt(r0)} to {fmt(r1)})"
                else:
                    rng_desc = ""
                rev_findings.append((
                    f"{ax_name} plots its {mod} x axis ascending{rng_desc}; {mod} is drawn high to low.",
                    idx,
                    {"part": "xaxis"},
                ))
            _record("matter_axis_not_reversed", True, rev_findings)

        # --- 6, 7, 8. Parity rules ---
        if _is_parity_subplot(x_plain, y_plain):
            # 6. matter_parity_not_square
            sq_findings: list[tuple[str, int | None, Mapping[str, Any] | None]] = []
            xr = x_cfg.get("range")
            yr = y_cfg.get("range")
            if (
                isinstance(xr, Sequence)
                and len(xr) == 2
                and isinstance(yr, Sequence)
                and len(yr) == 2
                and all(_as_float(v) is not None for v in (*xr, *yr))
            ):
                x0, x1, y0, y1 = float(xr[0]), float(xr[1]), float(yr[0]), float(yr[1])
                span = max(abs(x1 - x0), abs(y1 - y0), 1e-12)
                if abs(x0 - y0) > 0.02 * span or abs(x1 - y1) > 0.02 * span:
                    sq_findings.append((
                        f"{ax_name} is a parity plot with x {fmt(x0)} to {fmt(x1)} but y {fmt(y0)} to {fmt(y1)}.",
                        idx,
                        {"part": "axes"},
                    ))
            if not sq_findings and not _has_equal_aspect(x_cfg, y_cfg, xref, yref):
                sq_findings.append((
                    f"{ax_name} is a parity plot drawn without equal 1:1 scaleanchor/scaleratio.",
                    idx,
                    {"part": "axes"},
                ))
            _record("matter_parity_not_square", True, sq_findings)

            # 7. matter_parity_r2_only
            if _R2_RE.search(sub_plain):
                r2_findings = (
                    []
                    if _ERROR_RE.search(sub_plain)
                    else [(f"{ax_name} reports R² with no error metric (MAE, RMSE).", idx, {"part": "metrics"})]
                )
                _record("matter_parity_r2_only", True, r2_findings)

            # 8. matter_parity_missing_n
            n_findings = (
                []
                if _N_PLOTLY_RE.search(sub_plain)
                else [(f"{ax_name} is a parity plot that never states n.", idx, {"part": "metrics"})]
            )
            _record("matter_parity_missing_n", True, n_findings)

        # --- 9. matter_xrd_missing_radiation ---
        if _XRD_AXIS_RE.search(x_plain):
            xrd_findings = (
                []
                if _RADIATION_RE.search(sub_plain)
                else [(f"{ax_name} plots 2θ without the radiation source or wavelength.", idx, {"part": "xaxis"})]
            )
            _record("matter_xrd_missing_radiation", True, xrd_findings)

        # --- 10. matter_band_missing_fermi ---
        context_bd = f"{title_plain} {x_plain} {y_plain}"
        if _BAND_DOS_RE.search(context_bd) and (_ENERGY_AXIS_RE.search(y_plain) or _ENERGY_AXIS_RE.search(x_plain)):
            has_fermi = bool(_FERMI_RE.search(sub_plain)) or _has_fermi_shape_or_trace(traces, layout, xref, yref)
            fermi_part = "yaxis" if _ENERGY_AXIS_RE.search(y_plain) else "xaxis"
            fermi_findings = (
                []
                if has_fermi
                else [(
                    f"{ax_name} plots electronic bands/DOS without referencing the Fermi level (E − E_F).",
                    idx,
                    {"part": fermi_part},
                )]
            )
            _record("matter_band_missing_fermi", True, fermi_findings)

        # --- 11. matter_hull_units ---
        hull_pairs = [
            (part, lbl)
            for part, lbl in (("xaxis", x_plain), ("yaxis", y_plain))
            if _HULL_LABEL_RE.search(lbl) or _HULL_SYMBOL_RE.search(lbl)
        ]
        if not hull_pairs and _HULL_TITLE_RE.search(title_plain):
            hull_pairs = [
                (part, lbl)
                for part, lbl in (("yaxis", y_plain), ("xaxis", x_plain))
                if _ENERGY_AXIS_RE.search(lbl)
            ]
        if hull_pairs:
            hull_findings = [
                (
                    f"{ax_name} labels {lbl!r} without a per-atom energy unit (eV/atom).",
                    idx,
                    {"part": part, "text": lbl},
                )
                for part, lbl in hull_pairs
                if not (_PER_ATOM_PLOTLY_RE.search(lbl) and _ENERGY_UNIT_RE.search(lbl))
            ]
            _record("matter_hull_units", True, hull_findings)

        # --- 12. matter_nyquist_not_equal ---
        if _is_nyquist_subplot(x_plain, y_plain):
            nyq_findings = (
                []
                if _has_equal_aspect(x_cfg, y_cfg, xref, yref)
                else [(
                    f"{ax_name} draws a Nyquist plot with unequal Z' and −Z'' scales, which distorts the arcs.",
                    idx,
                    {"part": "axes"},
                )]
            )
            _record("matter_nyquist_not_equal", True, nyq_findings)

    checked: list[dict[str, Any]] = []
    for rid in _RULE_IDS:
        r = _rule_meta(rid)
        applied, found = counts[rid]
        status = "not_applicable" if applied == 0 else ("failed" if found else "passed")
        checked.append(
            {
                "id": r.id,
                "tier": "heuristic",
                "family": r.family,
                "applied": applied,
                "findings": found,
                "status": status,
            }
        )
    return issues, checked


def check_plotly_matter(
    fig: Any,
    claim: str | None = None,
    *,
    width: str = "chat",
) -> dict[str, Any]:
    """Audit a Plotly ``go.Figure`` with ``mint.check`` plus materials domain rules."""
    from .audit import _fold_duplicates

    base: dict[str, Any] = dict(mint.check(fig, claim, width=width))
    base_issues: list[dict[str, Any]] = list(base.get("issues", []))
    added, checked = _run_plotly_rules(fig)
    issues = _fold_duplicates(base_issues, added) + added
    blocking = any(i.get("blocks_ship") for i in issues)
    return {
        **base,
        "issues": issues,
        "ship": bool(base.get("ship", True)) and not blocking,
        "matter_rules_checked": checked,
    }


# --------------------------------------------------------------------------- #
# Mechanical in-place fixes for Plotly figures
# --------------------------------------------------------------------------- #


def _tidy_range_plotly(lo: float, hi: float) -> tuple[float, float]:
    """Widen ``(lo, hi)`` outward to clean 1-2-2.5-5 tick bounds."""
    if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
        return lo, hi
    try:
        from .fix import _tidy_range

        return _tidy_range(lo, hi)
    except Exception:  # noqa: BLE001
        span = hi - lo
        exp = math.floor(math.log10(span / 5.0)) if span > 0 else 0
        base = 10.0**exp
        step = base
        for mult in (1.0, 2.0, 2.5, 5.0, 10.0):
            if span / (mult * base) <= 6.0:
                step = mult * base
                break
        return round(math.floor(lo / step) * step, 12), round(math.ceil(hi / step) * step, 12)


def _update_axis_on_fig(fig: Any, axis_key: str, updates: Mapping[str, Any], *, total_axes: int) -> None:
    """Mutate ``axis_key`` (``xaxis``, ``xaxis2``, ``yaxis``, ...) in place on real or mock Plotly figures."""
    if total_axes == 1 and axis_key == "xaxis" and callable(getattr(fig, "update_xaxes", None)):
        fig.update_xaxes(**updates)
        return
    if total_axes == 1 and axis_key == "yaxis" and callable(getattr(fig, "update_yaxes", None)):
        fig.update_yaxes(**updates)
        return
    if callable(getattr(fig, "update_layout", None)):
        layout_dict = plotly_to_dict(fig)["layout"]
        existing = layout_dict.get(axis_key)
        merged = {**(dict(existing) if isinstance(existing, Mapping) else {}), **updates}
        fig.update_layout(**{axis_key: merged})
        return
    if isinstance(getattr(fig, "layout", None), dict):
        fig.layout.setdefault(axis_key, {}).update(updates)


def _fix_banned_colormap_plotly(fig: Any, *, idx: int | None = None) -> str:
    swapped: list[str] = []
    fig_dict = plotly_to_dict(fig)
    layout = fig_dict["layout"]
    groups = _subplot_groups(fig_dict["data"], fig_dict["layout"])
    coloraxes = _layout_coloraxes(layout)

    target_pair: tuple[str, str] | None = None
    if idx is not None and 0 <= idx < len(groups):
        target_pair = (groups[idx][0], groups[idx][1])

    # Determine which layout coloraxes belong to target subplot (or all if idx is None)
    all_referenced_ca: set[str] = set()
    target_ca: set[str] = set()
    for tr in fig_dict["data"]:
        if not isinstance(tr, Mapping):
            continue
        pair = (str(tr.get("xaxis") or "x"), str(tr.get("yaxis") or "y"))
        refs: list[str] = []
        if isinstance(tr.get("coloraxis"), str):
            refs.append(tr["coloraxis"])
        if isinstance(tr.get("marker"), Mapping) and isinstance(tr["marker"].get("coloraxis"), str):
            refs.append(tr["marker"]["coloraxis"])
        all_referenced_ca.update(refs)
        if target_pair is None or pair == target_pair:
            target_ca.update(refs)
    if target_pair is None or idx == 0:
        for ca_key in coloraxes:
            if ca_key not in all_referenced_ca:
                target_ca.add(ca_key)

    # 1. Layout coloraxes
    for ca_key, ca_cfg in coloraxes.items():
        if ca_key not in target_ca:
            continue
        cs = ca_cfg.get("colorscale")
        hit = is_banned_colorscale(cs)
        if hit is not None:
            is_rev = isinstance(cs, str) and cs.strip().lower().endswith("_r")
            rep = f"{PLOTLY_REPLACEMENT_CMAP}_r" if is_rev else PLOTLY_REPLACEMENT_CMAP
            swapped.append(hit)
            if ca_key == "coloraxis" and len(coloraxes) == 1 and callable(getattr(fig, "update_coloraxes", None)):
                fig.update_coloraxes(colorscale=rep)
            elif callable(getattr(fig, "update_layout", None)):
                fig.update_layout(**{ca_key: {**dict(ca_cfg), "colorscale": rep}})
            elif isinstance(getattr(fig, "layout", None), dict):
                fig.layout.setdefault(ca_key, {})["colorscale"] = rep

    # 2. Trace colorscales (direct, marker, line)
    raw_data = getattr(fig, "data", None)
    if isinstance(raw_data, (list, tuple)):
        for tr_obj, tr_dict in zip(raw_data, fig_dict["data"]):
            if not isinstance(tr_dict, Mapping):
                continue
            pair = (str(tr_dict.get("xaxis") or "x"), str(tr_dict.get("yaxis") or "y"))
            if target_pair is not None and pair != target_pair:
                continue
            cs = tr_dict.get("colorscale")
            hit = is_banned_colorscale(cs)
            if hit is not None:
                is_rev = isinstance(cs, str) and cs.strip().lower().endswith("_r")
                rep = f"{PLOTLY_REPLACEMENT_CMAP}_r" if is_rev else PLOTLY_REPLACEMENT_CMAP
                swapped.append(hit)
                if isinstance(tr_obj, dict):
                    tr_obj["colorscale"] = rep
                else:
                    tr_obj.colorscale = rep

            for subkey in ("marker", "line"):
                sub_dict = tr_dict.get(subkey)
                if not isinstance(sub_dict, Mapping):
                    continue
                sub_cs = sub_dict.get("colorscale")
                sub_hit = is_banned_colorscale(sub_cs)
                if sub_hit is not None:
                    is_rev = isinstance(sub_cs, str) and sub_cs.strip().lower().endswith("_r")
                    rep = f"{PLOTLY_REPLACEMENT_CMAP}_r" if is_rev else PLOTLY_REPLACEMENT_CMAP
                    swapped.append(sub_hit)
                    if isinstance(tr_obj, dict):
                        tr_obj.setdefault(subkey, {})["colorscale"] = rep
                    else:
                        sub_obj = getattr(tr_obj, subkey, None)
                        if sub_obj is not None:
                            sub_obj.colorscale = rep

    return f"replaced the colour map {', '.join(sorted(set(swapped)))} with {PLOTLY_REPLACEMENT_CMAP!r}"


def _fix_reverse_x_plotly(fig: Any, idx: int) -> str:
    fig_dict = plotly_to_dict(fig)
    groups = _subplot_groups(fig_dict["data"], fig_dict["layout"])
    xref, _yref, _traces = groups[idx]
    xk = _axis_layout_key(xref)
    x_cfg = fig_dict["layout"].get(xk)
    x_cfg = x_cfg if isinstance(x_cfg, Mapping) else {}
    xr = x_cfg.get("range")
    if isinstance(xr, Sequence) and len(xr) == 2 and _as_float(xr[0]) is not None and _as_float(xr[1]) is not None:
        x0, x1 = float(xr[0]), float(xr[1])
        hi, lo = max(x0, x1), min(x0, x1)
        _update_axis_on_fig(fig, xk, {"range": [hi, lo]}, total_axes=len(groups))
        return f"reversed the x axis ({hi:.4g} to {lo:.4g}, high to low)"
    _update_axis_on_fig(fig, xk, {"autorange": "reversed"}, total_axes=len(groups))
    return "reversed the x axis (autorange='reversed', high to low)"


def _fix_parity_square_plotly(fig: Any, idx: int) -> str:
    fig_dict = plotly_to_dict(fig)
    groups = _subplot_groups(fig_dict["data"], fig_dict["layout"])
    xref, yref, traces = groups[idx]
    xk = _axis_layout_key(xref)
    yk = _axis_layout_key(yref)
    x_cfg, y_cfg = _subplot_axis_cfgs(fig_dict["layout"], xref, yref)

    vals: list[float] = []
    for cfg in (x_cfg, y_cfg):
        rng = cfg.get("range")
        if isinstance(rng, Sequence) and len(rng) == 2:
            for v in rng:
                fv = _as_float(v)
                if fv is not None:
                    vals.append(fv)
    for tr in traces:
        xs, ys = _paired_numeric(tr.get("x"), tr.get("y"))
        vals.extend(xs)
        vals.extend(ys)

    if vals and min(vals) < max(vals):
        lo, hi = _tidy_range_plotly(min(vals), max(vals))
        _update_axis_on_fig(fig, xk, {"range": [lo, hi]}, total_axes=len(groups))
        _update_axis_on_fig(fig, yk, {"range": [lo, hi], "scaleanchor": xref, "scaleratio": 1}, total_axes=len(groups))
        return f"set equal limits ({lo:g} to {hi:g}) and 1:1 scaleanchor on {yk}"

    _update_axis_on_fig(fig, yk, {"scaleanchor": xref, "scaleratio": 1}, total_axes=len(groups))
    return f"set 1:1 scaleanchor='{xref}' and scaleratio=1 on {yk}"


def _fix_nyquist_equal_plotly(fig: Any, idx: int) -> str:
    fig_dict = plotly_to_dict(fig)
    groups = _subplot_groups(fig_dict["data"], fig_dict["layout"])
    xref, yref, _traces = groups[idx]
    yk = _axis_layout_key(yref)
    _update_axis_on_fig(fig, yk, {"scaleanchor": xref, "scaleratio": 1}, total_axes=len(groups))
    return f"set equal 1:1 aspect (scaleanchor='{xref}', scaleratio=1) on {yk}"


def fix_plotly_matter(fig: Any) -> dict[str, Any]:
    """Apply mechanical, safe fixes in place on a Plotly figure and report results.

    Returns the same ``{"changed", "needs_human", "remaining"}`` dict as :func:`mintmatter.fix`.
    """
    issues, _ = _run_plotly_rules(fig)
    changed: list[dict[str, Any]] = []
    needs_human: list[dict[str, Any]] = []
    done: set[tuple[str, int | None]] = set()

    for issue in issues:
        rule_id, idx = issue["rule"], issue.get("axes")
        if rule_id == "matter_banned_colormap":
            key = (rule_id, idx)
            if key in done:
                continue
            done.add(key)
            changed.append({"rule": rule_id, "axes": idx, "action": _fix_banned_colormap_plotly(fig, idx=idx)})
        elif rule_id == "matter_axis_not_reversed" and idx is not None:
            key = (rule_id, idx)
            if key in done:
                continue
            done.add(key)
            changed.append({"rule": rule_id, "axes": idx, "action": _fix_reverse_x_plotly(fig, idx)})
        elif rule_id == "matter_parity_not_square" and idx is not None:
            key = (rule_id, idx)
            if key in done:
                continue
            done.add(key)
            changed.append({"rule": rule_id, "axes": idx, "action": _fix_parity_square_plotly(fig, idx)})
        elif rule_id == "matter_nyquist_not_equal" and idx is not None:
            key = (rule_id, idx)
            if key in done:
                continue
            done.add(key)
            changed.append({"rule": rule_id, "axes": idx, "action": _fix_nyquist_equal_plotly(fig, idx)})
        else:
            needs_human.append({k: issue[k] for k in ("rule", "axes", "message", "fix_hint")})

    remaining, _ = _run_plotly_rules(fig)
    return {
        "changed": changed,
        "needs_human": needs_human,
        "remaining": sorted({i["rule"] for i in remaining}),
    }


# --------------------------------------------------------------------------- #
# Zero-dependency Plotly deep copy & Matplotlib preview renderer for mm.review
# --------------------------------------------------------------------------- #

_PLOTLY_PALETTE = (
    "#636EFA",
    "#EF553B",
    "#00CC96",
    "#AB63FA",
    "#FFA15A",
    "#19D3F3",
    "#FF6692",
    "#B6E880",
)

_CMAP_ALIASES: dict[str, str] = {
    "jet": "jet",
    "rainbow": "rainbow",
    "hsv": "hsv",
    "gist_rainbow": "gist_rainbow",
    "nipy_spectral": "nipy_spectral",
    "turbo": "turbo",
    "portland": "jet",
    "gist_ncar": "gist_ncar",
    "prism": "prism",
    "flag": "flag",
    "viridis": "viridis",
    "cividis": "cividis",
    "plasma": "plasma",
    "inferno": "inferno",
    "magma": "magma",
    "rdbu": "RdBu",
    "coolwarm": "coolwarm",
    "bwr": "bwr",
    "seismic": "seismic",
    "piyg": "PiYG",
    "prgn": "PRGn",
    "brbg": "BrBG",
    "puor": "PuOr",
    "rdgy": "RdGy",
    "rdylbu": "RdYlBu",
    "rdylgn": "RdYlGn",
    "spectral": "Spectral",
    "balance": "RdBu_r",
    "delta": "BrBG",
    "curl": "PRGn",
    "picnic": "coolwarm",
    "blues": "Blues",
    "reds": "Reds",
    "greens": "Greens",
    "greys": "Greys",
    "gray": "gray",
    "hot": "hot",
    "ylorrd": "YlOrRd",
    "ylgnbu": "YlGnBu",
}

_SUP_MAP = str.maketrans("0123456789+-−()ni", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁻⁽⁾ⁿⁱ")
_SUB_MAP = str.maketrans("0123456789+-−()aehijklmnoprstuvx", "₀₁₂₃₄₅₆₇₈₉₊₋₋₍₎ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ")
_BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_SUP_RE = re.compile(r"<sup>([^<>]+)</sup>", re.IGNORECASE)
_SUB_RE = re.compile(r"<sub>([^<>]+)</sub>", re.IGNORECASE)
_TAG_RE = re.compile(r"<[^>]+>")


def _copy_plotly(fig: Any) -> Any:
    """Safely deep-copy a Plotly figure (real ``go.Figure`` or duck-typed mock) without mutating it."""
    with contextlib.suppress(Exception):
        return copy.deepcopy(fig)
    with contextlib.suppress(Exception):
        return pickle.loads(pickle.dumps(fig))
    try:
        d = plotly_to_dict(fig)
        return type(fig)(data=d["data"], layout=d["layout"])
    except Exception as exc:
        raise mint.ExplainError(
            f"review(fixed=True) could not copy the Plotly figure before mm.fix ({type(exc).__name__}: {exc}).",
            fix_hint="Build two copies and pass the fixed one via review(fig, fixed=fig2) after mm.fix(fig2).",
        ) from exc


def _preview_label(raw: Any) -> str:
    """Convert Plotly HTML labels to clean Unicode text while preserving any raw ``_``/``^`` markup."""
    s = str(raw or "")
    if not s:
        return ""
    s = _BR_RE.sub("\n", s)
    s = html.unescape(s)

    def _to_sup(m: re.Match[str]) -> str:
        inner = m.group(1)
        return inner.translate(_SUP_MAP) if all(ch in "0123456789+-−()ni" for ch in inner) else inner

    def _to_sub(m: re.Match[str]) -> str:
        inner = m.group(1)
        return inner.translate(_SUB_MAP) if all(ch in "0123456789+-−()aehijklmnoprstuvx" for ch in inner) else inner

    s = _SUP_RE.sub(_to_sup, s)
    s = _SUB_RE.sub(_to_sub, s)
    s = _TAG_RE.sub("", s)
    # Collapse spaces per line while preserving explicit <br> newlines.
    return "\n".join(" ".join(line.split()) for line in s.splitlines()).strip()


def _resolve_mpl_cmap(cs: Any, *, reversescale: bool = False) -> str:
    """Map a Plotly colorscale (name or list) to a valid Matplotlib colormap name."""
    from matplotlib import colormaps

    is_rev = bool(reversescale)
    if isinstance(cs, str):
        low = cs.strip().lower()
        if low.endswith(("_r", "_reversed", " reversed")):
            is_rev = not is_rev
    base = detect_colorscale_name(cs)
    mpl_name = _CMAP_ALIASES.get(base or "", base or "viridis")
    if is_rev:
        mpl_name = mpl_name[:-2] if mpl_name.endswith("_r") else f"{mpl_name}_r"
    if mpl_name in colormaps:
        return mpl_name
    for cand in (mpl_name.lower(), mpl_name.capitalize(), "viridis"):
        if cand in colormaps:
            return cand
    return "viridis"


def _build_norm(
    vals: Sequence[float],
    *,
    cmid: float | None = None,
    cmin: float | None = None,
    cmax: float | None = None,
) -> Any:
    from matplotlib.colors import CenteredNorm, Normalize, TwoSlopeNorm

    if not vals:
        return None
    vmin = cmin if cmin is not None else min(vals)
    vmax = cmax if cmax is not None else max(vals)
    if vmax <= vmin:
        return None
    if cmid is not None and vmin < cmid < vmax:
        if abs(cmid) < 1e-12 and cmin is None and cmax is None:
            return CenteredNorm(vcenter=0.0, halfrange=max(abs(vmin), abs(vmax)))
        return TwoSlopeNorm(vcenter=cmid, vmin=vmin, vmax=vmax)
    return Normalize(vmin=vmin, vmax=vmax)


def _valid_mpl_color(val: Any) -> str | None:
    if not isinstance(val, str):
        return None
    s = val.strip()
    if not s:
        return None
    m = re.match(r"^rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)(?:\s*,\s*([0-9.]+))?\s*\)$", s, re.IGNORECASE)
    if m:
        r, g, b = int(m.group(1)), int(m.group(2)), int(m.group(3))
        return f"#{r:02x}{g:02x}{b:02x}"
    from matplotlib.colors import is_color_like

    return s if is_color_like(s) else None


def _dash_to_linestyle(dash: Any) -> str:
    d = str(dash or "solid").lower()
    if d in {"dash", "longdash", "dashed"}:
        return "--"
    if d in {"dot", "dotted"}:
        return ":"
    if d in {"dashdot", "longdashdot"}:
        return "-."
    return "-"


def _subplot_has_colorbar(traces: Sequence[Mapping[str, Any]], layout: Mapping[str, Any]) -> bool:
    for tr in traces:
        ttype = str(tr.get("type") or "scatter").lower()
        if ttype in {"heatmap", "contour", "histogram2d", "histogram2dcontour"}:
            return True
        if ttype in {"scatter", "scattergl"}:
            marker = tr.get("marker")
            if isinstance(marker, Mapping):
                raw_col = marker.get("color")
                if raw_col is not None and not isinstance(raw_col, (str, bytes)) and _trace_color_info(tr, layout):
                    return True
    return False


def _plotly_to_preview_figure(plotly_fig: Any) -> Any:
    """Render a duck-typed Plotly ``go.Figure`` onto a detached Matplotlib ``Figure``.

    Preserves data axes ordering (``fig.axes[idx]`` matches subplot ``idx``), per-subplot
    ``domain`` placement, colorbars (``cax._colorbar``), axis labels/limits/reversal,
    1:1 ``scaleanchor`` aspect, clean ``MaxNLocator(nbins=5)`` ticks, shapes, and
    per-subplot titles/annotations so :func:`mintmatter.review` anchors numbered markers
    accurately. Zero dependency on ``plotly`` or ``kaleido``.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator
    from matplotlib.transforms import blended_transform_factory

    fig_dict = plotly_to_dict(plotly_fig)
    data = fig_dict["data"]
    layout = fig_dict["layout"]
    groups = _subplot_groups(data, layout)
    n_panels = max(1, len(groups))
    domains, has_explicit_domains = _subplot_domains(groups, layout)

    fig_w_px = _as_float(layout.get("width")) or (960.0 if n_panels > 1 else 700.0)
    fig_h_px = _as_float(layout.get("height")) or 450.0
    w_in = max(4.2, min(8.8, fig_w_px / 115.0))
    h_in = max(3.0, min(6.4, fig_h_px / 115.0))
    if n_panels == 2:
        nrows, ncols = 1, 2
        w_in = max(w_in, 7.6)
        h_in = max(h_in, 3.6)
    elif 2 < n_panels <= 4:
        nrows, ncols = 2, 2
        w_in, h_in = max(w_in, 7.6), max(h_in, 5.4)
    elif n_panels > 4:
        ncols = 2
        nrows = math.ceil(n_panels / ncols)
        w_in, h_in = max(w_in, 7.6), max(h_in, 2.8 * nrows)
    else:
        nrows, ncols = 1, 1

    bg = _valid_mpl_color(layout.get("paper_bgcolor")) or "#FFFFFF"
    plot_bg = _valid_mpl_color(layout.get("plot_bgcolor")) or "#FFFFFF"

    fig = Figure(figsize=(w_in, h_in), dpi=150, facecolor=bg)
    FigureCanvasAgg(fig)

    title_text = _preview_label(extract_plotly_text(layout.get("title")))
    has_cb = [_subplot_has_colorbar(traces, layout) for _, _, traces in groups]

    # Create all data axes FIRST so fig.axes[idx] corresponds strictly to subplot idx.
    cbar_rects: dict[int, tuple[float, float, float, float]] = {}
    if n_panels > 1 and has_explicit_domains:
        outer_l, outer_r = 0.08, 0.96
        outer_b = 0.15
        outer_t = 0.82 if title_text else 0.88
        span_w = outer_r - outer_l
        span_h = outer_t - outer_b
        data_axes = []
        for idx, (xd0, xd1, yd0, yd1) in enumerate(domains):
            # Add inner padding so adjacent subplots keep clean margins for y-labels & ticks
            x0 = outer_l + xd0 * span_w + (0.04 if xd0 > 0.02 else 0.0)
            x1 = outer_l + xd1 * span_w - (0.02 if xd1 < 0.98 else 0.0)
            y0 = outer_b + yd0 * span_h + (0.05 if yd0 > 0.02 else 0.0)
            y1 = outer_b + yd1 * span_h - (0.04 if yd1 < 0.98 else 0.0)
            if has_cb[idx]:
                cb_w = min(0.022, max(0.014, 0.055 * (x1 - x0)))
                cb_gap = 0.014
                cb_label_pad = 0.048
                ax_x1 = max(x0 + 0.12, x1 - cb_w - cb_gap - cb_label_pad)
                cbar_rects[idx] = (ax_x1 + cb_gap, y0, cb_w, max(0.12, y1 - y0))
                x1 = ax_x1
            data_axes.append(fig.add_axes((x0, y0, max(0.12, x1 - x0), max(0.12, y1 - y0))))
    else:
        data_axes = [fig.add_subplot(nrows, ncols, idx + 1) for idx in range(n_panels)]

    pending_colorbars: list[tuple[int, Any, Any, str]] = []
    coloraxes = _layout_coloraxes(layout)

    # Pre-match all layout annotations to their owning subplot
    matched_anns: dict[int, list[tuple[Mapping[str, Any], bool, bool, float, float]]] = {i: [] for i in range(n_panels)}
    for ann in layout.get("annotations") or ():
        m = _match_annotation_subplot(ann, groups, domains)
        if m is not None:
            matched_anns[m[0]].append((ann, m[1], m[2], m[3], m[4]))

    for idx, (xref, yref, traces) in enumerate(groups):
        ax = data_axes[idx]
        ax.set_facecolor(plot_bg)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, color="#E2E8F0", linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)

        x_cfg, y_cfg = _subplot_axis_cfgs(layout, xref, yref)
        bar_traces = [tr for tr in traces if str(tr.get("type") or "scatter").lower() == "bar"]
        n_bars = len(bar_traces)
        bar_seen = 0
        labeled_count = 0
        cat_x = False
        cat_y = False

        for t_i, tr in enumerate(traces):
            ttype = str(tr.get("type") or "scatter").lower()
            default_color = _PLOTLY_PALETTE[t_i % len(_PLOTLY_PALETTE)]
            tname_raw = str(tr.get("name") or "").strip()
            tname = _preview_label(tname_raw) if tname_raw else None
            if tname:
                labeled_count += 1

            cinfo = _trace_color_info(tr, layout)
            cs_first, cmid, cmin, cmax = cinfo[0] if cinfo else (None, None, None, None)
            reversescale = bool(tr.get("reversescale"))
            if isinstance(tr.get("marker"), Mapping) and tr["marker"].get("reversescale"):
                reversescale = True
            cb_title = ""
            if isinstance(tr.get("colorbar"), Mapping):
                cb_title = _preview_label(extract_plotly_text(tr["colorbar"].get("title")))
            elif isinstance(tr.get("marker"), Mapping) and isinstance(tr["marker"].get("colorbar"), Mapping):
                cb_title = _preview_label(extract_plotly_text(tr["marker"]["colorbar"].get("title")))
            else:
                ca_ref = tr.get("coloraxis") or (
                    tr.get("marker", {}).get("coloraxis") if isinstance(tr.get("marker"), Mapping) else None
                )
                if isinstance(ca_ref, str) and ca_ref in coloraxes:
                    cb_cfg = coloraxes[ca_ref].get("colorbar")
                    if isinstance(cb_cfg, Mapping):
                        cb_title = _preview_label(extract_plotly_text(cb_cfg.get("title")))
                    if coloraxes[ca_ref].get("reversescale"):
                        reversescale = True

            if ttype in {"scatter", "scattergl"}:
                mode = str(tr.get("mode") or "lines+markers").lower()
                marker_cfg = tr.get("marker") if isinstance(tr.get("marker"), Mapping) else {}
                line_cfg = tr.get("line") if isinstance(tr.get("line"), Mapping) else {}
                xs, ys = _paired_numeric(tr.get("x"), tr.get("y"))
                if not xs and tr.get("y") is not None:
                    y_vals = [fv for v in list(tr["y"]) if (fv := _as_float(v)) is not None]
                    x_raw_seq = list(tr.get("x") or range(len(y_vals)))[: len(y_vals)]
                    xs_pos = list(range(len(y_vals)))
                    color = _valid_mpl_color(line_cfg.get("color")) or _valid_mpl_color(marker_cfg.get("color")) or default_color
                    if "lines" in mode:
                        ax.plot(xs_pos, y_vals, color=color, linewidth=1.6, marker="o" if "markers" in mode else None, label=tname, zorder=3)
                    else:
                        ax.scatter(xs_pos, y_vals, color=color, s=26, label=tname, zorder=3)
                    ax.set_xticks(xs_pos)
                    ax.set_xticklabels([_preview_label(x) for x in x_raw_seq])
                    cat_x = True
                    continue
                if not xs:
                    continue

                raw_mcol = marker_cfg.get("color")
                mcol_vals = (
                    _flatten_numeric(raw_mcol)
                    if raw_mcol is not None and not isinstance(raw_mcol, (str, bytes))
                    else []
                )
                if mcol_vals and len(mcol_vals) == len(xs) and cs_first is not None:
                    cmap = _resolve_mpl_cmap(cs_first, reversescale=reversescale)
                    norm = _build_norm(mcol_vals, cmid=cmid, cmin=cmin, cmax=cmax)
                    sc = ax.scatter(xs, ys, c=mcol_vals, cmap=cmap, norm=norm, s=28, alpha=0.88, label=tname, zorder=3)
                    pending_colorbars.append((idx, ax, sc, cb_title))
                else:
                    lcol = _valid_mpl_color(line_cfg.get("color")) or _valid_mpl_color(raw_mcol) or default_color
                    ls = _dash_to_linestyle(line_cfg.get("dash"))
                    lw = _as_float(line_cfg.get("width")) or 1.6
                    if "lines" in mode and "markers" in mode:
                        ax.plot(xs, ys, color=lcol, linestyle=ls, linewidth=lw, marker="o", markersize=4.5, label=tname, zorder=3)
                    elif "lines" in mode:
                        ax.plot(xs, ys, color=lcol, linestyle=ls, linewidth=lw, label=tname, zorder=3)
                    else:
                        ax.scatter(xs, ys, color=lcol, s=28, alpha=0.85, label=tname, zorder=3)

                err_y = tr.get("error_y")
                if isinstance(err_y, Mapping) and err_y.get("visible") is not False and err_y.get("array") is not None:
                    ey = _flatten_numeric(err_y["array"])
                    if len(ey) == len(xs):
                        ax.errorbar(xs, ys, yerr=ey, fmt="none", ecolor="#475569", elinewidth=1.0, capsize=2.5, zorder=2)

            elif ttype == "bar":
                orient = str(tr.get("orientation") or "v").lower()
                cats_raw = tr.get("x") if orient == "v" else tr.get("y")
                vals_raw = tr.get("y") if orient == "v" else tr.get("x")
                vals_seq = list(vals_raw or [])
                cats_seq = list(cats_raw) if cats_raw is not None else list(range(len(vals_seq)))
                pairs = [(c, fv) for c, v in zip(cats_seq, vals_seq) if (fv := _as_float(v)) is not None]
                if not pairs:
                    continue
                marker_cfg = tr.get("marker") if isinstance(tr.get("marker"), Mapping) else {}
                bcol = _valid_mpl_color(marker_cfg.get("color")) or default_color
                numeric_cats = [_as_float(c) for c, _ in pairs]
                if all(nc is not None for nc in numeric_cats):
                    pos = np.asarray([float(nc) for nc in numeric_cats if nc is not None], dtype=float)
                    span = float(pos.max() - pos.min()) if pos.size > 1 else 1.0
                    bw = max(0.35, min(1.2, 0.018 * span)) if span > 10 else max(0.15, 0.65 / max(1, n_bars))
                    heights = [v for _, v in pairs]
                    if orient == "v":
                        ax.bar(pos, heights, width=bw, color=bcol, alpha=0.9, label=tname, zorder=3)
                    else:
                        ax.barh(pos, heights, height=bw, color=bcol, alpha=0.9, label=tname, zorder=3)
                else:
                    pos = np.arange(len(pairs), dtype=float)
                    bw = 0.72 / max(1, n_bars)
                    offset = (bar_seen - 0.5 * (n_bars - 1)) * bw
                    heights = [v for _, v in pairs]
                    if orient == "v":
                        ax.bar(pos + offset, heights, width=bw, color=bcol, alpha=0.9, label=tname, zorder=3)
                        ax.set_xticks(pos)
                        ax.set_xticklabels([_preview_label(c) for c, _ in pairs])
                        cat_x = True
                    else:
                        ax.barh(pos + offset, heights, height=bw, color=bcol, alpha=0.9, label=tname, zorder=3)
                        ax.set_yticks(pos)
                        ax.set_yticklabels([_preview_label(c) for c, _ in pairs])
                        cat_y = True
                bar_seen += 1

            elif ttype in {"heatmap", "contour"}:
                z_raw = tr.get("z")
                if z_raw is None:
                    continue
                z_arr = np.asarray(z_raw, dtype=float)
                if z_arr.ndim == 1:
                    z_arr = z_arr.reshape(1, -1)
                if z_arr.ndim != 2 or z_arr.size == 0:
                    continue
                vals = [float(v) for v in z_arr.ravel() if math.isfinite(float(v))]
                cmap = _resolve_mpl_cmap(cs_first or "Viridis", reversescale=reversescale)
                norm = _build_norm(vals, cmid=cmid, cmin=cmin, cmax=cmax)
                im = ax.imshow(z_arr, aspect="auto", origin="lower", cmap=cmap, norm=norm, zorder=2)
                pending_colorbars.append((idx, ax, im, cb_title))

            elif ttype in {"histogram2d", "histogram2dcontour"}:
                z_raw = tr.get("z")
                cmap = _resolve_mpl_cmap(cs_first or "Viridis", reversescale=reversescale)
                if z_raw is not None:
                    z_arr = np.asarray(z_raw, dtype=float)
                    if z_arr.ndim == 2 and z_arr.size:
                        vals = [float(v) for v in z_arr.ravel() if math.isfinite(float(v))]
                        norm = _build_norm(vals, cmid=cmid, cmin=cmin, cmax=cmax)
                        im = ax.imshow(z_arr, aspect="auto", origin="lower", cmap=cmap, norm=norm, zorder=2)
                        pending_colorbars.append((idx, ax, im, cb_title))
                else:
                    xs, ys = _paired_numeric(tr.get("x"), tr.get("y"))
                    if xs and ys:
                        _h, _xe, _ye, qm = ax.hist2d(xs, ys, bins=min(25, max(5, len(xs) // 3)), cmap=cmap, zorder=2)
                        pending_colorbars.append((idx, ax, qm, cb_title))

            elif ttype == "histogram":
                orient = str(tr.get("orientation") or "v").lower()
                vals = _flatten_numeric(tr.get("x") if orient == "v" else tr.get("y"))
                if vals:
                    ax.hist(
                        vals,
                        bins="auto",
                        orientation="vertical" if orient == "v" else "horizontal",
                        color=default_color,
                        alpha=0.8,
                        label=tname,
                        zorder=3,
                    )

            elif ttype in {"box", "violin"}:
                orient = str(tr.get("orientation") or "v").lower()
                vals = _flatten_numeric(tr.get("y") if orient == "v" else tr.get("x"))
                if vals:
                    if ttype == "box":
                        ax.boxplot([vals], vert=(orient == "v"))
                    else:
                        ax.violinplot([vals], vert=(orient == "v"))

        # Axis titles, scales, limits, reversal, clean MaxNLocator ticks, and 1:1 aspect
        x_label = _preview_label(extract_plotly_text(x_cfg.get("title")))
        y_label = _preview_label(extract_plotly_text(y_cfg.get("title")))
        if x_label:
            ax.set_xlabel(x_label, fontsize=9.0, labelpad=4.0)
        if y_label:
            ax.set_ylabel(y_label, fontsize=9.0, labelpad=4.0)
        ax.tick_params(labelsize=8.0, pad=3.5)

        is_log_x = str(x_cfg.get("type") or "").lower() == "log"
        is_log_y = str(y_cfg.get("type") or "").lower() == "log"
        if is_log_x:
            with contextlib.suppress(ValueError):
                ax.set_xscale("log")
        if is_log_y:
            with contextlib.suppress(ValueError):
                ax.set_yscale("log")

        xr = x_cfg.get("range")
        if isinstance(xr, Sequence) and len(xr) == 2 and _as_float(xr[0]) is not None and _as_float(xr[1]) is not None:
            ax.set_xlim(float(xr[0]), float(xr[1]))
        elif str(x_cfg.get("autorange") or "").lower() == "reversed":
            ax.invert_xaxis()

        yr = y_cfg.get("range")
        if isinstance(yr, Sequence) and len(yr) == 2 and _as_float(yr[0]) is not None and _as_float(yr[1]) is not None:
            ax.set_ylim(float(yr[0]), float(yr[1]))
        elif str(y_cfg.get("autorange") or "").lower() == "reversed":
            ax.invert_yaxis()

        equal_aspect = _has_equal_aspect(x_cfg, y_cfg, xref, yref)
        if equal_aspect:
            ax.set_aspect("equal", adjustable="box")

        # Clean tick spacing so corner ticks (e.g. -5 on x & y of square parity plots) never collide
        x_lim0, x_lim1 = ax.get_xlim()
        y_lim0, y_lim1 = ax.get_ylim()
        same_origin = abs(x_lim0 - y_lim0) <= 1e-6 * max(1.0, abs(x_lim1 - x_lim0), abs(y_lim1 - y_lim0))
        if not cat_x and not is_log_x:
            ax.xaxis.set_major_locator(
                MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10], prune="lower" if same_origin else None)
            )
        if not cat_y and not is_log_y:
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))

        # Draw layout shapes belonging to this subplot
        for shp in layout.get("shapes") or ():
            if not isinstance(shp, Mapping) or shp.get("type", "line") != "line":
                continue
            sx_base, sx_dom = _parse_axis_ref(shp.get("xref") or "x")
            sy_base, sy_dom = _parse_axis_ref(shp.get("yref") or "y")
            if sx_base not in {xref, "paper"} and not (idx == 0 and sx_base == "x"):
                continue
            if sy_base not in {yref, "paper"} and not (idx == 0 and sy_base == "y"):
                continue
            x0, x1 = _as_float(shp.get("x0")), _as_float(shp.get("x1"))
            y0, y1 = _as_float(shp.get("y0")), _as_float(shp.get("y1"))
            if None in (x0, x1, y0, y1):
                continue
            line_s = shp.get("line") if isinstance(shp.get("line"), Mapping) else {}
            scol = _valid_mpl_color(line_s.get("color")) or "#475569"
            ls = _dash_to_linestyle(line_s.get("dash") or "dash")
            lw = _as_float(line_s.get("width")) or 1.1
            tx = ax.transAxes if (sx_dom or sx_base == "paper") else ax.transData
            ty = ax.transAxes if (sy_dom or sy_base == "paper") else ax.transData
            trf = tx if tx is ty else blended_transform_factory(tx, ty)
            ax.plot([x0, x1], [y0, y1], transform=trf, color=scol, linestyle=ls, linewidth=lw, zorder=4)

        # Draw annotations & subplot titles matched to this subplot
        for ann, x_is_frac, y_is_frac, ax_x, ax_y in matched_anns[idx]:
            atext = _preview_label(extract_plotly_text(ann))
            if not atext:
                continue
            # Plotly make_subplots titles sit at top of subplot domain with showarrow=False
            if (
                n_panels > 1
                and x_is_frac
                and y_is_frac
                and ann.get("showarrow") is False
                and ax_y >= 0.96
                and 0.2 <= ax_x <= 0.8
            ):
                ax.set_title(atext, fontsize=9.5, fontweight="bold", pad=8)
                continue
            tx = ax.transAxes if x_is_frac else ax.transData
            ty = ax.transAxes if y_is_frac else ax.transData
            trf = tx if tx is ty else blended_transform_factory(tx, ty)
            ha = "left" if (x_is_frac and ax_x <= 0.45) else ("right" if (x_is_frac and ax_x >= 0.55) else "center")
            va = "top" if (y_is_frac and ax_y >= 0.55) else ("bottom" if (y_is_frac and ax_y <= 0.45) else "center")
            if x_is_frac:
                ax_x = max(0.03, min(0.97, ax_x))
            if y_is_frac:
                ax_y = max(0.04, min(0.96, ax_y))
            ax.text(
                ax_x,
                ax_y,
                atext,
                transform=trf,
                fontsize=8.2,
                ha=ha,
                va=va,
                color="#0F172A",
                bbox={"facecolor": "#FFFFFF", "alpha": 0.88, "edgecolor": "#CBD5E1", "boxstyle": "round,pad=0.3"},
                zorder=6,
            )

        if labeled_count > 1 and layout.get("showlegend") is not False:
            ax.legend(frameon=False, fontsize=7.8, loc="best")

    # Figure title
    if title_text:
        if n_panels == 1:
            data_axes[0].set_title(title_text, fontsize=10.2, fontweight="bold", pad=10)
        else:
            fig.suptitle(title_text, fontsize=10.8, fontweight="bold", y=0.97)

    # Attach colorbars AFTER all data axes so fig.axes[0..n-1] remain the data subplots.
    for idx, ax, mappable, cb_title in pending_colorbars:
        if idx in cbar_rects:
            with contextlib.suppress(Exception):
                ax.apply_aspect()
            pos = ax.get_position()
            cb_w = cbar_rects[idx][2]
            cax = fig.add_axes((pos.x1 + 0.018, pos.y0, cb_w, pos.height))
            cb = fig.colorbar(mappable, cax=cax)
        else:
            cb = fig.colorbar(mappable, ax=ax, fraction=0.055, pad=0.03)
        cb.ax.tick_params(labelsize=7.8)
        if cb_title:
            cb.set_label(cb_title, fontsize=8.2)

    if not (n_panels > 1 and has_explicit_domains):
        with contextlib.suppress(Exception):
            if n_panels > 1:
                fig.subplots_adjust(wspace=0.45, hspace=0.42, top=0.86 if title_text else 0.92)
            else:
                fig.tight_layout(pad=0.9)
    return fig
