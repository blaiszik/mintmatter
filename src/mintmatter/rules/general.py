"""Rules for any panel: colour maps, units, raw markup, build-time fact mismatches."""

from __future__ import annotations

import re

from matplotlib.colors import CenteredNorm, TwoSlopeNorm

from ._base import (
    AxesView,
    figure_texts,
    finding,
    fmt,
    label_has_unit,
    mappables,
    numeric_axis,
    rule,
    scalar_array,
)

BANNED_CMAPS = frozenset({"jet", "rainbow", "hsv", "gist_rainbow", "nipy_spectral", "turbo", "gist_ncar"})
DIVERGING_CMAPS = frozenset(
    {
        "RdBu", "coolwarm", "bwr", "seismic", "PiYG", "PRGn", "BrBG", "PuOr", "RdGy", "RdYlBu", "RdYlGn",
        "Spectral", "vlag", "icefire", "berlin", "managua", "vanimo",
    }
)


def _base_name(cmap: object) -> str:
    name = str(getattr(cmap, "name", "") or "")
    return name.removesuffix("_r")


def _all_mappables(v: AxesView) -> list[object]:
    out = list(mappables(v.ax))
    for child in getattr(v.ax, "child_axes", ()):
        out.extend(mappables(child))
    return out


@rule(
    "matter_banned_colormap",
    part="colorbar",
    tier=("data", "heuristic"),
    family="general",
    severity="error",
    blocks_ship=True,
    basis="convention: perceptually uniform colour maps; rainbow maps (jet, hsv, turbo) invent "
    "boundaries and fail colour-blind readers",
    fix_hint="Use 'viridis', 'cividis', 'inferno' or 'gray' for one-sided values, a diverging map "
    "centred on 0 ('RdBu_r') for signed ones; mm.fix() swaps the map.",
)
def banned_colormap(v: AxesView) -> list[str] | None:
    names = [_base_name(a.cmap) for a in _all_mappables(v)]  # type: ignore[attr-defined]
    if v.info is not None and isinstance(v.data.get("cmap"), str):
        names.append(str(v.data["cmap"]))  # a micrograph draws RGB through its map
    if not names:
        return None
    bad = sorted({n for n in names if n.lower() in BANNED_CMAPS})
    return [f"{v.name} uses the colour map {n!r}, which is not perceptually uniform." for n in bad]


@rule(
    "matter_fact_mismatch",
    tier="data",
    family="general",
    severity="warning",
    blocks_ship=False,
    basis="consistency: a value supplied with the data must agree with the one computed from it",
    fix_hint="Quote the computed value, or check the supplied one comes from the same data and definition.",
)
def fact_mismatch(v: AxesView) -> list[str] | None:
    supplied = [f for f in v.facts if f.provenance == "supplied"]
    issues = [i for i in getattr(v.info, "issues", ()) if i.get("rule") == "matter_fact_mismatch"]
    if not supplied and not issues:
        return None
    return [f"{v.name}: {i.get('message', '')}" for i in issues]


@rule(
    "matter_diverging_not_centred",
    part="colorbar",
    tier=("data", "heuristic"),
    family="general",
    severity="warning",
    blocks_ship=False,
    basis="convention: a diverging colour map's midpoint marks zero for a signed quantity",
    fix_hint="Centre the map on 0: norm=matplotlib.colors.CenteredNorm(), or vmin=-m, vmax=m.",
)
def diverging_not_centred(v: AxesView) -> list[str] | None:
    out: list[str] | None = None
    for a in _all_mappables(v):
        if _base_name(a.cmap) not in DIVERGING_CMAPS:  # type: ignore[attr-defined]
            continue
        vals = scalar_array(a)
        if vals is None or not (vals.min() < 0 < vals.max()):
            continue  # one-signed data: a diverging map is a choice, not a defect here
        out = out if out is not None else []
        norm = a.norm  # type: ignore[attr-defined]
        if isinstance(norm, (TwoSlopeNorm, CenteredNorm)):
            centre = float(norm.vcenter)
        else:
            lo, hi = norm.vmin, norm.vmax
            if lo is None or hi is None:
                continue
            centre = 0.5 * (float(lo) + float(hi))
            span = float(hi) - float(lo)
            if span > 0 and abs(centre) <= 0.05 * span:
                continue
        if centre != 0:
            out.append(
                f"{v.name} maps signed values ({fmt(float(vals.min()))} to {fmt(float(vals.max()))}) through "
                f"the diverging map {_base_name(a.cmap)!r} centred at {fmt(centre)}, not 0."  # type: ignore[attr-defined]
            )
    return out


@rule(
    "matter_axis_missing_unit",
    tier=("data", "heuristic"),
    family="general",
    severity="warning",
    blocks_ship=False,
    basis="IUPAC Green Book: an axis is labelled 'quantity / unit' (or 'quantity (unit)')",
    fix_hint="Add the unit to the axis label: 'Binding energy (eV)', 'Current density (mA cm⁻²)'; "
    "write 'a.u.' for arbitrary units.",
)
def axis_missing_unit(v: AxesView) -> list[str] | None:
    out: list[str] | None = None
    for axis, label in (("x", v.xlabel), ("y", v.ylabel)):
        if not label.strip() or not numeric_axis(v.ax, axis):
            continue
        out = out if out is not None else []
        if not label_has_unit(label):
            out.append(finding(f"{v.name} labels its numeric {axis} axis {label.strip()!r} with no unit.",
                               part="xaxis" if axis == "x" else "yaxis", text=label.strip()))
    return out


_RAW_MARKUP = re.compile(r"(?<=[A-Za-z0-9)\]])[_^](?:\{[^{}]*\}|[A-Za-z0-9+\-−]+)")


def _raw_markup(text: str) -> str | None:
    bare = re.sub(r"(?<!\\)\$[^$]*(?<!\\)\$", " ", text)  # mathtext is rendered, not raw
    m = _RAW_MARKUP.search(bare)
    return m.group(0) if m else None


@rule(
    "matter_raw_markup",
    tier=("data", "heuristic"),
    family="general",
    severity="warning",
    blocks_ship=False,
    basis="convention: rendered text shows subscripts and superscripts, never the markup for them",
    fix_hint="Write the text through mm.chem(...) (mathtext in axes, Unicode in titles), or wrap the "
    "script in $...$.",
)
def raw_markup(v: AxesView) -> list[str]:
    texts = [v.xlabel, v.ylabel, v.title, *v.texts()]
    texts += [t.get_text() for t in v.ax.get_xticklabels() + v.ax.get_yticklabels()]
    if v.first:
        texts += figure_texts(v.fig)
    out = []
    for t in dict.fromkeys(t for t in texts if t):
        hit = _raw_markup(t)
        if hit:
            out.append(finding(f"{v.name} (or its figure) renders raw markup {hit!r} in {t.strip()[:60]!r}.",
                               part="text", text=hit))
    return out
