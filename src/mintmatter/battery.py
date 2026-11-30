"""Battery cycling: ``matter.gcd``, ``matter.dqdv``, ``matter.cycling`` and ``matter.rate_capability``.

Conventions (stated in each panel's measure line):

* Charge is the half-cycle with positive (anodic) current at the working electrode, where its
  potential rises; discharge has negative current. A cycle's coulombic efficiency is the
  capacity of its second half-cycle over its first (discharge/charge when the cell starts on
  charge, as a cathode half cell does; charge/discharge when it starts on discharge).
* Capacity is in mAh, per gram of active material (``mass_mg=``) or per cm² of electrode
  (``area_cm2=``). Instrument files give mAh (``mintmatter.io``); without a capacity column it
  is integrated from current and time within each half-cycle.
* Potentials name their scale (``reference_electrode="Li/Li+"``; ``"cell"`` for the voltage
  of a two-electrode full cell). A missing scale is an error, never a default.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.ticker import FixedLocator, MaxNLocator
from matplotlib.transforms import blended_transform_factory
from mintfig._explain.core import PT_TO_MM

from ._core import (
    QUANTITY_LABELS,
    Fact,
    MatterCtx,
    as_1d,
    as_float,
    as_range,
    check_supplied,
    fail,
    matter_kind,
    matter_panel,
    one_of,
    same_length,
)
from ._style import (
    NARROW_EM,
    Label,
    LabelPlacer,
    clean_axes,
    draw_label,
    seq_cmap,
    text_arg,
)
from ._text import chem

# Shared helpers (mintmatter._style) under the names this module was written with.
_Label = Label
_NARROW_EM = NARROW_EM
_Placer = LabelPlacer
_draw_spot = draw_label
_text_arg = text_arg

__all__ = ["cycling", "dqdv", "gcd", "rate_capability"]

QUANTITY_LABELS.update(
    {
        "charge_capacity": "Charge capacity",
        "discharge_capacity": "Discharge capacity",
        "coulombic_efficiency": "Coulombic efficiency",
        "average_discharge_voltage": "Average discharge voltage",
        "voltage_hysteresis": "Voltage hysteresis",
        "dqdv_peak": "dQ/dV peak",
        "dqdv_peak_shift": "dQ/dV peak shift",
        "initial_capacity": "Initial discharge capacity",
        "capacity_retention": "Capacity retention",
        "mean_coulombic_efficiency": "Mean coulombic efficiency",
        "retention_threshold_cycle": "Cycle at which retention falls below the threshold",
        "rate_capacity": "Mean capacity",
        "high_rate_retention": "Capacity retained at the highest rate",
        "capacity_recovery": "Capacity recovered",
    }
)

# Capacity unit keys -> (unit markup, axis name).
_CAP_UNITS = {
    "mAh": ("mAh", "Capacity"),
    "mAh/g": ("mAh g^-1", "Specific capacity"),
    "mAh/cm2": ("mAh cm^-2", "Areal capacity"),
}
_CELL_WORDS = {"cell", "full cell", "full-cell", "two-electrode", "cell voltage"}
_BRANCHES = ("charge", "discharge")
# Ramp positions for the cycle colours: the light end of a sequential ramp is too faint
# for a line on the background, so cycles use the darker part.
_RAMP = (0.42, 1.0)
_MAX_AUTO_SHOWN = 5
# dQ/dV peaks: at least this fraction of the branch maximum, and separated by this much.
_PEAK_FRACTION = 0.15
_PEAK_SEPARATION_V = 0.05
_PEAK_MATCH_V = 0.15
# Current below this fraction of the largest |I| counts as rest when splitting a file.
_REST_FRACTION = 1e-3


# --------------------------------------------------------------------------- #
# Shared validation
# --------------------------------------------------------------------------- #


def _scale(reference_electrode: Any, *, allow_cell: bool = True) -> dict[str, Any]:
    """The potential scale: axis label, unit text and the plain reference, from
    ``"Li/Li+"``, ``"vs. Li/Li⁺"``, ``"RHE"`` or (``allow_cell``) ``"cell"``."""
    examples = "'Li/Li+' (half cell against lithium metal) or 'cell' (two-electrode full cell)" if allow_cell else "'RHE', 'Ag/AgCl (3 M KCl)' or 'SCE'"
    if reference_electrode is None or (isinstance(reference_electrode, str) and not reference_electrode.strip()):
        fail("the potential scale is not stated (reference_electrode is missing).",
             f"Pass reference_electrode= naming the scale the potentials are on, e.g. {examples}.")  # fmt: skip
    if not isinstance(reference_electrode, str):
        fail(f"reference_electrode must be text, got {type(reference_electrode).__name__}.",
             f"Pass reference_electrode= as a string, e.g. {examples}.")  # fmt: skip
    raw = reference_electrode.strip()
    bare = raw[3:].strip() if raw.lower().startswith("vs.") else raw[2:].strip() if raw.lower().startswith("vs ") else raw
    if bare.lower() in _CELL_WORDS:
        if not allow_cell:
            fail("a polarisation curve needs a reference electrode, not a cell voltage.",
                 f"Pass reference_electrode= as {examples}.")  # fmt: skip
        return {"ref": None, "unit": "V", "name": "Cell voltage", "plain": "cell voltage (two-electrode)"}
    # Bare "+" after an element (Li+, Na+) is a charge: superscript it.
    bare = re.sub(r"([A-Z][a-z]?)\+", r"\1^+", bare)
    ref = f"vs. {bare}"
    return {"ref": ref, "unit": f"V {ref}", "name": "Voltage", "plain": chem(ref, "plain")}


def _capacity_scale(capacity_unit: Any, mass_mg: Any, area_cm2: Any) -> dict[str, Any]:
    """Factor from the input capacities to the plotted ones, and the plotted unit."""
    unit_in = one_of(capacity_unit, "capacity_unit", tuple(_CAP_UNITS))
    if mass_mg is not None and area_cm2 is not None:
        fail("mass_mg and area_cm2 are both given; a capacity is normalised by one of them.",
             "Pass mass_mg= for specific capacity (mAh g⁻¹) or area_cm2= for areal capacity (mAh cm⁻²).")  # fmt: skip
    if (mass_mg is not None or area_cm2 is not None) and unit_in != "mAh":
        fail(f"capacity_unit={unit_in!r} is already normalised, so mass_mg/area_cm2 cannot apply.",
             "Pass capacities in mAh with mass_mg= or area_cm2=, or drop the mass or area.")  # fmt: skip
    if mass_mg is not None:
        mass = as_float(mass_mg, "mass_mg", positive=True)
        return {"factor": 1000.0 / mass, "key": "mAh/g", "how": f"per gram of active material (m = {mass:g} mg)"}
    if area_cm2 is not None:
        area = as_float(area_cm2, "area_cm2", positive=True)
        return {"factor": 1.0 / area, "key": "mAh/cm2", "how": f"per cm² of electrode (A = {area:g} cm²)"}
    return {"factor": 1.0, "key": unit_in, "how": ""}


def _cycle_number(key: Any, name: str) -> int:
    try:
        num = float(key)
    except (TypeError, ValueError):
        fail(f"{name} key {key!r} is not a cycle number.", f"Key {name} by cycle number: {{1: ..., 50: ...}}.")
    if not math.isfinite(num) or num != int(num):
        fail(f"{name} key {key!r} is not a whole cycle number.", f"Key {name} by cycle number: {{1: ..., 50: ...}}.")
    return int(num)


def _parse_cycles(cycles: Any) -> dict[int, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """``{cycle: {"charge": (capacity, voltage), "discharge": (capacity, voltage)}}``."""
    hint = "Pass cycles={1: {'charge': (capacity_mAh, voltage_V), 'discharge': (capacity_mAh, voltage_V)}, ...}, or an Echem / cycling file."
    if not isinstance(cycles, Mapping) or not cycles:
        fail("cycles must map cycle numbers to their charge and discharge curves.", hint)
    out: dict[int, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for key, branches in cycles.items():
        n = _cycle_number(key, "cycles")
        if n in out:
            fail(f"cycle {n} appears twice in cycles.", "Give each cycle once.")
        if not isinstance(branches, Mapping) or not branches:
            fail(f"cycles[{key!r}] must map 'charge' and/or 'discharge' to (capacity, voltage).", hint)
        parsed: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for br, pair in branches.items():
            if br not in _BRANCHES:
                fail(f"cycles[{key!r}] has a branch {br!r}.", "Name the half-cycles 'charge' and 'discharge'.")
            if isinstance(pair, (str, bytes)) or not isinstance(pair, Sequence) or len(pair) != 2:
                fail(f"cycles[{key!r}][{br!r}] must be a (capacity, voltage) pair.", hint)
            q = as_1d(pair[0], f"cycle {n} {br} capacity", min_len=3)
            v = as_1d(pair[1], f"cycle {n} {br} voltage", min_len=3)
            same_length(**{f"cycle {n} {br} capacity": q, f"cycle {n} {br} voltage": v})
            if (q < -1e-9 * max(1.0, float(np.max(np.abs(q))))).any():
                fail(f"cycle {n} {br} capacity has negative values.",
                     "Pass the capacity accumulated within the half-cycle (from 0, positive on both branches).")  # fmt: skip
            if float(np.max(q)) <= 0:
                fail(f"cycle {n} {br} capacity never rises above 0.", "Pass the capacity accumulated within the half-cycle.")
            o = np.argsort(q, kind="stable")
            parsed[br] = (q[o], v[o])
        out[n] = parsed
    return dict(sorted(out.items()))


def _pick_shown(available: Sequence[int], show: Any) -> list[int]:
    if show is None:
        if len(available) <= _MAX_AUTO_SHOWN + 1:
            return list(available)
        idx = np.unique(np.round(np.linspace(0, len(available) - 1, _MAX_AUTO_SHOWN)).astype(int))
        return [available[i] for i in idx]
    if isinstance(show, (str, bytes)) or not isinstance(show, Sequence) or not len(show):
        fail("show must list cycle numbers.", f"Pass show=[{available[0]}, {available[-1]}] (cycles present: {_span(available)}).")
    out = []
    for s in show:
        n = _cycle_number(s, "show")
        if n not in available:
            fail(f"show names cycle {n}, which is not in the data.", f"Use cycles present in the data: {_span(available)}.")
        out.append(n)
    return sorted(set(out))


def _span(cyc: Sequence[int]) -> str:
    return ", ".join(map(str, cyc)) if len(cyc) <= 8 else f"{cyc[0]} to {cyc[-1]} ({len(cyc)} cycles)"


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def _ce_order(first_branch: str) -> tuple[str, str]:
    """(numerator, denominator) branches of the coulombic efficiency."""
    return ("discharge", "charge") if first_branch == "charge" else ("charge", "discharge")


def _ramp(m: MatterCtx, n: int) -> list[str]:
    from matplotlib.colors import to_hex

    cmap = seq_cmap(m)
    pos = np.linspace(_RAMP[0], _RAMP[1], n) if n > 1 else np.array([_RAMP[1]])
    return [to_hex(cmap(float(p))) for p in pos]


def _series_colour(m: MatterCtx, i: int) -> str:
    cols = m.theme.series_colors or m.theme.accent_colors
    return cols[i % len(cols)]


_MARKERS = ("o", "s", "^", "D", "v", "P")
_MARKER_NAMES = {"o": "circles", "s": "squares", "^": "triangles", "D": "diamonds", "v": "inverted triangles", "P": "plus signs"}


def _fmt(v: float, digits: int = 1) -> str:
    return f"{v:.{digits}f}".replace("-", "\N{MINUS SIGN}")


def _cap_fact_value(v: float) -> float:
    """Four significant figures (capacities run from µAh cells to mAh g⁻¹)."""
    return float(f"{float(v):.4g}")


# --------------------------------------------------------------------------- #
# Drawing helpers
# --------------------------------------------------------------------------- #


def _reserve_top(ax: Axes, m: MatterCtx, band_mm: float, lo: float, hi: float, nticks: int) -> float:
    """Set y to (lo, top) so the data range (lo, hi) leaves a clear band of ``band_mm`` at
    the top of the plot box. Ticks stay within the data range, except that the range grows to
    the next tick when that is within half a tick step (so the top data get a labelled value),
    and so does a negative bottom.
    Returns the top of the data range."""
    eps = 1e-9 * abs(hi - lo)
    cand = list(MaxNLocator(nticks).tick_values(lo, hi))
    ticks = [t for t in cand if lo - eps <= t <= hi + eps]
    above = [t for t in cand if t > hi + eps]
    below = [t for t in cand if t < lo - eps]
    step = ticks[1] - ticks[0] if len(ticks) >= 2 else 0.0
    if above and step and above[0] - hi <= 0.5 * step:
        ticks.append(above[0])
        hi = above[0]
    if below and step and lo - below[-1] <= 0.5 * step and lo < 0:
        ticks.insert(0, below[-1])
        lo = below[-1]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    for _ in range(2):
        _, h_mm = m.axes_mm(ax)
        frac = min(band_mm / max(h_mm, 1e-6), 0.45)
        ax.set_ylim(lo, lo + (hi - lo) / (1.0 - frac))
        m.refit(ax)
    return hi


def _key_rows(m: MatterCtx, title: str, entries: Sequence[tuple[str, str]], avail_mm: float) -> list[list[tuple[str, str, str, float]]]:
    """Wrap ``title`` and coloured ``entries`` into rows no wider than ``avail_mm``."""
    gap = 1.1
    items = [(title, m.theme.ink, "normal")] + [(t, m.ctx.text_color(c), "bold") for t, c in entries]
    rows: list[list[tuple[str, str, str, float]]] = [[]]
    used = 0.0
    for text, col, weight in items:
        w = m.text_mm(text, m.annot_pt, weight) + 0.3
        if rows[-1] and used + gap + w > avail_mm:
            rows.append([])
            used = 0.0
        used += (gap if rows[-1] else 0.0) + w
        rows[-1].append((text, col, weight, w))
    return rows


def _line_mm(m: MatterCtx) -> float:
    return m.annot_pt * PT_TO_MM * 1.3


def _draw_key(ax: Axes, m: MatterCtx, rows: list[list[tuple[str, str, str, float]]]) -> None:
    """Draw the key rows from the top-left corner of the plot box (axes coordinates)."""
    w_mm, h_mm = m.axes_mm(ax)
    y = h_mm - 0.5
    for row in rows:
        x = 1.0
        for text, col, weight, w in row:
            ax.text(x / w_mm, y / h_mm, text, transform=ax.transAxes, ha="left", va="top",
                    fontsize=m.annot_pt, fontweight=weight, color=col, zorder=7)  # fmt: skip
            x += w + 1.1
        y -= _line_mm(m)


def _label_series(place: _Placer, ax: Axes, m: MatterCtx, text: str, xs: np.ndarray, ys: np.ndarray,
                  colour: str, prefs: Sequence[str], gap_mm: float, weight: str = "bold") -> bool:  # fmt: skip
    """A direct label for a series beside the first of its points, scanned outward from the
    middle, where it sits clear of every mark; False when none is clear."""
    ok = np.flatnonzero(np.isfinite(xs) & np.isfinite(ys))
    if not ok.size:
        return False
    mid = ok.size // 2
    order = sorted(range(ok.size), key=lambda k: abs(k - mid))
    step = max(1, ok.size // 24)
    for k in order[::step]:
        i = int(ok[k])
        lab = _Label(float(xs[i]), float(ys[i]), text, m.ctx.text_color(colour), weight, prefs, gap_mm,
                     optional=True, leaders=False)  # fmt: skip
        spot = place.place(lab)
        if spot is not None:
            _draw_spot(ax, m, spot, m.annot_pt)
            return True
    return False


# --------------------------------------------------------------------------- #
# Splitting an Echem time series into cycles (the io layer has no such step)
# --------------------------------------------------------------------------- #


def _split_echem(ds: Any) -> tuple[dict[int, dict[str, tuple[np.ndarray, np.ndarray]]], str, str]:
    """Per-cycle charge and discharge curves ``(capacity mAh, potential V)`` from an
    :class:`~mintmatter.io.Echem`, the branch each cycle starts on, and how capacity was got.

    Half-cycles are runs of one current sign (rest steps, |I| below 0.1% of the largest, are
    dropped). Capacity comes from the file's capacity column when it has one (reset per step,
    or cumulative and re-zeroed at each step), else from integrating |I| over time.
    """
    if ds.mode not in ("gcd", "cp", "other"):
        fail(f"the file holds {ds.mode!r} data, not galvanostatic cycling.",
             "Pass a galvanostatic cycling export (BioLogic GCPL, Gamry charge-discharge), or arrays.")  # fmt: skip
    if ds.current is None:
        fail("the cycling data has no current column, so charge and discharge cannot be told apart.",
             "Export the current (I/mA) with the data, or pass cycles= arrays.")  # fmt: skip
    e = np.asarray(ds.potential, float)
    cur = np.asarray(ds.current, float)
    t = None if ds.time is None else np.asarray(ds.time, float)
    q = None if ds.capacity is None else np.asarray(ds.capacity, float)
    if q is None and t is None:
        fail("the cycling data has neither a capacity column nor time, so capacity cannot be found.",
             "Export time/s or a capacity column (Q charge/discharge/mA.h) with the data.")  # fmt: skip
    ok = np.isfinite(e) & np.isfinite(cur)
    ok &= np.isfinite(q) if q is not None else np.isfinite(t)  # type: ignore[arg-type]
    i_max = float(np.max(np.abs(cur[ok]))) if ok.any() else 0.0
    if i_max <= 0:
        fail("the cycling data has no current flowing.", "Pass a galvanostatic cycling file with current.")
    sign = np.where(np.abs(cur) > _REST_FRACTION * i_max, np.sign(cur), 0.0)
    cyc = None if ds.cycle is None else np.asarray(ds.cycle, int)

    segs: list[tuple[int, int]] = []
    k, n = 0, len(e)
    while k < n:
        if sign[k] == 0 or not ok[k]:
            k += 1
            continue
        j = k + 1
        while j < n and ok[j] and sign[j] == sign[k] and (cyc is None or cyc[j] == cyc[k]):
            j += 1
        if j - k >= 2:
            segs.append((k, j))
        k = j
    if not segs:
        fail("no charge or discharge step with at least two points was found.", "Pass a cycling file with current steps.")

    def _capacity(a: int, b: int) -> np.ndarray:
        if q is not None:
            qs = q[a:b]
            prev = q[a - 1] if a > 0 and np.isfinite(q[a - 1]) else 0.0
            # A column reset at each step starts near 0; a cumulative one near the last value.
            base = 0.0 if abs(qs[0]) <= abs(qs[0] - prev) else prev
            return np.abs(qs - base)
        ts, ii = t[a:b], np.abs(cur[a:b])  # type: ignore[index]
        return np.concatenate([[0.0], np.cumsum(0.5 * (ii[1:] + ii[:-1]) * np.diff(ts))]) / 3600.0

    first_sign = sign[segs[0][0]]
    first_branch = "charge" if first_sign > 0 else "discharge"
    offset = 0
    if cyc is not None:
        active = cyc[[a for a, _ in segs]]
        offset = 1 if int(active.min()) == 0 else 0
    out: dict[int, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    count = 0
    for a, b in segs:
        s = sign[a]
        if cyc is not None:
            num = int(cyc[a]) + offset
        else:
            count += int(s == first_sign)
            num = max(count, 1)
        br = "charge" if s > 0 else "discharge"
        cap, volt = _capacity(a, b), e[a:b]
        have = out.setdefault(num, {})
        if br in have:  # a second step of the same sign in one cycle (e.g. after a rest)
            q0, v0 = have[br]
            cap = np.concatenate([q0, q0[-1] + cap])
            volt = np.concatenate([v0, volt])
        have[br] = (cap, volt)
    method = ("from the file's capacity column" if q is not None
              else "integrated from current and time within each half-cycle")  # fmt: skip
    return dict(sorted(out.items())), first_branch, method


def _expand_cycles(value: Any, *, first_branch: bool = False) -> dict[str, Any]:
    """Arguments for :func:`dqdv` (and, with ``first_branch``, :func:`gcd`) from an ``Echem``
    or a cycling file."""
    from ._core import load_dataset
    from .io import Echem

    ds = load_dataset(value, Echem, "cycles")
    cycles, first, method = _split_echem(ds)
    out: dict[str, Any] = {"cycles": cycles, "capacity_unit": "mAh", "capacity_method": method}
    if first_branch:
        out["first_branch"] = first
    if ds.reference:
        out["reference_electrode"] = str(ds.reference)
    return out


def _expand_gcd(value: Any) -> dict[str, Any]:
    return _expand_cycles(value, first_branch=True)


# --------------------------------------------------------------------------- #
# Synthetic cell (examples)
# --------------------------------------------------------------------------- #

# Synthetic layered-oxide cathode against Li: three redox features (V, weight, width V) on a
# sloping background; charge and discharge sit ±(polarisation/2) about them.
_SYN_FEATURES = ((3.72, 0.45, 0.035), (4.02, 0.22, 0.030), (4.18, 0.13, 0.020))
_SYN_V = (3.0, 4.3)
_SYN_Q0 = 0.80  # mAh, first-cycle discharge capacity of the synthetic coin cell
_SYN_FADE = 0.0012  # fractional capacity loss per cycle
_SYN_POL = (0.040, 0.0004)  # polarisation (V) at cycle 1, growth per cycle
_SYN_CE1 = 0.88  # first-cycle coulombic efficiency
_SYN_MASS_MG = 4.4


def _syn_branch(q_total: float, shift: float, rising: bool, n: int = 140) -> tuple[list[float], list[float]]:
    """One synthetic half-cycle: capacity sampled evenly (constant current), voltage from
    x(V) = Σ wᵢ σ((V − Vᵢ − shift)/sᵢ) + background, inverted numerically."""
    v = np.linspace(_SYN_V[0], _SYN_V[1], 4001)
    w_bg = 1.0 - sum(w for _, w, _ in _SYN_FEATURES)
    x = w_bg * (v - v[0]) / (v[-1] - v[0])
    for v0, w, s in _SYN_FEATURES:
        x = x + w / (1.0 + np.exp(-(v - v0 - shift) / s))
    x = (x - x[0]) / (x[-1] - x[0])
    frac = np.linspace(0.0, 1.0, n)
    volt = np.interp(frac, x, v) if rising else np.interp(1.0 - frac, x, v)
    return np.round(frac * q_total, 5).tolist(), np.round(volt, 5).tolist()


def _syn_cycles(numbers: Sequence[int]) -> dict[int, dict[str, tuple[list[float], list[float]]]]:
    out = {}
    for n in numbers:
        q_dis = _SYN_Q0 * (1.0 - _SYN_FADE * (n - 1))
        ce = _SYN_CE1 if n == 1 else 0.995
        pol = _SYN_POL[0] + _SYN_POL[1] * (n - 1)
        out[n] = {"charge": _syn_branch(q_dis / ce, +pol / 2, True), "discharge": _syn_branch(q_dis, -pol / 2, False)}
    return out


# --------------------------------------------------------------------------- #
# gcd
# --------------------------------------------------------------------------- #


def _example_gcd() -> dict[str, Any]:
    """SYNTHETIC layered-oxide half cell: 0.80 mAh at cycle 1, 0.12% fade per cycle, CE 88% then
    99.5%, polarisation 40 mV growing 0.4 mV per cycle; 4.4 mg active material."""
    return {
        "cycles": _syn_cycles((1, 25, 50, 100)),
        "reference_electrode": "Li/Li+",
        "mass_mg": _SYN_MASS_MG,
        "title": "Synthetic cathode: polarisation grows as capacity fades",
    }


def _branch_stats(q: np.ndarray, v: np.ndarray) -> dict[str, float]:
    cap = float(np.max(q))
    return {"capacity": cap, "mean_v": _trapz(v, q) / cap if cap > 0 else float("nan"),
            "v_mid": float(np.interp(cap / 2.0, q, v))}  # fmt: skip


@matter_kind("gcd", positional=("cycles",), example=_example_gcd, expand=_expand_gcd)
def gcd(
    cycles: Mapping[int, Mapping[str, tuple[Sequence[float], Sequence[float]]]],
    *,
    reference_electrode: str | None = None,
    mass_mg: float | None = None,
    area_cm2: float | None = None,
    capacity_unit: str = "mAh",
    show: Sequence[int] | None = None,
    first_branch: str = "charge",
    capacity_method: str | None = None,
    title: str | None = None,
    height_mm: float = 64.0,
) -> Any:
    """Galvanostatic charge–discharge curves: voltage against capacity for selected cycles.

    ``cycles`` maps a cycle number to ``{"charge": (capacity, voltage), "discharge":
    (capacity, voltage)}`` with capacity accumulated within each half-cycle (mAh, or already
    normalised with ``capacity_unit="mAh/g"`` / ``"mAh/cm2"``); or pass an ``Echem`` or a
    cycling file. ``mass_mg`` / ``area_cm2`` give specific / areal capacity. ``show`` picks the
    cycles drawn (default: all, or five spread from first to last). Cycles are coloured on a
    sequential ramp with a key. Computed: charge and discharge capacity of the first and last
    shown cycles, coulombic efficiency of the first cycle in the data (second half-cycle over
    the first, per ``first_branch``), average discharge voltage (∫V dQ / Q) and the voltage
    hysteresis at mid-capacity (charge voltage at half its capacity minus discharge voltage
    at half its capacity).
    """
    parsed = _parse_cycles(cycles)
    scale = _scale(reference_electrode)
    cap = _capacity_scale(capacity_unit, mass_mg, area_cm2)
    first_branch = one_of(first_branch, "first_branch", _BRANCHES)
    available = list(parsed)
    shown = _pick_shown(available, show)
    if capacity_method is not None:
        _text_arg(capacity_method, "capacity_method")
    if title is not None:
        _text_arg(title, "title")
    height = as_float(height_mm, "height_mm", positive=True)
    f = cap["factor"]
    cap_unit, cap_name = _CAP_UNITS[cap["key"]]

    stats = {n: {br: _branch_stats(q, v) for br, (q, v) in brs.items()} for n, brs in parsed.items()}
    fact_list: list[Fact] = []
    for n in dict.fromkeys((shown[0], shown[-1])):
        for br in _BRANCHES:
            if br in stats[n]:
                fact_list.append(Fact(f"{br}_capacity", _cap_fact_value(stats[n][br]["capacity"] * f), cap_unit,
                                      item=f"cycle {n}", method=f"end of the {br} half-cycle"))  # fmt: skip
    num_b, den_b = _ce_order(first_branch)
    first = available[0]
    ce = None
    if num_b in stats[first] and den_b in stats[first]:
        ce = 100.0 * stats[first][num_b]["capacity"] / stats[first][den_b]["capacity"]
        fact_list.append(Fact("coulombic_efficiency", round(ce, 2), "%", item=f"cycle {first}",
                              method=f"{num_b} ÷ {den_b} capacity; the cycle starts on {first_branch}"))  # fmt: skip
    hyst: dict[int, float] = {}
    mean_v: dict[int, float] = {}
    for n in dict.fromkeys((shown[0], shown[-1])):
        if "discharge" in stats[n]:
            mean_v[n] = stats[n]["discharge"]["mean_v"]
            fact_list.append(Fact("average_discharge_voltage", round(mean_v[n], 3), scale["unit"], item=f"cycle {n}",
                                  method="∫V dQ over the discharge capacity"))  # fmt: skip
        if "charge" in stats[n] and "discharge" in stats[n]:
            hyst[n] = 1000.0 * (stats[n]["charge"]["v_mid"] - stats[n]["discharge"]["v_mid"])
            fact_list.append(Fact("voltage_hysteresis", round(hyst[n], 1), "mV", item=f"cycle {n}",
                                  method="charge minus discharge voltage, each at half its capacity"))  # fmt: skip

    def _draw(ax: Axes, m: MatterCtx) -> None:
        clean_axes(ax, m, grid_x=False, grid_y=True)
        narrow = m.width_em < _NARROW_EM
        cols = dict(zip(shown, _ramp(m, len(shown)), strict=True))
        q_hi = max(float(np.max(q)) for n in shown for q, _ in parsed[n].values()) * f
        v_all = np.concatenate([v for n in shown for _, v in parsed[n].values()])
        v_lo, v_hi = float(v_all.min()), float(v_all.max())
        v_span = max(v_hi - v_lo, 1e-3)
        ax.set_xlim(-0.02 * q_hi, 1.03 * q_hi)
        ax.xaxis.set_major_locator(MaxNLocator(4 if narrow else 6))
        ax.set_ylim(v_lo - 0.05 * v_span, v_hi + 0.04 * v_span)
        ax.set_xlabel(m.chem(f"{cap_name} ({cap_unit})"), fontsize=m.label_pt)
        ax.set_ylabel(m.chem(f"{scale['name']} ({scale['unit']})"), fontsize=m.label_pt)
        m.refit(ax)
        w_mm, _ = m.axes_mm(ax)
        rows = _key_rows(m, "Cycle", [(str(n), cols[n]) for n in shown], w_mm - 2.0)
        _reserve_top(ax, m, len(rows) * _line_mm(m) + 1.2, v_lo - 0.05 * v_span, v_hi + 0.04 * v_span, 4 if narrow else 6)
        for n in shown:
            for q, v in parsed[n].values():
                ax.plot(q * f, v, color=cols[n], lw=m.lw(1.4), solid_capstyle="round", zorder=3 + shown.index(n) * 0.01)
        _draw_key(ax, m, _key_rows(m, "Cycle", [(str(n), cols[n]) for n in shown], m.axes_mm(ax)[0] - 2.0))

    parts = ["rising curves: charge (positive current); falling: discharge",
             f"colour: cycle number, faint (cycle {shown[0]}) to strong (cycle {shown[-1]})"]  # fmt: skip
    if cap["how"]:
        parts.append(f"capacity {cap['how']}")
    if capacity_method:
        parts.append(f"capacity {capacity_method}")
    data = {
        "cycles": parsed,
        "shown": shown,
        "first_branch": first_branch,
        "reference_electrode": scale["ref"],
        "capacity_unit": cap["key"],
        "capacity_factor": f,
        "capacities": {n: {br: s["capacity"] * f for br, s in st.items()} for n, st in stats.items()},
        "coulombic_efficiency_first": ce,
        "average_discharge_voltage": mean_v,
        "hysteresis_mv": hyst,
        "capacity_method": capacity_method,
    }
    return matter_panel(
        "gcd",
        _draw,
        title=title or "Galvanostatic charge–discharge",
        label=scale["name"] if scale["ref"] is None else f"{scale['name']} {scale['ref']}",
        unit="V",
        height_mm=height,
        describe=f"Galvanostatic charge–discharge curves, cycles {', '.join(map(str, shown))} ({chem(scale['plain'], 'plain')})",
        facts=fact_list,
        measure_note="; ".join(parts),
        data=data,
    )


# --------------------------------------------------------------------------- #
# dqdv
# --------------------------------------------------------------------------- #


def _dqdv_branch(q: np.ndarray, v: np.ndarray, rising: bool, bin_v: float, smooth: int) -> tuple[np.ndarray, np.ndarray]:
    """Differential capacity on a voltage grid: capacity at bin edges (linear between
    samples, voltage made monotone along the branch) differenced over the bin width, then a
    centred moving average over ``smooth`` bins. Positive on both branches."""
    vm = np.maximum.accumulate(v) if rising else np.minimum.accumulate(v)
    order = np.argsort(vm, kind="stable")
    vs, qs = vm[order], q[order]
    lo = math.floor(float(vs[0]) / bin_v) * bin_v
    hi = math.ceil(float(vs[-1]) / bin_v) * bin_v
    edges = np.arange(lo, hi + 0.5 * bin_v, bin_v)
    if len(edges) < 3:
        return np.array([]), np.array([])
    q_e = np.interp(edges, vs, qs)
    dq = np.abs(np.diff(q_e)) / bin_v
    if smooth > 1:
        dq = np.convolve(np.pad(dq, smooth // 2, mode="edge"), np.ones(smooth) / smooth, mode="valid")
    return 0.5 * (edges[1:] + edges[:-1]), dq


def _peaks(x: np.ndarray, y: np.ndarray, bin_v: float) -> list[float]:
    """Local maxima at least 15% of the branch maximum, 50 mV apart (the larger wins),
    refined to a sub-bin position by a parabola through the top three bins."""
    if len(y) < 3 or float(np.max(y)) <= 0:
        return []
    top = float(np.max(y))
    half = max(1, round(_PEAK_SEPARATION_V / bin_v))
    cand = [i for i in range(1, len(y) - 1)
            if y[i] >= _PEAK_FRACTION * top and y[i] >= y[i - 1] and y[i] > y[i + 1]
            and y[i] >= float(np.max(y[max(0, i - half): i + half + 1]))]  # fmt: skip
    out = []
    for i in cand:
        a, b, c = y[i - 1], y[i], y[i + 1]
        den = a - 2 * b + c
        d = 0.5 * (a - c) / den if den != 0 else 0.0
        out.append(float(x[i] + max(-0.5, min(0.5, d)) * (x[1] - x[0])))
    return out


def _example_dqdv() -> dict[str, Any]:
    """SYNTHETIC layered-oxide half cell (same generator as gcd): redox features at 3.72, 4.02
    and 4.18 V, charge and discharge split by a polarisation of 40 mV at cycle 1 growing
    0.4 mV per cycle, so each peak moves 19.8 mV apart by cycle 100."""
    return {
        "cycles": _syn_cycles((1, 50, 100)),
        "reference_electrode": "Li/Li+",
        "mass_mg": _SYN_MASS_MG,
        "bin_mv": 10.0,
        "smooth_bins": 3,
        "title": "Synthetic cathode: redox peaks split apart with cycling",
    }


@matter_kind("dqdv", positional=("cycles",), example=_example_dqdv, expand=_expand_cycles)
def dqdv(
    cycles: Mapping[int, Mapping[str, tuple[Sequence[float], Sequence[float]]]],
    *,
    reference_electrode: str | None = None,
    mass_mg: float | None = None,
    area_cm2: float | None = None,
    capacity_unit: str = "mAh",
    show: Sequence[int] | None = None,
    bin_mv: float = 10.0,
    smooth_bins: int = 3,
    capacity_method: str | None = None,
    title: str | None = None,
    height_mm: float = 64.0,
) -> Any:
    """Differential capacity dQ/dV against voltage, by cycle, computed from the voltage curves.

    ``cycles`` is the ``gcd`` form (or an ``Echem`` / cycling file). Capacity is read at the
    edges of ``bin_mv`` voltage bins (linear between samples, voltage made monotone along each
    branch), differenced over the bin width, then smoothed by a centred ``smooth_bins``-bin
    moving average (1: none). Charge is plotted positive and discharge negative. Computed: the
    voltage of each redox peak (local maxima ≥ 15% of the branch maximum, ≥ 50 mV apart,
    parabola-refined) on charge and discharge in the first and last shown cycles, and each
    peak's shift between them (peaks matched within 150 mV).
    """
    parsed = _parse_cycles(cycles)
    scale = _scale(reference_electrode)
    cap = _capacity_scale(capacity_unit, mass_mg, area_cm2)
    shown = _pick_shown(list(parsed), show)
    bin_v = as_float(bin_mv, "bin_mv", positive=True, maximum=200.0) / 1000.0
    smooth = int(as_float(smooth_bins, "smooth_bins", minimum=1, maximum=51))
    if smooth % 2 == 0:
        fail(f"smooth_bins={smooth} is even; a centred moving average needs an odd number of bins.",
             f"Pass smooth_bins={smooth + 1} (or 1 for no smoothing).")  # fmt: skip
    if capacity_method is not None:
        _text_arg(capacity_method, "capacity_method")
    if title is not None:
        _text_arg(title, "title")
    height = as_float(height_mm, "height_mm", positive=True)
    f = cap["factor"]
    cap_unit, _ = _CAP_UNITS[cap["key"]]
    dq_unit = f"{cap_unit} V^-1"

    curves: dict[int, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    peaks: dict[int, dict[str, list[float]]] = {}
    for n in shown:
        curves[n], peaks[n] = {}, {}
        for br, (q, v) in parsed[n].items():
            x, y = _dqdv_branch(q * f, v, br == "charge", bin_v, smooth)
            if len(x) < 3:
                fail(f"cycle {n} {br} spans less than three {bin_mv:g} mV bins.",
                     "Pass a smaller bin_mv=, or a curve that covers a wider voltage range.")  # fmt: skip
            curves[n][br] = (x, y)
            peaks[n][br] = _peaks(x, y, bin_v)

    how = f"{bin_mv:g} mV bins" + (f", {smooth}-bin moving average" if smooth > 1 else ", no smoothing")
    fact_list: list[Fact] = []
    pairs = list(dict.fromkeys((shown[0], shown[-1])))
    for n in pairs:
        for br in _BRANCHES:
            for p in peaks[n].get(br, []):
                fact_list.append(Fact("dqdv_peak", round(p, 3), scale["unit"], item=f"{br}, cycle {n}",
                                      method=f"local maximum of dQ/dV, {how}"))  # fmt: skip
    shifts: list[dict[str, Any]] = []
    if len(pairs) == 2:
        a, b = pairs
        for br in _BRANCHES:
            later = list(peaks[b].get(br, []))
            for p in peaks[a].get(br, []):
                if not later:
                    break
                j = int(np.argmin([abs(p - x) for x in later]))
                if abs(later[j] - p) <= _PEAK_MATCH_V:
                    d = 1000.0 * (later[j] - p)
                    shifts.append({"branch": br, "from": p, "to": later[j], "shift_mv": d})
                    fact_list.append(Fact("dqdv_peak_shift", round(d, 1), "mV", item=f"{br} peak near {p:.2f} V",
                                          method=f"cycle {a} to cycle {b}",
                                          text=f"{br.capitalize()} peak near {p:.2f} V moves {d:+.0f} mV from cycle {a} to cycle {b} ({later[j]:.3f} V)".replace("-", "\N{MINUS SIGN}")))  # fmt: skip
                    later.pop(j)

    def _draw(ax: Axes, m: MatterCtx) -> None:
        clean_axes(ax, m, grid_x=False, grid_y=True)
        narrow = m.width_em < _NARROW_EM
        cols = dict(zip(shown, _ramp(m, len(shown)), strict=True))
        xs = np.concatenate([c[0] for n in shown for c in curves[n].values()])
        y_hi = max([float(np.max(c[1])) for n in shown for br, c in curves[n].items() if br == "charge"], default=0.0)
        y_lo = -max([float(np.max(c[1])) for n in shown for br, c in curves[n].items() if br == "discharge"], default=0.0)
        span = max(y_hi - y_lo, 1e-12)
        x_span = float(xs.max() - xs.min())
        ax.set_xlim(float(xs.min()) - 0.03 * x_span, float(xs.max()) + 0.03 * x_span)
        ax.xaxis.set_major_locator(MaxNLocator(4 if narrow else 6))
        lo, hi = y_lo - 0.06 * span, y_hi + 0.06 * span
        ax.set_ylim(lo, hi)
        ax.set_xlabel(m.chem(f"{scale['name']} ({scale['unit']})"), fontsize=m.label_pt)
        ax.set_ylabel(m.chem(f"dQ/dV ({dq_unit})"), fontsize=m.label_pt)
        m.refit(ax)
        w_mm, _ = m.axes_mm(ax)
        rows = _key_rows(m, "Cycle", [(str(n), cols[n]) for n in shown], w_mm - 2.0)
        _reserve_top(ax, m, len(rows) * _line_mm(m) + 1.2, lo, hi, 4 if narrow else 5)
        ax.axhline(0.0, color=m.theme.axis, lw=m.lw(0.6), zorder=2)
        for n in shown:
            for br, (x, y) in curves[n].items():
                sgn = 1.0 if br == "charge" else -1.0
                ax.plot(x, sgn * y, color=cols[n], lw=m.lw(1.3), zorder=3 + shown.index(n) * 0.01)
        if not narrow:
            for n in pairs:
                for br, ps in peaks[n].items():
                    sgn = 1.0 if br == "charge" else -1.0
                    x, y = curves[n][br]
                    yp = [sgn * float(np.interp(p, x, y)) for p in ps]
                    ax.plot(ps, yp, "v" if sgn > 0 else "^", ms=m.ms(4.0), color=cols[n], mec=m.theme.background,
                            mew=m.lw(0.5), ls="none", zorder=6)  # fmt: skip
        _draw_key(ax, m, _key_rows(m, "Cycle", [(str(n), cols[n]) for n in shown], m.axes_mm(ax)[0] - 2.0))

    parts = [f"dQ/dV from the voltage curves, {how}", "charge positive, discharge negative",
             f"colour: cycle number, faint (cycle {shown[0]}) to strong (cycle {shown[-1]})"]  # fmt: skip
    if cap["how"]:
        parts.append(f"capacity {cap['how']}")
    if capacity_method:
        parts.append(f"capacity {capacity_method}")
    data = {
        "cycles": parsed,
        "shown": shown,
        "dqdv": curves,
        "peaks": peaks,
        "peak_shifts": shifts,
        "bin_mv": bin_v * 1000.0,
        "smooth_bins": smooth,
        "reference_electrode": scale["ref"],
        "capacity_unit": cap["key"],
        "capacity_factor": f,
        "capacity_method": capacity_method,
    }
    return matter_panel(
        "dqdv",
        _draw,
        title=title or "Differential capacity",
        label=f"dQ/dV ({dq_unit})",
        unit=None,
        height_mm=height,
        describe=f"Differential capacity dQ/dV against voltage ({chem(scale['plain'], 'plain')}), cycles {', '.join(map(str, shown))}",
        facts=fact_list,
        measure_note="; ".join(parts),
        data=data,
    )


# --------------------------------------------------------------------------- #
# cycling
# --------------------------------------------------------------------------- #


def _expand_cycling(value: Any) -> dict[str, Any]:
    """Arguments for :func:`cycling` from an ``Echem`` or a cycling file: per-cycle capacities."""
    from pathlib import Path

    from ._core import load_dataset
    from .io import Echem

    ds = load_dataset(value, Echem, "cells")
    cycles, first, method = _split_echem(ds)
    nums = [n for n, brs in cycles.items() if "discharge" in brs]
    if len(nums) < 2:
        fail("the file holds fewer than two cycles with a discharge.", "Pass a cycling file with several cycles.")
    path = (ds.source or {}).get("path")
    name = Path(path).stem.replace("_", " ") if path else "cell"
    cell = {
        "cycle": nums,
        "discharge": [float(np.max(cycles[n]["discharge"][0])) for n in nums],
        "charge": [float(np.max(cycles[n]["charge"][0])) if "charge" in cycles[n] else float("nan") for n in nums],
    }
    return {"cells": {name: cell}, "first_branch": first, "capacity_unit": "mAh", "capacity_method": method}


def _example_cycling() -> dict[str, Any]:
    """SYNTHETIC: two cathodes cycled 300 times; discharge capacity fades linearly by 0.06% and
    0.10% of the first cycle per cycle (so 82.1% and 70.1% retained at cycle 300), first-cycle CE
    88% then rising to 99.8%, ±0.2 mAh g⁻¹ deterministic scatter."""
    rng = np.random.default_rng(7)
    n = np.arange(1, 301)
    cells = {}
    for name, q0, fade in (("Coated NMC811", 201.0, 0.0006), ("Bare NMC811", 204.0, 0.0010)):
        dis = q0 * (1.0 - fade * (n - 1)) + 0.2 * rng.standard_normal(len(n))
        ce = np.where(n == 1, 0.88, 0.998 - 0.006 * np.exp(-(n - 2) / 8.0))
        cells[name] = {"cycle": n.tolist(), "discharge": np.round(dis, 2).tolist(), "charge": np.round(dis / ce, 2).tolist()}
    return {
        "cells": cells,
        "capacity_unit": "mAh/g",
        "rate": "1C, 2.8–4.3 V vs. Li/Li^+",
        "report_cycles": [100],
        "title": "The coated cathode keeps 82% of its capacity after 300 cycles",
    }


@matter_kind("cycling", positional=("cells",), example=_example_cycling, expand=_expand_cycling)
def cycling(
    cells: Mapping[str, Mapping[str, Sequence[float]]],
    *,
    mass_mg: float | None = None,
    area_cm2: float | None = None,
    capacity_unit: str = "mAh",
    first_branch: str = "charge",
    reference_cycle: int | None = None,
    report_cycles: Sequence[int] = (),
    ce_range: tuple[int, int] | None = None,
    retention_threshold: float = 80.0,
    y: str = "capacity",
    rate: str | None = None,
    highlight: str | None = None,
    capacity_method: str | None = None,
    title: str | None = None,
    height_mm: float = 64.0,
) -> Any:
    """Cycling stability: discharge capacity (or retention) against cycle number, with the
    coulombic efficiency (CE) on a second scale, for one or more cells.

    ``cells`` maps a name to ``{"cycle": [...], "discharge": [...], "charge": [...]}``
    (capacities in mAh, or normalised per ``capacity_unit``); ``"efficiency"`` (CE in %) may
    stand in for ``"charge"``; or pass an ``Echem`` or a cycling file. CE is the second
    half-cycle's capacity over the first (``first_branch``). Retention is relative to the
    discharge capacity at ``reference_cycle`` (default: the first cycle). Computed per cell:
    initial capacity, capacity and retention at the last cycle and at ``report_cycles``, mean
    CE over ``ce_range`` (default: second to last cycle), and the first cycle at which
    retention falls to ``retention_threshold`` (%) or below, if it does. A typed
    ``"efficiency"`` alongside ``"charge"`` is kept as a supplied value and checked (±0.1%).
    """
    hint = "Pass cells={'cell A': {'cycle': [1, 2, ...], 'discharge': [...], 'charge': [...]}}."
    if not isinstance(cells, Mapping) or not cells:
        fail("cells must map cell names to their per-cycle capacities.", hint)
    cap = _capacity_scale(capacity_unit, mass_mg, area_cm2)
    first_branch = one_of(first_branch, "first_branch", _BRANCHES)
    mode = one_of(y, "y", ("capacity", "retention"))
    thr = as_float(retention_threshold, "retention_threshold", positive=True, maximum=100.0)
    if rate is not None:
        _text_arg(rate, "rate")
    if capacity_method is not None:
        _text_arg(capacity_method, "capacity_method")
    if title is not None:
        _text_arg(title, "title")
    height = as_float(height_mm, "height_mm", positive=True)
    if highlight is not None and highlight not in cells:
        fail(f"highlight={highlight!r} is not one of the cells.", f"Use one of: {', '.join(map(str, cells))}.")
    f = cap["factor"]
    cap_unit, cap_name = _CAP_UNITS[cap["key"]]
    num_b, den_b = _ce_order(first_branch)

    parsed: dict[str, dict[str, Any]] = {}
    fact_list: list[Fact] = []
    issues: list[dict[str, Any]] = []
    for name, cell in cells.items():
        if not isinstance(name, str) or not name.strip():
            fail(f"cell name {name!r} is not text.", "Name each cell.")
        if not isinstance(cell, Mapping):
            fail(f"cells[{name!r}] must be a mapping with 'cycle' and 'discharge'.", hint)
        unknown = set(cell) - {"cycle", "discharge", "charge", "efficiency"}
        if unknown:
            fail(f"cells[{name!r}] has unknown keys {sorted(unknown)}.", "Use 'cycle', 'discharge', 'charge' and/or 'efficiency'.")
        cyc = as_1d(cell.get("cycle"), f"cells[{name!r}]['cycle']", min_len=2)
        dis = as_1d(cell.get("discharge"), f"cells[{name!r}]['discharge']", min_len=2, positive=True)
        chg = as_1d(cell["charge"], f"cells[{name!r}]['charge']", min_len=2, allow_nan=True, positive=True) if cell.get("charge") is not None else None
        eff = as_1d(cell["efficiency"], f"cells[{name!r}]['efficiency']", min_len=2, allow_nan=True, positive=True) if cell.get("efficiency") is not None else None
        same_length(cycle=cyc, discharge=dis, charge=chg, efficiency=eff)
        if (cyc != np.round(cyc)).any() or (np.diff(cyc) <= 0).any():
            fail(f"cells[{name!r}]['cycle'] must be increasing whole cycle numbers.", "Pass cycle numbers in order, once each.")
        cyc = cyc.astype(int)
        ce: np.ndarray | None = None
        ce_source = "none"
        if chg is not None:
            ce = 100.0 * (dis / chg if num_b == "discharge" else chg / dis)
            ce_source = f"{num_b} ÷ {den_b} capacity"
        elif eff is not None:
            ce = eff
            ce_source = "as supplied"
        ref_c = int(cyc[0]) if reference_cycle is None else _cycle_number(reference_cycle, "reference_cycle")
        if ref_c not in cyc:
            fail(f"reference_cycle={ref_c} is not a cycle of {name!r}.", f"Use a cycle from {cyc[0]} to {cyc[-1]}.")
        q = dis * f
        q0 = float(q[np.flatnonzero(cyc == ref_c)[0]])
        ret = 100.0 * q / q0
        p = {"cycle": cyc, "discharge": q, "charge": None if chg is None else chg * f, "ce": ce, "retention": ret,
             "reference_cycle": ref_c, "initial": q0}  # fmt: skip
        fact_list.append(Fact("initial_capacity", _cap_fact_value(q0), cap_unit, item=name, method=f"discharge, cycle {ref_c}"))
        for c in dict.fromkeys([*(_cycle_number(r, "report_cycles") for r in report_cycles), int(cyc[-1])]):
            if c not in cyc:
                fail(f"report_cycles names cycle {c}, which {name!r} does not have.", f"Use cycles from {cyc[0]} to {cyc[-1]}.")
            k = int(np.flatnonzero(cyc == c)[0])
            fact_list.append(Fact("discharge_capacity", _cap_fact_value(q[k]), cap_unit, item=f"{name}, cycle {c}", method="discharge"))
            fact_list.append(Fact("capacity_retention", round(float(ret[k]), 1), "%", item=f"{name}, cycle {c}",
                                  method=f"discharge capacity relative to cycle {ref_c}"))  # fmt: skip
        if ce is not None:
            lo_c, hi_c = (int(cyc[1]), int(cyc[-1])) if ce_range is None else tuple(int(v) for v in as_range(ce_range, "ce_range"))
            sel = (cyc >= lo_c) & (cyc <= hi_c) & np.isfinite(ce)
            if not sel.any():
                fail(f"ce_range=({lo_c}, {hi_c}) holds no cycle of {name!r} with a CE.", f"Use a range within {cyc[0]} to {cyc[-1]}.")
            mean_ce = float(np.mean(ce[sel]))
            p["mean_ce"], p["ce_range"] = mean_ce, (lo_c, hi_c)
            mean_fact = Fact("mean_coulombic_efficiency", round(mean_ce, 2), "%", item=name,
                             method=f"mean over cycles {lo_c} to {hi_c}, {ce_source}")  # fmt: skip
            fact_list.append(mean_fact)
            if chg is not None and eff is not None:
                supplied, issue = check_supplied(mean_fact, round(float(np.nanmean(eff[sel])), 2), rel_tol=0.0, abs_tol=0.1)
                fact_list.append(supplied)
                if issue is not None:
                    issues.append(issue)
        after = np.flatnonzero((cyc > ref_c) & (ret <= thr))
        if after.size:
            c_x = int(cyc[after[0]])
            p["threshold_cycle"] = c_x
            fact_list.append(Fact("retention_threshold_cycle", c_x, item=name, method=f"first cycle at or below {thr:g}% retention",
                                  text=f"{name} falls to {thr:g}% retention at cycle {c_x}"))  # fmt: skip
        else:
            p["threshold_cycle"] = None
            fact_list.append(Fact("retention_threshold_cycle", "not reached", item=name,
                                  text=f"{name} stays above {thr:g}% retention through cycle {cyc[-1]}"))  # fmt: skip
        parsed[name] = p
    names = list(parsed)
    focus = highlight if highlight is not None else names[0]

    def _draw(ax: Axes, m: MatterCtx) -> None:
        clean_axes(ax, m, grid_x=False, grid_y=True)
        narrow = m.width_em < _NARROW_EM
        c_lo = min(int(p["cycle"][0]) for p in parsed.values())
        c_hi = max(int(p["cycle"][-1]) for p in parsed.values())
        c_span = max(c_hi - c_lo, 1)
        vals = {n: (p["retention"] if mode == "retention" else p["discharge"]) for n, p in parsed.items()}
        top = max(float(np.max(v)) for v in vals.values())
        if mode == "retention":
            top = max(top, 100.0)
        # Capacity in the lower 62% of the plot, CE in a band across the top 24%.
        cap_frac, ce_band = 0.62, (0.71, 0.96)
        cand = list(MaxNLocator(4 if narrow else 5).tick_values(0.0, top))
        ticks = [t for t in cand if 0.0 <= t <= top * 1.0001]
        above = [t for t in cand if t > top * 1.0001]
        if above and len(ticks) >= 2 and above[0] - top <= 0.5 * (ticks[1] - ticks[0]):
            ticks.append(above[0])
        y_max = max(top, ticks[-1]) / cap_frac
        x_lo, x_hi = c_lo - 0.02 * c_span, c_hi + 0.02 * c_span
        x_all = list(MaxNLocator(4 if narrow else 6, integer=True, steps=[1, 2, 5, 10]).tick_values(x_lo, x_hi))
        # Fewer ticks in a narrow cell can leave the last cycles past the last labelled tick;
        # end the axis on the next tick when that costs at most a quarter of the span.
        shown = [t for t in x_all if x_lo <= t <= x_hi]
        nxt = [t for t in x_all if t > x_hi]
        if shown and shown[-1] < c_hi and nxt and nxt[0] - c_hi <= 0.25 * c_span:
            x_hi = nxt[0] + 0.02 * c_span
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(0.0, y_max)
        ax.xaxis.set_major_locator(FixedLocator([t for t in x_all if x_lo <= t <= x_hi]))
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.set_xlabel("Cycle number", fontsize=m.label_pt)
        y_text = "Retention (%)" if mode == "retention" else (f"{'Capacity' if narrow else cap_name} ({cap_unit})")
        ax.set_ylabel(m.chem(y_text), fontsize=m.label_pt)
        ax.yaxis.label.set_y(0.5 * ticks[-1] / y_max)

        ces = [p["ce"][np.isfinite(p["ce"])] for p in parsed.values() if p["ce"] is not None]
        sec = None
        if ces:
            ce_min = min(float(np.min(c)) for c in ces)
            ce_hi = max(100.0, math.ceil(max(float(np.max(c)) for c in ces)))
            ce_lo = next((v for v in (95.0, 90.0, 80.0, 60.0, 40.0, 0.0) if v <= ce_min - 0.5), 0.0)
            b0, b1 = ce_band

            def fwd(yv: Any) -> Any:
                return ce_lo + (np.asarray(yv, float) / y_max - b0) / (b1 - b0) * (ce_hi - ce_lo)

            def inv(cv: Any) -> Any:
                return (b0 + (np.asarray(cv, float) - ce_lo) / (ce_hi - ce_lo) * (b1 - b0)) * y_max

            sec = ax.secondary_yaxis("right", functions=(fwd, inv))
            sec.tick_params(labelsize=m.tick_pt, colors=m.theme.ink, width=max(m.theme.axis_lw, m.min_lw),
                            length=m.theme.tick_length * m.scale if m.theme.tick_length else m.lw(3.0))  # fmt: skip
            sec.spines["right"].set_color(m.theme.axis)
            sec.spines["right"].set_linewidth(max(m.theme.axis_lw, m.min_lw))
            sec.spines["right"].set_bounds(ce_lo, ce_hi)
            sec.set_yticks([ce_lo, ce_hi] if (narrow or ce_hi - ce_lo < 10) else [ce_lo, (ce_lo + ce_hi) / 2, ce_hi])
            sec.set_yticklabels([f"{v:g}" for v in sec.get_yticks()])
            sec.set_ylabel("CE (%)", fontsize=m.label_pt, color=m.theme.ink)
            sec.yaxis.label.set_y(0.5 * (b0 + b1))
        m.refit(ax)

        w_mm, _ = m.axes_mm(ax)
        place = _Placer(ax, m, m.annot_pt)
        q_ref = parsed[focus]["initial"]
        thr_y = thr if mode == "retention" else thr / 100.0 * q_ref
        ax.axhline(thr_y, color=m.theme.muted, lw=m.lw(0.8), ls="--", zorder=2)
        place.add_line(list(ax.get_xlim()), [thr_y, thr_y], 0.3)
        for i, name in enumerate(names):
            p = parsed[name]
            col = _series_colour(m, i)
            x = p["cycle"]
            step = max(1, math.ceil(len(x) / max(w_mm / 0.9, 10)))
            mk = _MARKERS[i % len(_MARKERS)]
            ax.plot(x, vals[name], color=col, lw=m.lw(0.8), alpha=0.6, zorder=3)
            ax.plot(x[::step], vals[name][::step], mk, ms=m.ms(3.4), color=col, mec="none", zorder=4)
            place.add_line(x, vals[name], 0.6)
            if p["ce"] is not None and sec is not None:
                ce_y = inv(p["ce"])
                k = max(step, math.ceil(len(x) / max(w_mm / 1.8, 6)))
                # Cells interleave their CE symbols so equal efficiencies do not stack.
                # The first cycle (formation) is always shown.
                idx = np.union1d([0], np.arange((i * k) // len(names), len(x), k))
                ax.plot(x[idx], ce_y[idx], mk, ms=m.ms(2.8), mfc="none", mec=col, mew=m.lw(0.6), ls="none", zorder=4)
                place.add_points(x[idx], ce_y[idx], m.ms(2.8) * PT_TO_MM / 2)
        thr_text = f"{thr:g}%" if mode == "retention" else f"{thr:g}% of cycle {parsed[focus]['reference_cycle']}"
        x_l, x_r = ax.get_xlim()
        for x_a, prefs in ((x_l + 0.01 * c_span, ("above_right", "below_right")), (x_r - 0.01 * c_span, ("below_left", "above_left"))):
            lab = _Label(float(x_a), thr_y, thr_text, m.ctx.text_color(m.theme.muted), "normal", prefs, 0.6,
                         optional=True, leaders=False)  # fmt: skip
            spot = place.place(lab)
            if spot is not None:
                _draw_spot(ax, m, spot, m.annot_pt)
                break
        if len(names) > 1:
            for i, name in enumerate(names):
                _label_series(place, ax, m, m.chem(name), parsed[name]["cycle"].astype(float), vals[name], _series_colour(m, i),
                              ("below", "above", "below_left", "above_left"), 1.2, "bold" if name == focus else "normal")  # fmt: skip

    marks = "; ".join(f"{_MARKER_NAMES[_MARKERS[i % len(_MARKERS)]]}: {n}" for i, n in enumerate(names)) if len(names) > 1 else ""
    parts = [f"filled: {'capacity retention' if mode == 'retention' else 'discharge capacity'} (left); open: coulombic efficiency (CE, right)",
             f"CE = {num_b} ÷ {den_b} capacity", f"dashed: {thr:g}% retention"]  # fmt: skip
    if marks:
        parts.insert(0, marks)
    if rate:
        parts.insert(0, chem(rate, "unicode"))
    if cap["how"]:
        parts.append(f"capacity {cap['how']}")
    if capacity_method:
        parts.append(f"capacity {capacity_method}")
    data = {
        "cells": parsed,
        "capacity_unit": cap["key"],
        "capacity_factor": f,
        "first_branch": first_branch,
        "retention_threshold": thr,
        "y": mode,
        "rate": rate,
        "highlight": focus,
        "capacity_method": capacity_method,
    }
    return matter_panel(
        "cycling",
        _draw,
        title=title or "Cycling stability",
        label="Retention" if mode == "retention" else cap_name,
        unit="%" if mode == "retention" else cap_unit,
        height_mm=height,
        describe=f"Cycling stability: {'retention' if mode == 'retention' else 'discharge capacity'} and coulombic efficiency against cycle number for {', '.join(names)}",
        facts=fact_list,
        measure_note="; ".join(parts),
        data=data,
        issues=issues,
    )


# --------------------------------------------------------------------------- #
# rate_capability
# --------------------------------------------------------------------------- #

_RATE_UNITS = {"C": "C", "mA g^-1": "mA g^-1", "A g^-1": "A g^-1", "mA cm^-2": "mA cm^-2"}


def _rate_text(r: float, unit: str, compact: bool) -> str:
    num = f"{r:g}"
    if unit == "C":
        return num if compact else f"{num}C"
    return num


def _example_rate_capability() -> dict[str, Any]:
    """SYNTHETIC: two anodes, five cycles at each of 0.1, 0.2, 0.5, 1, 2 and 5C and back to
    0.1C. Mean capacity at rate r is Q₀ / (1 + (r / r½)ⁿ): Q₀ = 372 and 360 mAh g⁻¹,
    r½ = 2.0C and 0.8C, n = 1.2; ±0.5 mAh g⁻¹ scatter; full recovery at 0.1C."""
    rates = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 0.1]
    rng = np.random.default_rng(5)
    sched = [r for r in rates for _ in range(5)]
    cycles = list(range(1, len(sched) + 1))
    series = {}
    for name, q0, r_half in (("Porous graphite", 372.0, 2.0), ("Graphite", 360.0, 0.8)):
        q = [q0 / (1.0 + (r / r_half) ** 1.2) for r in sched]
        q = np.asarray(q) + 0.5 * rng.standard_normal(len(q))
        series[name] = {"cycle": cycles, "capacity": np.round(q, 2).tolist(), "rate": sched}
    return {
        "series": series,
        "capacity_unit": "mAh/g",
        "title": "Porous graphite keeps more capacity at high rate",
    }


@matter_kind("rate_capability", positional=("series",), example=_example_rate_capability)
def rate_capability(
    series: Mapping[str, Mapping[str, Sequence[float]]],
    *,
    rate_unit: str = "C",
    mass_mg: float | None = None,
    area_cm2: float | None = None,
    capacity_unit: str = "mAh",
    highlight: str | None = None,
    title: str | None = None,
    height_mm: float = 64.0,
) -> Any:
    """Rate capability: capacity against cycle number in blocks of constant rate, each
    block labelled with its rate, for one or more materials.

    ``series`` maps a name to ``{"cycle": [...], "capacity": [...], "rate": [...]}`` (one rate
    per cycle, in ``rate_unit``: C-rate, mA g⁻¹, A g⁻¹ or mA cm⁻²). Blocks are runs of equal
    rate. Computed per material: mean capacity at each rate (its first block), capacity at the
    highest rate as a percentage of the lowest, and, when a later block returns to an earlier
    rate, the capacity recovered (its mean over the first block at that rate).
    """
    hint = "Pass series={'material': {'cycle': [1, 2, ...], 'capacity': [...], 'rate': [0.1, 0.1, ...]}}."
    if not isinstance(series, Mapping) or not series:
        fail("series must map material names to cycle, capacity and rate arrays.", hint)
    unit_r = one_of(rate_unit, "rate_unit", tuple(_RATE_UNITS))
    cap = _capacity_scale(capacity_unit, mass_mg, area_cm2)
    if title is not None:
        _text_arg(title, "title")
    if highlight is not None and highlight not in series:
        fail(f"highlight={highlight!r} is not one of the series.", f"Use one of: {', '.join(map(str, series))}.")
    height = as_float(height_mm, "height_mm", positive=True)
    f = cap["factor"]
    cap_unit, cap_name = _CAP_UNITS[cap["key"]]
    rate_label = "C-rate" if unit_r == "C" else f"current density ({chem(unit_r, 'unicode')})"

    parsed: dict[str, dict[str, Any]] = {}
    schedule: dict[int, float] = {}
    fact_list: list[Fact] = []
    for name, s in series.items():
        if not isinstance(name, str) or not name.strip():
            fail(f"series name {name!r} is not text.", "Name each material.")
        if not isinstance(s, Mapping):
            fail(f"series[{name!r}] must be a mapping with 'cycle', 'capacity' and 'rate'.", hint)
        unknown = set(s) - {"cycle", "capacity", "rate"}
        if unknown:
            fail(f"series[{name!r}] has unknown keys {sorted(unknown)}.", "Use 'cycle', 'capacity' and 'rate'.")
        cyc = as_1d(s.get("cycle"), f"series[{name!r}]['cycle']", min_len=2)
        q = as_1d(s.get("capacity"), f"series[{name!r}]['capacity']", min_len=2, allow_nan=True)
        r = as_1d(s.get("rate"), f"series[{name!r}]['rate']", min_len=2, positive=True)
        same_length(cycle=cyc, capacity=q, rate=r)
        if (cyc != np.round(cyc)).any() or (np.diff(cyc) <= 0).any():
            fail(f"series[{name!r}]['cycle'] must be increasing whole cycle numbers.", "Pass cycle numbers in order, once each.")
        if (q[np.isfinite(q)] < 0).any():
            fail(f"series[{name!r}]['capacity'] has negative values.", "Pass capacities ≥ 0.")
        cyc = cyc.astype(int)
        for c, rv in zip(cyc, r, strict=True):
            if int(c) in schedule and not math.isclose(schedule[int(c)], float(rv), rel_tol=1e-6):
                fail(f"the series disagree on the rate at cycle {c} ({schedule[int(c)]:g} and {rv:g}).",
                     "Pass the same rate schedule for every material, or plot them in separate panels.")  # fmt: skip
            schedule[int(c)] = float(rv)
        blocks: list[tuple[int, int]] = []
        start = 0
        for k in range(1, len(r) + 1):
            if k == len(r) or not math.isclose(r[k], r[start], rel_tol=1e-6):
                blocks.append((start, k))
                start = k
        if len({round(float(r[a]), 9) for a, _ in blocks}) < 2:
            fail(f"series[{name!r}] runs at one rate only.", "A rate-capability test needs at least two rates.")
        qq = q * f
        first_at: dict[float, float] = {}
        means = []
        for a, b in blocks:
            mean = float(np.nanmean(qq[a:b])) if np.isfinite(qq[a:b]).any() else float("nan")
            means.append(mean)
            first_at.setdefault(round(float(r[a]), 9), mean)
        rates_sorted = sorted(first_at)
        for rv in rates_sorted:
            fact_list.append(Fact("rate_capacity", _cap_fact_value(first_at[rv]), cap_unit,
                                  item=f"{name} at {_rate_text(rv, unit_r, False)}" + ("" if unit_r == "C" else f" {chem(unit_r, 'plain')}"),
                                  method="mean over the first block at this rate"))  # fmt: skip
        lo_r, hi_r = rates_sorted[0], rates_sorted[-1]
        kept = 100.0 * first_at[hi_r] / first_at[lo_r] if first_at[lo_r] > 0 else float("nan")
        r_u = "" if unit_r == "C" else f" {chem(unit_r, 'plain')}"
        lo_t, hi_t = _rate_text(lo_r, unit_r, False) + r_u, _rate_text(hi_r, unit_r, False) + r_u
        fact_list.append(Fact("high_rate_retention", round(kept, 1), "%", item=name, method=f"mean at {hi_t} over mean at {lo_t}",
                              text=f"{name} keeps {kept:.1f}% of its {lo_t} capacity at {hi_t} (block means)"))  # fmt: skip
        recovery = None
        seen: set[float] = set()
        for (a, _b), mean in zip(blocks, means, strict=True):
            key = round(float(r[a]), 9)
            if key in seen and first_at[key] > 0:
                recovery = (key, 100.0 * mean / first_at[key])
            seen.add(key)
        if recovery is not None:
            back = _rate_text(recovery[0], unit_r, False) + r_u
            fact_list.append(Fact("capacity_recovery", round(recovery[1], 1), "%", item=name,
                                  method=f"last block at {back} over the first block at {back}",
                                  text=f"{name} recovers {recovery[1]:.1f}% of its first {back} capacity when the rate returns to {back}"))  # fmt: skip
        parsed[name] = {"cycle": cyc, "capacity": qq, "rate": r, "blocks": blocks, "block_means": means,
                        "mean_at_rate": first_at, "high_rate_retention": kept, "recovery": recovery}  # fmt: skip
    names = list(parsed)
    focus = highlight if highlight is not None else names[0]
    sched_c = np.array(sorted(schedule))
    sched_r = np.array([schedule[c] for c in sched_c])
    sched_blocks: list[tuple[int, int, float]] = []  # first cycle, last cycle, rate
    start = 0
    for k in range(1, len(sched_c) + 1):
        if k == len(sched_c) or not math.isclose(sched_r[k], sched_r[start], rel_tol=1e-6) or sched_c[k] != sched_c[k - 1] + 1:
            sched_blocks.append((int(sched_c[start]), int(sched_c[k - 1]), float(sched_r[start])))
            start = k

    def _draw(ax: Axes, m: MatterCtx) -> None:
        clean_axes(ax, m, grid_x=False, grid_y=True)
        narrow = m.width_em < _NARROW_EM
        c_lo, c_hi = int(sched_c[0]), int(sched_c[-1])
        top = max(float(np.nanmax(p["capacity"])) for p in parsed.values())
        ax.set_xlim(c_lo - 0.8, c_hi + 0.8)
        ax.xaxis.set_major_locator(MaxNLocator(4 if narrow else 6, integer=True, steps=[1, 2, 5, 10]))
        lo, hi = 0.0, top * 1.06
        ax.set_ylim(lo, hi)
        ax.set_xlabel("Cycle number", fontsize=m.label_pt)
        ax.set_ylabel(m.chem(f"{'Capacity' if narrow else cap_name} ({cap_unit})"), fontsize=m.label_pt)
        m.refit(ax)
        w_mm, _ = m.axes_mm(ax)
        mm_per_cycle = w_mm / (ax.get_xlim()[1] - ax.get_xlim()[0])
        layout = "vertical"
        for compact in (False, True):
            texts = [_rate_text(r, unit_r, compact) for _, _, r in sched_blocks]
            if all(m.text_mm(t, m.annot_pt, "bold") + 1.6 <= (b1 - b0 + 1) * mm_per_cycle for (b0, b1, _), t in zip(sched_blocks, texts, strict=True)):
                layout = "compact" if compact else "full"
                break
        texts = [_rate_text(r, unit_r, layout != "full") for _, _, r in sched_blocks]
        if layout == "vertical":
            band = max(m.text_mm(t, m.annot_pt, "bold") for t in texts) + 1.4
        else:
            band = _line_mm(m) + 1.2
        hi = _reserve_top(ax, m, band, lo, hi, 4 if narrow else 5)
        _, h_mm = m.axes_mm(ax)
        tr = blended_transform_factory(ax.transData, ax.transAxes)
        # Block dividers stand in the label band only, so they never cross the data or a label.
        y_band = (hi - lo) / (ax.get_ylim()[1] - lo)
        for (b0, b1, _r), t in zip(sched_blocks, texts, strict=True):
            if b0 != c_lo:
                ax.axvline(b0 - 0.5, ymin=y_band, ymax=1.0, color=m.theme.axis, lw=m.lw(0.6), zorder=1)
            ax.text(0.5 * (b0 + b1), 1.0 - 0.5 / h_mm, t, transform=tr, ha="center", va="top",
                    rotation=90 if layout == "vertical" else 0, fontsize=m.annot_pt, fontweight="bold",
                    color=m.theme.ink, zorder=7)  # fmt: skip
        place = _Placer(ax, m, m.annot_pt)
        for b0, _b1, _r in sched_blocks:
            if b0 != c_lo:
                place.add_line([b0 - 0.5, b0 - 0.5], [hi, ax.get_ylim()[1]], 0.3)
        for i, name in enumerate(names):
            p = parsed[name]
            col = _series_colour(m, i)
            mk = _MARKERS[i % len(_MARKERS)]
            bold = name == focus
            ax.plot(p["cycle"], p["capacity"], mk, ms=m.ms(4.2 if bold else 3.8), color=col,
                    mec=m.theme.background, mew=m.lw(0.4), ls="none", zorder=5 if bold else 4)  # fmt: skip
            place.add_points(p["cycle"], p["capacity"], m.ms(4.2) * PT_TO_MM / 2 + 0.2)
        if len(names) > 1:
            for i, name in enumerate(names):
                p = parsed[name]
                _label_series(place, ax, m, m.chem(name), p["cycle"].astype(float), p["capacity"], _series_colour(m, i),
                              ("below", "above", "below_right", "above_right"), 1.2, "bold" if name == focus else "normal")  # fmt: skip

    marks = "; ".join(f"{_MARKER_NAMES[_MARKERS[i % len(_MARKERS)]]}: {n}" for i, n in enumerate(names)) if len(names) > 1 else ""
    parts = [f"blocks labelled with the {rate_label}"]
    if marks:
        parts.insert(0, marks)
    if cap["how"]:
        parts.append(f"capacity {cap['how']}")
    data = {
        "series": parsed,
        "schedule": [(b0, b1, r) for b0, b1, r in sched_blocks],
        "rate_unit": unit_r,
        "capacity_unit": cap["key"],
        "capacity_factor": f,
        "highlight": focus,
    }
    return matter_panel(
        "rate_capability",
        _draw,
        title=title or "Rate capability",
        label=cap_name,
        unit=cap_unit,
        height_mm=height,
        describe=f"Rate capability of {', '.join(names)}: capacity against cycle number in blocks of {rate_label}",
        facts=fact_list,
        measure_note="; ".join(parts),
        data=data,
    )
