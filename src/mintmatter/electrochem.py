"""Electrochemistry: cyclic voltammetry (``matter.cv``) and Nyquist impedance plots
(``matter.nyquist``)."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from mintfig._explain.core import PT_TO_MM

from ._core import (
    QUANTITY_LABELS,
    Fact,
    MatterCtx,
    as_1d,
    as_float,
    check_supplied,
    fact_mismatch_issue,
    fail,
    matter_kind,
    matter_panel,
    same_length,
)
from ._style import LabelPlacer, advise_dropped, clean_axes, ring_offsets
from ._text import chem

__all__ = ["cv", "nyquist"]

QUANTITY_LABELS.update(
    {
        "e_pa": "Anodic peak potential Epa",
        "e_pc": "Cathodic peak potential Epc",
        "delta_e_p": "Peak separation ΔEp",
        "e_half": "Half-wave potential E½",
        "i_pa": "Anodic peak current",
        "i_pc": "Cathodic peak current",
        "r_s": "Series resistance Rs",
        "r_ct": "Charge-transfer resistance Rct",
        "rct_change": "Change in Rct",
        "apex_frequency": "Arc apex frequency",
        "rct_summary": "Rct summary",
    }
)


# --------------------------------------------------------------------------- #
# Label placement clear of data: mintmatter._style.LabelPlacer (offset strategy)
# --------------------------------------------------------------------------- #


class _Placer(LabelPlacer):
    """The call shapes this module (and catalysis) use, over :class:`LabelPlacer`:
    ``place`` is :meth:`LabelPlacer.place_offsets`, ``add_line`` takes a stroke width."""

    def __init__(self, ax: Axes, m: MatterCtx, margin_mm: float = 0.5) -> None:
        super().__init__(ax, m, margin_mm=margin_mm, apply_aspect=True)

    add_line = LabelPlacer.add_path
    add_box = LabelPlacer.add_box_mm
    clear = LabelPlacer.is_clear
    size = LabelPlacer.lines_size  # type: ignore[assignment]
    place = LabelPlacer.place_offsets  # type: ignore[assignment]


_ring = ring_offsets


# --------------------------------------------------------------------------- #
# cv
# --------------------------------------------------------------------------- #


def _gauss(x: np.ndarray, mu: float, sigma: float, amp: float) -> np.ndarray:
    return amp * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def _example_cv() -> dict[str, Any]:
    """Synthetic Ni(OH)2/NiOOH redox couple on bare and Co-doped Ni foam (Gaussian peaks)."""
    e_fwd = np.linspace(0.25, 1.15, 121)
    e_rev = e_fwd[::-1]

    def _j(amp: float, e_ox: float, e_red: float, cap: float) -> np.ndarray:
        jf = cap + _gauss(e_fwd, e_ox, 0.065, amp) - 0.15 * amp * np.exp(-(((e_fwd - (e_ox + 0.18)) / 0.14) ** 2))
        jr = -cap - _gauss(e_rev, e_red, 0.065, amp) + 0.15 * amp * np.exp(-(((e_rev - (e_red - 0.18)) / 0.14) ** 2))
        return np.round(np.concatenate([jf, jr]), 4)

    loop = np.round(np.concatenate([e_fwd, e_rev]), 4).tolist()
    return {
        "curves": {
            "Bare Ni foam": (loop, _j(2.1, 0.78, 0.62, 0.16).tolist()),
            "Co-doped NiOOH": (loop, _j(3.8, 0.73, 0.67, 0.24).tolist()),
        },
        "reference_electrode": "vs. RHE",
        "scan_rate": "20 mV s^-1",
        "electrolyte": "1.0 M KOH",
        "highlight": "Co-doped NiOOH",
        "title": "Co doping narrows the peak separation",
    }


def _expand_echem(value: Any) -> dict[str, Any]:
    """Arguments for :func:`cv` from an ``Echem`` or a BioLogic / Gamry file (last cycle)."""
    from ._core import load_dataset
    from .io import Echem

    ds = load_dataset(value, Echem, "curves")
    if ds.current is None:
        fail("the electrochemistry data has no current column.", "Pass a file or Echem with potential and current.")
    e, i = np.asarray(ds.potential, float), np.asarray(ds.current, float)
    t = np.asarray(ds.time, float) if ds.time is not None else None
    path = (ds.source or {}).get("path")
    name = Path(path).stem.replace("_", " ") if path else "CV"
    if ds.cycle is not None and len(np.unique(ds.cycle)) > 1:
        last = int(np.max(ds.cycle))
        sel = ds.cycle == last
        if sel.sum() < 5:
            last = int(np.unique(ds.cycle)[-2])
            sel = ds.cycle == last
        e, i = e[sel], i[sel]
        t = t[sel] if t is not None and t.shape == sel.shape else None
        name = f"{name}, cycle {last}"
    # The file states no electrolyte; its scan rate, when it has a time column, is measured.
    # A reference the file does not name is left to the caller (cv() then asks for it).
    out: dict[str, Any] = {"curves": {name: (e, i)}, "current_unit": "mA"}
    rate = _measured_scan_rate(e, t)
    if rate is not None:
        out["scan_rate"] = f"{rate:.3g} mV s^-1"
    ref = str(ds.reference or "").strip()
    if ref:
        out["reference_electrode"] = ref if ref.lower().startswith("vs") else f"vs. {ref}"
    return out


def _measured_scan_rate(e: np.ndarray, t: Any) -> float | None:
    """Median |dE/dt| (mV s⁻¹) of a sweep with a time column, as ``inspect`` reports it."""
    if t is None:
        return None
    t = np.asarray(t, float)
    if t.shape != e.shape or e.size < 4:
        return None
    dv, dt = np.diff(e), np.diff(t)
    ok = (dt > 0) & (np.abs(dv) > 0)
    if ok.sum() <= 3:
        return None
    rate = float(np.median(np.abs(dv[ok] / dt[ok]))) * 1000.0
    return rate if math.isfinite(rate) and rate > 0 else None


_RATE_RE = re.compile(r"^\s*([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)\s*(mV|V)\s*(?:s\^?-1|s⁻¹|/\s*s)\s*$")


def _scan_rate_mv_s(text: str | None) -> float | None:
    """``"50 mV s^-1"`` / ``"0.05 V/s"`` -> 50.0; None when the text is not a rate."""
    if not text:
        return None
    mt = _RATE_RE.match(text.replace("−", "-"))
    if mt is None:
        return None
    return float(mt.group(1)) * (1000.0 if mt.group(2) == "V" else 1.0)


def _cv_peaks(e: np.ndarray, j: np.ndarray) -> dict[str, float | None]:
    """Anodic and cathodic peaks: the extreme current on each sweep direction, when it is
    a peak (not the current still rising at the switching potential)."""
    step = np.diff(e)
    direction = np.concatenate([[step[0]], step])
    span = float(e.max() - e.min())
    out: dict[str, float | None] = {"e_pa": None, "i_pa": None, "e_pc": None, "i_pc": None}
    for sign, key in ((1, "a"), (-1, "c")):
        sel = np.flatnonzero(direction * sign > 0)
        if sel.size < 3:
            continue
        i = int(sel[np.argmax(j[sel] * sign)])
        vertex = float(e[sel].max() if sign > 0 else e[sel].min())
        if abs(float(e[i]) - vertex) <= 0.02 * span:
            continue
        out[f"e_p{key}"], out[f"i_p{key}"] = float(e[i]), float(j[i])
    return out


@matter_kind("cv", positional=("curves",), example=_example_cv, expand=_expand_echem)
def cv(
    curves: Mapping[str, tuple[Sequence[float], Sequence[float]]],
    *,
    reference_electrode: str | None = None,
    scan_rate: str | None = None,
    electrolyte: str | None = None,
    current_unit: str = "mA cm⁻²",
    highlight: str | None = None,
    arrow_indices: tuple[int, int] | None = None,
    e_half: float | None = None,
    title: str | None = None,
    height_mm: float = 64.0,
) -> Any:
    """Cyclic voltammograms (IUPAC convention: anodic current positive).

    ``curves`` maps names to ``(potential V, current)`` loops. For each, the anodic and
    cathodic peaks (E_pa, E_pc and their currents) are found on the forward and reverse
    sweeps, and ΔE_p and E½ = (E_pa + E_pc)/2 follow; a sweep whose current is still
    rising at the switching potential has no peak. ``e_half`` is kept as a supplied value
    and checked against the highlighted series (±10 mV). ``curves`` may also be an
    ``Echem`` or an instrument file (its last cycle; the scan rate is then measured from
    its time column and the reference taken from the file when it names one).

    ``reference_electrode`` (``"vs. RHE"``, ``"vs. Ag/AgCl (3 M KCl)"``) is required: a
    potential means nothing without its scale. ``scan_rate`` (``"50 mV s^-1"``) and
    ``electrolyte`` (``"1.0 M KOH"``) are shown when given; left out, the figure does not
    state them and a ``matter_condition_unstated`` advisory says so.
    """
    if not isinstance(curves, Mapping) or not curves:
        fail(
            "curves must map names to (potential, current) pairs.",
            "Pass curves={'sample': (E, j)} with E in V and j in the current unit.",
        )
    loops: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, pair in curves.items():
        if not isinstance(name, str) or not name.strip():
            fail(f"curve names must be text, got {name!r}.", "Name each curve.")
        if isinstance(pair, (str, bytes)) or not isinstance(pair, Sequence) or len(pair) != 2:
            fail(f"curves[{name!r}] must be a (potential, current) pair.", "Pass curves={'sample': (E, j)}.")
        e = as_1d(pair[0], f"curves[{name!r}] potential", min_len=5)
        j = as_1d(pair[1], f"curves[{name!r}] current", min_len=5)
        same_length(**{f"curves[{name!r}] potential": e, f"curves[{name!r}] current": j})
        if float(e.max() - e.min()) <= 0:
            fail(f"curves[{name!r}] has no potential sweep.", "Pass the potential of each point of the scan.")
        loops[name] = (e, j)
    if reference_electrode is None or (isinstance(reference_electrode, str) and not reference_electrode.strip()):
        fail("the potential scale is not stated (reference_electrode is missing).",
             "Pass reference_electrode= naming the scale the potentials are on, e.g. 'vs. RHE', "
             "'vs. Ag/AgCl (3 M KCl)' or 'vs. Fc/Fc+'.")  # fmt: skip
    for label, val in (("reference_electrode", reference_electrode), ("scan_rate", scan_rate),
                       ("electrolyte", electrolyte), ("current_unit", current_unit)):  # fmt: skip
        if val is not None and not isinstance(val, str):
            fail(f"{label} must be text.", f"Pass {label}= as a string.")
    scan_rate = scan_rate.strip() if scan_rate and scan_rate.strip() else None
    electrolyte = electrolyte.strip() if electrolyte and electrolyte.strip() else None
    scan_mv_s = _scan_rate_mv_s(scan_rate)
    names = list(loops)
    if highlight is not None and highlight not in loops:
        fail(f"highlight={highlight!r} is not one of the curves ({', '.join(names)}).", "Pass a curve name.")
    focus = highlight if highlight is not None else names[-1]
    if title is not None and not isinstance(title, str):
        fail("title must be text.", "Pass title= as a string.")
    height = as_float(height_mm, "height_mm", positive=True)
    n_focus = len(loops[focus][0])
    arrows: tuple[int, ...] = (n_focus // 5, (3 * n_focus) // 4)
    if arrow_indices is not None:
        if isinstance(arrow_indices, (str, bytes)) or not isinstance(arrow_indices, Sequence):
            fail("arrow_indices must be a pair of point indices.", "Pass arrow_indices=(60, 240).")
        arrows = tuple(int(as_float(a, "arrow_indices", minimum=0, maximum=n_focus - 1)) for a in arrow_indices)
    ref = reference_electrode.strip()
    pot_unit = f"V {ref}"
    unstated = [n for n, v in (("scan rate", scan_rate), ("electrolyte", electrolyte)) if v is None]

    # ---- facts ------------------------------------------------------------------------
    fact_list: list[Fact] = []
    peaks: dict[str, dict[str, float | None]] = {}
    issues: list[dict[str, Any]] = []
    for name, (e, j) in loops.items():
        p = _cv_peaks(e, j)
        if p["e_pa"] is not None and p["e_pc"] is not None:
            p["delta_e_p"] = 1000.0 * (p["e_pa"] - p["e_pc"])
            p["e_half"] = 0.5 * (p["e_pa"] + p["e_pc"])
        else:
            p["delta_e_p"] = p["e_half"] = None
        peaks[name] = p
        how = "extreme current on the {} sweep, from zero current (no baseline correction)"
        for key, unit, method in (
            ("e_pa", pot_unit, how.format("anodic")),
            ("i_pa", current_unit, how.format("anodic")),
            ("e_pc", pot_unit, how.format("cathodic")),
            ("i_pc", current_unit, how.format("cathodic")),
            ("delta_e_p", "mV", "Epa − Epc"),
            ("e_half", pot_unit, "(Epa + Epc)/2"),
        ):
            if p.get(key) is not None:
                digits = 1 if key == "delta_e_p" else 4
                fact_list.append(Fact(key, round(float(p[key]), digits), unit, item=name, method=method))
        if p["e_pa"] is None or p["e_pc"] is None:
            missing = "anodic" if p["e_pa"] is None else "cathodic"
            fact_list.append(Fact("e_half", "n/a", item=name, method=f"no {missing} peak: the current rises to the switching potential"))
    if e_half is not None:
        value = as_float(e_half, "e_half")
        twin = next((f for f in fact_list if f.quantity == "e_half" and f.item == focus and not isinstance(f.value, str)), None)
        if twin is None:
            fact_list.append(Fact("e_half", value, pot_unit, item=focus, method="supplied by the caller", provenance="supplied"))
        else:
            supplied, issue = check_supplied(twin, value, rel_tol=0.0, abs_tol=0.010)
            fact_list.append(supplied)
            if issue is not None:
                issues.append(issue)

    # ---- drawing ------------------------------------------------------------------------
    fp = peaks[focus]

    def _draw(ax: Axes, m: MatterCtx) -> None:
        clean_axes(ax, m, grid_x=False, grid_y=True)
        all_e = np.concatenate([lp[0] for lp in loops.values()])
        all_j = np.concatenate([lp[1] for lp in loops.values()])
        e_span = float(all_e.max() - all_e.min())
        j_span = max(float(all_j.max() - all_j.min()), 1e-12)
        ax.set_xlim(float(all_e.min()) - 0.04 * e_span, float(all_e.max()) + 0.04 * e_span)
        ax.set_ylim(float(all_j.min()) - 0.10 * j_span, float(all_j.max()) + 0.10 * j_span)
        density = "Current density" if "cm" in current_unit else "Current"
        ax.set_xlabel(m.chem(f"E (V {ref})"), fontsize=m.label_pt)
        ax.set_ylabel(m.chem(f"{density} ({current_unit})"), fontsize=m.label_pt)
        m.refit(ax)
        ax.axhline(0.0, color=m.theme.axis, lw=m.lw(0.7), ls=":", zorder=1)
        col_f = m.accent(0)
        for name, (e, j) in loops.items():
            is_f = name == focus
            ax.plot(e, j, color=col_f if is_f else m.theme.muted, lw=m.lw(1.5 if is_f else 1.0),
                    alpha=1.0 if is_f else 0.85, zorder=5 if is_f else 3)  # fmt: skip
        e_f, j_f = loops[focus]
        for idx in arrows:
            i0 = max(0, min(len(e_f) - 3, idx))
            ax.annotate("", xy=(e_f[i0 + 2], j_f[i0 + 2]), xytext=(e_f[i0], j_f[i0]), zorder=6,
                        arrowprops={"arrowstyle": "-|>", "color": col_f, "lw": m.lw(1.0),
                                    "mutation_scale": m.ms(8.0), "shrinkA": 0, "shrinkB": 0})  # fmt: skip
        if fp.get("e_half") is not None:
            eh = float(fp["e_half"])
            line_col = m.ctx.text_color(col_f)
            ax.axvline(eh, color=col_f, lw=m.lw(0.8), ls="--", alpha=0.7, zorder=2)
            pl = _Placer(ax, m)
            pl.add_zero_line()
            for name, (e, j) in loops.items():
                pl.add_line(e, j, width_mm=0.5)
            lines = [m.chem(f"E_{{1/2}} = {eh:.2f} V")]
            if m.width_em >= 24 and fp.get("delta_e_p") is not None:
                lines.append(m.chem(f"ΔE_p = {fp['delta_e_p']:.0f} mV"))
            y_lo, y_hi = ax.get_ylim()
            # Beside the E½ line, as close to it as the curves allow.
            spots = []
            for gap in (1.0, 3.0, 6.0, 10.0):
                for frac in (0.04, 0.96, 0.25, 0.75):
                    va = "bottom" if frac < 0.5 else "top"
                    for ha, dx in (("left", gap), ("right", -gap)):
                        spots.append((y_lo + frac * (y_hi - y_lo), dx, ha, va))
            for y, dx, ha, va in spots:
                got = pl.place((eh, y), lines, m.annot_pt, [(dx, 0.0, ha, va)], weight="bold")
                if got is not None:
                    ax.text(got[0], got[1], "\n".join(lines), ha=ha, va=va, fontsize=m.annot_pt,
                            fontweight="bold", color=line_col, linespacing=1.15, zorder=7)  # fmt: skip
                    break

    if unstated:
        issues.append({
            "rule": "matter_condition_unstated", "severity": "warning", "blocks_ship": False,
            "message": f"The {' and '.join(unstated)} of the voltammograms {'is' if len(unstated) == 1 else 'are'} not stated, so the figure does not show {'it' if len(unstated) == 1 else 'them'}.",
            "fix_hint": "Pass " + " and ".join(f"{n.replace(' ', '_')}=" for n in unstated)
            + " (e.g. scan_rate='50 mV s^-1', electrolyte='1.0 M KOH'); peak currents and separations depend on them.",
        })  # fmt: skip
    others = [n for n in names if n != focus]
    conditions = " in ".join(chem(t, "unicode") for t in (scan_rate, electrolyte) if t)
    parts = [conditions, "anodic current positive (IUPAC)"]
    if others:
        parts.append(f"{focus} (highlighted), {', '.join(others)} (grey)")
    note = "; ".join(p for p in parts if p)
    return matter_panel(
        "cv",
        _draw,
        title=title or "Cyclic voltammetry",
        label="Current density" if "cm" in current_unit else "Current",
        unit=current_unit,
        height_mm=height,
        describe=f"Cyclic voltammetry ({', '.join(t for t in (ref, chem(scan_rate or '', 'plain'), chem(electrolyte or '', 'plain')) if t)})",
        facts=fact_list,
        measure_note=note,
        issues=issues,
        data={
            "curves": loops,
            "reference_electrode": ref,
            "scan_rate": scan_rate,
            "scan_rate_mV_s": scan_mv_s,
            "electrolyte": electrolyte,
            "current_unit": current_unit,
            "highlight": focus,
            "peaks": peaks,
            "iupac": True,
        },
    )


# --------------------------------------------------------------------------- #
# nyquist
# --------------------------------------------------------------------------- #


def _randles(f: np.ndarray, rs: float, rct: float, cdl: float, sigma: float) -> np.ndarray:
    w = 2.0 * np.pi * f
    zw = sigma / np.sqrt(w) * (1.0 - 1.0j)
    return rs + 1.0 / (1.0 / (rct + zw) + 1.0j * w * cdl)


def _example_nyquist() -> dict[str, Any]:
    """Synthetic Randles-circuit EIS (R_s, R_ct, C_dl, Warburg) with Gaussian noise."""
    f = np.logspace(4.5, -0.5, 36)
    rng = np.random.default_rng(77)
    z1 = _randles(f, 3.2, 42.0, 2.2e-5, 0.75)
    z2 = _randles(f, 3.0, 14.5, 3.8e-5, 0.55)
    n1, n2 = rng.normal(0, 0.35, (2, f.size)), rng.normal(0, 0.2, (2, f.size))
    r = lambda a: np.round(a, 3).tolist()
    i100, i1, i10 = (int(np.argmin(np.abs(f - v))) for v in (100.0, 1.0, 10.0))
    return {
        "series": {
            "Bare Ni foam": (r(z1.real + n1[0]), r(-z1.imag + n1[1])),
            "Co-doped NiOOH": (r(z2.real + n2[0]), r(-z2.imag + n2[1])),
        },
        "frequencies": {"Bare Ni foam": r(f), "Co-doped NiOOH": r(f)},
        "freq_markers": {
            "Bare Ni foam": [(float(z1.real[i100]), float(-z1.imag[i100]), "100 Hz"), (float(z1.real[i1]), float(-z1.imag[i1]), "1 Hz")],
            "Co-doped NiOOH": [(float(z2.real[i10]), float(-z2.imag[i10]), "10 Hz")],
        },
        "highlight": "Co-doped NiOOH",
        "title": "Co doping cuts the charge-transfer resistance",
    }  # fmt: skip


def _expand_impedance(value: Any) -> dict[str, Any]:
    """Arguments for :func:`nyquist` from an ``Impedance`` or an EIS file."""
    from ._core import load_dataset
    from .io import Impedance

    ds = load_dataset(value, Impedance, "series")
    path = (ds.source or {}).get("path")
    name = Path(path).stem.replace("_", " ") if path else "EIS"
    return {
        "series": {name: (np.asarray(ds.z_real, float), -np.asarray(ds.z_imag, float))},
        "frequencies": {name: np.asarray(ds.frequency, float)},
        "unit": "Ω",
    }


#: An arc's apex is confirmed when −Z'' then falls this fraction below it; the arc ends at the
#: lowest point before −Z'' rises this fraction (of the apex height) again (a diffusion tail
#: or a second arc).
_ARC_DROP = 0.10


def _leader_hits_text(pl: Any, anchor: tuple[float, float]) -> bool:
    """True when the leader from ``anchor`` to the last placed box crosses another text box."""
    box = pl.boxes[-1]
    p = pl.mm(*anchor)[0]
    end = np.array([min(max(p[0], box[0]), box[2]), min(max(p[1], box[1]), box[3])])
    for t in np.linspace(0.05, 0.95, 24):
        x, y = p + t * (end - p)
        if any(b[0] - 0.2 <= x <= b[2] + 0.2 and b[1] - 0.2 <= y <= b[3] + 0.2 for b in pl.boxes[:-1]):
            return True
    return False


def _arc_segment(nzi: np.ndarray) -> tuple[int, int, int, bool]:
    """``(start, apex, end, closed)`` of the high-frequency (charge-transfer) arc.

    Points run from high to low frequency. The apex is the first local maximum of −Z''
    from the high-frequency end that −Z'' then falls ``_ARC_DROP`` below; the arc ends at
    the minimum that follows, before −Z'' rises again (a Warburg tail or a second arc).
    ``closed`` is False when −Z'' never falls back from a maximum: no arc can be isolated.
    """
    n = len(nzi)
    start = int(np.argmax(nzi >= 0)) if (nzi >= 0).any() else 0
    # Read the shape from a running median of five (measurement noise is not an apex), and
    # demand each fall or rise exceed both _ARC_DROP of the apex and three times the noise.
    y = np.asarray(nzi, float)
    if n >= 9:
        pad = np.pad(y, 2, mode="edge")
        y = np.median(np.lib.stride_tricks.sliding_window_view(pad, 5), axis=1)
    noise = 1.4826 * float(np.median(np.abs(np.asarray(nzi, float) - y))) if n >= 9 else 0.0
    apex, closed = start, False
    for j in range(start, n):
        if y[j] > y[apex]:
            apex = j
        elif y[apex] > 0 and y[apex] - y[j] > max(_ARC_DROP * y[apex], 3.0 * noise):
            closed = True
            break
    end = apex
    if closed:
        rise = max(_ARC_DROP * y[apex], 3.0 * noise)
        for j in range(apex, n):
            if y[j] < y[end]:
                end = j
            elif y[j] > y[end] + rise:
                break
    return start, apex, end, closed


def _arc_fit(zr: np.ndarray, nzi: np.ndarray) -> dict[str, Any]:
    """R_s and R_ct from an algebraic (Kåsa) circle fit to the high-frequency arc alone.

    The arc is isolated by :func:`_arc_segment` (first apex from the high-frequency end to
    the minimum after it), so a diffusion tail or a second arc at lower frequency is not
    fitted; the circle's real-axis intercepts give R_s and R_s + R_ct. When no closed arc
    can be isolated, ``r_s`` and ``r_ct`` are None and ``method`` says why.
    """
    start, apex, end, closed = _arc_segment(nzi)
    out: dict[str, Any] = {"start": start, "end": end, "apex": apex, "closed": closed}
    x, y = zr[start : end + 1], nzi[start : end + 1]
    seg = f"points {start + 1}–{end + 1} of {len(zr)} (high-frequency arc, apex to the following minimum)"
    if not closed or len(x) < 4:
        out.update(r_s=None, r_ct=None, center=None, radius=None, segment=seg,
                   method="no closed arc: −Z'' does not fall back after its first maximum")  # fmt: skip
        return out
    a_mat = np.column_stack([x, y, np.ones_like(x)])
    coef, *_ = np.linalg.lstsq(a_mat, -(x**2 + y**2), rcond=None)
    cx, cy = -coef[0] / 2.0, -coef[1] / 2.0
    r2 = cx**2 + cy**2 - coef[2]
    if r2 > cy**2 and r2 > 0:
        half = math.sqrt(r2 - cy**2)
        out.update(r_s=float(cx - half), r_ct=float(2.0 * half), center=(float(cx), float(cy)),
                   radius=float(math.sqrt(r2)), segment=seg,
                   method=f"Kåsa circle fit to {seg}; real-axis intercepts")  # fmt: skip
        return out
    lo = float(np.min(x))
    out.update(r_s=lo, r_ct=float(x[-1] - lo), center=None, radius=None, segment=seg,
               method=f"real-axis span of {seg} (circle fit failed)")  # fmt: skip
    return out


@matter_kind("nyquist", positional=("series",), example=_example_nyquist, expand=_expand_impedance)
def nyquist(
    series: Mapping[str, tuple[Sequence[float], Sequence[float]]],
    *,
    fits: Mapping[str, tuple[Sequence[float], Sequence[float]]] = (),
    freq_markers: Mapping[str, Sequence[tuple[float, float, str]]] = (),
    unit: str = "Ω cm²",
    highlight: str | None = None,
    rct_summary: Sequence[str] = (),
    title: str | None = None,
    height_mm: float = 64.0,
    frequencies: Mapping[str, Sequence[float]] | None = None,
    fit_model: str | Mapping[str, str] | None = None,
) -> Any:
    """Nyquist impedance plot on equal (1:1) axes: ``series`` maps names to
    ``(Z', −Z'')`` in ``unit``.

    R_s and R_ct of each series come from a circle fit to its high-frequency arc (see
    the facts' method); the change in R_ct from every other series to the highlighted
    one is reported. ``fits`` draws supplied equivalent-circuit curves instead of the
    circle fit; ``fit_model`` names the model they come from (one for all, or per series),
    e.g. ``"Rs + (Rct || CPE) + W"``. ``frequencies`` (Hz, per series) orders the points and gives the arc
    apex frequency. ``freq_markers`` labels points ``[(Z', −Z'', "100 Hz"), ...]``.
    Numbers in ``rct_summary`` lines are checked against the computed R_ct values.
    ``series`` may also be an ``Impedance`` or an EIS file.
    """
    if not isinstance(series, Mapping) or not series:
        fail("series must map names to (Z', −Z'') pairs.", "Pass series={'sample': (z_real, minus_z_imag)}.")
    data_sets: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, pair in series.items():
        if not isinstance(name, str) or not name.strip():
            fail(f"series names must be text, got {name!r}.", "Name each series.")
        if isinstance(pair, (str, bytes)) or not isinstance(pair, Sequence) or len(pair) != 2:
            fail(f"series[{name!r}] must be a (Z', −Z'') pair.", "Pass series={'sample': (z_real, minus_z_imag)}.")
        zr = as_1d(pair[0], f"series[{name!r}] Z'", min_len=3)
        zi = as_1d(pair[1], f"series[{name!r}] −Z''", min_len=3)
        same_length(**{f"series[{name!r}] Z'": zr, f"series[{name!r}] −Z''": zi})
        data_sets[name] = (zr, zi)
    names = list(data_sets)
    freq: dict[str, np.ndarray] = {}
    if frequencies is not None:
        if not isinstance(frequencies, Mapping):
            fail("frequencies must map series names to frequency arrays (Hz).", "Pass frequencies={'sample': f}.")
        for name, vals in frequencies.items():
            if name not in data_sets:
                fail(f"frequencies names {name!r}, which is not a series.", f"Use names from: {', '.join(names)}.")
            freq[name] = as_1d(vals, f"frequencies[{name!r}]", positive=True)
            same_length(**{f"frequencies[{name!r}]": freq[name], f"series[{name!r}] Z'": data_sets[name][0]})
    for name in names:
        zr, zi = data_sets[name]
        order = np.argsort(-freq[name], kind="stable") if name in freq else np.argsort(zr, kind="stable")
        data_sets[name] = (zr[order], zi[order])
        if name in freq:
            freq[name] = freq[name][order]
    fit_curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if fits:
        if not isinstance(fits, Mapping):
            fail("fits must map series names to (Z', −Z'') curves.", "Pass fits={'sample': (z_real, minus_z_imag)}.")
        for name, pair in fits.items():
            if name not in data_sets:
                fail(f"fits names {name!r}, which is not a series.", f"Use names from: {', '.join(names)}.")
            if isinstance(pair, (str, bytes)) or not isinstance(pair, Sequence) or len(pair) != 2:
                fail(f"fits[{name!r}] must be a (Z', −Z'') pair.", "Pass fits={'sample': (z_real, minus_z_imag)}.")
            fx, fy = as_1d(pair[0], f"fits[{name!r}] Z'"), as_1d(pair[1], f"fits[{name!r}] −Z''")
            same_length(**{f"fits[{name!r}] Z'": fx, f"fits[{name!r}] −Z''": fy})
            fit_curves[name] = (fx, fy)
    models: dict[str, str] = {}
    if fit_model is not None:
        if not fit_curves:
            fail("fit_model names the model of supplied fits, and no fits= are given.",
                 "Pass fits={'sample': (z_real, minus_z_imag)} with it, or drop fit_model=.")  # fmt: skip
        if isinstance(fit_model, str):
            if not fit_model.strip():
                fail("fit_model is empty.", "Pass fit_model='Rs + (Rct || CPE) + W', or leave it out.")
            models = {name: fit_model.strip() for name in fit_curves}
        elif isinstance(fit_model, Mapping):
            for name, model in fit_model.items():
                if name not in fit_curves:
                    fail(f"fit_model names {name!r}, which has no supplied fit.", f"Use names from: {', '.join(fit_curves)}.")
                if not isinstance(model, str) or not model.strip():
                    fail(f"fit_model[{name!r}] must name a model.", "Pass fit_model={'sample': 'Rs + (Rct || CPE)'}.")
                models[name] = model.strip()
        else:
            fail("fit_model must be text or a mapping of series names to text.", "Pass fit_model='Rs + (Rct || CPE) + W'.")
    markers: dict[str, list[tuple[float, float, str]]] = {}
    if freq_markers:
        if not isinstance(freq_markers, Mapping):
            fail("freq_markers must map series names to [(Z', −Z'', label)].", "Pass freq_markers={'s': [(10, 5, '1 Hz')]}.")
        for name, items in freq_markers.items():
            if name not in data_sets:
                fail(f"freq_markers names {name!r}, which is not a series.", f"Use names from: {', '.join(names)}.")
            rows = []
            for i, it in enumerate(items):
                if isinstance(it, (str, bytes)) or not isinstance(it, Sequence) or len(it) != 3:
                    fail(f"freq_markers[{name!r}][{i}] must be (Z', −Z'', label).", "Pass [(10.0, 5.0, '1 Hz')].")
                rows.append((as_float(it[0], "freq_markers Z'"), as_float(it[1], "freq_markers −Z''"), str(it[2])))
            markers[name] = rows
    if not isinstance(unit, str):
        fail("unit must be text.", "Pass unit='Ω cm²'.")
    if highlight is not None and highlight not in data_sets:
        fail(f"highlight={highlight!r} is not one of the series ({', '.join(names)}).", "Pass a series name.")
    focus = highlight if highlight is not None else names[-1]
    if isinstance(rct_summary, str):
        rct_summary = [rct_summary]
    if title is not None and not isinstance(title, str):
        fail("title must be text.", "Pass title= as a string.")
    height = as_float(height_mm, "height_mm", positive=True)

    # ---- facts ------------------------------------------------------------------------
    arcs = {name: _arc_fit(*data_sets[name]) for name in names}
    fact_list: list[Fact] = []
    issues: list[dict[str, Any]] = []
    rct_facts: dict[str, Fact] = {}
    for name in names:
        a = arcs[name]
        if a["r_ct"] is None:
            issues.append({
                "rule": "matter_arc_not_isolated", "severity": "warning", "blocks_ship": False,
                "message": f"No closed charge-transfer arc could be isolated in {name!r} (−Z'' never falls back "
                "after its first maximum), so no Rs or Rct is reported for it.",
                "fix_hint": "Measure to lower frequency so the arc closes, or pass fits= from an equivalent-circuit "
                "fit (with fit_model=).",
            })  # fmt: skip
            continue
        method = a["method"]
        fact_list.append(Fact("r_s", float(f"{a['r_s']:.6g}"), unit, item=name, method=method))
        rct_facts[name] = Fact("r_ct", float(f"{a['r_ct']:.6g}"), unit, item=name, method=method)
        fact_list.append(rct_facts[name])
        if name in freq:
            fa = float(freq[name][a["apex"]])
            fact_list.append(Fact("apex_frequency", float(f"{fa:.6g}"), "Hz", item=name, method="frequency of the high-frequency arc's apex"))
    for other in names:
        if other == focus or arcs[focus]["r_ct"] is None or not (arcs[other]["r_ct"] or 0) > 0:
            continue
        change = 100.0 * (arcs[focus]["r_ct"] - arcs[other]["r_ct"]) / arcs[other]["r_ct"]
        fact_list.append(Fact("rct_change", round(change, 2), "%", item=f"{focus} vs {other}",
                              method=f"(Rct of {focus} − Rct of {other}) / Rct of {other}"))  # fmt: skip
    number = re.compile(r"[-−]?\d+(?:\.\d+)?(?!\s*%)(?![\d.])")
    for line in rct_summary:
        if not isinstance(line, str):
            fail("rct_summary must be a list of text lines.", "Pass rct_summary=['Rct: 42 → 14.5 Ω cm²'].")
        fact_list.append(Fact("rct_summary", chem(line, "plain"), method="supplied by the caller", provenance="supplied"))
        if not re.search(r"R[\s_]*\{?ct", line, flags=re.IGNORECASE):
            continue
        for tok in number.findall(line):
            val = float(tok.replace("−", "-"))
            if not rct_facts:
                break
            twin = min(rct_facts.values(), key=lambda f: abs(float(f.value) - val))
            supplied, issue = check_supplied(twin, val, rel_tol=0.10)
            if issue is not None:
                issues.append(fact_mismatch_issue(twin, supplied, "±10% of the nearest computed Rct"))

    # ---- drawing ------------------------------------------------------------------------
    def _draw(ax: Axes, m: MatterCtx) -> None:
        clean_axes(ax, m, grid_x=True, grid_y=True)
        all_x = np.concatenate([d[0] for d in data_sets.values()] + [c[0] for c in fit_curves.values()])
        all_y = np.concatenate([d[1] for d in data_sets.values()] + [c[1] for c in fit_curves.values()])
        x_lo = min(0.0, float(all_x.min()))
        x_hi = float(all_x.max()) * 1.06
        y_lo = min(0.0, float(all_y.min()))
        y_hi = float(all_y.max()) * 1.12
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(y_lo, y_hi)
        ax.set_xlabel(m.chem(f"Z' ({unit})"), fontsize=m.label_pt)
        ax.set_ylabel(m.chem(f"−Z'' ({unit})"), fontsize=m.label_pt)
        m.refit(ax)
        # 1:1 axes: extend the short range into headroom (up to 1.6x for -Z'', 1.25x for
        # Z'); past that the plot box narrows instead of showing empty impedance.
        w_mm, h_mm = m.axes_mm(ax)
        per_mm = max((x_hi - x_lo) / w_mm, (y_hi - y_lo) / h_mm)
        x_hi = x_lo + min(per_mm * w_mm, 1.25 * (x_hi - x_lo))
        y_hi = y_lo + min(per_mm * h_mm, 1.6 * (y_hi - y_lo))
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(y_lo, y_hi)
        ax.set_aspect("equal", adjustable="box")

        col_f = m.accent(0)
        pl = _Placer(ax, m)
        radius = math.sqrt(m.area(14.0)) / 2 * PT_TO_MM
        for name in names:
            zr, zi = data_sets[name]
            is_f = name == focus
            col = col_f if is_f else m.theme.muted
            ax.scatter(zr, zi, s=m.area(14.0 if is_f else 12.0), facecolor=col if is_f else m.theme.background,
                       edgecolor=col, linewidths=m.lw(0.8), zorder=5 if is_f else 4)  # fmt: skip
            pl.add_points(zr, zi, radius)
            a = arcs[name]
            if name in fit_curves:
                fx, fy = fit_curves[name]
            elif a.get("center") is not None:
                cx, cy = a["center"]
                rad = a["radius"]
                t0 = math.asin(max(-1.0, min(1.0, -cy / rad)))
                theta = np.linspace(math.pi - t0, t0, 120)
                fx, fy = cx + rad * np.cos(theta), cy + rad * np.sin(theta)
            else:
                fx = fy = None
            if fx is not None and fy is not None:
                # over the open markers of a muted series, so its fit stays visible through them
                ax.plot(fx, fy, color=col, lw=m.lw(1.1 if is_f else 0.9), zorder=3 if is_f else 4.5)
                pl.add_line(fx, fy, width_mm=0.4)
        step = m.annot_pt * PT_TO_MM * 0.9
        # Frequency labels: outward from their arc, on a leader that crosses no data.
        for name, rows in markers.items():
            centre = arcs[name].get("center") or (float(np.mean(data_sets[name][0])), 0.0)
            for fx_, fy_, lbl in rows:
                ax.scatter([fx_], [fy_], s=m.area(22.0), color=m.theme.ink, zorder=6, edgecolors="none")
                pl.add_points([fx_], [fy_], math.sqrt(m.area(22.0)) / 2 * PT_TO_MM)
            for fx_, fy_, lbl in rows:
                p_mm = pl.mm(fx_, fy_)[0]
                c_mm = pl.mm(*centre)[0]
                base = math.atan2(p_mm[1] - c_mm[1], p_mm[0] - c_mm[0])
                offsets = []
                for dist in (1.6, 3.0, 4.5, 6.5, 9.0):
                    for turn in (0.0, 0.5, -0.5, 1.0, -1.0, 1.5, -1.5, 2.0, -2.0, 2.5, -2.5, 3.1):
                        ang = base + turn
                        dx, dy = math.cos(ang) * (dist + 0.5), math.sin(ang) * (dist + 0.5)
                        ha = "left" if dx > 0.3 else ("right" if dx < -0.3 else "center")
                        va = "bottom" if dy > 0.3 else ("top" if dy < -0.3 else "center")
                        offsets.append((dx, dy, ha, va))
                got = pl.place((fx_, fy_), [lbl], m.annot_pt, offsets, weight="bold", leader_from=(fx_, fy_))
                if got is None:
                    advise_dropped(m, lbl, "frequency marker")
                    continue
                x, y, ha, va, leader = got
                if leader:
                    box = pl.boxes[-1]
                    p = pl.mm(fx_, fy_)[0]
                    end = pl.data(min(max(p[0], box[0]), box[2]), min(max(p[1], box[1]), box[3]))
                    ax.plot([fx_, end[0]], [fy_, end[1]], color=m.theme.ink, lw=m.lw(0.6), zorder=6)
                ax.text(x, y, lbl, ha=ha, va=va, fontsize=m.annot_pt, fontweight="bold", color=m.theme.ink, zorder=7)
        # Series names with their R_ct, above (or inside) each arc.
        for name in sorted(names, key=lambda n: (arcs[n]["r_ct"] is None, arcs[n]["r_ct"] or 0.0)):
            zr, zi = data_sets[name]
            a = arcs[name]
            is_f = name == focus
            col = m.ctx.text_color(col_f if is_f else m.theme.muted)
            ax_x = float(zr[a["apex"]])
            ax_y = float(zi[a["apex"]])
            lines = [m.chem(name)] + ([m.chem(f"R_ct = {a['r_ct']:.3g} {unit}")] if a["r_ct"] is not None else [])
            weight = "bold" if is_f else "normal"
            got = None
            # Near the apex first; then farther out on a leader, from the apex or another
            # point of the arc, before the R_ct line is given up and then the label.
            anchors = [(ax_x, ax_y)] + [(float(zr[k]), float(zi[k])) for k in
                                        sorted({a["end"], (a["start"] + a["apex"]) // 2, (a["apex"] + a["end"]) // 2})]
            for text_lines in (lines, lines[:1]):
                for anchor in anchors:
                    got = pl.place(anchor, text_lines, m.annot_pt, _ring(step, rings=7), weight=weight,
                                   leader_from=anchor)  # fmt: skip
                    if got is not None and got[4] and _leader_hits_text(pl, anchor):
                        pl.boxes.pop()  # its leader would cross another label: not here
                        got = None
                    if got is not None:
                        break
                if got is not None:
                    lines = text_lines
                    break
            if got is None:
                advise_dropped(m, name, "series label")
                continue
            x_, y_, ha_, va_, leader = got
            if leader:
                box = pl.boxes[-1]
                p_ = pl.mm(*anchor)[0]
                end_ = pl.data(min(max(p_[0], box[0]), box[2]), min(max(p_[1], box[1]), box[3]))
                ax.plot([anchor[0], end_[0]], [anchor[1], end_[1]], color=col, lw=m.lw(0.6), zorder=6)
            ax.text(x_, y_, "\n".join(lines), ha=ha_, va=va_, fontsize=m.annot_pt,
                    fontweight=weight, color=col, linespacing=1.15, zorder=7)  # fmt: skip

    if fit_curves:
        shown = sorted(set(models.values()))
        line_key = "lines: supplied fit" + (f" ({'; '.join(shown)})" if len(shown) == 1 else
                                            f" ({'; '.join(f'{n}: {v}' for n, v in models.items())})" if shown else "")
    else:
        line_key = "lines: circle fit to each high-frequency arc (gives Rs, Rct)"
    others = [n for n in names if n != focus]
    sym_key = f"filled: {focus}; open: {', '.join(others)}" if others else "measured (points)"
    return matter_panel(
        "nyquist",
        _draw,
        title=title or "Impedance (Nyquist)",
        label="−Z''",
        unit=unit,
        height_mm=height,
        describe=f"Nyquist impedance plot on equal axes ({chem(unit, 'plain')})",
        facts=fact_list,
        measure_note=f"1:1 axes; {sym_key}; {line_key}",
        issues=issues,
        data={
            "series": data_sets,
            "frequencies": freq,
            "fits": fit_curves,
            "fit_model": models or None,
            "freq_markers": markers,
            "unit": unit,
            "highlight": focus,
            "aspect_equal": True,
            "arcs": {n: {k: v for k, v in a.items()} for n, a in arcs.items()},
        },
    )
