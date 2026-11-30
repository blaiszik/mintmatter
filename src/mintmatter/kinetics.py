"""Electrocatalysis kinetics: polarisation curves (``matter.lsv``) and Tafel plots (``matter.tafel``).

Conventions (stated in each panel's measure line): anodic current positive (IUPAC); potentials on
a named scale (``reference_electrode=`` is required, never defaulted); current density per
geometric electrode area. Overpotentials are magnitudes, |E − E_eq|, in mV, with E_eq from the
reaction preset on the RHE scale (HER 0 V, OER and ORR 1.23 V) or ``equilibrium_potential=``.
Whether the potentials are iR-corrected is stated; given a solution resistance the correction
E − f·I·R_s is applied here and stated.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.ticker import MaxNLocator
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
    FAR_TIERS,
    NARROW_EM,
    WIDE_DIRS,
    Label,
    LabelPlacer,
    clean_axes,
    draw_label,
    text_arg,
)
from ._text import chem
from .battery import _MARKER_NAMES, _MARKERS, _scale, _series_colour

# Shared helpers (mintmatter._style) under the names this module was written with.
_FAR_TIERS = FAR_TIERS
_Label = Label
_NARROW_EM = NARROW_EM
_Placer = LabelPlacer
_WIDE_DIRS = WIDE_DIRS
_draw_spot = draw_label
_text_arg = text_arg

__all__ = ["lsv", "tafel"]

QUANTITY_LABELS.update(
    {
        "potential_at_benchmark": "Potential at the benchmark current density",
        "overpotential_difference": "Overpotential difference",
        "tafel_slope": "Tafel slope",
        "exchange_current_density": "Exchange current density",
    }
)

# Equilibrium potentials on the RHE scale (V) and the sign of the reaction's current.
_REACTIONS = {"HER": (0.0, -1.0), "OER": (1.23, 1.0), "ORR": (1.23, -1.0)}
_CURRENT_UNITS = ("mA cm^-2", "mA")
_SLOPE_REL_TOL = 0.10
_SLOPE_ABS_TOL = 5.0  # mV/dec


# --------------------------------------------------------------------------- #
# Shared validation
# --------------------------------------------------------------------------- #


def _curves(curves: Any) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    hint = "Pass curves={'catalyst': (potential_V, current)}."
    if not isinstance(curves, Mapping) or not curves:
        fail("curves must map catalyst names to (potential, current) pairs.", hint)
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, pair in curves.items():
        if not isinstance(name, str) or not name.strip():
            fail(f"curve names must be text, got {name!r}.", "Name each catalyst.")
        if isinstance(pair, (str, bytes)) or not isinstance(pair, Sequence) or len(pair) != 2:
            fail(f"curves[{name!r}] must be a (potential, current) pair.", hint)
        e = as_1d(pair[0], f"curves[{name!r}] potential", min_len=5)
        j = as_1d(pair[1], f"curves[{name!r}] current", min_len=5)
        same_length(**{f"curves[{name!r}] potential": e, f"curves[{name!r}] current": j})
        if float(e.max() - e.min()) <= 0:
            fail(f"curves[{name!r}] has no potential sweep.", "Pass the potential of each point of the scan.")
        out[name] = (e, j)
    return out


def _setup(
    reference_electrode: Any,
    reaction: Any,
    equilibrium_potential: Any,
    current_unit: Any,
    area_cm2: Any,
    ir_corrected: Any,
    r_solution_ohm: Any,
    ir_fraction: Any,
) -> dict[str, Any]:
    """Scale, reaction, current unit and iR treatment shared by lsv and tafel."""
    scale = _scale(reference_electrode, allow_cell=False)
    rxn = one_of(reaction, "reaction", tuple(_REACTIONS)) if reaction is not None else None
    is_rhe = scale["ref"] is not None and scale["ref"].replace(" ", "").lower().endswith("rhe")
    e_eq = None
    if equilibrium_potential is not None:
        e_eq = as_float(equilibrium_potential, "equilibrium_potential")
    elif rxn is not None:
        if not is_rhe:
            fail(f"the {rxn} preset gives E_eq = {_REACTIONS[rxn][0]:g} V on the RHE scale, and the potentials are {scale['ref']}.",
                 "Convert the potentials to RHE (E_RHE = E_ref + E°_ref + 0.059·pH) and pass reference_electrode='RHE', "
                 "or pass equilibrium_potential= on your scale.")  # fmt: skip
        e_eq = _REACTIONS[rxn][0]
    unit = one_of(current_unit, "current_unit", _CURRENT_UNITS)
    area = as_float(area_cm2, "area_cm2", positive=True) if area_cm2 is not None else None
    if not isinstance(ir_corrected, (bool, np.bool_)):
        fail(f"ir_corrected must be True or False, got {ir_corrected!r}.", "Pass ir_corrected=True if the instrument or you already corrected for iR.")
    rs = as_float(r_solution_ohm, "r_solution_ohm", minimum=0.0) if r_solution_ohm is not None else None
    frac = as_float(ir_fraction, "ir_fraction", positive=True, maximum=1.0)
    if rs is not None and ir_corrected:
        fail("r_solution_ohm is given for data marked ir_corrected=True; it would be corrected twice.",
             "Drop r_solution_ohm= for corrected data, or pass ir_corrected=False to apply the correction here.")  # fmt: skip
    if rs is not None and unit == "mA cm^-2" and area is None:
        fail("an iR correction needs the current in amperes, and the currents are densities with no electrode area.",
             "Pass area_cm2= (geometric electrode area), or current_unit='mA' with absolute currents.")  # fmt: skip
    density = unit == "mA cm^-2" or area is not None
    plot_unit = "mA cm^-2" if density else "mA"
    if rs is not None:
        ir_text = f"iR-corrected with Rs = {rs:g} Ω (E − {frac:.0%} × I × Rs)"
    elif ir_corrected:
        ir_text = "iR-corrected (as supplied)"
    else:
        ir_text = "not iR-corrected"
    return {"scale": scale, "reaction": rxn, "e_eq": e_eq, "unit_in": unit, "area": area, "density": density,
            "unit": plot_unit, "rs": rs, "ir_fraction": frac, "ir_corrected": bool(ir_corrected) or rs is not None,
            "ir_text": ir_text}  # fmt: skip


def _convert(s: dict[str, Any], e: np.ndarray, i: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(corrected potential, plotted current) from raw arrays."""
    j = i / s["area"] if (s["unit_in"] == "mA" and s["area"] is not None) else i
    if s["rs"] is not None:
        amps = (i * s["area"] if s["unit_in"] == "mA cm^-2" else i) / 1000.0
        e = e - s["ir_fraction"] * amps * s["rs"]
    return e, j


def _crossing(e: np.ndarray, j: np.ndarray, target: float) -> float | None:
    """Potential where the signed current first reaches ``target`` as the driving force grows
    (rising potential for anodic current, falling for cathodic), linear between the two
    bracketing points, whichever way the data was swept; None if it never does."""
    sgn = 1.0 if target > 0 else -1.0
    order = np.argsort(e, kind="stable")
    if sgn < 0:
        order = order[::-1]
    e, jj = e[order], sgn * j[order]
    hit = np.flatnonzero(jj >= abs(target))
    if not hit.size:
        return None
    k = int(hit[0])
    if k == 0:
        return float(e[0]) if jj[0] == abs(target) else None
    j0, j1 = jj[k - 1], jj[k]
    t = (abs(target) - j0) / (j1 - j0) if j1 != j0 else 0.0
    return float(e[k - 1] + t * (e[k] - e[k - 1]))


def _place_first(place: _Placer, ax: Axes, m: MatterCtx, x: float, y: float, texts: Sequence[str], colour: str,
                 weight: str, prefs: Sequence[str], gap_mm: float, shrink_pt: float) -> bool:  # fmt: skip
    """Draw the first of ``texts`` (longest first) that fits clear beside (x, y); then, failing
    that, the first that fits clear farther out with a leader. False when none fits."""
    for leaders in (False, True):
        for text in texts:
            lab = _Label(x, y, text, colour, weight, prefs, gap_mm, optional=True, leaders=leaders)
            spot = place.place(lab, tiers=_FAR_TIERS)
            if spot is not None:
                _draw_spot(ax, m, spot, m.annot_pt, shrink_pt=shrink_pt)
                return True
    return False


def _scan_text(scan_rate: Any) -> str | None:
    if scan_rate is None:
        return None
    if isinstance(scan_rate, (int, float)) and not isinstance(scan_rate, bool):
        return f"{as_float(scan_rate, 'scan_rate', positive=True):g} mV s^-1"
    return _text_arg(scan_rate, "scan_rate")


# --------------------------------------------------------------------------- #
# Synthetic kinetics (examples)
# --------------------------------------------------------------------------- #

# SYNTHETIC OER catalysts: Butler–Volmer kinetics j = j0 (10^(η/b) − 10^(−η/b)) with Tafel
# slope b (mV/dec) and exchange current density j0 (mA cm⁻²). η at 10 mA cm⁻² is then
# b·log10(10/j0) (the back reaction is negligible there): 268.0 and 300.0 mV.
_SYN_CATALYSTS = (("NiFe-LDH", 40.0, 2.0e-6), ("IrO2", 60.0, 1.0e-4))
_SYN_CAP = 0.05  # mA cm⁻², capacitive background of the swept LSV
_SYN_AREA = 0.196  # cm², 5 mm disc
_SYN_RS = 8.0  # Ω, uncompensated solution resistance of the Tafel example


def _syn_j(b: float, j0: float, e: np.ndarray) -> np.ndarray:
    eta = (e - 1.23) * 1000.0
    return j0 * (10.0 ** (eta / b) - 10.0 ** (-eta / b))


def _example_lsv() -> dict[str, Any]:
    """SYNTHETIC OER polarisation curves at 5 mV s⁻¹ (iR-corrected), swept to 150 mA cm⁻²:
    NiFe-LDH b = 40 mV/dec, j0 = 2×10⁻⁶ mA cm⁻² (η10 = 268 mV); IrO2 b = 60 mV/dec,
    j0 = 1×10⁻⁴ mA cm⁻² (η10 = 300 mV); 0.05 mA cm⁻² capacitive background."""
    e = np.round(np.linspace(1.20, 1.62, 211), 4)
    curves = {}
    for name, b, j0 in _SYN_CATALYSTS:
        j = _syn_j(b, j0, e) + _SYN_CAP
        keep = j <= 150.0
        curves[name] = (e[keep].tolist(), np.round(j[keep], 5).tolist())
    return {
        "curves": curves,
        "reference_electrode": "RHE",
        "reaction": "OER",
        "scan_rate": "5 mV s^-1",
        "electrolyte": "1 M KOH",
        "ir_corrected": True,
        "title": "NiFe-LDH reaches 10 mA cm^-2 at 32 mV less overpotential than IrO2",
    }


def _example_tafel() -> dict[str, Any]:
    """SYNTHETIC steady-state OER data (the lsv example's kinetics, slopes 40 and 60 mV/dec) on
    a 0.196 cm² disc, recorded without iR compensation through 8 Ω; the kind applies the
    correction. The caller's typed 41 mV/dec for NiFe-LDH is checked against the fit."""
    out = {}
    for name, b, j0 in _SYN_CATALYSTS:
        e_true = np.linspace(1.33, 1.62, 117)
        j = _syn_j(b, j0, e_true)
        keep = j <= 60.0
        e_meas = e_true[keep] + j[keep] * _SYN_AREA / 1000.0 * _SYN_RS
        out[name] = (np.round(e_meas, 6).tolist(), np.round(j[keep], 7).tolist())
    return {
        "curves": out,
        "reference_electrode": "RHE",
        "reaction": "OER",
        "fit_range": (1.0, 10.0),
        "area_cm2": _SYN_AREA,
        "r_solution_ohm": _SYN_RS,
        "slopes": {"NiFe-LDH": 41.0},
        "title": "NiFe-LDH has the lower Tafel slope",
    }


# --------------------------------------------------------------------------- #
# lsv
# --------------------------------------------------------------------------- #


@matter_kind("lsv", positional=("curves",), example=_example_lsv)
def lsv(
    curves: Mapping[str, tuple[Sequence[float], Sequence[float]]],
    *,
    reference_electrode: str | None = None,
    reaction: str | None = None,
    equilibrium_potential: float | None = None,
    benchmark: float = 10.0,
    scan_rate: str | float | None = None,
    electrolyte: str | None = None,
    current_unit: str = "mA cm^-2",
    area_cm2: float | None = None,
    ir_corrected: bool = False,
    r_solution_ohm: float | None = None,
    ir_fraction: float = 1.0,
    highlight: str | None = None,
    title: str | None = None,
    height_mm: float = 64.0,
) -> Any:
    """Polarisation curves (linear sweep voltammetry): current density against potential.

    ``curves`` maps a catalyst to ``(potential V, current)``; current in ``current_unit``
    (mA cm⁻², or mA with ``area_cm2`` to make it a density). ``reference_electrode`` is
    required. ``reaction`` ("HER", "OER", "ORR") presets the equilibrium potential on the RHE
    scale; ``equilibrium_potential`` gives it on any scale. ``ir_corrected`` states whether the
    data is already corrected; ``r_solution_ohm`` (with ``ir_fraction``) applies E − f·I·R_s
    here. Computed per catalyst: the potential at which |j| first reaches ``benchmark`` (with
    the reaction's sign: anodic for OER, cathodic for HER and ORR, else the data's), the
    overpotential |E − E_eq| there in mV, and each catalyst's overpotential above the best.
    """
    loops = _curves(curves)
    s = _setup(reference_electrode, reaction, equilibrium_potential, current_unit, area_cm2, ir_corrected,
               r_solution_ohm, ir_fraction)  # fmt: skip
    bench = as_float(benchmark, "benchmark", positive=True)
    scan = _scan_text(scan_rate)
    if electrolyte is not None:
        _text_arg(electrolyte, "electrolyte")
    if title is not None:
        _text_arg(title, "title")
    if highlight is not None and highlight not in loops:
        fail(f"highlight={highlight!r} is not one of the curves.", f"Use one of: {', '.join(loops)}.")
    height = as_float(height_mm, "height_mm", positive=True)
    data_curves = {n: _convert(s, e, j) for n, (e, j) in loops.items()}
    if s["reaction"] is not None:
        sign = _REACTIONS[s["reaction"]][1]
    else:
        allj = np.concatenate([j for _, j in data_curves.values()])
        sign = 1.0 if abs(float(np.max(allj))) >= abs(float(np.min(allj))) else -1.0
    target = sign * bench
    ref = s["scale"]["ref"]
    unit_plain = chem(s["unit"], "plain")
    bench_txt = f"{bench:g} {unit_plain}"
    pot_unit = f"V {ref}"

    fact_list: list[Fact] = []
    at: dict[str, float | None] = {}
    eta: dict[str, float] = {}
    for name, (e, j) in data_curves.items():
        p = _crossing(e, j, target)
        at[name] = p
        if p is None:
            fact_list.append(Fact("potential_at_benchmark", "not reached", item=name,
                                  text=f"{name} does not reach {'−' if sign < 0 else ''}{bench_txt}"))  # fmt: skip
            continue
        fact_list.append(Fact("potential_at_benchmark", round(p, 4), pot_unit, item=name,
                              method=f"first crossing of j = {sign * bench:g} {unit_plain}, linear between points"))  # fmt: skip
        if s["e_eq"] is not None:
            eta[name] = 1000.0 * abs(p - s["e_eq"])
            fact_list.append(Fact("overpotential", round(eta[name], 1), "mV", item=name,
                                  method=f"|E − Eeq| at {bench_txt}, Eeq = {s['e_eq']:g} {pot_unit}"))  # fmt: skip
    diffs: dict[str, float] = {}
    if len(eta) >= 2:
        best = min(eta, key=lambda n: eta[n])
        for name, v in eta.items():
            if name != best:
                diffs[name] = v - eta[best]
                fact_list.append(Fact("overpotential_difference", round(diffs[name], 1), "mV", item=f"{name} vs. {best}",
                                      method=f"at {bench_txt}",
                                      text=f"{best} needs {diffs[name]:.0f} mV less overpotential than {name} at {bench_txt}"))  # fmt: skip
    elif len(at) >= 2 and s["e_eq"] is None:
        reached = {n: p for n, p in at.items() if p is not None}
        if len(reached) >= 2:
            best = (min if sign > 0 else max)(reached, key=lambda n: reached[n])
            for name, p in reached.items():
                if name != best:
                    diffs[name] = 1000.0 * abs(p - reached[best])
                    fact_list.append(Fact("overpotential_difference", round(diffs[name], 1), "mV", item=f"{name} vs. {best}",
                                          method=f"difference in potential at {bench_txt}"))  # fmt: skip
    names = list(loops)
    focus = highlight if highlight is not None else (min(eta, key=lambda n: eta[n]) if eta else names[0])

    def _draw(ax: Axes, m: MatterCtx) -> None:
        clean_axes(ax, m, grid_x=False, grid_y=True)
        narrow = m.width_em < _NARROW_EM
        all_e = np.concatenate([e for e, _ in data_curves.values()])
        all_j = np.concatenate([j for _, j in data_curves.values()])
        e_span = float(all_e.max() - all_e.min())
        j_lo, j_hi = min(float(all_j.min()), 0.0, target), max(float(all_j.max()), 0.0, target)
        j_span = max(j_hi - j_lo, 1e-12)
        ax.set_xlim(float(all_e.min()) - 0.03 * e_span, float(all_e.max()) + 0.03 * e_span)
        ax.set_ylim(j_lo - 0.05 * j_span, j_hi + 0.05 * j_span)
        ax.xaxis.set_major_locator(MaxNLocator(4 if narrow else 6))
        ax.set_xlabel(m.chem(f"E ({pot_unit})"), fontsize=m.label_pt)
        ax.set_ylabel(m.chem(f"j ({s['unit']})" if s["density"] else f"I ({s['unit']})"), fontsize=m.label_pt)
        m.refit(ax)
        # The curves climb away from the benchmark line toward larger |j|: rightward for anodic
        # current, leftward for cathodic. The outermost curve on that side is labelled beyond
        # where it climbs past the label's height; widen x when that leaves too little room.
        reached = sorted((n for n in names if at[n] is not None and n in eta), key=lambda n: at[n])  # type: ignore[arg-type,return-value]
        travel: dict[str, Any] = {}
        if len(reached) > 1:
            last = reached[-1] if sign > 0 else reached[0]
            text = f"{last} {eta[last]:.0f} mV" if narrow else f"{last}\n{eta[last]:.0f} mV"
            n_lines = len(text.split("\n"))
            need = max(m.text_mm(m.chem(t), m.annot_pt, "bold") for t in text.split("\n")) + 2.5
            for _ in range(2):
                w_mm, h_mm = m.axes_mm(ax)
                x0, x1 = ax.get_xlim()
                y0, y1 = ax.get_ylim()
                h_data = (n_lines * m.annot_pt * PT_TO_MM * 1.3 + 1.5) / h_mm * (y1 - y0)
                past = _crossing(*data_curves[last], target + sign * h_data)
                p_l = float(at[last])  # type: ignore[arg-type]
                x_from = (max if sign > 0 else min)(p_l, past if past is not None else p_l)
                have = ((x1 - x_from) if sign > 0 else (x_from - x0)) / (x1 - x0) * w_mm
                if not have < need < 0.4 * w_mm:
                    break
                if sign > 0:
                    ax.set_xlim(x0, x_from + need / (w_mm - need) * (x_from - x0))
                else:
                    ax.set_xlim(x_from - need / (w_mm - need) * (x1 - x_from), x1)
                m.refit(ax)
            w_mm, _ = m.axes_mm(ax)
            x0, x1 = ax.get_xlim()
            travel = {"name": last, "dx_mm": (x_from - float(at[last])) / (x1 - x0) * w_mm + sign * 1.0}  # type: ignore[arg-type]
        place = _Placer(ax, m, m.annot_pt)
        x0, x1 = ax.get_xlim()
        ax.axhline(0.0, color=m.theme.axis, lw=m.lw(0.6), zorder=1)
        ax.axhline(target, color=m.theme.muted, lw=m.lw(0.8), ls="--", zorder=2)
        place.add_line([x0, x1], [target, target], 0.3)
        place.add_line([x0, x1], [0.0, 0.0], 0.3)
        if s["e_eq"] is not None and x0 < s["e_eq"] < x1:
            ax.axvline(s["e_eq"], color=m.theme.muted, lw=m.lw(0.7), ls=":", zorder=1)
            place.add_line([s["e_eq"]] * 2, list(ax.get_ylim()), 0.3)
        cols = {n: _series_colour(m, i) for i, n in enumerate(names)}
        for name, (e, j) in data_curves.items():
            bold = name == focus
            ax.plot(e, j, color=cols[name], lw=m.lw(1.6 if bold else 1.2), zorder=5 if bold else 4)
            place.add_line(e, j, m.lw(1.6) * PT_TO_MM + 0.3)
        r_mk = m.ms(5.0) * PT_TO_MM / 2
        for name, p in at.items():
            if p is not None:
                ax.plot([p], [target], "o", ms=m.ms(5.0), color=cols[name], mec=m.theme.background, mew=m.lw(0.6), zorder=6)
                place.add_points([p], [target], r_mk)
        # Outermost curves label outward (the leftmost to its left, the rightmost to its right),
        # where the polarisation curves leave free space; the others take any clear side.
        ranked = sorted((n for n in names if at[n] is not None), key=lambda n: at[n])  # type: ignore[arg-type,return-value]
        up = sign > 0
        left = ("left", "left_up" if up else "left_down", "above_left" if up else "below_left", "left_down" if up else "left_up")
        right = ("right", "right_up" if up else "right_down", "above_right" if up else "below_right", "right_down" if up else "right_up")
        for name in sorted(names, key=lambda n: n != focus):
            p = at[name]
            side = left if ranked and name == ranked[0] else right if ranked and name == ranked[-1] else ()
            prefs = tuple(dict.fromkeys((*side, *_WIDE_DIRS)))
            if p is not None and name in eta:
                texts = [f"{name}\n{eta[name]:.0f} mV", f"{name} {eta[name]:.0f} mV", f"{eta[name]:.0f} mV"]
            else:
                texts = [name]
            x_a = p if p is not None else float(data_curves[name][0][-1])
            y_a = target if p is not None else float(data_curves[name][1][-1])
            colour, weight = m.ctx.text_color(cols[name]), "bold" if name == focus else "normal"
            if travel.get("name") == name:
                # Beside the benchmark line, just past where the curve climbs through the label.
                text = texts[1] if narrow else texts[0]
                lab = _Label(x_a, y_a, m.chem(text), colour, weight, prefs, 1e3)
                spot = place.try_offset(lab, travel["dx_mm"], sign * 0.8)
                if spot is not None:
                    _draw_spot(ax, m, spot, m.annot_pt)
                    continue
            _place_first(place, ax, m, x_a, y_a, [m.chem(t) for t in texts], colour, weight, prefs, r_mk + 0.8,
                         m.ms(5.0) / 2 + 1)  # fmt: skip

    cond = ", ".join(t for t in (chem(scan, "unicode") if scan else "scan rate not stated",
                                 chem(electrolyte, "unicode") if electrolyte else "") if t)  # fmt: skip
    parts = [cond, s["ir_text"], "anodic current positive",
             f"dashed: j = {'−' if sign < 0 else ''}{bench:g} {chem(s['unit'], 'unicode')}, dots: where each curve reaches it"]  # fmt: skip
    if s["e_eq"] is not None:
        parts.append(f"dotted: Eeq = {s['e_eq']:g} V" + (f" ({s['reaction']})" if s["reaction"] else ""))
    if len(names) > 1:
        parts.append("labels: overpotential at the benchmark" if eta else "labels: catalyst")
    issues: list[dict[str, Any]] = []
    if scan is None:
        issues.append({"rule": "matter_condition_unstated", "severity": "warning", "blocks_ship": False,
                       "message": "The scan rate of the polarisation curves is not stated.",
                       "fix_hint": "Pass scan_rate= (e.g. '5 mV s^-1'); it changes the capacitive current and the apparent overpotential."})  # fmt: skip
    data = {
        "curves": data_curves,
        "raw_curves": loops,
        "reference_electrode": ref,
        "reaction": s["reaction"],
        "equilibrium_potential": s["e_eq"],
        "benchmark": target,
        "current_unit": s["unit"],
        "potential_at_benchmark": at,
        "overpotential_mv": eta,
        "overpotential_difference_mv": diffs,
        "ir_corrected": s["ir_corrected"],
        "r_solution_ohm": s["rs"],
        "ir_fraction": s["ir_fraction"],
        "scan_rate": scan,
        "electrolyte": electrolyte,
        "highlight": focus,
    }
    return matter_panel(
        "lsv",
        _draw,
        title=title or (f"{s['reaction']} polarisation curves" if s["reaction"] else "Polarisation curves"),
        label="Current density" if s["density"] else "Current",
        unit=s["unit"],
        height_mm=height,
        describe=f"Polarisation curves of {', '.join(names)} ({chem(ref, 'plain')}, {s['ir_text']})",
        facts=fact_list,
        measure_note="; ".join(p for p in parts if p),
        data=data,
        issues=issues,
    )


# --------------------------------------------------------------------------- #
# tafel
# --------------------------------------------------------------------------- #


def _linfit(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    n = len(x)
    slope, icpt = np.polyfit(x, y, 1)
    resid = y - (slope * x + icpt)
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    sxx = float(np.sum((x - x.mean()) ** 2))
    se = math.sqrt(ss_res / (n - 2) / sxx) if n > 2 and sxx > 0 else float("nan")
    return {"slope": float(slope), "intercept": float(icpt), "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0, "se": se, "n": n}


def _auto_window(lj: np.ndarray, eta: np.ndarray, decades: float) -> tuple[int, int]:
    """Indices [a, b) of the window spanning at least ``decades`` of log|j| whose linear fit
    has the highest R² (all points when the data spans less)."""
    n = len(lj)
    if float(lj[-1] - lj[0]) <= decades:
        return 0, n
    best = (-np.inf, 0, n)
    b = 0
    for a in range(n):
        b = max(b, a + 3)
        while b <= n and lj[b - 1] - lj[a] < decades:
            b += 1
        if b > n:
            break
        r2 = _linfit(lj[a:b], eta[a:b])["r2"]
        if r2 > best[0]:
            best = (r2, a, b)
    return best[1], best[2]


@matter_kind("tafel", positional=("curves",), example=_example_tafel)
def tafel(
    curves: Mapping[str, tuple[Sequence[float], Sequence[float]]],
    *,
    reference_electrode: str | None = None,
    reaction: str | None = None,
    equilibrium_potential: float | None = None,
    potential_kind: str = "potential",
    fit_range: tuple[float, float] | None = None,
    fit_decades: float = 1.0,
    slopes: Mapping[str, float] | None = None,
    current_unit: str = "mA cm^-2",
    area_cm2: float | None = None,
    ir_corrected: bool = False,
    r_solution_ohm: float | None = None,
    ir_fraction: float = 1.0,
    highlight: str | None = None,
    title: str | None = None,
    height_mm: float = 64.0,
) -> Any:
    """Tafel plot: overpotential |η| against log₁₀|j|, with the fitted linear region drawn.

    ``curves`` maps a catalyst to ``(potential V, current)`` (``potential_kind="overpotential"``:
    the first array is already η in V, and no reference electrode is needed). Otherwise
    ``reference_electrode`` and the equilibrium potential (``reaction`` preset on RHE or
    ``equilibrium_potential``) are required. Only points on the reaction's side (|η| > 0, j of
    the reaction's sign) are used. The Tafel slope b (mV dec⁻¹) is a least-squares fit of |η| on
    log₁₀|j| over ``fit_range`` (|j| low, high, in the current unit) or, by default, the
    ``fit_decades``-wide window with the highest R²; R², the slope's standard error, and the
    exchange current density j₀ = 10^(−a/b) (the fit extrapolated to η = 0) follow. Slopes typed
    in ``slopes`` are kept as supplied facts and flagged beyond ±10% (or 5 mV dec⁻¹, or two
    standard errors).
    """
    loops = _curves(curves)
    kind = one_of(potential_kind, "potential_kind", ("potential", "overpotential"))
    if kind == "potential":
        s = _setup(reference_electrode, reaction, equilibrium_potential, current_unit, area_cm2, ir_corrected,
                   r_solution_ohm, ir_fraction)  # fmt: skip
        if s["e_eq"] is None:
            fail("a Tafel plot needs the overpotential, and no equilibrium potential is given.",
                 "Pass reaction='HER', 'OER' or 'ORR' (potentials on RHE), equilibrium_potential= on your scale, "
                 "or potential_kind='overpotential' with η arrays.")  # fmt: skip
    else:
        s = _setup("RHE" if reference_electrode is None else reference_electrode, reaction, 0.0, current_unit, area_cm2,
                   ir_corrected, r_solution_ohm, ir_fraction)  # fmt: skip
        if reference_electrode is None:
            s["scale"] = {"ref": None, "unit": "V", "name": "Overpotential", "plain": "overpotential"}
    j_rng = as_range(fit_range, "fit_range") if fit_range is not None else None
    if j_rng is not None and j_rng[0] <= 0:
        fail("fit_range bounds are |j| values and must be positive.", "Pass fit_range=(|j|_low, |j|_high), e.g. (0.5, 5).")
    decades = as_float(fit_decades, "fit_decades", positive=True, maximum=6.0)
    if slopes is not None and not isinstance(slopes, Mapping):
        fail("slopes must map catalyst names to Tafel slopes in mV/dec.", "Pass slopes={'catalyst': 42.0}.")
    for k in slopes or {}:
        if k not in loops:
            fail(f"slopes names {k!r}, which is not one of the curves.", f"Use one of: {', '.join(loops)}.")
    if title is not None:
        _text_arg(title, "title")
    if highlight is not None and highlight not in loops:
        fail(f"highlight={highlight!r} is not one of the curves.", f"Use one of: {', '.join(loops)}.")
    height = as_float(height_mm, "height_mm", positive=True)
    rxn_sign = _REACTIONS[s["reaction"]][1] if s["reaction"] else None
    unit_plain = chem(s["unit"], "plain")

    fact_list: list[Fact] = []
    issues: list[dict[str, Any]] = []
    fits: dict[str, dict[str, Any]] = {}
    for name, (e_raw, j_raw) in loops.items():
        e, j = _convert(s, e_raw, j_raw)
        eta = e - s["e_eq"] if kind == "potential" else e
        sign = rxn_sign if rxn_sign is not None else (1.0 if float(np.median(eta)) >= 0 else -1.0)
        ok = (np.sign(eta) == sign) & (np.sign(j) == sign) & (np.abs(j) > 0)
        if ok.sum() < 3:
            fail(f"curves[{name!r}] has fewer than three points on the {'anodic' if sign > 0 else 'cathodic'} side.",
                 "Pass data beyond the equilibrium potential, with current of the reaction's sign.")  # fmt: skip
        lj = np.log10(np.abs(j[ok]))
        et = 1000.0 * np.abs(eta[ok])
        o = np.argsort(lj, kind="stable")
        lj, et = lj[o], et[o]
        if j_rng is not None:
            sel = (lj >= math.log10(j_rng[0])) & (lj <= math.log10(j_rng[1]))
            if sel.sum() < 3:
                fail(f"fit_range=({j_rng[0]:g}, {j_rng[1]:g}) holds fewer than three points of {name!r}.",
                     f"Widen fit_range=; {name!r} spans |j| = {10 ** lj[0]:.3g} to {10 ** lj[-1]:.3g} {unit_plain}.")  # fmt: skip
            a, b = int(np.flatnonzero(sel)[0]), int(np.flatnonzero(sel)[-1]) + 1
            how = "fit range given"
        else:
            a, b = _auto_window(lj, et, decades)
            how = f"auto-selected: the {decades:g}-decade window with the highest R²" if b - a < len(lj) else "all points"
        fit = _linfit(lj[a:b], et[a:b])
        if fit["slope"] <= 0:
            fail(f"{name!r}: |η| falls as |j| rises over the fit range, so there is no Tafel slope.",
                 "Check the sign of the current and the equilibrium potential, or pass fit_range=.")  # fmt: skip
        j0 = 10.0 ** (-fit["intercept"] / fit["slope"])
        lo_j, hi_j = 10.0 ** lj[a], 10.0 ** lj[b - 1]
        se_txt = f", SE {fit['se']:.1f} mV dec⁻¹" if math.isfinite(fit["se"]) else ""
        slope_fact = Fact("tafel_slope", round(fit["slope"], 1), "mV dec^-1", item=name,
                          method=f"least squares of |η| on log10|j| over |j| = {lo_j:.3g} to {hi_j:.3g} {unit_plain} ({how}), "
                          f"{fit['n']} points, R² = {fit['r2']:.4f}{se_txt}")  # fmt: skip
        fact_list.append(slope_fact)
        fact_list.append(Fact("exchange_current_density", float(f"{j0:.3g}"), s["unit"], item=name,
                              method="Tafel fit extrapolated to η = 0"))  # fmt: skip
        if slopes and name in slopes:
            typed = as_float(slopes[name], f"slopes[{name!r}]")
            tol = max(_SLOPE_ABS_TOL, 2 * fit["se"]) if math.isfinite(fit["se"]) else _SLOPE_ABS_TOL
            supplied, issue = check_supplied(slope_fact, typed, rel_tol=_SLOPE_REL_TOL, abs_tol=tol)
            fact_list.append(supplied)
            if issue is not None:
                issues.append(issue)
        fits[name] = {"log_j": lj, "eta_mv": et, "fit_slice": (a, b), "slope": fit["slope"], "intercept": fit["intercept"],
                      "r2": fit["r2"], "se": fit["se"], "n": fit["n"], "j0": j0, "fit_j_range": (lo_j, hi_j)}  # fmt: skip
    names = list(fits)
    focus = highlight if highlight is not None else min(names, key=lambda n: fits[n]["slope"])

    def _draw(ax: Axes, m: MatterCtx) -> None:
        clean_axes(ax, m, grid_x=False, grid_y=True)
        narrow = m.width_em < _NARROW_EM
        lj_all = np.concatenate([f["log_j"] for f in fits.values()])
        et_all = np.concatenate([f["eta_mv"] for f in fits.values()])
        x_span = float(lj_all.max() - lj_all.min()) or 1.0
        y_span = float(et_all.max() - et_all.min()) or 1.0
        ax.set_xlim(float(lj_all.min()) - 0.05 * x_span, float(lj_all.max()) + 0.05 * x_span)
        ax.set_ylim(float(et_all.min()) - 0.08 * y_span, float(et_all.max()) + 0.12 * y_span)
        ax.xaxis.set_major_locator(MaxNLocator(4 if narrow else 6))
        ax.set_xlabel(m.chem(f"log(|j| / {s['unit']})"), fontsize=m.label_pt)
        ax.set_ylabel(m.chem("|η| (mV)"), fontsize=m.label_pt)
        m.refit(ax)
        w_mm, _ = m.axes_mm(ax)
        place = _Placer(ax, m, m.annot_pt)
        cols = {n: _series_colour(m, i) for i, n in enumerate(names)}
        fit_lines = {}
        for i, name in enumerate(names):
            f = fits[name]
            a, b = f["fit_slice"]
            step = max(1, math.ceil(len(f["log_j"]) / max(w_mm / 1.1, 10)))
            mk = _MARKERS[i % len(_MARKERS)]
            ax.plot(f["log_j"][::step], f["eta_mv"][::step], mk, ms=m.ms(3.2), mfc="none", mec=cols[name],
                    mew=m.lw(0.7), ls="none", alpha=0.85, zorder=3)  # fmt: skip
            place.add_points(f["log_j"][::step], f["eta_mv"][::step], m.ms(3.2) * PT_TO_MM / 2 + 0.1)
            pad = 0.15 * (f["log_j"][b - 1] - f["log_j"][a])
            xf = np.array([f["log_j"][a] - pad, f["log_j"][b - 1] + pad])
            yf = f["intercept"] + f["slope"] * xf
            ax.plot(xf, yf, color=cols[name], lw=m.lw(1.8 if name == focus else 1.4), zorder=5)
            place.add_line(xf, yf, m.lw(1.8) * PT_TO_MM + 0.2)
            fit_lines[name] = (xf, yf)
        # The steepest fit is labelled above-left of its line, the shallowest below-right, so
        # each label sits on the side away from the other fits.
        by_slope = sorted(names, key=lambda n: fits[n]["slope"])
        steep = ("left_up", "above_left", "above", "left")
        shallow = ("right_down", "below_right", "below", "right")
        for name in sorted(names, key=lambda n: n != focus):
            xf, yf = fit_lines[name]
            side = steep if (len(names) > 1 and name == by_slope[-1]) else shallow if name == by_slope[0] else ()
            slope_txt = f"{fits[name]['slope']:.0f} mV dec^-1"
            texts = [slope_txt] if len(names) == 1 else [f"{name}\n{slope_txt}", f"{name} {slope_txt}", slope_txt]
            _place_first(place, ax, m, float(xf.mean()), float(yf.mean()), [m.chem(t) for t in texts],
                         m.ctx.text_color(cols[name]), "bold" if name == focus else "normal",
                         tuple(dict.fromkeys((*side, *_WIDE_DIRS))), 1.2, 2.0)  # fmt: skip

    marks = "; ".join(f"{_MARKER_NAMES[_MARKERS[i % len(_MARKERS)]]}: {n}" for i, n in enumerate(names)) if len(names) > 1 else ""
    ref_txt = f"η = E − Eeq, Eeq = {s['e_eq']:g} V {chem(s['scale']['ref'], 'unicode')}" if kind == "potential" else "η as supplied"
    parts = [p for p in (marks, "open symbols: data; lines: least-squares Tafel fits over the fitted range", ref_txt, s["ir_text"]) if p]
    data = {
        "fits": fits,
        "reference_electrode": s["scale"]["ref"],
        "reaction": s["reaction"],
        "equilibrium_potential": s["e_eq"] if kind == "potential" else None,
        "potential_kind": kind,
        "current_unit": s["unit"],
        "fit_range": j_rng,
        "fit_decades": decades,
        "ir_corrected": s["ir_corrected"],
        "r_solution_ohm": s["rs"],
        "ir_fraction": s["ir_fraction"],
        "highlight": focus,
    }
    return matter_panel(
        "tafel",
        _draw,
        title=title or (f"{s['reaction']} Tafel plot" if s["reaction"] else "Tafel plot"),
        label="Overpotential |η|",
        unit="mV",
        height_mm=height,
        describe=f"Tafel plot of {', '.join(names)}: |η| against log10|j| with least-squares fits ({s['ir_text']})",
        facts=fact_list,
        measure_note="; ".join(parts),
        data=data,
        issues=issues,
    )
