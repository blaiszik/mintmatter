"""Multi-modal materials panels: ``matter.arrhenius``, ``matter.ashby``,
``matter.operando_contour`` and ``matter.chem_space``.

- ``arrhenius``: log conductivity against 1000/T (top axis in °C) with an Arrhenius fit
  per series; the activation energy, its uncertainty and σ at a stated temperature are
  computed from the points.
- ``ashby``: log–log property chart with family envelopes, merit-index guidelines and
  highlighted materials; extremes, best merit index and (with ``objectives``) the
  non-dominated set are computed.
- ``operando_contour``: time-resolved diffraction heat map (with an intensity colour bar)
  beside the voltage profile; the tracked reflection's movement is computed.
- ``chem_space``: screening landscape with its Pareto front and a target window; counts,
  front members and in-window candidates are computed, and values piled on a limit are
  shown as censored rather than hidden.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from matplotlib import patheffects
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import Ellipse, Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, MaxNLocator, NullFormatter
from matplotlib.transforms import Bbox
from mintfig._explain.core import PT_TO_MM, _fit_axes

from ._core import (
    QUANTITY_LABELS,
    Fact,
    MatterCtx,
    as_1d,
    as_2d,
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
    ALL_DIRS,
    NARROW_EM,
    Label,
    LabelPlacer,
    clean_axes,
    draw_label,
    split_unit,
    text_arg,
)
from ._text import chem

# Shared helpers (mintmatter._style) under the names this module was written with.
_ALL_DIRS = ALL_DIRS
_Label = Label
_NARROW_EM = NARROW_EM
_Placer = LabelPlacer
_draw_spot = draw_label
_split_unit = split_unit
_text_arg = text_arg

__all__ = ["arrhenius", "ashby", "chem_space", "operando_contour"]

QUANTITY_LABELS.update(
    {
        "conductivity": "Conductivity",
        "above_target": "Above the target",
        "extreme": "Extreme",
        "best_merit": "Best merit index",
        "non_dominated": "Non-dominated set",
        "peak_range": "Tracked reflection range",
        "peak_shift": "Largest shift of the tracked reflection",
        "voltage_range": "Voltage range",
        "candidates": "Candidates",
        "pareto_front": "Pareto front",
        "in_target": "Candidates in the target window",
        "censored": "Values at a limit",
    }
)

_K_B = 8.617333262e-5  # eV/K
_EA_REL_TOL = 0.05
_EA_ABS_TOL = 0.02  # eV
_BANNED_CMAPS = frozenset({"jet", "rainbow", "hsv", "gist_rainbow", "nipy_spectral", "turbo", "gist_ncar"})
_UNIFORM_CMAPS = ("cividis", "viridis", "inferno", "magma", "plasma", "gray", "Greys", "Greys_r", "binary")


def _fmt(v: float, sig: int = 3) -> str:
    return f"{v:.{sig}g}".replace("-", "\N{MINUS SIGN}")


def _series_colour(m: MatterCtx, i: int) -> str:
    cols = m.theme.series_colors or m.theme.accent_colors
    return cols[i % len(cols)]


# --------------------------------------------------------------------------- #
# 1. Arrhenius conductivity
# --------------------------------------------------------------------------- #


def _arrhenius_fit(t_c: np.ndarray, sig: np.ndarray, form: str) -> dict[str, float | None]:
    t_k = t_c + 273.15
    xs = 1.0 / (_K_B * t_k)
    ys = np.log(sig * t_k) if form == "sigma_t" else np.log(sig)
    slope, icpt = np.polyfit(xs, ys, 1)
    n = len(xs)
    se = None
    if n > 2:
        resid = ys - (slope * xs + icpt)
        sxx = float(np.sum((xs - xs.mean()) ** 2))
        se = math.sqrt(float(np.sum(resid**2)) / (n - 2) / sxx) if sxx > 0 else None
    return {"ea": float(-slope), "ln_a": float(icpt), "se": se}


def _arrhenius_sigma(fit: dict[str, Any], t_c: float | np.ndarray, form: str) -> Any:
    t_k = np.asarray(t_c, dtype=float) + 273.15
    val = np.exp(fit["ln_a"] - fit["ea"] / (_K_B * t_k))
    return val / t_k if form == "sigma_t" else val


def _example_arrhenius() -> dict[str, Any]:
    """Synthetic σ(T) for three solid electrolytes from Arrhenius laws with 2% scatter."""
    temps = [100.0, 75.0, 50.0, 25.0, 0.0, -15.0]
    rng = np.random.default_rng(3)
    out = {}
    for name, s25, ea in (("LGPS", 12.2, 0.24), ("Li6PS5Cl", 3.4, 0.31), ("LLZO", 0.55, 0.36)):
        t_k = np.asarray(temps) + 273.15
        sig = s25 * np.exp(-(ea / _K_B) * (1.0 / t_k - 1.0 / 298.15)) * (1 + 0.02 * rng.standard_normal(len(temps)))
        out[name] = (temps, np.round(sig, 4).tolist(), ea)
    return {
        "series": out,
        "highlight": "LGPS",
        "target_sigma": (10.0, "liquid electrolyte, 10 mS cm^-1"),
        "title": "LGPS passes liquid-electrolyte conductivity at room temperature",
    }


@matter_kind("arrhenius", positional=("series",), example=_example_arrhenius)
def arrhenius(
    series: Mapping[str, tuple[Sequence[float], Sequence[float], float]],
    *,
    highlight: str | None = None,
    target_sigma: tuple[float, str] | None = (10.0, "Liquid electrolyte (10 mS cm⁻¹)"),
    ylabel: str = "Ionic conductivity σ (mS cm⁻¹)",
    title: str | None = None,
    height_mm: float = 64.0,
    report_temperature_c: float = 25.0,
    fit_form: str = "sigma",
) -> Any:
    """Arrhenius plot: σ (log) against 1000/T, top axis in °C.

    ``series`` maps a name to ``(temperatures_°C, sigma)`` or ``(temperatures_°C, sigma,
    E_a)``. The activation energy and its standard error come from a least-squares fit of
    ln σ (``fit_form="sigma"``) or ln σT (``"sigma_t"``) against 1/k_BT; σ at
    ``report_temperature_c`` comes from the fit. A typed E_a is kept as a supplied fact and
    flagged when it differs from the fit by more than 5% or 0.02 eV (or two standard errors).
    """
    if not isinstance(series, Mapping) or not series:
        fail("series must map names to (temperatures_C, sigma[, E_a]).",
             "Pass series={'LGPS': ([100, 50, 25], [40.1, 18.0, 12.2])}.")  # fmt: skip
    form = one_of(fit_form, "fit_form", ("sigma", "sigma_t"))
    t_rep = as_float(report_temperature_c, "report_temperature_c", minimum=-273.0)
    ylabel = _text_arg(ylabel, "ylabel")
    if title is not None:
        _text_arg(title, "title")
    height = as_float(height_mm, "height_mm", positive=True)
    if highlight is not None and highlight not in series:
        fail(f"highlight={highlight!r} is not a series name.", f"Use one of: {', '.join(map(str, series))}.")
    target = None
    if target_sigma is not None:
        if isinstance(target_sigma, (str, bytes)) or not isinstance(target_sigma, Sequence) or len(target_sigma) != 2:
            fail("target_sigma must be (value, label).", "Pass target_sigma=(10.0, 'liquid electrolyte'), or None.")
        target = (as_float(target_sigma[0], "target_sigma value", positive=True), _text_arg(target_sigma[1], "target_sigma label"))
    y_name, y_unit = _split_unit(ylabel)
    unit_plain = chem(y_unit, "plain")

    parsed: dict[str, dict[str, Any]] = {}
    fact_list: list[Fact] = []
    issues: list[dict[str, Any]] = []
    for name, item in series.items():
        if not isinstance(name, str) or not name.strip():
            fail(f"series key {name!r} is not a name.", "Use text keys, one per material.")
        if isinstance(item, (str, bytes)) or not isinstance(item, Sequence) or len(item) not in (2, 3):
            fail(f"series[{name!r}] must be (temperatures_C, sigma) or (temperatures_C, sigma, E_a).",
                 f"Pass series[{name!r}] = ([100, 50, 25], [40.1, 18.0, 12.2]).")  # fmt: skip
        tc = as_1d(item[0], f"series[{name!r}] temperatures", min_len=2)
        sv = as_1d(item[1], f"series[{name!r}] sigma", min_len=2, positive=True)
        same_length(temperatures=tc, sigma=sv)
        if (tc <= -273.15).any():
            fail(f"series[{name!r}] has temperatures at or below absolute zero.", "Pass temperatures in °C.")
        if len(np.unique(tc)) < 2:
            fail(f"series[{name!r}] needs at least two different temperatures to fit.", "Measure at two or more temperatures.")
        fit = _arrhenius_fit(tc, sv, form)
        sig_rep = float(_arrhenius_sigma(fit, t_rep, form))
        extrap = not (tc.min() - 1e-9 <= t_rep <= tc.max() + 1e-9)
        se_txt = f" ± {fit['se']:.3f} eV (standard error)" if fit["se"] is not None else " (two points, no uncertainty)"
        ea_fact = Fact("activation_energy", round(fit["ea"], 3), "eV", item=name,
                       method=f"fit of ln {'σT' if form == 'sigma_t' else 'σ'} against 1/kBT, {len(tc)} points{se_txt}")  # fmt: skip
        fact_list.append(ea_fact)
        fact_list.append(Fact("conductivity", float(_fmt(sig_rep).replace("\N{MINUS SIGN}", "-")), unit_plain, item=name,
                              method=f"Arrhenius fit at {t_rep:g} °C" + (", extrapolated" if extrap else "")))  # fmt: skip
        if len(item) == 3 and item[2] is not None:
            typed = as_float(item[2], f"series[{name!r}] E_a")
            tol = max(_EA_ABS_TOL, 2 * fit["se"]) if fit["se"] is not None else _EA_ABS_TOL
            supplied, issue = check_supplied(ea_fact, typed, rel_tol=_EA_REL_TOL, abs_tol=tol)
            fact_list.append(supplied)
            if issue is not None:
                issues.append(issue)
        parsed[name] = {"t_c": tc, "sigma": sv, "fit": fit, "sigma_report": sig_rep, "extrapolated": extrap}
    if target is not None:
        above = [n for n, p in parsed.items() if p["sigma_report"] >= target[0]]
        fact_list.append(Fact("above_target", ", ".join(above) or "none",
                              text=f"Above {_fmt(target[0])} {unit_plain} at {t_rep:g} °C (fit): "
                              + (", ".join(above) if above else "none")))  # fmt: skip
    focus = highlight if highlight in parsed else None

    def _draw(ax: Axes, m: MatterCtx) -> None:
        clean_axes(ax, m, grid_x=False, grid_y=True)
        narrow = m.width_em < _NARROW_EM
        inv = {n: 1000.0 / (p["t_c"] + 273.15) for n, p in parsed.items()}
        x_lo = min(float(v.min()) for v in inv.values())
        x_hi = max(float(v.max()) for v in inv.values())
        span = x_hi - x_lo
        sig_all = np.concatenate([p["sigma"] for p in parsed.values()])
        y_lo, y_hi = float(sig_all.min()) / 2.5, float(sig_all.max()) * 2.5
        if target is not None:
            y_lo, y_hi = min(y_lo, target[0] / 2.5), max(y_hi, target[0] * 3.0)
        ax.set_yscale("log")
        ax.set_ylim(y_lo, y_hi)
        ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=8))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel(m.chem("1000/T (K^-1)"), fontsize=m.label_pt)
        ax.set_ylabel(m.chem(ylabel if not narrow else f"σ ({y_unit})" if y_unit else ylabel), fontsize=m.label_pt)
        ax.set_xlim(x_lo - 0.08 * span, x_hi + 0.08 * span)
        sec = ax.secondary_xaxis("top", functions=(lambda x: 1000.0 / np.maximum(x, 1e-3) - 273.15,
                                                   lambda t: 1000.0 / np.maximum(t + 273.15, 1e-3)))  # fmt: skip
        sec.tick_params(labelsize=m.tick_pt, colors=m.theme.ink, width=max(m.theme.axis_lw, m.min_lw))
        sec.spines["top"].set_color(m.theme.axis)
        sec.spines["top"].set_linewidth(max(m.theme.axis_lw, m.min_lw))
        sec.set_xticks([25.0])
        sec.set_xticklabels(["25 °C"])
        m.refit(ax)

        # Series labels sit right of each line's low-temperature end: widen the x range for them.
        texts = {n: m.chem(f"{n} {p['fit']['ea']:.2f} eV") for n, p in parsed.items()}
        w_mm, _h = m.axes_mm(ax)
        lab_mm = max(m.text_mm(t, m.annot_pt, "bold") for t in texts.values()) + 2.0
        frac = min(lab_mm / max(w_mm, 1e-6), 0.45)
        x_right = x_hi + 0.03 * span
        x_max = x_lo - 0.05 * span + (x_right - (x_lo - 0.05 * span)) / (1.0 - frac)
        ax.set_xlim(x_lo - 0.05 * span, x_max)
        # The widened range holds labels, not data: ticks stop where the data do.
        x_ticks = [t for t in MaxNLocator(4 if narrow else 6).tick_values(x_lo - 0.05 * span, x_right)
                   if x_lo - 0.05 * span - 1e-9 <= t <= x_right + 1e-9]  # fmt: skip
        ax.xaxis.set_major_locator(FixedLocator(x_ticks))
        lo_c = 1000.0 / x_right - 273.15
        hi_c = 1000.0 / (x_lo - 0.05 * span) - 273.15
        # Top-axis °C ticks: round values spaced so their labels never touch.
        step_min = m.text_mm("−100 °C", m.tick_pt) + 1.5
        cands = [t for t in range(-150, 1001, 25) if lo_c <= t <= hi_c]
        kept: list[float] = []
        for t in sorted(cands, key=lambda v: (v % 100 != 0, v % 50 != 0, abs(v - 25))):
            xt = 1000.0 / (t + 273.15)
            pos_mm = (xt - ax.get_xlim()[0]) / (ax.get_xlim()[1] - ax.get_xlim()[0]) * w_mm
            if all(abs(pos_mm - (1000.0 / (k + 273.15) - ax.get_xlim()[0]) / (ax.get_xlim()[1] - ax.get_xlim()[0]) * w_mm) >= step_min for k in kept):
                kept.append(t)
        kept.sort()
        sec.xaxis.set_major_locator(FixedLocator(kept))
        sec.set_xticklabels([f"{t:g} °C".replace("-", "\N{MINUS SIGN}") for t in kept])
        m.refit(ax)

        place = _Placer(ax, m, m.annot_pt)
        if target is not None:
            col_t = m.theme.muted
            ax.axhline(target[0], color=col_t, lw=m.lw(0.9), ls="--", zorder=2)
        order = sorted(parsed, key=lambda n: n != focus)
        for k, name in enumerate(parsed):
            p = parsed[name]
            col = m.accent(0) if name == focus else _series_colour(m, k + (1 if focus else 0))
            xv = inv[name]
            xf = np.linspace(float(xv.min()), float(xv.max()), 50)
            yf = _arrhenius_sigma(p["fit"], 1000.0 / xf - 273.15, form)
            bold = name == focus
            ax.plot(xf, yf, color=col, lw=m.lw(1.6 if bold else 1.1), zorder=5 if bold else 3)
            if bold:
                ax.plot(xv, p["sigma"], "o", ms=m.ms(5.0), color=col, mec=m.theme.background, mew=m.lw(0.6), zorder=6)
            else:
                ax.plot(xv, p["sigma"], "s", ms=m.ms(4.4), mfc=m.theme.background, mec=col, mew=m.lw(1.0), zorder=4)
            place.add_line(xf, yf, 0.4)
            place.add_points(xv, p["sigma"], m.ms(5.0) * PT_TO_MM / 2)
            p["colour"] = col
        if target is not None:
            place.add_line(list(ax.get_xlim()), [target[0], target[0]], 0.3)
        for name in order:
            p = parsed[name]
            i_end = int(np.argmax(inv[name]))
            lab = _Label(float(inv[name][i_end]), float(p["sigma"][i_end]), texts[name], m.ctx.text_color(p["colour"]),
                         "bold" if name == focus else "normal", ("right", "above_right", "below_right"), 1.2)  # fmt: skip
            spot = place.place(lab)
            if spot is not None:
                _draw_spot(ax, m, spot, m.annot_pt)
        if target is not None:
            x0 = ax.get_xlim()[0] + 0.02 * (ax.get_xlim()[1] - ax.get_xlim()[0])
            lab = _Label(x0, target[0], m.chem(target[1]), m.ctx.text_color(m.theme.muted), "normal",
                         ("above_right", "below_right"), 0.6, optional=True, leaders=False)  # fmt: skip
            spot = place.place(lab)
            if spot is not None:
                _draw_spot(ax, m, spot, m.annot_pt)

    fit_txt = "σT" if form == "sigma_t" else "σ"
    note = f"points: measured; lines: Arrhenius fits of {fit_txt}; labels: activation energy; top axis: T"
    if target is not None:
        note += f"; dashed: {chem(target[1], 'unicode')}"
    data = {
        "series": {n: {k: v for k, v in p.items() if k != "colour"} for n, p in parsed.items()},
        "fit_form": form,
        "report_temperature_c": t_rep,
        "target_sigma": target,
        "unit": y_unit,
        "highlight": focus,
    }
    return matter_panel(
        "arrhenius",
        _draw,
        title=title or "Arrhenius conductivity",
        label=y_name,
        unit=y_unit or None,
        height_mm=height,
        describe="Arrhenius plot of log conductivity against 1000/T (top axis in °C)",
        facts=fact_list,
        measure_note=note,
        data=data,
        issues=issues,
    )


# --------------------------------------------------------------------------- #
# 2. Ashby chart
# --------------------------------------------------------------------------- #


def _ellipse_extent(w: float, h: float, ang_deg: float) -> tuple[float, float]:
    a, b, t = w / 2.0, h / 2.0, math.radians(ang_deg)
    return math.hypot(a * math.cos(t), b * math.sin(t)), math.hypot(a * math.sin(t), b * math.cos(t))


def _non_dominated(xy: np.ndarray, sense: tuple[str, str]) -> list[int]:
    s = np.column_stack([xy[:, 0] * (1 if sense[0] == "max" else -1), xy[:, 1] * (1 if sense[1] == "max" else -1)])
    keep = []
    for i in range(len(s)):
        dominated = np.any((s[:, 0] >= s[i, 0]) & (s[:, 1] >= s[i, 1]) & ((s[:, 0] > s[i, 0]) | (s[:, 1] > s[i, 1])))
        if not dominated:
            keep.append(i)
    return keep


def _example_ashby() -> dict[str, Any]:
    """Approximate modulus–density envelopes after Ashby, Materials Selection in Mechanical
    Design (4th ed., Fig. 4.3), in log10 units; highlighted values illustrative."""
    return {
        "families": [
            ("Foams", -0.68, -0.65, 0.85, 1.25, 38.0, "#8B95A5"),
            ("Polymers", 0.05, 0.32, 0.46, 0.72, 14.0, "#D97706"),
            ("Composites", 0.26, 1.40, 0.56, 0.62, 12.0, "#0F766E"),
            ("Metals", 0.86, 1.92, 0.56, 0.72, 10.0, "#2C6E8A"),
            ("Ceramics", 0.54, 2.42, 0.46, 0.56, 8.0, "#B84A27"),
        ],
        "highlights": [("Carbon nanolattice", 0.24, 38.0, None), ("Ti-6Al-4V", 4.43, 114.0, None)],
        "merit_lines": [(1.0, 1.35, "E/ρ = const"), (2.0, 1.85, "E^{1/2}/ρ = const")],
        "objectives": ("min", "max"),
        "title": "Carbon nanolattices reach metal stiffness at foam density",
    }


@matter_kind("ashby", positional=("families",), example=_example_ashby)
def ashby(
    families: Sequence[tuple[str, float, float, float, float, float, str]],
    *,
    highlights: Sequence[tuple[str, float, float, str | None]] = (),
    merit_lines: Sequence[tuple[float, float, str]] = (),
    xlabel: str = "Density ρ (Mg m⁻³)",
    ylabel: str = "Young's modulus E (GPa)",
    xlim: tuple[float, float] = (0.04, 22.0),
    ylim: tuple[float, float] = (0.02, 1200.0),
    title: str | None = None,
    height_mm: float = 68.0,
    objectives: tuple[str, str] | None = None,
) -> Any:
    """Log–log Ashby materials-selection chart.

    ``families`` are envelopes ``(name, log10 x centre, log10 y centre, width, height (decades),
    angle°, colour)``; ``highlights`` are materials ``(label, x, y, colour or None[, dx, dy])``
    with an optional label offset in decades; ``merit_lines`` are guidelines ``(slope,
    log10 intercept, label[, log10 x of the label, ha])`` for the index y^(1/slope)/x.
    Extremes come from the envelopes and highlights; each guideline's best material from
    its index; ``objectives=("min", "max")`` (for x, y) adds the non-dominated set.
    """
    if isinstance(families, (str, bytes)) or not isinstance(families, Sequence) or not len(families):
        fail("families must be a list of (name, log10 x, log10 y, width, height, angle, colour).",
             "Pass families=[('Metals', 0.86, 1.92, 0.56, 0.72, 10.0, '#2C6E8A'), ...].")  # fmt: skip
    fams = []
    for i, f in enumerate(families):
        if isinstance(f, (str, bytes)) or not isinstance(f, Sequence) or len(f) != 7:
            fail(f"families[{i}] must have 7 items (name, log10 x, log10 y, width, height, angle, colour).",
                 "Pass ('Metals', 0.86, 1.92, 0.56, 0.72, 10.0, '#2C6E8A').")  # fmt: skip
        name = _text_arg(f[0], f"families[{i}] name")
        cx, cy = as_float(f[1], f"families[{i}] log10 x"), as_float(f[2], f"families[{i}] log10 y")
        w, h = as_float(f[3], f"families[{i}] width", positive=True), as_float(f[4], f"families[{i}] height", positive=True)
        ang = as_float(f[5], f"families[{i}] angle")
        fams.append((name, cx, cy, w, h, ang, _colour(f[6], f"families[{i}] colour")))
    his = []
    for i, hl in enumerate(highlights):
        if isinstance(hl, (str, bytes)) or not isinstance(hl, Sequence) or len(hl) not in (4, 6):
            fail(f"highlights[{i}] must be (label, x, y, colour or None[, dx, dy]).", "Pass ('Ti-6Al-4V', 4.43, 114.0, None).")
        lbl = _text_arg(hl[0], f"highlights[{i}] label")
        hx, hy = as_float(hl[1], f"highlights[{i}] x", positive=True), as_float(hl[2], f"highlights[{i}] y", positive=True)
        col = _colour(hl[3], f"highlights[{i}] colour") if hl[3] is not None else None
        off = (as_float(hl[4], f"highlights[{i}] dx"), as_float(hl[5], f"highlights[{i}] dy")) if len(hl) == 6 else None
        his.append((lbl, hx, hy, col, off))
    merits = []
    for i, ml in enumerate(merit_lines):
        if isinstance(ml, (str, bytes)) or not isinstance(ml, Sequence) or len(ml) not in (3, 4, 5):
            fail(f"merit_lines[{i}] must be (slope, log10 intercept, label[, log10 x, ha]).", "Pass (1.0, 1.35, 'E/ρ = const').")
        slope = as_float(ml[0], f"merit_lines[{i}] slope")
        if slope == 0:
            fail(f"merit_lines[{i}] slope is 0.", "A merit guideline needs a non-zero slope (1 for E/ρ, 2 for E^(1/2)/ρ).")
        lx = as_float(ml[3], f"merit_lines[{i}] label x") if len(ml) >= 4 else None
        merits.append((slope, as_float(ml[1], f"merit_lines[{i}] intercept"), _text_arg(ml[2], f"merit_lines[{i}] label"), lx))
    xl, yl = as_range(xlim, "xlim"), as_range(ylim, "ylim")
    if xl[0] <= 0 or yl[0] <= 0:
        fail("xlim and ylim must be positive on log axes.", "Pass limits > 0, e.g. xlim=(0.04, 22).")
    sense = None
    if objectives is not None:
        if isinstance(objectives, (str, bytes)) or not isinstance(objectives, Sequence) or len(objectives) != 2:
            fail("objectives must be a pair like ('min', 'max') for x and y.", "Pass objectives=('min', 'max'), or None.")
        sense = (one_of(objectives[0], "objectives[0]", ("min", "max")), one_of(objectives[1], "objectives[1]", ("min", "max")))
    xlabel, ylabel = _text_arg(xlabel, "xlabel"), _text_arg(ylabel, "ylabel")
    if title is not None:
        _text_arg(title, "title")
    height = as_float(height_mm, "height_mm", positive=True)
    x_name, x_unit = _split_unit(xlabel)
    y_name, y_unit = _split_unit(ylabel)
    xu, yu = chem(x_unit, "plain"), chem(y_unit, "plain")

    # Extremes over envelopes (their extent) and highlighted materials.
    ext = []
    for name, cx, cy, w, h, ang, _c in fams:
        ex, ey = _ellipse_extent(w, h, ang)
        ext.append((name, 10 ** (cx - ex), 10 ** (cx + ex), 10 ** (cy - ey), 10 ** (cy + ey), "envelope"))
    ext += [(lbl, hx, hx, hy, hy, "material") for lbl, hx, hy, _c, _o in his]
    fact_list: list[Fact] = []
    for q_name, unit, pick, which, word in (
        (y_name, yu, max, 4, "Highest"), (y_name, yu, min, 3, "Lowest"),
        (x_name, xu, min, 1, "Lowest"), (x_name, xu, max, 2, "Highest"),
    ):  # fmt: skip
        best = pick(ext, key=lambda e, w=which: e[w])
        fact_list.append(Fact("extreme", round(best[which], 4 - max(0, int(math.log10(max(best[which], 1e-9))))), unit, item=best[0],
                              method=f"{word.lower()} {chem(q_name, 'plain')}, {best[5]}",
                              text=f"{word} {chem(q_name, 'plain')}: {best[0]} ({_fmt(best[which])} {unit}, {best[5]})"))  # fmt: skip
    pts = [(n, 10**cx, 10**cy, "family centre") for n, cx, cy, *_ in fams] + [(lbl, hx, hy, "material") for lbl, hx, hy, *_ in his]
    for slope, _icpt, mlabel, _lx in merits:
        idx = [p[2] ** (1.0 / slope) / p[1] for p in pts]
        k = int(np.argmax(idx))
        fact_list.append(Fact("best_merit", round(idx[k], 3), item=pts[k][0], method=f"largest y^(1/{slope:g})/x ({pts[k][3]})",
                              text=f"Best {chem(mlabel, 'plain').replace(' = const', '')}: {pts[k][0]} ({_fmt(idx[k])}, {pts[k][3]})"))  # fmt: skip
    front: list[str] = []
    if sense is not None:
        arr = np.array([[p[1], p[2]] for p in pts])
        front = [pts[i][0] for i in _non_dominated(arr, sense)]
        fact_list.append(Fact("non_dominated", ", ".join(front), method=f"{sense[0]} {chem(x_name, 'plain')}, {sense[1]} {chem(y_name, 'plain')}; family centres and materials",
                              text=f"Non-dominated ({sense[0]} {chem(x_name, 'plain')}, {sense[1]} {chem(y_name, 'plain')}): {', '.join(front)}"))  # fmt: skip

    def _draw(ax: Axes, m: MatterCtx) -> None:
        clean_axes(ax, m, grid_x=True, grid_y=True)
        narrow = m.width_em < _NARROW_EM
        lx0, lx1 = math.log10(xl[0]), math.log10(xl[1])
        ly0, ly1 = math.log10(yl[0]), math.log10(yl[1])
        ax.set_xlim(lx0, lx1)
        ax.set_ylim(ly0, ly1)
        step_y = 2 if narrow and (ly1 - ly0) > 4 else 1
        xt = [p for p in range(math.ceil(lx0), math.floor(lx1) + 1)]
        yt = [p for p in range(math.ceil(ly0), math.floor(ly1) + 1) if p % step_y == 0]
        ax.set_xticks(xt)
        ax.set_xticklabels([f"{10.0**p:g}" for p in xt])
        ax.set_yticks(yt)
        ax.set_yticklabels([f"{10.0**p:g}" for p in yt])
        ax.set_xlabel(m.chem(xlabel), fontsize=m.label_pt)
        ax.set_ylabel(m.chem(ylabel), fontsize=m.label_pt)
        m.refit(ax)
        place = _Placer(ax, m, m.annot_pt)

        xs_line = np.linspace(lx0, lx1, 200)
        segs = []
        for slope, icpt, _lbl, _lx in merits:
            ys_line = slope * xs_line + icpt
            ok = (ys_line >= ly0) & (ys_line <= ly1)
            if ok.sum() >= 2:
                segs.append(np.column_stack([xs_line[ok], ys_line[ok]]))
        if segs:
            ax.add_collection(LineCollection(segs, colors=m.theme.context_line, linewidths=m.lw(0.8), linestyles="--", zorder=1.5))
        for name, cx, cy, w, h, ang, col in fams:
            ax.add_patch(Ellipse((cx, cy), w, h, angle=ang, facecolor=col, edgecolor="none",
                                 alpha=0.30 if m.dark else 0.20, zorder=2.5))  # fmt: skip
            ax.add_patch(Ellipse((cx, cy), w, h, angle=ang, facecolor="none", edgecolor=col, linewidth=m.lw(0.9), zorder=3))
            t = np.linspace(0, 2 * np.pi, 60)
            a, b, th = w / 2, h / 2, math.radians(ang)
            ex = cx + a * np.cos(t) * math.cos(th) - b * np.sin(t) * math.sin(th)
            ey = cy + a * np.cos(t) * math.sin(th) + b * np.sin(t) * math.cos(th)
            place.add_line(ex, ey, 0.2)
        # Family names sit at their centres, inside their own envelope.
        for name, cx, cy, *_rest, col in fams:
            text = m.chem(name)
            (cxm, cym), = place.mm([cx], [cy])
            w_t, h_t = place.size(text, "bold")
            place.add_box_mm((cxm - w_t / 2, cym - h_t / 2, cxm + w_t / 2, cym + h_t / 2))
            tf = ax.text(cx, cy, text, ha="center", va="center", fontsize=m.annot_pt, fontweight="bold",
                         color=m.ctx.text_color(col), zorder=4,
                         path_effects=[patheffects.withStroke(linewidth=m.lw(1.2), foreground=m.theme.background)])  # fmt: skip
            tf._mintfig_heatmap_text = True  # type: ignore[attr-defined]
        for k, (lbl, hx, hy, col, _off) in enumerate(his):
            c = col or m.theme.ink
            ax.plot([math.log10(hx)], [math.log10(hy)], "*", ms=m.ms(9.0), color=c, mec=m.theme.background, mew=m.lw(0.5), zorder=7)
            place.add_points([math.log10(hx)], [math.log10(hy)], m.ms(9.0) * PT_TO_MM / 2)
        for k, (lbl, hx, hy, col, off) in enumerate(his):
            c = m.ctx.text_color(col or m.theme.ink)
            lab = _Label(math.log10(hx), math.log10(hy), m.chem(lbl), c, "bold", _ALL_DIRS, m.ms(9.0) * PT_TO_MM / 2 + 0.6)
            spot = None
            if off is not None:
                (axm, aym), = place.mm([lab.x], [lab.y])
                (oxm, oym), = place.mm([lab.x + off[0]], [lab.y + off[1]])
                spot = place.try_offset(lab, oxm - axm, oym - aym)
            spot = spot or place.place(lab)
            if spot is not None:
                _draw_spot(ax, m, spot, m.annot_pt, shrink_pt=m.ms(9.0) / 2)
        for slope, icpt, mlabel, lx in merits:
            lab_text = m.chem(mlabel)
            cands = [lx] if lx is not None else []
            cands += [lx0 + f * (lx1 - lx0) for f in (0.12, 0.25, 0.4, 0.55, 0.7, 0.85)]
            for xc in cands:
                yc = slope * xc + icpt
                if not (ly0 < yc < ly1):
                    continue
                spot = place.place(_Label(xc, yc, lab_text, m.ctx.text_color(m.theme.muted), "normal",
                                          ("above_left", "below_right"), 0.6, optional=True, leaders=False))  # fmt: skip
                if spot is not None:
                    _draw_spot(ax, m, spot, m.annot_pt)
                    break

    note = "log–log axes; shaded: family envelopes; stars: highlighted materials"
    if merits:
        note += "; dashed: constant merit index"
    data = {
        "families": fams,
        "highlights": [(lbl, hx, hy) for lbl, hx, hy, _c, _o in his],
        "merit_lines": [(s, i, lbl) for s, i, lbl, _x in merits],
        "xlim": xl,
        "ylim": yl,
        "objectives": sense,
        "non_dominated": front,
        "log_axes": True,
    }
    return matter_panel(
        "ashby",
        _draw,
        title=title or "Ashby materials-selection chart",
        label=y_name,
        unit=y_unit or None,
        height_mm=height,
        describe=f"Log–log Ashby chart of {chem(y_name, 'plain')} against {chem(x_name, 'plain')}",
        facts=fact_list,
        measure_note=note,
        data=data,
    )


def _colour(value: Any, name: str) -> str:
    try:
        to_rgb(value)
    except (TypeError, ValueError):
        fail(f"{name} {value!r} is not a colour.", "Pass a hex colour such as '#2C6E8A'.")
    return str(value)


# --------------------------------------------------------------------------- #
# 3. Operando diffraction heat map + voltage profile
# --------------------------------------------------------------------------- #


def _track_peak(tt: np.ndarray, z: np.ndarray, window: tuple[float, float]) -> np.ndarray:
    """Per scan, the centroid of the strongest reflection in ``window`` (half-maximum region)."""
    sel = (tt >= window[0]) & (tt <= window[1])
    xs = tt[sel]
    out = np.full(z.shape[0], np.nan)
    for k, row in enumerate(z[:, sel]):
        y = row - np.nanmin(row)
        if not np.isfinite(y).any() or np.nanmax(y) <= 0:
            continue
        i = int(np.nanargmax(y))
        half = 0.5 * y[i]
        lo = i
        while lo > 0 and y[lo - 1] > half:
            lo -= 1
        hi = i
        while hi < len(y) - 1 and y[hi + 1] > half:
            hi += 1
        w = y[lo : hi + 1] - half
        out[k] = float(np.sum(xs[lo : hi + 1] * w) / np.sum(w)) if np.sum(w) > 0 else float(xs[i])
    return out


def _example_operando_contour() -> dict[str, Any]:
    """Synthetic operando (003) LiCoO₂ reflection through one charge–discharge (pseudo-Voigt rows)."""
    tt = np.linspace(17.8, 19.6, 72)
    t_hr = np.linspace(0.0, 10.0, 41)
    soc = np.where(t_hr <= 5.0, t_hr / 5.0, (10.0 - t_hr) / 5.0)
    volt = 3.75 + 0.55 * soc + 0.25 * soc**3 + 0.04 * np.where(t_hr <= 5.0, 1.0, -1.0)

    def pv(x: np.ndarray, x0: float, w: float) -> np.ndarray:
        u = (x - x0) / w
        return 0.6 * np.exp(-4 * math.log(2) * u**2) + 0.4 / (1 + 4 * u**2)

    z = np.zeros((t_hr.size, tt.size))
    for k, s in enumerate(soc):
        w_h = float(np.clip((s - 0.78) / 0.22, 0.0, 1.0))
        z[k] = 60.0 + 1000.0 * ((1 - 0.65 * w_h) * pv(tt, 18.96 - 0.52 * s, 0.075) + 0.85 * w_h * pv(tt, 19.28, 0.085))
    return {
        "two_theta": np.round(tt, 4).tolist(),
        "scan_time": np.round(t_hr, 4).tolist(),
        "intensity_2d": np.round(z, 2).tolist(),
        "voltage": np.round(volt, 4).tolist(),
        "peak_annotations": [(18.96, 0.6, "O3 (003)"), (19.28, 5.0, "H1-3")],
        "track": (17.9, 19.1),
        "title": "The (003) reflection shifts reversibly as Li leaves the lattice",
    }


@matter_kind("operando_contour", positional=("two_theta", "scan_time", "intensity_2d", "voltage"),
             example=_example_operando_contour)  # fmt: skip
def operando_contour(
    two_theta: Sequence[float],
    scan_time: Sequence[float],
    intensity_2d: Any,
    voltage: Sequence[float],
    *,
    peak_annotations: Sequence[tuple[float, float, str]] = (),
    voltage_label: str = "E (V vs. Li/Li⁺)",
    radiation: str = "Cu Kα",
    title: str | None = None,
    height_mm: float = 64.0,
    track: tuple[float, float] | None = None,
    cmap: str = "cividis",
    time_unit: str = "h",
) -> Any:
    """Operando diffraction: intensity map (2θ × time) beside the voltage profile.

    ``intensity_2d`` has one row per scan (``len(scan_time)`` × ``len(two_theta)``). The
    strongest reflection inside ``track`` (a 2θ window; default the whole range) is followed
    scan by scan (half-maximum centroid): its range, the largest shift from the first scan
    and the time and voltage there are computed. Colour is intensity over the map maximum
    (perceptually uniform ``cmap``), keyed by a colour bar.
    """
    tt = as_1d(two_theta, "two_theta", min_len=3)
    st = as_1d(scan_time, "scan_time", min_len=2)
    volt = as_1d(voltage, "voltage", min_len=2)
    same_length(scan_time=st, voltage=volt)
    if np.any(np.diff(tt) <= 0):
        fail("two_theta must increase strictly.", "Sort the scans by 2θ.")
    if np.any(np.diff(st) <= 0):
        fail("scan_time must increase strictly.", "Pass one time per scan, in order.")
    z = as_2d(intensity_2d, "intensity_2d", min_shape=(2, 3), allow_nan=True)
    if z.shape != (len(st), len(tt)):
        hint = "Transpose it (intensity_2d.T): rows are scans." if z.shape == (len(tt), len(st)) else \
            f"Pass one row per scan_time value ({len(st)}) of one value per two_theta ({len(tt)})."  # fmt: skip
        fail(f"intensity_2d has shape {z.shape}, expected ({len(st)}, {len(tt)}).", hint, rule="matter_length_mismatch")
    z_max = float(np.nanmax(z))
    if z_max <= 0:
        fail("intensity_2d has no positive value.", "Pass measured intensities (counts or relative).")
    if cmap.lower() in _BANNED_CMAPS if isinstance(cmap, str) else True:
        fail(f"cmap={cmap!r} is not perceptually uniform.", f"Use one of: {', '.join(_UNIFORM_CMAPS)}.", rule="matter_banned_colormap")
    try:
        from matplotlib import colormaps

        cm = colormaps[cmap]
    except KeyError:
        fail(f"cmap={cmap!r} is not a Matplotlib colormap.", f"Use one of: {', '.join(_UNIFORM_CMAPS)}.")
    win = as_range(track, "track") if track is not None else (float(tt[0]), float(tt[-1]))
    if win[1] < tt[0] or win[0] > tt[-1] or ((tt >= win[0]) & (tt <= win[1])).sum() < 3:
        fail(f"track={win} holds fewer than three 2θ points.", f"Pass a 2θ window inside {tt[0]:g} to {tt[-1]:g}°.")
    notes = []
    for i, pa in enumerate(peak_annotations):
        if isinstance(pa, (str, bytes)) or not isinstance(pa, Sequence) or len(pa) != 3:
            fail(f"peak_annotations[{i}] must be (2θ, time, label).", "Pass [(18.96, 0.6, 'O3 (003)'), ...].")
        notes.append((as_float(pa[0], f"peak_annotations[{i}] 2θ"), as_float(pa[1], f"peak_annotations[{i}] time"),
                      _text_arg(pa[2], f"peak_annotations[{i}] label")))  # fmt: skip
    voltage_label = _text_arg(voltage_label, "voltage_label")
    radiation = _text_arg(radiation, "radiation")
    time_unit = _text_arg(time_unit, "time_unit")
    if title is not None:
        _text_arg(title, "title")
    height = as_float(height_mm, "height_mm", positive=True)

    pos = _track_peak(tt, z, win)
    ok = np.isfinite(pos)
    if not ok.any():
        fail("no reflection could be followed inside track=.", "Widen track= to include the reflection.")
    i_lo, i_hi = int(np.nanargmin(pos)), int(np.nanargmax(pos))
    i0 = int(np.flatnonzero(ok)[0])
    shift = pos - pos[i0]
    i_ext = int(np.nanargmax(np.abs(shift)))
    v_name, v_unit = _split_unit(voltage_label)
    v_head, _, v_ref = v_unit.partition(" vs")
    v_ref = ("vs" + v_ref).strip() if v_ref else ""
    tu = chem(time_unit, "plain")
    fact_list = [
        Fact("peak_range", f"{pos[i_lo]:.3f}° to {pos[i_hi]:.3f}°",
             method="half-maximum centroid of the strongest reflection in the tracked window, per scan",
             text=f"Tracked reflection moves between 2θ = {pos[i_lo]:.3f}° (t = {st[i_lo]:g} {tu}) and {pos[i_hi]:.3f}° (t = {st[i_hi]:g} {tu})"),
        Fact("peak_shift", round(float(shift[i_ext]), 3), "°", method=f"from the first scan, at t = {st[i_ext]:g} {tu}, {volt[i_ext]:.3f} V",
             text=f"Largest shift of the tracked reflection: {shift[i_ext]:+.3f}° from the first scan, at t = {st[i_ext]:g} {tu} and {volt[i_ext]:.3f} V".replace("-", "\N{MINUS SIGN}")),
        Fact("voltage_range", f"{volt.min():.3f} to {volt.max():.3f} V", text=f"Voltage spans {volt.min():.3f} to {volt.max():.3f} V over {len(st)} scans"),
    ]  # fmt: skip
    rects: dict[str, Bbox] = {}
    extra: dict[str, Axes] = {}
    bar_px = [0.0]

    def _layout(m: MatterCtx, cell: Bbox) -> None:
        k = float(m.ctx.fig.dpi) / 25.4
        bar = 2.2 * m.scale * k
        bar_px[0] = bar
        cb_w = bar + (1.2 + m.text_mm("0.5", m.tick_pt) + m.label_pt * PT_TO_MM * 1.4 + 0.8) * k
        v_w = max(0.26 * cell.width, (m.text_mm("10", m.tick_pt) + m.label_pt * PT_TO_MM * 1.4 + 2 * m.text_mm("4.4", m.tick_pt) + 4.0) * k)
        gap = 2.2 * k
        rects["v"] = Bbox.from_extents(cell.x0, cell.y0, cell.x0 + v_w, cell.y1)
        rects["map"] = Bbox.from_extents(cell.x0 + v_w + gap, cell.y0, cell.x1 - cb_w - gap, cell.y1)
        rects["cb"] = Bbox.from_extents(cell.x1 - cb_w, cell.y0, cell.x1, cell.y1)

    def _draw(ax: Axes, m: MatterCtx) -> None:
        fig = ax.figure
        cell = m.cell_rect or ax.get_tightbbox(fig.canvas.get_renderer())
        _layout(m, cell)
        ax_v = m.ctx.tag(fig.add_axes([0.1, 0.1, 0.2, 0.2], sharey=ax))
        cax = m.ctx.tag(fig.add_axes([0.1, 0.1, 0.05, 0.2]))
        m.ctx.extra_axes.extend([ax_v, cax])
        extra["v"], extra["cb"] = ax_v, cax
        clean_axes(ax, m, grid_y=False)
        clean_axes(ax_v, m, grid_x=True, grid_y=False)

        im = ax.imshow(z / z_max, extent=(float(tt[0]), float(tt[-1]), float(st[0]), float(st[-1])), origin="lower",
                       aspect="auto", interpolation="nearest", cmap=cm, vmin=0.0, vmax=1.0)  # fmt: skip
        ax.set_xlim(float(tt[0]), float(tt[-1]))
        ax.set_ylim(float(st[0]), float(st[-1]))
        ax.xaxis.set_major_locator(MaxNLocator(3 if m.width_em < 40 else 4))
        ax.tick_params(axis="y", labelleft=False, left=False)
        ax.set_xlabel("2θ (°)", fontsize=m.label_pt)

        col = m.accent(0)
        ax_v.plot(volt, st, color=col, lw=m.lw(1.5), zorder=4)
        pad = 0.08 * (float(volt.max()) - float(volt.min()) or 1.0)
        ax_v.set_xlim(float(volt.min()) - pad, float(volt.max()) + pad)
        ax_v.xaxis.set_major_locator(MaxNLocator(2, steps=[1, 2, 5, 10]))
        ax_v.set_xlabel(m.chem(f"{v_name} ({v_head.strip() or 'V'})"), fontsize=m.label_pt)
        ax_v.set_ylabel(m.chem(f"Time ({time_unit})"), fontsize=m.label_pt)

        cb = fig.colorbar(im, cax=cax)
        cb.set_ticks([0.0, 0.5, 1.0])
        cb.ax.tick_params(labelsize=m.tick_pt, colors=m.theme.ink, width=max(m.theme.axis_lw, m.min_lw),
                          length=m.lw(2.5))  # fmt: skip
        cb.outline.set_edgecolor(m.theme.axis)
        cb.outline.set_linewidth(max(m.theme.axis_lw, m.min_lw))
        cb.dividers.set_linewidth(max(m.theme.axis_lw, m.min_lw))
        cb.set_label(m.chem("I/I_max"), fontsize=m.label_pt, color=m.theme.ink)
        _fit_axes(fig, ax_v, rects["v"])
        # The colour bar is placed by hand (mintfig's refit floors a plot box at 24 px, wider
        # than a bar should be): bar width from the type scale, its labels flush right.
        fw, fh = fig.bbox.width, fig.bbox.height
        vb = ax_v.get_window_extent()
        cax.set_position([(cell.x1 - bar_px[0]) / fw, vb.y0 / fh, bar_px[0] / fw, vb.height / fh])
        over = cax.get_tightbbox(fig.canvas.get_renderer()).x1 - cell.x1
        cax.set_position([(cell.x1 - bar_px[0] - over) / fw, vb.y0 / fh, bar_px[0] / fw, vb.height / fh])
        cb_left = cax.get_tightbbox(fig.canvas.get_renderer()).x0
        rects["map"] = Bbox.from_extents(rects["map"].x0, cell.y0, cb_left - 1.6 * float(fig.dpi) / 25.4, cell.y1)
        _fit_axes(fig, ax, rects["map"])
        _align(fig, ax, ax_v, cax)
        _fit_x_ticks(ax, m, (4, 3, 2) if m.width_em >= 40 else (3, 2))
        _fit_x_ticks(ax_v, m, (3,), steps=[1, 2, 5])

        for px_, py_, text in notes:
            j = int(np.clip(np.searchsorted(tt, px_), 0, len(tt) - 1))
            i = int(np.clip(np.searchsorted(st, py_), 0, len(st) - 1))
            r, g, b = cm(float(z[i, j] / z_max))[:3]
            lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
            ink = "#111111" if lum > 0.5 else "#FFFFFF"
            # Phase names ("O3", "H1-3") are not formulas: their digits stay on the line.
            t = ax.text(px_, py_, chem(text, "mathtext", formulas=False), ha="center", va="center", fontsize=m.annot_pt,
                        fontweight="bold", color=ink, zorder=7,
                        path_effects=[patheffects.withStroke(linewidth=m.lw(0.9), foreground="#000000" if ink == "#FFFFFF" else "#FFFFFF")])  # fmt: skip
            t._mintfig_heatmap_text = True  # type: ignore[attr-defined]

    ref_txt = f"; {chem(v_name, 'unicode')} {chem(v_ref, 'unicode')}" if v_ref else ""
    note = f"{radiation}; left: voltage; right: intensity map{ref_txt}"
    data = {
        "two_theta": tt,
        "scan_time": st,
        "intensity_2d": z,
        "voltage": volt,
        "track": win,
        "peak_position": pos,
        "peak_shift": shift,
        "extreme_index": i_ext,
        "cmap": cmap,
        "colorbar": True,
        "radiation": radiation,
    }

    def _frames(ctx: Any, ax: Axes, rect: Bbox) -> list[tuple[Axes, Bbox]]:
        # mintfig refits each frame into its box after drawing. Each axes' own tight box,
        # taken after the plot heights were aligned, makes that refit a no-op.
        renderer = ax.figure.canvas.get_renderer()
        return [(a, a.get_tightbbox(renderer)) for a in (extra["v"], ax)]

    return matter_panel(
        "operando_contour",
        _draw,
        title=title or "Operando diffraction and voltage",
        label="Intensity",
        unit="I/I_max",
        height_mm=height,
        describe=f"Operando diffraction map ({chem(radiation, 'plain')}) beside the voltage profile",
        facts=fact_list,
        measure_note=note,
        data=data,
        frames=_frames,
    )


def _fit_x_ticks(ax: Axes, m: MatterCtx, counts: Sequence[int], steps: Sequence[float] | None = None) -> None:
    """At most ``counts[0]`` x ticks on a round step whose labels, measured at ``m.tick_pt``,
    leave 1 mm between neighbours on the final plot box (a narrow map gets fewer, down to one)."""
    lo, hi = sorted(ax.get_xlim())
    if not hi > lo:
        return
    w_mm, _ = m.axes_mm(ax)
    per_mm = w_mm / (hi - lo)
    fmt = ax.xaxis.get_major_formatter()
    mult = list(steps or (1, 2, 2.5, 5))
    e0 = math.floor(math.log10(hi - lo)) - 2
    cands = sorted(k * 10.0**e for e in range(e0, e0 + 4) for k in mult if k < 10)
    best: list[float] | None = None
    for fewest in (2, 1):  # two labelled ticks when they fit, else one
        for step in cands:
            ticks = [round(t, 10) for t in np.arange(math.ceil(lo / step - 1e-9) * step, hi + 1e-9 * step, step)]
            if not fewest <= len(ticks) <= max(counts) + 1:
                continue
            fmt.set_locs(ticks)
            widths = [m.text_mm(fmt(t), m.tick_pt) for t in ticks]
            if all((b_ - a_) * per_mm >= (wa + wb) / 2 + 1.0
                   for a_, b_, wa, wb in zip(ticks, ticks[1:], widths, widths[1:])):  # fmt: skip
                best = ticks
                break
        if best is not None:
            break
    if best is None:
        best = [round(float(np.round((lo + hi) / 2, 1)), 10)]
    ax.xaxis.set_major_locator(FixedLocator(best))


def _align(fig: Any, ax: Axes, ax_v: Axes, cax: Axes) -> None:
    """Share one plot-box height across the voltage strip, map and colour bar."""
    boxes = [a.get_position() for a in (ax_v, ax, cax)]
    y0 = max(b.y0 for b in boxes)
    y1 = min(b.y1 for b in boxes)
    for a, b in zip((ax_v, ax, cax), boxes, strict=True):
        a.set_position([b.x0, y0, b.width, y1 - y0])


# --------------------------------------------------------------------------- #
# 4. Screening landscape with Pareto front
# --------------------------------------------------------------------------- #


def _pareto(x: np.ndarray, y: np.ndarray, max_x: bool, max_y: bool) -> np.ndarray:
    sx = x if max_x else -x
    sy = y if max_y else -y
    order = np.lexsort((-sy, -sx))
    idx: list[int] = []
    best = -np.inf
    for i in order:
        if sy[i] > best:
            idx.append(int(i))
            best = float(sy[i])
    return np.asarray(idx, dtype=int)


def _censored(v: np.ndarray) -> dict[str, Any]:
    """Values piled exactly on the data's own maximum or minimum (a clip or detection limit)."""
    out: dict[str, Any] = {}
    n_min = max(3, math.ceil(0.01 * len(v)))
    for side, val in (("high", float(np.max(v))), ("low", float(np.min(v)))):
        k = int(np.sum(v == val))
        if k >= n_min:
            out[side] = (val, k)
    return out


def _example_chem_space() -> dict[str, Any]:
    """Synthetic 400-candidate stability–activity screen (deterministic), three named leads."""
    rng = np.random.default_rng(108)
    x = rng.beta(2.2, 3.0, 400) * 0.22
    y = 0.55 + 2.8 * x**0.55 + rng.normal(0.0, 0.22, 400)
    return {
        "x_vals": np.round(x, 4).tolist(),
        "y_vals": np.round(y, 3).tolist(),
        "highlights": [("Ni3MoN", 0.032, 1.98), ("Co2FeP", 0.014, 1.62), ("Ir0.2Ru0.8O2", 0.008, 1.38)],
        "target_box": (0.0, 1.35, 0.05, 2.35, "synthesizable active window"),
        "maximize_x": False,
        "maximize_y": True,
        "xlabel": "E_hull (eV/atom)",
        "ylabel": "log_10 TOF (s^-1)",
        "title": "Three stable, active catalysts sit on the screening front",
    }


@matter_kind("chem_space", positional=("x_vals", "y_vals"), example=_example_chem_space)
def chem_space(
    x_vals: Sequence[float],
    y_vals: Sequence[float],
    *,
    highlights: Sequence[tuple[str, float, float]] = (),
    target_box: tuple[float, float, float, float, str] | None = None,
    maximize_x: bool = True,
    maximize_y: bool = True,
    xlabel: str = "Objective 1",
    ylabel: str = "Objective 2",
    title: str | None = None,
    height_mm: float = 64.0,
) -> Any:
    """Screening landscape: candidates, their two-objective Pareto front and a target window.

    ``highlights`` are named leads ``(label, x, y[, dx, dy])`` (offsets as fractions of the
    data span); they join the Pareto computation. ``target_box`` is ``(x0, y0, x1, y1,
    label)``. Values piled exactly on the data's maximum or minimum are treated as censored
    (a clip or detection limit) and drawn as triangles at that limit, not as measured points.
    """
    xv = as_1d(x_vals, "x_vals", min_len=2)
    yv = as_1d(y_vals, "y_vals", min_len=2)
    same_length(x_vals=xv, y_vals=yv)
    his = []
    for i, h in enumerate(highlights):
        if isinstance(h, (str, bytes)) or not isinstance(h, Sequence) or len(h) not in (3, 5):
            fail(f"highlights[{i}] must be (label, x, y[, dx, dy]).", "Pass highlights=[('MM-41', 8.65, 96.0)].")
        off = (as_float(h[3], f"highlights[{i}] dx"), as_float(h[4], f"highlights[{i}] dy")) if len(h) == 5 else None
        his.append((_text_arg(h[0], f"highlights[{i}] label"), as_float(h[1], f"highlights[{i}] x"),
                    as_float(h[2], f"highlights[{i}] y"), off))  # fmt: skip
    box = None
    if target_box is not None:
        if isinstance(target_box, (str, bytes)) or not isinstance(target_box, Sequence) or len(target_box) != 5:
            fail("target_box must be (x0, y0, x1, y1, label).", "Pass target_box=(7.5, 60, 9.2, 138, 'target window').")
        bx0, bx1 = as_range((target_box[0], target_box[2]), "target_box x")
        by0, by1 = as_range((target_box[1], target_box[3]), "target_box y")
        box = (bx0, by0, bx1, by1, _text_arg(target_box[4], "target_box label"))
    for flag, name in ((maximize_x, "maximize_x"), (maximize_y, "maximize_y")):
        if not isinstance(flag, (bool, np.bool_)):
            fail(f"{name} must be True or False.", f"Pass {name}=True to maximise, False to minimise.")
    xlabel, ylabel = _text_arg(xlabel, "xlabel"), _text_arg(ylabel, "ylabel")
    if title is not None:
        _text_arg(title, "title")
    height = as_float(height_mm, "height_mm", positive=True)

    all_x = np.concatenate([xv, [h[1] for h in his]]) if his else xv
    all_y = np.concatenate([yv, [h[2] for h in his]]) if his else yv
    cens_x, cens_y = _censored(xv), _censored(yv)
    front = _pareto(all_x, all_y, bool(maximize_x), bool(maximize_y))
    front = front[np.argsort(all_x[front])]
    n = len(xv)
    front_names = [his[i - n][0] for i in front if i >= n]
    sense = f"{'max' if maximize_x else 'min'} x, {'max' if maximize_y else 'min'} y"
    fact_list = [
        Fact("candidates", n, text=f"{n:,} candidates" + (f" and {len(his)} named leads" if his else "")),
        Fact("pareto_front", len(front), method=sense,
             text=f"{len(front)} points on the Pareto front ({sense})" + (f", including {', '.join(front_names)}" if front_names else "")),
    ]  # fmt: skip
    in_box = None
    if box is not None:
        in_box = (xv >= box[0]) & (xv <= box[2]) & (yv >= box[1]) & (yv <= box[3])
        leads_in = [h[0] for h in his if box[0] <= h[1] <= box[2] and box[1] <= h[2] <= box[3]]
        fact_list.append(Fact("in_target", int(in_box.sum()), item=box[4],
                              text=f"{int(in_box.sum())} of {n:,} candidates ({100 * in_box.mean():.1f}%) fall in the {chem(box[4], 'plain')}"
                              + (f"; leads inside: {', '.join(leads_in)}" if leads_in else "")))  # fmt: skip
    for axis, cens in (("x", cens_x), ("y", cens_y)):
        for side, (val, k) in cens.items():
            fact_list.append(Fact("censored", k, item=f"{axis} = {_fmt(val, 4)}",
                                  text=f"{k} candidates sit exactly at {axis} = {_fmt(val, 4)} (a {'ceiling' if side == 'high' else 'floor'}: "
                                  "clipped or limit values, drawn as triangles)"))  # fmt: skip

    def _draw(ax: Axes, m: MatterCtx) -> None:
        clean_axes(ax, m, grid_x=True, grid_y=True)
        accent, lead = m.accent(0), m.accent(1)
        xs_span = max(float(np.ptp(all_x)), 1e-9)
        ys_span = max(float(np.ptp(all_y)), 1e-9)
        x_lo, x_hi = float(all_x.min()), float(all_x.max())
        y_lo, y_hi = float(all_y.min()), float(all_y.max())
        if box is not None:
            x_lo, x_hi = min(x_lo, box[0]), max(x_hi, box[2])
            y_lo, y_hi = min(y_lo, box[1]), max(y_hi, box[3])
        ax.set_xlim(x_lo - 0.05 * xs_span, x_hi + 0.05 * xs_span)
        ax.set_ylim(y_lo - 0.06 * ys_span, y_hi + 0.06 * ys_span)
        ax.xaxis.set_major_locator(MaxNLocator(4 if m.width_em < _NARROW_EM else 6))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.set_xlabel(m.chem(xlabel), fontsize=m.label_pt)
        ax.set_ylabel(m.chem(ylabel), fontsize=m.label_pt)
        m.refit(ax)
        place = _Placer(ax, m, m.annot_pt)
        if box is not None:
            ax.add_patch(Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1], facecolor=accent, edgecolor=accent,
                                   alpha=0.10, linewidth=m.lw(0.9), linestyle="--", zorder=1.5))  # fmt: skip
        plain = np.ones(n, dtype=bool)
        markers = []
        for side, (val, _k) in cens_y.items():
            hit = yv == val
            plain &= ~hit
            markers.append((xv[hit], yv[hit], "^" if side == "high" else "v"))
        for side, (val, _k) in cens_x.items():
            hit = xv == val
            plain &= ~hit
            markers.append((xv[hit], yv[hit], ">" if side == "high" else "<"))
        ax.scatter(xv[plain], yv[plain], s=m.area(10.0), color=m.theme.context_line, alpha=0.45, edgecolor="none", zorder=2)
        for mx, my, mk in markers:
            ax.scatter(mx, my, s=m.area(14.0), marker=mk, color=m.theme.muted, alpha=0.7, edgecolor="none", zorder=2.2)
        place.add_points(xv, yv, 0.25)
        fx, fy = all_x[front], all_y[front]
        ax.step(fx, fy, where="pre" if maximize_x else "post", color=accent, lw=m.lw(1.4), zorder=4)
        ax.plot(fx, fy, "o", ms=m.ms(4.4), mfc=m.theme.background, mec=accent, mew=m.lw(1.0), zorder=5)
        sx, sy = [], []
        for i in range(len(fx) - 1):
            if maximize_x:
                sx += [fx[i], fx[i], fx[i + 1]]
                sy += [fy[i], fy[i + 1], fy[i + 1]]
            else:
                sx += [fx[i], fx[i + 1], fx[i + 1]]
                sy += [fy[i], fy[i], fy[i + 1]]
        if sx:
            place.add_line(sx, sy, 0.4)
        place.add_points(fx, fy, m.ms(4.4) * PT_TO_MM / 2)
        r_lead = m.ms(6.5) * PT_TO_MM / 2
        for lbl, hx, hy, _off in his:
            ax.plot([hx], [hy], "o", ms=m.ms(6.5), color=lead, mec=m.theme.background, mew=m.lw(0.8), zorder=7)
        place.add_points([h[1] for h in his], [h[2] for h in his], r_lead)
        for lbl, hx, hy, off in his:
            lab = _Label(hx, hy, m.chem(lbl), m.ctx.text_color(lead), "bold", _ALL_DIRS, r_lead + 0.6)
            spot = None
            if off is not None:
                (axm, aym), = place.mm([hx], [hy])
                (oxm, oym), = place.mm([hx + off[0] * xs_span], [hy + off[1] * ys_span])
                spot = place.try_offset(lab, oxm - axm, oym - aym)
            spot = spot or place.place(lab, tiers=(1.0, 2.2, 3.6, 5.0))
            if spot is not None:
                _draw_spot(ax, m, spot, m.annot_pt, shrink_pt=m.ms(6.5) / 2)

    keys = f"grey: {n:,} candidates; line: Pareto front ({sense}); filled: named leads"
    if box is not None:
        keys += f"; dashed box: {chem(box[4], 'unicode')}"
    for axis, cens in (("x", cens_x), ("y", cens_y)):
        for side, (val, k) in cens.items():
            keys += f"; triangles: {k} values at the {axis} {'ceiling' if side == 'high' else 'floor'} {_fmt(val, 4)}"
    y_name, y_unit = _split_unit(ylabel)
    data = {
        "x": xv,
        "y": yv,
        "highlights": [(h[0], h[1], h[2]) for h in his],
        "pareto_indices": front,
        "pareto_x": all_x[front],
        "pareto_y": all_y[front],
        "maximize": (bool(maximize_x), bool(maximize_y)),
        "target_box": box,
        "in_target": in_box,
        "censored": {"x": cens_x, "y": cens_y},
    }
    return matter_panel(
        "chem_space",
        _draw,
        title=title or "Screening landscape and Pareto front",
        label=y_name,
        unit=y_unit or None,
        height_mm=height,
        describe=f"Screening landscape of {n:,} candidates with its Pareto front",
        facts=fact_list,
        measure_note=keys,
        data=data,
    )
