"""X-ray absorption spectroscopy: ``matter.xanes`` and ``matter.exafs``.

- ``xanes``: normalised μ(E) of a sample beside reference compounds. The edge energy E0
  (maximum of dμ/dE, or the half height of the normalised edge), the white line and a
  resolved pre-edge peak are measured per trace; the sample's edge shift against each
  reference and, when the references carry formal oxidation states, the sample's
  oxidation state by linear interpolation of E0 are computed.
- ``exafs``: k-space (kⁿχ(k), the transform window shaded) or R-space (|χ(R)|, data and
  fit, the fit window shaded). Given χ(k), the panel computes the Fourier transform
  itself; the main R-space peaks and a fit's R-factor over its window are computed, and
  the caller's path parameters are stated as supplied.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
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
    as_pairs,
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
    TAG_FIT_ROUNDS,
    PeakTag,
    clean_axes,
    place_peak_tags,
    text_arg,
)

# Shared helpers (mintmatter._style) under the names this module was written with.
_NARROW_EM = NARROW_EM
_Tag = PeakTag
_place_tags = place_peak_tags
_text_arg = text_arg

__all__ = ["exafs", "xanes"]

QUANTITY_LABELS.update(
    {
        "e0": "E0",
        "white_line_energy": "White-line energy",
        "white_line_intensity": "White-line intensity",
        "pre_edge_energy": "Pre-edge peak",
        "edge_shift": "Edge shift",
        "oxidation_state": "Oxidation state",
        "k_range": "k range",
        "r_range": "R range",
        "r_peak": "R-space peak",
        "path_length": "Path distance R",
        "sigma2": "Debye–Waller factor σ²",
        "exafs_r_factor": "EXAFS R-factor",
    }
)

_E0_METHODS = ("derivative", "half_height")
_E0_TEXT = {"derivative": "maximum of dμ/dE", "half_height": "half height of the normalised edge"}
_WL_WINDOW_EV = 30.0  # the white line is the maximum of normalised μ within E0 .. E0 + this
_PRE_WINDOW_EV = (-20.0, -3.0)  # pre-edge peaks are searched this far below E0
_PRE_MIN_DIP = 0.02  # a pre-edge peak must stand this far (normalised) above the dip after it
_E0_ABS_TOL_EV = 0.5  # a supplied E0 against the measured one
_R_FACTOR_REL_TOL = 0.10
_R_FACTOR_ABS_TOL = 0.005
_KSTEP = 0.05  # Å⁻¹, uniform grid of the Fourier transform
_NFFT = 2048
_PEAK_MIN_R = 1.0  # Å; |χ(R)| below this is dominated by background, not shells
_PEAK_MIN_FRAC = 0.2  # a main peak holds at least this share of the largest one


def _fmt(v: float, digits: int = 2) -> str:
    return f"{v:.{digits}f}".replace("-", "\N{MINUS SIGN}")


def _signed(v: float, digits: int = 2) -> str:
    return f"{v:+.{digits}f}".replace("-", "\N{MINUS SIGN}")


def _ox_text(v: float) -> str:
    """Formal oxidation state as written: 0, +1, +2.5, −1."""
    if abs(v) < 1e-9:
        return "0"
    txt = f"{v:+g}"
    return txt.replace("-", "\N{MINUS SIGN}")


def _parabolic(x: np.ndarray, y: np.ndarray, i: int) -> float:
    """Sub-grid position of the extremum at index ``i`` (vertex of the parabola through i±1)."""
    if i <= 0 or i >= len(x) - 1:
        return float(x[i])
    x0, x1, x2 = x[i - 1 : i + 2]
    y0, y1, y2 = y[i - 1 : i + 2]
    den = (x0 - x1) * (x0 - x2) * (x1 - x2)
    if den == 0:
        return float(x1)
    a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / den
    b = (x2**2 * (y0 - y1) + x1**2 * (y2 - y0) + x0**2 * (y1 - y2)) / den
    if a >= 0:
        return float(x1)
    xv = -b / (2 * a)
    return float(xv) if x0 <= xv <= x2 else float(x1)


# --------------------------------------------------------------------------- #
# XANES
# --------------------------------------------------------------------------- #


def _xanes_trace(e: np.ndarray, x: np.ndarray, e0: float, amp: float, wl: float, pre: float) -> np.ndarray:
    """Synthetic normalised K-edge: arctan step (Γ = 1 eV), Gaussian white line, damped
    post-edge oscillation and an optional pre-edge peak 9.5 eV below E0."""
    u = e - e0
    mu = 0.5 + np.arctan(u / 1.0) / math.pi
    mu = mu + wl * np.exp(-0.5 * ((u - 7.0) / 3.2) ** 2)
    mu = mu + 0.06 * np.sin((u - 12.0) / 6.0) * np.exp(-np.clip(u - 12.0, 0.0, None) / 25.0) * (u > 12.0)
    mu = mu + pre * np.exp(-0.5 * ((u + 9.5) / 0.8) ** 2)
    return amp * mu + x


#: The synthetic example's edges (eV): 2.8 eV per oxidation-state unit; the sample sits at +1.5.
_SYN_E0 = {"Cu foil": 8979.0, "Cu2O": 8981.8, "CuO": 8984.6, "Cu-CHA": 8983.2}
_SYN_OX = {"Cu foil": 0.0, "Cu2O": 1.0, "CuO": 2.0}


def _example_xanes() -> dict[str, Any]:
    """Synthetic Cu K-edge: a Cu-zeolite (Cu-CHA) between Cu foil, Cu2O and CuO. Every trace
    has the same line shape shifted to its E0 (2.8 eV per oxidation-state unit, sample at
    8983.2 eV, i.e. +1.5); Cu(II) traces carry a 1s→3d pre-edge peak; noise σ = 0.003."""
    rng = np.random.default_rng(5)
    e = np.round(np.arange(8955.0, 9040.0 + 1e-9, 0.35), 2)

    def trace(name: str, wl: float, pre: float) -> list[float]:
        mu = _xanes_trace(e, 0.0, _SYN_E0[name], 1.0, wl, pre) + rng.normal(0.0, 0.003, e.size)
        return np.round(mu, 4).tolist()

    return {
        "energy": e.tolist(),
        "mu": trace("Cu-CHA", 0.42, 0.05),
        "sample": "Cu-CHA",
        "references": {
            "Cu foil": [e.tolist(), trace("Cu foil", 0.42, 0.0), 0],
            "Cu2O": [e.tolist(), trace("Cu2O", 0.42, 0.0), 1],
            "CuO": [e.tolist(), trace("CuO", 0.42, 0.06), 2],
        },
        "edge": "Cu K-edge",
        "title": "Cu in the zeolite sits between Cu(I) and Cu(II)",
    }


def _normalise(e: np.ndarray, mu: np.ndarray, pre: tuple[float, float], post: tuple[float, float],
               name: str) -> tuple[np.ndarray, Any, Any]:  # fmt: skip
    """Pre-edge line and post-edge line fits; returns (μ − pre line, pre fit, post fit)."""
    fits = []
    for (lo, hi), which in ((pre, "pre_edge"), (post, "post_edge")):
        sel = (e >= lo) & (e <= hi) & np.isfinite(mu)
        if sel.sum() < 3:
            fail(f"{name}: the {which} range {lo:g}–{hi:g} eV holds {int(sel.sum())} points of the trace.",
                 f"Pass {which}= inside the measured energies ({e[0]:g}–{e[-1]:g} eV), at least 3 points wide.")  # fmt: skip
        fits.append(np.polyfit(e[sel], mu[sel], 1))
    return mu - np.polyval(fits[0], e), fits[0], fits[1]


def _measure_xanes(e: np.ndarray, mu: np.ndarray, method: str, norm: tuple[tuple[float, float], tuple[float, float]] | None,
                   name: str) -> dict[str, Any]:  # fmt: skip
    """E0, the normalised trace, the white line and a resolved pre-edge peak of one trace."""
    ok = np.isfinite(mu)
    ee, mm_ = e[ok], mu[ok]
    if norm is not None:
        flat, pre_fit, post_fit = _normalise(ee, mm_, norm[0], norm[1], name)
        d = np.gradient(flat, ee)
    else:
        flat, pre_fit, post_fit = mm_, None, None
        d = np.gradient(mm_, ee)
    ds = np.convolve(d, np.ones(3) / 3.0, mode="same")
    ds[0], ds[-1] = d[0], d[-1]
    i_d = int(np.argmax(ds))
    e0_d = _parabolic(ee, ds, i_d)
    if norm is not None:
        step = float(np.polyval(post_fit, e0_d) - np.polyval(pre_fit, e0_d))
        if step <= 0:
            fail(f"{name}: the edge step at E0 is not positive (post-edge line below the pre-edge line).",
                 "Check pre_edge= and post_edge=: pre_edge below the edge, post_edge above it.")  # fmt: skip
        nmu = flat / step
    else:
        step = None
        nmu = mm_
    e0 = e0_d
    if method == "half_height":
        above = nmu >= 0.5
        cross = np.flatnonzero(~above[:-1] & above[1:])
        if not cross.size:
            fail(f"{name}: the normalised trace never crosses 0.5, so no half-height E0 exists.",
                 "Pass a normalised trace (or pre_edge= and post_edge= to normalise it), or e0_method='derivative'.")  # fmt: skip
        j = int(cross[np.argmin(np.abs(ee[cross] - e0_d))])
        y0, y1 = nmu[j], nmu[j + 1]
        e0 = float(ee[j] + (0.5 - y0) * (ee[j + 1] - ee[j]) / (y1 - y0))
    if not (ee[0] < e0 < ee[-1]):
        fail(f"{name}: E0 falls at the end of the energy range.", "Pass a trace that spans the edge.")
    wl_sel = (ee >= e0) & (ee <= e0 + _WL_WINDOW_EV)
    wl_e = wl_i = None
    if wl_sel.sum() >= 3:
        idx = np.flatnonzero(wl_sel)
        k = int(idx[np.argmax(nmu[idx])])
        if 0 < k < len(ee) - 1 and nmu[k] >= nmu[k - 1] and nmu[k] >= nmu[k + 1]:
            wl_e, wl_i = _parabolic(ee, nmu, k), float(nmu[k])
    pre_e = pre_i = None
    pre_sel = np.flatnonzero((ee >= e0 + _PRE_WINDOW_EV[0]) & (ee <= e0 + _PRE_WINDOW_EV[1]))
    if pre_sel.size >= 3:
        for k in pre_sel[np.argsort(-nmu[pre_sel])]:
            if k <= 0 or k >= len(ee) - 1 or nmu[k] < nmu[k - 1] or nmu[k] < nmu[k + 1]:
                continue
            after = (ee > ee[k]) & (ee < e0)
            before = (ee < ee[k]) & (ee >= e0 + _PRE_WINDOW_EV[0] - 5.0)
            if not after.any() or not before.any():
                continue
            if nmu[k] - nmu[after].min() >= _PRE_MIN_DIP and nmu[k] - nmu[before].min() >= _PRE_MIN_DIP:
                pre_e, pre_i = _parabolic(ee, nmu, int(k)), float(nmu[k])
                break
    return {"energy": ee, "mu": mm_, "norm": nmu, "e0": float(e0), "edge_step": step,
            "white_line": (wl_e, wl_i), "pre_edge": (pre_e, pre_i)}  # fmt: skip


def _expand_spectrum_xanes(value: Any) -> dict[str, Any]:
    from ._core import load_dataset
    from .io import Spectrum

    sp = load_dataset(value, Spectrum, "energy")
    if sp.x_unit and sp.x_unit.strip().lower() not in ("ev", "electronvolt"):
        fail(f"the spectrum's x axis is in {sp.x_unit!r}; xanes() plots photon energy in eV.",
             "Convert the energy to eV, or pass energy= and mu= arrays.")  # fmt: skip
    return {"energy": sp.x, "mu": sp.y}


def _references(value: Any) -> list[tuple[str, np.ndarray, np.ndarray, float | None]]:
    if value is None:
        return []
    if not isinstance(value, Mapping):
        fail("references must map names to (energy, mu) or (energy, mu, oxidation_state).",
             "Pass references={'Cu2O': (energy, mu, 1), 'CuO': (energy, mu, 2)}.")  # fmt: skip
    out = []
    for name, item in value.items():
        if not isinstance(name, str) or not name.strip():
            fail(f"references key {name!r} is not a name.", "Use the compound name as the key, e.g. 'Cu2O'.")
        if isinstance(item, Mapping):
            item = (item.get("energy"), item.get("mu"), item.get("oxidation_state"))
        if isinstance(item, (str, bytes)) or not isinstance(item, Sequence) or len(item) not in (2, 3):
            fail(f"references[{name!r}] must be (energy, mu) or (energy, mu, oxidation_state).",
                 f"Pass references[{name!r}] = (energy, mu, 2).")  # fmt: skip
        e = as_1d(item[0], f"references[{name!r}] energy", min_len=5)
        mu = as_1d(item[1], f"references[{name!r}] mu", min_len=5, allow_nan=True)
        same_length(**{f"references[{name!r}] energy": e, f"references[{name!r}] mu": mu})
        if np.any(np.diff(e) <= 0):
            fail(f"references[{name!r}] energy must increase strictly.", "Sort the trace by energy.")
        ox = None
        if len(item) == 3 and item[2] is not None:
            ox = as_float(item[2], f"references[{name!r}] oxidation_state", minimum=-4, maximum=9)
        out.append((name, e, mu, ox))
    return out


@matter_kind("xanes", positional=("energy", "mu"), example=_example_xanes, expand=_expand_spectrum_xanes)
def xanes(
    energy: Sequence[float],
    mu: Sequence[float],
    *,
    sample: str = "Sample",
    references: Mapping[str, Any] | None = None,
    edge: str | None = None,
    e0_method: str = "derivative",
    pre_edge: tuple[float, float] | None = None,
    post_edge: tuple[float, float] | None = None,
    e0: float | None = None,
    xlim: tuple[float, float] | None = None,
    title: str | None = None,
    height_mm: float = 62.0,
) -> Any:
    """XANES: normalised absorption μ(E) of ``sample`` with reference compounds.

    ``references`` maps a name to ``(energy, mu)`` or ``(energy, mu, formal oxidation
    state)``. Traces are taken as normalised unless ``pre_edge`` and ``post_edge`` (eV
    ranges) are given; then each is normalised by a pre-edge line and a post-edge line,
    the edge step taken between them at E0. E0 is the maximum of dμ/dE (3-point smoothed,
    parabolic vertex; ``e0_method="derivative"``) or where normalised μ crosses 0.5
    (``"half_height"``). The white line is the maximum of normalised μ within 30 eV above
    E0; a pre-edge peak is a local maximum 3–20 eV below E0 standing 0.02 above the dips
    on both sides. The edge shift of the sample against each reference is computed and,
    with two or more references of distinct oxidation state, the sample's oxidation state
    by a linear (least-squares) fit of oxidation state against E0. A typed ``e0`` is kept
    as a supplied fact and flagged beyond 0.5 eV.
    """
    e_s = as_1d(energy, "energy", min_len=5)
    mu_s = as_1d(mu, "mu", min_len=5, allow_nan=True)
    same_length(energy=e_s, mu=mu_s)
    if np.any(np.diff(e_s) <= 0):
        fail("energy must increase strictly.", "Sort the trace by energy and drop repeated points.")
    if e_s[0] <= 0:
        fail("energy must be positive photon energies in eV.", "Pass energy= in eV.")
    sample = _text_arg(sample, "sample")
    method = one_of(e0_method, "e0_method", _E0_METHODS)
    if edge is not None:
        edge = _text_arg(edge, "edge")
    if title is not None:
        _text_arg(title, "title")
    height = as_float(height_mm, "height_mm", positive=True)
    refs = _references(references)
    if sample in {r[0] for r in refs}:
        fail(f"sample={sample!r} is also a reference name.", "Give the sample and each reference distinct names.")
    if (pre_edge is None) != (post_edge is None):
        fail("pre_edge= and post_edge= go together (both ranges normalise a raw trace).",
             "Pass both ranges in eV, e.g. pre_edge=(8850, 8960), post_edge=(9050, 9250), or neither for normalised input.")  # fmt: skip
    norm = None
    if pre_edge is not None and post_edge is not None:
        norm = (as_range(pre_edge, "pre_edge"), as_range(post_edge, "post_edge"))
        if norm[0][1] >= norm[1][0]:
            fail("pre_edge must lie below post_edge.", "Pass pre_edge below the edge and post_edge above it.")

    traces = [(sample, e_s, mu_s, None)] + refs
    meas = {name: _measure_xanes(e, y, method, norm, name) for name, e, y, _ in traces}
    oxs = {name: ox for name, _e, _y, ox in refs if ox is not None}
    issues: list[dict[str, Any]] = []
    if norm is None:
        for name, me in meas.items():
            tail = me["norm"][me["energy"] >= me["e0"] + _WL_WINDOW_EV]
            if tail.size >= 3 and not (0.7 <= float(np.median(tail)) <= 1.3):
                issues.append({
                    "rule": "matter_not_normalised", "severity": "warning", "blocks_ship": False,
                    "message": f"{name}: the post-edge level is {float(np.median(tail)):.3g}, not about 1, so the trace looks un-normalised.",
                    "fix_hint": "Pass pre_edge= and post_edge= (eV ranges) to normalise raw μ(E), or pass normalised traces.",
                })  # fmt: skip

    # ---- facts ------------------------------------------------------------------------
    how = _E0_TEXT[method]
    fact_list: list[Fact] = []
    for name, _e, _y, ox in traces:
        me = meas[name]
        fact_list.append(Fact("e0", round(me["e0"], 2), "eV", item=name, method=how,
                              text=f"E0 of {name}: {me['e0']:.2f} eV ({how})"))  # fmt: skip
        wl_e, wl_i = me["white_line"]
        if wl_e is not None and wl_i is not None:
            fact_list.append(Fact("white_line_energy", round(wl_e, 2), "eV", item=name,
                                  text=f"White line of {name} at {wl_e:.2f} eV, normalised intensity {wl_i:.2f}"))  # fmt: skip
            fact_list.append(Fact("white_line_intensity", round(wl_i, 3), item=name, method="normalised μ at the white line"))
        pre_e, pre_i = me["pre_edge"]
        if pre_e is not None and pre_i is not None:
            fact_list.append(Fact("pre_edge_energy", round(pre_e, 2), "eV", item=name,
                                  text=f"Pre-edge peak of {name} at {pre_e:.2f} eV ({_fmt(pre_e - me['e0'], 1)} eV from E0), normalised intensity {pre_i:.3f}"))  # fmt: skip
    e0_s = meas[sample]["e0"]
    shifts = {}
    for name, *_ in refs:
        d = e0_s - meas[name]["e0"]
        shifts[name] = d
        fact_list.append(Fact("edge_shift", round(d, 2), "eV", item=f"{sample} relative to {name}", method=how,
                              text=f"Edge shift of {sample} relative to {name}: {_signed(d)} eV (E0 by {how})"))  # fmt: skip
    ox_est = None
    if len({v for v in oxs.values()}) >= 2:
        xs = np.array([meas[n]["e0"] for n in oxs])
        ys = np.array(list(oxs.values()))
        if np.ptp(xs) > 0:
            slope, icpt = np.polyfit(xs, ys, 1)
            ox_est = float(slope * e0_s + icpt)
            inside = xs.min() <= e0_s <= xs.max()
            ref_txt = ", ".join(f"{n} ({_ox_text(v)})" for n, v in oxs.items())
            fit_word = "line through" if len(oxs) == 2 else "least-squares line through"
            caveat = ("a linear interpolation of E0 between the references; edge position is assumed linear in oxidation state"
                      + ("" if inside else ", and the sample lies outside the references, so this is an extrapolation"))  # fmt: skip
            fact_list.append(Fact("oxidation_state", round(ox_est, 2), item=sample, method=caveat,
                                  text=f"Oxidation state of {sample}: {_ox_text(round(ox_est, 2))} from the E0 {fit_word} {ref_txt} ({caveat})"))  # fmt: skip
    if e0 is not None:
        twin = next(f for f in fact_list if f.quantity == "e0" and f.item == sample)
        supplied, issue = check_supplied(twin, as_float(e0, "e0", positive=True), rel_tol=0.0, abs_tol=_E0_ABS_TOL_EV)
        fact_list.append(supplied)
        if issue is not None:
            issues.append(issue)

    e0_all = [me["e0"] for me in meas.values()]
    lo_d = max(min(float(me["energy"][0]) for me in meas.values()), min(e0_all) - 20.0)
    hi_d = min(max(float(me["energy"][-1]) for me in meas.values()), max(e0_all) + 50.0)
    x_lo, x_hi = as_range(xlim, "xlim") if xlim is not None else (lo_d, hi_d)

    # ---- drawing ----------------------------------------------------------------------
    def _draw(ax: Axes, m: MatterCtx) -> None:
        clean_axes(ax, m, grid_x=False, grid_y=False)
        narrow = m.width_em < _NARROW_EM
        cols = {sample: m.accent(0)}
        styles: dict[str, tuple[Any, str]] = {sample: ("-", "")}
        # Every distinct colour the theme offers first; past that, the colours repeat with a
        # line style (dashed, dotted, dash-dot), which the key names.
        series = list(dict.fromkeys([*(m.theme.series_colors or ()), *(m.theme.accent_colors or ())]))
        others = [c for c in series if c.lower() != str(cols[sample]).lower()] or list(series)
        for i, (name, *_r) in enumerate(refs):
            cols[name] = others[i % len(others)]
            styles[name] = _LINE_STYLES[(i // len(others)) % len(_LINE_STYLES)]
        curves = []
        tops = []
        for me in meas.values():
            sel = (me["energy"] >= x_lo) & (me["energy"] <= x_hi)
            curves.append((me["energy"][sel], me["norm"][sel]))
            if sel.any():
                tops.append(float(np.nanmax(me["norm"][sel])))
        y_top = max(tops, default=1.0)
        y_lo = min(-0.04, min((float(np.nanmin(c[1])) for c in curves if c[1].size), default=0.0) - 0.04)
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(y_lo, y_top * 1.06)
        ax.set_xlabel("Energy (eV)" if not edge or narrow else f"Energy (eV), {edge}", fontsize=m.label_pt)
        ax.set_ylabel("Normalised μ(E)", fontsize=m.label_pt)
        m.refit(ax)

        ax.axvline(e0_s, color=m.theme.muted, lw=m.lw(0.7), ls=(0, (3, 2)), zorder=1)
        for name in [r[0] for r in refs] + [sample]:
            me = meas[name]
            (ex, ey) = curves[list(meas).index(name)]
            bold = name == sample
            ax.plot(ex, ey, color=cols[name], lw=m.lw(1.6 if bold else 1.0), ls=styles[name][0], zorder=4 if bold else 3)
            y0 = float(np.interp(me["e0"], me["energy"], me["norm"]))
            if x_lo <= me["e0"] <= x_hi:
                ax.plot([me["e0"]], [y0], "o", ms=m.ms(4.2 if bold else 3.4), color=cols[name],
                        mec=m.theme.background, mew=m.lw(0.5), zorder=5)  # fmt: skip
        entries = []
        for name in [sample] + [r[0] for r in refs]:
            ox = oxs.get(name)
            text = name + (f" ({_ox_text(ox)})" if ox is not None else "") + f": {meas[name]['e0']:.1f} eV"
            if styles[name][1]:
                text += f", {styles[name][1]}"
            entries.append((m.chem(text), m.ctx.text_color(cols[name]), "bold" if name == sample else "normal"))
        _corner_key(ax, m, entries, curves)

    norm_txt = (f"normalised here: pre-edge line {norm[0][0]:g}–{norm[0][1]:g} eV, post-edge line "
                f"{norm[1][0]:g}–{norm[1][1]:g} eV, edge step at E0" if norm else "normalised μ(E) as supplied")  # fmt: skip
    note = (f"{edge + '; ' if edge else ''}{norm_txt}; dots: E0 ({how}); dashed: E0 of {sample}; "
            f"key: name (formal oxidation state): E0; {sample} thick")  # fmt: skip
    data = {
        "traces": {n: {k: v for k, v in me.items()} for n, me in meas.items()},
        "sample": sample,
        "references": [r[0] for r in refs],
        "oxidation_states": oxs,
        "e0_method": method,
        "normalisation": {"pre_edge": norm[0], "post_edge": norm[1]} if norm else None,
        "edge_shift": shifts,
        "oxidation_state": ox_est,
        "edge": edge,
        "xlim": (x_lo, x_hi),
    }
    return matter_panel(
        "xanes",
        _draw,
        title=title or (f"{edge} XANES" if edge else "XANES"),
        label="Normalised absorption",
        height_mm=height,
        describe=f"XANES of {sample}" + (f" with {len(refs)} reference{'s' if len(refs) != 1 else ''}" if refs else "")
        + (f" ({edge})" if edge else ""),
        facts=fact_list,
        measure_note=note,
        data=data,
        issues=issues,
    )


#: Line styles for references once the theme's colours run out: (Matplotlib style, key word).
_LINE_STYLES: tuple[tuple[Any, str], ...] = (
    ("-", ""), ((0, (4.0, 2.0)), "dashed"), ((0, (1.0, 1.5)), "dotted"), ((0, (5.0, 1.5, 1.0, 1.5)), "dash-dot"),
)


def _corner_key(ax: Axes, m: MatterCtx, entries: Sequence[tuple[str, str, str]],
                curves: Sequence[tuple[np.ndarray, np.ndarray]]) -> None:  # fmt: skip
    """Coloured key lines in the first plot corner no curve enters (lower right, upper
    left, upper right, lower left); failing all four, the top grows to clear the upper left."""
    w_mm, h_mm = m.axes_mm(ax)
    line = m.annot_pt * PT_TO_MM * 1.3
    kw = max(m.text_mm(t, m.annot_pt, wt) for t, _c, wt in entries) + 0.4
    kh = line * len(entries)
    pad = 1.0

    def _box(corner: str) -> tuple[float, float, float, float]:
        fx0 = pad / w_mm if "left" in corner else 1.0 - (kw + pad) / w_mm
        fy1 = 1.0 - 0.6 / h_mm if "upper" in corner else (pad + kh) / h_mm
        return fx0, fy1 - kh / h_mm, fx0 + kw / w_mm, fy1

    def _clear(box: tuple[float, float, float, float]) -> bool:
        (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
        bx0, bx1 = x0 + box[0] * (x1 - x0), x0 + box[2] * (x1 - x0)
        by0, by1 = y0 + box[1] * (y1 - y0), y0 + box[3] * (y1 - y0)
        gx, gy = 0.6 / w_mm * (x1 - x0), 0.6 / h_mm * (y1 - y0)
        for cx, cy in curves:
            sel = (cx >= bx0 - gx) & (cx <= bx1 + gx)
            if sel.any() and np.any((cy[sel] >= by0 - gy) & (cy[sel] <= by1 + gy)):
                return False
        return True

    chosen = None
    if kw + 2 * pad < w_mm and kh + 1.5 < h_mm:
        for corner in ("lower right", "upper left", "upper right", "lower left"):
            if _clear(_box(corner)):
                chosen = _box(corner)
                break
    if chosen is None:
        # Raise the top so the key sits above every curve in its x span.
        y0, y1 = ax.get_ylim()
        box = _box("upper left")
        x0, x1 = ax.get_xlim()
        bx1 = x0 + box[2] * (x1 - x0)
        peak = max((float(np.nanmax(cy[cx <= bx1])) for cx, cy in curves if np.any(cx <= bx1)), default=y1)
        frac = min((kh + 1.6) / h_mm, 0.6)
        ax.set_ylim(y0, max(y1, (peak - frac * y0) / (1.0 - frac)))
        chosen = box
    fx0, _fy0, _fx1, fy1 = chosen
    for i, (text, col, weight) in enumerate(entries):
        ax.text(fx0, fy1 - i * line / h_mm, text, transform=ax.transAxes, ha="left", va="top",
                fontsize=m.annot_pt, fontweight=weight, color=col, zorder=7)  # fmt: skip


# --------------------------------------------------------------------------- #
# EXAFS
# --------------------------------------------------------------------------- #


def _window(k: np.ndarray, kmin: float, kmax: float, dk: float) -> np.ndarray:
    """Hanning-sill window: 0 outside kmin–kmax, sin² rise over the first dk, cos² fall over the last dk."""
    w = np.zeros_like(k)
    d = max(min(dk, 0.5 * (kmax - kmin)), 1e-9)
    up = (k >= kmin) & (k < kmin + d)
    flat = (k >= kmin + d) & (k <= kmax - d)
    down = (k > kmax - d) & (k <= kmax)
    w[up] = np.sin(0.5 * math.pi * (k[up] - kmin) / d) ** 2
    w[flat] = 1.0
    w[down] = np.cos(0.5 * math.pi * (k[down] - (kmax - d)) / d) ** 2
    return w


def _ft(k: np.ndarray, chi: np.ndarray, kw: int, kmin: float, kmax: float, dk: float) -> tuple[np.ndarray, np.ndarray]:
    """χ(R) = (δk/√π) Σ kⁿ χ(k) w(k) e^(2ikR) on a 0.05 Å⁻¹ grid zero-padded to 2048 points."""
    kg = np.arange(0.0, kmax + 0.5 * _KSTEP, _KSTEP)
    ok = np.isfinite(chi)
    cg = np.interp(kg, k[ok], chi[ok], left=0.0, right=0.0)
    buf = np.zeros(_NFFT, dtype=complex)
    buf[: kg.size] = cg * kg**kw * _window(kg, kmin, kmax, dk)
    out = (_KSTEP / math.sqrt(math.pi)) * np.fft.ifft(buf)[: _NFFT // 2] * _NFFT
    r = math.pi / (_KSTEP * _NFFT) * np.arange(_NFFT // 2)
    return r, out


def _r_peaks(r: np.ndarray, mag: np.ndarray, r_hi: float) -> list[tuple[float, float]]:
    """Local maxima of |χ(R)| between 1 Å and ``r_hi`` holding ≥ 20% of the largest, by height (≤ 3)."""
    sel = np.flatnonzero((r >= _PEAK_MIN_R) & (r <= r_hi))
    if sel.size < 3:
        return []
    top = float(mag[sel].max())
    found = []
    for i in sel[1:-1]:
        if mag[i] >= mag[i - 1] and mag[i] > mag[i + 1] and mag[i] >= _PEAK_MIN_FRAC * top:
            found.append((_parabolic(r, mag, int(i)), float(mag[i])))
    return sorted(found, key=lambda p: -p[1])[:3]


def _exafs_model(k: np.ndarray, shells: Sequence[tuple[float, float, float]], phase_a: float) -> np.ndarray:
    """Synthetic χ(k): Σ N f(k)/(kR²) e^(−2k²σ²) e^(−2R/λ) sin(2k(R − a) + 0.3), λ = 8 Å,
    f(k) a smooth backscattering envelope; ``a`` is the phase-shift length in Å."""
    f = 0.9 * np.exp(-(((k - 5.5) / 6.5) ** 2)) + 0.15
    out = np.zeros_like(k)
    for n, r, s2 in shells:
        out += n * f / (k * r**2) * np.exp(-2 * k**2 * s2) * math.exp(-2 * r / 8.0) * np.sin(2 * k * (r - phase_a) + 0.3)
    return out


#: The synthetic example: Cu–O (4 at 1.95 Å) and Cu–Cu (4 at 2.90 Å), phase-shift length 0.35 Å.
_SYN_SHELLS = (("Cu–O", 4.0, 1.95, 0.0035), ("Cu–Cu", 4.0, 2.90, 0.0080))
_SYN_PHASE_A = 0.35


def _example_exafs() -> dict[str, Any]:
    """Synthetic Cu K-edge χ(k) of a CuO-like solid: Cu–O (N = 4, R = 1.95 Å, σ² = 0.0035 Å²)
    and Cu–Cu (N = 4, R = 2.90 Å, σ² = 0.008 Å²) built with a 0.35 Å phase-shift length, so the
    uncorrected Cu–O peak sits near 1.60 Å; noise σ = 0.004. The fit is the same model with
    the fitted parameters below."""
    k = np.round(np.arange(1.0, 14.0 + 1e-9, 0.05), 3)
    data = _exafs_model(k, [(n, r, s) for _p, n, r, s in _SYN_SHELLS], _SYN_PHASE_A)
    data = data + np.random.default_rng(17).normal(0.0, 0.004, k.size)
    fitted = (("Cu–O", 4.1, 1.952, 0.0037), ("Cu–Cu", 3.8, 2.905, 0.0078))
    fit = _exafs_model(k, [(n, r, s) for _p, n, r, s in fitted], _SYN_PHASE_A)
    return {
        "x": k.tolist(),
        "y": np.round(data, 5).tolist(),
        "space": "r",
        "k_weight": 2,
        "k_window": (3.0, 12.0),
        "fit": np.round(fit, 5).tolist(),
        "fit_window": (1.0, 3.2),
        "shells": [{"path": p, "n": n, "r": r, "sigma2": s} for p, n, r, s in fitted],
        "peaks": [(1.6, "Cu–O"), (2.55, "Cu–Cu")],
        "r_factor": 0.0035,
        "edge": "Cu K-edge",
        "title": "Four O neighbours at 1.95 Å and a Cu shell at 2.9 Å",
    }


def _shells(value: Any) -> list[tuple[str, float, float, float]]:
    if value is None:
        return []
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        fail("shells must be a list of {'path', 'n', 'r', 'sigma2'} entries.",
             "Pass shells=[{'path': 'Cu–O', 'n': 4.1, 'r': 1.95, 'sigma2': 0.0037}].")  # fmt: skip
    out = []
    for i, sh in enumerate(value):
        if isinstance(sh, Mapping):
            extra = set(sh) - {"path", "n", "r", "sigma2"}
            if extra:
                fail(f"shells[{i}] has unknown key(s) {sorted(extra)}.", "Use the keys path, n, r and sigma2.")
            sh = (sh.get("path"), sh.get("n"), sh.get("r"), sh.get("sigma2"))
        if isinstance(sh, (str, bytes)) or not isinstance(sh, Sequence) or len(sh) != 4:
            fail(f"shells[{i}] must be (path, N, R, σ²).", "Pass shells=[('Cu–O', 4.1, 1.95, 0.0037)].")
        out.append((_text_arg(sh[0], f"shells[{i}] path"), as_float(sh[1], f"shells[{i}] n", minimum=0),
                    as_float(sh[2], f"shells[{i}] r", positive=True), as_float(sh[3], f"shells[{i}] sigma2", minimum=-0.01)))  # fmt: skip
    return out


@matter_kind("exafs", positional=("x", "y"), example=_example_exafs)
def exafs(
    x: Sequence[float],
    y: Sequence[float],
    *,
    x_kind: str = "k",
    space: str = "r",
    k_weight: int = 2,
    k_window: tuple[float, float] | None = None,
    dk: float = 1.0,
    fit: Sequence[float] | None = None,
    fit_window: tuple[float, float] | None = None,
    shells: Sequence[Any] | None = None,
    r_factor: float | None = None,
    phase_corrected: bool = False,
    peaks: Sequence[tuple[float, str]] = (),
    r_max: float = 6.0,
    edge: str | None = None,
    title: str | None = None,
    height_mm: float = 60.0,
) -> Any:
    """EXAFS in k-space (``space="k"``: kⁿχ(k) against k) or R-space (``space="r"``: |χ(R)|).

    ``x_kind="k"``: ``x`` is k (Å⁻¹) and ``y`` the unweighted χ(k); for R-space the panel
    transforms kⁿχ(k) (n = ``k_weight``) over ``k_window`` with Hanning sills of ``dk``
    (χ(R) = (δk/√π) Σ kⁿχ(k)w(k)e^(2ikR), δk = 0.05 Å⁻¹, 2048 points). ``x_kind="r"``: ``x``
    is R (Å) and ``y`` an already transformed |χ(R)| (R-space only). ``fit`` is the model on
    the same grid; its R-factor Σ|data − fit|²/Σ|data|² is computed over ``fit_window`` (R
    space; real and imaginary parts when the panel transforms, magnitudes otherwise) or
    ``k_window`` (k space). ``shells`` are the fit's path parameters (N, R, σ²), stated as
    supplied; a typed ``r_factor`` is checked against the computed one (10% or 0.005).
    Main R-space peaks are local maxima of |χ(R)| above 1 Å holding ≥ 20% of the largest;
    ``peaks`` names them ``[(R, "Cu–O"), ...]`` (R space only; default: their positions).
    ``phase_corrected=False`` (the default) labels R as R + ΔR: uncorrected peaks read short.
    """
    xs = as_1d(x, "x", min_len=8)
    ys = as_1d(y, "y", min_len=8, allow_nan=True)
    fs = as_1d(fit, "fit", min_len=8, allow_nan=True) if fit is not None else None
    same_length(x=xs, y=ys, fit=fs)
    if np.any(np.diff(xs) <= 0):
        fail("x must increase strictly.", "Sort the data by k (or R) and drop repeated points.")
    xk = one_of(x_kind, "x_kind", ("k", "r"))
    sp = one_of(space, "space", ("k", "r"))
    if xk == "r" and sp == "k":
        fail("space='k' needs χ(k) (x_kind='k'); an R-space |χ(R)| cannot be transformed back.",
             "Pass k and χ(k) with x_kind='k', or plot space='r'.")  # fmt: skip
    if xs[0] < 0:
        fail(f"x starts at {xs[0]:g}; k and R are non-negative.", "Pass k in Å⁻¹ (or R in Å) from 0 upwards.")
    if isinstance(k_weight, bool) or not isinstance(k_weight, (int, np.integer)) or not 0 <= int(k_weight) <= 3:
        fail(f"k_weight={k_weight!r} must be 0, 1, 2 or 3.", "Pass k_weight=2 (or 1, 3).")
    kw = int(k_weight)
    if not isinstance(phase_corrected, (bool, np.bool_)):
        fail("phase_corrected must be True or False.", "Pass phase_corrected=True only when R was phase-corrected.")
    dk_v = as_float(dk, "dk", minimum=0.0)
    rmax = as_float(r_max, "r_max", positive=True)
    if edge is not None:
        edge = _text_arg(edge, "edge")
    if title is not None:
        _text_arg(title, "title")
    height = as_float(height_mm, "height_mm", positive=True)
    shell_list = _shells(shells)
    if (shell_list or r_factor is not None) and fs is None:
        fail("shells= and r_factor= describe a fit; pass fit= too.", "Pass fit= (the model on the same grid), or drop shells= and r_factor=.")
    x_rng = (float(xs[0]), float(xs[-1]))
    kwin = None
    if xk == "k":
        kwin = as_range(k_window, "k_window") if k_window is not None else (max(x_rng[0], 2.0), x_rng[1])
        if kwin[0] < x_rng[0] - 1e-9 or kwin[1] > x_rng[1] + 1e-9:
            fail(f"k_window={kwin} reaches outside the data ({x_rng[0]:g}–{x_rng[1]:g} Å⁻¹).",
                 f"Pass k_window inside {x_rng[0]:g}–{x_rng[1]:g} Å⁻¹.")  # fmt: skip
        if kwin[1] - kwin[0] < 2.0:
            fail(f"k_window={kwin} spans less than 2 Å⁻¹.", "Use a wider window, e.g. k_window=(3, 12).")
    elif k_window is not None:
        kwin = as_range(k_window, "k_window")  # stated only: the caller's transform window
    rwin = as_range(fit_window, "fit_window") if fit_window is not None else None
    if sp == "r" and fs is not None and rwin is None:
        fail("an R-space fit needs its fit_window (the R range fitted).", "Pass fit_window=(1.0, 3.2) in Å.")

    # ---- transforms and measures ---------------------------------------------------------
    r_grid = mag = mag_fit = None
    cplx = cplx_fit = None
    if sp == "r":
        if xk == "k" and kwin is not None:
            r_grid, cplx = _ft(xs, ys, kw, kwin[0], kwin[1], dk_v)
            mag = np.abs(cplx)
            if fs is not None:
                _, cplx_fit = _ft(xs, fs, kw, kwin[0], kwin[1], dk_v)
                mag_fit = np.abs(cplx_fit)
        else:
            if np.nanmin(ys) < 0:
                fail("|χ(R)| cannot be negative.", "Pass the magnitude of the transform, or χ(k) with x_kind='k'.")
            r_grid, mag, mag_fit = xs, ys, fs
        sel_r = r_grid <= rmax
        if sel_r.sum() < 4:
            fail(f"r_max={rmax:g} Å leaves too few R points.", "Pass r_max= of a few Å (6 by default).")
        if rwin is not None and (rwin[1] > float(r_grid[sel_r][-1]) + 1e-9):
            fail(f"fit_window={rwin} reaches beyond r_max={rmax:g} Å.", "Pass a fit window inside the plotted R range.")
    fact_list: list[Fact] = []
    issues: list[dict[str, Any]] = []
    w_txt = f"k^{{{kw}}}" if kw else "un"
    if xk == "k" and kwin is not None:
        fact_list.append(Fact("k_range", f"{x_rng[0]:.1f}–{x_rng[1]:.1f} Å^-1",
                              text=f"k range: data {x_rng[0]:.1f}–{x_rng[1]:.1f} Å^-1; transform window {kwin[0]:.1f}–{kwin[1]:.1f} Å^-1 (Hanning sills dk = {dk_v:g} Å^-1), {w_txt}-weighted"))  # fmt: skip
    elif kwin is not None:
        fact_list.append(Fact("k_range", f"{kwin[0]:.1f}–{kwin[1]:.1f} Å^-1", provenance="supplied",
                              text=f"Transform window {kwin[0]:.1f}–{kwin[1]:.1f} Å^-1, {w_txt}-weighted (as supplied)"))  # fmt: skip
    peak_list: list[tuple[float, float]] = []
    corr = "phase-corrected" if phase_corrected else "not phase-corrected"
    if sp == "r" and r_grid is not None and mag is not None:
        r_hi = float(r_grid[r_grid <= rmax][-1])
        fact_list.append(Fact("r_range", f"0–{r_hi:.1f} Å",
                              text=f"R range shown: 0–{r_hi:.1f} Å ({corr})" + (f"; fit window {rwin[0]:.2f}–{rwin[1]:.2f} Å" if rwin else "")))  # fmt: skip
        peak_list = _r_peaks(r_grid, mag, r_hi)
        for i, (pr, ph) in enumerate(sorted(peak_list)):
            fact_list.append(Fact("r_peak", round(pr, 3), "Å", item=f"peak {i + 1}",
                                  method=f"local maximum of |χ(R)|, {corr}",
                                  text=f"R-space peak {i + 1} at {pr:.2f} Å (|χ(R)| = {ph:.3g}; {corr}"
                                  + ("" if phase_corrected else ", so it sits short of the bond length") + ")"))  # fmt: skip
    r_fac = None
    if fs is not None:
        if sp == "r" and rwin is not None and r_grid is not None:
            sel = (r_grid >= rwin[0]) & (r_grid <= rwin[1])
            if sel.sum() < 3:
                fail(f"fit_window={rwin} holds fewer than three R points.", "Widen fit_window=.")
            if cplx is not None and cplx_fit is not None:
                num = float(np.sum(np.abs(cplx[sel] - cplx_fit[sel]) ** 2))
                den = float(np.sum(np.abs(cplx[sel]) ** 2))
                how = f"Σ|χd(R) − χf(R)|²/Σ|χd(R)|², real and imaginary parts, R = {rwin[0]:g}–{rwin[1]:g} Å"
            else:
                ok = np.isfinite(mag[sel]) & np.isfinite(mag_fit[sel])  # type: ignore[index]
                num = float(np.sum((mag[sel][ok] - mag_fit[sel][ok]) ** 2))  # type: ignore[index]
                den = float(np.sum(mag[sel][ok] ** 2))  # type: ignore[index]
                how = f"Σ(|χd| − |χf|)²/Σ|χd|² from magnitudes only, R = {rwin[0]:g}–{rwin[1]:g} Å"
        else:
            assert kwin is not None
            sel = (xs >= kwin[0]) & (xs <= kwin[1]) & np.isfinite(ys) & np.isfinite(fs)
            wk = xs[sel] ** kw
            num = float(np.sum((wk * (ys[sel] - fs[sel])) ** 2))
            den = float(np.sum((wk * ys[sel]) ** 2))
            how = f"Σ(kⁿ(χd − χf))²/Σ(kⁿχd)², n = {kw}, k = {kwin[0]:g}–{kwin[1]:g} Å^-1"
        if den <= 0:
            fail("the data are zero over the fit window, so no R-factor exists.", "Check fit_window= and the data.")
        r_fac = num / den
        r_fact = Fact("exafs_r_factor", round(r_fac, 4), method=how)
        fact_list.append(r_fact)
        if r_factor is not None:
            supplied, issue = check_supplied(r_fact, as_float(r_factor, "r_factor", minimum=0.0),
                                             rel_tol=_R_FACTOR_REL_TOL, abs_tol=_R_FACTOR_ABS_TOL)  # fmt: skip
            fact_list.append(supplied)
            if issue is not None:
                issues.append(issue)
        for path, n, r, s2 in shell_list:
            src = "from the caller's fit"
            fact_list.append(Fact("coordination_number", n, item=path, method=src, provenance="supplied"))
            fact_list.append(Fact("path_length", r, "Å", item=path, method=src + ("" if phase_corrected else "; a bond distance, unlike the uncorrected peak positions"),
                                  provenance="supplied"))  # fmt: skip
            fact_list.append(Fact("sigma2", s2, "Å^2", item=path, method=src, provenance="supplied"))
    x_span = (0.0, float(r_grid[r_grid <= rmax][-1])) if sp == "r" and r_grid is not None else x_rng
    tag_list = as_pairs(peaks, "peaks", second=str, within=x_span) if sp == "r" else []
    if not tag_list and sp == "r":
        tag_list = [(p, f"{p:.2f} Å") for p, _h in sorted(peak_list)]

    # ---- drawing ------------------------------------------------------------------------
    def _draw(ax: Axes, m: MatterCtx) -> None:
        clean_axes(ax, m, grid_x=False, grid_y=False)
        ink, fit_col = m.theme.ink, m.accent(1)
        if sp == "r" and r_grid is not None and mag is not None:
            sel = r_grid <= rmax
            xd, yd = r_grid[sel], mag[sel]
            yf = mag_fit[sel] if mag_fit is not None else None
            shade = rwin
            xlab = "R (Å)" if phase_corrected else "R + ΔR (Å)"
            ylab = f"|χ(R)| (Å^-{kw + 1})"
            y_lo = 0.0
        else:
            xd, yd = xs, ys * xs**kw
            yf = fs * xs**kw if fs is not None else None
            shade = kwin
            xlab = "k (Å^-1)"
            ylab = f"k^{kw}χ(k) (Å^-{kw})" if kw else "χ(k)"
            y_lo = None
        curves = [yd] + ([yf] if yf is not None else [])
        hi = max(float(np.nanmax(c)) for c in curves)
        lo = min(float(np.nanmin(c)) for c in curves)
        span = max(hi - lo, 1e-12)
        ax.set_xlim(float(xd[0]) if sp == "k" else 0.0, float(xd[-1]))
        y0 = y_lo if y_lo is not None else lo - 0.06 * span
        ax.set_ylim(y0, hi + 0.12 * span)
        ax.set_xlabel(m.chem(xlab), fontsize=m.label_pt)
        ax.set_ylabel(m.chem(ylab), fontsize=m.label_pt)
        m.refit(ax)
        if shade is not None:
            ax.axvspan(shade[0], shade[1], facecolor=m.theme.grid, edgecolor="none", alpha=0.55 if not m.dark else 0.35, zorder=1)
        if sp == "k":
            ax.axhline(0.0, color=m.theme.axis, lw=m.lw(0.6), zorder=2)
        ax.plot(xd, yd, color=ink, lw=m.lw(1.2), zorder=4)
        if yf is not None:
            ax.plot(xd, yf, color=fit_col, lw=m.lw(1.2), ls=(0, (4, 2)), zorder=5)
        y_top = hi + 0.12 * span
        if tag_list:
            tags = [_Tag(p, t, ink) for p, t in tag_list]
            for _ in range(TAG_FIT_ROUNDS):
                placed, reach = _place_tags(ax, m, xd, curves, tags, (y0, y_top), ax.get_xlim())
                if reach <= y_top - 0.01 * span:
                    break
                y_top = reach + 0.04 * span
            for pl in placed:
                ax.text(pl.tag.pos, pl.y0, m.chem(pl.tag.text), ha="center", va="bottom",
                        rotation=90 if pl.vertical else 0, fontsize=m.annot_pt, fontweight="bold",
                        color=m.ctx.text_color(pl.tag.colour), zorder=6)  # fmt: skip
        ax.set_ylim(y0, y_top)

    parts = [edge] if edge else []
    if sp == "r":
        src = (f"FT of k^{kw}χ(k), {kwin[0]:g}–{kwin[1]:g} Å^-1, Hanning sills dk = {dk_v:g} Å^-1" if xk == "k" and kwin
               else "|χ(R)| as supplied")  # fmt: skip
        parts.append(src)
        parts.append("phase-corrected R" if phase_corrected else "R not phase-corrected (peaks sit about 0.3–0.5 Å short of bond lengths)")
        if fs is not None:
            parts.append(f"data (solid), fit (dashed); shaded: fit window {rwin[0]:g}–{rwin[1]:g} Å" if rwin else "data (solid), fit (dashed)")
    else:
        parts.append(f"k^{{{kw}}}-weighted" if kw else "unweighted")
        parts.append(f"shaded: transform window {kwin[0]:g}–{kwin[1]:g} Å^-1" if kwin else "")
        if fs is not None:
            parts.append("data (solid), fit (dashed)")
    if r_fac is not None:
        parts.append(f"R-factor {r_fac:.3f}")
    data = {
        "space": sp,
        "x_kind": xk,
        "k": xs if xk == "k" else None,
        "chi": ys if xk == "k" else None,
        "fit": fs,
        "k_weight": kw,
        "k_window": kwin,
        "dk": dk_v,
        "r": r_grid,
        "chi_r_mag": mag,
        "chi_r_fit_mag": mag_fit,
        "fit_window": rwin,
        "r_peaks": peak_list,
        "r_factor": r_fac,
        "shells": shell_list,
        "phase_corrected": bool(phase_corrected),
        "edge": edge,
    }
    head = "EXAFS, R space" if sp == "r" else "EXAFS, k space"
    return matter_panel(
        "exafs",
        _draw,
        title=title or (f"{edge} {head}" if edge else head),
        label="|χ(R)|" if sp == "r" else f"k^{kw}χ(k)" if kw else "χ(k)",
        unit=f"Å^-{kw + 1}" if sp == "r" else (f"Å^-{kw}" if kw else None),
        height_mm=height,
        describe=f"{head} ({'with fit' if fs is not None else 'data only'})" + (f", {edge}" if edge else ""),
        facts=fact_list,
        measure_note="; ".join(p for p in parts if p),
        data=data,
        issues=issues,
    )
