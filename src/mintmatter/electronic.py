"""Electronic structure: band structure with an aligned projected DOS, ``matter.band_dos``."""

from __future__ import annotations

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
    as_2d,
    as_float,
    as_pairs,
    as_range,
    check_supplied,
    fact_mismatch_issue,
    fail,
    matter_kind,
    matter_panel,
    same_length,
)
from ._style import clean_axes
from ._text import chem

__all__ = ["band_dos"]

QUANTITY_LABELS.update(
    {
        "vbm": "Valence-band maximum",
        "cbm": "Conduction-band minimum",
        "gap_type": "Gap type",
        "direct_gap": "Smallest direct gap",
        "k_path": "k-path",
        "metallic": "Metallic",
    }
)

#: A band within this of E_F (eV) still counts as touching it, not crossing.
_EF_TOL = 0.005
#: Supplied gap tolerance: 2% or 0.02 eV.
_GAP_REL, _GAP_ABS = 0.02, 0.02


def _gauss(x: np.ndarray, mu: float, sigma: float, amp: float) -> np.ndarray:
    return amp * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def _example_band_dos() -> dict[str, Any]:
    """Synthetic cubic halide-perovskite bands with a direct gap at R and its pDOS."""
    k = np.linspace(0.0, 4.0, 161)
    s2 = np.sin(np.pi * k) ** 2
    vb1 = -1.6 * (1.0 - np.exp(-(((k - 3.0) / 0.7) ** 2))) - 0.15 * s2
    vb2 = -0.95 - 0.6 * np.sin(np.pi * k / 2.0) ** 2
    vb3 = -1.65 - 0.5 * np.cos(np.pi * k / 1.4) ** 2
    vb4 = -2.4 - 0.4 * np.cos(np.pi * k / 0.9) ** 2
    cb1 = 1.73 + 1.4 * (1.0 - np.exp(-(((k - 3.0) / 0.6) ** 2))) + 0.1 * s2
    cb2 = 2.7 + 0.5 * np.cos(np.pi * k / 1.1) ** 2
    cb3 = 3.3 + 0.4 * np.sin(np.pi * k / 0.85) ** 2
    e = np.linspace(-3.3, 4.4, 155)
    i5p = np.where(e < 0.02, _gauss(e, -1.65, 0.72, 1.0) + _gauss(e, -0.55, 0.42, 0.65), 0.0)
    pb6s = np.where(e < 0.02, _gauss(e, -0.45, 0.38, 0.22) + _gauss(e, -2.55, 0.45, 0.16), 0.0)
    pb6p = np.where(e > 1.7, _gauss(e, 2.75, 0.68, 0.85) + _gauss(e, 3.65, 0.45, 0.55), 0.0)
    r = lambda a: np.round(a, 4).tolist()
    return {
        "k_dist": r(k),
        "bands": [r(b) for b in (vb4, vb3, vb2, vb1, cb1, cb2, cb3)],
        "k_ticks": [(0.0, "Γ"), (1.0, "X"), (2.0, "M"), (3.0, "R"), (4.0, "Γ")],
        "dos_energy": r(e),
        "pdos": {"I 5p": r(i5p), "Pb 6s": r(pb6s), "Pb 6p": r(pb6p)},
        "ylim": (-3.3, 4.4),
        "band_gap": (3.0, 0.0, 1.73, "E_g = 1.73 eV (direct at R)"),
        "title": "A direct gap at R",
    }


@matter_kind("band_dos", positional=("k_dist", "bands"), example=_example_band_dos)
def band_dos(
    k_dist: Sequence[float],
    bands: Sequence[Sequence[float]],
    *,
    k_ticks: Sequence[tuple[float, str]] = (),
    dos_energy: Sequence[float] | None = None,
    pdos: Mapping[str, Sequence[float]] | None = None,
    fermi: float = 0.0,
    ylim: tuple[float, float] = (-3.5, 4.5),
    band_gap: tuple[float, float, float, str] | None = None,
    title: str | None = None,
    height_mm: float = 66.0,
    functional: str | None = None,
    spin: str | None = None,
) -> Any:
    """Band structure along a k-path, with an aligned projected DOS when ``pdos`` is given.

    ``bands`` is one row of energies (eV) per band over ``k_dist``; energies are shifted
    by ``fermi`` so E_F sits at 0. The gap is computed from the bands: a band running
    from below to above E_F (beyond 5 meV) makes the system metallic; otherwise the gap
    is the lowest band energy above E_F minus the highest below, direct when both lie at
    the same k (or the same labelled k-point). ``band_gap=(k, VBM, CBM, label)`` is kept
    as a supplied value and checked against it (2% or 0.02 eV), as is a "direct" /
    "indirect" claim in its label. ``functional`` (``"PBE"``, ``"HSE06"``, ``"PBE+U"``) and
    ``spin`` (``"spin-polarised"``, ``"with SOC"``) state how the bands were computed; given,
    they lead the measure line.
    """
    k = as_1d(k_dist, "k_dist", min_len=2)
    if np.any(np.diff(k) < 0) or k[-1] <= k[0]:
        fail("k_dist must be non-decreasing along the path.", "Pass cumulative distances along the k-path.")
    e_raw = as_2d(bands, "bands", min_shape=(1, 2))
    if e_raw.shape[1] != len(k) and e_raw.shape[0] == len(k):
        e_raw = e_raw.T
    if e_raw.shape[1] != len(k):
        fail(
            f"bands has {e_raw.shape[1]} energies per band, k_dist has {len(k)} points.",
            "Pass one row per band with one energy per k_dist point.",
            rule="matter_length_mismatch",
        )
    ef = as_float(fermi, "fermi")
    y_lo, y_hi = as_range(ylim, "ylim")
    height = as_float(height_mm, "height_mm", positive=True)
    span_k = float(k[-1] - k[0])
    ticks = as_pairs(k_ticks, "k_ticks", second=str, within=(float(k[0]) - 1e-6 * span_k, float(k[-1]) + 1e-6 * span_k))
    if title is not None and not isinstance(title, str):
        fail("title must be text.", "Pass title= as a string.")
    for label, val in (("functional", functional), ("spin", spin)):
        if val is not None and (not isinstance(val, str) or not val.strip()):
            fail(f"{label} must be text.", f"Pass {label}= as a string ('PBE', 'spin-polarised'), or leave it out.")
    method = [t.strip() for t in (functional, spin) if t]
    eb = e_raw - ef
    dos_e = None
    pdos_map: dict[str, np.ndarray] = {}
    if pdos is not None:
        if not isinstance(pdos, Mapping):
            fail("pdos must map orbital names to DOS arrays.", "Pass pdos={'Pb 6p': dos, ...}.")
        if dos_energy is None:
            fail("pdos needs dos_energy, the energy grid it is sampled on.", "Pass dos_energy= (eV, same frame as bands).")
        dos_e = as_1d(dos_energy, "dos_energy") - ef
        for name, vals in pdos.items():
            arr = as_1d(vals, f"pdos[{name!r}]")
            if (arr < 0).any():
                fail(f"pdos[{name!r}] has negative values.", "A density of states is >= 0.")
            pdos_map[str(name)] = arr
        same_length(dos_energy=dos_e, **{f"pdos[{n!r}]": v for n, v in pdos_map.items()})
    elif dos_energy is not None:
        dos_e = as_1d(dos_energy, "dos_energy") - ef
    supplied_gap = None
    if band_gap is not None:
        if isinstance(band_gap, (str, bytes)) or not isinstance(band_gap, Sequence) or len(band_gap) != 4:
            fail("band_gap must be (k, VBM, CBM, label).", "Pass band_gap=(3.0, 0.0, 1.73, 'E_g = 1.73 eV').")
        supplied_gap = (as_float(band_gap[0], "band_gap k"), as_float(band_gap[1], "band_gap VBM"),
                        as_float(band_gap[2], "band_gap CBM"), str(band_gap[3]))  # fmt: skip
        if supplied_gap[2] < supplied_gap[1]:
            fail("band_gap has CBM below VBM.", "Pass band_gap=(k, VBM, CBM, label) with CBM >= VBM.")

    # ---- the gap, from the bands -----------------------------------------------------------
    def _k_label(kv: float) -> str:
        near = [(abs(p - kv), lbl) for p, lbl in ticks if abs(p - kv) <= 0.02 * span_k]
        return min(near)[1] if near else f"k = {kv:.3g}"

    lows, highs = eb.min(axis=1), eb.max(axis=1)
    crossing = (lows < -_EF_TOL) & (highs > _EF_TOL)
    metallic = bool(crossing.any())
    valence = highs <= _EF_TOL
    conduction = lows >= -_EF_TOL
    gap = vbm = cbm = k_v = k_c = direct_gap = k_d = None
    direct = None
    fact_list: list[Fact] = []
    issues: list[dict[str, Any]] = []
    if ticks:
        fact_list.append(Fact("k_path", "–".join(chem(lbl, "plain") for _, lbl in ticks), method=f"{eb.shape[0]} bands"))
    if metallic:
        gap = 0.0
        gap_fact = Fact("band_gap", 0.0, "eV", method=f"{int(crossing.sum())} band(s) cross E_F: metallic")
        fact_list.append(gap_fact)
        fact_list.append(Fact("metallic", "yes", method="a band runs from below to above E_F"))
    elif valence.any() and conduction.any():
        vb, cb = eb[valence], eb[conduction]
        iv = np.unravel_index(int(np.argmax(vb)), vb.shape)
        ic = np.unravel_index(int(np.argmin(cb)), cb.shape)
        vbm, cbm = float(vb[iv]), float(cb[ic])
        k_v, k_c = float(k[iv[1]]), float(k[ic[1]])
        gap = cbm - vbm
        vk, ck = vb.max(axis=0), cb.min(axis=0)
        i_d = int(np.argmin(ck - vk))
        direct_gap, k_d = float(ck[i_d] - vk[i_d]), float(k[i_d])
        lv, lc = _k_label(k_v), _k_label(k_c)
        direct = bool(abs(k_v - k_c) <= 1e-9 * max(span_k, 1.0) or (lv == lc and not lv.startswith("k =")))
        direct = direct or (direct_gap - gap) <= 1e-3
        kind = "direct" if direct else "indirect"
        where = f"at {lv}" if direct else f"VBM at {lv}, CBM at {lc}"
        gap_fact = Fact("band_gap", round(gap, 4), "eV", method=f"{kind}, {where}; lowest band energy above E_F minus highest below")
        fact_list += [
            gap_fact,
            Fact("gap_type", kind, item=None, method=where),
            Fact("vbm", round(vbm, 4) + 0.0, "eV", item=lv, text=f"Valence-band maximum at {lv}: {vbm + 0.0:.3f} eV relative to E_F"),
            Fact("cbm", round(cbm, 4) + 0.0, "eV", item=lc, text=f"Conduction-band minimum at {lc}: {cbm + 0.0:.3f} eV relative to E_F"),
        ]
        if not direct:
            fact_list.append(Fact("direct_gap", round(direct_gap, 4), "eV", item=_k_label(k_d),
                                  method="smallest CB − VB separation at one k"))  # fmt: skip
    else:
        gap_fact = None
        fail(
            "every band lies on one side of E_F, so no gap can be found.",
            "Check fermi=: E_F must sit between the valence and conduction bands (or inside a band for a metal).",
        )
    if supplied_gap is not None and gap_fact is not None:
        value = round(supplied_gap[2] - supplied_gap[1], 4)
        supplied, issue = check_supplied(gap_fact, value, rel_tol=_GAP_REL, abs_tol=_GAP_ABS)
        fact_list.append(supplied)
        if issue is not None:
            issues.append(issue)
        claim = supplied_gap[3].lower()
        said = "indirect" if "indirect" in claim else ("direct" if "direct" in claim else None)
        actual = "metallic" if metallic else ("direct" if direct else "indirect")
        if said is not None:
            computed_kind = Fact("gap_type", actual, method="from the band extrema")
            claimed = Fact("gap_type", said, method="stated in the caller's gap label", provenance="supplied")
            fact_list.append(claimed)
            if said != actual:
                issues.append(fact_mismatch_issue(computed_kind, claimed, "exact"))

    # ---- drawing ------------------------------------------------------------------------
    has_dos = dos_e is not None and bool(pdos_map)

    def _draw(ax: Axes, m: MatterCtx) -> None:
        narrow = m.width_em < 24
        if has_dos:
            ax.set_axis_off()
            split = 0.66 if narrow else 0.72
            ax_b = ax.inset_axes([0.0, 0.0, split, 1.0])
            ax_d = ax.inset_axes([split + 0.04, 0.0, 1.0 - split - 0.04, 1.0])
        else:
            ax_b, ax_d = ax, None
        clean_axes(ax_b, m, grid_x=False, grid_y=False)
        ax_b.set_xlim(float(k[0]), float(k[-1]))
        ax_b.set_ylim(y_lo, y_hi)
        if ticks:
            ax_b.set_xticks([p for p, _ in ticks])
            ax_b.set_xticklabels([m.chem(lbl) for _, lbl in ticks], fontsize=m.tick_pt)
        else:
            ax_b.set_xticks([])
        ax_b.set_ylabel(m.chem("E − E_F (eV)"), fontsize=m.label_pt)
        # Only in-range ticks: the audit sees every tick label an inset axes holds.
        ax_b.set_yticks([t for t in ax_b.get_yticks() if y_lo <= t <= y_hi])
        if ax_d is not None and dos_e is not None:
            clean_axes(ax_d, m, grid_x=False, grid_y=False)
            ax_d.set_ylim(y_lo, y_hi)
            ax_d.set_yticks([])
            ax_d.spines["left"].set_visible(True)
            ax_d.set_xticks([])
            ax_d.set_xlabel("pDOS", fontsize=m.label_pt)
        m.refit(ax)

        val_col, cond_col = m.theme.ink, m.accent(0)
        for p, _ in ticks:
            ax_b.axvline(p, color=m.theme.grid, lw=m.lw(0.6), zorder=1)
        ax_b.axhline(0.0, color=m.theme.muted, lw=m.lw(0.8), ls="--", zorder=2)
        for i, b in enumerate(eb):
            col = m.accent(1) if crossing[i] else (cond_col if conduction[i] else val_col)
            ax_b.plot(k, b, color=col, lw=m.lw(1.2 if conduction[i] else 1.05), zorder=4)

        if gap is not None and not metallic and vbm is not None and cbm is not None:
            fill = m.accent(0)
            ax_b.axhspan(vbm, cbm, facecolor=fill, edgecolor="none", alpha=0.08, zorder=1)
            txt_col = m.ctx.text_color(fill)
            if direct:
                ax_b.annotate("", xy=(k_c, cbm), xytext=(k_c, vbm), zorder=6,
                              arrowprops={"arrowstyle": "<->", "color": txt_col, "lw": m.lw(1.0),
                                          "shrinkA": 0, "shrinkB": 0, "mutation_scale": m.ms(7.0)})  # fmt: skip
                k_arrow = k_c
            else:
                ax_b.annotate("", xy=(k_c, cbm), xytext=(k_v, vbm), zorder=6,
                              arrowprops={"arrowstyle": "->", "color": txt_col, "lw": m.lw(0.9), "ls": ":",
                                          "shrinkA": 0, "shrinkB": 0, "mutation_scale": m.ms(7.0)})  # fmt: skip
                ax_b.scatter([k_v, k_c], [vbm, cbm], s=m.area(14.0), color=txt_col, zorder=7, edgecolors="none")
                k_arrow = 0.5 * (k_v + k_c)
            # The gap label sits inside the gap stripe, beside the arrow, if it fits there.
            w_mm, h_mm = m.axes_mm(ax_b)
            gap_mm = (cbm - vbm) / (y_hi - y_lo) * h_mm
            line_mm = m.annot_pt * PT_TO_MM * 1.25
            kind = "direct" if direct else "indirect"
            lines = [f"E_g = {gap:.2f} eV", kind]
            if gap_mm < 2.2 * line_mm:
                lines = [f"E_g = {gap:.2f} eV ({kind})"] if not narrow else [f"E_g = {gap:.2f} eV"]
            if gap_mm >= 1.15 * line_mm * len(lines):
                text = "\n".join(m.chem(s) for s in lines)
                width = max(m.text_mm(m.chem(s), m.annot_pt, "bold") for s in lines)
                pad = 1.2 * span_k / max(w_mm, 1e-6)
                room_left = (k_arrow - k[0]) / span_k * w_mm
                room_right = (k[-1] - k_arrow) / span_k * w_mm
                left = room_left >= room_right
                if max(room_left, room_right) >= width + 1.5:
                    ax_b.text(k_arrow - pad if left else k_arrow + pad, 0.5 * (vbm + cbm), text,
                              ha="right" if left else "left", va="center", fontsize=m.annot_pt,
                              fontweight="bold", color=txt_col, linespacing=1.15, zorder=7)  # fmt: skip

        if ax_d is not None and dos_e is not None:
            total = np.sum(list(pdos_map.values()), axis=0)
            if gap is not None and not metallic and vbm is not None and cbm is not None:
                ax_d.axhspan(vbm, cbm, facecolor=m.accent(0), edgecolor="none", alpha=0.08, zorder=1)
            ax_d.axhline(0.0, color=m.theme.muted, lw=m.lw(0.8), ls="--", zorder=2)
            ax_d.fill_betweenx(dos_e, 0.0, total, facecolor=m.theme.context_fill, edgecolor="none", alpha=0.35, zorder=1)
            tops = max(float(total.max()), 1e-12)

            def _off_axis(v: np.ndarray) -> np.ndarray:
                # A zero-DOS stretch drawn along x = 0 would read as a coloured spine.
                return np.where(v > 1e-6 * tops, v, np.nan)

            ax_d.plot(_off_axis(total), dos_e, color=m.theme.context_line, lw=m.lw(0.7), zorder=2)
            # Orbital colours skip the conduction-band colour, so no orbital reads as "the CB".
            cols = [c for c in m.theme.series_colors if c != cond_col] or list(m.theme.series_colors)
            d_w, d_h = m.axes_mm(ax_d)
            mm_per_e = d_h / (y_hi - y_lo)
            line_e = m.annot_pt * PT_TO_MM * 1.3 / mm_per_e
            # Each orbital is named beside its strongest peak, labels kept a line apart.
            wanted = []
            for i, (orb, vals) in enumerate(pdos_map.items()):
                col = cols[i % len(cols)]
                ax_d.plot(_off_axis(vals), dos_e, color=col, lw=m.lw(1.1), zorder=4)
                ax_d.fill_betweenx(dos_e, 0.0, vals, facecolor=col, edgecolor="none", alpha=0.18, zorder=3)
                inside = (dos_e >= y_lo) & (dos_e <= y_hi)
                j = int(np.argmax(np.where(inside, vals, -1.0)))
                wanted.append((float(dos_e[j]), orb, col))
            placed: list[tuple[float, str, str]] = []
            for y, orb, col in sorted(wanted):
                y = min(max(y, y_lo + 0.6 * line_e), y_hi - 0.6 * line_e)
                if placed and y - placed[-1][0] < line_e:
                    y = placed[-1][0] + line_e
                placed.append((y, orb, col))
            over = placed[-1][0] - (y_hi - 0.6 * line_e) if placed else 0.0
            if over > 0:
                placed = [(y - over, o, c) for y, o, c in placed]
            x_max = tops * 1.05
            spots = []
            for y, orb, col in placed:
                near = (dos_e >= y - 0.6 * line_e) & (dos_e <= y + 0.6 * line_e)
                x0 = float(total[near].max()) * 1.04 if near.any() else 0.0
                need = m.text_mm(m.chem(orb), m.annot_pt, "bold") + 0.6
                frac = need / max(d_w, 1e-6)
                if frac < 0.95:
                    x_max = max(x_max, x0 / max(1.0 - frac, 1e-6))
                spots.append((x0, y, orb, col, frac < 0.95))
            ax_d.set_xlim(0.0, x_max)
            for x0, y, orb, col, fits in spots:
                if fits:
                    ax_d.text(x0, y, m.chem(orb), ha="left", va="center", fontsize=m.annot_pt, fontweight="bold",
                              color=m.ctx.text_color(col), zorder=6)  # fmt: skip

    note = "; ".join([*method, "energies relative to the Fermi level (dashed)"])
    if metallic:
        note += "; bands crossing EF highlighted"
    elif has_dos:
        note += "; grey: total DOS"
    data = {
        "k_dist": k,
        "bands": eb,
        "fermi": ef,
        "k_ticks": ticks,
        "dos_energy": dos_e,
        "pdos": pdos_map,
        "ylim": (y_lo, y_hi),
        "metallic": metallic,
        "band_gap": gap,
        "vbm": vbm,
        "cbm": cbm,
        "k_vbm": k_v,
        "k_cbm": k_c,
        "direct": direct,
        "direct_gap": direct_gap,
        "k_direct_gap": k_d,
        "fermi_line": True,
        "functional": functional.strip() if functional else None,
        "spin": spin.strip() if spin else None,
    }
    summary = "metallic" if metallic else f"{'direct' if direct else 'indirect'} gap {gap:.2f} eV"
    return matter_panel(
        "band_dos",
        _draw,
        title=title or ("Band structure and projected DOS" if has_dos else "Band structure"),
        label="E − E_F",
        unit="eV",
        height_mm=height,
        describe=f"Electronic band structure ({summary})" + (" with aligned projected DOS" if has_dos else ""),
        facts=fact_list,
        measure_note=note,
        data=data,
        issues=issues,
    )
