"""Plate 01, Nature double column: the α-CsPbI3 characterisation quartet.

Structure (a 2×2×2 supercell of the cubic cell, a = 6.29 Å, a stated parameter), a
SYNTHETIC [001] lattice image, SYNTHETIC model bands with projected DOS, and a SYNTHETIC
Cu Kα1 pattern with Poisson counts and one unmodelled δ-phase peak.

Corrections against the prototype: its bands put the valence-band maximum between M and R
while the label said "direct at R" (the valence band is now shaped to peak at R, so the
computed gap is direct there); its "Rwp = 4.2%" was typed (Rwp is now computed from
counting statistics); its subtitle claimed DFT-PBE+SOC for model bands.
"""

from __future__ import annotations

import mintmatter as mm
import numpy as np

from .common import Figure, Plate, fact, gauss, item_of, pv

A = 6.29  # Å, cubic α-CsPbI3 (stated parameter of the synthetic set)
LAMBDA = 1.5406  # Å, Cu Kα1
PHASE = "α-CsPbI3"


def crystal() -> object:
    sup = mm.build_perovskite_supercell(a=A, centered_cage=True)
    args = (sup["coords"], sup["symbols"])
    kw = {"cell": sup["cell"], "bonds": (), "polyhedra": sup["polyhedra"], "azim": 24.0, "elev": 18.0,
          "render_style": "vesta", "radius_scale": 0.60, "ao_strength": 0.44, "silhouette_strength": 0.84,
          "spacegroup": "Pm-3m",
          "legend_items": [("Cs", "Cs"), ("Pb", "Pb"), ("I", "I")]}  # fmt: skip
    p = mm.crystal(*args, **kw)
    cn = fact(p, "coordination_number", "Pb")
    a = fact(p, "cell_a")
    return mm.crystal(*args, **kw, title=f"{PHASE} (Pm-3m), a = {a:.2f} Å: corner-sharing PbI{cn} octahedra")


def lattice_image() -> object:
    rng = np.random.default_rng(7)
    n, nm_per_px = 256, 0.032
    yy, xx = np.mgrid[0:n, 0:n]
    theta = np.deg2rad(11.0)
    u = (xx - n / 2) * np.cos(theta) + (yy - n / 2) * np.sin(theta)
    v = -(xx - n / 2) * np.sin(theta) + (yy - n / 2) * np.cos(theta)
    d_px = A / 10.0 / nm_per_px
    pb = (0.5 + 0.5 * np.cos(2 * np.pi * u / d_px)) * (0.5 + 0.5 * np.cos(2 * np.pi * v / d_px))
    cs = (0.5 - 0.5 * np.cos(2 * np.pi * u / d_px)) * (0.5 - 0.5 * np.cos(2 * np.pi * v / d_px))
    env = 0.72 + 0.28 * np.exp(-((xx - n * 0.45) ** 2 + (yy - n * 0.48) ** 2) / (2.0 * (n * 0.48) ** 2))
    img = np.clip(env * (0.14 + 0.72 * pb**1.35 + 0.34 * cs**1.5) + rng.normal(0.0, 0.032, (n, n)), 0.0, 1.0)
    x0, y0 = 36.0, 74.0
    end = (x0 + 4 * d_px * np.cos(theta), y0 - 4 * d_px * np.sin(theta))
    kw = {"nm_per_px": nm_per_px, "scalebar_nm": 2.0, "cmap": "gray", "fft_inset": True, "fft_label": "FFT",
          "phase": PHASE, "hkl": "(100)"}  # fmt: skip
    probe = mm.micrograph(img, **kw, d_spacing=((x0, y0), end, "4 d"))
    span = fact(probe, "caliper_length")
    d = fact(probe, "d_spacing")
    return mm.micrograph(img, **kw, d_spacing=((x0, y0), end, f"4 × d100 = {span:.2f} nm"),
                         title=f"[001] lattice image: (100) fringes, d = {d * 10:.2f} Å from the FFT")  # fmt: skip


def bands() -> object:
    k = np.linspace(0.0, 4.0, 241)
    s2 = np.sin(np.pi * k) ** 2
    vb1 = -1.55 * (1.0 - np.exp(-(((k - 3.0) / 0.75) ** 2))) - 0.25 * s2
    vb2 = -0.75 - 1.10 * np.sin(np.pi * k / 2.0) ** 2 - 0.35 * np.cos(np.pi * k / 1.2)
    vb3 = -1.35 - 0.85 * np.cos(np.pi * k / 1.4) ** 2 - 0.45 * np.sin(np.pi * k / 2.2)
    vb4 = -2.05 - 0.55 * np.cos(np.pi * k / 0.9) ** 2
    cb1 = 1.73 + 1.55 * (1.0 - np.exp(-1.8 * (k - 3.0) ** 2)) * (0.45 + 0.55 * np.sin(np.pi * k / 2.0) ** 2)
    cb2 = 2.65 + 0.65 * np.cos(np.pi * k / 1.1) ** 2 + 0.35 * np.sin(np.pi * k / 1.8)
    cb3 = 3.15 + 0.55 * np.sin(np.pi * k / 0.85) ** 2
    e = np.linspace(-3.4, 4.4, 300)
    i5p = np.where(e <= 0.0, gauss(e, -1.65, 0.72, 1.0) + gauss(e, -0.55, 0.42, 0.65), 0.0)
    pb6s = np.where(e <= 0.0, gauss(e, -0.45, 0.38, 0.22) + gauss(e, -2.55, 0.45, 0.16), 0.0)
    pb6p = np.where(e >= 1.73, gauss(e, 2.75, 0.68, 0.85) + gauss(e, 3.65, 0.45, 0.55), 0.0)
    args = (k, np.vstack([vb4, vb3, vb2, vb1, cb1, cb2, cb3]))
    kw = {"k_ticks": [(0.0, "Γ"), (1.0, "X"), (2.0, "M"), (3.0, "R"), (4.0, "Γ")], "dos_energy": e,
          "pdos": {"I 5p": i5p, "Pb 6s": pb6s, "Pb 6p": pb6p}, "ylim": (-3.3, 4.4)}  # fmt: skip
    p = mm.band_dos(*args, **kw)
    gap, kind, at = fact(p, "band_gap"), fact(p, "gap_type"), item_of(p, "cbm")
    return mm.band_dos(*args, **kw, title=f"Model bands: {kind} {gap:.2f} eV gap at {at}, I 5p to Pb 6p")


def pattern() -> object:
    rng = np.random.default_rng(11)
    tt = np.round(np.arange(8.5, 46.0, 0.02), 3)
    refl = mm.bragg_positions(np.eye(3) * A, LAMBDA, (float(tt[0]), float(tt[-1])), centering="P")
    rel = {"(100)": 96.0, "(110)": 49.0, "(111)": 26.0, "(200)": 84.0, "(210)": 34.0, "(211)": 44.0,
           "(220)": 22.0, "(300)": 31.0, "(221)": 0.0}  # fmt: skip
    peaks = [(r.two_theta, rel.get(r.label, 8.0), r.label) for r in refl]
    scale = 40.0  # counts per percent
    calc = scale * (2.0 + 2.2 * np.exp(-(tt - 8.5) / 14.0))
    for pos, amp, _ in peaks:
        calc = calc + scale * pv(tt, pos, 0.22, amp)
    impurity = scale * pv(tt, 12.78, 0.26, 12.5, eta=0.3)  # δ-phase, not in the model
    obs = rng.poisson(calc + impurity).astype(float)
    kw = {"calculated": calc, "sigma": np.sqrt(np.maximum(obs, 1.0)), "radiation": "Cu Kα1",
          "wavelength": LAMBDA, "reference_sticks": [(p, a) for p, a, _ in peaks if a > 0],
          "reference_label": f"{PHASE} (Pm-3m) Bragg positions",
          "peaks": [(p, lbl) for p, a, lbl in peaks if a >= 20], "impurity_peaks": [(12.78, "δ-phase")],
          "phase": PHASE}  # fmt: skip
    p = mm.xrd(tt, obs, **kw)
    rwp = fact(p, "r_wp")
    return mm.xrd(tt, obs, **kw, title=f"Pm-3m model fits with Rwp = {rwp:.1f}%; one unindexed δ-phase peak")


def make() -> Figure:
    pa, pb, pc, pd = crystal(), lattice_image(), bands(), pattern()
    a, gap = fact(pa, "cell_a"), fact(pc, "band_gap")
    kind = fact(pc, "gap_type")
    return Figure(
        takeaway=f"Cubic {PHASE} (a = {a:.2f} Å) has a {kind} {gap:.2f} eV band gap at R",
        panels=[pa, pb, pc, pd],
        kicker="Halide perovskite characterisation",
        subtitle="Structure, [001] lattice image, model bands with projected DOS, and powder diffraction",
        source="Synthetic data (seeded): model bands, simulated lattice image and Cu Kα1 pattern; not measurements.",
        values={"cell_a": a, "band_gap": gap, "gap_type": kind, "r_wp": fact(pd, "r_wp"),
                "d_100_nm": fact(pb, "d_spacing")},
    )  # fmt: skip


PLATES = [
    Plate("01", "nature_perovskite", "nature", "double", make, "01_nature_perovskite_4panel.png", 183.0,
          "Four kinds in one Nature double-column plate; gap type and Rwp computed, not typed"),
]
