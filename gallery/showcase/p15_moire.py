"""Plate 15, Science full width: twisted bilayer graphene near the magic angle: the atoms at
an AA site, a SYNTHETIC STM image of the moiré, and SYNTHETIC flat bands.

The stated parameter is the twist, θ = 1.05°, which sets the moiré period
λ = a / (2 sin(θ/2)) = 13.4 nm (a = 2.46 Å). The STM image is three plane waves of that
period (seed 29); the bands are a model of two flat bands at E_F between remote bands.

Corrections against the prototype: its 3D panel was a 21.8° commensurate bilayer (moiré
period 0.65 nm) beside an image and bands of a 1.05° magic-angle moiré (13.4 nm), so the
panels described different samples; panel a now shows the atoms of an AA site of the same
1.05° bilayer. Its caliper ran horizontally, which is not a lattice direction of the
moiré (the AA sites lie along 30°, 90° and 150° for these waves), so it now joins two AA
sites. The period in the title is measured by the caliper, not typed.
"""

from __future__ import annotations

import math

import mintmatter as mm
import numpy as np

from .common import Figure, Plate, fact, gauss

TWIST_DEG = 1.05
A_GRAPHENE_NM = 0.246


def bilayer() -> object:
    t = mm.build_twisted_bilayer_graphene(twist_deg=TWIST_DEG, radius_ang=7.0)
    kw = {"bonds": t["bonds"], "azim": 12.0, "elev": 24.0, "perspective": 0.06, "render_style": "chimerax",
          "radius_scale": 0.52, "bond_radius": 0.11, "atom_colors": {"C": "#4A5A78", "C_top": "#0F8B8D"},
          "legend_items": [("C_top", "top layer"), ("C", "bottom layer")]}  # fmt: skip
    p = mm.molecule3d(t["coords"], t["symbols"], **kw)
    return mm.molecule3d(t["coords"], t["symbols"], **kw,
                         title=f"AA site of the twisted bilayer, {fact(p, 'atoms_drawn')} C atoms")  # fmt: skip


def stm() -> object:
    rng = np.random.default_rng(29)
    n, nm_per_px = 256, 0.16
    period_nm = A_GRAPHENE_NM / (2.0 * math.sin(math.radians(TWIST_DEG) / 2.0))
    lam_px = period_nm / nm_per_px
    yy, xx = np.mgrid[0:n, 0:n]
    k = 4.0 * np.pi / (math.sqrt(3.0) * lam_px)
    s = sum(np.cos(k * ((xx - n / 2) * np.cos(a) + (yy - n / 2) * np.sin(a))) for a in (0.0, np.pi / 3, 2 * np.pi / 3))
    img = np.clip(0.18 + 0.72 * ((s + 1.5) / 4.5) ** 1.9 + rng.normal(0.0, 0.025, (n, n)), 0.0, 1.0)
    # AA sites (all three waves at a maximum) sit at the centre and one period away along 90°.
    start, end = (n / 2, n / 2 - lam_px), (n / 2, n / 2)
    kw = {"nm_per_px": nm_per_px, "scalebar_nm": 10.0, "cmap": "gray", "fft_inset": True, "fft_label": "FFT"}
    probe = mm.micrograph(img, **kw, d_spacing=(start, end, "λ"))
    span = fact(probe, "caliper_length")
    return mm.micrograph(img, **kw, d_spacing=(start, end, f"λ = {span:.1f} nm"),
                         title=f"STM: AA sites repeat every {span:.1f} nm")  # fmt: skip


def bands() -> object:
    k = np.linspace(0.0, 3.0, 240)
    fb1 = 0.015 * np.cos(np.pi * k) + 0.01 * np.sin(2 * np.pi * k)
    rem_c1 = 0.42 + 0.35 * (1.0 - np.exp(-2.2 * (k - 1.0) ** 2))
    rem_c2 = 0.65 + 0.32 * np.cos(np.pi * k / 1.5) ** 2
    e = np.linspace(-1.1, 1.1, 300)
    dos_flat = gauss(e, 0.0, 0.055, 1.0)
    dos_rem = gauss(e, 0.65, 0.20, 0.56) + gauss(e, -0.65, 0.20, 0.38)
    args = (k, np.vstack([-rem_c2, -rem_c1, -fb1, fb1, rem_c1, rem_c2]))
    kw = {"k_ticks": [(0.0, "K"), (1.0, "Γ"), (2.0, "M"), (3.0, "K′")], "dos_energy": e,
          "pdos": {"flat bands": dos_flat, "remote bands": dos_rem}, "ylim": (-1.05, 1.05)}  # fmt: skip
    p = mm.band_dos(*args, **kw)
    state = "metallic: flat bands cross EF" if fact(p, "band_gap") == 0 else "gapped"
    return mm.band_dos(*args, **kw, title=f"Model bands, {state}")


def make() -> Figure:
    pa, pb, pc = bilayer(), stm(), bands()
    span = fact(pb, "caliper_length")
    return Figure(
        takeaway=f"Near the magic angle the bilayer forms a {span:.1f} nm moiré, and flat bands pin the DOS at EF",
        panels=[pa, pb, pc],
        layout=[["a", "b", "c"]],
        kicker="Moiré materials",
        subtitle="Atoms at an AA site, the STM moiré with its FFT, and the model band structure",
        source="Twist θ = 1.05° (stated). STM image and bands: synthetic model data, not measurements or calculations.",
        values={"moire_period_nm": span, "d_fft_nm": fact(pb, "d_spacing"), "twist_deg": TWIST_DEG},
    )  # fmt: skip


PLATES = [
    Plate("15", "science_moire", "science", "full", make, "15_science_twisted_graphene_moire.png", 184.0,
          "Three panels describing one 1.05° sample (the original mixed a 21.8° model with a 1.05° image)"),
]
