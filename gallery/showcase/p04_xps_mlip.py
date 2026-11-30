"""Plate 04, Science full width: Ti 2p XPS of a reduced TiO2 surface beside an MLIP force
parity check.

SYNTHETIC XPS (pseudo-Voigt doublets on a Shirley-like step, Gaussian noise, seed 19) and
SYNTHETIC forces (normal reference forces plus Gaussian error, seed 42).

Correction against the prototype: its doublet label typed "2:1" while its 2p1/2 peaks, at
half the height but 30% wider, held 1.55 times less area, not 2 times; the 2p1/2 heights
are now set so each doublet has the 2:1 area ratio of a p level (checked by the panel's
computed doublet_area_ratio). The Ti3+ share and the MAE were typed (22%, "within 20
meV/Å"); both are now computed.
"""

from __future__ import annotations

import mintmatter as mm
import numpy as np

from .common import Figure, Plate, fact

TI4, TI3 = "Ti⁴⁺", "Ti³⁺"


def _pv(x: np.ndarray, mu: float, hwhm: float, amp: float, eta: float) -> np.ndarray:
    g = np.exp(-np.log(2.0) * ((x - mu) / hwhm) ** 2)
    return amp * ((1.0 - eta) * g + eta / (1.0 + ((x - mu) / hwhm) ** 2))


def _doublet(be: np.ndarray, state: str, pos: float, split: float, hwhm: tuple[float, float], amp: float,
             eta: tuple[float, float]) -> dict[str, np.ndarray]:  # fmt: skip
    """2p3/2 and 2p1/2 components, the 2p1/2 height chosen so the area ratio is exactly 2:1."""
    major = _pv(be, pos, hwhm[0], amp, eta[0])
    unit = _pv(be, pos + split, hwhm[1], 1.0, eta[1])
    minor = unit * (np.trapezoid(major, be) / np.trapezoid(unit, be) / 2.0)
    return {f"{state} 2p_{{3/2}}": major, f"{state} 2p_{{1/2}}": minor}


def xps() -> object:
    rng = np.random.default_rng(19)
    be = np.linspace(454.5, 468.0, 420)
    # One component per spin-orbit level, so the panel pairs the doublets by name.
    comps = {**_doublet(be, "Ti^{4+}", 458.6, 5.7, (0.56, 0.72), 86.0, (0.30, 0.35)),
             **_doublet(be, "Ti^{3+}", 457.0, 5.7, (0.62, 0.78), 21.0, (0.35, 0.40))}  # fmt: skip
    total = np.sum(list(comps.values()), axis=0)
    cum = np.cumsum(total)
    bg = 4.5 + 11.5 * cum / cum[-1]
    obs = bg + total + rng.normal(0.0, 1.15, be.size)
    args = (be, obs, bg, comps)
    kw = {"calibration": "C 1s = 284.8 eV", "core_level": "Ti 2p"}
    p = mm.xps(*args, **kw)
    share = fact(p, "area_fraction", f"{TI3} 2p")
    split, ratio = fact(p, "doublet_splitting", f"{TI4} 2p"), fact(p, "doublet_area_ratio", f"{TI4} 2p")
    return mm.xps(*args, **kw, doublet_splitting=(458.6, 458.6 + split, f"ΔE = {split:.1f} eV, {ratio:.1f}:1"),
                  title=f"Ti 2p: {share:.0f}% of the titanium is Ti³⁺")  # fmt: skip


def parity() -> object:
    rng = np.random.default_rng(42)
    ref = np.clip(rng.normal(0.0, 1.35, 4000), -4.5, 4.5)
    pred = ref + rng.normal(0.0, 0.024, 4000) + rng.normal(0.0, 0.012, 4000) * (np.abs(ref) > 2.5)
    kw = {"xlabel": "Reference force (eV/Å)", "ylabel": "MLIP force (eV/Å)", "error_scale": 1000.0,
          "error_unit": "meV/Å", "show_residual_inset": True, "split": "held-out"}  # fmt: skip
    p = mm.parity(ref, pred, **kw)
    mae, n = fact(p, "mae"), fact(p, "n_points")
    return mm.parity(ref, pred, **kw, title=f"MLIP forces: MAE {mae:.0f} meV/Å on {n:,} held-out components")


def make() -> Figure:
    pa, pb = xps(), parity()
    share, mae = fact(pa, "area_fraction", f"{TI3} 2p"), fact(pb, "mae")
    return Figure(
        takeaway=f"The reduced surface holds {share:.0f}% Ti³⁺, and the MLIP reproduces reference forces to {mae:.0f} meV/Å MAE",
        panels=[pa, pb],
        kicker="Surface defects and MLIP validation",
        subtitle="Ti 2p spectrum with Shirley background, and force parity on held-out components",
        source="Synthetic data (seeded): Ti 2p spectrum and reference/MLIP forces; not measurements or DFT.",
        values={"ti3_share": share, "mae": mae, "ti4_area_ratio": fact(pa, "doublet_area_ratio", f"{TI4} 2p"),
                "ti3_area_ratio": fact(pa, "doublet_area_ratio", f"{TI3} 2p")},
    )  # fmt: skip


PLATES = [
    Plate("04", "science_xps_mlip", "science", "full", make, "04_science_xps_and_mlip.png", 184.0,
          "Science full width (uppercase tags); doublet ratio, Ti³⁺ share and MAE computed"),
]
