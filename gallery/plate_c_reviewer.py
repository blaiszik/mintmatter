"""Plate C, the reviewer plate: a typical submitted figure, audited and repaired.

The figure is what a hurried author makes with plain Matplotlib and default styling: an
HRTEM image in ``jet`` with no scale bar, an XPS O 1s region with binding energy running
low to high and no charge reference, a DFT-versus-ML parity plot on unequal axes with only
R² quoted, and a Nyquist plot with stretched axes and no frequency range. All data are
synthetic (generated below with a fixed seed).

Nothing on the sheets is drawn by hand: every marker is a finding ``mm.check_matter``
produced on this figure, the right side is exactly what ``mm.fix`` did to a copy, and what
the re-audit still finds is listed as needing a person.

    .venv/bin/python gallery/plate_c_reviewer.py

Writes ``gallery/output/plate_c_reviewer.png`` (before/after, Science full width),
``plate_c_reviewer_original.png`` (the original alone), ``plate_c_submitted.png`` (the
figure as submitted) and ``plate_c_reviewer.txt`` (the text fallback).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from mintmatter.review import review, review_text

from mintfig.specs import JOURNALS

OUT = Path(__file__).resolve().parent / "output"


def _smooth(img: np.ndarray, sigma_px: float) -> np.ndarray:
    """Gaussian blur by FFT (the microscope's transfer, roughly)."""
    ky = np.fft.fftfreq(img.shape[0])[:, None]
    kx = np.fft.fftfreq(img.shape[1])[None, :]
    return np.real(np.fft.ifft2(np.fft.fft2(img) * np.exp(-2 * (np.pi * sigma_px) ** 2 * (kx**2 + ky**2))))


def synthetic_hrtem(rng: np.random.Generator, n: int = 256, nm_per_px: float = 0.02) -> np.ndarray:
    """Synthetic HRTEM: a 3.4 nm particle showing {111} fringes (d = 0.235 nm) on amorphous carbon."""
    yy, xx = np.mgrid[0:n, 0:n] * nm_per_px
    cx, cy, radius = 2.7, 2.4, 1.7
    th = np.deg2rad(32.0)
    u = xx * np.cos(th) + yy * np.sin(th)
    v = -xx * np.sin(th) + yy * np.cos(th)
    lattice = np.cos(2 * np.pi * u / 0.235) + 0.55 * np.cos(2 * np.pi * (0.5 * u + 0.866 * v) / 0.235)
    r = np.hypot(xx - cx, yy - cy)
    inside = 1.0 / (1.0 + np.exp((r - radius) / 0.08))
    amorphous = _smooth(rng.normal(size=(n, n)), 1.6)
    amorphous /= amorphous.std()
    img = inside * (0.9 * lattice - 0.8) + (1 - inside) * 0.45 * amorphous
    return _smooth(img + 0.35 * rng.normal(size=(n, n)), 0.9)


def build_submitted_figure(seed: int = 7) -> plt.Figure:
    """The four-panel figure as a hurried author would submit it (synthetic data)."""
    rng = np.random.default_rng(seed)
    fig, axs = plt.subplots(2, 2)

    # (a) HRTEM, default imshow, jet, pixel ticks, no scale bar
    ax = axs[0, 0]
    im = ax.imshow(synthetic_hrtem(rng), cmap="jet")
    ax.set_title("HRTEM")
    fig.colorbar(im, ax=ax)

    # (b) XPS O 1s: lattice O, surface OH, adsorbed H2O; plotted with Matplotlib's ascending x
    be = np.linspace(526.0, 536.0, 300)

    def peak(c: float, w: float, a: float) -> np.ndarray:
        return a * np.exp(-0.5 * ((be - c) / w) ** 2)

    comps = {"lattice O": peak(529.6, 0.55, 1.0), "OH": peak(531.2, 0.70, 0.55), "H2O": peak(532.8, 0.80, 0.25)}
    background = 0.15 + 0.02 * (be - 526.0)
    ax = axs[0, 1]
    ax.plot(be, sum(comps.values()) + background + 0.02 * rng.normal(size=be.size), "k.", ms=2, label="data")
    for name, c in comps.items():
        ax.plot(be, c + background, "--", label=name)
    ax.set_xlabel("Binding Energy (eV)")
    ax.set_ylabel("Intensity (a.u.)")
    ax.set_title("O 1s")
    ax.legend()

    # (c) parity: DFT vs ML formation energies, autoscaled (unequal), R² only
    e_dft = rng.uniform(-3.2, 0.2, 300)
    e_ml = e_dft + rng.normal(0.0, 0.08, e_dft.size)
    r2 = 1.0 - np.sum((e_ml - e_dft) ** 2) / np.sum((e_dft - e_dft.mean()) ** 2)
    ax = axs[1, 0]
    ax.scatter(e_dft, e_ml, s=6)
    ax.plot([-3.2, 0.2], [-3.2, 0.2], "k--")
    ax.set_xlabel("DFT formation energy (eV/atom)")
    ax.set_ylabel("ML predicted (eV/atom)")
    ax.text(0.05, 0.88, f"R² = {r2:.3f}", transform=ax.transAxes)

    # (d) Nyquist: Randles cell with Warburg tail (Rs 12 Ω, Rct 85 Ω), default aspect
    f = np.logspace(5, -1, 60)
    w = 2 * np.pi * f
    zw = 30.0 * (1 - 1j) / np.sqrt(w)
    z = 12.0 + 1.0 / (1.0 / (85.0 + zw) + 1j * w * 2e-5)
    ax = axs[1, 1]
    ax.plot(z.real, -z.imag, "o", ms=3)
    ax.set_xlabel("Z' (Ω)")
    ax.set_ylabel("-Z'' (Ω)")

    fig.tight_layout()
    return fig


def main(argv: list[str] | None = None) -> int:
    out_dir = Path(argv[0]) if argv else OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    width = JOURNALS["science"].widths_mm["full"]
    fig = build_submitted_figure()
    fig.savefig(out_dir / "plate_c_submitted.png", dpi=200)

    both = review(fig, fixed=True, width_mm=width, out=out_dir / "plate_c_reviewer.png")
    alone = review(fig, width_mm=width, out=out_dir / "plate_c_reviewer_original.png")
    (out_dir / "plate_c_reviewer.txt").write_text(review_text(both) + "\n", encoding="utf-8")

    rules = sorted({f["rule"] for f in alone["findings"]})
    print(f"findings: {len(alone['findings'])} ({len(rules)} rules): {', '.join(rules)}")
    fx = both["fixed"]
    print(f"mm.fix changed: {', '.join(c['rule'] for c in fx['changed'])}")
    print(f"needs a person: {', '.join(g['rule'] for g in fx['needs_human'])}")
    print(f"sheet ship gate: before/after {both['sheet']['ship']}, original {alone['sheet']['ship']}")
    for p in [*both["paths"], *alone["paths"]]:
        print(p)
    plt.close("all")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
