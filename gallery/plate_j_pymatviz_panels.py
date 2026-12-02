"""Plate J, pymatviz-inspired publication panels: split/hist/scatter periodic tables,
chemical potential diagrams, Brillouin zones, cumulative errors, and spacegroup bars.

Generates six ship-gated figures in ``gallery/output/`` with zero optional dependencies:

1. ``plate_j_ptable_splits.png``: 2-way diagonal split (DFT vs MLIP bulk modulus) and
   4-way quadrant split (four MLIPs' formation-energy MAE) periodic tables at Nature double
   width (183 mm).
2. ``plate_j_ptable_hists.png``: histogram-in-tile periodic table (``tile_mode="hist"``)
   of elemental formation-energy distributions across 48 elements.
3. ``plate_j_ptable_scatter.png``: scatter-in-tile periodic table (``tile_mode="scatter"``,
   ``parity_line=True``) showing per-element MLIP vs DFT formation-energy parity.
4. ``plate_j_chem_pot_bz.png`` & ``plate_j_chem_pot_bz_dark.png``: Li–Co–O chemical
   potential stability diagram (``matter.chem_pot``) paired with the FCC Si first Brillouin
   zone (``matter.brillouin_zone``, showing ``b₁``, ``b₂``, ``b₃`` and ``Γ–X–W–K–Γ–L``) in
   Nature double light and 16:9 ``obsidian`` dark slide themes.
5. ``plate_j_cumulative_spacegroup.png``: four-model Matbench-style cumulative error ECDF
   (``matter.cumulative_error`` with 43 meV/atom chemical-accuracy threshold) paired with a
   7-crystal-system spacegroup distribution (``matter.spacegroup_bar``).

All data are synthetic (seeded below; standard room-temperature Si lattice constant
``a = 5.431 Å``).

    MPLCONFIGDIR=/tmp/mpl-panels PYTHONPATH=src:../mintfig/src ../mintfig/.venv/bin/python gallery/plate_j_pymatviz_panels.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import mintmatter as mm

OUT = Path(__file__).resolve().parent / "output"
SOURCE_SYN = "Synthetic materials data (seeded benchmark; standard Si a = 5.431 Å)"


# --------------------------------------------------------------------------- #
# Synthetic datasets for Plate J
# --------------------------------------------------------------------------- #


def _split2_bulk_modulus(seed: int = 11) -> dict[str, tuple[float, float]]:
    """Synthetic (DFT, MLIP) elemental bulk moduli in GPa across 52 elements."""
    rng = np.random.default_rng(seed)
    dft = {
        "Li": 11, "Be": 130, "B": 320, "C": 442, "Na": 6, "Mg": 45, "Al": 76, "Si": 100,
        "P": 11, "S": 8, "K": 3, "Ca": 17, "Sc": 57, "Ti": 110, "V": 160, "Cr": 160,
        "Mn": 120, "Fe": 170, "Co": 180, "Ni": 180, "Cu": 140, "Zn": 70, "Ga": 56,
        "Ge": 75, "As": 22, "Se": 8, "Rb": 3, "Sr": 12, "Y": 41, "Zr": 91, "Nb": 170,
        "Mo": 230, "Ru": 220, "Rh": 380, "Pd": 180, "Ag": 100, "Cd": 42, "In": 41,
        "Sn": 58, "Sb": 42, "Te": 65, "Cs": 2, "Ba": 10, "Hf": 110, "Ta": 200, "W": 310,
        "Re": 370, "Os": 462, "Ir": 320, "Pt": 230, "Au": 180, "Pb": 46,
    }
    out: dict[str, tuple[float, float]] = {}
    for sym, val in dft.items():
        if sym == "Os":
            mlip = 428.0  # largest inter-split gap on ultra-stiff 5d metal
        elif sym in ("W", "Re", "Ir", "Rh"):
            mlip = round(float(val) - float(rng.uniform(12.0, 24.0)), 1)
        elif sym == "C":
            mlip = 426.0
        else:
            delta = float(rng.normal(0.0, max(1.0, 0.045 * val)))
            mlip = round(max(1.0, float(val) + delta), 1)
        out[sym] = (float(val), mlip)
    return out


def _split4_mlip_mae(seed: int = 23) -> dict[str, tuple[float, float, float, float]]:
    """Synthetic (MACE, SevenNet, CHGNet, M3GNet) elemental MAE in meV/atom across 44 elements."""
    rng = np.random.default_rng(seed)
    base_mace = {
        "Li": 16, "Be": 22, "B": 28, "C": 26, "N": 31, "O": 19, "F": 21,
        "Na": 14, "Mg": 13, "Al": 11, "Si": 12, "P": 21, "S": 18, "Cl": 22,
        "K": 17, "Ca": 15, "Sc": 22, "Ti": 26, "V": 39, "Cr": 46, "Mn": 52,
        "Fe": 44, "Co": 38, "Ni": 32, "Cu": 19, "Zn": 16, "Ga": 17, "Ge": 20,
        "Se": 24, "Sr": 18, "Y": 24, "Zr": 27, "Nb": 36, "Mo": 45, "Ru": 42,
        "Rh": 34, "Pd": 28, "Ag": 20, "Sn": 22, "Sb": 29, "Ba": 21, "Ta": 39,
        "W": 49, "Pt": 31,
    }
    out: dict[str, tuple[float, float, float, float]] = {}
    for sym, m_val in base_mace.items():
        mace = float(m_val)
        seven = round(mace * float(rng.uniform(1.12, 1.24)), 1)
        chg = round(mace * float(rng.uniform(1.38, 1.56)), 1)
        m3g = round(mace * float(rng.uniform(1.68, 1.92)), 1)
        out[sym] = (mace, seven, chg, m3g)
    return out


def _hist_formation_energies(seed: int = 37) -> dict[str, list[float]]:
    """Synthetic elemental formation-energy distributions (eV/atom) across 48 elements."""
    rng = np.random.default_rng(seed)
    # (mean, std) grounded in typical DFT inorganic crystal formation-energy ranges
    params: dict[str, tuple[float, float]] = {
        "Li": (-1.35, 0.55), "Be": (-1.15, 0.45), "B": (-0.85, 0.45), "C": (-0.65, 0.50),
        "N": (-1.10, 0.62), "O": (-2.25, 0.52), "F": (-2.55, 0.48),
        "Na": (-1.20, 0.50), "Mg": (-1.45, 0.55), "Al": (-1.25, 0.52), "Si": (-0.95, 0.48),
        "P": (-1.05, 0.52), "S": (-1.20, 0.48), "Cl": (-1.95, 0.50),
        "K": (-1.15, 0.48), "Ca": (-1.65, 0.56), "Sc": (-1.70, 0.55), "Ti": (-1.50, 0.58),
        "V": (-1.25, 0.55), "Cr": (-1.05, 0.52), "Mn": (-1.15, 0.56), "Fe": (-0.95, 0.50),
        "Co": (-0.85, 0.46), "Ni": (-0.75, 0.42), "Cu": (-0.55, 0.36), "Zn": (-0.90, 0.44),
        "Ga": (-0.85, 0.42), "Ge": (-0.70, 0.40), "As": (-0.65, 0.38), "Se": (-0.95, 0.42),
        "Br": (-1.65, 0.46), "Rb": (-1.10, 0.45), "Sr": (-1.75, 0.55), "Y": (-1.85, 0.56),
        "Zr": (-1.65, 0.58), "Nb": (-1.30, 0.54), "Mo": (-0.95, 0.48), "Ru": (-0.55, 0.38),
        "Rh": (-0.48, 0.34), "Pd": (-0.42, 0.30), "Ag": (-0.38, 0.28), "Sn": (-0.72, 0.38),
        "Sb": (-0.58, 0.34), "Te": (-0.72, 0.36), "Ba": (-1.80, 0.54), "Ta": (-1.35, 0.52),
        "W": (-0.95, 0.48), "Au": (-0.22, 0.22),
    }
    out: dict[str, list[float]] = {}
    for sym, (mu, sig) in params.items():
        n = int(rng.integers(28, 46))
        samples = np.clip(rng.normal(mu, sig, n), -3.45, 0.45)
        out[sym] = np.round(samples, 3).tolist()
    return out


def _scatter_parity_by_element(seed: int = 53) -> dict[str, tuple[list[float], list[float]]]:
    """Synthetic per-element (DFT, MLIP) formation-energy scatter pairs (eV/atom)."""
    rng = np.random.default_rng(seed)
    # Noise level reflects chemical complexity (tight for main-group, noisier for open-shell TM)
    noise_map: dict[str, tuple[float, float, float]] = {
        "Li": (-2.6, -0.2, 0.09), "Be": (-2.4, -0.2, 0.11), "B": (-2.2, 0.1, 0.13),
        "C": (-2.0, 0.2, 0.12), "N": (-2.5, 0.1, 0.15), "O": (-3.2, -0.6, 0.08),
        "F": (-3.3, -0.8, 0.09), "Na": (-2.5, -0.2, 0.08), "Mg": (-2.8, -0.3, 0.07),
        "Al": (-2.7, -0.2, 0.06), "Si": (-2.4, -0.1, 0.055), "P": (-2.4, -0.1, 0.10),
        "S": (-2.6, -0.2, 0.09), "Cl": (-3.0, -0.5, 0.10), "K": (-2.4, -0.2, 0.09),
        "Ca": (-2.9, -0.4, 0.08), "Sc": (-2.9, -0.4, 0.11), "Ti": (-2.8, -0.3, 0.14),
        "V": (-2.5, -0.1, 0.26), "Cr": (-2.3, 0.0, 0.34), "Mn": (-2.4, 0.0, 0.42),
        "Fe": (-2.2, 0.0, 0.30), "Co": (-2.0, 0.1, 0.24), "Ni": (-1.9, 0.1, 0.19),
        "Cu": (-1.6, 0.1, 0.11), "Zn": (-2.1, -0.1, 0.09), "Ga": (-2.1, -0.1, 0.09),
        "Ge": (-1.9, 0.0, 0.10), "Se": (-2.2, -0.1, 0.11), "Sr": (-3.0, -0.4, 0.09),
        "Y": (-3.0, -0.5, 0.11), "Zr": (-2.9, -0.4, 0.12), "Nb": (-2.5, -0.2, 0.20),
        "Mo": (-2.2, 0.0, 0.28), "Ru": (-1.7, 0.1, 0.23), "Rh": (-1.5, 0.1, 0.18),
        "Pd": (-1.4, 0.1, 0.14), "Ag": (-1.3, 0.1, 0.11), "Sn": (-1.9, 0.0, 0.11),
        "Sb": (-1.7, 0.1, 0.14), "Ba": (-3.0, -0.5, 0.10), "Ta": (-2.6, -0.2, 0.21),
        "W": (-2.2, 0.0, 0.32), "Pt": (-1.4, 0.1, 0.16),
    }
    out: dict[str, tuple[list[float], list[float]]] = {}
    for sym, (lo, hi, sig) in noise_map.items():
        n = 18
        xs = np.linspace(lo, hi, n) + rng.normal(0.0, 0.05, n)
        xs = np.clip(xs, -3.4, 0.4)
        ys = np.clip(xs + rng.normal(0.0, sig, n), -3.45, 0.45)
        out[sym] = (np.round(xs, 3).tolist(), np.round(ys, 3).tolist())
    return out


def _fcc_si_cell_and_kpath() -> tuple[list[list[float]], list[tuple[str, list[float]]], list[list[int]]]:
    """Primitive FCC silicon lattice (a = 5.431 Å) and standard Γ–X–W–K–Γ–L k-path."""
    a = 5.431
    cell = [[0.0, a / 2.0, a / 2.0], [a / 2.0, 0.0, a / 2.0], [a / 2.0, a / 2.0, 0.0]]
    k_path = [
        ("Γ", [0.0, 0.0, 0.0]),
        ("X", [0.5, 0.0, 0.5]),
        ("W", [0.5, 0.25, 0.75]),
        ("K", [0.375, 0.375, 0.75]),
        ("Γ", [0.0, 0.0, 0.0]),
        ("L", [0.5, 0.5, 0.5]),
    ]
    segments = [[0, 1, 2, 3, 4, 5]]
    return cell, k_path, segments


def _matbench_cumulative_errors(seed: int = 71) -> dict[str, list[float]]:
    """Synthetic Matbench-like formation-energy absolute errors (meV/atom) for 4 MLIPs."""
    rng = np.random.default_rng(seed)
    n = 240
    return {
        "MACE": np.round(rng.gamma(1.55, 16.5, n), 2).tolist(),
        "SevenNet": np.round(rng.gamma(1.65, 21.5, n), 2).tolist(),
        "CHGNet": np.round(rng.gamma(1.75, 28.5, n), 2).tolist(),
        "M3GNet": np.round(rng.gamma(1.85, 38.0, n), 2).tolist(),
    }


def _seven_system_spacegroups() -> dict[int, int]:
    """Synthetic inorganic crystal dataset covering all 7 crystal systems (1,000 structures)."""
    return {
        # Triclinic (28 = 2.8%)
        2: 24, 1: 4,
        # Monoclinic (142 = 14.2%)
        14: 58, 12: 44, 15: 28, 11: 12,
        # Orthorhombic (220 = 22.0%)
        62: 96, 63: 48, 36: 26, 61: 28, 71: 22,
        # Tetragonal (160 = 16.0%)
        139: 64, 123: 46, 129: 28, 141: 22,
        # Trigonal (110 = 11.0%)
        166: 58, 164: 30, 148: 22,
        # Hexagonal (120 = 12.0%)
        194: 66, 191: 32, 186: 22,
        # Cubic (220 = 22.0%)
        225: 94, 221: 62, 227: 38, 229: 26,
    }


# --------------------------------------------------------------------------- #
# Rendering & auditing helpers
# --------------------------------------------------------------------------- #


def _fact_val(panel: Any, quantity: str, item_substr: str | None = None) -> float:
    for f in panel.matter_facts:
        if f.quantity == quantity and (item_substr is None or (f.item and item_substr in f.item)):
            return float(f.value)
    raise KeyError(
        f"Fact ({quantity!r}, item~={item_substr!r}) not found in "
        f"{[(f.quantity, f.item, f.value) for f in panel.matter_facts]}"
    )


def _measured_mm(obj: Any) -> list[float]:
    w, h = obj.fig.get_size_inches()
    return [round(float(w) * 25.4, 1), round(float(h) * 25.4, 1)]


def _save_and_check(
    takeaway: str,
    panels: list[Any],
    out_path: Path,
    *,
    journal: str | None = "nature",
    columns: str = "double",
    width: str | float | None = None,
    mode: str = "explain",
    style: str | None = None,
    layout: list[list[str]] | None = None,
    source: str = SOURCE_SYN,
) -> dict[str, Any]:
    render_kw: dict[str, Any] = {
        "mode": mode,
        "layout": layout,
        "source": source,
    }
    if journal is not None:
        render_kw["journal"] = journal
        render_kw["columns"] = columns
    elif width is not None:
        render_kw["width"] = width
    if style is not None:
        render_kw["style"] = style
    rendered = mm.render(takeaway, *panels, **render_kw)
    audit = mm.check_matter(rendered)
    blocking = [i for i in audit["issues"] if i.get("blocks_ship")]
    mismatches = [i for i in audit["issues"] if i.get("rule") == "claim_number_mismatch"]
    cross_sample = [i for i in audit["issues"] if i.get("rule") == "matter_cross_sample_value"]
    raw_markup = [i for i in audit["issues"] if i.get("rule") == "matter_raw_markup"]
    assert audit["ship"] is True, f"{out_path.name}: ship=False; blocking={blocking}"
    assert not mismatches, f"{out_path.name}: claim_number_mismatch={mismatches}"
    assert not cross_sample, f"{out_path.name}: matter_cross_sample_value={cross_sample}"
    assert not raw_markup, f"{out_path.name}: matter_raw_markup={raw_markup}"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    rendered.save(out_path)
    dims = _measured_mm(rendered)
    plt.close(rendered.fig)
    return {
        "file": out_path.name,
        "size_mm": dims,
        "ship": audit["ship"],
        "n_issues": len(audit["issues"]),
        "takeaway": takeaway,
    }


# --------------------------------------------------------------------------- #
# Build Plate J outputs
# --------------------------------------------------------------------------- #


def build(out_dir: Path = OUT) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []

    # 1. Split-tile periodic tables: 2-way diagonal + 4-way quadrant (Nature double)
    p_s2 = mm.periodic_table(
        _split2_bulk_modulus(),
        label="Bulk modulus K",
        unit="GPa",
        split_labels=("DFT", "MLIP"),
        vmin=0.0,
        vmax=470.0,
        include_f_block=False,
        highlight=["Os", "C"],
        title="2-way diagonal split: DFT vs MLIP bulk modulus",
    )
    p_s4 = mm.periodic_table(
        _split4_mlip_mae(),
        label="Formation-energy MAE",
        unit="meV/atom",
        split_labels=("MACE", "SevenNet", "CHGNet", "M3GNet"),
        vmin=0.0,
        vmax=105.0,
        include_f_block=False,
        highlight=["Mn", "Al"],
        title="4-way quadrant split: per-element MAE across four MLIPs",
    )
    os_gap = _fact_val(p_s2, "largest_split_difference")
    mace_max = _fact_val(p_s4, "maximum", "MACE")
    m3g_max = _fact_val(p_s4, "maximum", "M3GNet")
    head_splits = (
        f"Split periodic tables contrast DFT vs MLIP bulk modulus (max gap {os_gap:.0f} GPa on Os) "
        f"and four MLIPs (peak MAE {mace_max:.0f} vs {m3g_max:.0f} meV/atom)"
    )
    results.append(
        _save_and_check(
            head_splits,
            [p_s2, p_s4],
            out_dir / "plate_j_ptable_splits.png",
            layout=[["a"], ["b"]],
        )
    )

    # 2. Histogram-in-tile periodic table (Nature double)
    p_hist = mm.periodic_table(
        _hist_formation_energies(),
        tile_mode="hist",
        bins=8,
        x_range=(-3.5, 0.5),
        label="Formation energy",
        unit="eV/atom",
        fmt=".1f",
        include_f_block=False,
        highlight=["F", "O", "Au"],
        title="Per-element formation-energy distributions (shared −3.5 to 0.5 eV/atom axis)",
    )
    g_med = _fact_val(p_hist, "global_median")
    g_iqr = _fact_val(p_hist, "global_iqr")
    n_el_h = round(_fact_val(p_hist, "elements_covered"))
    head_hist = (
        f"Histogram tiles span {n_el_h} elements with global median {g_med:.2f} eV/atom "
        f"(IQR {g_iqr:.2f} eV/atom); halides and oxides sit lowest"
    )
    results.append(
        _save_and_check(
            head_hist,
            [p_hist],
            out_dir / "plate_j_ptable_hists.png",
        )
    )

    # 3. Scatter-in-tile periodic table with y = x parity line (Nature double)
    p_scat = mm.periodic_table(
        _scatter_parity_by_element(),
        tile_mode="scatter",
        parity_line=True,
        x_range=(-3.5, 0.5),
        y_range=(-3.5, 0.5),
        x_label="DFT ΔHf",
        y_label="MLIP ΔHf",
        label="MLIP parity",
        unit="eV/atom",
        fmt=".1f",
        include_f_block=False,
        highlight=["Si", "Mn"],
        title="Per-element MLIP vs DFT formation-energy parity (y = x diagonal)",
    )
    g_r = _fact_val(p_scat, "global_pearson_r")
    g_mae = _fact_val(p_scat, "global_mae")
    n_pts = round(_fact_val(p_scat, "total_points"))
    head_scat = (
        f"Scatter tiles inspect {n_pts} pairs (r = {g_r:.3f}, MAE = {g_mae:.2f} eV/atom): "
        "main-group Si stays tight while open-shell Mn widens"
    )
    results.append(
        _save_and_check(
            head_scat,
            [p_scat],
            out_dir / "plate_j_ptable_scatter.png",
        )
    )

    # 4. Chemical potential diagram (Li–Co–O) + FCC Si Brillouin zone (light & obsidian dark)
    cp_ex = mm.chem_pot.example()
    p_cp = mm.chem_pot(
        cp_ex["domains"],
        xlabel="Li",
        ylabel="O",
        limits=cp_ex["limits"],
        highlight="LiCoO2",
        title="Li–Co–O chemical potential stability domains",
    )
    si_cell, si_kpath, si_segs = _fcc_si_cell_and_kpath()
    p_bz = mm.brillouin_zone(
        si_cell,
        k_path=si_kpath,
        segments=si_segs,
        title="FCC Si first Brillouin zone (Γ–X–W–K–Γ–L)",
    )
    cp_area = _fact_val(p_cp, "stability_area")
    bz_faces = round(_fact_val(p_bz, "bz_faces"))
    bz_vol = _fact_val(p_bz, "bz_volume")
    head_cp_bz = (
        f"LiCoO₂ spans {cp_area:.2f} eV² in Li–O chemical potential; "
        f"FCC Si Brillouin zone has {bz_faces} faces (V = {bz_vol:.2f} Å⁻³)"
    )

    results.append(
        _save_and_check(
            head_cp_bz,
            [p_cp, p_bz],
            out_dir / "plate_j_chem_pot_bz.png",
            journal="nature",
            columns="double",
            mode="explain",
            layout=[["a", "b"]],
        )
    )

    # Dark obsidian 16:9 slide version (fresh panels for independent slide sizing)
    p_cp_dark = mm.chem_pot(
        cp_ex["domains"],
        xlabel="Li",
        ylabel="O",
        limits=cp_ex["limits"],
        highlight="LiCoO2",
        title="Li–Co–O chemical potential domains",
    )
    p_bz_dark = mm.brillouin_zone(
        si_cell,
        k_path=si_kpath,
        segments=si_segs,
        title="FCC Si Brillouin zone (Γ–X–W–K–Γ–L)",
    )
    results.append(
        _save_and_check(
            head_cp_bz,
            [p_cp_dark, p_bz_dark],
            out_dir / "plate_j_chem_pot_bz_dark.png",
            journal=None,
            width="slide",
            mode="explain",
            style="obsidian",
            layout=[["a", "b"]],
        )
    )

    # 5. Cumulative error (4 MLIPs + 43 meV/atom threshold) + 7-system spacegroup bar
    p_cum = mm.cumulative_error(
        _matbench_cumulative_errors(),
        unit="meV/atom",
        threshold=43.0,
        threshold_label="1 kcal/mol",
        highlight="MACE",
        max_error=140.0,
        title="Cumulative error across four MLIPs",
    )
    p_spg = mm.spacegroup_bar(
        _seven_system_spacegroups(),
        title="Crystal symmetry across 1,000 structures",
    )
    mace_pct = _fact_val(p_cum, "fraction_within_threshold", "MACE")
    m3g_pct = _fact_val(p_cum, "fraction_within_threshold", "M3GNet")
    centro_pct = _fact_val(p_spg, "centrosymmetric_fraction")
    head_cum_spg = (
        f"MACE hits 43 meV/atom on {mace_pct:.1f}% of structures (vs {m3g_pct:.1f}% for M3GNet); "
        f"{centro_pct:.1f}% of the 7-system dataset is centrosymmetric"
    )
    results.append(
        _save_and_check(
            head_cum_spg,
            [p_cum, p_spg],
            out_dir / "plate_j_cumulative_spacegroup.png",
            journal="nature",
            columns="double",
            mode="explain",
            layout=[["a", "b"]],
        )
    )

    return results


def main() -> int:
    res = build(OUT)
    for item in res:
        w, h = item["size_mm"]
        print(f"{item['file']}: {w:.1f} × {h:.1f} mm | ship={item['ship']} | issues={item['n_issues']}")
        print(f"  takeaway: {item['takeaway']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
