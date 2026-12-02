"""Plate I, pymatviz widget handoff: MatterViz widgets to ship-gated publication plates.

Demonstrates ``mm.from_pymatviz(...)`` with zero optional dependencies (duck-typed
``StructureWidget``, ``ConvexHullWidget``, ``XrdWidget``, ``PeriodicTableWidget``, and
``TrajectoryWidget`` matching ``pymatviz.widgets`` schemas):

1. ``plate_i_pymatviz_explain.png`` & ``plate_i_pymatviz_manuscript.png``: four-panel
   Nature double-column plate combining MgO rock-salt crystal structure, Li–S binary convex
   hull, MgO Cu Kα powder diffraction, and per-element MLIP MAE across the periodic table.
2. ``plate_i_trajectory_md.png``: single ``TrajectoryWidget`` (45 periodic MD frames of
   vacancy-mediated octahedral-site Li hopping in a Li–S 2×2×2 supercell) unpacked into
   crystal structure, Li–S radial distribution ``g(r)`` (first shell at ~2.1 Å, CN ≈ 6.0),
   and PBC-unwrapped Li mean-squared displacement ``MSD(t)``.
3. ``plate_i_camera_handoff.png``: two-panel ``StructureWidget`` 3D camera handoff showing
   MgO along ``[001]`` (``camera_position=[0, 0, 12]``) and ``[111]``
   (``camera_position=[10, 10, 10]``).

All data are synthetic (standard MgO lattice constant ``a = 4.212 Å``; seeded synthetic
hull, MAE, and MD trajectories).

    MPLCONFIGDIR=/tmp/mpl-panels PYTHONPATH=src:../mintfig/src ../mintfig/.venv/bin/python gallery/plate_i_pymatviz_widgets.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import mintmatter as mm
from mintmatter.io import Structure

OUT = Path(__file__).resolve().parent / "output"
SOURCE = "Synthetic data (standard MgO a = 4.212 Å; seeded hull, MLIP MAE, and Li–S MD)"


# --------------------------------------------------------------------------- #
# Lightweight duck-typed pymatviz.widgets containers (zero optional deps)
# --------------------------------------------------------------------------- #


class StructureWidget:
    """Duck-typed ``pymatviz.widgets.StructureWidget``."""

    def __init__(
        self,
        structure: Any,
        *,
        camera_position: list[float] | None = None,
        zone_axis: list[int] | str | None = None,
    ) -> None:
        self.structure = structure
        self.camera_position = camera_position
        self.zone_axis = zone_axis


class ConvexHullWidget:
    """Duck-typed ``pymatviz.widgets.ConvexHullWidget``."""

    def __init__(self, entries: list[dict[str, Any]]) -> None:
        self.entries = entries


class XrdWidget:
    """Duck-typed ``pymatviz.widgets.XrdWidget``."""

    def __init__(
        self,
        patterns: dict[str, Any],
        *,
        radiation: str = "CuKa",
        wavelength: float = 1.54056,
    ) -> None:
        self.patterns = patterns
        self.radiation = radiation
        self.wavelength = wavelength


class PeriodicTableWidget:
    """Duck-typed ``pymatviz.widgets.PeriodicTableWidget``."""

    def __init__(
        self,
        heatmap_values: dict[str, float],
        *,
        color_scale_title: str = "Value",
        color_scale_range: tuple[float, float] | None = None,
    ) -> None:
        self.heatmap_values = heatmap_values
        self.color_scale_title = color_scale_title
        self.color_scale_range = color_scale_range


class TrajectoryWidget:
    """Duck-typed ``pymatviz.widgets.TrajectoryWidget``."""

    def __init__(self, trajectory: list[Structure], *, current_step_idx: int = 0) -> None:
        self.trajectory = trajectory
        self.current_step_idx = current_step_idx


# --------------------------------------------------------------------------- #
# Synthetic materials fixtures
# --------------------------------------------------------------------------- #


def _mgo_structure() -> Any:
    """Conventional cubic rock-salt MgO (Fm-3m, a = 4.212 Å) in pymatgen-like shape."""
    a = 4.212
    mg_frac = [(0.0, 0.0, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0)]
    o_frac = [(0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.5), (0.5, 0.5, 0.5)]
    sites = [
        SimpleNamespace(species={"Mg": 1.0}, coords=[f[0] * a, f[1] * a, f[2] * a]) for f in mg_frac
    ] + [
        SimpleNamespace(species={"O": 1.0}, coords=[f[0] * a, f[1] * a, f[2] * a]) for f in o_frac
    ]
    return SimpleNamespace(
        sites=sites,
        lattice=SimpleNamespace(matrix=np.eye(3) * a),
        get_space_group_info=lambda: ("Fm-3m", 225),
    )


def _mgo_xrd_pattern() -> Any:
    """Bragg stick pattern for rock-salt MgO (a = 4.212 Å, Cu Kα λ = 1.54056 Å)."""
    a = 4.212
    lam = 1.54056
    reflections = [
        ((1, 1, 1), 8, 10.5),
        ((2, 0, 0), 6, 100.0),
        ((2, 2, 0), 12, 52.0),
        ((3, 1, 1), 24, 4.5),
        ((2, 2, 2), 8, 15.0),
    ]
    two_theta = []
    intensities = []
    hkls = []
    d_hkls = []
    for (h, k, l_idx), mult, inten in reflections:
        d = a / math.sqrt(h * h + k * k + l_idx * l_idx)
        tt = 2.0 * math.degrees(math.asin(lam / (2.0 * d)))
        two_theta.append(round(tt, 3))
        intensities.append(inten)
        hkls.append([{"hkl": (h, k, l_idx), "multiplicity": mult}])
        d_hkls.append(round(d, 4))
    return SimpleNamespace(
        x=np.array(two_theta, dtype=float),
        y=np.array(intensities, dtype=float),
        hkls=hkls,
        d_hkls=np.array(d_hkls, dtype=float),
        wavelength=lam,
    )


def _li_s_hull_entries() -> list[dict[str, Any]]:
    """Synthetic 0 K Li–S binary convex hull entries (eV/atom)."""
    return [
        {"composition": {"S": 1}, "e_form_per_atom": 0.000, "name": "S"},
        {"composition": {"Li": 2, "S": 8}, "e_form_per_atom": -0.310, "name": "Li2S8"},
        {"composition": {"Li": 2, "S": 6}, "e_form_per_atom": -0.455, "name": "Li2S6"},
        {"composition": {"Li": 2, "S": 4}, "e_form_per_atom": -0.680, "name": "Li2S4"},
        {"composition": {"Li": 2, "S": 2}, "e_form_per_atom": -1.030, "name": "Li2S2"},
        {"composition": {"Li": 2, "S": 1}, "e_form_per_atom": -1.460, "name": "Li2S"},
        {"composition": {"Li": 3, "S": 1}, "e_form_per_atom": -1.020, "name": "Li3S"},
        {"composition": {"Li": 1}, "e_form_per_atom": 0.000, "name": "Li"},
    ]


def _mlip_element_mae() -> dict[str, float]:
    """Synthetic per-element MLIP formation-energy MAE (meV/atom) across 44 elements."""
    return {
        "Li": 18, "Be": 26, "B": 31, "C": 29, "N": 34, "O": 22, "F": 24,
        "Na": 16, "Mg": 15, "Al": 12, "Si": 14, "P": 23, "S": 21, "Cl": 25,
        "K": 19, "Ca": 17, "Sc": 24, "Ti": 28, "V": 46, "Cr": 58, "Mn": 64,
        "Fe": 52, "Co": 44, "Ni": 36, "Cu": 21, "Zn": 18, "Ga": 19, "Ge": 22,
        "Se": 27, "Sr": 20, "Y": 26, "Zr": 29, "Nb": 41, "Mo": 54, "Ru": 49,
        "Rh": 38, "Pd": 30, "Ag": 22, "Sn": 24, "Sb": 33, "Ba": 23, "Ta": 45,
        "W": 61, "Pt": 35, "Au": 27, "Pb": 29,
    }


def _li_s_md_trajectory(n_frames: int = 45, seed: int = 2026) -> TrajectoryWidget:
    """45-frame periodic MD trajectory of vacancy-mediated octahedral Li hopping in Li–S.

    A 2×2×2 rock-salt S sublattice (a_unit = 4.20 Å, box L = 8.40 Å) has 32 S sites and 32
    octahedral interstices, each coordinated by 6 S neighbours at exact distance a_unit/2 =
    2.10 Å. Twenty-four Li ions occupy octahedral sites (25% vacancies) and hop between
    nearest-neighbour vacant octahedral sites (2.97 Å jump < L/2 = 4.20 Å) with thermal
    vibrations around each site, keeping Li strictly away from S so first-shell g(r) peaks
    cleanly around 2.1 Å with CN ≈ 6.0 while Li MSD grows diffusively.
    """
    rng = np.random.default_rng(seed)
    a_unit = 4.20
    box = 2.0 * a_unit  # 8.40 Å
    cell = np.eye(3) * box

    fcc_s = [(0.0, 0.0, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0)]
    fcc_oct = [(0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.5), (0.5, 0.5, 0.5)]

    s_sites: list[list[float]] = []
    oct_sites: list[list[float]] = []
    for ix in range(2):
        for iy in range(2):
            for iz in range(2):
                for fx, fy, fz in fcc_s:
                    s_sites.append([(ix + fx) * a_unit, (iy + fy) * a_unit, (iz + fz) * a_unit])
                for fx, fy, fz in fcc_oct:
                    oct_sites.append([(ix + fx) * a_unit, (iy + fy) * a_unit, (iz + fz) * a_unit])

    s_arr = np.asarray(s_sites, dtype=float)
    oct_arr = np.asarray(oct_sites, dtype=float)
    n_oct = len(oct_arr)

    # Precompute nearest-neighbour octahedral adjacency (distance = a_unit / sqrt(2) ≈ 2.97 Å)
    nn_dist = a_unit / math.sqrt(2.0)
    neighbors: list[list[int]] = [[] for _ in range(n_oct)]
    for i in range(n_oct):
        diff = oct_arr - oct_arr[i]
        diff -= box * np.round(diff / box)
        dists = np.linalg.norm(diff, axis=1)
        neighbors[i] = [int(j) for j in range(n_oct) if 0.5 < dists[j] < nn_dist + 0.15]

    # Occupy 24 of 32 octahedral sites with Li (8 vacancies -> rapid hopping)
    occ_idx = rng.permutation(n_oct)[:24].tolist()
    occupied = set(occ_idx)
    symbols = ("S",) * len(s_arr) + ("Li",) * len(occ_idx)

    frames: list[Structure] = []
    for step in range(n_frames):
        if step > 0:
            # Attempt hops for a shuffled subset of Li ions to adjacent vacant octahedral sites
            order = rng.permutation(len(occ_idx))
            hops_done = 0
            for li_i in order:
                if hops_done >= 6:
                    break
                cur = occ_idx[li_i]
                vac = [nb for nb in neighbors[cur] if nb not in occupied]
                if vac:
                    nxt = int(vac[int(rng.integers(0, len(vac)))])
                    occupied.remove(cur)
                    occupied.add(nxt)
                    occ_idx[li_i] = nxt
                    hops_done += 1

        s_pos = (s_arr + rng.normal(0.0, 0.055, s_arr.shape)) % box
        li_centers = oct_arr[occ_idx]
        li_pos = (li_centers + rng.normal(0.0, 0.085, li_centers.shape)) % box
        cart = np.vstack([s_pos, li_pos])
        frames.append(Structure(symbols=symbols, cart=cart, cell=cell))

    return TrajectoryWidget(frames, current_step_idx=0)


# --------------------------------------------------------------------------- #
# Rendering & auditing helpers
# --------------------------------------------------------------------------- #


def _fact_val(panel: Any, quantity: str) -> float:
    for f in panel.matter_facts:
        if f.quantity == quantity:
            return float(f.value)
    raise KeyError(f"Fact {quantity!r} not found in {[f.quantity for f in panel.matter_facts]}")


def _measured_mm(obj: Any) -> list[float]:
    w, h = obj.fig.get_size_inches()
    return [round(float(w) * 25.4, 1), round(float(h) * 25.4, 1)]


def _save_and_check(
    takeaway: str,
    panels: list[Any],
    out_path: Path,
    *,
    mode: str = "explain",
    layout: list[list[str]] | None = None,
    source: str = SOURCE,
) -> dict[str, Any]:
    rendered = mm.render(
        takeaway,
        *panels,
        journal="nature",
        columns="double",
        mode=mode,
        layout=layout,
        source=source,
    )
    audit = mm.check_matter(rendered)
    blocking = [i for i in audit["issues"] if i.get("blocks_ship")]
    mismatches = [i for i in audit["issues"] if i.get("rule") == "claim_number_mismatch"]
    raw_markup = [i for i in audit["issues"] if i.get("rule") == "matter_raw_markup"]
    assert audit["ship"] is True, f"{out_path.name}: ship=False; blocking={blocking}"
    assert not mismatches, f"{out_path.name}: claim_number_mismatch={mismatches}"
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
# Build Plate I outputs
# --------------------------------------------------------------------------- #


def build(out_dir: Path = OUT) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []

    # 1. Four-panel widget plate (explain + manuscript)
    w_struct = StructureWidget(_mgo_structure(), zone_axis=[1, 0, 0])
    w_hull = ConvexHullWidget(_li_s_hull_entries())
    w_xrd = XrdWidget({"MgO": _mgo_xrd_pattern()}, radiation="Cu Kα", wavelength=1.54056)
    w_pt = PeriodicTableWidget(
        _mlip_element_mae(),
        color_scale_title="MLIP MAE",
        color_scale_range=(0.0, 70.0),
    )

    p_crys = mm.from_pymatviz(w_struct, title="MgO rock-salt (Fm-3m)")
    p_hull = mm.from_pymatviz(w_hull, title="Li–S binary convex hull")
    p_xrd = mm.from_pymatviz(w_xrd, title="MgO powder XRD (Cu Kα)")
    p_pt = mm.from_pymatviz(
        w_pt,
        unit="meV/atom",
        include_f_block=False,
        highlight=["Al", "Mn"],
        title="MLIP error across elements",
    )

    a_val = _fact_val(p_crys, "cell_a")
    e_hull_min = _fact_val(p_hull, "formation_energy")
    max_mae = _fact_val(p_pt, "maximum")
    min_mae = _fact_val(p_pt, "minimum")

    head_widgets = (
        f"Four pymatviz widgets compile to one ship-gated plate: MgO (a = {a_val:.3f} Å), "
        f"Li₂S hull ({e_hull_min:.2f} eV/atom), and MLIP MAE ({min_mae:.0f}–{max_mae:.0f} meV/atom)"
    )

    results.append(
        _save_and_check(
            head_widgets,
            [p_crys, p_hull, p_xrd, p_pt],
            out_dir / "plate_i_pymatviz_explain.png",
            mode="explain",
            layout=[["a", "b"], ["c", "d"]],
        )
    )
    results.append(
        _save_and_check(
            head_widgets,
            [p_crys, p_hull, p_xrd, p_pt],
            out_dir / "plate_i_pymatviz_manuscript.png",
            mode="manuscript",
            layout=[["a", "b"], ["c", "d"]],
        )
    )

    # 2. Single TrajectoryWidget -> 3-panel MD plate (structure + rdf + msd)
    traj_w = _li_s_md_trajectory(n_frames=45, seed=2026)
    p_md_crys = mm.from_pymatviz(
        traj_w,
        mode="structure",
        frame=0,
        azim=32.0,
        elev=20.0,
        atom_colors={"Li": "#2E9E6B", "S": "#E2B12C"},
        title="Li–S 2×2×2 supercell (t = 0)",
    )
    p_md_rdf = mm.from_pymatviz(
        traj_w,
        mode="rdf",
        pair=("Li", "S"),
        r_max=4.15,
        n_bins=95,
        title="Li–S radial distribution g(r)",
    )
    p_md_msd = mm.from_pymatviz(
        traj_w,
        mode="msd",
        species="Li",
        dt_ps=0.05,
        labels=["Li"],
        title="PBC-unwrapped Li MSD",
    )

    r1 = _fact_val(p_md_rdf, "first_peak_position")
    cn = _fact_val(p_md_rdf, "coordination_number")
    diff_d = _fact_val(p_md_msd, "diffusion_coefficient")
    assert 1.95 <= r1 <= 2.25, f"Expected Li-S first shell ~2.1 Å, got {r1:.3f} Å"
    assert 5.5 <= cn <= 6.5, f"Expected octahedral CN ≈ 6.0, got {cn:.2f}"

    head_md = (
        f"One TrajectoryWidget yields crystal, Li–S shell (r = {r1:.2f} Å, CN = {cn:.1f}), "
        f"and Li diffusion (D = {diff_d:.2e} cm²/s)"
    )
    results.append(
        _save_and_check(
            head_md,
            [p_md_crys, p_md_rdf, p_md_msd],
            out_dir / "plate_i_trajectory_md.png",
            mode="explain",
            layout=[["a", "b", "c"]],
            source="Synthetic 45-frame periodic MD (2×2×2 rock-salt Li–S supercell, dt = 0.05 ps)",
        )
    )

    # 3. Camera orientation handoff: [001] vs [111] via StructureWidget.camera_position
    mgo = _mgo_structure()
    w_001 = StructureWidget(mgo, camera_position=[0.0, 0.0, 12.0])
    w_111 = StructureWidget(mgo, camera_position=[10.0, 10.0, 10.0])
    p_001 = mm.from_pymatviz(w_001, title="MgO from camera [0, 0, 12] ([001])")
    p_111 = mm.from_pymatviz(w_111, title="MgO from camera [10, 10, 10] ([111])")

    # Verify bidirectional payload preserves camera_position
    for p_cam in (p_001, p_111):
        pay = mm.to_pymatviz_payload(p_cam)
        assert pay["widget"] == "StructureWidget" and "camera_position" in pay["kwargs"]

    head_cam = f"StructureWidget camera orientation hands off exact [001] and [111] views of MgO (a = {a_val:.3f} Å)"
    results.append(
        _save_and_check(
            head_cam,
            [p_001, p_111],
            out_dir / "plate_i_camera_handoff.png",
            mode="explain",
            layout=[["a", "b"]],
            source="Standard rock-salt MgO (Fm-3m, a = 4.212 Å) via StructureWidget camera vectors",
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
