"""Plate D, an MLIP benchmark an agent can defend: every number in the text is a computed fact.

All data are SYNTHETIC, generated below with fixed seeds from stated parameters, so the
panels' recovered values can be compared with the generating ones (``__main__`` prints both):

* a held-out test set of 25,000 structures and 80,000 atoms of 24 elements (240,000 force
  components); reference forces Laplace-distributed (scale 0.6 eV/Å); model force errors
  Laplace-distributed with a per-element scale ``SIGMA_F`` (meV/Å), plus 0.3% outliers at
  ten times that scale; energy errors Laplace with scale 6 meV/atom;
* learning curves for an equivariant and an invariant family (5 repeats, 7 sizes): power laws
  N^-0.45 and N^-0.30, the equivariant one passing through the parity panel's force MAE at
  the largest size (the parity model is that model), with 4% log-normal scatter;
* phonons of a rock-salt binary along Γ-X-K-Γ-L from a diatomic-chain model; the model's
  transverse force constant is 8% soft and its longitudinal-optical one 3% soft.

The force parity holds 240,000 pairs; its saved spec holds a binned density and the metrics,
not the points. ``__main__`` prints the spec size and shows that a headline whose MAE is off
by a few meV/Å does not ship.

    .venv/bin/python gallery/plate_d_mlip_benchmark.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mintmatter as mm
import numpy as np

from mintfig.specs import JOURNALS

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
PLATE = "plate_d"
JOURNAL, COLUMNS = "nature", "double"

# Stated generating parameters.
N_STRUCTURES, N_ATOMS = 25_000, 80_000
F_SCALE = 0.6  # eV/Å, Laplace scale of reference force components
SIGMA_E = 6.0  # meV/atom, Laplace scale of energy errors
OUTLIER_FRACTION, OUTLIER_FACTOR = 0.003, 10.0
SIGMA_F = {  # meV/Å, Laplace scale of force errors per element
    "H": 20, "Li": 12, "C": 30, "N": 32, "O": 28, "F": 22, "Na": 14, "Mg": 16, "Al": 18, "Si": 24,
    "P": 30, "S": 34, "Cl": 22, "K": 15, "Ca": 17, "Ti": 40, "V": 44, "Cr": 48, "Mn": 52, "Fe": 58,
    "Co": 50, "Ni": 46, "Cu": 38, "Zn": 26,
}  # fmt: skip
ABUNDANCE = {"O": 8, "Li": 3, "H": 2, "C": 2, "S": 2, "P": 1.5, "F": 1.2, "Si": 1.5}  # relative; others 1
N_TRAIN = [100, 300, 1_000, 3_000, 10_000, 30_000, 100_000]
EXPONENTS = {"Equivariant": -0.45, "Invariant": -0.30}
INVARIANT_FACTOR = 1.9  # invariant / equivariant error at the largest size
TARGET = 45.0  # meV/Å, the accuracy the benchmark asks for
SOFT_TA, SOFT_LO = 0.92, 0.97  # model / reference force constants


def test_set(seed: int = 11) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    els = list(SIGMA_F)
    w = np.array([ABUNDANCE.get(e, 1.0) for e in els])
    atom_el = rng.choice(len(els), size=N_ATOMS, p=w / w.sum())
    comp_el = np.repeat(atom_el, 3)
    f_ref = rng.laplace(0.0, F_SCALE, comp_el.size)
    sig = np.array([SIGMA_F[e] for e in els])[comp_el] / 1000.0
    err = rng.laplace(0.0, 1.0, comp_el.size) * sig
    out = rng.random(comp_el.size) < OUTLIER_FRACTION
    err[out] *= OUTLIER_FACTOR
    centres = rng.choice([-7.6, -5.4, -3.6], size=N_STRUCTURES, p=[0.35, 0.4, 0.25])
    e_ref = centres + rng.normal(0.0, 0.7, N_STRUCTURES)
    e_pred = e_ref + rng.laplace(0.0, SIGMA_E / 1000.0, N_STRUCTURES)
    return {"f_ref": f_ref, "f_pred": f_ref + err, "groups": np.array(els)[comp_el],
            "e_ref": e_ref, "e_pred": e_pred}  # fmt: skip


def learning_curves(final_mae: float, seed: int = 5) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = np.asarray(N_TRAIN, float)
    out = {}
    for name, b in EXPONENTS.items():
        end = final_mae * (INVARIANT_FACTOR if name == "Invariant" else 1.0)
        mean = end * (n / n[-1]) ** b
        out[name] = mean[None, :] * np.exp(rng.normal(0.0, 0.04, (5, n.size)))
    return out


def phonons(n_seg: int = 60) -> dict[str, Any]:
    """Diatomic-chain branches along Γ-X-K-Γ-L for a rock-salt binary (THz)."""
    m1, m2 = 24.3, 16.0  # amu, an MgO-like pair
    # One (longitudinal, transverse) force-constant pair for the whole path, so branches meet at
    # Γ, X and K; each segment runs between reduced wave numbers k0 -> k1 (zone boundary = 1).
    cl, ct = 1.0, 0.55
    segs = [("Γ", "X", 0.0, 1.0), ("X", "K", 1.0, 0.9), ("K", "Γ", 0.9, 0.0), ("Γ", "L", 0.0, 0.95)]
    scale = 1150.0

    def branches(k: np.ndarray, c: float) -> tuple[np.ndarray, np.ndarray]:
        s = 1.0 / m1 + 1.0 / m2
        root = np.sqrt(np.maximum(s * s - 4.0 * np.sin(k * math.pi / 2.0) ** 2 / (m1 * m2), 0.0))
        return np.sqrt(scale * c * (s - root)), np.sqrt(scale * c * (s + root))

    def build(soft_t: float, soft_lo: float) -> np.ndarray:
        rows = []
        for i, (_, _, k0, k1) in enumerate(segs):
            k = np.linspace(k0, k1, n_seg, endpoint=i == len(segs) - 1)
            la, lo = branches(k, cl)
            ta, to = branches(k, ct * soft_t)
            lo = lo * math.sqrt(soft_lo)
            rows.append(np.vstack([ta * 0.98, ta, la, to * 0.99, to, lo]))
        return np.sort(np.hstack(rows), axis=0)

    q = np.concatenate([np.linspace(i, i + 1, n_seg, endpoint=i == len(segs) - 1) for i in range(len(segs))])
    ticks = [(0.0, "Γ"), (1.0, "X"), (2.0, "K"), (3.0, "Γ"), (4.0, "L")]
    return {"q": q, "ref": build(1.0, 1.0), "model": build(SOFT_TA, SOFT_LO),
            "ticks": ticks}  # fmt: skip


def _facts(panel: Any) -> list[Any]:
    return list(panel.matter_facts)


def _f(facts: list[Any], quantity: str, item: Any = None) -> Any:
    return next(f for f in facts if f.quantity == quantity and f.item == item)


_3D = {"Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn"}


def _ptable_title(by_el: dict[str, float], worst: str, hi: float, best: str, lo: float) -> str:
    """Name the 3d metals only when the data say they are worse than the rest."""
    tm = [v for e, v in by_el.items() if e in _3D]
    rest = [v for e, v in by_el.items() if e not in _3D]
    lead = "3d metals carry the largest force errors" if tm and rest and min(tm) > np.median(rest) else "Force error by element"
    return f"{lead}: {worst} {hi:.0f} meV/Å, {best} {lo:.0f} meV/Å"


def panels(ts: dict[str, Any]) -> tuple[list[Any], dict[str, Any]]:
    ekw = {"y_true": ts["e_ref"], "y_pred": ts["e_pred"], "xlabel": "DFT energy (eV/atom)", "ylabel": "MLIP energy (eV/atom)",
               "unit": "eV/atom", "error_unit": "meV/atom", "show_error_inset": False}  # fmt: skip
    ef = _facts(mm.parity_density(**ekw))
    e_mae, n_e = _f(ef, "mae").value, int(_f(ef, "n_points").value)
    energy = mm.parity_density(**ekw, title=f"Energies of {n_e:,} structures: MAE {e_mae:.1f} meV/atom")
    fkw = {"y_true": ts["f_ref"], "y_pred": ts["f_pred"], "groups": ts["groups"], "tolerance": 100.0,
               "xlabel": "DFT force component (eV/Å)", "ylabel": "MLIP force component (eV/Å)"}  # fmt: skip
    ff = _facts(mm.parity_density(**fkw))
    f_mae, n_f, r2 = _f(ff, "mae").value, int(_f(ff, "n_points").value), _f(ff, "r2").value
    force = mm.parity_density(**fkw, title=f"Forces, {n_f:,} components: MAE {f_mae:.1f} meV/Å")
    # Per-element MAE for every element: the panel's facts list the 12 largest groups, its
    # computed group metrics hold all of them.
    by_el = {str(g): float(m["mae"]) for g, m in mm.data(mm.parity_density(**fkw))["group_metrics"].items()}
    pf = _facts(mm.periodic_table(by_el, label="Force MAE", unit="meV/Å", include_f_block=False))
    hi = next(f for f in pf if f.quantity == "maximum")
    lo = next(f for f in pf if f.quantity == "minimum")
    worst, best = str(hi.item), str(lo.item)
    ptable = mm.periodic_table(by_el, label="Force MAE", unit="meV/Å", include_f_block=False, fmt=".0f",
                               title=_ptable_title(by_el, worst, hi.value, best, lo.value),
                               highlight=[worst, best])  # fmt: skip
    lc_data = learning_curves(f_mae)
    lkw = {"n_train": N_TRAIN, "errors": lc_data, "band": "std", "target": TARGET, "target_label": "target",
               "error_label": "Force MAE", "error_unit": "meV/Å"}  # fmt: skip
    lf = _facts(mm.learning_curve(**lkw))
    ratio = _f(lf, "data_efficiency_ratio", "Equivariant vs Invariant").value
    learning = mm.learning_curve(**lkw, title=f"The equivariant model needs {ratio:.0f}× fewer structures to reach target")
    ph = phonons()
    pkw = {"q_dist": ph["q"], "frequencies": ph["ref"], "overlay": ph["model"], "q_ticks": ph["ticks"], "name": "DFT",
               "overlay_name": "MLIP"}  # fmt: skip
    phf = _facts(mm.phonon(**pkw))
    rms = _f(phf, "rms_frequency_difference", "MLIP vs DFT").value
    mx = _f(phf, "max_frequency_difference", "MLIP vs DFT").value
    below = "below" in str(_f(phf, "max_frequency_difference", "MLIP vs DFT").method)
    phonon = mm.phonon(**pkw, title=(f"MLIP phonons run soft: {rms:.2f} THz RMS, up to {mx:.2f} THz below DFT" if below
                                     else f"MLIP phonons: {rms:.2f} THz RMS, at most {mx:.2f} THz from DFT"))
    values = {"e_mae": e_mae, "n_e": n_e, "f_mae": f_mae, "n_f": n_f, "r2": r2, "by_element": by_el,
              "ratio": ratio, "phonon_rms": rms, "phonon_max": mx, "worst": worst, "best": best}  # fmt: skip
    return [energy, force, learning, ptable, phonon], values


def takeaway(v: dict[str, Any], f_mae: float | None = None) -> str:
    m = v["f_mae"] if f_mae is None else f_mae
    # The count stays in panel b's title: with two parity panels in one figure the claim check
    # does not bind a count to either n (reported to the library lane).
    return f"The MLIP predicts held-out forces to {m:.1f} meV/Å MAE and energies to {v['e_mae']:.1f} meV/atom"


SOURCE = "All data synthetic, generated from stated parameters with fixed seeds (see the plate script)."
LAYOUT = [["a", "a", "b", "b", "c", "c"], ["d", "d", "d", "d", "e", "e"]]


def render(ps: list[Any], head: str, mode: str) -> Any:
    return mm.render(head, *ps, journal=JOURNAL, columns=COLUMNS, mode=mode, layout=LAYOUT, source=SOURCE)


def _audit(obj: Any) -> dict[str, Any]:
    return obj.audit() if isinstance(obj, mm.Manuscript) else mm.check_matter(obj)


def _save_png(obj: Any, path: Path) -> None:
    exp = getattr(obj, "explanation", obj)
    spec = obj.spec if isinstance(obj, mm.Manuscript) else exp.spec
    with exp.theme.rc_context(spec):
        obj.fig.savefig(path, dpi=300, facecolor=exp.theme.background)


def build(out_dir: str | Path | None = None) -> dict[str, Any]:
    ts = test_set()
    ps, values = panels(ts)
    head = takeaway(values)
    out: dict[str, Any] = {"plate": "D", "journal": JOURNAL, "columns": COLUMNS,
                           "width_mm": JOURNALS[JOURNAL].resolve_width_mm(COLUMNS)}  # fmt: skip
    ship, sizes, blocking, figs = {}, {}, {}, {}
    for mode in ("explain", "manuscript"):
        obj = render(ps, head, mode)
        rep = _audit(obj)
        figs[mode] = obj
        ship[mode] = bool(rep["ship"])
        blocking[mode] = [f"{i['rule']}: {i['message']}" for i in rep["issues"] if i.get("blocks_ship")]
        sizes[mode] = [round(obj.fig.get_figwidth() * 25.4, 1), round(obj.fig.get_figheight() * 25.4, 1)]
    exp = figs["explain"]
    spec_text = json.dumps(exp.to_spec(), ensure_ascii=False)
    out.update({
        "ship": ship, "blocking": blocking, "sizes_mm": sizes, "takeaway": exp.takeaway,
        "facts": {k: [f.to_dict() for f in v] for k, v in mm.facts(exp).items()}, "values": values,
        "spec_bytes": len(spec_text.encode("utf-8")),
        "raw_bytes": int(ts["f_ref"].nbytes + ts["f_pred"].nbytes + ts["e_ref"].nbytes + ts["e_pred"].nbytes),
    })  # fmt: skip
    if out_dir is not None:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        _save_png(figs["explain"], d / f"{PLATE}_explain.png")
        _save_png(figs["manuscript"], d / f"{PLATE}_manuscript.png")
        bundle = figs["manuscript"].bundle(d / f"{PLATE}_bundle")  # writes spec.json with the figure
        out["spec_path"] = str(Path(bundle.out_dir) / "spec.json")
        out["spec_bytes"] = Path(out["spec_path"]).stat().st_size
        out["paths"] = {"explain": str(d / f"{PLATE}_explain.png"), "manuscript": str(d / f"{PLATE}_manuscript.png"),
                        "bundle": str(bundle.out_dir)}  # fmt: skip
        (d / f"{PLATE}.json").write_text(json.dumps(
            {k: out[k] for k in ("plate", "journal", "columns", "ship", "takeaway", "facts", "sizes_mm")},
            indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")  # fmt: skip
    out["_panels"] = ps
    plt.close("all")
    return out


def main() -> int:
    res = build(OUT)
    v = res["values"]
    print(f"ship: {res['ship']}  sizes (mm): {res['sizes_mm']}")
    for mode, b in res["blocking"].items():
        for msg in b:
            print(f"  blocking ({mode}): {msg}")
    print(f"takeaway: {res['takeaway']}")
    print("generating value -> recovered (per-element force MAE, meV/Å; Laplace scale × (1 + outliers))")
    expect = 1.0 + OUTLIER_FRACTION * (OUTLIER_FACTOR - 1.0)
    for el, s in SIGMA_F.items():
        print(f"  {el:>2}: {s * expect:5.1f} -> {v['by_element'][el]:5.1f}")
    print(f"energy MAE: {SIGMA_E:.1f} meV/atom -> {v['e_mae']:.2f}; force n: {3 * N_ATOMS:,} -> {v['n_f']:,}")
    ph = phonons()
    d = ph["model"] - ph["ref"]
    print(f"phonon: generated (TA constant ×{SOFT_TA}, LO ×{SOFT_LO}) RMS {np.sqrt(np.mean(d * d)):.3f} THz, "
          f"max {np.abs(d).max():.2f} THz -> recovered RMS {v['phonon_rms']:.3f} THz, max {v['phonon_max']:.2f} THz")
    print(f"spec size: {res['spec_bytes'] / 1024:.0f} kB on disk ({res['spec_path']}); the raw pairs are "
          f"{res['raw_bytes'] / 1e6:.1f} MB as float64")
    # A headline whose MAE is off by 3 meV/Å: the claim check blocks it.
    wrong = takeaway(v, v["f_mae"] + 3.0)
    rep = mm.check_matter(render(res["_panels"], wrong, "explain"))
    hits = [i for i in rep["issues"] if str(i.get("rule", "")).startswith("claim_number")]
    print(f"wrong headline {wrong!r}: ship {rep['ship']}")
    for i in hits:
        print(f"   {i['rule']} (blocks_ship={i.get('blocks_ship')}): {i['message']}")
    for p in res.get("paths", {}).values():
        print(p)
    plt.close("all")
    return 0


if __name__ == "__main__":
    sys.exit(main())
