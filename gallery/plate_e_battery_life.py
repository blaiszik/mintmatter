"""Plate E, a battery cell's life: one synthetic cell model, five panels that agree.

All data are SYNTHETIC, generated below from one stated cell model (a layered-oxide cathode
half cell against Li, cycled at C/2 between 3.0 and 4.3 V):

* 12.0 mg active material, 185 mAh/g at the first C/2 cycle;
* capacity retention 1 − 3.0e-4 (n − 1) − 6.7e-7 (n − 1)² over 300 cycles;
* coulombic efficiency 88% on cycle 1, then 99.85% − 0.4% exp(−n/30);
* R_s = 3.5 Ω and R_ct = 15 Ω (1 + 0.006 n); the voltage curves sit ±I (R_s + R_ct) about
  an open-circuit curve with redox features at 3.72, 4.02 and 4.18 V, so the growing
  hysteresis and the impedance arcs come from the same resistances;
* rate test on the same model: capacity ∝ 1 / (1 + (r / 4 C)^1.4), 5 cycles per rate,
  0.3% Gaussian scatter (seed 4);
* impedance after formation and after 300 cycles: R_s + (R_ct ‖ C_dl = 20 µF) + Warburg
  (σ = 8 Ω s^-1/2), 100 kHz to 10 mHz (8 points per decade), 0.5% Gaussian noise
  (seeds 9, 10).

The cycling data are written to a BioLogic EC-Lab ``.mpt`` text export and read back with
``mm.read``; the voltage curves, dQ/dV and the cycling panel are all built from that file.

    .venv/bin/python gallery/plate_e_battery_life.py
"""

from __future__ import annotations

import json
import sys
import tempfile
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
PLATE = "plate_e"
JOURNAL, COLUMNS = "nature_energy", "double"

# The cell model (stated parameters).
MASS_MG = 12.0
Q0 = 185.0  # mAh/g, cycle 1 discharge at C/2
FADE_LIN, FADE_QUAD = 3.0e-4, 6.7e-7
CE_FIRST, CE_LIMIT, CE_DIP, CE_TAU = 0.88, 0.9985, 0.004, 30.0
R_S, R_CT0, R_CT_GROWTH = 3.5, 15.0, 0.006  # Ω, Ω, per cycle
C_DL, SIGMA_W = 20e-6, 8.0  # F, Ω s^-1/2
N_CYCLES = 300
C_RATE = 0.5
FEATURES = ((3.72, 0.45, 0.035), (4.02, 0.22, 0.030), (4.18, 0.13, 0.020))  # V, weight, width
V_LO, V_HI = 3.0, 4.3
RATES = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 0.1]
RATE_KNEE, RATE_EXP = 4.0, 1.4
SHOW = [1, 100, 200, 300]


def retention(n: np.ndarray) -> np.ndarray:
    return 1.0 - FADE_LIN * (n - 1) - FADE_QUAD * (n - 1) ** 2


def r_ct(n: float) -> float:
    return R_CT0 * (1.0 + R_CT_GROWTH * n)


def _ocv_branch(frac: np.ndarray, shift: float, rising: bool) -> np.ndarray:
    v = np.linspace(V_LO, V_HI, 4001)
    x = (1.0 - sum(w for _, w, _ in FEATURES)) * (v - V_LO) / (V_HI - V_LO)
    for v0, w, s in FEATURES:
        x = x + w / (1.0 + np.exp(-(v - v0 - shift) / s))
    x = (x - x[0]) / (x[-1] - x[0])
    return np.interp(frac, x, v) if rising else np.interp(1.0 - frac, x, v)


def write_mpt(path: Path, points: int = 48) -> dict[str, Any]:
    """Write the 300-cycle C/2 test as a BioLogic EC-Lab GCPL text export."""
    cap_mah = Q0 * MASS_MG / 1000.0
    i_ma = C_RATE * cap_mah  # C/2 of the nominal capacity
    rows: list[str] = []
    t = 0.0
    n = np.arange(1, N_CYCLES + 1)
    q_dis = cap_mah * retention(n.astype(float))
    ce = np.where(n == 1, CE_FIRST, CE_LIMIT - CE_DIP * np.exp(-n / CE_TAU))
    for k, cyc in enumerate(n):
        pol = 2.0 * (i_ma / 1000.0) * (R_S + r_ct(float(cyc)))  # V, charge-discharge gap
        for q_tot, sgn in ((q_dis[k] / ce[k], 1.0), (q_dis[k], -1.0)):
            frac = np.linspace(0.0, 1.0, points)
            volt = _ocv_branch(frac, sgn * pol / 2.0, sgn > 0)
            dur = q_tot / i_ma * 3600.0
            for f, v in zip(frac, volt):
                rows.append(f"1\t{1 if sgn > 0 else 0}\t0\t{t + f * dur:.3f}\t{v:.5f}\t{sgn * i_ma:.4f}\t{cyc - 1}\t{f * q_tot:.6f}")
            t += dur + 60.0
    head = [
        "EC-Lab ASCII FILE", "", "", "Galvanostatic Cycling with Potential Limitation", "",
        "Run on channel : 1", "Electrode material : layered oxide (SYNTHETIC data, plate E cell model)",
        f"Mass of active material : {MASS_MG:.3f} mg",
        f"Comments : SYNTHETIC; C/2 = {i_ma:.4f} mA, {N_CYCLES} cycles, 3.0-4.3 V",
        "Reference electrode : Li/Li+", "",
    ]  # fmt: skip
    head[1] = f"Nb header lines : {len(head) + 1}"
    cols = "mode\tox/red\terror\ttime/s\tEwe/V\tI/mA\tcycle number\tQ charge/discharge/mA.h"
    path.write_text("\n".join(head) + "\n" + cols + "\n" + "\n".join(rows) + "\n", encoding="latin-1")
    return {"current_ma": i_ma, "q_dis_mah": q_dis, "ce": ce}


def rate_test(seed: int = 4) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    f = lambda r: 1.0 / (1.0 + (r / RATE_KNEE) ** RATE_EXP)
    cyc, cap, rate = [], [], []
    for b, r in enumerate(RATES):
        for j in range(5):
            cyc.append(b * 5 + j + 1)
            cap.append(Q0 * f(r) / f(C_RATE) * (1.0 + rng.normal(0.0, 0.003)))
            rate.append(r)
    return {"cycle": cyc, "capacity": cap, "rate": rate}


def impedance(n: float, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    f = np.logspace(5, -2, 57)
    w = 2.0 * np.pi * f
    zw = SIGMA_W * (1.0 - 1j) / np.sqrt(w)
    z = R_S + 1.0 / (1.0 / (r_ct(n) + zw) + 1j * w * C_DL)
    z = z * (1.0 + rng.normal(0.0, 0.005, f.size))
    return f, z.real, -z.imag


def _facts(p: Any) -> list[Any]:
    return list(p.matter_facts)


def _f(facts: list[Any], quantity: str, item: str | None = None) -> Any:
    return next(f for f in facts if f.quantity == quantity and (item is None or f.item == item))


def panels(mpt: Path) -> tuple[list[Any], dict[str, Any]]:
    echem = mm.read(mpt)  # the file path is exercised: every cycling panel below is built from it
    common = {"mass_mg": MASS_MG}  # the file holds mAh; the panels normalise to mAh/g
    gcd = mm.gcd(echem, show=SHOW, **common)
    gf = _facts(gcd)
    hyst = {n: _f(gf, "voltage_hysteresis", f"cycle {n}").value for n in (SHOW[0], SHOW[-1])}
    gcd = mm.gcd(echem, show=SHOW, **common,
                 title=f"Hysteresis widens from {hyst[SHOW[0]]:.0f} to {hyst[SHOW[-1]]:.0f} mV")  # fmt: skip
    dq = mm.dqdv(echem, show=SHOW, **common)
    shifts = [f for f in _facts(dq) if f.quantity == "dqdv_peak_shift"]
    big = max(shifts, key=lambda f: abs(f.value)) if shifts else None
    dq_title = (f"Redox peaks drift apart; the largest moves {abs(big.value):.0f} mV" if big
                else "Differential capacity by cycle")  # fmt: skip
    dq = mm.dqdv(echem, show=SHOW, **common, title=dq_title)
    cf = _facts(mm.cycling(echem, **common))
    name = next(f.item for f in cf if f.quantity == "initial_capacity")
    last = max(int(str(f.item).rsplit("cycle ", 1)[1]) for f in cf if f.quantity == "capacity_retention")
    ret = _f(cf, "capacity_retention", f"{name}, cycle {last}").value
    ce_mean = _f(cf, "mean_coulombic_efficiency", name).value
    cycling = mm.cycling(echem, **common, title=f"{ret:.1f}% retained after {last} cycles, mean CE {ce_mean:.2f}%")
    rk = {"series": {"Cell model": rate_test()}, "rate_unit": "C", "capacity_unit": "mAh/g"}
    rf = _facts(mm.rate_capability(**rk))
    kept = _f(rf, "high_rate_retention").value
    rec = next((f.value for f in rf if f.quantity == "capacity_recovery"), None)
    rate = mm.rate_capability(**rk, title=f"{kept:.0f}% of the C/10 capacity survives 5C"
                              + (f"; {rec:.0f}% recovers" if rec is not None else ""))  # fmt: skip
    f0, re0, im0 = impedance(0, 9)
    f1, re1, im1 = impedance(N_CYCLES, 10)
    before, after = "After formation", f"After {last} cycles"
    nk = {"series": {before: (re0, im0), after: (re1, im1)}, "frequencies": {before: f0, after: f1},
          "unit": "Ω", "highlight": after}  # fmt: skip
    nf = _facts(mm.nyquist(**nk))
    change = _f(nf, "rct_change").value
    rct = {s: _f(nf, "r_ct", s).value for s in (before, after)}
    nyq = mm.nyquist(**nk, title=f"Charge-transfer resistance grows {change:.0f}% over {last} cycles")
    values = {"retention": ret, "last": last, "ce_mean": ce_mean, "rct_change": change, "rct": rct, "hysteresis": hyst,
              "high_rate": kept, "recovery": rec, "peak_shift": big.value if big else None}  # fmt: skip
    return [gcd, dq, cycling, rate, nyq], values


def takeaway(v: dict[str, Any]) -> str:
    return f"The cell keeps {v['retention']:.1f}% of its capacity after {v['last']} cycles as its charge-transfer resistance rises"


SOURCE = "Synthetic half cell from one stated model (see the plate script); cycling read back from a BioLogic .mpt export."
LAYOUT = [["a", "a", "b", "b", "c", "c"], ["d", "d", "d", "e", "e", "e"]]


def render(ps: list[Any], head: str, mode: str) -> Any:
    return mm.render(head, *ps, journal=JOURNAL, columns=COLUMNS, mode=mode, layout=LAYOUT, source=SOURCE)


def _audit(obj: Any) -> dict[str, Any]:
    return obj.audit() if isinstance(obj, mm.Manuscript) else mm.check_matter(obj)


def _rule(report: dict[str, Any], name: str) -> str:
    rows = [r for r in report["matter_rules_checked"] if r.get("id") == name]
    return "failed" if any(r["status"] == "failed" for r in rows) else (rows[0]["status"] if rows else "absent")


def _save_png(obj: Any, path: Path) -> None:
    exp = getattr(obj, "explanation", obj)
    spec = obj.spec if isinstance(obj, mm.Manuscript) else exp.spec
    with exp.theme.rc_context(spec):
        obj.fig.savefig(path, dpi=300, facecolor=exp.theme.background)


def build(out_dir: str | Path | None = None) -> dict[str, Any]:
    d = Path(out_dir) if out_dir is not None else Path(tempfile.mkdtemp(prefix="plate_e_"))
    d.mkdir(parents=True, exist_ok=True)
    mpt = d / f"{PLATE}_cell.mpt"
    model = write_mpt(mpt)
    ps, values = panels(mpt)
    head = takeaway(values)
    out: dict[str, Any] = {"plate": "E", "journal": JOURNAL, "columns": COLUMNS,
                           "width_mm": JOURNALS["nature"].resolve_width_mm(COLUMNS)}  # fmt: skip
    ship, sizes, blocking, figs, rules = {}, {}, {}, {}, {}
    for mode in ("explain", "manuscript"):
        obj = render(ps, head, mode)
        rep = _audit(obj)
        figs[mode] = obj
        ship[mode] = bool(rep["ship"])
        blocking[mode] = [f"{i['rule']}: {i['message']}" for i in rep["issues"] if i.get("blocks_ship")]
        sizes[mode] = [round(obj.fig.get_figwidth() * 25.4, 1), round(obj.fig.get_figheight() * 25.4, 1)]
        rules[mode] = {r: _rule(rep, r) for r in ("matter_cross_battery_capacity", "matter_cross_capacity_unit")}
        rules[mode]["warnings"] = [f"{i['rule']}: {i['message']}" for i in rep["issues"] if i.get("severity") == "warning"]
    exp = figs["explain"]
    out.update({
        "ship": ship, "blocking": blocking, "sizes_mm": sizes, "rules": rules, "takeaway": exp.takeaway,
        "facts": {k: [f.to_dict() for f in v] for k, v in mm.facts(exp).items()}, "values": values,
        "model": {"q_last": float(model["q_dis_mah"][-1] / (MASS_MG / 1000.0)),
                  "retention_last": float(100 * retention(np.array([float(N_CYCLES)]))[0]),
                  "rct_change": 100.0 * (r_ct(N_CYCLES) - r_ct(0)) / r_ct(0),
                  "rct": (r_ct(0), r_ct(N_CYCLES)), "ce_mean": float(100 * np.mean(model["ce"][1:]))},
        "mpt": str(mpt),
    })  # fmt: skip
    if out_dir is not None:
        _save_png(figs["explain"], d / f"{PLATE}_explain.png")
        _save_png(figs["manuscript"], d / f"{PLATE}_manuscript.png")
        bundle = figs["manuscript"].bundle(d / f"{PLATE}_bundle")  # writes spec.json with the figure
        out["paths"] = {"explain": str(d / f"{PLATE}_explain.png"), "manuscript": str(d / f"{PLATE}_manuscript.png"),
                        "bundle": str(bundle.out_dir), "mpt": str(mpt)}  # fmt: skip
        (d / f"{PLATE}.json").write_text(json.dumps(
            {k: out[k] for k in ("plate", "journal", "columns", "ship", "takeaway", "facts", "sizes_mm")},
            indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")  # fmt: skip
    plt.close("all")
    return out


def main() -> int:
    res = build(OUT)
    v, m = res["values"], res["model"]
    print(f"ship: {res['ship']}  sizes (mm): {res['sizes_mm']}")
    for mode, b in res["blocking"].items():
        for msg in b:
            print(f"  blocking ({mode}): {msg}")
    print(f"takeaway: {res['takeaway']}")
    print("generating value -> recovered:")
    print(f"  retention at cycle {N_CYCLES}: {m['retention_last']:.2f}% -> {v['retention']:.2f}%")
    print(f"  mean CE (cycles 2-{N_CYCLES}): {m['ce_mean']:.3f}% -> {v['ce_mean']:.3f}%")
    rct_after = v["rct"][f"After {v['last']} cycles"]
    print(f"  R_ct: {m['rct'][0]:.1f} -> {m['rct'][1]:.1f} Ω (+{m['rct_change']:.0f}%) -> "
          f"{v['rct']['After formation']:.1f} -> {rct_after:.1f} Ω (+{v['rct_change']:.0f}%; "
          "circle fit to the high-frequency arc)")
    i_a = C_RATE * Q0 * MASS_MG / 1e6
    for n in (SHOW[0], SHOW[-1]):
        print(f"  hysteresis cycle {n}: 2·I·(Rs + Rct) = {2e3 * i_a * (R_S + r_ct(n)):.0f} mV -> {v['hysteresis'][n]:.0f} mV "
              "(mid-capacity)")
    f = lambda r: 1.0 / (1.0 + (r / RATE_KNEE) ** RATE_EXP)
    print(f"  5C / C/10 capacity: {100 * f(5.0) / f(0.1):.1f}% -> {v['high_rate']:.1f}%")
    for mode, r in res["rules"].items():
        print(f"cross-panel ({mode}): battery_capacity {r['matter_cross_battery_capacity']}, "
              f"capacity_unit {r['matter_cross_capacity_unit']}; warnings: {r['warnings'] or 'none'}")
    for p in res.get("paths", {}).values():
        print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
