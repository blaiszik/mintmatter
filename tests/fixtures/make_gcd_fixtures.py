"""Write the SYNTHETIC BioLogic GCPL fixtures gcd_biologic_capacity.mpt / gcd_biologic_nocapacity.mpt.

Cathode half cell against Li, +/-1.000 mA, 5 cycles (EC-Lab cycle number 0..4), each half-cycle
sampled every 120 s from its start plus its end point, then a 2-point rest at 0 mA.
Discharge capacity Q_d(n) = 1.600 * (1 - 0.01 n) mA h (n = 0..4); charge Q_c = Q_d / CE with
CE = 0.90 for n = 0, else 0.995. Voltage from the synthetic three-feature profile used by
mintmatter.battery (features 3.72/4.02/4.18 V), polarisation 40 mV + 2 mV per cycle.
"""

import sys
from pathlib import Path

import numpy as np

OUT = Path(sys.argv[1])
I_MA, DT = 1.0, 120.0
FEATURES = ((3.72, 0.45, 0.035), (4.02, 0.22, 0.030), (4.18, 0.13, 0.020))


def frac_to_v(frac, shift, rising):
    v = np.linspace(3.0, 4.3, 4001)
    x = (1.0 - sum(w for _, w, _ in FEATURES)) * (v - 3.0) / 1.3
    for v0, w, s in FEATURES:
        x = x + w / (1.0 + np.exp(-(v - v0 - shift) / s))
    x = (x - x[0]) / (x[-1] - x[0])
    return np.interp(frac, x, v) if rising else np.interp(1.0 - frac, x, v)


rows = []  # mode, ox/red, time, E, I, cycle, Q
t = 0.0
for n in range(5):
    q_d = 1.600 * (1.0 - 0.01 * n)
    q_c = q_d / (0.90 if n == 0 else 0.995)
    pol = 0.040 + 0.002 * n
    for q_tot, sgn in ((q_c, 1.0), (q_d, -1.0)):
        dur = q_tot / I_MA * 3600.0
        times = np.append(np.arange(0.0, dur, DT), dur)
        for tk in times:
            q = I_MA * tk / 3600.0
            v = float(frac_to_v(q / q_tot, sgn * pol / 2, sgn > 0))
            rows.append((1, 1 if sgn > 0 else 0, t + tk, v, sgn * I_MA, n, sgn * q))
        t += dur
        for _ in range(2):
            t += 60.0
            rows.append((3, 0, t, rows[-1][3], 0.0, n, 0.0))

for with_q in (True, False):
    name = "gcd_biologic_capacity.mpt" if with_q else "gcd_biologic_nocapacity.mpt"
    cols = ["mode", "ox/red", "error", "time/s", "Ewe/V", "I/mA", "cycle number"] + (["Q charge/discharge/mA.h"] if with_q else [])
    hdr = ["EC-Lab ASCII FILE", "", "", "Galvanostatic Cycling with Potential Limitation", "",
           "Run on channel : 3", "Electrode material : synthetic layered oxide (SYNTHETIC data)",
           "Comments : SYNTHETIC data for mintmatter tests; Qdis(n) = 1.600*(1 - 0.01 n) mA.h, CE 0.90 then 0.995, I = 1.000 mA"]
    if with_q:
        hdr.append("Reference electrode : Li/Li+")
    hdr.append("")
    hdr[1] = f"Nb header lines : {len(hdr) + 1}"
    lines = []
    for mode, ox, tt, v, i, n, q in rows:
        vals = [str(mode), str(ox), "0", f"{tt:.3f}", f"{v:.5f}", f"{i:.3f}", str(n)] + ([f"{q:.6f}"] if with_q else [])
        lines.append("\t".join(vals))
    (OUT / name).write_text("\n".join(hdr) + "\n" + "\t".join(cols) + "\n" + "\n".join(lines) + "\n", encoding="latin-1")
    print(name, len(lines), "rows")
