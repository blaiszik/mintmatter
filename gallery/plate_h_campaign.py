"""Plate H, the campaign round report an autonomous-lab agent sends after each round.

A SYNTHETIC closed-loop campaign over Pt–Ni–Co alloy catalysts for the oxygen reduction
reaction, simulated below with a fixed seed:

* composition grid: Pt–Ni–Co in 5 at.% steps (231 compositions);
* objective 1, mass activity at 0.9 V (A/mg Pt): 0.20 + 0.60 G(Ni 0.42, Co 0.12; 0.06)
  + 0.40 G(Ni 0.15, Co 0.50; 0.16), scaled by min(1, x_Pt/0.2), G an isotropic Gaussian in
  (x_Ni, x_Co); measured with Gaussian noise σ = 0.03 A/mg;
* objective 2, activity retained after 30k cycles (%): 98 − 70 (x_Ni + x_Co)² − 10 x_Co,
  noise σ = 1.5 points;
* search: round 1 is six random compositions; each later round fits a Gaussian process
  (RBF, length 0.15 in (x_Ni, x_Co), noise 0.03²) to all activities measured so far and
  takes the six highest upper-confidence-bound (mean + 2 s.d.) compositions at least
  0.08 apart and not yet measured;
* the Pt–Ni edge of the DFT hull: Pt3Ni, PtNi and PtNi3 at −0.095, −0.108 and
  −0.084 eV/atom (illustrative values shaped like the 0 K DFT hull) and the disordered fcc
  alloys the campaign sampled on that edge, 25–40 meV/atom above it; ordered PtNi (L1₀) is
  first computed in the newest round. The Co–Pt edge phases CoPt3 and CoPt are taken as
  known before the campaign.

Two readers, one set of panels: an Advanced Materials (Wiley) double-column manuscript
figure with all four panels (Wiley sets type at 10–12 pt, so the thumbnails of the top
structures are left out: a fifth panel makes the figure 200 mm tall, over the page, and a
three-across row leaves the trend 5 mm of plot), and a chat-sized explain figure for the
person supervising the campaign with the two panels the headline is about, the sampled
compositions (which carry the best measured value) and the hull (all four need 173 mm, more
than one screen). The headline quotes the best single measurement as the ternary panel
computes it, so the claim check binds it; the subtitle says it is one measurement and gives
the search model's mean and 95% interval at that composition. Seed 1 is the first seed
run, not selected, and this campaign plateaus: the report says so. Then the agent loop: round N is built and saved with
``mm.figure``, and round N + 1 is produced from that PNG with ``mm.edit`` by patching only
the panels' data arguments and the takeaway. The loop's panel titles are neutral, since a
data-only patch must not leave a stale claim in a title.

    .venv/bin/python gallery/plate_h_campaign.py

Writes, under ``gallery/output/``: ``plate_h_campaign.png`` (chat), ``plate_h_campaign_manuscript.png``
(Wiley), ``plate_h_bundle/``, ``plate_h_round6.png`` and ``plate_h_round7.png`` (the agent
loop, specs embedded) and ``plate_h.json``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mintmatter as mm
import numpy as np

import mintfig as mint
from mintfig.specs import JOURNALS

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
JOURNAL, COLUMNS = "wiley", "double"
CHAT_WIDTH = "chat"
CHAT_PANELS = (1, 3)  # the ternary (it carries the best value the headline quotes) and the hull
SEED = 1  # the first seed run, not selected: the report states whatever this campaign found
ROUNDS, BATCH = 7, 6
NOISE_ACT, NOISE_DUR = 0.03, 1.5
GP_LENGTH, KAPPA, MIN_SEP = 0.15, 2.0, 0.08
# Pt–Ni edge of the hull (eV/atom), illustrative values shaped like the 0 K DFT hull.
ORDERED = {"Pt3Ni": (0.25, -0.095), "PtNi": (0.50, -0.108), "PtNi3": (0.75, -0.084)}
NEW_PHASE, NEW_ROUND = "PtNi", 7
# Disordered fcc alloys sampled on the Pt–Ni edge: 28–40 meV/atom above the full hull.
FCC = {0.10: -0.0070, 0.35: -0.0642, 0.62: -0.0685, 0.88: -0.0003}
KNOWN_CO_PT = {"CoPt3": (0.75, 0.0, 0.25), "CoPt": (0.5, 0.0, 0.5)}


# --------------------------------------------------------------------------- #
# The simulated campaign
# --------------------------------------------------------------------------- #


def grid() -> np.ndarray:
    """(x_Pt, x_Ni, x_Co) in 5 at.% steps."""
    pts = [(i / 20, j / 20, (20 - i - j) / 20) for i in range(21) for j in range(21 - i)]
    return np.array(pts)


def activity(x: np.ndarray) -> np.ndarray:
    ni, co, pt = x[:, 1], x[:, 2], x[:, 0]
    g1 = np.exp(-((ni - 0.42) ** 2 + (co - 0.12) ** 2) / (2 * 0.06**2))
    g2 = np.exp(-((ni - 0.15) ** 2 + (co - 0.50) ** 2) / (2 * 0.16**2))
    return (0.20 + 0.60 * g1 + 0.40 * g2) * np.minimum(1.0, pt / 0.2)


def durability(x: np.ndarray) -> np.ndarray:
    return 98.0 - 70.0 * (x[:, 1] + x[:, 2]) ** 2 - 10.0 * x[:, 2]


def _gp_ucb(xs: np.ndarray, ys: np.ndarray, cand: np.ndarray) -> np.ndarray:
    def k(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        d2 = ((a[:, None, 1:] - b[None, :, 1:]) ** 2).sum(-1)
        return 0.1 * np.exp(-0.5 * d2 / GP_LENGTH**2)

    mu0 = ys.mean()
    kxx = k(xs, xs) + NOISE_ACT**2 * np.eye(len(xs))
    kcx = k(cand, xs)
    alpha = np.linalg.solve(kxx, ys - mu0)
    mean = mu0 + kcx @ alpha
    var = np.clip(0.1 - np.einsum("ij,ji->i", kcx, np.linalg.solve(kxx, kcx.T)), 1e-12, None)
    return mean + KAPPA * np.sqrt(var)


def posterior(xs: np.ndarray, ys: np.ndarray, at: np.ndarray) -> tuple[float, float]:
    """The search model's (Gaussian process) mean and s.d. of the activity at ``at``, given all
    the activities measured so far: the estimate a single noisy best measurement lacks."""
    def k(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        d2 = ((a[:, None, 1:] - b[None, :, 1:]) ** 2).sum(-1)
        return 0.1 * np.exp(-0.5 * d2 / GP_LENGTH**2)

    mu0 = ys.mean()
    kxx = k(xs, xs) + NOISE_ACT**2 * np.eye(len(xs))
    kc = k(np.asarray(at)[None, :], xs)
    mean = float((mu0 + kc @ np.linalg.solve(kxx, ys - mu0))[0])
    var = float((0.1 - kc @ np.linalg.solve(kxx, kc.T))[0, 0])
    return mean, float(np.sqrt(max(var, 0.0)))


def run_campaign(seed: int = SEED) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    cand = grid()
    cand = cand[cand[:, 0] >= 0.05]  # a Pt-free alloy is not a Pt catalyst

    def measure(idx: list[int]) -> np.ndarray:  # a measured activity is never below zero
        return np.clip(activity(cand[idx]) + rng.normal(0.0, NOISE_ACT, len(idx)), 0.0, None)

    picked = [int(i) for i in rng.choice(len(cand), BATCH, replace=False)]
    ys = measure(picked)
    rounds = [1] * BATCH
    for r in range(2, ROUNDS + 1):
        score = _gp_ucb(cand[picked], ys, cand)
        chosen: list[int] = []
        for i in np.argsort(-score):
            if int(i) in picked:
                continue
            if all(np.linalg.norm(cand[i] - cand[j]) >= MIN_SEP for j in chosen):
                chosen.append(int(i))
            if len(chosen) == BATCH:
                break
        ys = np.concatenate([ys, measure(chosen)])
        picked += chosen
        rounds += [r] * BATCH
    xs = cand[picked]
    dur = durability(xs) + rng.normal(0.0, NOISE_DUR, len(xs))
    return {"x": xs, "activity": np.round(ys, 3), "durability": np.round(dur, 1), "round": np.array(rounds)}


def name(x: np.ndarray) -> str:
    """Pt45Ni40Co15 (at.%)."""
    return "".join(f"{el}{round(100 * v)}" for el, v in zip(("Pt", "Ni", "Co"), x, strict=True) if round(100 * v) > 0)


# --------------------------------------------------------------------------- #
# Panels for the state after round n
# --------------------------------------------------------------------------- #


def round_arguments(c: dict[str, Any], n: int) -> dict[str, dict[str, Any]]:
    """The data arguments of every panel after round ``n`` (these are what an edit patches)."""
    seen = c["round"] <= n
    act, dur, xs = c["activity"][seen], c["durability"][seen], c["x"][seen]
    rnd = c["round"][seen]
    rounds = list(range(1, n + 1))
    best = [float(np.max(act[rnd <= r])) for r in rounds]  # best single measurement so far
    lo = [float(np.min(act[rnd == r])) for r in rounds]
    hi = [float(np.max(act[rnd == r])) for r in rounds]
    med = [round(float(np.median(act[rnd == r])), 3) for r in rounds]
    ib = int(np.argmax(act))
    best_name = name(xs[ib])
    # Pareto panel: the leads are the three most active compositions on the front.
    front = [i for i in range(len(act)) if not np.any((act >= act[i]) & (dur >= dur[i]) & ((act > act[i]) | (dur > dur[i])))]
    leads = sorted(front, key=lambda i: -act[i])[:2]
    others = [i for i in range(len(act)) if i not in leads]
    # Ternary: the hull phases known so far, and every sampled composition coloured by its activity.
    pts: list[tuple[float, float, float, str, bool]] = [(1.0, 0.0, 0.0, "Pt", True), (0.0, 1.0, 0.0, "Ni", True),
                                                        (0.0, 0.0, 1.0, "Co", True)]  # fmt: skip
    for nm_, (xni, _e) in ORDERED.items():
        if nm_ != NEW_PHASE or n >= NEW_ROUND:
            pts.append((1 - xni, xni, 0.0, nm_, True))
    for nm_, f in KNOWN_CO_PT.items():
        pts.append((*f, nm_, True))
    samples = [[round(float(v), 4) for v in x] + [float(a)] for x, a in zip(xs, act, strict=True)]
    mean, sd = posterior(xs, act, xs[ib])
    # Hull: ordered phases computed so far, plus the fcc alloys sampled on the Pt–Ni edge.
    hx, he, hl = [0.0, 1.0], [0.0, 0.0], ["Pt", "Ni"]
    for nm_, (xni, e) in ORDERED.items():
        if nm_ != NEW_PHASE or n >= NEW_ROUND:
            hx.append(xni), he.append(e), hl.append(nm_)
    for xni, e in FCC.items():
        hx.append(xni), he.append(e), hl.append(f"fcc {round(100 * xni)}")
    order = np.argsort(hx)
    return {
        "a": {"x": rounds, "series": {"Best measured": [round(b, 3) for b in best], "Batch median": med},
              "band": {"Batch median": [[round(v, 3) for v in lo], [round(v, 3) for v in hi]]}},
        "b": {"points": pts, "samples": samples},
        "c": {"x_vals": act[others].tolist(), "y_vals": dur[others].tolist(),
              "highlights": [(name(xs[i]), float(act[i]), float(dur[i])) for i in leads]},
        "d": {"x": [hx[i] for i in order], "formation_energy": [he[i] for i in order], "labels": [hl[i] for i in order],
              "highlight": NEW_PHASE if n >= NEW_ROUND else None},
        "_best": {"value": best[-1], "previous": best[-2] if n > 1 else None, "name": best_name,
                  "model_mean": mean, "model_sd": sd, "series": best},
    }  # fmt: skip


#: Titles that stay true whatever the round: the agent loop patches data, not titles.
NEUTRAL = {"a": "Best measured activity by round", "b": "Sampled compositions and hull phases",
           "c": "Activity against durability", "d": "Pt–Ni hull"}  # fmt: skip


def panels(args: dict[str, dict[str, Any]], titles: dict[str, str] | None = None) -> list[Any]:
    t = {**NEUTRAL, **(titles or {})}
    a = mint.trend(args["a"]["x"], args["a"]["series"], band=args["a"]["band"],
                   band_label="batch range (lowest to highest activity measured in the round)",
                   label="Mass activity", unit="A/mg Pt", x_label="Round", title=t["a"])  # fmt: skip
    b = mm.ternary(args["b"]["points"], corners=("Pt", "Ni", "Co"), samples=args["b"]["samples"],
                   sample_label="Mass activity (A/mg Pt)", best="max", title=t["b"])  # fmt: skip
    c = mm.chem_space(args["c"]["x_vals"], args["c"]["y_vals"], highlights=args["c"]["highlights"],
                      xlabel="Mass activity (A/mg Pt)", ylabel="Activity retained (%)", title=t["c"])  # fmt: skip
    d = mm.convex_hull(args["d"]["x"], args["d"]["formation_energy"], labels=args["d"]["labels"], endmembers=("Pt", "Ni"),
                       highlight=args["d"]["highlight"], threshold_ev=0.02, title=t["d"])  # fmt: skip
    return [a, b, c, d]


def headline(args: dict[str, Any], n: int, best: float | None = None) -> str:
    """The round's finding, worded so the audit binds its number: ``best`` is the ternary
    panel's computed ``best_sample_value`` (the best single measurement so far)."""
    b = args["_best"]
    value = b["value"] if best is None else best
    found = f", and {NEW_PHASE} joins the Pt–Ni hull" if n >= NEW_ROUND else ""
    step = value - b["previous"]
    if step < 0.005:
        return f"No gain in round {n}: the best mass activity is still {value:.2f} A/mg Pt{found}"
    return f"Round {n} raises the best mass activity to {value:.2f} A/mg Pt{found}"


def subtitle(args: dict[str, Any]) -> str:
    b = args["_best"]
    return (f"The best value is one measurement (repeatability σ = {NOISE_ACT:g} A/mg Pt); the search model puts "
            f"{b['name']} at {b['model_mean']:.2f} ± {2 * b['model_sd']:.2f} A/mg Pt (95% interval)")


def _best_sample_value(facts: list[mm.Fact]) -> float:
    return float(next(f.value for f in facts if f.quantity == "best_sample_value"))


# --------------------------------------------------------------------------- #
# Build
# --------------------------------------------------------------------------- #


def _spec_diff(old: dict[str, Any], new: dict[str, Any]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    if old.get("takeaway") != new.get("takeaway"):
        out["figure"] = ["takeaway"]
    for i, (p, q) in enumerate(zip(old["panels"], new["panels"], strict=True)):
        keys = sorted(k for k in set(p) | set(q) if p.get(k) != q.get(k))
        if keys:
            out[chr(ord("a") + i)] = keys
    return out


def build(out_dir: str | Path | None = None) -> dict[str, Any]:
    out = Path(out_dir) if out_dir is not None else OUT
    out.mkdir(parents=True, exist_ok=True)
    camp = run_campaign()
    n = ROUNDS
    args = round_arguments(camp, n)
    draft = mm.render("Campaign round report", *panels(args), journal=JOURNAL, columns=COLUMNS)
    fx = mm.facts(draft)
    plt.close(draft.fig)
    best = _best_sample_value(fx["b"])  # computed by the ternary panel from the samples
    n_samples = int(next(f.value for f in fx["b"] if f.quantity == "n_samples"))
    n_front = int(next(f.value for f in fx["c"] if f.quantity == "pareto_front"))
    best_name = args["_best"]["name"]
    hull = next(str(f.value) for f in fx["d"] if f.quantity == "hull_phases")
    assert NEW_PHASE in hull.split(", "), hull
    series = args["_best"]["series"]
    flat_from = next(r for r in range(n, 0, -1) if r == 1 or series[r - 2] < series[r - 1] - 1e-9)
    titles = {
        "a": (f"Best measured activity flat since round {flat_from}" if flat_from < n
              else f"Round {n} raises the best measured activity"),
        "b": f"{n_samples} compositions sampled; the best is {best_name}",
        "c": f"{n_front} alloys on the activity–durability front",
        "d": f"Ordered {NEW_PHASE} joins the Pt–Ni hull",
    }  # fmt: skip
    takeaway = headline(args, n, best)
    sub = subtitle(args)
    source = (f"SYNTHETIC closed-loop campaign simulated from stated parameters (seed {SEED}, the first seed run, "
              "not selected); hull energies illustrative")  # fmt: skip
    result: dict[str, Any] = {"takeaway": takeaway, "titles": titles}

    for mode in ("explain", "manuscript"):
        kw: dict[str, Any] = {"journal": JOURNAL, "columns": COLUMNS} if mode == "manuscript" else {"width": CHAT_WIDTH}
        built = panels(args, titles)
        if mode == "explain":  # chat: the two panels the headline is about (four need 173 mm, over one screen)
            built = [built[i] for i in CHAT_PANELS]
        fig = mm.render(takeaway, *built, mode=mode, source=source, subtitle=sub, **kw)
        exp = getattr(fig, "explanation", fig)
        audit = fig.audit() if mode == "manuscript" else mm.check_matter(fig)
        size = [round(float(exp.fig.get_figwidth()) * 25.4, 1), round(float(exp.fig.get_figheight()) * 25.4, 1)]
        name_ = "plate_h_campaign.png" if mode == "explain" else "plate_h_campaign_manuscript.png"
        if mode == "explain":
            exp.save(out / name_)
        else:
            result["facts"] = {k: [f.to_dict() for f in v] for k, v in mm.facts(exp).items()}
            result["facts"]["a"] = list(exp.panels["a"].facts)  # a mintfig panel: its fact sentences
            fig.save(out / name_)
            result["caption"] = fig.caption
            result["bundle"] = str(fig.bundle(out / "plate_h_bundle").out_dir)
        result[mode] = {"ship": bool(audit["ship"]), "size_mm": size, "png": str(out / name_),
                        "issues": [f"{i.get('rule')}: {i.get('message')}" for i in audit["issues"]],
                        "advisories": [f"{i.get('rule')}: {i.get('message')}" for i in audit.get("advisories", [])]}  # fmt: skip
        plt.close(exp.fig)

    # The agent loop: round n − 1 built and saved; round n produced from its PNG by mm.edit.
    prev = round_arguments(camp, n - 1)
    first = mm.figure(panels(prev), takeaway=headline(prev, n - 1), journal=JOURNAL, columns=COLUMNS,
                      mode="manuscript", source=source, out=out / f"plate_h_round{n - 1}.png")  # fmt: skip
    patch = {k: v for k, v in args.items() if not k.startswith("_")}
    second = mm.edit(out / f"plate_h_round{n - 1}.png", panels=patch, takeaway=headline(args, n),
                     out=out / f"plate_h_round{n}.png")  # fmt: skip
    result["loop"] = {
        "round_n": {"ship": first["ship"], "png": first["paths"].get("figure"), "size_mm": first["size_mm"]},
        "round_n1": {"ship": second["ship"], "png": second["paths"].get("figure"), "size_mm": second["size_mm"]},
        "changed": _spec_diff(first["spec"], second["spec"]),
        "issues_n1": [f"{i['rule']}: {i['message']}" for i in second["issues"]],
    }
    plt.close("all")

    result["ship"] = result["explain"]["ship"] and result["manuscript"]["ship"]
    result["width_mm_expected"] = float(JOURNALS[JOURNAL].resolve_width_mm(COLUMNS))
    best_true = float(np.max(activity(grid()[grid()[:, 0] >= 0.05])))
    ib = int(np.argmax(camp["activity"]))
    result["check"] = {
        "best_measured": float(camp["activity"][ib]),
        "best_composition": name(camp["x"][ib]),
        "true_activity_at_best": float(activity(camp["x"][ib : ib + 1])[0]),
        "true_optimum_on_grid": best_true,
        "true_optimum_composition": name(grid()[grid()[:, 0] >= 0.05][int(np.argmax(activity(grid()[grid()[:, 0] >= 0.05])))]),
        "improvement_last_round": args["_best"]["value"] - args["_best"]["previous"],
        "model_mean_at_best": args["_best"]["model_mean"],
        "model_sd_at_best": args["_best"]["model_sd"],
        "best_sample_value_fact": best,
        "new_phase": NEW_PHASE,
        "new_phase_on_hull": any(f["quantity"] == "hull_phases" and NEW_PHASE in str(f["value"]) for f in result["facts"]["d"]),
    }
    summary = {
        "ship": result["ship"],
        "ship_by_mode": {m: result[m]["ship"] for m in ("explain", "manuscript")},
        "takeaway": takeaway,
        "titles": titles,
        "chat_panels": [chr(ord("a") + i) for i in CHAT_PANELS],
        "subtitle": sub,
        "journal": JOURNAL,
        "columns": COLUMNS,
        "chat_width": CHAT_WIDTH,
        "size_mm": {m: result[m]["size_mm"] for m in ("explain", "manuscript")},
        "facts": result["facts"],
        "check": result["check"],
        "loop": result["loop"],
    }
    (out / "plate_h.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    result["json"] = str(out / "plate_h.json")
    return result


def tampered_headline_check(value: float) -> dict[str, Any]:
    """The round-7 manuscript with ``value`` typed into the headline in place of the fact."""
    camp = run_campaign()
    args = round_arguments(camp, ROUNDS)
    ms = mm.render(headline(args, ROUNDS, value), *panels(args), journal=JOURNAL, columns=COLUMNS, mode="manuscript")
    audit = ms.audit()
    plt.close(ms.fig)
    return {"ship": audit["ship"], "claims": [f"{i['rule']}: {i['message']}" for i in audit["issues"] if "claim" in i["rule"]]}


def main(argv: list[str] | None = None) -> int:
    out_dir = Path(argv[0]) if argv else OUT
    res = build(out_dir)
    print(f"ship: chat explain {res['explain']['ship']}, Wiley manuscript {res['manuscript']['ship']}")
    for m in ("explain", "manuscript"):
        print(f"  {m}: {res[m]['size_mm'][0]} x {res[m]['size_mm'][1]} mm")
        for i in res[m]["issues"]:
            print(f"    issue {i}")
        for i in res[m]["advisories"]:
            print(f"    advisory {i}")
    print(f"  Wiley double column = {res['width_mm_expected']} mm")
    print(f"takeaway: {res['takeaway']}")
    ck = res["check"]
    print("generating value vs recovered:")
    print(f"  true optimum on the grid {ck['true_optimum_on_grid']:.3f} A/mg at {ck['true_optimum_composition']}; campaign best "
          f"{ck['best_measured']:.3f} A/mg measured at {ck['best_composition']} (noise-free value there {ck['true_activity_at_best']:.3f}); "
          f"model at that composition {ck['model_mean_at_best']:.3f} +/- {2 * ck['model_sd_at_best']:.3f} (95%)")
    print(f"  headline value from the ternary's best_sample_value fact: {ck['best_sample_value_fact']}; "
          f"change on round {ROUNDS - 1}: {ck['improvement_last_round']:+.3f}")
    print(f"  {ck['new_phase']} generated on the hull -> in the hull panel's facts: {ck['new_phase_on_hull']}")
    lp = res["loop"]
    print(f"agent loop: round {ROUNDS - 1} via mm.figure ship {lp['round_n']['ship']} -> {lp['round_n']['png']}")
    print(f"            round {ROUNDS} via mm.edit   ship {lp['round_n1']['ship']} -> {lp['round_n1']['png']}")
    for k, v in lp["changed"].items():
        print(f"  changed in {k}: {', '.join(v)}")
    for i in lp["issues_n1"]:
        print(f"  round {ROUNDS} issue {i}")
    bad = round(res["check"]["best_sample_value_fact"] + 0.07, 2)
    rep = tampered_headline_check(bad)
    print(f"headline with {bad} typed in place of the computed best value: ship {rep['ship']}")
    for c in rep["claims"]:
        print(f"  {c}")
    print(res["json"])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
