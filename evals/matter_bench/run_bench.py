"""Run matter-bench: ``mm.check_matter`` over the seeded-defect corpus and the claim cases.

Reports
- per-rule recall: of the defective cases seeded with a rule's defect, the share where
  the rule fired;
- the false-positive rate on clean controls: the share of clean cases where any
  mintmatter rule fired, and which rules did;
- the claim-mismatch catch rate: of wrong-number takeaways (every computed numeric fact
  of every kind), the share reported as ``claim_number_mismatch``; and the share of
  right-number takeaways confirmed (neither a mismatch nor unverified).

Writes ``report.json`` and ``REPORT.md`` beside this file. ``--fast`` runs the subset the
test suite uses and writes nothing.

    .venv/bin/python evals/matter_bench/run_bench.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from corpus import (
    CASES,
    Case,
    ClaimCase,
    claim_cases,
    claim_panel,
    natural_claim_cases,
    paraphrase_claim_cases,
)
from mintmatter.audit import check_matter
from mintmatter.rules import rule_table

from mintfig.epistemic import audit_epistemic


def run_case(case: Case) -> dict[str, Any]:
    t0 = time.perf_counter()
    obj = case.build()
    try:
        rep = check_matter(obj)
    finally:
        fig = getattr(obj, "fig", obj)
        plt.close(fig)
    # the registry's rules, and any build-time rule a case was seeded for (other build-time
    # advisories belong to the kinds, not to this audit)
    counted = {r["id"] for r in rule_table()} | set(case.expected_rules)
    fired = sorted({i["rule"] for i in rep["issues"] if i.get("rule") in counted})
    status = {f"{c['id']}/{c['tier']}": c["status"] for c in rep["matter_rules_checked"]}
    return {
        "case_id": case.case_id,
        "split": case.split,
        "source": case.source,
        "family": case.family,
        "expected": list(case.expected_rules),
        "fired": fired,
        "missed": [r for r in case.expected_rules if r not in fired],
        "extra": [r for r in fired if r not in case.expected_rules],
        "ship": bool(rep["ship"]),
        "status": status,
        "seconds": round(time.perf_counter() - t0, 3),
    }


_PANELS: dict[str, Any] = {}


def run_claim(c: ClaimCase) -> dict[str, Any]:
    panel = _PANELS.setdefault(c.kind, claim_panel(c.kind))
    issues = audit_epistemic(c.takeaway, {"a": panel})
    rules = [i["rule"] for i in issues]
    mismatch = "claim_number_mismatch" in rules
    unverified = "claim_number_unverified" in rules
    ok = mismatch if c.expect == "mismatch" else (not mismatch and not unverified)
    return {
        "case_id": c.case_id,
        "kind": c.kind,
        "quantity": c.quantity,
        "takeaway": c.takeaway,
        "expect": c.expect,
        "mismatch": mismatch,
        "unverified": unverified,
        "ok": ok,
    }


#: Earlier measurements, kept so the report shows each change; not recomputed.
#: (label, wrong, caught, right, confirmed, false mismatches)
PARAPHRASE_HISTORY = [
    ("Round 2, before binding read items, units, synonyms (72 sentences, 21 kinds)", 72, 4, 72, 28, 0),
    ("Round 2, after", 72, 53, 72, 63, 0),
    ("Round 3, before (114 sentences with the 11 newer kinds; their labels and synonyms not yet added)",
     114, 64, 114, 83, 1),
    ("Round 4, before: units written with \"per\" did not bind", 114, 80, 114, 101, 0),
]
TEMPLATE_HISTORY = [("Round 3, before (39 kinds registered, newer kinds without synonyms)", 265, 250, 265, 250, 0)]
PARAPHRASE_BEFORE = {"wrong": 72, "caught": 4, "right": 72, "confirmed": 28, "false_mismatch": 0}


def _claim_rates(claims: list[dict[str, Any]]) -> dict[str, Any]:
    wrong = [c for c in claims if c["expect"] == "mismatch"]
    right = [c for c in claims if c["expect"] == "confirmed"]
    return {
        "wrong": len(wrong),
        "caught": sum(c["ok"] for c in wrong),
        "catch_rate": round(sum(c["ok"] for c in wrong) / len(wrong), 4) if wrong else None,
        "right": len(right),
        "confirmed": sum(c["ok"] for c in right),
        "confirm_rate": round(sum(c["ok"] for c in right) / len(right), 4) if right else None,
        "false_mismatch": sum(c["mismatch"] for c in right),
        "false_mismatch_rate": round(sum(c["mismatch"] for c in right) / len(right), 4) if right else None,
        "missed": [c["takeaway"] for c in wrong if not c["ok"]],
        "not_confirmed": [c["takeaway"] for c in right if not c["ok"]],
    }


def summarise(
    cases: list[dict[str, Any]],
    claims: list[dict[str, Any]],
    natural: list[dict[str, Any]] = (),
    paraphrase: list[dict[str, Any]] = (),
) -> dict[str, Any]:
    per_rule: dict[str, dict[str, int]] = defaultdict(lambda: {"seeded": 0, "caught": 0, "fp_clean": 0})
    for r in cases:
        for rule_id in r["expected"]:
            per_rule[rule_id]["seeded"] += 1
            per_rule[rule_id]["caught"] += rule_id in r["fired"]
        if r["split"] == "clean":
            for rule_id in r["fired"]:
                per_rule[rule_id]["fp_clean"] += 1
    for row in rule_table():
        per_rule.setdefault(row["id"], {"seeded": 0, "caught": 0, "fp_clean": 0})
    clean = [r for r in cases if r["split"] == "clean"]
    defective = [r for r in cases if r["split"] == "defective"]
    seeded = sum(v["seeded"] for v in per_rule.values())
    caught = sum(v["caught"] for v in per_rule.values())
    wrong = [c for c in claims if c["expect"] == "mismatch"]
    right = [c for c in claims if c["expect"] == "confirmed"]
    by_kind: dict[str, dict[str, int]] = defaultdict(lambda: {"wrong": 0, "caught": 0, "right": 0, "confirmed": 0})
    for c in claims:
        k = by_kind[c["kind"]]
        if c["expect"] == "mismatch":
            k["wrong"] += 1
            k["caught"] += c["ok"]
        else:
            k["right"] += 1
            k["confirmed"] += c["ok"]
    return {
        "corpus": {
            "cases": len(cases),
            "clean": len(clean),
            "defective": len(defective),
            "by_source": {s: sum(r["source"] == s for r in cases) for s in ("matplotlib", "mintmatter", "tampered")},
        },
        "rule_recall": {"seeded": seeded, "caught": caught, "recall": round(caught / seeded, 4) if seeded else None},
        "cases_fully_caught": sum(not r["missed"] for r in defective),
        "false_positive_rate": round(sum(bool(r["fired"]) for r in clean) / len(clean), 4) if clean else None,
        "false_positive_cases": [{"case_id": r["case_id"], "fired": r["fired"]} for r in clean if r["fired"]],
        "per_rule": {k: {**v, "recall": round(v["caught"] / v["seeded"], 4) if v["seeded"] else None} for k, v in sorted(per_rule.items())},
        "natural_claims": _claim_rates(list(natural)),
        "paraphrase_claims": {**_claim_rates(list(paraphrase)), "before": PARAPHRASE_BEFORE,
                              "kinds": len({c["kind"] for c in paraphrase})},
        "claims": {
            "wrong": len(wrong),
            "caught": sum(c["ok"] for c in wrong),
            "catch_rate": round(sum(c["ok"] for c in wrong) / len(wrong), 4) if wrong else None,
            "right": len(right),
            "confirmed": sum(c["ok"] for c in right),
            "confirm_rate": round(sum(c["ok"] for c in right) / len(right), 4) if right else None,
            "kinds": len(by_kind),
            "by_kind": dict(sorted(by_kind.items())),
            "missed": [c["takeaway"] for c in wrong if not c["ok"]],
            "not_confirmed": [c["takeaway"] for c in right if not c["ok"]],
        },
    }


def _markdown(summary: dict[str, Any], cases: list[dict[str, Any]]) -> str:
    s = summary
    rows = {r["id"]: r for r in rule_table()}
    lines = [
        "# matter-bench report",
        "",
        (
            "Generated by `evals/matter_bench/run_bench.py` from the synthetic corpus in "
            "`corpus.py` (no images are stored). Every figure is synthetic."
        ),
        "",
        (
            "Caveat: the corpus and the rules were written together, by the same author, and three rules were "
            "adjusted when clean controls first produced findings (a P/P0 axis read as unitless, 'Reaction "
            "coordinate', E_F read as a formation energy E_f). Read recall and the false-positive rate as a "
            "regression baseline, not as an estimate on figures in the wild."
        ),
        "",
        (
            f"- Corpus: {s['corpus']['cases']} figures ({s['corpus']['defective']} with seeded defects, "
            f"{s['corpus']['clean']} clean controls); by source: "
            + ", ".join(f"{k} {v}" for k, v in s["corpus"]["by_source"].items())
        ),
        (
            f"- Rule recall: {s['rule_recall']['caught']}/{s['rule_recall']['seeded']} seeded defects caught "
            f"({s['rule_recall']['recall']:.1%}); {s['cases_fully_caught']}/{s['corpus']['defective']} defective "
            "figures had every seeded rule fire."
        ),
        (
            f"- False-positive rate on clean controls: {s['false_positive_rate']:.1%} "
            f"({len(s['false_positive_cases'])}/{s['corpus']['clean']} clean figures with any mintmatter finding)."
        ),
        (
            f"- Claim mismatch catch rate, template takeaways (\"<label> of <item> is <value> <unit>\", the "
            f"quantity's own wording): {s['claims']['caught']}/{s['claims']['wrong']} "
            f"({s['claims']['catch_rate']:.1%}) across {s['claims']['kinds']} kinds; right numbers confirmed "
            f"{s['claims']['confirmed']}/{s['claims']['right']} ({s['claims']['confirm_rate']:.1%})."
        ),
        (
            f"- Claim mismatch catch rate, paraphrased takeaways (other wording, synonyms, quantity implied): "
            f"{s['paraphrase_claims']['caught']}/{s['paraphrase_claims']['wrong']} "
            f"({s['paraphrase_claims']['catch_rate']:.1%}) across {s['paraphrase_claims']['kinds']} kinds; "
            f"false mismatches on right numbers {s['paraphrase_claims']['false_mismatch']}/"
            f"{s['paraphrase_claims']['right']} (history in the paraphrase section)."
        ),
        "",
        "## Per rule",
        "",
        "| Rule | Tiers | Seeded | Caught | Recall | Fired on clean |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    tiers: dict[str, list[str]] = defaultdict(list)
    for r in rule_table():
        tiers[r["id"]].append(r["tier"])
    for rid, v in s["per_rule"].items():
        rec = f"{v['recall']:.0%}" if v["recall"] is not None else "n/a"
        lines.append(f"| `{rid}` | {', '.join(tiers.get(rid, ['?']))} | {v['seeded']} | {v['caught']} | {rec} | {v['fp_clean']} |")
    unseeded = [rid for rid, v in s["per_rule"].items() if not v["seeded"] and rid in rows]
    if unseeded:
        lines += ["", "Rules with no seeded defect: " + ", ".join(f"`{r}`" for r in unseeded) + "."]
    if s["false_positive_cases"]:
        lines += ["", "## Clean controls with findings", ""]
        lines += [f"- `{r['case_id']}`: {', '.join(r['fired'])}" for r in s["false_positive_cases"]]
    missed = [r for r in cases if r["missed"]]
    if missed:
        lines += ["", "## Seeded defects missed", ""]
        lines += [f"- `{r['case_id']}`: missed {', '.join(r['missed'])} (fired: {', '.join(r['fired']) or 'none'})" for r in missed]
    lines += ["", "## Claims by kind", "", "| Kind | Wrong caught | Right confirmed |", "| :--- | ---: | ---: |"]
    for kind, v in s["claims"]["by_kind"].items():
        lines.append(f"| {kind} | {v['caught']}/{v['wrong']} | {v['confirmed']}/{v['right']} |")
    if s["claims"]["missed"]:
        lines += ["", "Wrong-number takeaways not caught:", ""] + [f"- {t}" for t in s["claims"]["missed"]]
    if s["claims"]["not_confirmed"]:
        lines += ["", "Right-number takeaways not confirmed:", ""] + [f"- {t}" for t in s["claims"]["not_confirmed"]]
    n = s["natural_claims"]
    if n["wrong"]:
        lines += [
            "",
            "## Hand-written takeaways naming the quantity",
            "",
            (
                "The per-fact claims above follow one template (\"<label> of <item> is <value> <unit>\"). These are "
                "written the way a person would, some in other units (meV for eV, Å for nm, V for mV, % for a fraction)."
            ),
            "",
            (
                f"- Wrong numbers caught: {n['caught']}/{n['wrong']} ({n['catch_rate']:.1%}); right numbers "
                f"confirmed: {n['confirmed']}/{n['right']} ({n['confirm_rate']:.1%})."
            ),
        ]
        lines += [f"- Not caught: {t}" for t in n["missed"]] + [f"- Not confirmed: {t}" for t in n["not_confirmed"]]
    pp = s["paraphrase_claims"]
    if pp["wrong"]:
        lines += [
            "",
            "## Paraphrased takeaways",
            "",
            (
                "Two sentences per main quantity of each kind, written before the binding was extended and kept "
                "as written: different word order, everyday synonyms, or the item named and the quantity implied "
                "(\"a mean Co–O distance of 1.92 Å\"). Each has a right-number and a wrong-number version."
            ),
            "",
            "| Measurement | Wrong numbers caught | Right numbers confirmed | False mismatches on right numbers |",
            "| :--- | ---: | ---: | ---: |",
            *[f"| {lab} | {c}/{w} ({c / w:.1%}) | {cf}/{r} | {fm}/{r} |" for lab, w, c, r, cf, fm in PARAPHRASE_HISTORY],
            (
                f"| Now ({pp['wrong']} sentences, {pp['kinds']} kinds) | {pp['caught']}/{pp['wrong']} "
                f"({pp['catch_rate']:.1%}) | {pp['confirmed']}/{pp['right']} | {pp['false_mismatch']}/{pp['right']} |"
            ),
            "",
            (
                "Template takeaways: "
                + "; ".join(f"{lab}: {c}/{w} caught, {cf}/{r} confirmed" for lab, w, c, r, cf, _ in TEMPLATE_HISTORY)
                + f"; now: {s['claims']['caught']}/{s['claims']['wrong']} caught, "
                f"{s['claims']['confirmed']}/{s['claims']['right']} confirmed."
            ),
            "",
            "Still unbound (reported unverified, never a guessed mismatch):",
            "",
        ]
        lines += [f"- {t}" for t in pp["missed"]]
        if pp["not_confirmed"]:
            lines += ["", "Right numbers not confirmed:", ""] + [f"- {t}" for t in pp["not_confirmed"]]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--fast", action="store_true", help="run the fast subset and write nothing")
    args = ap.parse_args(argv)
    chosen = [c for c in CASES if c.fast] if args.fast else CASES
    cases = [run_case(c) for c in chosen]
    claims = [run_claim(c) for c in claim_cases()]
    natural = [run_claim(c) for c in natural_claim_cases()]
    paraphrase = [run_claim(c) for c in paraphrase_claim_cases()]
    summary = summarise(cases, claims, natural, paraphrase)
    if not args.fast:
        slim = [{k: v for k, v in r.items() if k != "status"} for r in cases]
        report = {"summary": summary, "cases": slim, "claims": claims, "natural_claims": natural,
                  "paraphrase_claims": paraphrase}
        (HERE / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        (HERE / "REPORT.md").write_text(_markdown(summary, cases))
    print(json.dumps({k: summary[k] for k in ("corpus", "rule_recall", "false_positive_rate")}, indent=2))
    keys = ("wrong", "caught", "catch_rate", "right", "confirmed", "confirm_rate")
    print("claims:", {k: summary["claims"][k] for k in keys})
    print("natural claims:", {k: summary["natural_claims"][k] for k in keys})
    print("paraphrase claims:", {k: summary["paraphrase_claims"][k] for k in (*keys, "false_mismatch")})
    return summary


if __name__ == "__main__":
    main()
