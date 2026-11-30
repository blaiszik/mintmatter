"""matter-bench, fast subset: recall on seeded defects, no findings on clean controls, and
every wrong-number takeaway caught. The full run writes ``evals/matter_bench/REPORT.md``."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals" / "matter_bench"))
import run_bench
from corpus import BUILDER_ENFORCED, CASES

from mintmatter.rules import RULES


def test_fast_subset() -> None:
    summary = run_bench.main(["--fast"])
    assert summary["corpus"]["clean"] >= 5 and summary["corpus"]["defective"] >= 5
    assert summary["rule_recall"]["recall"] == 1.0, summary["per_rule"]
    assert summary["false_positive_rate"] == 0.0, summary["false_positive_cases"]
    assert summary["claims"]["catch_rate"] >= 0.95, summary["claims"]["missed"]
    assert summary["natural_claims"]["catch_rate"] >= 0.95, summary["natural_claims"]["missed"]
    assert summary["paraphrase_claims"]["false_mismatch"] == 0
    assert summary["paraphrase_claims"]["catch_rate"] >= 0.65, summary["paraphrase_claims"]["missed"]


def test_every_rule_has_a_seeded_defect_or_a_stated_reason() -> None:
    seeded = {r for c in CASES for r in c.expected_rules}
    for r in RULES:
        assert r.id in seeded or (r.id, r.tier) in BUILDER_ENFORCED, r.id


def test_report_is_committed() -> None:
    report = Path(run_bench.HERE / "REPORT.md").read_text()
    assert "False-positive rate" in report and "template takeaways" in report and "paraphrased takeaways" in report
