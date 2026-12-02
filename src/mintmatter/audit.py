"""``check_matter``: ``mint.check`` plus the materials and chemistry rules in :mod:`mintmatter.rules`.

Axes that carry ``ax._mintmatter`` (mintmatter panels) are audited from their data (the
``data`` tier); any other axes, such as a third-party Matplotlib figure, by its labels,
text and artists (the ``heuristic`` tier). A claim is checked against the panels' computed
facts as well as against what is drawn.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import mintfig as mint
import numpy as np
from matplotlib.figure import Figure

from ._core import fact_quantity
from .rules import rule_table, run_rules

__all__ = ["SAME_DEFECT", "check_chem", "check_matter", "rule_table"]

#: mintfig's own checks that report the same defect as a mintmatter rule. When both fire,
#: the mintmatter finding is reported and mintfig's is recorded on it under ``duplicates``.
SAME_DEFECT: dict[str, str] = {"rainbow_colormap": "matter_banned_colormap"}


def _fold_duplicates(base: list[dict[str, Any]], added: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``base`` without the issues a mintmatter finding in ``added`` repeats (``SAME_DEFECT``);
    each is recorded on its twin as ``duplicates: [{rule, message}]`` (the twin naming the
    same colour map, else the first)."""
    kept = []
    for issue in base:
        target = SAME_DEFECT.get(str(issue.get("rule")))
        twins = [a for a in added if target and a.get("rule") == target]
        if not twins:
            kept.append(issue)
            continue
        words = set(re.findall(r"[A-Za-z_]+", str(issue.get("message", "")).lower()))
        twin = next((a for a in twins if words & set(re.findall(r"'([A-Za-z_]+)'", str(a.get("message", "")).lower()))),
                    twins[0])  # fmt: skip
        twin.setdefault("duplicates", []).append({"rule": issue.get("rule"), "message": issue.get("message", "")})
    return kept


#: "Round 7", "cycle 300": an integer after an index word names a position, not a quantity.
_INDEX_RE = re.compile(
    r"\b(round|cycle|step|epoch|iteration|batch|generation|figure|panel|sample|run)s?\s+"
    r"(?:no\.\s*|number\s+|#\s*)?(\d[\d,]*)(?![\d.,]*\d)",
    re.IGNORECASE,
)
_CITED_RE = re.compile(r"'([^']+)'")


def _axis_values(fig: Figure, word: str) -> set[float]:
    """Every data value plotted along an axis whose label names ``word`` ("Cycle number")."""
    out: set[float] = set()
    rx = re.compile(rf"\b{re.escape(word)}", re.IGNORECASE)
    for ax in fig.axes:
        for k, label in enumerate((ax.get_xlabel(), ax.get_ylabel())):
            if not label or not rx.search(label):
                continue
            for line in ax.lines:
                vals = line.get_xdata() if k == 0 else line.get_ydata()
                out.update(float(v) for v in np.ravel(np.asarray(vals, dtype=float)) if np.isfinite(v))
            for coll in ax.collections:
                offs = np.asarray(coll.get_offsets(), dtype=float)
                if offs.ndim == 2 and offs.shape[1] == 2:
                    out.update(float(v) for v in offs[:, k] if np.isfinite(v))
    return out


def _drop_indices(issues: list[dict[str, Any]], text: str | None, fig: Figure) -> list[dict[str, Any]]:
    """Take out of ``claim_number_unverified`` every number that is an index ("Round 7") equal
    to a value on an axis labelled with that word; drop the issue when nothing is left. An
    index the axis does not hold is still reported."""
    if not text:
        return issues
    index = {m.group(2) for m in _INDEX_RE.finditer(text)
             if float(m.group(2).replace(",", "")) in _axis_values(fig, m.group(1))}  # fmt: skip
    if not index:
        return issues
    out = []
    for issue in issues:
        if issue.get("rule") != "claim_number_unverified":
            out.append(issue)
            continue
        head, sep, tail = str(issue.get("message", "")).partition(", which")
        cited = _CITED_RE.findall(head)
        keep = [c for c in cited if c.replace(",", "") not in {i.replace(",", "") for i in index}]
        if not keep:
            continue
        if len(keep) < len(cited):
            issue = {**issue, "message": "Takeaway cites " + ", ".join(f"'{c}'" for c in keep) + sep + tail}
        out.append(issue)
    return out


def _matter_panels(fig: Figure) -> dict[str, dict[str, Any]]:
    """The mintmatter axes of ``fig`` as the panel mappings mintfig's claim check reads."""
    out: dict[str, dict[str, Any]] = {}
    for i, ax in enumerate(fig.axes):
        info = getattr(ax, "_mintmatter", None)
        if info is None:
            continue
        facts = tuple(getattr(info, "facts", ()))
        out[f"axes {i}"] = {
            "kind": info.kind,
            "facts": [f.sentence() for f in facts],
            "quantities": [q for q in map(fact_quantity, facts) if q is not None],
        }
    return out


def _claim_issues(claim: str, panels: Mapping[str, Any]) -> list[dict[str, Any]]:
    from mintfig.epistemic import audit_epistemic

    issues = audit_epistemic(claim, panels)
    return [i for i in issues if str(i.get("rule", "")).startswith("claim_number")]


def check_matter(
    fig_or_exp: Figure | mint.Explanation,
    claim: str | None = None,
    *,
    width: str = "chat",
) -> dict[str, Any]:
    """Audit a figure with ``mint.check`` (or an Explanation's own summary) and the
    materials and chemistry rules.

    Returns the mintfig summary with the rules' findings added to ``issues`` (each with
    ``rule``, ``severity``, ``blocks_ship``, ``message``, ``fix_hint``, ``axes``, ``tier``
    and ``basis``, and ``where`` when the rule locates it; see :mod:`mintmatter.rules`), ``ship``
    recomputed, and ``matter_rules_checked``: one row per rule and
    tier with how many axes it ``applied`` to and its ``status`` ("failed", "passed" or
    "not_applicable"), so a rule that examined nothing is never reported as passed.
    ``claim`` is also checked against the mintmatter panels' computed facts: a number
    naming a computed quantity that it contradicts is a ``claim_number_mismatch``.
    A mintfig finding for the same defect as a mintmatter one (a ``rainbow_colormap`` beside
    ``matter_banned_colormap``) is reported once, as the mintmatter finding, which lists the
    other under ``duplicates``. On a slide target (:mod:`mintmatter.slides`) a figure taller
    than the slide allows is a blocking ``matter_slide_overflow``, a stroke under the minimum
    line width blocks, and more than three panels is ``matter_slide_many_panels``.
    """
    from ._plotly_audit import check_plotly_matter, is_plotly_figure

    if is_plotly_figure(fig_or_exp):
        return check_plotly_matter(fig_or_exp, claim=claim, width=width)

    is_exp = hasattr(fig_or_exp, "summary") and hasattr(fig_or_exp, "fig")
    fig = fig_or_exp.fig if hasattr(fig_or_exp, "fig") else fig_or_exp
    if not isinstance(fig, Figure):
        raise mint.ExplainError(
            f"check_matter() needs a Matplotlib Figure, Plotly Figure, or mint.Explanation, got {type(fig_or_exp).__name__}.",
            fix_hint="Pass the figure (plt.gcf(), exp.fig, Plotly go.Figure) or the result of mm.render(...).",
        )
    base: dict[str, Any] = dict(fig_or_exp.summary() if is_exp else mint.check(fig, claim, width=width))
    issues: list[dict[str, Any]] = list(base.get("issues", []))
    known = [str(i.get("message", "")) for i in issues]

    added: list[dict[str, Any]] = []
    if claim:
        panels = fig_or_exp.panels if is_exp else _matter_panels(fig)
        if panels:
            for issue in _claim_issues(claim, panels):
                if issue.get("message") not in known and (is_exp or issue["rule"] == "claim_number_mismatch"):
                    added.append(issue)

    found, checked = run_rules(fig, known)
    added.extend(found)
    if not is_exp:  # a bare figure: the panels' build-time issues are on their axes, not in a summary
        seen = known + [str(i.get("message", "")) for i in added]
        for ax in fig.axes:
            for issue in getattr(getattr(ax, "_mintmatter", None), "issues", ()) or ():
                msg = str(issue.get("message", ""))
                if issue.get("rule") != "matter_fact_mismatch" and not any(msg and msg in s for s in seen):
                    added.append({**dict(issue), "blocks_ship": bool(issue.get("blocks_ship", False)),
                                  "axes": fig.axes.index(ax), "tier": "build"})  # fmt: skip
                    seen.append(msg)
    # On a slide target: overflow, the panel count and thin strokes judged for a room (slides.py).
    from .slides import slide_findings

    issues, slide_added = slide_findings(fig_or_exp, fig, issues)
    added.extend(slide_added)
    # hairline_strokes, a warning elsewhere, blocks on a slide target
    added_blocks = [i for i in issues if i.get("rule") == "hairline_strokes" and i.get("blocks_ship")]
    issues = _fold_duplicates(issues, added) + added
    text = claim or getattr(fig_or_exp, "takeaway", None)
    issues = _drop_indices(issues, text, fig)
    if base.get("advisories"):
        base["advisories"] = _drop_indices(list(base["advisories"]), text, fig)
    blocking = any(i.get("blocks_ship") for i in added) or bool(added_blocks)
    return {
        **base,
        "issues": issues,
        "ship": bool(base.get("ship", True)) and not blocking,
        "matter_rules_checked": checked,
    }


#: Backwards-compatible alias.
check_chem = check_matter
