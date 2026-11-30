"""Per-kind JSON Schemas (C12), and the skill's picker kept in step with the registry."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from mintfig import ExplainError
from mintfig._explain.layout import _POSITIONAL

import mintmatter  # noqa: F401 - registers the kinds
from mintmatter._core import _MATTER_KINDS, matter_kinds, to_jsonable
from mintmatter.schema import schema, validate

SKILL = Path(__file__).resolve().parents[1] / "skills" / "mintmatter" / "SKILL.md"
KINDS = sorted(matter_kinds())


@pytest.mark.parametrize("kind", KINDS)
def test_schema_validates_the_kinds_own_example(kind: str) -> None:
    sch = schema(kind)
    info = _MATTER_KINDS[kind]
    assert sch["title"] == kind and sch["type"] == "object"
    # required: the positional arguments without a default, the same keys mintfig's loader asks for
    assert sch["required"] == list(info.required) == [p for p in info.positional if p in sch["required"]]
    assert tuple(sch["required"]) == _POSITIONAL[kind]
    assert set(sch["properties"]) == {"kind", *info.valid}
    assert sch["additionalProperties"] is False
    example = json.loads(json.dumps(to_jsonable(info.example())))
    assert sch["examples"] == [example]
    assert validate(example, sch) == []
    assert validate({"kind": kind, **example}, sch) == []
    json.dumps(sch)


def test_schema_map_and_errors() -> None:
    kinds = schema()
    assert list(kinds) == KINDS
    assert all(isinstance(d, str) and d for d in kinds.values())
    assert schema("xrd") == schema("matter.xrd")
    with pytest.raises(ExplainError) as err:
        schema("xrdd")
    assert "matter.xrd" in err.value.fix_hint


def test_kinds_with_an_alternative_input_do_not_require_their_positional_arrays() -> None:
    """parity_density (binned=) and line_profile (maps=) default their arrays to None: a spec
    without them is valid, and mintfig loads it."""
    assert schema("parity_density")["required"] == [] and schema("line_profile")["required"] == []
    assert schema("xrd")["required"] == ["two_theta", "intensity"]


def test_validate_reports_wrong_types_missing_and_unknown_arguments() -> None:
    sch = schema("xrd")
    errors = validate({"two_theta": "20-80", "intensity2": [1, 2]}, sch)
    text = " ".join(errors)
    assert "$.two_theta: expected array" in text
    assert "missing required 'intensity'" in text
    assert "unexpected property 'intensity2'" in text
    crystal = schema("crystal")["properties"]
    assert crystal["zone_axis"]["default"] is None
    assert {"type": "null"} in crystal["zone_axis"]["anyOf"]


def _picker_rows(text: str) -> dict[str, str]:
    """``{kind: data-arguments cell}`` from the skill's picker table."""
    rows = {}
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 3 and (m := re.match(r"`(matter\.[a-z0-9_]+)`", cells[1])):
            rows[m.group(1)] = cells[2].strip("`")
    return rows


def _expected_row(kind: str) -> str:
    info = _MATTER_KINDS[kind]
    return f"| <question> | `{kind}` | `{', '.join(info.positional)}` | |  ({schema()[kind]})"


def test_skill_picker_covers_every_registered_kind() -> None:
    """The picker is generated against the registry: a new kind fails here until it has a row."""
    text = SKILL.read_text("utf-8")
    assert len(text.encode("utf-8")) < 12_000
    rows = _picker_rows(text)
    missing = [k for k in KINDS if k not in rows]
    assert not missing, "Add these rows to the SKILL.md picker:\n" + "\n".join(_expected_row(k) for k in missing)
    stale = {k: v for k, v in rows.items() if k in _MATTER_KINDS and v != ", ".join(_MATTER_KINDS[k].positional)}
    assert not stale, "Data arguments out of date:\n" + "\n".join(_expected_row(k) for k in stale)
