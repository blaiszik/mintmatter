"""Tests for version consistency across manifests, CLI --version, and agent extension wiring."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

import mintmatter
from mintmatter.cli import main

REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_MCP_ENTRY = {
    "command": "uvx",
    "args": ["--from", "mintmatter", "mintfig", "mcp"],
}


def _pyproject_version() -> str:
    text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*"([^"]+)"', text, flags=re.MULTILINE)
    assert match is not None, "Could not find project version in pyproject.toml"
    return match.group(1)


def test_version_consistency_across_all_manifests() -> None:
    expected = _pyproject_version()
    assert mintmatter.__version__ == expected

    gem = json.loads((REPO_ROOT / "gemini-extension.json").read_text(encoding="utf-8"))
    assert gem["version"] == expected
    assert gem["mcpServers"]["mintmatter"] == EXPECTED_MCP_ENTRY
    assert (REPO_ROOT / gem["contextFileName"]).is_file()

    mkt = json.loads((REPO_ROOT / ".claude-plugin" / "marketplace.json").read_text(encoding="utf-8"))
    assert mkt["metadata"]["version"] == expected
    assert mkt["plugins"][0]["version"] == expected

    plugin = json.loads((REPO_ROOT / "plugins" / "claude-code" / ".claude-plugin" / "plugin.json").read_text("utf-8"))
    assert plugin["version"] == expected

    mcp = json.loads((REPO_ROOT / "plugins" / "claude-code" / ".mcp.json").read_text(encoding="utf-8"))
    assert mcp["mcpServers"]["mintmatter"] == EXPECTED_MCP_ENTRY


def test_cli_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert f"mintmatter {mintmatter.__version__}" in capsys.readouterr().out


def test_claude_plugin_skill_stays_in_sync() -> None:
    canonical = (REPO_ROOT / "skills" / "mintmatter" / "SKILL.md").read_text(encoding="utf-8")
    mirror = (REPO_ROOT / "plugins" / "claude-code" / "skills" / "mintmatter" / "SKILL.md").read_text(encoding="utf-8")
    assert mirror == canonical
