"""mintmatter's four MCP tools, served by mintfig's MCP server through ``mintfig.mcp``."""

from __future__ import annotations

import base64
from pathlib import Path

import pytest
from mintfig import mcp_server
from mintfig.mcp_server import MCPServer

from mintmatter import mcp as matter_mcp

FIX = Path(__file__).parent / "fixtures"
NAMES = ["matter_inspect", "matter_figure", "matter_check", "matter_edit"]


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> MCPServer:
    """A server whose only extension tools are mintmatter's (registered directly)."""
    monkeypatch.setattr(mcp_server, "_EXTENSION_TOOLS", {})
    monkeypatch.setattr(mcp_server, "_tool_entry_points", list)
    matter_mcp.register()
    return MCPServer()


def _call(server: MCPServer, name: str, arguments: dict) -> dict:
    reply = server.handle_message(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
    )
    return reply["result"]


def test_tools_are_listed_after_the_builtins_with_honest_annotations(server: MCPServer) -> None:
    tools = {t["name"]: t for t in server._tools}
    assert [t["name"] for t in server._tools][-4:] == NAMES
    assert tools["matter_inspect"]["annotations"]["readOnlyHint"] is True
    check = tools["matter_check"]
    assert "executes the file's code" in check["description"] and "not a sandbox" in check["description"]
    assert check["annotations"]["openWorldHint"] is True
    for name in ("matter_inspect", "matter_figure", "matter_check"):
        assert "disk" in tools[name]["description"]
    for name in NAMES:
        assert tools[name]["inputSchema"]["additionalProperties"] is False


def test_inspect_figure_edit_check(server: MCPServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    info = _call(server, "matter_inspect", {"path": str(FIX / "LiCoO2.cif")})
    assert not info["isError"] and info["structuredContent"]["suggested_kind"] == "matter.crystal"
    panel = info["structuredContent"]["call"]["panel"]

    fig = _call(server, "matter_figure", {"panels": [panel], "files": [str(FIX / "NaCl_CuKa.xy")],
                                          "journal": "nature", "columns": "double"})
    assert not fig["isError"]
    sc = fig["structuredContent"]
    assert sc["ship"] is True and sc["tool"] == "matter_figure"
    assert isinstance(sc["facts"], dict) and sc["facts"]["a"][0]["sentence"]
    assert any(a["rule"] == "matter_no_takeaway" for a in sc["advisories"])
    assert [c["type"] for c in fig["content"]] == ["text", "image"]
    assert base64.b64decode(fig["content"][1]["data"])[:8] == b"\x89PNG\r\n\x1a\n"
    assert server.last_figure["tool"] == "matter_figure" and isinstance(server.last_figure["facts"], list)

    out = tmp_path / "edited.png"
    edit = _call(server, "matter_edit", {"figure": sc["spec"], "panels": {"a": {"zone_axis": [0, 0, 1]}},
                                         "journal": "jacs", "columns": "single", "out": str(out)})
    assert not edit["isError"] and edit["structuredContent"]["ship"] is True and out.is_file()
    checked = _call(server, "matter_check", {"path": str(out)})
    assert not checked["isError"] and checked["structuredContent"]["spec"] == edit["structuredContent"]["spec"]


@pytest.mark.parametrize(
    ("name", "arguments", "rule"),
    [
        ("matter_figure", {"files": ["x.cif"], "bogus": 1}, "unknown_argument"),
        ("matter_figure", {}, "missing_argument"),
        ("matter_inspect", {"path": "does-not-exist.cif"}, "file_not_found"),
        ("matter_check", {"path": str(FIX / "LiCoO2.cif")}, "unsupported_file_type"),
        ("matter_figure", {"files": [str(FIX / "NaCl_CuKa.xy")], "out": "fig.html"}, "invalid_out"),
        ("matter_figure", {"files": [str(FIX / "NaCl_CuKa.xy")], "bundle": "/definitely/not/here/b"}, "invalid_out"),
        ("matter_edit", {"figure": {"format": "mintmatter.figure/1", "panels": [{"kind": "matter.xrd"}]},
                         "panels": {"q": {}}}, "unknown_panel"),
    ],
)
def test_bad_calls_are_errors_with_a_fix_hint(server: MCPServer, name: str, arguments: dict, rule: str) -> None:
    result = _call(server, name, arguments)
    assert result["isError"] is True
    err = result["structuredContent"]
    assert err["rule"] == rule and err["fix_hint"]


def test_check_executes_scripts_through_mintfigs_runner(server: MCPServer, tmp_path: Path) -> None:
    script = tmp_path / "plot.py"
    script.write_text(
        "import matplotlib.pyplot as plt\nfig, ax = plt.subplots(figsize=(4, 3))\n"
        "ax.plot([1, 2, 3], [2, 4, 8])\nax.set_xlabel('Cycle')\nax.set_ylabel('Capacity (mAh)')\n"
    )
    result = _call(server, "matter_check", {"path": str(script)})
    assert not result["isError"]
    assert result["structuredContent"]["tool"] == "matter_check"
    assert result["structuredContent"]["figure_count"] == 1


def test_check_draws_a_review_sheet(server: MCPServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "fig.png"
    made = _call(server, "matter_figure", {"files": [str(FIX / "NaCl_CuKa.xy")], "out": str(out)})
    assert not made["isError"]
    sheet = tmp_path / "review.png"
    checked = _call(server, "matter_check", {"path": str(out), "review": str(sheet), "review_fixed": True})
    assert not checked["isError"] and sheet.stat().st_size > 0
    review = checked["structuredContent"]["review"]
    assert review["path"] == str(sheet.resolve()) or review["path"] == str(sheet)
    assert review["fixed"] is not None and review["text"].startswith("mintmatter review:")


@pytest.mark.parametrize(
    ("arguments", "rule"),
    [
        ({"review": "sheet.svg"}, "invalid_out"),
        ({"review_fixed": True}, "missing_argument"),
        ({"review": "sheet.png", "path": "SCRIPT"}, "unsupported_file_type"),
    ],
)
def test_check_review_inputs_are_validated(server: MCPServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                           arguments: dict, rule: str) -> None:
    monkeypatch.chdir(tmp_path)
    script = tmp_path / "plot.py"
    script.write_text("import matplotlib.pyplot as plt\nplt.plot([1, 2])\n")
    spec = tmp_path / "fig.json"
    assert not _call(server, "matter_figure", {"files": [str(FIX / "NaCl_CuKa.xy")], "out": str(spec)})["isError"]
    args = {"path": str(spec), **arguments}
    if args["path"] == "SCRIPT":
        args["path"] = str(script)
    result = _call(server, "matter_check", args)
    assert result["isError"] is True and result["structuredContent"]["rule"] == rule
