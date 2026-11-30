"""The ``mintmatter`` command line: exit codes 0 ship / 1 fix / 2 error, ``--json`` everywhere."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mintmatter.cli import main

FIX = Path(__file__).parent / "fixtures"


def _json(capsys: pytest.CaptureFixture[str], argv: list[str]) -> tuple[int, dict]:
    code = main(argv)
    return code, json.loads(capsys.readouterr().out)


def test_inspect_json_and_text(capsys: pytest.CaptureFixture[str]) -> None:
    code, info = _json(capsys, ["inspect", str(FIX / "LiCoO2.cif"), "--json"])
    assert code == 0 and info["ok"] is True and info["suggested_kind"] == "matter.crystal"
    assert main(["inspect", str(FIX / "NaCl_CuKa.xy")]) == 0
    out = capsys.readouterr().out
    assert "Peak 1 at 2θ = 31.72°" in out and "\033[" not in out  # no colour in a pipe


def test_plot_edit_check_loop(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fig = tmp_path / "fig.png"
    code, r = _json(capsys, ["plot", str(FIX / "SrTiO3.cif"), str(FIX / "NaCl_CuKa.xy"), "--journal", "nature",
                             "--columns", "double", "--takeaway", "SrTiO3 is cubic with a cell volume of 59.55 Å³",
                             "--out", str(fig), "--json"])
    assert code == 0 and r["ship"] is True and r["paths"]["figure"] == str(fig.resolve())
    edited = tmp_path / "fig_acs.png"
    code, e = _json(capsys, ["edit", str(fig), "--set", "a.zone_axis=[0,0,1]", "--journal", "jacs",
                             "--columns", "single", "--out", str(edited), "--json"])
    assert code == 0 and e["spec"]["panels"][0]["zone_axis"] == [0, 0, 1] and e["journal"] == "acs"
    code, c = _json(capsys, ["check", str(edited), "--json"])
    assert code == 0 and c["ship"] is True and c["spec"] == e["spec"]


@pytest.mark.parametrize(
    "argv",
    [
        ["inspect", "missing.cif", "--json"],
        ["check", "notes.txt", "--json"],
        ["schema", "xrdd", "--json"],
        ["plot", str(FIX / "NaCl_CuKa.xy"), "--journal", "nautre", "--json"],
    ],
)
def test_errors_exit_2_with_a_fix_hint(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    code, payload = _json(capsys, argv)
    assert code == 2 and payload["ok"] is False and payload["fix_hint"]


def test_edit_unknown_argument_names_the_valid_ones(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    spec = tmp_path / "fig.json"
    assert main(["plot", str(FIX / "SrTiO3.cif"), "--out", str(spec)]) == 0
    capsys.readouterr()
    code, err = _json(capsys, ["edit", str(spec), "--set", "a.zone_axs=[0,0,1]", "--json"])
    assert code == 2 and "zone_axis" in err["fix_hint"]


def test_schema_and_kinds(capsys: pytest.CaptureFixture[str]) -> None:
    code, sch = _json(capsys, ["schema", "xrd", "--json"])
    assert code == 0 and sch["required"] == ["two_theta", "intensity"]
    code, kinds = _json(capsys, ["kinds", "--json"])
    assert code == 0 and any(k["kind"] == "matter.crystal" for k in kinds)
    assert main(["schema", "crystal"]) == 0
    assert "zone_axis" in capsys.readouterr().out


def test_check_runs_a_script_in_a_subprocess(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script = tmp_path / "plot.py"
    script.write_text(
        "import matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots(figsize=(4, 3))\n"
        "ax.plot([1, 2, 3], [2, 4, 8])\nax.set_xlabel('Cycle')\nax.set_ylabel('Capacity (mAh)')\n"
        "fig.savefig('plot.png', dpi=150)\n"
    )
    code, out = _json(capsys, ["check", str(script), "--json", "--timeout", "120"])
    assert code in (0, 1) and len(out["figures"]) == 1
    assert "subprocess" in " ".join(_check_help())


def _check_help() -> list[str]:
    from mintmatter.cli import _build_parser

    sub = next(a for a in _build_parser()._actions if a.dest == "command")
    return [sub.choices["check"].description]


def test_check_writes_a_review_sheet(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fig = tmp_path / "fig.png"
    assert main(["plot", str(FIX / "NaCl_CuKa.xy"), "--out", str(fig)]) in (0, 1)
    capsys.readouterr()
    sheet = tmp_path / "review.png"
    code, c = _json(capsys, ["check", str(fig), "--review", str(sheet), "--fixed", "--json"])
    assert code in (0, 1) and sheet.stat().st_size > 0
    review = c["review"]
    assert review["path"] == str(sheet) and review["fixed"] is not None
    assert review["text"].startswith("mintmatter review:")
    assert all({"number", "rule", "title", "blocks_ship"} <= set(f) for f in review["findings"])
    assert main(["check", str(fig), "--review", str(tmp_path / "r.pdf")]) in (0, 1)
    assert "Review sheet:" in capsys.readouterr().out


@pytest.mark.parametrize("extra", [["--fixed"], ["--review", "sheet.svg"]])
def test_review_options_are_checked(tmp_path: Path, capsys: pytest.CaptureFixture[str], extra: list[str]) -> None:
    spec = tmp_path / "fig.json"
    assert main(["plot", str(FIX / "NaCl_CuKa.xy"), "--out", str(spec)]) in (0, 1)
    capsys.readouterr()
    code, err = _json(capsys, ["check", str(spec), *extra, "--json"])
    assert code == 2 and err["fix_hint"]


def test_review_refuses_a_script_with_a_clear_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script = tmp_path / "plot.py"
    script.write_text("import matplotlib.pyplot as plt\nplt.plot([1, 2])\n")
    code, err = _json(capsys, ["check", str(script), "--review", str(tmp_path / "r.png"), "--json"])
    assert code == 2 and ".py" in err["error"] and "mm.review" in err["fix_hint"]


def test_plot_takes_a_screen_width_and_a_source(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, r = _json(capsys, ["plot", str(FIX / "NaCl_CuKa.xy"), "--width", "chat", "--source", "Synthetic",
                             "--layout", "a", "--json"])
    assert code in (0, 1) and r["spec"]["width"] == "chat" and r["spec"]["source"] == "Synthetic"
    assert r["spec"]["layout"] == [["a"]]
