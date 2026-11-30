"""The README runs as written: every ```python block executes (in order, one namespace) and
prints exactly the ```text block that follows it, every ```bash line runs through the CLI, and
every local link or image it shows exists. Install lines are the one thing not executed."""

from __future__ import annotations

import contextlib
import io
import re
import shlex
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import pytest

from mintmatter.cli import main

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
_BLOCK = re.compile(r"^```(\w*)\n(.*?)^```", re.MULTILINE | re.DOTALL)
_LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)\)")


def _blocks() -> list[tuple[str, str]]:
    return [(m.group(1), m.group(2)) for m in _BLOCK.finditer(README.read_text("utf-8"))]


def _norm(text: str) -> str:
    return "\n".join(line.rstrip() for line in text.strip().splitlines())


@pytest.fixture
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A copy of the fixtures at the README's relative paths; outputs land here, not in the repo."""
    shutil.copytree(ROOT / "tests" / "fixtures", tmp_path / "tests" / "fixtures")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MPLBACKEND", "Agg")
    return tmp_path


def test_every_block_runs_and_prints_what_the_readme_shows(workdir: Path) -> None:
    blocks = _blocks()
    assert any(lang == "python" for lang, _ in blocks) and any(lang == "bash" for lang, _ in blocks)
    namespace: dict[str, object] = {"__name__": "__readme__"}
    try:
        for i, (lang, body) in enumerate(blocks):
            if lang == "python":
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    exec(compile(body, f"README block {i}", "exec"), namespace)  # noqa: S102 - the README's own code
                following = blocks[i + 1] if i + 1 < len(blocks) else None
                if following is not None and following[0] == "text":
                    assert _norm(out.getvalue()) == _norm(following[1]), f"README block {i} prints something else"
            elif lang == "bash":
                for line in filter(None, (ln.strip() for ln in body.splitlines())):
                    if line.startswith("pip install"):
                        continue  # installing is not part of the test
                    argv = shlex.split(line)
                    assert argv[0] == "mintmatter", f"README runs an unknown command: {line}"
                    with contextlib.redirect_stdout(io.StringIO()):
                        code = main(argv[1:])
                    assert code in (0, 1), f"{line!r} exited {code}"
            else:
                assert lang == "text", f"README block {i} has no runnable language ({lang!r})"
    finally:
        plt.close("all")
    assert (workdir / "nacl.png").is_file() and (workdir / "review.png").is_file()
    assert (workdir / "fig_acs.png").is_file()


def test_local_links_and_images_exist() -> None:
    text = _BLOCK.sub("", README.read_text("utf-8"))
    missing = [t for t in _LINK.findall(text) if "://" not in t and not t.startswith("#")
               and not (README.parent / t.split("#", 1)[0]).exists()]  # fmt: skip
    assert not missing, f"README links to files that do not exist: {missing}"
