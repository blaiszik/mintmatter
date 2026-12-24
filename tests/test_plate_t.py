"""Matter panels inside a ``mint.compose`` plate (gallery plate T)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import mintfig as mint
import pytest

pytestmark = pytest.mark.skipif(not hasattr(mint, "compose"), reason="needs mintfig with mint.compose")
SCRIPT = Path(__file__).resolve().parents[1] / "gallery" / "plate_t_compose.py"


def _script():
    spec = importlib.util.spec_from_file_location("plate_t_compose", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_instrument_files_become_one_plate(tmp_path: Path) -> None:
    plate = _script().build(tmp_path, dpi=100)
    kinds = [f.kind for f in plate.forms.values()]
    assert kinds == ["matter.crystal", "matter.xrd", "matter.nyquist", "matter.cv", "matter.gcd"]
    assert plate.width_mm == pytest.approx(183.0)
    assert plate.caption.count("Cyclic voltammetry") == 1  # the title is not said twice
    # The domain audit still speaks: the fixtures state no wavelength.
    assert any(i["rule"] == "matter_condition_unstated" and i["panel"] == "b" for i in plate.issues)


def test_matter_panels_survive_the_saved_png(tmp_path: Path) -> None:
    first = _script().build(tmp_path, dpi=100)
    again = mint.recompose(tmp_path / "plate_t_compose.png", look="ember", journal="science")
    assert [f.kind for f in again.forms.values()] == [f.kind for f in first.forms.values()]
    assert again.look.name == "ember" and again.ship, again.issues
