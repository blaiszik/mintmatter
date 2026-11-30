"""The 17 rebuilt showcase plates: each ships in every mode at the exact width it names.

Builds every plate (and plate 09's four journal figures) at reduced resolution (150 dpi;
at 60-100 dpi FreeType fails to load a mathtext fallback glyph on macOS) into a temporary
directory; widths are resolved by preset name from ``mintfig.specs.JOURNALS``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from mintfig.specs import JOURNALS

GALLERY = Path(__file__).resolve().parents[1] / "gallery"
sys.path.insert(0, str(GALLERY))

import showcase
from showcase import p09_journals

PLATES = showcase.plates()


def _width(plate: showcase.Plate) -> float:
    if plate.journal is None:
        return JOURNALS["screen"].resolve_width_mm(plate.screen_width)
    import mintmatter as mm

    return JOURNALS[mm.get_journal(plate.journal).spec.name].resolve_width_mm(plate.columns)


@pytest.mark.slow
@pytest.mark.parametrize("plate", PLATES, ids=[p.number for p in PLATES])
def test_plate_ships_at_its_width(plate: showcase.Plate, tmp_path: Path) -> None:
    rec = showcase.build(plate, tmp_path, dpi=150)
    modes = ("explain", "manuscript") if plate.journal else ("explain",)
    assert tuple(rec["ship"]) == modes
    for mode in modes:
        assert rec["ship"][mode], rec["blocking"][mode]
        assert rec["sizes_mm"][mode][0] == pytest.approx(_width(plate), abs=0.05)
        assert Path(rec["paths"][mode]).exists()
    assert (tmp_path / f"{plate.stem}.json").exists()


@pytest.mark.slow
def test_plate_09_four_journals(tmp_path: Path) -> None:
    rec = p09_journals.build(tmp_path, dpi=150)
    for plate in p09_journals.plates():
        j = plate.journal
        for mode in ("explain", "manuscript"):
            assert rec["ship"][j][mode], rec["blocking"][j][mode]
            assert rec["sizes_mm"][j][mode][0] == pytest.approx(_width(plate), abs=0.05)
    assert (tmp_path / "09_journal_transform.png").exists()
    assert (tmp_path / "09_journal_transform_manuscript.png").exists()
