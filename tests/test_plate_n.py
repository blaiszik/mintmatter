"""Gallery plate N, astrophysics: builds from the vendored snapshots, ships all three outputs."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

GALLERY = Path(__file__).resolve().parents[1] / "gallery"
SCRIPT = GALLERY / "plate_n_astrophysics.py"
DATA = GALLERY / "data" / "astro"


def _load():
    spec = importlib.util.spec_from_file_location("plate_n_astrophysics", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_plate_n_snapshots_match_manifest() -> None:
    manifest = json.loads((DATA / "MANIFEST.json").read_text(encoding="utf-8"))
    for name, entry in manifest["files"].items():
        payload = (DATA / name).read_bytes()
        assert hashlib.sha256(payload).hexdigest() == entry["snapshot_sha256"], name
        assert len(payload) < 300 * 1024, name
        assert entry["license"] and entry["credit"] and entry["transform"], name


@pytest.mark.slow
def test_plate_n_ships(tmp_path: Path) -> None:
    res = _load().build(tmp_path)
    assert res["ship"] == {"apj_explain": True, "apj_manuscript": True, "skymap_dark": True}, res["issues"]
    for issues in res["issues"].values():
        assert not [i for i in issues if i.get("blocks_ship")]
    for key in ("apj_explain", "apj_manuscript", "skymap_dark", "caption"):
        assert Path(res["paths"][key]).stat().st_size > 0
    # The slide makes one claim, computed from the plotted data; the plate claims no number.
    assert "Galactic plane" in res["headlines"]["skymap_dark"]
    assert not any(ch.isdigit() for ch in res["headlines"]["apj"])
    caption = Path(res["paths"]["caption"]).read_text(encoding="utf-8")
    assert "ESA/Gaia/DPAC" in caption and "TESS" in caption and "MJy" not in caption
