"""Plate 09: one pair of panels, four journals, each at its real width.

The prototype rendered the same two panels for four journals, pasted the four PNGs into
one image with PIL and printed widths it never had ("183 MM", "177.8 MM", "184 MM",
"178 MM"; every render was 240 mm wide). Here the XPS panel of plate 04 and the diffraction
panel of plate 01 are built for Nature, ACS, Science and APS through ``mm.render(...,
journal=, columns=)``, in explain and manuscript mode, each audited. The sheet draws the
four at one scale, so their true relative sizes show, and labels each with the width and
height measured from its PNG, the journal's tag style and body type size.

APS sets 9 pt type (a 2 mm lettering height), so its figure is taller at nearly the same
width; Science's widest column (184 mm) is its three-column width.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import mintmatter as mm

from .common import (
    ORIGINALS,
    Figure,
    Plate,
    audit,
    fact,
    issue_row,
    png_size_mm,
    render,
    save_png,
    size_mm,
)
from .p01_perovskite import pattern
from .p04_xps_mlip import TI3, xps
from .sheets import Item, draw_sheet

NAME = "journal_transform"
ORIGINAL = "09_journal_transform_comparison.png"
CLAIMED = {"nature": 183.0, "acs": 177.8, "science": 184.0, "aps": 178.0}
TARGETS = [("nature", "double"), ("acs", "double"), ("science", "full"), ("aps", "double")]
LABELS = {"nature": "Nature", "acs": "ACS (JACS)", "science": "Science", "aps": "APS (PRB)"}


def make() -> Figure:
    pa, pb = xps(), pattern()
    share, rwp = fact(pa, "area_fraction", f"{TI3} 2p"), fact(pb, "r_wp")
    return Figure(
        takeaway=f"The surface holds {share:.0f}% Ti³⁺, and the cubic pattern fits with Rwp = {rwp:.1f}%",
        panels=[pa, pb],
        kicker="One pair of panels, four journals",
        subtitle="Ti 2p spectrum and powder pattern, built at each journal's own column width and type size",
        source="Synthetic data (seeded): the XPS of plate 04 and the diffraction pattern of plate 01.",
        values={"ti3_share": share, "r_wp": rwp},
    )  # fmt: skip


def plates() -> list[Plate]:
    return [Plate("09", f"{NAME}_{j}", j, cols, make, ORIGINAL, CLAIMED[j], "") for j, cols in TARGETS]


def build(out_dir: Path | None, *, dpi: int = 300) -> dict[str, Any]:
    rec: dict[str, Any] = {"plate": "09", "name": NAME, "ship": {}, "blocking": {}, "sizes_mm": {}, "expected_width_mm": {},
                           "original": {"file": ORIGINAL, "claimed_width_mm": CLAIMED}, "paths": {}}  # fmt: skip
    if (ORIGINALS / ORIGINAL).exists():
        rec["original"]["actual_size_mm"] = png_size_mm(ORIGINALS / ORIGINAL)
    for plate in plates():
        j = plate.journal
        rec["expected_width_mm"][j] = plate.expected_width_mm()
        for key in ("ship", "blocking", "sizes_mm", "paths"):
            rec[key][j] = {}
        for mode in plate.modes:
            obj, f = render(plate, mode)
            rep = audit(obj)
            rec["ship"][j][mode] = bool(rep["ship"])
            rec["blocking"][j][mode] = [issue_row(i) for i in rep["issues"] if i.get("blocks_ship")]
            rec["sizes_mm"][j][mode] = size_mm(obj)
            if mode == "explain" and "takeaway" not in rec:
                rec["takeaway"] = obj.takeaway
                rec["facts"] = {k: [x.to_dict() for x in v] for k, v in mm.facts(obj).items()}
                rec["values"] = f.values
            if out_dir is not None:
                path = Path(out_dir) / (f"{plate.stem}.png" if mode == "explain" else f"{plate.stem}_manuscript.png")
                save_png(obj, path, dpi)
                rec["paths"][j][mode] = str(path)
            plt.close(obj.fig)
    if out_dir is not None:
        for mode, suffix in (("explain", ""), ("manuscript", "_manuscript")):
            items = []
            for j, cols in TARGETS:
                path = Path(rec["paths"][j][mode])
                w, h = rec["sizes_mm"][j][mode]
                spec = mm.get_journal(j).spec
                tags = "(a), (b)" if getattr(spec, "panel_label_style", "plain") == "paren" else (
                    "A, B" if spec.panel_label_case == "upper" else "a, b")
                items.append(Item(path, f"{LABELS[j]}, {cols} column",
                                  f"{w:.1f} × {h:.1f} mm as built (journal width {rec['expected_width_mm'][j]:g} mm); tags {tags}; body {spec.body_pt:g} pt; "
                                  f"{'ships' if rec['ship'][j][mode] else 'DOES NOT SHIP'}"))  # fmt: skip
            sheet = Path(out_dir) / f"09_{NAME}{suffix}.png"
            draw_sheet(
                [[it] for it in items], sheet, scale=0.5,
                title=f"One pair of panels, four journals ({mode} mode), drawn at 50% of print size",
                note="Each figure is built at its journal's column width; sizes are read from the built figures.",
            )  # fmt: skip
            rec["paths"][f"sheet_{mode}"] = str(sheet)
        Path(out_dir, f"09_{NAME}.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False, default=str) + "\n",
                                                   encoding="utf-8")  # fmt: skip
    plt.close("all")
    return rec


def summary_line(rec: dict[str, Any]) -> str:
    parts = []
    for j, modes in rec["sizes_mm"].items():
        ship = "/".join("ship" if rec["ship"][j][m] else "NO" for m in modes)
        parts.append(f"{j} {modes['explain'][0]:.1f} mm ({ship})")
    return f"  09 {NAME:<28} " + "; ".join(parts)
