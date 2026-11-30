"""Shared machinery for the showcase plates: the plate record, rendering in both modes,
the audit, the PNG and the per-plate JSON.

A plate module builds its panels from data (synthetic data are generated here with fixed
seeds and named as synthetic in the source line), reads the panels' computed facts, and
formats those numbers into its titles and headline. Nothing in a title is typed by hand.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mintmatter as mm
import numpy as np
from PIL import Image

from mintfig.specs import JOURNALS

GALLERY = Path(__file__).resolve().parents[1]
OUT = GALLERY / "output" / "showcase"
FIXTURES = GALLERY.parent / "tests" / "fixtures"
ORIGINALS = GALLERY.parents[2] / "prototypes" / "mintmatter" / "output"
MODES = ("explain", "manuscript")


@dataclass
class Figure:
    """What a plate module hands the renderer for one mode."""

    takeaway: str
    panels: list[Any]
    layout: Sequence[Sequence[str]] | None = None
    kicker: str | None = None
    subtitle: str | None = None
    source: str | None = None
    style: str | None = None
    values: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Plate:
    """One showcase plate: where it goes, what it replaces, how it is built."""

    number: str  # "01", or "03a" for half of a split plate
    name: str  # file stem after the number
    journal: str | None  # None: a screen figure (no manuscript mode)
    columns: str | None
    make: Callable[[], Figure]
    original: str  # file name in prototypes/mintmatter/output
    claimed_mm: float | None  # the width the original's header printed
    demonstrates: str
    screen_width: str = "slide"

    @property
    def stem(self) -> str:
        return f"{self.number}_{self.name}"

    @property
    def modes(self) -> tuple[str, ...]:
        return MODES if self.journal else ("explain",)

    def expected_width_mm(self) -> float:
        """The width the plate must have: the journal's column preset, or mintfig's screen preset."""
        if not self.journal:
            return float(JOURNALS["screen"].resolve_width_mm(self.screen_width))
        key = mm.get_journal(self.journal).spec.name
        return float(JOURNALS[key].resolve_width_mm(self.columns))


# --------------------------------------------------------------------------- #
# Facts
# --------------------------------------------------------------------------- #


def fact(panel: Any, quantity: str, item: str | None = None, *, provenance: str = "computed") -> Any:
    """The value of one computed fact of a built panel (``item``, exact or contained, picks one)."""
    for f in panel.matter_facts:
        if f.quantity == quantity and f.provenance == provenance and (item is None or f.item == item or item in str(f.item)):
            return f.value
    have = sorted({(f.quantity, f.item) for f in panel.matter_facts}, key=str)
    raise KeyError(f"{panel.kind} has no {provenance} fact {quantity!r} (item {item!r}); it has {have}")


def item_of(panel: Any, quantity: str) -> Any:
    """The ``item`` (where, or of what) of a panel's computed fact."""
    return next(f.item for f in panel.matter_facts if f.quantity == quantity and f.provenance == "computed")


def num(value: float, fmt: str) -> str:
    """A number formatted for a title, with a true minus sign."""
    return format(float(value), fmt).replace("-", "−")


def pv(x: np.ndarray, mu: float, fwhm: float, amp: float, eta: float = 0.35) -> np.ndarray:
    """Pseudo-Voigt peak of height ``amp`` and full width ``fwhm`` (synthetic data)."""
    u = (x - mu) / fwhm
    return amp * ((1.0 - eta) * np.exp(-4.0 * np.log(2.0) * u * u) + eta / (1.0 + 4.0 * u * u))


def gauss(x: np.ndarray, mu: float, sigma: float, amp: float) -> np.ndarray:
    return amp * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


# --------------------------------------------------------------------------- #
# Rendering, audit, files
# --------------------------------------------------------------------------- #


def render(plate: Plate, mode: str, fig: Figure | None = None) -> tuple[Any, Figure]:
    """Build the plate in one mode. Panels are rebuilt for each mode unless ``fig`` is given."""
    f = fig or plate.make()
    kw: dict[str, Any] = {"kicker": f.kicker, "subtitle": f.subtitle, "source": f.source, "layout": f.layout}
    if f.style and (mode == "explain" or not plate.journal):
        kw["style"] = f.style  # a screen style; the manuscript keeps the journal's white page
    if plate.journal:
        obj = mm.render(f.takeaway, *f.panels, journal=plate.journal, columns=plate.columns, mode=mode, **kw)
    else:
        obj = mm.render(f.takeaway, *f.panels, width=plate.screen_width, **kw)
    return obj, f


def audit(obj: Any) -> dict[str, Any]:
    return obj.audit() if isinstance(obj, mm.Manuscript) else mm.check_matter(obj)


def size_mm(obj: Any) -> list[float]:
    fig = obj.fig
    return [round(fig.get_figwidth() * 25.4, 1), round(fig.get_figheight() * 25.4, 1)]


def save_png(obj: Any, path: Path, dpi: int) -> None:
    """Write the figure at its exact size (the explain-mode PNG also carries its spec)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(obj, mm.Manuscript):
        obj.save(path, dpi=dpi)
        return
    exp = obj
    with exp.theme.rc_context(exp.spec):
        exp.fig.savefig(path, dpi=dpi, facecolor=exp.theme.background)


#: The prototype saved every plate at 2560 px and 270.9926 dpi (240 mm). Its plate 09 pasted
#: four such renders with PIL and dropped the resolution, so its pixels are read at that dpi.
PROTOTYPE_DPI = 270.9926


def png_size_mm(path: Path) -> list[float]:
    """Width and height of a PNG in mm, from its pixels and its stored resolution."""
    with Image.open(path) as im:
        dpi = im.info.get("dpi", (None, None))[0]
        if not dpi and Path(path).parent == ORIGINALS:
            dpi = PROTOTYPE_DPI
        if not dpi:
            raise ValueError(f"{path} stores no resolution")
        return [round(im.width / dpi * 25.4, 1), round(im.height / dpi * 25.4, 1)]


def issue_row(i: dict[str, Any]) -> dict[str, Any]:
    return {k: i.get(k) for k in ("rule", "severity", "blocks_ship", "message")}


def build(plate: Plate, out_dir: Path | None = OUT, *, dpi: int = 300) -> dict[str, Any]:
    """Render the plate in each of its modes, audit, and (with ``out_dir``) write the files."""
    rec: dict[str, Any] = {
        "plate": plate.number, "name": plate.name, "journal": plate.journal, "columns": plate.columns,
        "screen_width": None if plate.journal else plate.screen_width,
        "expected_width_mm": plate.expected_width_mm(),
        "original": {"file": plate.original, "claimed_width_mm": plate.claimed_mm},
        "ship": {}, "blocking": {}, "warnings": {}, "sizes_mm": {}, "paths": {},
    }  # fmt: skip
    orig = ORIGINALS / plate.original
    if orig.exists():
        rec["original"]["actual_size_mm"] = png_size_mm(orig)
    for mode in plate.modes:
        obj, f = render(plate, mode)
        rep = audit(obj)
        rec["ship"][mode] = bool(rep["ship"])
        rec["blocking"][mode] = [issue_row(i) for i in rep["issues"] if i.get("blocks_ship")]
        rec["warnings"][mode] = [issue_row(i) for i in rep["issues"] if not i.get("blocks_ship")]
        rec["sizes_mm"][mode] = size_mm(obj)
        if mode == "explain":
            exp = obj
            rec["takeaway"] = exp.takeaway
            rec["facts"] = {k: [x.to_dict() for x in v] for k, v in mm.facts(exp).items()}
            rec["values"] = f.values
        else:
            rec["caption"] = obj.caption
        if out_dir is not None:
            path = Path(out_dir) / (f"{plate.stem}.png" if mode == "explain" else f"{plate.stem}_manuscript.png")
            save_png(obj, path, dpi)
            rec["paths"][mode] = str(path)
        plt.close(obj.fig)
    if out_dir is not None:
        Path(out_dir, f"{plate.stem}.json").write_text(
            json.dumps(rec, indent=1, ensure_ascii=False, default=_jsonable) + "\n", encoding="utf-8"
        )
    plt.close("all")
    return rec


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)
