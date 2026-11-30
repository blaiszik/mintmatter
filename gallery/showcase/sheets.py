"""Contact sheets that draw figures at true relative size: plate 09's four-journal sheet and
the before/after sheet pairing each prototype plate with its rebuild.

Every image is drawn at ``scale`` times its physical size, read from the PNG's pixels and
stored resolution, so a 240 mm original sits visibly wider than a 183 mm rebuild. Images
are downsampled with Pillow before drawing (the sheet never holds full-size copies).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from PIL import Image

from .common import ORIGINALS, png_size_mm

INK, MUTED, RULE, BAD = "#1a1a1a", "#5f6670", "#c9ced6", "#b42318"
SHEET_DPI = 200
LABEL_MM = 8.5  # two label lines above each image
GAP_MM = 6.0


@dataclass
class Item:
    path: Path
    title: str
    subtitle: str
    alert: bool = False  # draw the subtitle in red (a false claim)


def _size(item: Item) -> tuple[float, float]:
    return tuple(png_size_mm(item.path))  # type: ignore[return-value]


def _cell_size(cell: Item | Sequence[Item], scale: float) -> tuple[float, float]:
    items = [cell] if isinstance(cell, Item) else list(cell)
    sizes = [_size(i) for i in items]
    w = max(s[0] for s in sizes) * scale
    h = sum(s[1] * scale + LABEL_MM for s in sizes) + GAP_MM * 0.5 * (len(items) - 1)
    return w, h


def _thumb(path: Path, w_mm: float, h_mm: float) -> np.ndarray:
    px = (max(1, round(w_mm / 25.4 * SHEET_DPI * 1.5)), max(1, round(h_mm / 25.4 * SHEET_DPI * 1.5)))
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").resize(px, Image.LANCZOS))


def draw_sheet(rows: Sequence[Sequence[Item | Sequence[Item]]], path: Path, *, scale: float, title: str,
               note: str = "", columns: int = 1) -> dict:  # fmt: skip
    """Rows of cells (an Item, or a list of Items stacked), flowed into ``columns`` columns."""
    margin, head = 8.0, 14.0 if note else 10.0
    row_sizes = [[_cell_size(c, scale) for c in row] for row in rows]
    row_w = [sum(w for w, _ in r) + GAP_MM * (len(r) - 1) for r in row_sizes]
    row_h = [max(h for _, h in r) for r in row_sizes]
    per = -(-len(rows) // columns)
    blocks = [list(range(i * per, min(len(rows), (i + 1) * per))) for i in range(columns)]
    col_w = [max((row_w[i] for i in b), default=0.0) for b in blocks]
    col_h = [sum(row_h[i] for i in b) + GAP_MM * 1.5 * max(len(b) - 1, 0) for b in blocks]
    width = 2 * margin + sum(col_w) + 2 * GAP_MM * (columns - 1)
    # Room for the heading lines (about 1.9 mm per character at 10 pt bold, 1.35 mm at 7.5 pt).
    width = max(width, 2 * margin + 1.9 * len(title), 2 * margin + 1.35 * len(note))
    height = margin + head + max(col_h) + margin
    have = {f.name for f in font_manager.fontManager.ttflist}
    family = [f for f in ("Helvetica", "Arial", "DejaVu Sans") if f in have] or ["DejaVu Sans"]
    with plt.rc_context({"font.family": family}):
        fig = plt.figure(figsize=(width / 25.4, height / 25.4), facecolor="white")

        def text(x: float, y: float, s: str, **kw: object) -> None:
            fig.text(x / width, 1 - y / height, s, va="top", **kw)

        text(margin, margin, title, fontsize=10, fontweight="bold", color=INK)
        if note:
            text(margin, margin + 5.5, note, fontsize=7.5, color=MUTED)
        x0 = margin
        for b, cw in zip(blocks, col_w):
            y = margin + head
            for i in b:
                x = x0
                for cell, (w_c, _) in zip(rows[i], row_sizes[i]):
                    yy = y
                    for it in [cell] if isinstance(cell, Item) else cell:
                        w, h = _size(it)
                        text(x, yy, it.title, fontsize=7, fontweight="bold", color=INK)
                        text(x, yy + 3.6, it.subtitle, fontsize=6.3, color=BAD if it.alert else MUTED)
                        top = yy + LABEL_MM
                        ax = fig.add_axes([x / width, 1 - (top + h * scale) / height, w * scale / width, h * scale / height])
                        ax.imshow(_thumb(it.path, w * scale, h * scale), interpolation="lanczos")
                        ax.set_xticks([])
                        ax.set_yticks([])
                        for sp in ax.spines.values():
                            sp.set_edgecolor(RULE)
                            sp.set_linewidth(0.5)
                        yy = top + h * scale + GAP_MM * 0.5
                    x += w_c + GAP_MM
                y += row_h[i] + GAP_MM * 1.5
            x0 += cw + 2 * GAP_MM
        fig.savefig(path, dpi=SHEET_DPI, facecolor="white")
        plt.close(fig)
    return {"size_mm": [round(width, 1), round(height, 1)], "scale": scale}


def before_after(out_dir: Path) -> Path:
    """Each prototype plate beside its rebuild(s), all at 35% of physical size."""
    recs = sorted(Path(out_dir).glob("[0-9][0-9]*_*.json"))
    rebuilt: dict[str, list[dict]] = {}
    for p in recs:
        rec = json.loads(p.read_text("utf-8"))
        rebuilt.setdefault(rec["original"]["file"], []).append(rec)
    rows = []
    for orig in sorted(rebuilt):
        recs_o = rebuilt[orig]
        o_path = ORIGINALS / orig
        w, _ = png_size_mm(o_path)
        claimed = recs_o[0]["original"]["claimed_width_mm"]
        if isinstance(claimed, dict):
            said = "headers said " + ", ".join(f"{v:g}" for v in claimed.values()) + " mm"
        elif claimed:
            said = f"header said {claimed:g} mm"
        else:
            said = "screen slide, no width claimed"
        before = Item(o_path, f"Before: {orig[:2]} (prototype)", f"{said}; the file is {w:.1f} mm wide",
                      alert=bool(claimed))  # fmt: skip
        after: list[Item] = []
        for rec in recs_o:
            paths = rec["paths"]
            if "sheet_explain" in paths:  # plate 09: the four journal figures
                for j, modes in paths.items():
                    if isinstance(modes, dict):
                        pw, ph = rec["sizes_mm"][j]["explain"]
                        ok = "ships" if all(rec["ship"][j].values()) else "DOES NOT SHIP"
                        after.append(Item(Path(modes["explain"]), f"After: 09, {j}",
                                          f"is {pw:.1f} × {ph:.1f} mm (journal width {rec['expected_width_mm'][j]:g}); {ok}"))  # fmt: skip
                continue
            pw, ph = rec["sizes_mm"]["explain"]
            want = rec["expected_width_mm"]
            ok = "ships" if all(rec["ship"].values()) else "DOES NOT SHIP"
            spec = (f"{rec['journal']} {rec['columns']}" if rec["journal"] else f"screen '{rec['screen_width']}'") + f", width {want:g} mm"
            after.append(Item(Path(paths["explain"]), f"After: {rec['plate']} {rec['name']}",
                              f"is {pw:.1f} × {ph:.1f} mm ({spec}); {ok}"))  # fmt: skip
        rows.append([before, after])
    path = Path(out_dir) / "before_after.png"
    draw_sheet(rows, path, scale=0.35, columns=2,
               title="The 17 prototype plates (left) and their rebuilds (right), all drawn at 35% of physical size",
               note="Originals: size from each PNG's pixels and stored resolution. Rebuilds: size of the figure as built. "
                    "Red: the width the original printed in its header, which it did not have.")  # fmt: skip
    return path
