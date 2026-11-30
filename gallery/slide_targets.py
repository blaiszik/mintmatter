"""Proof sheet for the slide targets: real figures placed on mock slides at their true size.

Each mock slide is drawn to one scale (half its physical size) with its outline, the title
band (20% of the height) holding the takeaway as the slide title, and the side and bottom
margins. The figures are ``mm.render(..., journal="slide_16x9" | "slide_4x3",
mode="manuscript")`` (title-less: the takeaway is the slide title, the caption is the speaker
notes), placed in their regions under the title band. Each is labelled with its size in
millimetres and in 1x pixels, measured from the figure, and whether it ships.

The common layouts lead: a ``two_thirds`` figure beside text, a ``half`` figure beside text,
two ``half`` figures, a ``third`` beside a ``two_thirds``, and a 4:3 ``two_thirds``. ``full``
comes last, as the exception. The same CV panel is drawn at Nature single-column size, at the
same scale, so the slide's heavier type and strokes are visible.

All panels are the kinds' synthetic ``example()`` data.

    .venv/bin/python gallery/slide_targets.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mintmatter as mm
from matplotlib.image import imread
from matplotlib.patches import FancyBboxPatch, Rectangle

from mintfig.specs import JOURNALS

HERE = Path(__file__).resolve().parent
OUT = HERE / "output" / "slide_targets.png"
SCALE = 0.5  # sheet mm per physical mm


def _panel(kind: str) -> Any:
    b = mm.matter_kinds()[f"matter.{kind}"]
    return b(**b.example())


# (title, target, [(region, kind, takeaway) or (region, None, text placeholder)], note)
SLIDES: list[tuple[str, str, list[tuple[str, str | None, str]]]] = [
    ("Two-thirds figure beside text (the default region)", "slide_16x9",
     [("two_thirds", "xrd", "Phase-pure α-CsPbI3 with a trace δ-phase"), ("third", None, "")]),
    ("Half figure beside text", "slide_16x9",
     [("half", None, ""), ("half", "cv", "Co doping lowers the redox overpotential")]),
    ("Two half figures", "slide_16x9",
     [("half", "gcd", "The coated cathode holds its voltage profile"), ("half", "nyquist", "")]),
    ("A third beside two-thirds", "slide_16x9",
     [("third", "crystal", "SrTiO3 is cubic perovskite"), ("two_thirds", "isotherm", "")]),
    ("4:3, two-thirds figure beside text", "slide_4x3",
     [("two_thirds", "spectrum", "The N–H stretch marks the amide"), ("third", None, "")]),
    ("Full width: the exception", "slide_16x9",
     [("full", "operando_contour", "The layers breathe as lithium leaves and returns")]),
]  # fmt: skip


def _render(kind: str, target: str, region: str, title: str) -> Any:
    return mm.render(title, _panel(kind), journal=target, columns=region, mode="manuscript")


def build(out: Path = OUT) -> dict[str, Any]:
    tmp = Path(tempfile.mkdtemp(prefix="slide_targets_"))
    placed: list[dict[str, Any]] = []
    for i, (heading, target, cells) in enumerate(SLIDES):
        regions = mm.slide_regions(target)
        title = next(t for _r, k, t in cells if k is not None and t)
        figs = []
        for j, (region, kind, _t) in enumerate(cells):
            if kind is None:
                figs.append(None)
                continue
            obj = _render(kind, target, region, title)
            png = tmp / f"s{i}_{j}.png"
            obj.save(png, dpi=200)
            figs.append({"obj": obj, "png": png, "ship": bool(obj.audit()["ship"]), "kind": kind,
                         "blocking": [x["rule"] for x in obj.audit()["issues"] if x.get("blocks_ship")]})  # fmt: skip
        placed.append({"heading": heading, "target": target, "regions": regions, "cells": cells, "figs": figs,
                       "title": title})  # fmt: skip
    nature = mm.render("Co doping lowers the redox overpotential", _panel("cv"), journal="nature", columns="single",
                       mode="manuscript")  # fmt: skip
    nature_png = tmp / "nature.png"
    nature.save(nature_png, dpi=400)
    return _compose(placed, nature, nature_png, out)


def _compose(placed: list[dict[str, Any]], nature: Any, nature_png: Path, out: Path) -> dict[str, Any]:
    from matplotlib import font_manager

    have = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = [f for f in JOURNALS["nature"].font_family if f in have] or ["DejaVu Sans"]
    ink, muted, rule, band = "#1a1a1a", "#5f6670", "#b9c0c9", "#eef1f4"
    margin, gap, head = 8.0, 9.0, 13.0
    slide_w = max(p["regions"]["slide"]["width_mm"] for p in placed) * SCALE
    slide_h = 190.5 * SCALE
    label_h = 9.0  # under each slide: the placements' sizes
    cols = 2
    rows = -(-len(placed) // cols)
    nat_w = nature.width_mm * SCALE
    width = margin * 2 + cols * slide_w + (cols - 1) * gap
    row_h = 7.0 + slide_h + label_h
    height = margin + head + rows * (row_h + gap) + nature.height_mm * SCALE + 14.0 + margin
    fig = plt.figure(figsize=(width / 25.4, height / 25.4), facecolor="white")

    def rect(x: float, y: float, w: float, h: float, **kw: Any) -> None:
        fig.add_artist(Rectangle((x / width, 1 - (y + h) / height), w / width, h / height, transform=fig.transFigure, **kw))

    def text(x: float, y: float, s: str, **kw: Any) -> None:
        fig.text(x / width, 1 - y / height, s, va=kw.pop("va", "top"), **kw)

    def image(png: Path, x: float, y: float, w: float, h: float) -> None:
        ax = fig.add_axes([x / width, 1 - (y + h) / height, w / width, h / height], zorder=5)  # above the slide
        ax.imshow(imread(png), interpolation="lanczos")
        ax.set_axis_off()

    text(margin, margin, "Slide targets: real figures at their true size on 16:9 and 4:3 slides",
         fontsize=10, fontweight="bold", color=ink)  # fmt: skip
    text(margin, margin + 5.5, f"Every slide drawn at {SCALE:.0%} of its physical size. Title band 20% (the takeaway is "
         "the title), side margins 4%, gutter 3%, bottom margin 6%. Figures: manuscript mode (the caption is the speaker "
         "notes); sizes measured from each figure, px at 1x.", fontsize=6.5, color=muted)  # fmt: skip
    summary = []
    for n, p in enumerate(placed):
        r, c = divmod(n, cols)
        x0 = margin + c * (slide_w + gap)
        y0 = margin + head + r * (row_h + gap)
        geo = p["regions"]["slide"]
        sw, sh = geo["width_mm"] * SCALE, geo["height_mm"] * SCALE
        text(x0, y0, p["heading"], fontsize=7.5, fontweight="bold", color=ink)
        ys = y0 + 7.0
        rect(x0, ys, sw, sh, facecolor="white", edgecolor="#8a939e", linewidth=0.8)
        rect(x0, ys, sw, geo["title_band_mm"] * SCALE, facecolor=band, edgecolor="none")
        m_side, gut = geo["margin_mm"] * SCALE, geo["gutter_mm"] * SCALE
        # the slide title at its true size, scaled with the slide
        fig.text((x0 + m_side) / width, 1 - (ys + geo["title_band_mm"] * SCALE / 2) / height, mm.chem(p["title"], "unicode"),
                 va="center", fontsize=28 * SCALE, fontweight="bold", color=ink)  # fmt: skip
        for xg in (x0 + m_side, x0 + sw - m_side):
            fig.add_artist(plt.Line2D([xg / width] * 2, [1 - ys / height, 1 - (ys + sh) / height], color=rule, lw=0.4, ls=(0, (2, 2))))
        y_bottom = ys + sh - 0.06 * geo["height_mm"] * SCALE
        fig.add_artist(plt.Line2D([x0 / width, (x0 + sw) / width], [1 - y_bottom / height] * 2, color=rule, lw=0.4, ls=(0, (2, 2))))
        y_content = ys + geo["title_band_mm"] * SCALE
        x = x0 + m_side
        labels = []
        for (region, kind, _t), f in zip(p["cells"], p["figs"], strict=True):
            w = p["regions"]["regions"][region]["width_mm"] * SCALE
            if f is None:  # a text placeholder for the region
                h = (y_bottom - y_content) * 0.62
                fig.add_artist(FancyBboxPatch((x / width, 1 - (y_content + h) / height), w / width, h / height,
                                              boxstyle="round,pad=0,rounding_size=0.004", transform=fig.transFigure,
                                              facecolor="#f6f7f9", edgecolor=rule, linewidth=0.5))  # fmt: skip
                for k in range(4):
                    yy = y_content + 5.0 + k * 6.0
                    fig.add_artist(plt.Line2D([(x + 3) / width, (x + w * (0.85 - 0.12 * (k % 2))) / width], [1 - yy / height] * 2,
                                              color="#c4cad2", lw=4.0, solid_capstyle="round"))  # fmt: skip
                text(x + 3, y_content + h - 2.0, f"text, {region}", fontsize=5.5, color=muted, va="bottom")
            else:
                obj = f["obj"]
                fw, fh = obj.width_mm, obj.height_mm
                image(f["png"], x, y_content, fw * SCALE, fh * SCALE)
                status = "ships" if f["ship"] else "does not ship: " + ", ".join(f["blocking"])
                labels.append(f"{region} ({kind}): {fw:.1f} × {fh:.1f} mm, {obj.size_px[0]} × {obj.size_px[1]} px, {status}")
                summary.append({"slide": p["heading"], "target": p["target"], "region": region, "kind": kind,
                                "size_mm": [round(fw, 1), round(fh, 1)], "size_px": list(obj.size_px), "ship": f["ship"]})  # fmt: skip
            x += w + gut
        for k, s in enumerate(labels):
            text(x0, ys + sh + 1.5 + k * 3.2, s, fontsize=5.6, color=ink)
    # Nature single column, same physical scale.
    yn = margin + head + rows * (row_h + gap)
    text(margin, yn, "The CV panel at Nature single column (89 mm), same scale: compare type and stroke weight with the "
         "half-width slide figure above", fontsize=7.5, fontweight="bold", color=ink)  # fmt: skip
    nh = nature.height_mm * SCALE
    image(nature_png, margin, yn + 6.0, nat_w, nh)
    rect(margin, yn + 6.0, nat_w, nh, facecolor="none", edgecolor=rule, linewidth=0.4)
    text(margin + nat_w + 4.0, yn + 6.0, f"Nature single: {nature.width_mm:.1f} × {nature.height_mm:.1f} mm, body "
         f"{JOURNALS['nature'].body_pt:g} pt, data lines ~0.9 pt.\nSlide: body 18 pt, ticks 16 pt, data lines ~2.5 pt, "
         "axes 1.25 pt.", fontsize=6.0, color=muted, linespacing=1.5)  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, facecolor="white")
    plt.close(fig)
    plt.rcParams.update(plt.rcParamsDefault)
    return {"path": str(out), "size_mm": [round(width, 1), round(height, 1)], "placements": summary}


def main() -> int:
    res = build()
    for p in res["placements"]:
        print(f"{p['target']:10s} {p['region']:10s} {p['kind']:16s} {p['size_mm']} mm {p['size_px']} px  ship={p['ship']}")
    print(res["path"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
