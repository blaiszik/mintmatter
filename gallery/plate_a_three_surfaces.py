"""Plate A, one spec, three surfaces: the same figure as a manuscript, a chat reply and a slide.

The figure has two panels: the LiCoO2 structure drawn from ``tests/fixtures/LiCoO2.cif``
(Akimoto et al., J. Solid State Chem. 141, 298 (1998)) and a SYNTHETIC operando diffraction
map of its (003) reflection through one charge, generated below with a fixed seed from
stated parameters:

* Li(1-x)CoO2 charged from x = 0 to x = 0.5 at constant current over 10 h (41 scans);
* c expands linearly by 2.5% over that range (the trend of Reimers & Dahn,
  J. Electrochem. Soc. 139, 2091 (1992); the magnitude here is a stated parameter);
* (003) at d = c/3 with Cu Kα1 (λ = 1.540562 Å), pseudo-Voigt FWHM 0.12°, η = 0.3,
  1000 counts on a 60-count background, Poisson noise (seed 3);
* cell voltage V = 3.88 + 0.32 (x/0.5)^2.2 V vs. Li/Li+.

The first surface is built once with ``mm.figure`` (Nature, single column, manuscript mode)
and its spec saved. The other two are ``mm.edit`` calls on that saved spec, with no data
passed: a screen chat reply (explain mode, mintfig's ``chat`` width) and a slide figure
(``slide_16x9``, the ``two_thirds`` region, ``obsidian``, manuscript mode: the takeaway is the
slide's title and the caption its speaker notes). Every surface carries the synthetic-data
source line (the manuscript and the slide in their captions). The plate itself is a sheet that
draws the three at their true relative sizes, the slide figure inside a mock slide (title band,
margins, a text placeholder beside it), each labelled with the size its figure actually has,
beside the structured facts the figure carries.

    .venv/bin/python gallery/plate_a_three_surfaces.py
"""

from __future__ import annotations

import json
import math
import sys
import textwrap
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mintmatter as mm
import numpy as np
from matplotlib.image import imread
from matplotlib.patches import Rectangle
from mintmatter import chem

from mintfig.specs import JOURNALS

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
CIF = HERE.parent / "tests" / "fixtures" / "LiCoO2.cif"
PLATE = "plate_a"
JOURNAL = "nature"

# Stated parameters of the synthetic operando series.
LAMBDA = 1.540562  # Å, Cu Kα1
X_END = 0.5  # Li removed at the end of charge
C_STRAIN = 0.025  # fractional c expansion at X_END
HOURS, SCANS = 10.0, 41
FWHM, ETA, PEAK, BACKGROUND, SEED = 0.12, 0.3, 1000.0, 60.0, 3


def _pv(x: np.ndarray, fwhm: float, eta: float) -> np.ndarray:
    u = x / fwhm
    return (1.0 - eta) * np.exp(-4.0 * math.log(2.0) * u * u) + eta / (1.0 + 4.0 * u * u)


def operando_series() -> dict[str, Any]:
    """The synthetic (003) map, generated from the CIF's c and the parameters above."""
    c0 = float(np.linalg.norm(np.asarray(mm.read(CIF).cell)[2]))
    t = np.linspace(0.0, HOURS, SCANS)
    x = X_END * t / HOURS
    c = c0 * (1.0 + C_STRAIN * x / X_END)
    pos = np.degrees(2.0 * np.arcsin(LAMBDA / (2.0 * c / 3.0)))
    tt = np.round(np.arange(18.1, 19.3001, 0.01), 4)
    rng = np.random.default_rng(SEED)
    z = np.array([rng.poisson(BACKGROUND + PEAK * _pv(tt - p, FWHM, ETA)) for p in pos], dtype=float)
    volt = 3.88 + 0.32 * (x / X_END) ** 2.2
    return {"two_theta": tt, "scan_time": t, "intensity_2d": z, "voltage": np.round(volt, 4),
            "generated_shift": float(pos[-1] - pos[0]), "c0": c0}  # fmt: skip


def panel_specs(series: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The two panel specs, titles built from the panels' own computed facts."""
    op = {
        "kind": "matter.operando_contour",
        "two_theta": series["two_theta"], "scan_time": series["scan_time"],
        "intensity_2d": series["intensity_2d"], "voltage": series["voltage"],
        "radiation": f"Cu Kα1 (λ = {LAMBDA:.4f} Å)", "track": (18.15, 19.25),
        "voltage_label": "E (V vs. Li/Li⁺)",
    }  # fmt: skip
    kw = {k: v for k, v in op.items() if k != "kind"}
    of = {f.quantity: f for f in mm.operando_contour(**kw).matter_facts}
    cr = {f.quantity: f for f in mm.crystal(CIF).matter_facts}
    shift = float(of["peak_shift"].value)
    op["title"] = f"Operando XRD: (003) shifts {shift:+.2f}° on charge".replace("-", "−")
    op["height_mm"] = 46.0
    crystal = {"kind": "matter.crystal", "file": str(CIF), "height_mm": 44.0,
               "title": f"LiCoO2 ({cr['space_group'].value}), c = {cr['cell_c'].value:.2f} Å"}  # fmt: skip
    return [crystal, op], {"peak_shift": shift, "cell_c": float(cr["cell_c"].value)}


SOURCE = (f"Structure: LiCoO2.cif (Akimoto et al. 1998). Operando data: synthetic, generated from stated parameters "
          f"(c expands {C_STRAIN:.1%} by Li{1 - X_END:g}CoO2; Cu Kα1; Poisson noise, seed {SEED}).")


def takeaway(v: dict[str, Any]) -> str:
    return f"Charging LiCoO2 expands its layers: the (003) reflection moves {v['peak_shift']:+.2f}° in 2θ".replace("-", "−")


def _facts_text(result: dict[str, Any]) -> list[tuple[str, list[tuple[str, str]]]]:
    """A compact rendering of the structured facts: per panel, (quantity, value · provenance)."""
    keep = ("formula", "space_group", "cell_a", "cell_c", "cell_volume", "coordination_number", "mean_bond_length",
            "peak_shift", "peak_range", "voltage_range")  # fmt: skip
    out = []
    for key, facts in result["facts"].items():
        kind = next(p["kind"] for p in result["panels"] if p["key"] == key)
        rows = []
        for f in sorted((f for f in facts if f.get("quantity") in keep), key=lambda f: keep.index(f["quantity"])):
            val = f["value"]
            val = f"{val:g}" if isinstance(val, (int, float)) else str(val)
            val = val.replace("-", "−") if f["quantity"] != "space_group" else val
            unit = f.get("unit") or ""
            val += unit if unit == "°" else (f" {unit}" if unit else "")
            item = f" ({f['item']})" if f.get("item") else ""
            rows.append((f"{f['quantity']}{item}", f"{chem(val, 'unicode')}   {f['provenance']}"))
        out.append((f"{key}  {kind}", rows))
    return out


def compose_sheet(surfaces: list[tuple[str, str, dict[str, Any], Path]], facts: list[tuple[str, list[tuple[str, str]]]],
                  spec_bytes: int, path: Path) -> dict[str, Any]:
    """Draw the three surfaces at one scale (true relative sizes) with their real sizes labelled."""
    scale = 0.5  # every surface drawn at half its physical size
    gap, margin, head_h, label_h = 7.0, 6.0, 12.0, 12.0
    row_step = 3.1
    facts_h = 9.0 + row_step * max(len(r) for _, r in facts)
    sizes = [_measured_mm(r.figure) for _, _, r, _ in surfaces]  # measured from each figure object
    # The slide figure is drawn inside its mock slide: the slide's outline sets its footprint.
    geo = mm.slide_regions(SLIDE_TARGET)
    boxes = [(geo["slide"]["width_mm"], geo["slide"]["height_mm"]) if name == "Slide" else tuple(wh)
             for (name, *_), wh in zip(surfaces, sizes, strict=True)]  # fmt: skip
    row_h = max(h for _, h in boxes) * scale
    width = 2 * margin + sum(w * scale for w, _ in boxes) + gap * (len(boxes) - 1)
    height = margin + head_h + label_h + row_h + 7.0 + facts_h + margin
    from matplotlib import font_manager

    have = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = [f for f in JOURNALS[JOURNAL].font_family if f in have] or ["DejaVu Sans"]
    fig = plt.figure(figsize=(width / 25.4, height / 25.4), facecolor="white")
    ink, muted, rule = "#1a1a1a", "#5f6670", "#c9ced6"

    def text(x_mm: float, y_mm: float, s: str, **kw: Any) -> None:
        fig.text(x_mm / width, 1 - y_mm / height, s, va="top", **kw)

    text(margin, margin, "One spec, three surfaces: the manuscript figure retargeted by mm.edit, no data resent",
         fontsize=9.5, fontweight="bold", color=ink)  # fmt: skip
    text(margin, margin + 5.2, f"Each surface drawn at {scale:.0%} of its print size, so the sizes compare truly; "
         "each label is the size measured from its figure object", fontsize=6.8, color=muted)  # fmt: skip
    x = margin
    top_row = margin + head_h + label_h
    for (name, sub, res, png), (w, h), (bw, bh) in zip(surfaces, sizes, boxes, strict=True):
        y_top = top_row + (row_h - bh * scale)  # bottom-aligned row
        fx, fy = x, y_top
        if name == "Slide":
            fx, fy = _mock_slide(fig, x, y_top, scale, width, height, res)
        ax = fig.add_axes([fx / width, 1 - (fy + h * scale) / height, w * scale / width, h * scale / height], zorder=5)
        ax.imshow(imread(png), interpolation="lanczos")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(rule)
            sp.set_linewidth(0.5)
            sp.set_visible(name != "Slide")
        text(x, y_top - 9.6, name, fontsize=7.5, fontweight="bold", color=ink)
        text(x, y_top - 6.2, sub, fontsize=6.5, color=muted)
        ok = "ships" if res["ship"] else "does not ship"
        px = f", {res['size_px'][0]} × {res['size_px'][1]} px at 1x" if res.get("size_px") else ""
        text(x, y_top - 3.2, f"{w:.1f} × {h:.1f} mm{px}, {ok}", fontsize=6.5, color=ink)
        x += bw * scale + gap
    y_rule = top_row + row_h + 4.0
    fig.add_artist(plt.Line2D([margin / width, 1 - margin / width], [1 - y_rule / height] * 2, color=rule, lw=0.5))
    text(margin, y_rule + 2.0, f"Structured facts the figure carries, the same on every surface (spec: {spec_bytes / 1024:.0f} kB of JSON)",
         fontsize=7.0, fontweight="bold", color=ink)  # fmt: skip
    col_w = (width - 2 * margin) / max(len(facts), 1)
    for i, (head, rows) in enumerate(facts):
        fx = margin + i * col_w
        text(fx, y_rule + 6.2, head, fontsize=6.5, color=muted, style="italic")
        for j, (q, v) in enumerate(rows):
            yy = y_rule + 9.6 + j * row_step
            text(fx, yy, q, fontsize=6.3, color=muted)
            text(fx + 30.0, yy, v, fontsize=6.3, color=ink)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    plt.rcParams.update(plt.rcParamsDefault)
    return {"scale": scale, "size_mm": [round(width, 1), round(height, 1)]}


SLIDE_TARGET, SLIDE_REGION = "slide_16x9", "two_thirds"


def _mock_slide(fig: Any, x: float, y: float, scale: float, width: float, height: float,
                res: dict[str, Any]) -> tuple[float, float]:
    """Draw a dark 16:9 slide (title band with the takeaway, margins, a text placeholder in the
    third beside the figure) at ``scale``; return where the figure's top-left goes (sheet mm)."""
    geo = mm.slide_regions(SLIDE_TARGET)
    sw, sh = geo["slide"]["width_mm"] * scale, geo["slide"]["height_mm"] * scale
    band = geo["slide"]["title_band_mm"] * scale
    side, gut = geo["slide"]["margin_mm"] * scale, geo["slide"]["gutter_mm"] * scale
    bg = res.figure.explanation.theme.background
    ink = res.figure.explanation.theme.ink

    def box(x0: float, y0: float, w: float, h: float, **kw: Any) -> None:
        fig.add_artist(Rectangle((x0 / width, 1 - (y0 + h) / height), w / width, h / height, transform=fig.transFigure, **kw))

    box(x, y, sw, sh, facecolor=bg, edgecolor="#8a939e", linewidth=0.6)
    title = "\n".join(textwrap.wrap(chem(res.figure.title, "unicode"), 52))  # a slide title wraps at ~52 characters
    fig.text((x + side) / width, 1 - (y + band / 2) / height, title, va="center", linespacing=1.1,
             fontsize=28 * scale, fontweight="bold", color=ink)  # fmt: skip
    fig.add_artist(plt.Line2D([(x + side) / width, (x + sw - side) / width], [1 - (y + band) / height] * 2,
                              color="#3a4a46", lw=0.5))  # fmt: skip
    w_fig = geo["regions"][SLIDE_REGION]["width_mm"] * scale
    tx, tw = x + side + w_fig + gut, geo["regions"]["third"]["width_mm"] * scale
    for k in range(4):
        yy = y + band + 6.0 + k * 6.0
        fig.add_artist(plt.Line2D([tx / width, (tx + tw * (0.9 - 0.15 * (k % 2))) / width], [1 - yy / height] * 2,
                                  color="#4a5a56", lw=4.0, solid_capstyle="round"))  # fmt: skip
    fig.text(tx / width, 1 - (y + band + 31.0) / height, "text, third", fontsize=5.5, color="#8a9a96", va="top")
    return x + side, y + band + 2.0


# Stacked at 89 mm: side by side the operando map is ~13 mm wide and carries a single 2θ tick.
MANUSCRIPT_LAYOUT = [["a"], ["b"]]


def _measured_mm(obj: Any) -> list[float]:
    """Width and height of the rendered figure object itself (inches × 25.4), not a preset."""
    w, h = obj.fig.get_size_inches()
    return [round(float(w) * 25.4, 1), round(float(h) * 25.4, 1)]


def build(out_dir: str | Path | None = None) -> dict[str, Any]:
    """Build the three surfaces (and, with ``out_dir``, every file of the plate)."""
    import tempfile

    series = operando_series()
    specs, values = panel_specs(series)
    head = takeaway(values)
    keep = out_dir is not None
    d = Path(out_dir) if keep else Path(tempfile.mkdtemp(prefix="plate_a_"))
    d.mkdir(parents=True, exist_ok=True)
    # The manuscript is built once; the chat reply and the slide are edits of its saved spec.
    first = mm.figure(specs, takeaway=head, journal=JOURNAL, columns="single", mode="manuscript", source=SOURCE,
                      layout=MANUSCRIPT_LAYOUT, out=d / f"{PLATE}_manuscript.png",
                      bundle=d / f"{PLATE}_bundle" if keep else None)  # fmt: skip
    spec_path = d / f"{PLATE}_spec.json"
    spec_path.write_text(json.dumps(first["spec"], ensure_ascii=False) + "\n", encoding="utf-8")
    # No arrays are passed again: only the saved spec and the new surface.
    chat = mm.edit(spec_path, journal="", width="chat", mode="explain", layout=[["a", "b"]],
                   out=d / f"{PLATE}_explain.png")  # fmt: skip
    slide = mm.edit(spec_path, journal=SLIDE_TARGET, columns=SLIDE_REGION, style="obsidian", mode="manuscript",
                    layout=[["a", "b"]], out=d / f"{PLATE}_slide.png")  # fmt: skip
    results = {"manuscript": first, "chat": chat, "slide": slide}
    audits = {"manuscript": first.figure.audit(), "chat": mm.check_matter(chat.figure),
              "slide": slide.figure.audit()}  # fmt: skip
    out: dict[str, Any] = {
        "plate": "A",
        "journal": JOURNAL,
        "ship": {name: bool(r["ship"]) and bool(audits[name]["ship"]) for name, r in results.items()},
        "blocking": {name: [i["rule"] for i in a["issues"] if i.get("blocks_ship")] for name, a in audits.items()},
        "sizes_mm": {name: _measured_mm(r.figure) for name, r in results.items()},
        "expected_width_mm": {"manuscript": JOURNALS[JOURNAL].resolve_width_mm("single"),
                              "slide": mm.slide_regions(SLIDE_TARGET)["regions"][SLIDE_REGION]["width_mm"]},
        "slide_px": list(slide["size_px"]),
        "takeaway": first["takeaway"],
        "facts": first["facts"],
        "values": {**values, "generated_shift": series["generated_shift"], "c0": series["c0"]},
        "spec_bytes": spec_path.stat().st_size,
    }
    if keep:
        sheet = compose_sheet(
            [("Manuscript", "Nature single column, tags only", first, d / f"{PLATE}_manuscript.png"),
             ("Chat reply", "explain mode, screen chat width", chat, d / f"{PLATE}_explain.png"),
             ("Slide", "16:9 slide, two_thirds region, obsidian; takeaway as the slide title", slide,
              d / f"{PLATE}_slide.png")],
            _facts_text(first), out["spec_bytes"], d / f"{PLATE}_sheet.png",
        )  # fmt: skip
        out["sheet"] = sheet
        out["paths"] = {"sheet": str(d / f"{PLATE}_sheet.png"), "manuscript": first["paths"]["figure"],
                        "explain": chat["paths"]["figure"], "slide": slide["paths"]["figure"],
                        "bundle": first["paths"].get("bundle"), "spec": str(spec_path)}  # fmt: skip
        (d / f"{PLATE}.json").write_text(json.dumps(
            {k: out[k] for k in ("plate", "journal", "ship", "takeaway", "facts", "sizes_mm")},
            indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")  # fmt: skip
    plt.close("all")
    return out


def main() -> int:
    res = build(OUT)
    v = res["values"]
    print(f"ship: {res['ship']}  blocking: {res['blocking']}")
    print(f"sizes (mm): {res['sizes_mm']}  expected widths: {res['expected_width_mm']}")
    print(f"takeaway: {res['takeaway']}")
    print(f"(003) shift: generated {v['generated_shift']:+.3f}° -> recovered {v['peak_shift']:+.3f}° (half-maximum centroid)")
    print(f"c: CIF {v['c0']:.4f} Å -> crystal panel fact {v['cell_c']:.4f} Å")
    print(f"spec on disk: {res['spec_bytes'] / 1024:.1f} kB; sheet {res['sheet']['size_mm']} mm at scale {res['sheet']['scale']}")
    for p in res["paths"].values():
        print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
