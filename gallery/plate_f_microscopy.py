"""Plate F, microscopy with integrity: calibration from the file, d-spacing checked against the CIF.

One synthetic sample of SrTiO3 nanocubes on a carbon film, the lattice taken from the
``SrTiO3.cif`` fixture (Pm-3m, a = 3.9051 Å), so every spacing in the image is a physical
d-spacing of that structure. All images are SYNTHETIC, generated below from stated
parameters with a fixed seed:

* an HAADF-STEM image down [001]: atomic columns at the CIF's projected positions, column
  intensity proportional to the summed Z^1.7 of the column, a 0.045 nm Gaussian probe, a
  rough amorphous-carbon film outside the particle and Poisson shot noise. It is written to
  a 16-bit TIFF with an ImageJ calibration (0.02 nm per pixel) and read back through
  ``mm.read`` / ``mm.micrograph(path)``, so the scale bar comes from the file, never a typed
  number;
* STEM-EDS count maps (Sr, Ti, O) of 24 fields at 0.25 nm per pixel: cubes with log-normal
  edge lengths (median 14 nm, σ_ln 0.22) and a 0.8 nm Ti-rich (Sr-free) surface layer,
  blurred by a 0.5 nm beam-broadening Gaussian, Poisson counts;
* a line profile across one particle edge, extracted from the first field's maps;
* the particle-size distribution, measured from all 24 fields by thresholding and
  connected-component labelling (particles cut by a field edge excluded).

    .venv/bin/python gallery/plate_f_microscopy.py

Writes, under ``gallery/output/``: ``plate_f_microscopy.png`` (explain mode, Science
double column), ``plate_f_microscopy_manuscript.png``, the submission bundle
``plate_f_bundle/`` and ``plate_f.json`` (ship, takeaway, facts, sizes in mm).
"""

from __future__ import annotations

import json
import math
import sys
from collections import deque
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mintmatter as mm
import numpy as np

import mintfig as mint
from mintfig.specs import JOURNALS

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
CIF = HERE.parent / "tests" / "fixtures" / "SrTiO3.cif"
JOURNAL, COLUMNS = "science", "double"
SEED = 20261129

# --- generating parameters (the facts the panels recover are compared with these) -------
HAADF_NM_PER_PX = 0.02  # written into the TIFF as ImageJ calibration
HAADF_PX = 400
HAADF_ROT_DEG = 9.0  # in-plane rotation of the [001] lattice
PROBE_SIGMA_NM = 0.045
DOSE = 140.0  # electrons per pixel at the brightest column (sets the shot noise)
EDS_NM_PER_PX = 0.25
EDS_PX = 320
EDS_FIELDS = 24
EDGE_MEDIAN_NM, EDGE_SIGMA_LN = 14.0, 0.22
SHELL_NM = 0.8  # Ti-rich surface layer: no Sr
BEAM_SIGMA_NM = 0.5  # EDS beam broadening
Z = {"Sr": 38, "Ti": 22, "O": 8}


# --------------------------------------------------------------------------- #
# Crystallography from the CIF
# --------------------------------------------------------------------------- #


def d_spacing(cell: np.ndarray, hkl: tuple[int, int, int]) -> float:
    """d_hkl in Å from the 3×3 cell (rows are a, b, c): 1/|h a* + k b* + l c*|."""
    try:  # the crystallography lane's helper, when it exists
        from mintmatter.crystallography import d_spacing as _d

        return float(_d(cell, hkl))
    except ImportError:
        recip = np.linalg.inv(np.asarray(cell, float)).T
        return float(1.0 / np.linalg.norm(np.asarray(hkl, float) @ recip))


def projected_columns(st: mm.Structure) -> list[tuple[float, float, float]]:
    """Atomic columns of one cell projected down [001]: (x frac, y frac, Σ Z^1.7)."""
    cols: dict[tuple[float, float], float] = {}
    for sym, f in zip(st.symbols, np.asarray(st.frac) % 1.0, strict=True):
        key = (round(float(f[0]) % 1.0, 4), round(float(f[1]) % 1.0, 4))
        cols[key] = cols.get(key, 0.0) + Z[sym] ** 1.7
    return [(x, y, w) for (x, y), w in cols.items()]


# --------------------------------------------------------------------------- #
# Synthetic data
# --------------------------------------------------------------------------- #


def _blur(img: np.ndarray, sigma_px: float) -> np.ndarray:
    ky = np.fft.fftfreq(img.shape[0])[:, None]
    kx = np.fft.fftfreq(img.shape[1])[None, :]
    return np.real(np.fft.ifft2(np.fft.fft2(img) * np.exp(-2 * (np.pi * sigma_px) ** 2 * (kx**2 + ky**2))))


def synthetic_haadf(st: mm.Structure, rng: np.random.Generator) -> np.ndarray:
    """HAADF-STEM counts down [001] of a cube corner on amorphous carbon (uint16)."""
    n, px = HAADF_PX, HAADF_NM_PER_PX
    a_nm = float(np.linalg.norm(st.cell[0])) / 10.0
    th = math.radians(HAADF_ROT_DEG)
    rot = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    # The cube occupies u, v >= 0 in its own frame; its corner sits left of the field centre.
    corner = np.array([2.2, 2.0])  # nm, in the image frame
    cols = projected_columns(st)
    top = max(w for *_x, w in cols)
    img = np.zeros((n, n))
    yy, xx = np.mgrid[0:n, 0:n] * px
    span = math.ceil(n * px / a_nm) + 2
    sig2 = 2 * PROBE_SIGMA_NM**2
    for i in range(span):
        for j in range(span):
            for fx, fy, w in cols:
                u, v = (i + fx) * a_nm, (j + fy) * a_nm
                x, y = corner + rot @ np.array([u, v])
                if not (-0.3 <= x <= n * px + 0.3 and -0.3 <= y <= n * px + 0.3):
                    continue
                x0, x1 = max(0, int((x - 0.2) / px)), min(n, int((x + 0.2) / px) + 1)
                y0, y1 = max(0, int((y - 0.2) / px)), min(n, int((y + 0.2) / px) + 1)
                img[y0:y1, x0:x1] += (w / top) * np.exp(-((xx[y0:y1, x0:x1] - x) ** 2 + (yy[y0:y1, x0:x1] - y) ** 2) / sig2)
    film = _blur(rng.normal(size=(n, n)), 0.12 / px)
    film = 0.06 + 0.025 * film / film.std()
    expected = DOSE * (np.clip(img, 0, None) + np.clip(film, 0.0, None))
    counts = rng.poisson(expected).astype(float)
    return np.clip(counts + 40.0, 0, 65535).astype(np.uint16)  # 40-count detector offset


def write_calibrated_tiff(path: Path, img: np.ndarray, nm_per_px: float | None) -> Path:
    """A 16-bit TIFF; with ``nm_per_px`` it carries ImageJ calibration (pixels per nm)."""
    from PIL import Image as PILImage
    from PIL.TiffImagePlugin import ImageFileDirectory_v2

    ifd = ImageFileDirectory_v2()
    if nm_per_px is not None:
        ifd[270] = "ImageJ=1.54f\nunit=nm\n"
        ifd[282] = 1.0 / nm_per_px
        ifd[283] = 1.0 / nm_per_px
        ifd[296] = 1
    else:
        ifd[270] = "SYNTHETIC HAADF-STEM export with its calibration stripped"
    path.parent.mkdir(parents=True, exist_ok=True)
    PILImage.fromarray(img).save(path, tiffinfo=ifd)
    return path


def _square(xx: np.ndarray, yy: np.ndarray, cx: float, cy: float, half: float, th: float) -> np.ndarray:
    u = (xx - cx) * math.cos(th) + (yy - cy) * math.sin(th)
    v = -(xx - cx) * math.sin(th) + (yy - cy) * math.cos(th)
    return (np.abs(u) <= half) & (np.abs(v) <= half)


def synthetic_eds_field(rng: np.random.Generator) -> tuple[dict[str, np.ndarray], list[dict[str, float]]]:
    """One EDS field: Sr, Ti, O count maps and the cubes placed in it (nm)."""
    n, px = EDS_PX, EDS_NM_PER_PX
    fov = n * px
    yy, xx = (np.mgrid[0:n, 0:n] + 0.5) * px
    cubes: list[dict[str, float]] = []
    edges = sorted(rng.lognormal(math.log(EDGE_MEDIAN_NM), EDGE_SIGMA_LN, 14), reverse=True)
    for edge in edges:  # largest first, so the packing does not bias the sizes small
        for _ in range(200):
            cx, cy = rng.uniform(0.0, fov, 2)
            r = edge / math.sqrt(2)
            if all(math.hypot(cx - c["x"], cy - c["y"]) >= r + c["edge"] / math.sqrt(2) + 2.0 for c in cubes):
                cubes.append({"x": float(cx), "y": float(cy), "edge": float(edge), "theta": float(rng.uniform(0, math.pi / 2))})
                break
    sr = np.zeros((n, n))
    ti = np.zeros((n, n))
    for c in cubes:
        full = _square(xx, yy, c["x"], c["y"], c["edge"] / 2, c["theta"])
        core = _square(xx, yy, c["x"], c["y"], c["edge"] / 2 - SHELL_NM, c["theta"])
        sr += core
        ti += full
    o = ti.copy()
    s = BEAM_SIGMA_NM / px
    rates = {"Sr": 0.6 + 24.0 * _blur(sr, s), "Ti": 0.6 + 24.0 * _blur(ti, s), "O": 1.2 + 45.0 * _blur(o, s)}
    return {el: rng.poisson(np.clip(lam, 0.0, None)).astype(float) for el, lam in rates.items()}, cubes


def label_particles(maps: dict[str, np.ndarray]) -> list[np.ndarray]:
    """Particles of one field: the summed counts smoothed (1 px), thresholded halfway
    between film and particle levels, 4-connected components; those touching the field
    edge or under 30 px are dropped. Returns one boolean mask per particle."""
    tot = _blur(sum(maps.values()), 1.0)
    lo, hi = np.percentile(tot, 5), np.percentile(tot, 99)
    mask = tot >= 0.5 * (lo + hi)
    h, w = mask.shape
    seen = np.zeros_like(mask)
    out = []
    for y0, x0 in zip(*np.nonzero(mask), strict=True):
        if seen[y0, x0]:
            continue
        q = deque([(y0, x0)])
        seen[y0, x0] = True
        pix = []
        while q:
            y, x = q.popleft()
            pix.append((y, x))
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                yn, xn = y + dy, x + dx
                if 0 <= yn < h and 0 <= xn < w and mask[yn, xn] and not seen[yn, xn]:
                    seen[yn, xn] = True
                    q.append((yn, xn))
        ys, xs = np.array(pix).T
        if len(pix) < 30 or ys.min() == 0 or xs.min() == 0 or ys.max() == h - 1 or xs.max() == w - 1:
            continue
        m = np.zeros_like(mask)
        m[ys, xs] = True
        out.append(m)
    return out


def edge_profile_line(cube: dict[str, float]) -> tuple[tuple[float, float], tuple[float, float]]:
    """Pixel end points of a line normal to one face of ``cube``, 6 nm each side of it."""
    th, half = cube["theta"], cube["edge"] / 2
    u = np.array([math.cos(th), math.sin(th)])
    c = np.array([cube["x"], cube["y"]])
    a, b = c + (half - 6.0) * u, c + (half + 6.0) * u
    return (round(a[0] / EDS_NM_PER_PX - 0.5, 1), round(a[1] / EDS_NM_PER_PX - 0.5, 1)), (
        round(b[0] / EDS_NM_PER_PX - 0.5, 1), round(b[1] / EDS_NM_PER_PX - 0.5, 1))  # fmt: skip


# --------------------------------------------------------------------------- #
# The plate
# --------------------------------------------------------------------------- #


def _fact(fl: list[mm.Fact], quantity: str, item: str | None = None) -> mm.Fact:
    for f in fl:
        if f.quantity == quantity and f.provenance == "computed" and (item is None or (f.item or "").startswith(item)):
            return f
    raise KeyError(f"no computed {quantity!r} fact" + (f" for {item!r}" if item else ""))


def make_data(work: Path) -> dict[str, Any]:
    rng = np.random.default_rng(SEED)
    st = mm.read(CIF)
    haadf = synthetic_haadf(st, rng)
    tif = write_calibrated_tiff(work / "plate_f_haadf.tif", haadf, HAADF_NM_PER_PX)
    fields = [synthetic_eds_field(rng) for _ in range(EDS_FIELDS)]
    maps0, cubes0 = fields[0]
    fov = EDS_PX * EDS_NM_PER_PX
    near = min((c for c in cubes0 if 0.3 * fov < c["x"] < 0.7 * fov and 0.25 * fov < c["y"] < 0.75 * fov),
               key=lambda c: -c["edge"], default=cubes0[0])  # fmt: skip
    start, end = edge_profile_line(near)
    sizes = []
    for maps, _cubes in fields:
        for m in label_particles(maps):
            sizes.append(math.sqrt(float(m.sum())) * EDS_NM_PER_PX)
    # The generating edges of the cubes lying wholly inside their field (the ones measured).
    def inside(c: dict[str, float]) -> bool:
        reach = c["edge"] / 2 * (abs(math.cos(c["theta"])) + abs(math.sin(c["theta"]))) + 2 * BEAM_SIGMA_NM
        return min(c["x"], c["y"], fov - c["x"], fov - c["y"]) > reach

    generated = [c["edge"] for _maps, cubes in fields for c in cubes if inside(c)]
    return {"structure": st, "tif": tif, "haadf": haadf, "maps": maps0, "start": start, "end": end,
            "sizes": np.array(sizes), "generated_edges": np.array(generated)}  # fmt: skip


def panels(d: dict[str, Any], *, titles: dict[str, str] | None = None) -> list[Any]:
    t = titles or {}
    image = mm.read(d["tif"])  # the pixel size comes from the file's calibration
    a = mm.micrograph(image, fft_inset=True, fft_label="FFT", scalebar_nm=1.0, phase="SrTiO3", hkl=(1, 0, 0),
                      title=t.get("a", "HAADF-STEM down [001]"))  # fmt: skip
    b = mm.eds_map(d["maps"], nm_per_px=EDS_NM_PER_PX, layout="overlay", scalebar_nm=20.0, line=(d["start"], d["end"]), height_mm=66.0,
                   title=t.get("b", "STEM-EDS composite"))  # fmt: skip
    c = mm.line_profile(maps=d["maps"], nm_per_px=EDS_NM_PER_PX, start=d["start"], end=d["end"], width_px=12,
                        ylabel="Counts", title=t.get("c", "Profile across a particle edge"))  # fmt: skip
    e = mint.histogram(np.round(d["sizes"], 3).tolist(), bins=12, label="Edge length", unit="nm",
                       title=t.get("d", "Particle size"))  # fmt: skip
    return [a, b, c, e]


def _hist_numbers(panel: Any) -> dict[str, str]:
    import re

    text = " ".join(panel.facts)
    out = {}
    if m := re.search(r"median ([\d.]+) nm", text):
        out["median"] = m.group(1)
    if m := re.search(r"n=(\d+)", text):
        out["n"] = m.group(1)
    return out


def build(out_dir: str | Path | None = None) -> dict[str, Any]:
    out = Path(out_dir) if out_dir is not None else OUT
    out.mkdir(parents=True, exist_ok=True)
    d = make_data(out)
    cell = np.asarray(d["structure"].cell)

    # First pass: compute the facts, then write titles and takeaway from them.
    draft = mm.render("SrTiO3 nanocubes", *panels(d), journal=JOURNAL, columns=COLUMNS)
    fx = mm.facts(draft)
    d_nm = float(_fact(fx["a"], "d_spacing").value)
    widths = {el: float(_fact(fx["c"], "interface_width", el).value) for el in ("Sr", "Ti", "O")}
    fits = draft.panels["c"].matter_data["interfaces"][0]["elements"]
    half = {el: float(f["x0"]) for el, f in fits.items()}  # 50% points of the edge fits
    hist = _hist_numbers(draft.panels["d"])
    plt.close(draft.fig)
    d_cif = d_spacing(cell, (1, 0, 0)) / 10.0
    titles = {
        "a": f"Lattice fringes {d_nm:.3f} nm apart: the (100) spacing",
        "b": "Every cube holds Sr, Ti and O inside a Sr-free rim",
        "c": "Sr falls off before Ti and O at the particle edge",
        "d": f"Edge length median {hist['median']} nm, n = {hist['n']}",
    }
    takeaway = f"Fringes at {d_nm:.3f} nm index to SrTiO3 (100), and the cubes carry a Ti-rich surface"
    source = "SYNTHETIC data generated from stated parameters (seed 20261129); lattice from SrTiO3.cif (Pm-3m)"

    result: dict[str, Any] = {"takeaway": takeaway, "titles": titles}
    for mode in ("explain", "manuscript"):
        fig = mm.render(takeaway, *panels(d, titles=titles), journal=JOURNAL, columns=COLUMNS, mode=mode, source=source)
        exp = getattr(fig, "explanation", fig)
        audit = fig.audit() if mode == "manuscript" else mm.check_matter(fig)
        size = [round(float(exp.fig.get_figwidth()) * 25.4, 1), round(float(exp.fig.get_figheight()) * 25.4, 1)]
        name = "plate_f_microscopy.png" if mode == "explain" else "plate_f_microscopy_manuscript.png"
        if mode == "explain":
            exp.save(out / name)
        else:
            fig.save(out / name)
            result["caption"] = fig.caption
            result["bundle"] = str(fig.bundle(out / "plate_f_bundle").out_dir)
        result[mode] = {
            "ship": bool(audit["ship"]),
            "size_mm": size,
            "blocking": [i for i in audit["issues"] if i.get("blocks_ship")],
            "issues": [f"{i.get('rule')}: {i.get('message')}" for i in audit["issues"]],
            "png": str(out / name),
        }
        if mode == "explain":
            result["facts"] = {k: [f.to_dict() for f in v] for k, v in mm.facts(exp).items()}
        plt.close(exp.fig)
    result["ship"] = result["explain"]["ship"] and result["manuscript"]["ship"]
    result["width_mm_expected"] = float(JOURNALS[JOURNAL].resolve_width_mm(COLUMNS))
    result["check"] = {
        "d_measured_nm": d_nm,
        "d_cif_100_nm": d_cif,
        "edge_median_generated_nm": EDGE_MEDIAN_NM,
        "edge_median_measured_nm": float(np.median(d["sizes"])),
        "edge_median_generated_sample_nm": float(np.median(d["generated_edges"])),
        "n_measured": int(d["sizes"].size),
        "n_generated": int(d["generated_edges"].size),
        "shell_generated_nm": SHELL_NM,
        "sr_inset_from_ti_edge_nm": half["Ti"] - half["Sr"],
        "edge_width_10_90_nm": widths,
        "edge_width_expected_nm": 2.563 * BEAM_SIGMA_NM,
        "pixel_size_written_nm": HAADF_NM_PER_PX,
        "pixel_size_read_nm": mm.read(d["tif"]).nm_per_px,
    }
    summary = {
        "ship": result["ship"],
        "ship_by_mode": {m: result[m]["ship"] for m in ("explain", "manuscript")},
        "takeaway": takeaway,
        "titles": titles,
        "journal": JOURNAL,
        "columns": COLUMNS,
        "size_mm": {m: result[m]["size_mm"] for m in ("explain", "manuscript")},
        "facts": result["facts"],
        "check": result["check"],
    }
    (out / "plate_f.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    result["json"] = str(out / "plate_f.json")
    return result


def integrity_checks(out_dir: Path) -> dict[str, Any]:
    """The three integrity demonstrations: cross-panel d-spacing rule, uncalibrated image
    refused, contrast scaling stated in the caption."""
    d = make_data(out_dir)
    report: dict[str, Any] = {}
    # 1. The same micrograph beside a crystal panel of the same phase: the cross-panel rule applies.
    a = panels(d)[0]
    crystal = mm.crystal(CIF, title="SrTiO3 from the CIF")
    exp = mm.render("Cross-panel check", a, crystal, journal=JOURNAL, columns=COLUMNS)
    audit = mm.check_matter(exp)
    row = [r for r in audit["matter_rules_checked"] if r.get("id") == "matter_cross_cell_dspacing"]
    report["cross_cell_dspacing"] = row
    report["cross_findings"] = [i["message"] for i in audit["issues"] if str(i.get("rule", "")).startswith("matter_cross")]
    plt.close(exp.fig)
    # 2. The same image with its calibration stripped is refused.
    bare = write_calibrated_tiff(out_dir / "plate_f_haadf_uncalibrated.tif", d["haadf"], None)
    try:
        mm.micrograph(bare, fft_inset=True)
        report["uncalibrated"] = "ACCEPTED (defect)"
    except mint.ExplainError as exc:
        report["uncalibrated"] = f"refused: {exc} [rule {getattr(exc, 'rule', '?')}; fix: {getattr(exc, 'fix_hint', '')}]"
    report["uncalibrated_read"] = f"mm.read gives nm_per_px={mm.read(bare).nm_per_px}"
    return report


def main(argv: list[str] | None = None) -> int:
    out_dir = Path(argv[0]) if argv else OUT
    res = build(out_dir)
    print(f"ship: explain {res['explain']['ship']}, manuscript {res['manuscript']['ship']}")
    for m in ("explain", "manuscript"):
        print(f"  {m}: {res[m]['size_mm'][0]} x {res[m]['size_mm'][1]} mm (expected width {res['width_mm_expected']} mm)")
        for i in res[m]["issues"]:
            print(f"    issue {i}")
    print(f"takeaway: {res['takeaway']}")
    ck = res["check"]
    print("generating value vs recovered:")
    print(f"  pixel size written {ck['pixel_size_written_nm']} nm -> read from TIFF {ck['pixel_size_read_nm']} nm")
    print(f"  d(100) from the CIF cell {ck['d_cif_100_nm']:.4f} nm -> FFT of the image {ck['d_measured_nm']:.4f} nm "
          f"({100 * (ck['d_measured_nm'] / ck['d_cif_100_nm'] - 1):+.2f}%)")
    print(f"  edge length median: generating {ck['edge_median_generated_nm']} nm (drawn sample "
          f"{ck['edge_median_generated_sample_nm']:.2f} nm, n={ck['n_generated']}) -> measured "
          f"{ck['edge_median_measured_nm']:.2f} nm (n={ck['n_measured']}, edge-cut particles excluded)")
    print(f"  Ti-rich (Sr-free) surface layer: generated {ck['shell_generated_nm']} nm -> Sr 50% point "
          f"{ck['sr_inset_from_ti_edge_nm']:.2f} nm inside the Ti 50% point (line-profile fits)")
    print(f"  edge 10-90% width: beam broadening sigma {BEAM_SIGMA_NM} nm gives {ck['edge_width_expected_nm']:.2f} nm "
          f"for a sharp edge -> fitted " + ", ".join(f"{k} {v:.2f} nm" for k, v in ck["edge_width_10_90_nm"].items()))
    rep = integrity_checks(out_dir)
    print(f"cross-panel rule matter_cross_cell_dspacing with a crystal panel: {rep['cross_cell_dspacing']}")
    print(f"  cross-panel findings: {rep['cross_findings'] or 'none'}")
    print(f"uncalibrated TIFF ({rep['uncalibrated_read']}): {rep['uncalibrated']}")
    cap = res.get("caption", "")
    print(f"manuscript caption: {cap}")
    for part in cap.replace(". (", "; (").split("; "):
        if any(w in part.lower() for w in ("contrast", "percentile", "linear", "pixels at")):
            print(f"  caption states contrast scaling: {part.strip()}")
    print(res["json"])
    plt.close("all")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
