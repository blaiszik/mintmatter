# mintmatter

[![PyPI](https://img.shields.io/pypi/v/mintmatter)](https://pypi.org/project/mintmatter/) [![Python](https://img.shields.io/pypi/pyversions/mintmatter)](https://pypi.org/project/mintmatter/) [![License: MIT](https://img.shields.io/badge/license-MIT-green)](https://github.com/blaiszik/mintmatter/blob/main/LICENSE)

**Go straight from lab files to gorgeous manuscripts and meeting slides — formatted to the millimetre.**

`mintmatter` extends [`mintfig`](https://github.com/blaiszik/mintfig) with 56 materials, chemistry and physics panel kinds, built-in scientific file readers (CIF, POSCAR, XYZ, XRD, JCAMP-DX, BioLogic, Gamry, calibrated TIFF), exact-millimetre presets for *Nature*, *Science*, *ACS*, *Wiley*, *RSC*, and *APS*, and crisp 16:9 / 4:3 presentation slides. Every figure computes key material properties straight from your data and embeds its own JSON spec, so one figure glides effortlessly from a group-meeting deck to a double-column submission.

<p align="center">
  <img src="https://raw.githubusercontent.com/blaiszik/mintmatter/main/gallery/output/plate_a_sheet.png" width="100%" alt="One saved JSON spec retargeted across three surfaces without resending data: a Nature 89 mm single-column manuscript figure, a 140 mm explain chat reply, and a 16:9 two-thirds obsidian slide">
</p>
<p align="center">
  <img src="https://raw.githubusercontent.com/blaiszik/mintmatter/main/gallery/output/showcase/01_nature_perovskite.png" width="100%" alt="Four-panel Nature double-column figure (183 mm) on synthetic halide perovskite data: 3D crystal octahedra, HRTEM lattice image with FFT caliper, band structure with projected DOS, and Cu Ka1 powder diffraction">
</p>
<p align="center"><sub>Top: one saved JSON spec rendered as a Nature manuscript, a chat explain figure, and a 16:9 obsidian slide via <code>mm.edit</code>. Bottom: a four-panel Nature double-column plate (183 mm) built from one spec. <a href="https://github.com/blaiszik/mintmatter/blob/main/gallery/README.md">More in the gallery</a>.</sub></p>

[Why `mintmatter`?](#why-mintmatter) · [Quickstart](#quickstart) · [Journals & Modes](#journal-targets-and-the-two-modes) · [Slides](#slides) · [56 Panel Kinds](#panel-kinds-by-the-question-they-answer) · [For Agents](#for-ai-coding-agents) · [Domain Review](#domain-review-for-existing-matplotlib-figures) · **[Gallery →](gallery/README.md)**

---

## Why `mintmatter`?

There is nothing better than dropping a razor-sharp figure straight into your manuscript or group-meeting slide deck — and getting clean visual summaries from your coding agent instead of walls of numbers. `mintmatter` handles the publisher column widths, font sizes, panel tags, reversed FTIR/XPS axes, equal Nyquist aspect ratios, and calibrated scale bars automatically, so you can spend your time on the science while your figures look publication-ready on the first draft.

Adopt it at your own pace:

1. **Build (`mm.figure` / `mm.render`):** Hand it a CIF, diffraction pattern, spectrum, cycling file, or arrays and get a crisp journal plate, chat summary, or 16:9 talk slide with computed facts ready to quote.
2. **Retarget (`mm.edit`):** Reuse a figure's embedded JSON spec to switch journals, rotate a crystal zone axis, or flip to a dark `obsidian` slide without touching the raw data again.
3. **Inspect & Review (`mm.inspect` / `mm.review` / `mm.fix`):** Pull citable numbers straight from scientific files, or run an optional domain-aware review pass on an existing Matplotlib figure.

`mintmatter` builds on [`mintfig`](https://github.com/blaiszik/mintfig) and pairs with [`mintchip`](https://github.com/blaiszik/mintchip). Pick the lightest surface that fits the moment:

| What you are sharing | Reach for | Why |
| :--- | :--- | :--- |
| **1–3 bare scalars or routine code** (edits, tests, stack traces) | **Plain prose** | Keep quick replies light — no plot needed. |
| **Inline sparklines, intervals, deltas, or compact terminal/PR tables** | **[`mintchip`](https://github.com/blaiszik/mintchip)** | Word-sized micro-graphics inside Markdown, PRs, and SSH with zero dependencies. |
| **General charts** (benchmarks, ablations, distributions, MCP Apps) | **[`mintfig`](https://github.com/blaiszik/mintfig)** | Editorial layouts, `--matrix` terminal charts, and general publication plates. |
| **Materials & chemistry figures, lab files, journal plates & talk slides** | **`mintmatter`** | 56 domain panel kinds, built-in scientific file readers, exact journal presets, and 16:9 dark slides. |

---

## Quickstart

```bash
pip install mintmatter
pip install "mintmatter[io]"
```

The core install needs only `mintfig`, Matplotlib, NumPy, and Pillow; file readers for `CIF`, `POSCAR`, `XYZ`, `.xy`/`.xye`, JCAMP-DX, BioLogic `.mpt`, Gamry `.DTA`, and calibrated TIFF are built in. `mintmatter[io]` adds pymatgen, ASE, RDKit, and RosettaSciIO (`mm.from_pymatgen`, `mm.from_ase`, microscope formats); `mintmatter[pub]` adds `pypdf` for PDF font-embedding checks.

All commands and Python blocks below run as written from the repository root against `tests/fixtures/` (`tests/test_readme.py` executes them and verifies the output).

### From two files to a Nature-ready figure

```python
import mintmatter as mm

r = mm.figure(
    files=["tests/fixtures/NaCl.cif", "tests/fixtures/NaCl_CuKa.xy"],
    takeaway="Rock-salt NaCl (a = 5.64 Å) has its strongest reflection at 2θ = 31.72°",
    journal="nature", columns="double", out="nacl.png",
)
print("ship:", r["ship"], "| size:", r["size_mm"], "mm")
for key, facts in r["facts"].items():
    print(key, "|", facts[0]["sentence"])
print(r["caption"])
```

```text
ship: True | size: [183.0, 72.5] mm
a | Formula NaCl (reduced, from one cell's atoms)
b | Strongest reflection at 2θ = 31.72°, λ = 1.5406 Å
Rock-salt NaCl (a = 5.64 Å) has its strongest reflection at 2θ = 31.72°. a, Crystal structure of NaCl. NaCl (Fm-3m) unit cell viewed 8° from [111]; Na violet, Cl green; unit cell outlined. b, Powder X-ray diffraction. Relative intensity (%); λ = 1.5406 Å; normalised to the strongest reflection.
```

`nacl.png` comes out at an exact 183 mm *Nature* double-column width, with its full JSON spec embedded in the PNG and a drafted caption ready to paste. The same workflow on a refined pattern:

![Plate B: NaCl structure from its CIF beside a profile fit of its pattern](https://raw.githubusercontent.com/blaiszik/mintmatter/main/gallery/output/plate_b_explain.png)

---

## Journal targets and the two modes

Switch from a chat-friendly visual to a clean manuscript submission figure — complete with drafted figure legend and exact publisher typography — in a single argument:

```python
xrd = mm.xrd("tests/fixtures/NaCl_CuKa.xy")
ms = mm.render("NaCl's strongest reflection sits at 2θ = 31.72°", xrd,
               journal="acs", columns="single", mode="manuscript", source="Synthetic pattern (test fixture)")
print(round(ms.width_mm, 1), "mm wide")
print(ms.caption)
```

```text
84.6 mm wide
NaCl's strongest reflection sits at 2θ = 31.72°. Powder X-ray diffraction. Relative intensity (%); λ = 1.5406 Å; normalised to the strongest reflection. Source: Synthetic pattern (test fixture).
```

- **`mode="explain"` (default):** Headline, panel headers, and source line inside the image — great for chat updates, lab notebooks, and quick reviews.
- **`mode="manuscript"` (requires `journal=`):** Pure white ground, publisher panel tags (`a`, `(a)`, `A`), and no headline; the takeaway, panel titles, measure lines, and source flow cleanly into `ms.caption`. `ms.bundle("out/")` exports PDF, SVG, preview PNG, `caption.txt`, and the reusable JSON spec in one shot.

| Journal (`journal=`) | Aliases | Single / double column | Body text | Spec checked |
| :--- | :--- | :--- | :--- | :--- |
| `nature` | `nature_materials`, `nature_energy`, `nature_catalysis` | 89 / 183 mm | 6.5 pt | 2026-11-23 |
| `science` | | 57 / 121 mm | 7 pt | 2026-11-29 |
| `acs` | `jacs`, `chem_mater`, `acs_nano` | 84.6 / 177.8 mm | 7 pt | 2026-11-29 |
| `wiley` | `adv_mater`, `angew`, `am` | 85 / 178 mm | 10 pt | 2026-11-29 |
| `rsc` | `ees`, `chem_sci` | 83 / 171 mm | 7 pt | 2026-11-29 |
| `aps` | `prb`, `prl` | 85.7 / 179.3 mm | 9 pt | 2026-11-29 |

![One pair of XPS and XRD panels built in manuscript mode at true relative widths for Nature, ACS, Science, and APS](https://raw.githubusercontent.com/blaiszik/mintmatter/main/gallery/output/showcase/09_journal_transform_manuscript.png)

*Dates mark when each spec was compared with the publisher's guidelines (`mintfig.specs.JOURNALS[...].last_verified`, with source URLs); verify current guidelines before submission. `mintfig`'s other targets (`cell`, `pnas`, …) work too, and without `journal=`, `width=` accepts `"chat"`, `"slide"`, or millimetres. Browse more manuscript figures in the [gallery](gallery/README.md#manuscript-mode).*

---

## Slides

Need that exact same figure for tomorrow's group meeting or conference talk? Target `journal="slide_16x9"` (`16:9`, `widescreen`) or `"slide_4x3"` (`4:3`, `standard`) and choose the slide region with `columns=` — defaulting to `two_thirds` so your figure sits cleanly beside talking points:

```python
slide = mm.render("NaCl's strongest reflection sits at 2θ = 31.72°", xrd, journal="16:9", mode="manuscript")
print(slide, slide.size_px, "ship:", slide.audit()["ship"])
print("title:", slide.title)
print("notes:", slide.notes)
```

```text
<Manuscript slide_16x9 204.3 x 111.3 mm> (1158, 631) ship: True
title: NaCl's strongest reflection sits at 2θ = 31.72°
notes: NaCl's strongest reflection sits at 2θ = 31.72°. Powder X-ray diffraction. Relative intensity (%); λ = 1.5406 Å; normalised to the strongest reflection.
```

| Region (`columns=`) | 16:9 width | 4:3 width |
| :--- | :--- | :--- |
| `full` | 311.6 mm, 1766 px | 233.7 mm, 1325 px |
| `two_thirds` (default, `double`) | 204.3 mm, 1158 px | 153.2 mm, 869 px |
| `half` (`single`) | 150.7 mm, 854 px | 113.0 mm, 641 px |
| `third` | 97.1 mm, 550 px | 72.8 mm, 413 px |

- **Built for the back row:** 18 pt body text, 16 pt ticks (never under 14 pt), ~2.5 pt data strokes, and 1.25 pt axes. Regions reserve 4% side margins and 3% gutters (141.0 mm max height under a 20% title band; 167.6 mm in explain mode), exported at 2× retina resolution (`mm.slide_regions("16:9")`).
- **Light or dark decks:** `mode="manuscript"` gives a title-less figure plus `.title` and `.notes` for speaker notes; `mode="explain"` keeps the headline inside the graphic; `style="obsidian"` flips cleanly to dark talk slides.
- **Keep slides spacious:** Figures that exceed their region height flag `matter_slide_overflow` rather than silently shrinking fonts, thin strokes under 0.75 pt flag, and >3 panels warn (`matter_slide_many_panels`). On the roadmap: fit-to-box layout, builds, and native PowerPoint export.

![Slide targets: real figures placed in each region of 16:9 and 4:3 slides](https://raw.githubusercontent.com/blaiszik/mintmatter/main/gallery/output/slide_targets.png)

*See dark `obsidian` slides in the [gallery](gallery/README.md#slides-and-dark-talks).*

---

## Panel kinds, by the question they answer

56 domain kinds built in — run `mintmatter kinds` to list them and `mintmatter schema xrd` for any kind's full argument schema and runnable example. `mintfig`'s general kinds (`mint.trend`, `mint.compare`, `mint.histogram`, …) mix freely in the same plate.

| Domain | Question | Panel kinds |
| :--- | :--- | :--- |
| **Structure & phase** | Phase purity, in-situ evolution, 3D/2D structure | `xrd`, `pattern_stack`, `operando_contour`, `crystal`, `molecule3d`, `molecule`, `specimens`, `brillouin_zone`, `spacegroup_bar` |
| **Spectroscopy** | Functional groups, oxidation states, local coordination | `spectrum`, `spectrum_strip`, `xps`, `xanes`, `exafs` |
| **Electronic & dynamics** | Band gap, phonons, liquid/glass order, diffusion | `band_dos`, `phonon`, `rdf`, `msd` |
| **Thermodynamics** | Stability, phase equilibria, porosity, kinetics | `convex_hull`, `ternary`, `phase_diagram`, `pourbaix`, `chem_pot`, `isotherm`, `arrhenius` |
| **Electrochemistry & batteries** | Redox, impedance, activity, capacity, fade, rate | `cv`, `nyquist`, `lsv`, `tafel`, `gcd`, `dqdv`, `cycling`, `rate_capability` |
| **Catalysis** | Rate-limiting step and activity trends | `reaction_profile`, `volcano` |
| **Microscopy** | Lattice spacing, elemental maps, interface profiles | `micrograph`, `eds_map`, `line_profile` |
| **Screening & models** | Property trade-offs, parity accuracy, data efficiency | `ashby`, `chem_space`, `periodic_table`, `parity`, `parity_density`, `learning_curve`, `cumulative_error` |
| **Physics & astronomy** | Nuclear stability, sky and star surveys, transits, quantum states, fits | `nuclides`, `cutout`, `light_curve`, `astro_spectrum`, `hr_diagram`, `sky_map`, `arpes`, `hysteresis`, `hist_ratio`, `bloch`, `corner` |

---

## For AI coding agents

Give your agent a clean shell and MCP loop — every command accepts `--json` and exits `0` (ship), `1` (needs adjustment), or `2` (error):

```bash
mintmatter inspect tests/fixtures/NaCl_CuKa.xy
mintmatter plot tests/fixtures/NaCl.cif tests/fixtures/NaCl_CuKa.xy --journal nature --columns double --takeaway "NaCl has its strongest reflection at 2θ = 31.72°" --out fig.png
mintmatter check fig.png --review review.png
mintmatter edit fig.png --set 'a.zone_axis=[0,0,1]' --journal jacs --columns single --out fig_acs.png
```

1. **`inspect`** reads a file and returns citable `facts`, unstated conditions, `suggested_kind`, and a ready call without drawing anything.
2. **`plot`** (Python `mm.figure`, MCP `matter_figure`) builds the figure and returns `ship`, `facts`, `alt_text`, `caption`, `spec`, and any `issues`.
3. **`edit`** (Python `mm.edit`, MCP `matter_edit`) re-renders from the embedded spec with new view angles, journal, column width, mode, takeaway, or patched panel arguments — no need to resend raw data.
4. **`check`** (MCP `matter_check`) inspects a saved figure (`.png`/`.json`) or runs a `.py`/`.ipynb` script in a subprocess (`--review OUT` draws the annotated sheet; `--fixed` adds a repaired copy).

Integrations for coding agents:

- **MCP Server (`mintfig mcp`):** Installing `mintmatter` registers `matter_inspect`, `matter_figure`, `matter_check`, and `matter_edit` into `mintfig mcp` via the `mintfig.mcp` entry point (`uvx --from mintmatter mintfig mcp`), alongside `mintfig`'s tools and interactive `ui://mintfig/figure` App view. *Note: `matter_check` on a `.py` or `.ipynb` file executes it in a subprocess with a timeout and your user permissions — it is not a sandbox.*
- **Claude Code Plugin:** `claude plugin install mintmatter --marketplace https://github.com/blaiszik/mintmatter.git` (or `/plugin marketplace add blaiszik/mintmatter` then `/plugin install mintmatter@mintmatter`).
- **Gemini CLI Extension:** Ships `gemini-extension.json`, [`GEMINI.md`](GEMINI.md), and the `uvx --from mintmatter mintfig mcp` server configuration.
- **Agent Skill & Context:** Full agent guidance lives in [`skills/mintmatter/SKILL.md`](skills/mintmatter/SKILL.md) and [`llms.txt`](llms.txt).

---

## Domain review for existing Matplotlib figures

Already have a Matplotlib figure from a notebook or colleague? `mm.check_matter` and `mm.review` offer an optional second pair of eyes for common materials-domain conventions, and `mm.fix` applies presentation repairs (like flipping an FTIR wavenumber axis or squaring a Nyquist plot) without touching your data:

```python
import matplotlib.pyplot as plt
import numpy as np

fig, ax = plt.subplots(figsize=(4, 3), layout="constrained")
wn = np.linspace(4000, 400, 600)
ax.plot(wn, np.exp(-((wn - 1715) / 30) ** 2) + 0.4 * np.exp(-((wn - 2950) / 60) ** 2))
ax.set_xlabel("Wavenumber (cm$^{-1}$)")
ax.set_ylabel("Absorbance")
ax.set_xlim(400, 4000)
res = mm.review(fig, out="review.png", fixed=True)
print(mm.review_text(res))
```

```text
mintmatter review: 2 findings, 1 blocking; the figure does not ship.
 1. [BLOCKS SHIP] Axis runs the wrong way (axes 0): This panel plots its FTIR x axis ascending (400 to 4000); FTIR is drawn high to low.
    Fix: Reverse the x axis (ax.invert_xaxis(); mm.fix() does it), or rebuild with the right modality=.
 2. [WARNING] Axis without a unit (axes 0): This panel labels its numeric y axis 'Absorbance' with no unit.
    Fix: Add the unit to the axis label: 'Binding energy (eV)', 'Current density (mA cm⁻²)'; write 'a.u.' for arbitrary units.
After mm.fix on a copy (pickle round trip): 1 repaired, 1 need a person; the copy ships.
 1. [REPAIRED] Axis runs the wrong way: Reversed the x axis (4000 to 400, high to low).
 2. [WARNING] Axis without a unit: still needs a person. Fix: Add the unit to the axis label: 'Binding energy (eV)', 'Current density (mA cm⁻²)'; write 'a.u.' for arbitrary units.
```

![A reviewer sheet: findings pinned to a submitted figure, before and after mm.fix](https://raw.githubusercontent.com/blaiszik/mintmatter/main/gallery/output/plate_c_reviewer.png)

When building with `mm.figure`, headline numbers are also checked against computed `facts` — a contradicted value flags `claim_number_mismatch` (while unbound numbers are marked `claim_number_unverified` rather than silently passed):

```python
r = mm.figure(
    files=["tests/fixtures/NaCl.cif", "tests/fixtures/NaCl_CuKa.xy"],
    takeaway="Rock-salt NaCl has its strongest reflection at 2θ = 30.5°",
)
print("ship:", r["ship"])
for issue in r["issues"]:
    print(issue["rule"], "-", issue["message"])
```

```text
ship: False
claim_number_mismatch - Takeaway says '30.5', read as a value, but no value in the data matches it at its printed precision; the closest is Strongest reflection = 31.7° (computed from the plotted data).
```

*Baseline note:* On the synthetic `matter-bench` corpus ([report](evals/matter_bench/REPORT.md)), claim checking caught 265/265 direct-phrasing errors (38 kinds) and 82/114 (72%) paraphrased errors (37 kinds) with 0 false mismatches; treat this as an internal regression baseline (corpus and rules were written together) and inspect `mm.rule_table()` for every rule's scope.

---

## Limitations, contracts & license

- **Synthetic gallery data:** Gallery figures use fixed seeds from stated parameters unless a plate names a published structure. They show layout and verify that computed facts recover generating values; they are not experimental measurements.
- **No new science:** No Rietveld or Pawley refinement, DFT, peak fitting, or equivalent-circuit fitting. `mintmatter` computes only what follows directly from the data given and marks user-supplied values as `supplied` beside computed facts.
- **No assumed conditions:** An unstated wavelength, pixel size, reference electrode, or scan rate is never invented — the panel reports it missing or asks for it.
- **Not supported:** Interactive 3D viewers or animations, space-group derivation (the file's space group is reported), and plotting outside Python.

Design contracts live in [`CONTRACTS.md`](CONTRACTS.md); release history is in [`CHANGELOG.md`](CHANGELOG.md). MIT licensed — see [`LICENSE`](LICENSE).
