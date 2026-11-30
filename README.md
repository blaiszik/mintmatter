# mintmatter

[![PyPI](https://img.shields.io/pypi/v/mintmatter)](https://pypi.org/project/mintmatter/) [![Python](https://img.shields.io/pypi/pyversions/mintmatter)](https://pypi.org/project/mintmatter/) [![License: MIT](https://img.shields.io/badge/license-MIT-green)](https://github.com/blaiszik/mintmatter/blob/main/LICENSE)

**Journal-grade materials and chemistry figures that carry their own checked numbers.**

`mintmatter` extends [`mintfig`](https://github.com/blaiszik/mintfig) with 39 materials and chemistry panel kinds, built-in scientific file readers (CIF, POSCAR, XYZ, XRD, JCAMP-DX, BioLogic, Gamry, calibrated TIFF), exact-millimetre journal and slide plates, a 45-rule domain audit (`mm.check_matter` / `mm.review` / `mm.fix`), and strict claim verification against computed facts. Every figure embeds its JSON spec, so you or an agent can re-target it across journals, chat, and slides without resending the data.

<p align="center">
  <img src="https://raw.githubusercontent.com/blaiszik/mintmatter/main/gallery/output/plate_a_sheet.png" width="100%" alt="One saved JSON spec retargeted across three surfaces without resending data: a Nature 89 mm single-column manuscript figure, a 140 mm explain chat reply, and a 16:9 two-thirds obsidian slide">
</p>
<p align="center">
  <img src="https://raw.githubusercontent.com/blaiszik/mintmatter/main/gallery/output/showcase/01_nature_perovskite.png" width="100%" alt="Four-panel Nature double-column figure (183 mm) on synthetic halide perovskite data: 3D crystal octahedra, HRTEM lattice image with FFT caliper, band structure with projected DOS, and Cu Ka1 powder diffraction">
</p>
<p align="center"><sub>Top: one saved JSON spec rendered as a Nature manuscript, a chat explain figure, and a 16:9 obsidian slide via <code>mm.edit</code>. Bottom: a four-panel Nature double-column plate (183 mm) with computed gap type, d-spacing, and Rwp. <a href="https://github.com/blaiszik/mintmatter/blob/main/gallery/README.md">More in the gallery</a>.</sub></p>

[Why `mintmatter`?](#why-mintmatter) · [Quickstart](#quickstart) · [Audit & Fix](#the-audit-and-the-reviewer-sheet) · [Journals & Modes](#journal-targets-and-the-two-modes) · [Slides](#slides) · [39 Panel Kinds](#panel-kinds-by-the-question-they-answer) · [For Agents](#for-ai-coding-agents) · [Benchmarks & Limits](#measured-on-matter-bench) · **[Gallery →](gallery/README.md)**

---

## Why `mintmatter`?

Scientific plotting breaks down in two ways: researchers burn hours fighting Matplotlib for exact journal column widths and domain conventions (reversed FTIR/XPS axes, equal Nyquist aspect, calibrated scale bars), while coding agents invent headline numbers or silently assume Cu Kα, RHE, or pixel scales a file never states. `mintmatter` derives citable facts directly from the data, checks every headline number strictly against those facts, audits the rendered figure the way a reviewer would, and locks publisher geometry from the start.

Adopt it progressively without rewriting your analysis:

1. **Inspect (`mm.inspect`):** Read a CIF, diffraction pattern, spectrum, cycling file, or TIFF and list citable `facts`, unstated conditions, and a ready panel call — without drawing anything.
2. **Build (`mm.figure` / `mm.render`):** Compose 39 materials and chemistry panel kinds at exact journal or slide dimensions, with computed facts and strict claim verification.
3. **Audit & Repair (`mm.check_matter` / `mm.review` / `mm.fix`):** Drop a 45-rule domain audit onto any Matplotlib figure — yours or an agent's — and auto-repair presentation defects without touching the data.

`mintmatter` sits on top of [`mintfig`](https://github.com/blaiszik/mintfig) and pairs with [`mintchip`](https://github.com/blaiszik/mintchip). Pick the lightest surface that fits the data:

| What you are reporting | Reach for | Why |
| :--- | :--- | :--- |
| **1–3 bare scalars or routine code** (edits, tests, stack traces) | **Plain prose** | Never plot a single number or clutter routine replies. |
| **Inline sparklines, intervals, deltas, or terminal/PR tables** | **[`mintchip`](https://github.com/blaiszik/mintchip)** | Word-sized micro-graphics inside Markdown, PRs, and SSH with zero dependencies. |
| **General charts** (benchmarks, ablations, distributions, MCP Apps) | **[`mintfig`](https://github.com/blaiszik/mintfig)** | Reading-width layout engine, `mint.check` auditing, `--matrix` terminal charts, and general plates. |
| **Materials & chemistry figures, scientific files, journal/slide plates** | **`mintmatter`** | 39 domain panels, built-in file readers, 45-rule domain audit, strict fact-checked claims, and publisher presets. |

---

## Quickstart

```bash
pip install mintmatter
pip install "mintmatter[io]"
```

The core install needs only `mintfig`, Matplotlib, NumPy, and Pillow; the file readers (`CIF`, `POSCAR`, `XYZ`, `.xy`/`.xye`, JCAMP-DX, BioLogic `.mpt`, Gamry `.DTA`, TIFF) are built in. `mintmatter[io]` adds pymatgen, ASE, RDKit, and RosettaSciIO (`mm.from_pymatgen`, `mm.from_ase`, microscope formats); `mintmatter[pub]` adds `pypdf` for PDF font-embedding checks.

All commands and Python blocks below run as written from the repository root against `tests/fixtures/` (`tests/test_readme.py` executes them and asserts the exact output).

### From two files to a checked figure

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

`nacl.png` is an exact 183 mm Nature double-column figure whose PNG carries its spec. The same loop on a refined pattern, with every number derived from the two files:

![Plate B: NaCl structure from its CIF beside a profile fit of its pattern](https://raw.githubusercontent.com/blaiszik/mintmatter/main/gallery/output/plate_b_explain.png)

A number that the data contradict blocks the figure (claims are strict by default):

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

A number the audit cannot tie to a fact is reported as `claim_number_unverified`, never as passed — check it against `facts` before citing it.

---

## The audit and the reviewer sheet

`mm.check_matter` audits any Matplotlib figure, yours or a colleague's: `mintmatter` panels from the data they carry, other axes from their labels, text, and artists. `mm.review` pins each finding directly onto the figure, and `mm.fix` applies presentation repairs that need no extra domain knowledge (axis direction, square parity axes, equal Nyquist axes, rainbow colour maps) without touching the data.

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

Each finding carries the rule, its tier (`data` for `mintmatter` panels, `heuristic` for plain Matplotlib axes), the basis it rests on, a `fix_hint`, and `where` (the axis, colour bar, image, text, or compared panels). Inspect every rule and its basis with `mm.rule_table()`.

---

## Journal targets and the two modes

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

- **`mode="explain"` (default):** Headline, panel headers, and source line inside the image — built for chat, review, and standalone slides.
- **`mode="manuscript"` (requires `journal=`):** White ground, publisher panel tags (`a`, `(a)`, `A`), no headline; the takeaway, panel titles, measure lines, and source move into the drafted caption (`ms.caption`). `ms.bundle("out/")` writes PDF, SVG, preview PNG, `caption.txt`, and the JSON spec.

| Journal (`journal=`) | Aliases | Single / double column | Body text | Spec checked |
| :--- | :--- | :--- | :--- | :--- |
| `nature` | `nature_materials`, `nature_energy`, `nature_catalysis` | 89 / 183 mm | 6.5 pt | 2026-11-23 |
| `science` | | 57 / 121 mm | 7 pt | 2026-11-29 |
| `acs` | `jacs`, `chem_mater`, `acs_nano` | 84.6 / 177.8 mm | 7 pt | 2026-11-29 |
| `wiley` | `adv_mater`, `angew`, `am` | 85 / 178 mm | 10 pt | 2026-11-29 |
| `rsc` | `ees`, `chem_sci` | 83 / 171 mm | 7 pt | 2026-11-29 |
| `aps` | `prb`, `prl` | 85.7 / 179.3 mm | 9 pt | 2026-11-29 |

![One pair of XPS and XRD panels built in manuscript mode at true relative widths for Nature, ACS, Science, and APS](https://raw.githubusercontent.com/blaiszik/mintmatter/main/gallery/output/showcase/09_journal_transform_manuscript.png)

*Dates mark when each spec was compared with the publisher's guidelines (`mintfig.specs.JOURNALS[...].last_verified`, with source URLs); verify current guidelines before submission. `mintfig`'s other targets (`cell`, `pnas`, …) work too, and without `journal=`, `width=` accepts `"chat"`, `"slide"`, or millimetres. See more manuscript plates in the [gallery](gallery/README.md#manuscript-mode).*

---

## Slides

A slide is a target like a journal: `journal="slide_16x9"` (aliases `16x9`, `16:9`, `widescreen`; 13.333 × 7.5 in) or `"slide_4x3"` (`4x3`, `4:3`, `standard`; 10 × 7.5 in). `columns=` names the region the figure fills — defaulting to `two_thirds` (`double` maps to `two_thirds`, `single` to `half`; `full` is opt-in).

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

- **Back-of-room typography:** 18 pt body, 16 pt ticks (never under 14 pt), ~2.5 pt data strokes, and 1.25 pt axes (house defaults). Regions reserve 4% side margins and 3% gutters (141.0 mm max height under a 20% title band; 167.6 mm in explain mode). Pixels are 1× (1920 px 16:9 / 1440 px 4:3); PNGs save at 2× (`mm.slide_regions("16:9")`).
- **Light or dark:** `mode="manuscript"` yields a title-less figure with `.title` and `.notes` for speaker notes; `mode="explain"` keeps the headline inside the image; `style="obsidian"` builds dark talk slides.
- **Slide ship gate:** Overflowing the region height blocks (`matter_slide_overflow`; text is never shrunk to fit), strokes under 0.75 pt block, and >3 panels warn (`matter_slide_many_panels`). Not yet implemented: fit-to-box layout, builds, and native PowerPoint export.

![Slide targets: real figures placed in each region of 16:9 and 4:3 slides](https://raw.githubusercontent.com/blaiszik/mintmatter/main/gallery/output/slide_targets.png)

*See dark `obsidian` slides in the [gallery](gallery/README.md#slides-and-dark-talks).*

---

## Panel kinds, by the question they answer

39 domain kinds; run `mintmatter kinds` to list them and `mintmatter schema xrd` for any kind's full argument schema and runnable example. `mintfig`'s general kinds (`mint.trend`, `mint.compare`, `mint.histogram`, …) mix freely in the same figure.

| Domain | Question | Panel kinds |
| :--- | :--- | :--- |
| **Structure & phase** | Phase purity, in-situ evolution, 3D/2D structure | `xrd`, `pattern_stack`, `operando_contour`, `crystal`, `molecule3d`, `molecule` |
| **Spectroscopy** | Functional groups, oxidation states, local coordination | `spectrum`, `xps`, `xanes`, `exafs` |
| **Electronic & dynamics** | Band gap, phonons, liquid/glass order, diffusion | `band_dos`, `phonon`, `rdf`, `msd` |
| **Thermodynamics** | Stability, phase equilibria, porosity, kinetics | `convex_hull`, `ternary`, `phase_diagram`, `pourbaix`, `isotherm`, `arrhenius` |
| **Electrochemistry & batteries** | Redox, impedance, activity, capacity, fade, rate | `cv`, `nyquist`, `lsv`, `tafel`, `gcd`, `dqdv`, `cycling`, `rate_capability` |
| **Catalysis** | Rate-limiting step and activity trends | `reaction_profile`, `volcano` |
| **Microscopy** | Lattice spacing, elemental maps, interface profiles | `micrograph`, `eds_map`, `line_profile` |
| **Screening & models** | Property trade-offs, parity accuracy, data efficiency | `ashby`, `chem_space`, `periodic_table`, `parity`, `parity_density`, `learning_curve` |

---

## For AI coding agents

The shell loop mirrors the Python and MCP APIs — every command accepts `--json` and exits `0` (ship), `1` (needs fix), or `2` (error):

```bash
mintmatter inspect tests/fixtures/NaCl_CuKa.xy
mintmatter plot tests/fixtures/NaCl.cif tests/fixtures/NaCl_CuKa.xy --journal nature --columns double --takeaway "NaCl has its strongest reflection at 2θ = 31.72°" --out fig.png
mintmatter check fig.png --review review.png
mintmatter edit fig.png --set 'a.zone_axis=[0,0,1]' --journal jacs --columns single --out fig_acs.png
```

1. **`inspect`** reads a file and returns citable `facts`, unstated conditions, `suggested_kind`, and a ready call without drawing anything.
2. **`plot`** (Python `mm.figure`, MCP `matter_figure`) builds and audits the figure, returning `ship`, `issues` (with `blocks_ship` and `fix_hint`), `facts`, `alt_text`, `caption`, and `spec`.
3. **`check`** (MCP `matter_check`) audits a saved figure (`.png`/`.json`) or runs a `.py`/`.ipynb` script in a subprocess (`--review OUT` draws the reviewer sheet; `--fixed` adds the repaired copy).
4. **`edit`** (Python `mm.edit`, MCP `matter_edit`) re-renders from the embedded spec with new view angles, journal, column width, mode, takeaway, or patched panel arguments.

Integrations for coding agents:

- **MCP Server (`mintfig mcp`):** Installing `mintmatter` registers `matter_inspect`, `matter_figure`, `matter_check`, and `matter_edit` into `mintfig mcp` via the `mintfig.mcp` entry point (`uvx --from mintmatter mintfig mcp`), alongside `mintfig`'s tools and interactive `ui://mintfig/figure` App view. *Note: `matter_check` on a `.py` or `.ipynb` file executes it in a subprocess with a timeout and your user permissions — it is not a sandbox.*
- **Claude Code Plugin:** `claude plugin install mintmatter --marketplace https://github.com/blaiszik/mintmatter.git` (or `/plugin marketplace add blaiszik/mintmatter` then `/plugin install mintmatter@mintmatter`).
- **Gemini CLI Extension:** Ships `gemini-extension.json`, [`GEMINI.md`](GEMINI.md), and the `uvx --from mintmatter mintfig mcp` server configuration.
- **Agent Skill & Context:** Full agent rules and tool guidance live in [`skills/mintmatter/SKILL.md`](skills/mintmatter/SKILL.md) and [`llms.txt`](llms.txt).

---

## Measured on `matter-bench`

On the synthetic `matter-bench` corpus ([full report](evals/matter_bench/REPORT.md)):

- **Direct claims** written in the quantity's own words (*"Rwp of X is 4.2%"*): **265 of 265** wrong numbers caught across 38 panel kinds, with **0** false mismatches on true numbers.
- **Paraphrased claims** written as a researcher would reword them: **82 of 114 (72%)** wrong numbers caught across 37 kinds, with **0** false mismatches.

*Caveat: the corpus and the rules were authored together, so treat these numbers as a regression baseline rather than in-the-wild rates. Any number the checker cannot bind is reported as `claim_number_unverified`, never as passed.*

---

## Limitations, contracts & license

- **Synthetic gallery data:** Gallery figures are generated with fixed seeds from stated parameters unless a plate names a published structure. They demonstrate layout and verify that computed facts recover generating values; they are not measurements.
- **No new science:** No Rietveld or Pawley refinement, DFT, peak fitting, or equivalent-circuit fitting. `mintmatter` computes only what follows directly from the data given and labels user-supplied values as `supplied` beside computed facts.
- **No assumed conditions:** An unstated wavelength, pixel size, reference electrode, or scan rate is never invented — the panel reports it missing or refuses.
- **Not supported:** Interactive 3D viewers or animations, space-group derivation (the file's space group is reported), and plotting outside Python.

Design contracts live in [`CONTRACTS.md`](CONTRACTS.md); release history is in [`CHANGELOG.md`](CHANGELOG.md). MIT licensed — see [`LICENSE`](LICENSE).
