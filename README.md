# mintmatter

Materials and chemistry figures that carry their own checked numbers, built on
[mintfig](https://github.com/blaiszik/mintfig). Hand it a CIF, a diffraction pattern, a spectrum, a cycling file or
arrays, and it draws the panel at a journal's exact column width, computes the facts the panel
shows (cell volume, the strongest reflection and its d-spacing, Rwp, Rct, Tafel slopes, capacity
retention, parity errors ...), checks the headline sentence against those facts, and audits the
figure the way a reviewer would. Every figure is also a JSON spec, so it can be re-targeted or
edited later without the data.

It is written for two readers: a scientist who wants a journal figure without fighting
Matplotlib, and an agent that must not state a number the data do not support.

All commands and code below run as written from the repository root against the files in
`tests/fixtures/` (a test executes them). The printed output is the real output.

## From two files to a checked figure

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

`nacl.png` is an exact 183 mm Nature double-column figure whose PNG carries its spec. The same
loop on a refined pattern, with every number derived from the two files:

![Plate B: NaCl structure from its CIF beside a profile fit of its pattern](gallery/output/plate_b_explain.png)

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

## The loop for agents: inspect → figure → check → edit

```bash
mintmatter inspect tests/fixtures/NaCl_CuKa.xy
mintmatter plot tests/fixtures/NaCl.cif tests/fixtures/NaCl_CuKa.xy --journal nature --columns double --takeaway "NaCl has its strongest reflection at 2θ = 31.72°" --out fig.png
mintmatter check fig.png --review review.png
mintmatter edit fig.png --set 'a.zone_axis=[0,0,1]' --journal jacs --columns single --out fig_acs.png
```

1. **inspect** reads a file and lists the numbers it holds as sentences an agent can quote,
   what the file does not state (a missing wavelength or reference electrode), the suggested
   panel kind and a ready call. Nothing is drawn.
2. **plot** (Python `mm.figure`, MCP `matter_figure`) builds and checks the figure and returns
   `ship`, `issues` (each with `blocks_ship` and a `fix_hint`), `facts`, `alt_text`, `caption`
   and the `spec`.
3. **check** rebuilds a saved figure and audits it again; `--review OUT` also draws the
   reviewer sheet and `--fixed` makes it a before/after. Given a `.py` script or `.ipynb`
   notebook, `check` executes it in a subprocess (with your permissions: not a sandbox).
4. **edit** (Python `mm.edit`, MCP `matter_edit`) re-renders from the spec with changes: a new
   view, journal, width, mode, takeaway, or one panel's arguments patched.

Every command takes `--json`; exit codes are `0` ship, `1` fix, `2` error. Installing
mintmatter adds the four tools `matter_inspect`, `matter_figure`, `matter_check` and
`matter_edit` to `mintfig mcp`. The agent instructions are in
[`skills/mintmatter/SKILL.md`](skills/mintmatter/SKILL.md) and [`llms.txt`](llms.txt).

A number the audit cannot tie to a fact is reported as `claim_number_unverified`, not as
passed: check it by hand against `facts` before you repeat it.

## The audit and the reviewer sheet

`mm.check_matter` audits any Matplotlib figure, yours or a colleague's: mintmatter panels from
the data they carry, other axes from their labels, text and artists. `mm.review` draws each
finding on the figure, and `mm.fix` applies the presentation fixes that need no knowledge the
figure lacks (axis direction, square parity axes, equal Nyquist axes, rainbow colour maps); it
never touches the data.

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

![A reviewer sheet: findings pinned to a submitted figure, before and after mm.fix](gallery/output/plate_c_reviewer.png)

Each finding carries the rule, its tier (`data` for mintmatter panels, `heuristic` for other
axes), the basis it rests on, a `fix_hint` and, where the rule knows it, `where` (the axis,
colour bar, image or text it concerns, or the panels a cross-panel rule compared). The rules
and their bases: `mm.rule_table()`.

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

- `mode="explain"` (default): headline, panel headers and source line, for chat, slides and
  review.
- `mode="manuscript"` (needs `journal=`): white ground, panel tags in the journal's style, no
  headline; the takeaway, panel titles, measure lines and source move into the drafted legend
  (`ms.caption`). `ms.bundle("out/")` writes PDF, SVG, preview, caption and the spec.

| Journal (`journal=`) | Aliases | Single / double column | Body text | Spec checked |
| :--- | :--- | :--- | :--- | :--- |
| `nature` | `nature_materials`, `nature_energy`, `nature_catalysis` | 89 / 183 mm | 6.5 pt | 2026-11-23 |
| `science` | | 57 / 121 mm | 7 pt | 2026-11-29 |
| `acs` | `jacs`, `chem_mater`, `acs_nano` | 84.6 / 177.8 mm | 7 pt | 2026-11-29 |
| `wiley` | `adv_mater`, `angew`, `am` | 85 / 178 mm | 10 pt | 2026-11-29 |
| `rsc` | `ees`, `chem_sci` | 83 / 171 mm | 7 pt | 2026-11-29 |
| `aps` | `prb`, `prl` | 85.7 / 179.3 mm | 9 pt | 2026-11-29 |

The dates are when each spec was last compared with the publisher's figure guidelines
(`mintfig.specs.JOURNALS[...].last_verified`, with the source URL beside it). Guidelines change:
check the current ones before submission. mintfig's other targets (`cell`, `pnas` ...) work too.
With no journal, `width=` takes a mintfig screen width (`"chat"`, `"slide"`, millimetres).

## Slides

A slide is a target like a journal: `journal="slide_16x9"` (aliases `16x9`, `16:9`,
`widescreen`; a 13.333 × 7.5 in slide) or `"slide_4x3"` (`4x3`, `4:3`, `standard`; 10 × 7.5 in).
`columns=` names the region the figure fills. Most slide figures sit beside or above text, so
the default region is `two_thirds` (`double` means `two_thirds`, `single` means `half`);
`full` is used only when named.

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

Regions are computed from the slide: 4% side margins, 3% gutters. A figure under the slide's
title band (20% of the height) may be 141.0 mm tall; an explain-mode figure, whose headline is
the slide's title, may use 167.6 mm (the height less 6% margins). Pixels are at 1x (a 1920 px
16:9 slide, 1440 px 4:3); PNGs save at 2x. `mm.slide_regions("16:9")` returns all of it.
Type is 18 pt body and 16 pt ticks (never under 14 pt), data lines about 2.5 pt and axes
1.25 pt: house defaults for reading from the back of a room, not a published standard.

- `mode="manuscript"` gives the title-less figure for a slide with a title: `.title` is the
  takeaway, `.notes` the caption, raw material for speaker notes. `mode="explain"` keeps the
  headline inside the image. `style="obsidian"` is the dark version; the default is white.
- The ship gate adds, on a slide: a figure taller than its limit is `matter_slide_overflow`
  (blocking; text is never shrunk to fit), a stroke under 0.75 pt blocks, and more than three
  panels is a `matter_slide_many_panels` warning.
- Not yet: title and notes as separate slide objects, fit-to-box layout (most panels are taller
  than a slide at this type size and are compressed to the limit, so an explain figure fills
  the slide's height), builds, and PowerPoint export.

![Slide targets: real figures placed in each region of 16:9 and 4:3 slides](gallery/output/slide_targets.png)

## Panel kinds, by the question they answer

39 kinds; `mintmatter kinds` lists them, `mintmatter schema xrd` gives every argument of one
with an example that builds. Several take a file or a reader's dataset as the first argument.

- **Structure and phase.** Is it phase pure, does the refinement fit: `xrd`. How do patterns
  change with temperature, time or charge: `pattern_stack`, `operando_contour`. What is the
  structure, the coordination, the view down an axis: `crystal`, `molecule3d`, `molecule`.
- **Spectroscopy.** Bands and functional groups: `spectrum`. Chemical states: `xps`. Oxidation
  state and edge position: `xanes`. Neighbours and distances: `exafs`.
- **Electronic structure and dynamics.** Metal or gap: `band_dos`. Dynamical stability:
  `phonon`. Liquid and glass structure: `rdf`. Diffusion: `msd`.
- **Thermodynamics.** Stability: `convex_hull`, `ternary`, `phase_diagram`, `pourbaix`.
  Porosity and uptake: `isotherm`. Activation energy: `arrhenius`.
- **Electrochemistry and batteries.** Redox and reversibility: `cv`. Resistances: `nyquist`.
  Activity: `lsv`, `tafel`. Capacity and hysteresis: `gcd`, `dqdv`. Fade and rate: `cycling`,
  `rate_capability`.
- **Catalysis.** The limiting step: `reaction_profile`. The best catalyst: `volcano`.
- **Microscopy.** Microstructure and lattice spacing: `micrograph`. Where each element is:
  `eds_map`, `line_profile`.
- **Screening and models.** Trade-offs: `ashby`, `chem_space`, `periodic_table`. Model
  accuracy: `parity`, `parity_density`. Data efficiency: `learning_curve`.

mintfig's own kinds (`mint.trend`, `mint.compare`, `mint.histogram` ...) mix freely with these
in one figure.

## Install

```bash
pip install mintmatter
```

The core needs only mintfig, Matplotlib, NumPy and Pillow; the readers above are built in.
`pip install "mintmatter[io]"` adds pymatgen, ASE, RDKit and RosettaSciIO, for
`mm.from_pymatgen`, `mm.from_ase` and microscope formats.

## Limits

- **The gallery data are synthetic** (generated with fixed seeds from stated parameters), except
  where a plate names a published structure. They show what the figures look like and that the
  computed facts recover the generating values; they are not measurements.
- **Claim checking is measured on a synthetic corpus.** On the matter-bench corpus
  ([report](evals/matter_bench/REPORT.md)) a wrong number written in the quantity's own words
  ("Rwp of X is 4.2%") was caught in 265 of 265 cases (38 kinds); written as a person would paraphrase it,
  in 82 of 114 (72%, 37 kinds), with no false mismatch on the right numbers. The corpus and the rules were
  written together, so read these as a regression baseline, not as rates on figures in the wild.
  Everything not caught is reported unverified, never passed.
- **No new science.** No Rietveld or Pawley refinement, DFT, peak or equivalent-circuit
  fitting: mintmatter computes only what follows directly from the data it is given, and keeps
  values you supply as `supplied` beside the computed ones.
- **No assumed conditions.** A wavelength, pixel size, reference electrode or scan rate that
  is not given is not invented: the panel says so or refuses.
- **Not supported:** interactive 3D viewers and animations, space-group derivation (the file's
  is reported), and plotting outside Python.
