# mintmatter gallery

Every plate here is built by a script in this directory, at the exact width it names, with
every number in its headline and titles formatted in from the panels' computed facts, and
audited with `mm.check_matter` (`ship: True` in every mode listed). All data are synthetic
(seeded, from stated parameters) unless a plate names a published structure; each plate's
source line says which. Run the commands from the repository root.

| Jump to | What's shown | Featured inline |
| :--- | :--- | :--- |
| [One spec, three surfaces](#one-spec-three-surfaces) | Manuscript, explain chat, and 16:9 dark slide from one saved JSON spec | Plate A |
| [Explain mode](#explain-mode) | Headline, panel headers, and source line across journal and chat widths | Plates 01, D, H, 08 |
| [Manuscript mode](#manuscript-mode) | White ground, publisher tag styles (`a`, `(a)`, `A`), and cross-journal width scaling | Plates E, G, F, 09 |
| [Slides and dark talks](#slides-and-dark-talks) | 16:9 / 4:3 region layout, 18 pt typography, and `obsidian` presentation slides | Slide targets, Plates A, 07, 13 |
| [Reviewer sheet and prototype rebuilds](#reviewer-sheet-and-prototype-rebuilds) | Automated `mm.review` / `mm.fix` annotations and the 17 rebuilt prototype plates | Plate C, Before & after |
| [pymatviz integration and new panels](#pymatviz-integration-and-new-panels) | MatterViz widget handoff, MD trajectory extraction, split/hist/scatter periodic tables, `chem_pot`, `brillouin_zone`, `cumulative_error`, `spacegroup_bar`, and Plotly reviewer sheets | Plates I, J, K |
| [Field notes and big pictures](#field-notes-and-big-pictures) | OMol25 and OPoly26 specimens in clay, the solar spectrum, and the chart of nuclides | Plates R, S |
| [Physics & astrophysics](#physics--astrophysics) | Pure-Python FITS cutouts, transit light curves, redshifted spectra, Gaia CMDs, Mollweide sky maps, ARPES + MDC/EDC, M(H) hysteresis, HEP mass+pull histograms, 3D Bloch spheres, and MCMC corner plots | Plates N, O |
| [Full plate index](#full-plate-index) | Complete reference tables, exact mm dimensions, and commands for all plates | Plates A–K, N, O, R, S & 01–17 |

---

## One spec, three surfaces

One saved JSON spec retargeted by `mm.edit` — without resending the data — into a Nature single-column manuscript figure (`89.0 × 87.4 mm`), a chat explain figure (`140.0 × 100.1 mm`), and a 16:9 `two_thirds` `obsidian` slide (`204.3 × 100.2 mm`):

![Plate A: one saved spec rendered as a Nature manuscript, a chat explain figure, and a 16:9 obsidian slide](output/plate_a_sheet.png)

Standalone renders: [manuscript](output/plate_a_manuscript.png) · [explain](output/plate_a_explain.png) · [slide](output/plate_a_slide.png) · script: [`plate_a_three_surfaces.py`](plate_a_three_surfaces.py)

---

## Explain mode

`mode="explain"` (the default) places the checked takeaway in the headline, keeps panel headers and source lines inside the image, and renders at either a journal's column width or a screen width (`width="chat"`).

### Halide perovskite characterisation — Nature double (183.0 × 155.9 mm)

3D crystal octahedra, `[001]` lattice image with FFT caliper, model band structure with projected DOS, and Cu Kα1 powder diffraction in one figure; direct gap and Rwp are computed from the data.
See also: [manuscript twin](output/showcase/01_nature_perovskite_manuscript.png) · [`showcase/p01_perovskite.py`](showcase/p01_perovskite.py)

![Plate 01: halide perovskite structure, lattice image, bands with pDOS, and XRD in explain mode](output/showcase/01_nature_perovskite.png)

### MLIP benchmark — Nature double (183.0 × 153.0 mm)

25k energy and 240k force parity density plots, learning curves, periodic-table force MAE, and DFT vs. MLIP phonon dispersion; every stated number is a computed fact.
See also: [manuscript twin](output/plate_d_manuscript.png) · [`plate_d_mlip_benchmark.py`](plate_d_mlip_benchmark.py)

![Plate D: MLIP benchmark in Nature double-column explain mode](output/plate_d_explain.png)

### Autonomous-lab round report — Chat width (140.0 × 129.0 mm)

Ternary composition search and binary convex hull formatted for an agent chat update, with every claim checked against the sampled measurements.
See also: [Wiley manuscript twin](output/plate_h_campaign_manuscript.png) · [`plate_h_campaign.py`](plate_h_campaign.py)

![Plate H: autonomous-lab round report in chat explain mode](output/plate_h_campaign.png)

### Elemental bulk modulus — RSC double (171.0 × 110.0 mm)

Periodic-table heat map across 72 elements with computed extremes highlighted.
See also: [manuscript twin](output/showcase/08_rsc_periodic_table_manuscript.png) · [`showcase/p08_periodic.py`](showcase/p08_periodic.py)

![Plate 08: periodic-table heat map of elemental bulk modulus in RSC explain mode](output/showcase/08_rsc_periodic_table.png)

More explain-mode plates — including [Plate B (CIF + XRD profile fit)](output/plate_b_explain.png), [ACS catalysis](output/showcase/02_acs_catalysis.png), [XPS + MLIP](output/showcase/04_science_xps_mlip.png), [MOF-5 isotherm](output/showcase/10_nature_mof5.png), [operando map](output/showcase/14_nature_operando.png), [twisted moiré](output/showcase/15_science_moire.png), and [Ashby/Pareto](output/showcase/16_wiley_ashby_pareto.png) — are linked in the [Full plate index](#full-plate-index).

---

## Manuscript mode

`mode="manuscript"` sets a pure white ground, removes the headline and source line onto the drafted caption (`ms.caption`), and enforces each publisher's exact column width, minimum body font, and panel tag convention (`a` for Nature, `(a)` for ACS/APS, `A` for Science).

### Battery cell lifecycle — Nature Energy double (183.0 × 118.0 mm, `a–e` tags)

Galvanostatic charge/discharge, `dQ/dV`, cycling retention with Coulombic efficiency, rate capability, and EIS Nyquist derived from one BioLogic cell model.
See also: [explain twin](output/plate_e_explain.png) · [`plate_e_battery_life.py`](plate_e_battery_life.py)

![Plate E: five-panel battery cell lifecycle in Nature Energy manuscript mode](output/plate_e_manuscript.png)

### Operando FeN₄ catalysis — ACS / JACS double (177.8 × 125.0 mm, `(a)–(d)` tags)

Fe K-edge XANES, EXAFS R-space fit, 3D active site, and ORR free-energy profile from one FeN₄ model, formatted to ACS typography and parenthesized tags.
See also: [explain twin](output/plate_g_operando.png) · [`plate_g_operando.py`](plate_g_operando.py)

![Plate G: operando FeN4 catalysis in ACS manuscript mode](output/plate_g_operando_manuscript.png)

### STEM microscopy and EDS — Science double (121.0 × 121.7 mm, `A–D` tags)

Calibrated STEM lattice image with FFT inset, RGB EDS elemental map, interface line profile, and particle edge-length distribution, formatted with Science's uppercase tags.
See also: [explain twin](output/plate_f_microscopy.png) · [`plate_f_microscopy.py`](plate_f_microscopy.py)

![Plate F: STEM microscopy, EDS map, line profile, and particle distribution in Science manuscript mode](output/plate_f_microscopy_manuscript.png)

### One pair of panels across four journals — Nature, ACS, Science, APS

The exact same XPS and XRD panels built at 183.0 mm (Nature, 6.5 pt), 177.8 mm (ACS, 7 pt), 184.0 mm (Science, 7 pt), and 179.3 mm (APS, 9 pt), drawn to one scale.
See also: [explain sheet](output/showcase/09_journal_transform.png) · [`showcase/p09_journals.py`](showcase/p09_journals.py)

![Plate 09: one pair of panels in manuscript mode across Nature, ACS, Science, and APS at true relative widths](output/showcase/09_journal_transform_manuscript.png)

---

## Slides and dark talks

`journal="slide_16x9"` and `"slide_4x3"` target real presentation regions (`two_thirds`, `half`, `third`, `full`) with 18 pt body / 16 pt tick typography and heavier strokes; `style="obsidian"` builds dark talk slides.

### 16:9 and 4:3 slide regions to scale

Real figures placed on mock 16:9 and 4:3 slides drawn to one scale (outline, title band with the takeaway as slide title, margins): `two_thirds` beside text, `half` beside text, two `half` figures, `third` beside `two_thirds`, a 4:3 `two_thirds`, and `full`. The same CV panel at Nature single-column size sits below at the same scale to show the heavier type and strokes.

![Slide targets: figures in each region of 16:9 and 4:3 slides](output/slide_targets.png)

```
.venv/bin/python gallery/slide_targets.py
```

### Layered LiCoO₂ and operando XRD — 16:9 `two_thirds`, `obsidian` (204.3 × 100.2 mm)

Title-less slide figure (`mode="manuscript"`, `style="obsidian"`) retargeted directly from Plate A's JSON spec for a widescreen slide with its own title band.
Script: [`plate_a_three_surfaces.py`](plate_a_three_surfaces.py)

![Plate A slide: LiCoO2 structure and operando XRD contour on a dark 16:9 slide](output/plate_a_slide.png)

### Halide perovskite octahedra and bands — Dark slide (`obsidian`, 240.0 × 109.9 mm)

Plate 01's 3D PbI₆ octahedra and direct 1.73 eV band structure with pDOS adapted for a dark talk slide.
Script: [`showcase/p07_dark_slide.py`](showcase/p07_dark_slide.py)

![Plate 07: halide perovskite 3D structure and band structure on an obsidian slide](output/showcase/07_obsidian_slide.png)

### Three 3D structures — Dark slide (`obsidian`, 240.0 × 115.0 mm)

MOF-5 cage with pore sphere, `[Ru(bpy)₃]²⁺` coordination complex, and `C₆₀` fullerene on a dark slide.
Script: [`showcase/p13_dark_triptych.py`](showcase/p13_dark_triptych.py)

![Plate 13: three 3D molecular and framework structures on an obsidian slide](output/showcase/13_obsidian_triptych.png)

---

## Reviewer sheet and prototype rebuilds

### Domain audit and repair — `mm.review` and `mm.fix` (Science full, 183.9 × 205.1 mm)

Domain audit findings pinned directly onto a typical submitted Matplotlib figure, alongside the automatically repaired copy (`mm.fix` repairs presentation defects without touching the data).
Script: [`plate_c_reviewer.py`](plate_c_reviewer.py)

![Plate C: reviewer sheet showing findings pinned to a submitted figure before and after mm.fix](output/plate_c_reviewer.png)

### Before and after: the 17 prototype plates, rebuilt

The prototype's 17 plates (`prototypes/mintmatter/output/`, frozen) were all 240 mm wide while their headers printed a journal width ("183 MM", "178 MM" ...), their headline numbers were typed, and several panels were wrong. The rebuilds are true at the width they name.

<details>
<summary>View the full 17-plate before/after contact sheet (<code>output/showcase/before_after.png</code>)</summary>

![The 17 prototype plates beside their rebuilds, at true relative size](output/showcase/before_after.png)

</details>

```
.venv/bin/python gallery/showcase.py              # all plates and both sheets (~30 s)
.venv/bin/python gallery/showcase.py --plate 01   # one plate (03 builds 03a and 03b)
.venv/bin/python gallery/showcase.py --sheets     # redraw before_after.png only
```

---

## pymatviz integration and new panels

Zero-dependency bidirectional adapters (`mm.from_pymatviz` / `mm.to_pymatviz_payload`), five publication-grade panels inspired by `pymatviz` (`periodic_table` split/histogram/scatter modes, `chem_pot`, `brillouin_zone`, `cumulative_error`, `spacegroup_bar`), and automated `mm.review` / `mm.fix` sheets for Plotly figures.

### MatterViz widgets to a ship-gated plate — Nature double (183.0 × 143.0 mm)

Four duck-typed `pymatviz` widgets (`StructureWidget`, `ConvexHullWidget`, `XrdWidget`, and `PeriodicTableWidget`) compiled via `mm.from_pymatviz(...)` into one checked publication plate with zero optional dependencies.
See also: [manuscript twin](output/plate_i_pymatviz_manuscript.png) · [`plate_i_pymatviz_widgets.py`](plate_i_pymatviz_widgets.py)

![Plate I: four pymatviz widgets compiled into a Nature double-column explain plate](output/plate_i_pymatviz_explain.png)

### Single `TrajectoryWidget` to crystal, RDF, and MSD — Nature double (183.0 × 84.2 mm)

One 45-frame periodic Li–S MD `TrajectoryWidget` unpacked via `mode="structure"`, `mode="rdf"`, and `mode="msd"` into a 2×2×2 supercell view, first-shell `g(r)` (`r = 2.08 Å`, `CN = 6.0`), and PBC-unwrapped Li diffusion.
Script: [`plate_i_pymatviz_widgets.py`](plate_i_pymatviz_widgets.py)

![Plate I trajectory: single TrajectoryWidget rendered as crystal structure, Li-S g(r), and unwrapped Li MSD](output/plate_i_trajectory_md.png)

### 3D `StructureWidget` camera handoff — Nature double (183.0 × 77.7 mm)

Exact `[001]` and `[111]` orientations of rock-salt MgO carried directly from `StructureWidget.camera_position` (`[0, 0, 12]` vs `[10, 10, 10]`) and round-tripped via `mm.to_pymatviz_payload`.
Script: [`plate_i_pymatviz_widgets.py`](plate_i_pymatviz_widgets.py)

![Plate I camera handoff: exact [001] and [111] views of MgO from StructureWidget camera vectors](output/plate_i_camera_handoff.png)

### Split-tile, histogram, and scatter periodic tables — Nature double (183.0 × 151.0 mm; 183.0 × 83.8 mm)

2-way diagonal split (DFT vs MLIP bulk modulus) and 4-way quadrant split (four MLIPs' formation-energy MAE), plus shared-axis histogram-in-tile (`tile_mode="hist"`) and parity scatter-in-tile (`tile_mode="scatter"`, `parity_line=True`) periodic tables.
Script: [`plate_j_pymatviz_panels.py`](plate_j_pymatviz_panels.py)

![Plate J splits: 2-way diagonal and 4-way quadrant split-tile periodic tables](output/plate_j_ptable_splits.png)

![Plate J histograms: histogram-in-tile periodic table of elemental formation-energy distributions](output/plate_j_ptable_hists.png)

![Plate J scatter: scatter-in-tile periodic table of per-element MLIP vs DFT parity](output/plate_j_ptable_scatter.png)

### Chemical potential domains and Brillouin zone — Nature double (183.0 × 84.0 mm) & `obsidian` slide (240.0 × 104.9 mm)

2D Li–Co–O chemical potential stability diagram (`matter.chem_pot`) paired with the pure-NumPy 14-face FCC Si first Brillouin zone (`matter.brillouin_zone`, showing `b₁`, `b₂`, `b₃` and the `Γ–X–W–K–Γ–L` path) in both Nature double light and `obsidian` slide dark themes.
Script: [`plate_j_pymatviz_panels.py`](plate_j_pymatviz_panels.py)

![Plate J chem_pot and BZ light: Li-Co-O chemical potential diagram and FCC Si first Brillouin zone](output/plate_j_chem_pot_bz.png)

![Plate J chem_pot and BZ dark: obsidian slide theme of Li-Co-O chemical potential diagram and FCC Si Brillouin zone](output/plate_j_chem_pot_bz_dark.png)

### Cumulative error ECDF and 7-system spacegroup bar — Nature double (183.0 × 80.3 mm)

Four-model Matbench-style cumulative error ECDF (`matter.cumulative_error` with a 43 meV/atom / 1 kcal/mol threshold) alongside a 1,000-structure 7-crystal-system symmetry bar chart (`matter.spacegroup_bar`).
Script: [`plate_j_pymatviz_panels.py`](plate_j_pymatviz_panels.py)

![Plate J cumulative error and spacegroup bar: four MLIPs' ECDF and 7-crystal-system symmetry distribution](output/plate_j_cumulative_spacegroup.png)

### Plotly reviewer sheets (`mm.review` and `mm.fix`) — Science full (184.0 × 164.8 mm; 184.0 × 138.3 mm)

Before/after audit and automated repair of duck-typed `pymatviz`-style Plotly figures without importing `plotly` or `kaleido`: `mm.fix` replaces `Jet` with `Viridis` and squares non-square parity axes on a deep copy while pinning missing units, wavelengths, and sample counts for a person.
Script: [`plate_k_plotly_review.py`](plate_k_plotly_review.py)

![Plate K parity review: before and after mm.review/mm.fix on a Plotly MLIP parity plot](output/plate_k_plotly_parity_review.png)

![Plate K multi-subplot review: targeted repair of subplot 1 while pinning subplot 0 missing wavelength](output/plate_k_plotly_multi_review.png)

---

## Field notes and big pictures

Posters made with `mint.poster` and three new kinds: `mm.specimens` (many structures, one scale),
`mm.spectrum_strip` and `mm.nuclides`. The data are real and vendored in
[`data/iconic/`](data/iconic/) with a manifest of sources, licences, hashes and dates.

### Plate R — field notes from OMol25 and OPoly26

`style="fieldnotes"` with `render_style="clay"`: matte grey atoms, and colour only for the ones that matter.
Structures and counts come from ColabFit's open copies of the two datasets: a random sample of 5,600
OMol25 molecules, and the first 12,000 rows of OPoly26's validation split.

| | |
| :---: | :---: |
| <img src="output/plate_r_field_notes/r1_metal_cages.png" width="400" alt="Twelve metals in OMol25, each in its own cage"><br>Twelve metals in OMol25, each in its own cage | <img src="output/plate_r_field_notes/r2_elements.png" width="400" alt="82 elements met by a 5,600-molecule sample of OMol25"><br>82 elements met by a 5,600-molecule sample of OMol25 |
| <img src="output/plate_r_field_notes/r3_held_by_oxygen.png" width="400" alt="Sodium, potassium and calcium ions in OPoly26"><br>Sodium, potassium and calcium ions in OPoly26 | <img src="output/plate_r_field_notes/r4_six_polymers.png" width="400" alt="Six pieces of soft matter from OPoly26"><br>Six pieces of soft matter from OPoly26 |
| <img src="output/plate_r_field_notes/r5_sulfur_chain.png" width="400" alt="One 6 nm polymer chain, lined with sulfur"><br>One 6 nm polymer chain, lined with sulfur |  |

Script: [`plate_r_field_notes.py`](plate_r_field_notes.py)

### Plate S — sunlight and nuclei

| | |
| :---: | :---: |
| <img src="output/plate_s_sun_and_nuclei/s1_missing_colours.png" width="400" alt="The solar spectrum, folded into 10 nm rows"><br>The solar spectrum, folded into 10 nm rows | <img src="output/plate_s_sun_and_nuclei/s2_valley_of_stability.png" width="400" alt="3,340 nuclides coloured by half-life"><br>3,340 nuclides coloured by half-life |

Script: [`plate_s_sun_and_nuclei.py`](plate_s_sun_and_nuclei.py)

---

## Physics & astrophysics

Ten physical-science panels (`cutout`, `light_curve`, `astro_spectrum`, `hr_diagram`, `sky_map`, `arpes`, `hysteresis`, `hist_ratio`, `bloch`, `corner`), a zero-dependency pure-Python FITS reader (`mm.read` / `mm.read_fits`), ten domain audit rules (`rules/astro.py`, `rules/physics.py`), and verified `aas` (`apj`/`aj`/`apjl`), `mnras`, `aip` (`apl`/`jap`/`jcp`), and `aps` (`prl`/`prb`/`prx`/`pra`–`rmp`) journal presets.

### Multi-wavelength astrophysics — ApJ double (178.0 × 182.3 mm) & 16:9 obsidian slide

Each panel carries a one-line finding computed from its own data. Two panels are real data, vendored with a manifest in [`data/astro/`](data/astro/): the TESS transit of WASP-18 b with a fitted limb-darkened model and residuals, and the Gaia DR3 colour–magnitude diagram of M67 with PARSEC isochrones (the best-fitting age in accent). The FITS cutout (round-tripped via `mm.read`: `asinh` stretch, 5" scale bar, beam ellipse, N/E compass) and the redshifted ($z = 0.12$) emission-line spectrum are synthetic and labelled so. The dark 16:9 slide is a log-density Mollweide map of 25,000 random Gaia DR3 sources in Galactic coordinates.
See also: [ApJ manuscript twin](output/plate_n_astrophysics/plate_n_apj_manuscript.png) · [caption](output/plate_n_astrophysics/caption.txt) · [`plate_n_astrophysics.py`](plate_n_astrophysics.py)

![Plate N: four-panel ApJ astrophysics plate from a FITS cutout, transit light curve, emission spectrum, and Gaia CMD](output/plate_n_astrophysics/plate_n_apj_explain.png)

![Plate N dark slide: 16:9 obsidian Mollweide density map of Gaia DR3 sources concentrated on the Galactic plane](output/plate_n_astrophysics/plate_n_skymap_dark.png)

### Condensed-matter, HEP, quantum & Bayesian physics — PRL double (179.3 × 210.0 mm) & dark MCMC corner figure

Surface-state ARPES dispersion with MDC/EDC marginals, ferromagnetic $M(H)$ hysteresis loop ($H_c$, $M_r$ computed), diphoton invariant-mass stacked histogram with Garwood Poisson errors and $(D - M)/\sigma$ pull panel ($\chi^2/\text{ndf}$ computed), and a 3D damped single-qubit Bloch sphere trajectory (final Bloch-vector length $|\mathbf{r}|$ computed), paired with a dark `obsidian` cosmological MCMC corner plot ($H_0, \Omega_m, \sigma_8$) with square cells. Each panel title states its finding from computed facts; all data here are fixed-seed synthetic and the source line says so.
See also: [PRL manuscript twin](output/plate_o_physics/plate_o_prl_manuscript.png) · [caption](output/plate_o_physics/caption.txt) · [`plate_o_physics.py`](plate_o_physics.py)

![Plate O: four-panel PRL physics plate covering ARPES, M(H) hysteresis, HEP diphoton pulls, and 3D Bloch sphere](output/plate_o_physics/plate_o_prl_explain.png)

![Plate O dark figure: obsidian cosmological MCMC corner plot with square cells](output/plate_o_physics/plate_o_corner_obsidian.png)

---

## Full plate index

### The library plates (A–K, N, O, R, S)

Each is its own script and writes into `output/`. Widths are the journal's column preset;
heights are those of the current files.

| Plate | Image | Journal, columns | Size (mm) | What it demonstrates | Command |
| :--- | :--- | :--- | :--- | :--- | :--- |
| A | [sheet](output/plate_a_sheet.png), [manuscript](output/plate_a_manuscript.png), [explain](output/plate_a_explain.png), [slide](output/plate_a_slide.png) | Nature single; screen chat; `slide_16x9` `two_thirds`, `obsidian` | 89.0 × 87.4; 140.0 × 100.1; 204.3 × 100.2 | One saved spec retargeted by `mm.edit` to a chat reply and a slide figure (drawn in a mock slide with its title band and a text block), no data resent | `.venv/bin/python gallery/plate_a_three_surfaces.py` |
| B | [explain](output/plate_b_explain.png), [manuscript](output/plate_b_manuscript.png) | Nature, double | 183.0 × 142.6; 183.0 × 116.5 | File to figure: a CIF and a pattern, every number derived from the two files | `.venv/bin/python gallery/plate_b_file_to_figure.py` |
| C | [reviewer sheet](output/plate_c_reviewer.png) | Science, full | 183.9 × 205.1 | `mm.review` and `mm.fix` on a typical submitted figure | `.venv/bin/python gallery/plate_c_reviewer.py` |
| D | [explain](output/plate_d_explain.png), [manuscript](output/plate_d_manuscript.png) | Nature, double | 183.0 × 153.0; 183.0 × 121.1 | An MLIP benchmark whose every stated number is a computed fact | `.venv/bin/python gallery/plate_d_mlip_benchmark.py` |
| E | [explain](output/plate_e_explain.png), [manuscript](output/plate_e_manuscript.png) | Nature (Energy), double | 183.0 × 157.7; 183.0 × 118.0 | One battery cell model, five panels that agree, read from a BioLogic file | `.venv/bin/python gallery/plate_e_battery_life.py` |
| F | [explain](output/plate_f_microscopy.png), [manuscript](output/plate_f_microscopy_manuscript.png) | Science, double | 121.0 × 170.1; 121.0 × 121.7 | Microscopy calibrated from the TIFF, d-spacing checked against the CIF | `.venv/bin/python gallery/plate_f_microscopy.py` |
| G | [explain](output/plate_g_operando.png), [manuscript](output/plate_g_operando_manuscript.png) | ACS, double | 177.8 × 164.0; 177.8 × 125.0 | One FeN₄ site, four operando techniques that agree | `.venv/bin/python gallery/plate_g_operando.py` |
| H | [chat](output/plate_h_campaign.png), [manuscript](output/plate_h_campaign_manuscript.png) | Wiley, double (chat width for the round report) | 140.0 × 129.0; 178.0 × 168.7 | The round report an autonomous-lab agent sends, its claims checked | `.venv/bin/python gallery/plate_h_campaign.py` |
| I | [explain](output/plate_i_pymatviz_explain.png), [manuscript](output/plate_i_pymatviz_manuscript.png), [trajectory MD](output/plate_i_trajectory_md.png), [camera handoff](output/plate_i_camera_handoff.png) | Nature, double | 183.0 × 143.0; 183.0 × 119.5; 183.0 × 84.2; 183.0 × 77.7 | MatterViz widget handoff (`from_pymatviz`), single `TrajectoryWidget` → crystal + RDF + MSD, and 3D `camera_position` `[001]` / `[111]` handoff | `.venv/bin/python gallery/plate_i_pymatviz_widgets.py` |
| J | [splits](output/plate_j_ptable_splits.png), [hists](output/plate_j_ptable_hists.png), [scatter](output/plate_j_ptable_scatter.png), [chem_pot + BZ](output/plate_j_chem_pot_bz.png), [dark slide](output/plate_j_chem_pot_bz_dark.png), [ECDF + spg](output/plate_j_cumulative_spacegroup.png) | Nature, double; screen `slide`, `obsidian` | 183.0 × 151.0; 183.0 × 83.8; 183.0 × 83.8; 183.0 × 84.0; 240.0 × 104.9; 183.0 × 80.3 | Split-tile, histogram, and parity-scatter periodic tables; Li–Co–O `chem_pot` + FCC Si `brillouin_zone` (light & dark); `cumulative_error` + 7-system `spacegroup_bar` | `.venv/bin/python gallery/plate_j_pymatviz_panels.py` |
| K | [parity review](output/plate_k_plotly_parity_review.png), [multi-subplot review](output/plate_k_plotly_multi_review.png) | Science, full | 184.0 × 164.8; 184.0 × 138.3 | Before/after `mm.review(..., fixed=True)` on single-panel and 2-subplot `pymatviz`-style Plotly figures (`Jet` → `Viridis`, 1:1 square parity, targeted subplot repair) | `.venv/bin/python gallery/plate_k_plotly_review.py` |
| N | [ApJ explain](output/plate_n_astrophysics/plate_n_apj_explain.png), [ApJ manuscript](output/plate_n_astrophysics/plate_n_apj_manuscript.png), [dark sky slide](output/plate_n_astrophysics/plate_n_skymap_dark.png) | AAS / ApJ double; `slide_16x9` `full`, `obsidian` | 178.0 × 182.3; 178.0 × 151.4; 311.5 × 167.6 | FITS cutout via `mm.read`, TESS transit `light_curve` with fit and residuals, `astro_spectrum`, Gaia DR3 M67 `hr_diagram` with PARSEC isochrones, and Galactic log-density Mollweide `sky_map` | `.venv/bin/python gallery/plate_n_astrophysics.py` |
| O | [PRL explain](output/plate_o_physics/plate_o_prl_explain.png), [PRL manuscript](output/plate_o_physics/plate_o_prl_manuscript.png), [dark corner figure](output/plate_o_physics/plate_o_corner_obsidian.png) | APS / PRL double; 115 mm, `obsidian` | 179.3 × 210.0; 179.3 × 173.8; 115.0 × 135.0 | `arpes` + MDC/EDC, ferromagnetic `hysteresis`, HEP `hist_ratio` + Garwood errors & pulls, 3D `bloch` sphere, and cosmological MCMC `corner` plot | `.venv/bin/python gallery/plate_o_physics.py` |
| R | [r1](output/plate_r_field_notes/r1_metal_cages.png), [r2](output/plate_r_field_notes/r2_elements.png), [r3](output/plate_r_field_notes/r3_held_by_oxygen.png), [r4](output/plate_r_field_notes/r4_six_polymers.png), [r5](output/plate_r_field_notes/r5_sulfur_chain.png) | Poster | 1600 or 1920 px wide | OMol25 and OPoly26 structures drawn at one scale | `python gallery/plate_r_field_notes.py` |
| S | [s1](output/plate_s_sun_and_nuclei/s1_missing_colours.png), [s2](output/plate_s_sun_and_nuclei/s2_valley_of_stability.png) | Poster | 1600 px wide | A measured solar spectrum and every nuclide in NUBASE2020 | `python gallery/plate_s_sun_and_nuclei.py` |

### The 17 rebuilt showcase plates (01–17)

The plates are modules of `showcase/` (one per plate, `showcase/pNN_*.py`; each module's
docstring lists what it corrected). Each writes `output/showcase/NN_<name>.png` (explain
mode), `NN_<name>_manuscript.png` and `NN_<name>.json` (`ship`, takeaway, sizes in mm,
blocking findings, the structured facts, and the original's claimed and actual width).
Sizes are the built figures' (width × height, mm); the original's actual width is read
from its PNG.

| Plate | Image | Journal, columns | Explain (mm) | Manuscript (mm) | Original: claimed / actual | What it demonstrates |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 01 | [explain](output/showcase/01_nature_perovskite.png), [manuscript](output/showcase/01_nature_perovskite_manuscript.png) | Nature, double | 183.0 × 155.9 | 183.0 × 121.1 | 183 / 240 | Structure, lattice image, bands and XRD in one plate; gap type and Rwp computed (the original's "direct at R" gap was indirect) |
| 02 | [explain](output/showcase/02_acs_catalysis.png), [manuscript](output/showcase/02_acs_catalysis_manuscript.png) | ACS, double | 177.8 × 95.1 | 177.8 × 63.6 | 178 / 240 | Active site, free-energy profile and volcano from one set of free energies, so panels b and c agree |
| 03a | [explain](output/showcase/03a_wiley_phase_stability.png), [manuscript](output/showcase/03a_wiley_phase_stability_manuscript.png) | Wiley, double | 178.0 × 139.9 | 178.0 × 88.3 | 180 / 240 | Wiley's 10 pt type: the 2 × 2 original split in two; hull minimum and ternary join computed |
| 03b | [explain](output/showcase/03b_wiley_electrode_kinetics.png), [manuscript](output/showcase/03b_wiley_electrode_kinetics_manuscript.png) | Wiley, double | 178.0 × 144.3 | 178.0 × 88.3 | (as 03a) | ΔEp and Rct computed from the curves, CV conditions stated |
| 04 | [explain](output/showcase/04_science_xps_mlip.png), [manuscript](output/showcase/04_science_xps_mlip_manuscript.png) | Science, full | 184.0 × 92.4 | 184.0 × 63.6 | 184 / 240 | XPS doublets at the true 2:1 area ratio (the original's were 1.55:1), Ti³⁺ share and MAE computed |
| 05 | [explain](output/showcase/05_nature_molecules.png), [manuscript](output/showcase/05_nature_molecules_manuscript.png) | Nature, double | 183.0 × 86.4 | 183.0 × 59.5 | 183 / 240 | 2D stereochemistry beside a 3D model; serif screen style, journal manuscript |
| 06 | [explain](output/showcase/06_wiley_structures.png), [manuscript](output/showcase/06_wiley_structures_manuscript.png) | Wiley, double | 178.0 × 158.6 | 178.0 × 88.3 | 180 / 240 | Polyhedra, ball-and-stick and space-filling; LiCoO₂ read from its CIF |
| 07 | [explain](output/showcase/07_obsidian_slide.png) | screen, `slide` | 240.0 × 109.9 | none (screen) | none / 240 | Plate 01's panels on a dark slide |
| 08 | [explain](output/showcase/08_rsc_periodic_table.png), [manuscript](output/showcase/08_rsc_periodic_table_manuscript.png) | RSC, double | 171.0 × 110.0 | 171.0 × 78.5 | 171 / 240 | Periodic-table heat map; extremes computed |
| 09 | [explain sheet](output/showcase/09_journal_transform.png), [manuscript sheet](output/showcase/09_journal_transform_manuscript.png) | Nature, ACS, Science, APS | 183.0, 177.8, 184.0, 179.3 wide | same widths | 183, 177.8, 184, 178 / 244 (four 240 mm renders pasted) | The same two panels at four journals' real widths and type sizes, drawn to one scale |
| 10 | [explain](output/showcase/10_nature_mof5.png), [manuscript](output/showcase/10_nature_mof5_manuscript.png) | Nature, double | 183.0 × 86.4 | 183.0 × 59.5 | 183 / 240 | Framework beside its isotherm; BET area computed (3,990, not the typed 3,520 m² g⁻¹) |
| 11 | [explain](output/showcase/11_acs_coordination.png), [manuscript](output/showcase/11_acs_coordination_manuscript.png) | ACS, double | 177.8 × 95.5 | 177.8 × 63.6 | 178 / 240 | A charge map labelled for what it plots (model atom charges, not a "DFT Mulliken ESP") |
| 12 | [explain](output/showcase/12_science_basepair_ftir.png), [manuscript](output/showcase/12_science_basepair_ftir_manuscript.png) | Science, full | 184.0 × 92.4 | 184.0 × 63.6 | 184 / 240 | H-bonded pair beside reversed-axis FTIR; the C=O shift computed from both spectra |
| 13 | [explain](output/showcase/13_obsidian_triptych.png) | screen, `slide` | 240.0 × 115.0 | none (screen) | none / 240 | Three 3D structures on a dark slide |
| 14 | [explain](output/showcase/14_nature_operando.png), [manuscript](output/showcase/14_nature_operando_manuscript.png) | Nature, double | 183.0 × 89.0 | 183.0 × 59.5 | 183 / 240 | Operando map with its colour bar; Ea fitted, no raw markup, one unit per axis |
| 15 | [explain](output/showcase/15_science_moire.png), [manuscript](output/showcase/15_science_moire_manuscript.png) | Science, full | 184.0 × 99.4 | 184.0 × 65.3 | 184 / 240 | Three panels of one 1.05° bilayer (the original mixed a 21.8° model with a 1.05° image); period measured by the caliper |
| 16 | [explain](output/showcase/16_wiley_ashby_pareto.png), [manuscript](output/showcase/16_wiley_ashby_pareto_manuscript.png) | Wiley, double | 178.0 × 158.8 | 178.0 × 93.0 | 180 / 240 | Ashby chart and a Pareto screen at 10 pt; front membership computed |
| 17 | [explain](output/showcase/17_acs_lead_optimisation.png), [manuscript](output/showcase/17_acs_lead_optimisation_manuscript.png) | ACS, double | 177.8 × 98.2 | 177.8 × 63.6 | 178 / 240 | Lead, charge map and screen; no points piled on a clipped ceiling |

Plate 09's four figures are also written singly (`09_journal_transform_<journal>.png` and
`_manuscript.png`), with `09_journal_transform.json`.

---

## Tests

`tests/test_showcase.py` (marked `slow`) builds every showcase plate at
reduced resolution and asserts `ship` and the exact width in each mode; the `test_plate_*.py`
files do the same for the library plates.

```
.venv/bin/python -m pytest tests/test_showcase.py -q -p no:xdist -m slow
```
