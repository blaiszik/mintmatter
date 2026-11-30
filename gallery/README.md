# mintmatter gallery

Every plate here is built by a script in this directory, at the exact width it names, with
every number in its headline and titles formatted in from the panels' computed facts, and
audited with `mm.check_matter` (`ship: True` in every mode listed). All data are synthetic
(seeded, from stated parameters) unless a plate names a published structure; each plate's
source line says which. Run the commands from the repository root.

## Before and after: the prototype showcase, rebuilt

The prototype's 17 plates (`prototypes/mintmatter/output/`, frozen) were all 240 mm wide
while their headers printed a journal width ("183 MM", "178 MM" ...), their headline numbers
were typed, and several panels were wrong. The rebuilds are true at the width they name.

![The 17 prototype plates beside their rebuilds, at true relative size](output/showcase/before_after.png)

```
.venv/bin/python gallery/showcase.py              # all plates and both sheets (~30 s)
.venv/bin/python gallery/showcase.py --plate 01   # one plate (03 builds 03a and 03b)
.venv/bin/python gallery/showcase.py --sheets     # redraw before_after.png only
```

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

![Plate 09: one pair of panels for Nature, ACS, Science and APS at their real widths](output/showcase/09_journal_transform.png)

## The eight library plates

Each is its own script and writes into `output/`. Widths are the journal's column preset;
heights are those of the current files.

| Plate | Image | Journal, columns | Size (mm) | What it demonstrates | Command |
| :--- | :--- | :--- | :--- | :--- | :--- |
| A | [sheet](output/plate_a_sheet.png) | Nature single; screen chat; `slide_16x9` `two_thirds`, `obsidian` | 89.0 × 87.4; 140.0 × 100.1; 204.3 × 100.2 | One saved spec retargeted by `mm.edit` to a chat reply and a slide figure (drawn in a mock slide with its title band and a text block), no data resent | `.venv/bin/python gallery/plate_a_three_surfaces.py` |
| B | [explain](output/plate_b_explain.png), [manuscript](output/plate_b_manuscript.png) | Nature, double | 183.0 × 142.6; 183.0 × 116.5 | File to figure: a CIF and a pattern, every number derived from the two files | `.venv/bin/python gallery/plate_b_file_to_figure.py` |
| C | [reviewer sheet](output/plate_c_reviewer.png) | Science, full | 183.9 × 205.1 | `mm.review` and `mm.fix` on a typical submitted figure | `.venv/bin/python gallery/plate_c_reviewer.py` |
| D | [explain](output/plate_d_explain.png), [manuscript](output/plate_d_manuscript.png) | Nature, double | 183.0 × 153.0; 183.0 × 121.1 | An MLIP benchmark whose every stated number is a computed fact | `.venv/bin/python gallery/plate_d_mlip_benchmark.py` |
| E | [explain](output/plate_e_explain.png), [manuscript](output/plate_e_manuscript.png) | Nature (Energy), double | 183.0 × 157.7; 183.0 × 118.0 | One battery cell model, five panels that agree, read from a BioLogic file | `.venv/bin/python gallery/plate_e_battery_life.py` |
| F | [explain](output/plate_f_microscopy.png), [manuscript](output/plate_f_microscopy_manuscript.png) | Science, double | 121.0 × 170.1; 121.0 × 121.7 | Microscopy calibrated from the TIFF, d-spacing checked against the CIF | `.venv/bin/python gallery/plate_f_microscopy.py` |
| G | [explain](output/plate_g_operando.png), [manuscript](output/plate_g_operando_manuscript.png) | ACS, double | 177.8 × 164.0; 177.8 × 125.0 | One FeN₄ site, four operando techniques that agree | `.venv/bin/python gallery/plate_g_operando.py` |
| H | [chat](output/plate_h_campaign.png), [manuscript](output/plate_h_campaign_manuscript.png) | Wiley, double (chat width for the round report) | 140.0 × 129.0; 178.0 × 168.7 | The round report an autonomous-lab agent sends, its claims checked | `.venv/bin/python gallery/plate_h_campaign.py` |

## Slide targets

`output/slide_targets.png` places real figures on mock 16:9 and 4:3 slides drawn to one scale
(outline, title band with the takeaway as the slide title, margins): a `two_thirds` figure
beside text, a `half` figure beside text, two `half` figures, a `third` beside a `two_thirds`,
a 4:3 `two_thirds`, and last `full`, the exception. Each placement is labelled with the size
measured from its figure, in mm and 1x pixels, and whether it ships. The same CV panel at
Nature single-column size sits below at the same scale, to show the heavier type and strokes.

![Slide targets: figures in each region of 16:9 and 4:3 slides](output/slide_targets.png)

```
.venv/bin/python gallery/slide_targets.py
```

## Tests

`tests/test_showcase.py` (marked `slow`) builds every showcase plate at
reduced resolution and asserts `ship` and the exact width in each mode; the `test_plate_*.py`
files do the same for the library plates.

```
.venv/bin/python -m pytest tests/test_showcase.py -q -p no:xdist -m slow
```
