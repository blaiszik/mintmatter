---
name: mintmatter
description: Use when the data are materials or chemistry results (crystal structures, CIF/POSCAR/XYZ files, XRD or Rietveld patterns, FTIR/Raman/UV-vis/NMR/XPS/XAS spectra, CV/GCD/EIS/cycling electrochemistry, micrographs and EDS maps, convex hulls and phase diagrams, catalysis free-energy or volcano plots, MD and phonons, model-vs-reference parity and learning curves) and a person needs a figure, a journal figure (Nature, Science, ACS/JACS, Wiley, RSC, APS), a review of a figure they made, or the citable numbers in a file. Do NOT use for general charts of benchmarks or business data (use mintfig), for editing plotting code, for computing new science (refinements, DFT, fits the file does not hold), or for replies with 1–3 numbers (answer in prose).
---

# mintmatter: materials figures that carry their own checked facts

Built on mintfig. Every panel computes its facts from the data, every figure has a `ship` gate,
and every figure round-trips through a JSON spec, so you can edit it later without the data.
Python `import mintmatter as mm`; shell `mintmatter`; MCP tools `matter_inspect`,
`matter_figure`, `matter_check`, `matter_edit` (in `mintfig mcp` once mintmatter is installed).

## The loop: inspect → figure → check → edit

1. **Inspect before you write a sentence about the data.** `mm.inspect(path)` /
   `mintmatter inspect FILE` / `matter_inspect` returns `facts` (sentences you can quote),
   `suggested_kind`, `notes` (what the file does not state) and `call` (a ready panel spec).
2. **Build the figure in one call.**
   ```python
   r = mm.figure(files=["LiCoO2.cif", "scan.xye"], journal="nature", columns="double",
                 takeaway="LiCoO2 is R-3m with a cell volume of 96.52 Å³", out="fig.png")
   ```
   `mintmatter plot FILES --journal nature --takeaway "..." --out fig.png [--json]`; MCP
   `matter_figure`. A panel may be a spec: `{"kind": "matter.crystal", "file": "LiCoO2.cif",
   "zone_axis": [0, 0, 1]}` (`file` stands in for the data arguments). Result: `ship`, `issues`
   (each with `fix_hint`, `blocks_ship`), `advisories`, `facts` per panel key, `alt_text`,
   `caption`, `spec`, `paths`, `size_mm`. No journal: `width="chat"` for a chat reply.
   `source="Synthetic data ..."` says where the data came from (kept in the spec).
3. **Check.** Deliver only when `ship` is true; fix `blocks_ship` issues with their `fix_hint`
   (at most two rounds). `mintmatter check fig.png|fig.json` rebuilds and re-audits a saved figure;
   add `--review review.png [--fixed]` (MCP `review`, `review_fixed`) for the reviewer sheet.
   `mintmatter check plot.py|analysis.ipynb` executes that file in a subprocess with the user's
   permissions (not a sandbox): only on files you would run yourself.
4. **Edit without resending data.** The PNG carries its spec.
   `mm.edit("fig.png", panels={"a": {"zone_axis": [0, 0, 1]}}, journal="jacs", columns="single", out="fig2.png")`;
   CLI `mintmatter edit fig.png --set 'a.zone_axis=[0,0,1]' ...`; MCP `matter_edit`. A patch
   re-runs that builder with its stored arguments (`null` resets one).

Exit codes: `0` ship, `1` fix, `2` error. Errors carry a `fix_hint`; under `--json` they are JSON.

## Pick the panel by the question

| Question | Kind | Data arguments | From a file |
| :--- | :--- | :--- | :--- |
| Is it phase pure? Does the refinement fit? | `matter.xrd` (`calculated=`: Rietveld) | `two_theta, intensity` | .xy .xye .csv |
| How do patterns change with T, time or charge? | `matter.pattern_stack` | `x, patterns, sequence` | list of patterns |
| How does the structure change while cycling? | `matter.operando_contour` | `two_theta, scan_time, intensity_2d, voltage` | |
| What is the structure, the coordination, the view down an axis? | `matter.crystal` (`zone_axis=`) | `coords, symbols` | CIF, POSCAR, extXYZ |
| What does the molecule look like in 3D? | `matter.molecule3d` | `coords, symbols` | XYZ |
| What do these molecules look like side by side, at one scale? | `matter.specimens` | `items` | |
| What is the skeletal formula? | `matter.molecule` | `atoms, bonds` | |
| Which bands or functional groups (FTIR, Raman, UV-vis, NMR)? | `matter.spectrum` | `x, series` | JCAMP-DX |
| Which colours are missing from visible light? | `matter.spectrum_strip` | `wavelength_nm, intensity` | |
| Which chemical states, in what proportion? | `matter.xps` | `binding_energy, raw_counts, background` | |
| What oxidation state; where is the edge? | `matter.xanes` | `energy, mu` | spectrum |
| Which neighbours at what distance (EXAFS)? | `matter.exafs` | `x, y` | |
| Is it a metal; how large is the gap? | `matter.band_dos` | `k_dist, bands` | |
| Is the lattice dynamically stable? | `matter.phonon` | `q_dist, frequencies` | |
| What is the first Brillouin zone and k-path? | `matter.brillouin_zone` | `cell` | |
| How are structures distributed across space groups? | `matter.spacegroup_bar` | `spacegroups` | |
| How far apart are neighbours in the liquid or glass? | `matter.rdf` | `r, g` | |
| How fast does it diffuse? | `matter.msd` | `time, msd` | |
| Is it stable against decomposition? | `matter.convex_hull` | `x, formation_energy` | |
| Where does a composition sit in a three-component system? | `matter.ternary` | `points` | |
| Which phases at which temperature and composition? | `matter.phase_diagram` | `boundaries, fields` | |
| Which species is stable at this potential and pH? | `matter.pourbaix` | `regions` | |
| Which phase is stable vs chemical potential? | `matter.chem_pot` | `domains` | |
| How much gas does it take up; is it porous? | `matter.isotherm` | `p_rel, uptake_ads` | |
| What is the activation energy? | `matter.arrhenius` | `series` | |
| Which material wins on two properties at once? | `matter.ashby` | `families` | |
| Which candidates are on the Pareto front of a screen? | `matter.chem_space` | `x_vals, y_vals` | |
| Which nuclides are stable? | `matter.nuclides` | `protons, neutrons, half_life_s` | |
| How does a property vary across the elements? | `matter.periodic_table` | `values` | |
| Is the model accurate? | `matter.parity` | `y_true, y_pred` | |
| Is the model accurate over 10⁵–10⁶ points? | `matter.parity_density` | `y_true, y_pred` | .npy .npz |
| How much training data reaches the target error? | `matter.learning_curve` | `n_train, errors` | |
| What share of predictions fall within an error target? | `matter.cumulative_error` | `errors` | |
| Which step limits the reaction? | `matter.reaction_profile` | `steps, pathways` | |
| Which catalyst sits nearest the volcano top? | `matter.volcano` | `descriptor_x, volcano_y, catalysts` | |
| Where are the redox peaks; is it reversible? | `matter.cv` | `curves` | .mpt .DTA |
| What are the resistances (EIS)? | `matter.nyquist` | `series` | .mpt .DTA |
| What overpotential at the benchmark current? | `matter.lsv` | `curves` | .mpt .DTA (`files=`) |
| What Tafel slope; which mechanism? | `matter.tafel` | `curves` | |
| What capacity, what voltage hysteresis? | `matter.gcd` | `cycles` | .mpt |
| Which phase transitions (dQ/dV peaks)? | `matter.dqdv` | `cycles` | .mpt |
| Does capacity fade; what coulombic efficiency? | `matter.cycling` | `cells` | .mpt |
| How much capacity survives at high rate? | `matter.rate_capability` | `series` | |
| What does the microstructure look like; what lattice spacing? | `matter.micrograph` | `image` | TIFF, PNG |
| Where is each element? | `matter.eds_map` | `maps` | |
| How does composition change across an interface? | `matter.line_profile` | `distance, profiles` | |
| What does the source look like on the sky? | `matter.cutout` | `image` | FITS |
| Is there a transit or periodic dip? | `matter.light_curve` | `time, flux` | |
| Which lines, at what redshift? | `matter.astro_spectrum` | `wavelength, flux` | |
| How old is the cluster (CMD, H–R)? | `matter.hr_diagram` | `color_or_teff, mag_or_lum` | |
| Where on the sky are the sources? | `matter.sky_map` | `ra_deg, dec_deg` | |
| How do the bands disperse (ARPES)? | `matter.arpes` | `k, energy, intensity` | |
| What coercive field and remanence? | `matter.hysteresis` | `field, polarization` | |
| Is there a peak over the background (HEP)? | `matter.hist_ratio` | `bin_edges, data_counts, model_components` | |
| Where does the qubit state go? | `matter.bloch` | `trajectory` | |
| How well are the parameters constrained (MCMC)? | `matter.corner` | `samples, param_names` | |

`mintmatter kinds` lists what is installed; `mintmatter schema <kind>` gives every argument with
its type, default and an example that builds.

## Rules that make a figure trustworthy

- **Never type a number the panel can compute.** Quote `facts`. Pass supplied values (`gof=`,
  `band_gap=`) only when they come from elsewhere: they are kept as `supplied` and a
  `matter_fact_mismatch` warns when the data disagree.
- **Claims are strict by default.** A takeaway number that contradicts a computed fact is a
  `claim_number_mismatch` that blocks `ship` (it names the true value: write it or drop the claim).
  `strict_claims=False` / `--no-strict-claims` makes it a warning.
- **"Unverified" is not "passed".** A number the audit cannot tie to a fact (an unknown
  quantity, an item the figure does not name, several candidates) is reported
  `claim_number_unverified`. Check each such number by hand against `facts`; never report it as
  checked. Paraphrased claims bind less often than plain ones ("Rwp of X is 4.2%").
- **Respect `ship`.** Do not hide an issue by cropping, shrinking text or deleting a panel.
- **State what the data cannot.** No wavelength, pixel size, reference electrode or scan rate is
  assumed: `xrd`, `cv`, `micrograph` build without them and say so (`matter_condition_unstated`,
  inspect `notes`) or refuse; pass them when you know them.

## Journals and modes

`journal=` builds at the journal's exact column width, type scale and panel-tag style:
`nature` (`nature_materials`, `nature_energy`, `nature_catalysis`), `science`, `acs` (`jacs`,
`chem_mater`, `acs_nano`), `wiley` (`adv_mater`, `angew`), `rsc` (`ees`, `chem_sci`), `aps`
(`prb`, `prl`), plus mintfig's `cell`, `pnas` ... `columns=` is `single`, `mid`, `double` or mm.

- `mode="explain"` (default): headline above the panels; for chat, slides and review.
- `mode="manuscript"` (needs `journal=`): white ground, panel tags only, the takeaway moved into
  `caption`; `bundle="out/"` writes PDF, SVG, preview, caption and spec.
- Slides: `journal="slide_16x9"` (`16:9`) or `"slide_4x3"` (`4:3`), `columns=` `two_thirds`
  (default), `half`, `third` or `full`; 18 pt type. With `mode="manuscript"` the result's `.title`
  is the slide title and `.notes` the speaker notes; `matter_slide_overflow` blocks a figure too
  tall for the slide (fewer panels, a wider region, or split it).

## Someone else's figure: review and fix

`mm.check_matter(fig, claim=...)` audits any Matplotlib figure (third-party axes by their labels
and artists; mintmatter panels from their data). `mm.review(fig, out="review.png", fixed=True)`
draws each finding on the figure with a numbered marker and a list, before and after.
`mm.fix(fig)` applies only presentation fixes (reverse an IR/XPS axis, square a parity plot, equal
Nyquist axes, rainbow map to viridis) and returns `changed` and `needs_human`; it never touches
the data. Findings carry `where` (`part`, `text`, `axes_compared`) when the rule knows it.

## What mintmatter does not do

- No refinement, DFT, peak or circuit fitting: it plots results you have and computes only what
  follows from the data (cell volume, d, capacities, Tafel slopes, errors).
- It reports the file's space group, it does not re-derive one, and it never guesses metadata.
- No interactive 3D viewers or animations. General charts belong to mintfig (`mint.explain`).
