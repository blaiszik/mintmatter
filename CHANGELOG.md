# Changelog

All notable changes to `mintmatter` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html) once 1.0 is reached.

## [Unreleased]

### Added
- **Gallery plate T (`gallery/plate_t_compose.py`):** Five instrument files (CIF, powder pattern, impedance, cyclic voltammetry, charge–discharge) passed by path to mintfig's new `mint.compose`, which returns one journal plate with a legend. All `matter.*` kinds can join such a plate. Needs the mintfig release after 0.7.0.

## [0.3.0] - 2026-12-21

### Added
- **Astronomy panels:** `cutout`, `light_curve`, `astro_spectrum`, `hr_diagram` and `sky_map`, with a pure-Python FITS reader behind `mm.read`.
- **Physics panels:** `arpes`, `hysteresis`, `hist_ratio`, `bloch` and `corner`.
- **Ten audit rules** for the new astronomy and physics kinds, and support for the `aas`, `mnras` and `aip` journal presets.
- **Gallery plates N and O:** Real TESS and Gaia data beside labelled synthetic panels.
- **`matter.specimens`:** A cabinet of molecules or clusters, all at one scale. The view is chosen to show the coloured atoms.
- **`matter.spectrum_strip`:** A visible spectrum folded into rows of its own colours, with Fraunhofer lines marked in air or vacuum wavelengths (`FRAUNHOFER_NM`).
- **`matter.nuclides`:** The chart of nuclides, coloured by half-life.
- **`render_style="clay"`:** Matte grey atoms, with a glossy colour for the ones named in `atom_colors`.
- **`mm.periodic_table(log=True)`:** A log colour scale for counts that span decades.
- **Gallery plates R and S:** Seven posters on OMol25, OPoly26, TSIS-1 HSRS and NUBASE2020 data.

### Changed
- **Requires `mintfig>=0.7.0`**, for the new journals and `mint.poster`.

## [0.2.0] - 2026-12-03

### Added
- **Crisp ink-pen-on-paper & luminous starlight 2D/3D styles:** Added 5 technical-ink art styles (`ink`, `ink_wash`, `stipple`, `patent`, `risograph`) and a glowing celestial `starlight` style for both 2D molecular skeletal drawings (`mm.molecule(..., draw_style=...)`) and 3D molecules/crystals (`mm.molecule3d` / `mm.crystal(..., draw_style=...)`), integrating seamlessly with `mintfig`'s `ink_paper` and `starlight` themes and `mintfig.config` defaults.
- **Flicker-free structure animations (`mintmatter.animate`):** Added `animate_structure`, `save_animation`, `AnimationResult`, `measure_animation_flicker`, and `ANIMATION_FORMATS`. Eliminates GIF rotation color flicker via rotation-invariant 3D `fixed_bounds` projection, a locked 360×360 directional light frustum, foreground-only global palette quantization, and exact perceptual-weighted NumPy nearest-color mapping. Supports smooth GIF, animated WebP, lossless APNG, interactive HTML5 canvas turntable, and MP4/WebM (via `ffmpeg`), with automatic recording into `mintfig.memory`.
- **Chemistry & materials physical fidelity test suite (`tests/test_physical_fidelity.py`):** 34 tests validating crystallographic geometry and Bragg diffraction physics, spectroscopy and electrochemistry conservation/sign conventions, thermodynamic convex hulls and Nernst slopes, 2D/3D molecular geometry/stereochemistry, and ink/starlight style rendering contracts.
- **pymatviz adapters, Plotly auditing/review, and new panels:** Added `pymatviz` interoperability, Plotly figure domain auditing/review, new panels (`brillouin_zone`, `chem_pot`, `cumulative_error`, `spacegroup_bar`), and showcase Plates I–K.

### Fixed
- **3D `starlight` visual contrast:** Reworked 3D `starlight` spheres with deep midnight-glass interiors, high-chroma element colors, crisp Fresnel neon rims, tight specular catchlights, slender glowing filament bonds, and exterior-weighted bloom so 3D molecules match the crisp luminous contrast of 2D `starlight`.
- **ESP polarity convention:** Standardized electrostatic potential surface coloration across `structures.py`, `examples.py`, and showcase Plate 17.

## [0.1.0] - 2026-11-29

### Added
- **39 data-carrying materials & chemistry panel kinds (`matter.*`)** registered through `mintfig.panels` entry points:
  - Structure & phase: `xrd`, `pattern_stack`, `operando_contour`, `crystal`, `molecule3d`, `molecule`
  - Spectroscopy: `spectrum`, `xps`, `xanes`, `exafs`
  - Electronic structure & dynamics: `band_dos`, `phonon`, `rdf`, `msd`
  - Thermodynamics: `convex_hull`, `ternary`, `phase_diagram`, `pourbaix`, `isotherm`, `arrhenius`
  - Electrochemistry & batteries: `cv`, `nyquist`, `lsv`, `tafel`, `gcd`, `dqdv`, `cycling`, `rate_capability`
  - Catalysis: `reaction_profile`, `volcano`
  - Microscopy: `micrograph`, `eds_map`, `line_profile`
  - Screening & MLIPs: `ashby`, `chem_space`, `periodic_table`, `parity`, `parity_density`, `learning_curve`
- **Computed facts & strict claim verification:** Every panel computes structured facts from its data (`Fact`, `mm.facts()`) and feeds `Panel.quantities` into `mintfig`'s epistemic audit so contradicted headline numbers block `ship` by default (`claim_number_mismatch`).
- **45-rule domain audit, reviewer sheet & mechanical fixer:** `mm.check_matter()`, `mm.review()`, `mm.review_text()`, and `mm.fix()` across both data-backed `mintmatter` panels and third-party Matplotlib figures, including cross-panel consistency checks (cell vs. XRD vs. HRTEM d-spacing, EXAFS vs. structure bonds, battery capacities). Evaluated on `evals/matter_bench` (74/74 seeded defects caught, 0/68 clean false positives).
- **Exact-millimetre journal & slide targets:** `mm.render(..., journal=..., columns=..., mode="explain"|"manuscript")` for `nature`, `science`, `acs` (`jacs`), `wiley` (`adv_mater`), `rsc`, `aps` (`prb`), plus `slide_16x9` and `slide_4x3` regions (`full`, `two_thirds`, `half`, `third`) with slide overflow and stroke-width gates.
- **Built-in scientific file readers (`mm.read`, `mm.inspect`, `mm.auto`):** Zero-extra-dependency parsers for CIF (with symmetry operations), POSCAR/CONTCAR, XYZ/extXYZ, `.xy`/`.xye`/CSV diffraction patterns, JCAMP-DX spectra, BioLogic `.mpt`, Gamry `.DTA`, and calibrated TIFF micrographs; optional `mintmatter[io]` adapters for pymatgen, ASE, RDKit, and RosettaSciIO.
- **Agent-first CLI & MCP tools:** `mintmatter` CLI (`inspect`, `plot`, `edit`, `check`, `schema`, `kinds`, `--json`, `--version`) and 4 MCP tools (`matter_inspect`, `matter_figure`, `matter_check`, `matter_edit`) auto-registered into `mintfig mcp` via the `mintfig.mcp` entry point.
- **Agent skill & extensions:** `skills/mintmatter/SKILL.md`, `llms.txt`, Gemini CLI / Antigravity extension (`gemini-extension.json`, `GEMINI.md`), and Claude Code plugin manifests.
