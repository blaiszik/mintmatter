# Changelog

All notable changes to `mintmatter` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html) once 1.0 is reached.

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
