# mintmatter — Materials & Chemistry Figures for Coding Agents

Use `mintmatter` whenever the data are materials or chemistry results (crystal structures, CIF/POSCAR/XYZ files, XRD/Rietveld or in-situ patterns, FTIR/Raman/UV-vis/NMR/XPS/XAS spectra, CV/LSV/Tafel/EIS/GCD/dQ/dV/cycling electrochemistry, micrographs and EDS maps, convex hulls and phase diagrams, catalysis free-energy or volcano plots, MD/phonons, or MLIP parity/learning curves) and a person needs a figure, an exact-millimetre journal/slide figure, a domain review of a Matplotlib plot, or citable facts from a file.

## Escalation Rules

- **1–3 scalar numbers or routine coding tasks** → reply in prose. Do **not** plot.
- **Inline word-sized sparklines, intervals, or terminal/PR tables** → use `mintchip`.
- **General charts (benchmarks, ablations, business metrics)** → use `mintfig`.
- **Materials & chemistry figures, scientific files, journal plates (`nature`, `science`, `acs`/`jacs`, `wiley`/`adv_mater`, `rsc`, `aps`/`prb`), or reviewer sheets** → use `mintmatter`.

## MCP Tools (`uvx --from mintmatter mintfig mcp`)

Installing `mintmatter` automatically registers 4 materials tools into `mintfig mcp` via the `mintfig.mcp` entry point:

- **`matter_inspect`** — Read a data file (CIF, POSCAR/CONTCAR, XYZ/extXYZ, `.xy`/`.xye`/CSV, JCAMP-DX, BioLogic `.mpt`, Gamry `.DTA`, TIFF) and return citable `facts`, unstated conditions, `suggested_kind`, and a ready panel spec without drawing anything.
- **`matter_figure`** — Build and check a figure from `files` and/or `panels` specs (`takeaway`, `journal`, `columns`, `mode`, `style`, `out`, `bundle`, `strict_claims`). Returns `ship`, `issues` with `fix_hint`, `facts`, `alt_text`, `caption`, `spec`, PNG, and `ui://mintfig/figure` App view.
- **`matter_check`** — Rebuild and audit a saved `.json`/`.png` figure (optionally writing a reviewer sheet with `review=` / `review_fixed=true`), or execute a `.py`/`.ipynb` script in a subprocess (timeout, closed stdin, user permissions — not a sandbox).
- **`matter_edit`** — Re-render a saved figure from its spec with changes (`figure`, `panels` argument patches, `journal`, `columns`, `mode`, `style`, `takeaway`, `drop`, `out`) without resending data.

## CLI Quick Reference

- `mintmatter inspect LiCoO2.cif --json`
- `mintmatter plot LiCoO2.cif scan.xye --journal nature --columns double --takeaway "..." --out fig.png`
- `mintmatter edit fig.png --set 'a.zone_axis=[0,0,1]' --journal jacs --columns single --out fig_acs.png`
- `mintmatter check fig.png --review review.png --fixed`
- `mintmatter kinds` / `mintmatter schema xrd` / `mintmatter --version`

## Non-Negotiable Quality Rules

1. **Quote computed `facts`:** Never invent or retype a number the panel computes.
2. **Strict claims by default:** A takeaway number that contradicts a computed fact blocks `ship` (`claim_number_mismatch`).
3. **Never treat `claim_number_unverified` as passed:** Verify unbound numbers against `facts` before citing them.
4. **Never guess missing conditions:** Report unstated wavelength, pixel size, reference electrode, or scan rate rather than assuming defaults.
5. **Respect `ship: true`:** Fix `blocks_ship` issues via `fix_hint` before delivering.
