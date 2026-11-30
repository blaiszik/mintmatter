# mintmatter contracts

Authoritative for every lane. Lanes do not negotiate these with each other; if one is wrong or
blocks you, say so in your report and work around it inside your own files.

Background and the reasons for all of this: `prototypes/mintmatter/PLAN.md`.
`prototypes/mintmatter/` is the frozen baseline. Read it, never edit it.

## Layout

```

  pyproject.toml            entry point: mintfig.panels -> matter = "mintmatter"
  CONTRACTS.md
  src/mintmatter/
    __init__.py             public API (owner: foundation lane; others report additions)
    _core.py                Fact, MatterCtx, matter_kind, matter_panel, validation, JSON codec
    _text.py                chem() text formatter
    _style.py               axis helpers (legacy make_matter_panel shim stays until all kinds convert)
    journals.py             profiles, render(), Manuscript
    <domain>.py             one module per panel family
    examples.py             demo structure builders (moved out of structures.py)
    io/                     readers and typed datasets
    _geometry.py            bonding, polyhedra, boundary completion, view selection
    audit.py, rules/        check_matter, rule registry
  tests/
  gallery/
```

The package is installed editable into `.venv` (`uv pip install -e packages/mintmatter --no-deps`).
Run tests from the repo root: `.venv/bin/python -m pytest tests/<file> -q -p no:xdist`.

## C1. mintfig extension API

In `src/mintfig/_explain/layout.py`, re-exported from `mintfig.explainer`:

```python
def register_kind(
    name: str,
    builder: Callable[..., Panel],
    *,
    positional: Sequence[str] = (),
    replace: bool = False,
) -> None: ...
def registered_kinds() -> tuple[str, ...]: ...   # built-ins first, then extensions sorted
```

- Extension names are namespaced with one dot: `matter.xrd`. A name without a dot, or one that
  shadows a built-in, raises `ExplainError`. Registering a taken name raises unless `replace=True`.
- `panel_from_spec` on an unknown `ns.kind` loads the entry point named `ns` in group
  `mintfig.panels` (once per process), then retries. An unknown kind's `fix_hint` lists
  `registered_kinds()`.
- `mint.load`, `mint.edit`, `Explanation.to_spec`, PNG spec embedding, `mint.pub.to_publication`,
  `Explanation.bundle` and the MCP server's kind enum all accept extension kinds. Anywhere mintfig
  special-cases `"custom"` as a free-form panel, an extension kind gets the same treatment.
- `mint.edit` operations that do not understand an extension panel's contents pass its spec through
  unchanged; figure-level edits (takeaway, style, palette, width, target, drop_panel) work.

## C2. Panel tag style

`JournalSpec.panel_label_style: Literal["plain", "paren"] = "plain"` (added by the journal-specs
lane). `"paren"` renders tags as `(a)` / `(A)`. mintfig's layout, `Plate.label_panels` and the
bundle caption honour it; read it with `getattr(spec, "panel_label_style", "plain")`.

Canonical keys added to `mintfig.specs.JOURNALS`: `acs`, `wiley`, `rsc`, `aps`.
mintmatter aliases: `jacs`, `chem_mater`, `acs_nano` -> `acs`; `adv_mater`, `angew`, `am` -> `wiley`;
`ees`, `chem_sci` -> `rsc`; `prb`, `prl` -> `aps`; `nature_materials`, `nature_energy`,
`nature_catalysis` -> `nature`.

## C3. Panel kinds

Every builder is a registered, data-carrying kind named `matter.<name>`:

`xrd`, `band_dos`, `spectrum`, `xps`, `cv`, `nyquist`, `reaction_profile`, `volcano`,
`convex_hull`, `ternary`, `isotherm`, `arrhenius`, `ashby`, `operando_contour`, `chem_space`,
`parity`, `periodic_table`, `micrograph`, `crystal`, `molecule`, `molecule3d`.

```python
@matter_kind("xrd", positional=("two_theta", "intensity"), example=_example_xrd)
def xrd(two_theta, intensity, *, ...) -> Panel:
    ...validate, compute facts...
    return matter_panel("xrd", _draw, title=..., label=..., unit=..., height_mm=...,
                        describe=..., facts=[Fact(...)], measure_note=..., data={...})
```

`matter_kind` (in `_core.py`):
- turns unknown or mis-passed arguments into `ExplainError` naming the valid ones;
- decodes `$array` / `$file` values in incoming arguments, so a loaded spec works;
- records the bound arguments as the panel's JSON spec (`panel.to_spec()` then round-trips);
- registers `matter.<name>` with mintfig;
- stores `example`, a zero-argument callable returning small, deterministic, valid keyword
  arguments for the kind. The generic tests, the schema command and the docs all use it.

Existing public signatures stay backward compatible: add parameters, do not rename or remove.

### Acceptance for a converted kind (enforced by `tests/test_all_kinds.py`, which discovers kinds)

1. `mint.load(mint.explain("t", panel).to_spec())` rebuilds a figure whose panel spec is equal.
2. Renders with `ship: true` and no `font_sizes` or `text_overlaps` issue at
   `target="nature"` `width="single"` (89 mm) and `width="double"` (183 mm). The slow matrix adds
   Science `single`, ACS `single` (84.6 mm) and the `obsidian` style. Always resolve widths by
   preset name from `mintfig.specs.JOURNALS`; never hard-code a millimetre value for a journal.
3. Bad input (a missing required argument, empty arrays, mismatched lengths, all-NaN data, wrong
   types) raises `ExplainError` with a `fix_hint`, at construction, never another exception type.
4. No rendered figure text shows raw markup (`E_g`, `R_wp`, `cm^-1`).
5. The module passes the literal lint: no numeric literal passed as `fontsize=`, `labelsize=`,
   `linewidth=`, `lw=`, `markersize=`, `ms=` or scatter `s=`. Sizes come from `MatterCtx`.

## C4. Drawing context

```python
@dataclass(frozen=True)
class MatterCtx:
    theme: Theme
    sizes: _Sizes          # mintfig type scale for the active target
    ctx: _Ctx              # escape hatch
    width_mm: float        # width of this panel's cell
    dark: bool
    label_pt: float        # axis labels                = sizes.body
    tick_pt: float         # tick labels, legends       = sizes.small
    annot_pt: float        # in-plot annotation, callouts
    fine_pt: float         # smallest permitted text    = sizes.foot
    def lw(self, pt: float) -> float      # linewidth authored at screen scale, floored at the spec minimum
    def ms(self, pt: float) -> float      # marker size (points)
    def area(self, pt2: float) -> float   # scatter area (points squared)
    def chem(self, text: str) -> str      # mathtext form for in-axes text
```

Draw callbacks have the signature `draw(ax: Axes, m: MatterCtx) -> None`. A panel may simplify
itself when `m.width_mm` is small (drop an inset or a secondary annotation); it may not shrink
text below `m.fine_pt`.

## C5. Facts

```python
@dataclass(frozen=True)
class Fact:
    quantity: str                      # snake_case id: "band_gap", "r_wp", "mae"
    value: float | str
    unit: str = ""
    item: str | None = None            # the named thing it describes: phase, sample, series
    method: str = ""                   # how it was obtained, one phrase
    provenance: Literal["computed", "supplied"] = "computed"
    text: str | None = None            # sentence override; default is built from the fields
    def sentence(self) -> str: ...
    def to_dict(self) -> dict[str, Any]: ...
```

- `panel.facts` (the strings mintfig reads out) are `[f.sentence() for f in facts]`.
- **Compute, do not accept.** If a quantity can be computed from the data passed in, compute it.
  If the caller also supplies it, keep the supplied value as a second fact with
  `provenance="supplied"`, and attach a `matter_fact_mismatch` issue (warning, `blocks_ship: False`,
  message naming both values, a `fix_hint`) when they disagree beyond a stated tolerance.
- `mm.facts(exp)` returns every panel's structured facts.

## C6. What the audit reads

`matter_panel(..., data=...)` attaches the validated arrays and derived values. After drawing, the
primary axes carries `ax._mintmatter`, an object with `.kind`, `.data` and `.facts`. Audit rules
for mintmatter panels read `ax._mintmatter.data`. The prototype's `_mintchem_*` flags are removed
as each module converts; nothing sets a "passed" flag for the audit to find.

## C7. JSON codec

`to_jsonable` / `from_jsonable` in `_core.py`:
- arrays up to 20,000 elements become nested lists;
- larger arrays become `{"$array": {"dtype": ..., "shape": [...], "zlib_b64": "..."}}`, exact;
- a path argument becomes `{"$file": {"path": "...", "sha256": "..."}}`; loading verifies the hash
  and raises `ExplainError` if the file is missing or changed.

## C8. Rendering and modes

```python
def render(takeaway, *panels, journal=None, columns="double", mode="explain",
           style=None, palette=None, width=None, kicker=None, subtitle=None, source=None,
           layout=None, density="regular") -> mint.Explanation | Manuscript
```

- With `journal=`, the figure is built at that journal's exact column width
  (`mint.explain(target=<JournalSpec>, width=columns)`), in its type scale. No journal: screen
  target, `width` is a mintfig preset.
- `mode="explain"` keeps headline, kicker and source line. `mode="manuscript"` returns a
  `Manuscript` (`.fig`, `.explanation`, `.caption`, `.save(path)`, `.bundle(out_dir)`,
  `.summary()`, `.preflight()`): panel tags only, takeaway moved into the caption.
- No journal name or width is injected into the kicker.

## C9. Text

`chem(text, form="mathtext" | "unicode" | "plain")` in `_text.py` formats formulae, sub/superscripts,
charges and units from a light markup (`CsPbI3`, `E_g`, `R_wp`, `E_{1/2}`, `cm^-1`, `Li^+`).
Rendered figure text never shows the raw markup. Text surfaces (`to_text`, alt text, captions,
fact sentences) use the plain form.

## C10. Datasets and readers (`mintmatter.io`)

`mm.read(path, kind=None)` returns one of the frozen dataclasses below, sniffing by extension and
content. Unreadable or unrecognised input raises `ExplainError` with a `fix_hint`.

```python
Structure(symbols, cart, cell, frac, spacegroup, formula, source)          # cell is 3x3 or None
Pattern(x, y, sigma, x_kind, wavelength, calculated, background, reflections, source)
Spectrum(x, y, x_kind, x_unit, y_unit, source)
Echem(potential, current, time, cycle, capacity, mode, reference, source)
Impedance(frequency, z_real, z_imag, source)
Image(data, nm_per_px, meta, source)
```

Built in: CIF (with symmetry operations), POSCAR/CONTCAR, XYZ/extXYZ, `.xy`/`.xye`/two-column
CSV, JCAMP-DX, BioLogic `.mpt`, Gamry `.DTA`, TIFF with resolution tags.
`_geometry.py`: `guess_bonds`, `find_polyhedra`, `complete_boundary`, `supercell`, `best_view`,
`reduced_formula`.

## Rules for every lane

- Machine memory budget (24 GB): at most two heavy processes (test runner, production build,
  headless browser, high-dpi gallery render) at once across all lanes. Delegated lanes do not
  type-check. Test runners run single-worker (`-p no:xdist`). At most three build lanes run at once.
- Run only the named test files, never the whole mintfig suite, never the 17-plate showcase.
- Do not commit, stash, reset or check out. The tree is shared with other lanes.
- Scratch files go to the scratchpad path in your prompt, not the repo.
- Raise `mintfig.ExplainError` (via `_core.fail`) for user-facing errors.
- New data in fixtures is either authored from published parameters (cite the source in a comment)
  or synthetic and named as such. Do not download datasets.

## C11. Datasets as arguments

A builder with a natural dataset takes it, or a path to a file holding it, as its first positional
argument, through `matter_kind(..., expand=fn)`:

| Kind | Accepts | Kind | Accepts |
| :--- | :--- | :--- | :--- |
| `xrd` | `Pattern` (done; see `diffraction._expand_pattern`) | `micrograph` | `Image` |
| `spectrum` | `Spectrum` | `crystal` | `Structure` |
| `cv` | `Echem` | `molecule3d` | `Structure` |
| `nyquist` | `Impedance` | | |

`expand(value)` receives the path or dataset and returns keyword arguments (use
`_core.load_dataset(value, <Type>, "<arg name>")`). The recorded spec holds the expanded arrays,
so a saved figure does not depend on the file. Units follow `mintmatter.io` conventions (Å, V, mA,
s; `Impedance.z_imag` is signed, so Nyquist plots `-z_imag`).

## Core API as built (authoritative signatures)

```python
# mintmatter._core
class Fact: quantity, value, unit="", item=None, method="", provenance="computed", text=None
    .sentence() -> str ; .to_dict() -> dict
QUANTITY_LABELS: dict[str, str]        # quantity -> plain label used by sentence(); kinds add theirs
class MatterCtx: theme, sizes, ctx, width_mm, dark, label_pt, tick_pt, annot_pt, fine_pt, min_lw, cell_rect
    .scale ; .width_em                 # cell width in label-size ems: ~36 at 89 mm, ~20 at 57 mm
    .lw(pt) ; .ms(pt) ; .area(pt2) ; .chem(text) ; .accent(i=0)
    .text_mm(text, pt, weight="normal") -> float
    .refit(ax) ; .axes_mm(ax) -> (w, h)
MatterInfo(kind, data, facts)          # ax._mintmatter
matter_kind(name, *, positional=(), example=None, expand=None)
matter_panel(kind, draw, *, title=None, label=None, unit=None, height_mm=64.0, min_height_mm=None,
             describe=..., facts=(), measure_note=None, data=None, issues=(), stretch=True) -> Panel
matter_kinds() -> dict[str, builder] ; facts(exp) -> dict[str, list[Fact]]
fail(message, fix_hint, *, rule="matter_bad_input") -> NoReturn
as_1d(value, name, *, min_len=2, allow_nan=False, positive=False) -> ndarray
as_2d(value, name, *, min_shape=(1, 2), allow_nan=False) -> ndarray
as_float(value, name, *, positive=False, minimum=None, maximum=None) -> float
as_range(value, name, *, increasing=True) -> (lo, hi)
as_pairs(value, name, *, second=str, within=None) -> list[tuple[float, Any]]
one_of(value, name, choices) -> str ; same_length(**arrays) -> int
check_supplied(computed: Fact, value, *, rel_tol=0.1, abs_tol=0.0, method=...) -> (Fact, issue | None)
is_dataset_like(value) -> bool ; load_dataset(value, expected, name) -> dataset
to_jsonable(value) ; from_jsonable(value)

# mintmatter._text
chem(text, form="mathtext" | "unicode" | "plain", *, formulas=True) -> str

# mintmatter._style
clean_axes(ax, m, ...) ; annotate_box(...)     # read the module for the exact options
```

## Converting a panel module (distilled from `diffraction.py`, the reference)

1. Write `_example_<kind>()` returning small, deterministic, JSON-friendly keyword arguments
   (lists, not arrays). Synthetic data is named as synthetic.
2. Decorate with `@matter_kind("<kind>", positional=(...), example=_example_<kind>)`. Keep every
   existing parameter name and default; only add.
3. Validate first with the `as_*` helpers and `fail(msg, fix_hint)` for domain rules. NumPy and
   Matplotlib must never be the one to raise.
4. Compute facts from the data. For each caller-supplied value of a computable quantity, call
   `check_supplied(computed_fact, value, rel_tol=...)`, keep the returned supplied `Fact`, and pass
   any issue into `issues=`.
5. `_draw(ax, m)` starts with `clean_axes(ax, m, ...)`. Set limits, ticks and axis labels
   (`fontsize=m.label_pt`), then call `m.refit(ax)`; only after that measure with
   `m.axes_mm(ax)` / `m.text_mm(...)` to place text.
6. Every size comes from the context: `lw=m.lw(x)`, `ms=m.ms(x)`, `s=m.area(x)`,
   `fontsize=m.annot_pt | m.tick_pt | m.label_pt`, never below `m.fine_pt`. No numeric literal for
   those keywords, including `lw=0` (use `edgecolor="none"`).
7. In-axes text goes through `m.chem(...)`. Title, label, unit and `measure_note` may carry the
   light markup; `matter_panel` converts them. Headers cannot hold mathtext (mintfig blocks `$`),
   so letter subscripts are written inline there (`Rwp`, `Eg`).
8. Put the series key in `measure_note` ("observed (circles), calculated (line)"), not in a boxed
   in-plot legend. `measure_note` describes the science and the encoding, never the renderer.
   Coloured text uses `m.ctx.text_color(colour)`.
9. Pass `data={...}` with the validated arrays and derived values. Remove the module's
   `_mintchem_*` flags; the audit lane rewrites `audit.py` afterwards, so leave that file alone and
   list in your report what each kind now exposes in `data`.
10. When the cell is narrow (`m.width_em` below about 24), simplify: drop insets and secondary
    annotations, shorten labels, switch crowded labels to vertical. Look at the 57 mm and 89 mm
    renders, not only the test result.

## C12. Agent surface

All of it works from JSON and file paths, returns structured results, and raises
`ExplainError` with a `fix_hint`. Exit codes follow mintfig: `0` ship, `1` fix, `2` error.

```python
# mintmatter.agent (re-exported from mintmatter)
inspect(path) -> dict          # what a file holds: dataset type, the numbers an agent can cite
                               # (formula, space group, cell, atom count; x range, point count,
                               # strongest peaks; cycles, scan range ...), suggested kind and call
auto(path_or_dataset, **kwargs) -> Panel     # picks the kind from the dataset type
figure(spec_or_panels, *, files=None, takeaway=None, journal=None, columns="double",
       mode="explain", style=None, out=None, bundle=None) -> dict
                               # {ship, issues, facts, alt_text, caption, spec, paths, size_mm}
edit(figure, *, takeaway=None, journal=None, columns=None, mode=None, style=None,
     panels=None, drop=None, out=None) -> dict
                               # figure: spec dict, spec .json, or a PNG with an embedded spec;
                               # panels={"a": {"zone_axis": [0, 0, 1]}} re-runs that builder with
                               # the stored arguments patched
# mintmatter.schema
schema(kind=None) -> dict      # JSON Schema per kind from the builder signature, with its example
```

- CLI `mintmatter`: `inspect <file>`, `plot <files...>`, `schema [kind]`, `kinds`, `check <target>`
  (`--review OUT [--fixed]` for specs and PNGs), `edit <figure>`; every command takes `--json`.
  `figure`/`edit` (and `plot`/`edit`, the MCP tools) also take `width` (no journal), `source`,
  `kicker`, `subtitle`, `layout`, kept in the spec.
- MCP: four tools, `matter_inspect`, `matter_figure`, `matter_check` (optional `review`,
  `review_fixed`), `matter_edit`, registered into
  mintfig's server through a new entry-point group `mintfig.mcp` (mintfig gains
  `register_tool(definition, handler)`; mintmatter provides `mintmatter.mcp:register`).
- Skill: `skills/mintmatter/SKILL.md`, under 12 kB, with a picker keyed by the
  question being asked; `llms.txt`.

## C13. New panel kinds (Phase 4)

Same acceptance as C3. New kinds live in new modules, one family per module; they are not added to
existing panel modules. Each also needs at least one test that checks a computed fact against a
value known from how the fixture data was made.

| Module | Kinds |
| :--- | :--- |
| `battery.py` | `gcd` (voltage vs capacity by cycle), `dqdv`, `cycling` (capacity retention and coulombic efficiency), `rate_capability` |
| `kinetics.py` | `lsv` (polarisation curves), `tafel` |
| `xas.py` | `xanes`, `exafs` (k-space and R-space) |
| `insitu.py` | `pattern_stack` (stacked or waterfall patterns, in-situ series) |
| `eds.py` | `eds_map` (composite elemental map), `line_profile` |
| `dynamics.py` | `phonon` (dispersion with DOS), `rdf`, `msd` |
| `ml.py` | `learning_curve`, `parity_density` (10⁵–10⁶ points, rasterised density) |
| `phase.py` | `phase_diagram` (binary T–x), `pourbaix` |

## C14. `Panel.quantities` (what the claim check binds)

`matter_panel` sets `panel.quantities = [fact_quantity(f) for f in facts]` (numeric facts only):

```python
{"name": "Charge-transfer resistance Rct", "value": 42.18, "unit": "Ω cm²", "item": "Bare Ni foam",
 "aliases": ["Rct", "charge transfer", ...], "provenance": "computed" | "supplied",
 "how": "value" | "relative" | "difference" | "ratio", "quantity": "r_ct"}
```

- `name` is the `QUANTITY_LABELS` label; `aliases` are `CLAIM_ALIASES[quantity]` plus the
  label's head and symbol. A kind adds words with `CLAIM_ALIASES.update(...)`.
- mintfig's claim check (`src/mintfig/epistemic.py`, extension pools only) binds a takeaway
  number to a quantity its clause names, else by item and unit, else by unit when one computed
  quantity in the figure has that unit. A number stated as a condition ("at 0.90 V", "after 2 h")
  never binds by unit alone; a number followed by a count noun ("30,000 components") binds only
  to a count. "X per Y" reads as the unit X Y⁻¹ (decade → dec, gram → g, second → s, atom,
  cycle, formula unit → f.u.).
- A bound number that disagrees is `claim_number_mismatch` (blocks `ship` under strict claims,
  the mintmatter default); an unbound one is `claim_number_unverified`, never passed. A supplied
  value cannot confirm what the computed one contradicts.

## C15. Core hooks (`_core.py`)

```python
matter_kind(name, *, positional=(), example=None, expand=None, spec=None)
matter_panel(..., height_mm=float | f(w) | f(w, sizes) | f(w, sizes, text_mm), frames=None, ...)
rebuild(kind, arguments) -> Panel        # the builder again from stored (patched) arguments
kind_arguments(kind) -> tuple[str, ...]  # the argument names it accepts
data(panel_or_figure) -> dict            # a panel's audit data (public view of matter_data)
```

- `expand(value)` receives a dataset, a path, or a list of them (`is_dataset_series`) and
  returns keyword arguments, or `None` to leave the call alone.
- `spec(recorded, panel) -> dict` rewrites the recorded spec once the panel is built (a compact
  form: `parity_density`'s binned counts, `micrograph`'s image at its natural integer width).
  It must return arguments the builder accepts.
- Required spec keys (mintfig's loader and `schema()["required"]`) are the positional arguments
  without a default; `parity_density` (`binned=`) and `line_profile` (`maps=`) have none.
- `height_mm` as a callable gets the cell width in screen mm (multiply by `sizes.scale` for
  print) and returns screen mm; the three-argument form also gets `text_mm(text, pt,
  weight="normal")`, the printed width of text as `MatterCtx.text_mm` measures it.
- `frames(ctx, ax, rect) -> [(axes, bbox), ...]` lists extra axes mintfig refits with the panel.
- A stretching panel with no `min_height_mm` may be compressed to max(`MIN_READABLE_MM` = 30,
  half its natural height) screen mm when the figure is too tall for its target.
- Draw callbacks report an advisory with `m.advise(message, fix_hint, rule=...)`, never by
  appending to `m.ctx.issues`; `_style.advise_dropped(m, label, what)` for a dropped label.
- Modules do not import each other's private helpers; shared ones live in `_style.py` / `_core.py`.

## C16. Where a finding points (`where`)

An audit issue may carry `where = {"part": "xaxis" | "yaxis" | "image" | "colorbar" | "text" |
"inset" | "axes", "text": ..., "axes_compared": [i, j, ...]}` (any subset). A rule registered
with `rule(..., part=...)` gives every finding that part; a message built with
`rules.finding(message, part=, text=, axes_compared=)` carries its own. `mm.review` anchors a
marker from `where` and falls back to reading the message when it is absent. `check_matter`
reports a mintfig finding that repeats a mintmatter one (`audit.SAME_DEFECT`) once, as the
mintmatter finding, with the other listed under `duplicates`.

## C17. Label placement (`_style.py`)

- `LabelPlacer(ax, m, pt=None, *, margin_mm=0.5)`: build after limits are final and `m.refit`
  has run. Obstacles in canvas mm: `add_points(x, y, r_mm)`, `add_line(x, y, r_mm)`,
  `add_path(x, y, width_mm)`, `add_zero_line()`, `add_box_mm(box)`.
- `place(Label(x, y, text, color, weight, prefs, gap_mm, optional, leaders), tiers=...) -> Spot`
  tries `prefs` (names in `LABEL_DIRS`) at growing distances, then (nothing usable near) up to
  three label heights further; draw it with `draw_label(ax, m, spot, pt)`. `None` for an
  optional label with no clear spot, and for any label whose least-bad spot would cover another
  label (the placer reports that one as `matter_label_dropped`).
- `place_offsets(anchor, lines, pt, offsets, *, weight, leader_from) -> (x, y, ha, va, leader)`
  takes the first clear caller-ordered offset (`ring_offsets(step_mm)`); `None` when none is clear.
- `place_peak_tags(ax, m, x, curves, tags, ylim, xlim)` puts reflection labels over peaks.
- A label with no clear spot is not drawn; report it with `advise_dropped`. `NARROW_EM`
  (24 label ems) is where a panel simplifies.

## C18. Slide targets (`slides.py`)

- `slide_16x9` (`16x9`, `16:9`, `widescreen`; 338.67 × 190.5 mm, 1920 px at 1x) and `slide_4x3`
  (`4x3`, `4:3`, `standard`; 254 × 190.5 mm, 1440 px) are `JournalSpec`s built in mintmatter and
  registered as profiles (default style `mintfig`); mintfig's `JOURNALS` is not touched. The bare
  word `slide` is not an alias (mintfig's 240 mm `width="slide"`).
- Regions (width presets) are computed: 4% side margins, 3% gutters; `full`, `two_thirds`,
  `half`, `third`. The default region is `two_thirds`: `double` -> `two_thirds`, `single` ->
  `half`. `max_height_mm` = height × 0.74 (title band 20%, bottom margin 6%);
  `max_page_height_mm` = height × 0.88. `slide_regions(target)` returns widths in mm and 1x px.
- Type and strokes (house defaults): body 18, tick and legend 16, panel label 20 bold, min 14,
  max 28 pt; axes 1.25, data 2.5, min 0.75 pt; PNGs at 288 dpi (2x).
- An explain figure is laid out on `SlideTarget.headline_spec` (`max_height_mm` = the page
  height: its headline is the slide's title); a manuscript figure on the registered spec. On a
  slide target the render result also has `.title` (takeaway), `.notes` (caption) and `.size_px`
  (1x); the agent payload adds `size_px`.
- The gate (`slides.slide_findings`, called by `check_matter`, so `Manuscript.audit` and the
  payload apply it): `matter_slide_overflow` (blocking; the height the content needs, the
  manuscript strip's squeeze undone) replaces mintfig's chat-worded `too_tall`;
  `hairline_strokes` blocks; more than three panels is `matter_slide_many_panels` (warning;
  mintfig's `many_panels` folds into it). Panels never special-case a slide: they respond to
  `m.width_em` and `m.scale`.
