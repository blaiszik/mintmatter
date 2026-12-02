"""mintmatter's MCP tools, added to ``mintfig mcp`` through the ``mintfig.mcp`` entry point.

``register()`` adds four tools: ``matter_inspect`` (reads a data file), ``matter_figure``
(reads data files, builds and checks a figure), ``matter_check`` (rebuilds a saved figure,
or executes a script or notebook in a subprocess) and ``matter_edit`` (re-renders a saved
figure with changes). Results follow mintfig's shape: a text summary, the PNG as image
content and ``structuredContent``; figures also show in the ``ui://mintfig/figure`` App.
"""

from __future__ import annotations

import base64
import contextlib
import json
import os
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from .slides import REGIONS as SLIDE_REGIONS

__all__ = ["register", "tool_definitions"]

_FIGURE_SUFFIXES = (".png", ".pdf", ".svg", ".json")
_SPEC_SUFFIXES = (".json", ".png")
_SCRIPT_SUFFIXES = (".py", ".ipynb")

_READS = {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}
_WRITES = {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": True, "openWorldHint": False}
_EXECUTES = {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False, "openWorldHint": True}

_STRICT_CLAIMS = {
    "type": "boolean",
    "default": True,
    "description": ("A takeaway number the data contradicts blocks ship (default true, as in mintmatter); "
                    "false makes it a warning."),
}


def _enums() -> tuple[list[str], list[str]]:
    from mintfig.themes import THEMES

    from .journals import _valid_names

    return _valid_names(), list(THEMES)


def tool_definitions() -> list[dict[str, Any]]:
    """The four tool definitions (JSON Schema inputs, annotations, App metadata)."""
    from mintfig.mcp_server import APP_RESOURCE_URI

    journals, styles = _enums()
    ui = {"ui": {"resourceUri": APP_RESOURCE_URI}, "ui/resourceUri": APP_RESOURCE_URI}
    out_desc = ("Optional file to write: .png (the spec is embedded, so matter_edit can reopen it), .pdf, .svg, "
                "or .json (the spec alone). An existing file is overwritten only if it has the same suffix.")
    figure_props: dict[str, Any] = {
        "takeaway": {"type": "string", "description": (
            "One sentence stating the finding with its number, taken from the facts (matter_inspect or a "
            "previous result). Omit it and the title only names what is shown; no claim is invented.")},
        "journal": {"type": "string", "enum": journals, "description": (
            "Build at this journal's exact column width and type scale (nature, science, acs/jacs, wiley, "
            "rsc, aps/prb, ...), or for a slide (slide_16x9, slide_4x3). Omit for a screen figure.")},
        "columns": {"oneOf": [{"type": "string", "enum": ["single", "mid", "double", *SLIDE_REGIONS]},
                              {"type": "number"}],
                    "description": ("Journal width: single, mid, double (default) or millimetres; on a slide "
                                    "target a region: full, two_thirds, half, third.")},
        "width": {"oneOf": [{"type": "string"}, {"type": "number"}], "description": (
            "No journal: the screen width, a mintfig preset (chat, slide (default) ...) or millimetres.")},
        "source": {"type": "string", "description": (
            "The source line (data provenance, 'synthetic'), kept as written; a manuscript moves it into the caption.")},
        "kicker": {"type": "string", "description": "A short line above the headline."},
        "subtitle": {"type": "string", "description": "A line under the headline."},
        "layout": {"type": "array", "items": {"type": "array", "items": {"type": "string"}},
                   "description": "Panel rows by key, e.g. [[\"a\", \"b\"], [\"c\", \"c\"]]."},
        "mode": {"type": "string", "enum": ["explain", "manuscript"], "description": (
            "explain (default): headline above the panels, for chat and slides. manuscript (needs journal): "
            "panel tags only, the takeaway moved into the caption.")},
        "style": {"type": "string", "enum": styles, "description": "Visual style (default: the journal's)."},
        "strict_claims": _STRICT_CLAIMS,
        "out": {"type": "string", "description": out_desc},
    }
    panel_item = {
        "type": "object",
        "description": (
            'A panel: {"kind": "matter.xrd", ...builder arguments} (schemas: `mintmatter schema <kind>`), or '
            '{"file": "scan.xye", "kind"?: ..., ...arguments}: "file" (read from disk) stands in for the data '
            "arguments and, with no kind, picks one from the data type."),
        "properties": {"kind": {"type": "string"}, "file": {"type": "string"}},
        "additionalProperties": True,
    }
    return [
        {
            "name": "matter_inspect",
            "title": "Inspect a Materials or Chemistry Data File",
            "description": (
                "Reads a data file from disk (CIF, POSCAR/CONTCAR, XYZ/extXYZ, .xy/.xye/.csv pattern, JCAMP-DX, "
                "BioLogic .mpt, Gamry .DTA, TIFF micrograph) and reports what it holds before you write about it: "
                "the dataset type and the numbers worth citing, computed from the file (formula, space group, "
                "cell and volume, coordination polyhedra; 2θ range, wavelength and strongest peaks with d-spacings; "
                "technique, cycles, potential window, scan rate; frequency span; pixel size and field of view), "
                "the suggested panel kind and a ready-to-use panel spec for matter_figure. Renders and writes nothing."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Path of the data file to read."}},
                "required": ["path"],
            },
            "annotations": dict(_READS),
        },
        {
            "name": "matter_figure",
            "title": "Build a Checked Materials Figure",
            "description": (
                "Builds a publication-grade materials or chemistry figure from data files and/or panel specs and "
                "checks it. Reads the data files you name from disk. Each file becomes the panel for its data type "
                "(structure -> crystal, molecule -> molecule3d, 2θ pattern -> xrd, spectrum, CV, impedance -> "
                "nyquist, micrograph). Returns ship (deliver only when true), issues each with a fix_hint, facts "
                "per panel computed from the data (quote these, never retype a number), alt text, a drafted "
                "caption, the full spec (pass it to matter_edit to change the figure without resending data), "
                "the PNG and the interactive viewer. Writes files only when out or bundle is given."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "files": {"oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}, "minItems": 1}],
                              "description": "Data file path(s), one panel each, in order."},
                    "panels": {"type": "array", "minItems": 1, "items": panel_item,
                               "description": "Panel specs, before the files' panels."},
                    **figure_props,
                    "bundle": {"type": "string", "description": (
                        "Optional folder for a submission bundle (PDF, SVG, preview, caption, report, mintmatter.json).")},
                },
            },
            "annotations": dict(_WRITES),
            "_meta": dict(ui),
        },
        {
            "name": "matter_check",
            "title": "Check a Materials Figure, Script or Notebook",
            "description": (
                "Checks a figure. A .json figure spec or a .png written by matter_figure/matter_edit (it carries "
                "its spec) is read from disk, rebuilt and audited: ship gate, materials rules, facts, PNG. A .py "
                "script or .ipynb notebook is run and every figure it draws is audited: this executes the file's "
                "code: it runs in a subprocess with a timeout and closed stdin, but with this server's user "
                "permissions, so it is not a sandbox. Only call it on files you would run yourself."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "A figure .json/.png, or a .py script / .ipynb notebook."},
                    "claim": {"type": "string", "description": "Scripts only: the sentence to check against the data."},
                    "python": {"type": "string", "description": (
                        "Scripts only: the project's Python interpreter (e.g. /path/to/.venv/bin/python), when the "
                        "script imports packages not installed where this server runs.")},
                    "strict_claims": _STRICT_CLAIMS,
                    "review": {"type": "string", "description": (
                        "Figure specs and PNGs only: also write the review sheet here (.png or .pdf): the figure "
                        "with each finding pinned by a numbered marker to the part it concerns, and the list. "
                        "structuredContent.review gives the path, the numbered findings and the text list.")},
                    "review_fixed": {"type": "boolean", "default": False, "description": (
                        "With review: a before/after sheet; mm.fix is applied to a copy and re-audited, showing "
                        "what was repaired and what still needs a person.")},
                },
                "required": ["path"],
            },
            "annotations": dict(_EXECUTES),
            "_meta": dict(ui),
        },
        {
            "name": "matter_edit",
            "title": "Edit a Materials Figure",
            "description": (
                "Re-renders a figure made by matter_figure with changes, without resending data: retarget "
                "(journal, columns, mode, style), change or clear the takeaway, drop panels, or patch one panel's "
                "builder arguments, e.g. panels={\"a\": {\"zone_axis\": [0, 0, 1]}} to view a crystal down [001]. "
                "figure is the spec from a previous result, or a .json/.png path read from disk. Unknown panel "
                "keys or arguments are errors naming the valid ones. Returns the same result as matter_figure."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "figure": {"oneOf": [{"type": "string"}, {"type": "object"}],
                               "description": "The spec object from a previous result, or a path to its .json / .png."},
                    "panels": {"type": "object", "additionalProperties": {"type": "object"}, "description": (
                        'Per-panel argument patches by panel key: {"a": {"zone_axis": [0, 0, 1]}}; null removes '
                        "an argument (back to its default).")},
                    "drop": {"oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}],
                             "description": "Panel key(s) to remove (keys as in the figure given)."},
                    **figure_props,
                },
                "required": ["figure"],
            },
            "annotations": dict(_WRITES),
            "_meta": dict(ui),
        },
    ]


# --------------------------------------------------------------------------- #
# Argument hygiene
# --------------------------------------------------------------------------- #


def _input_error(message: str, fix_hint: str, rule: str = "invalid_argument") -> Exception:
    from mintfig.mcp_server import ToolInputError

    return ToolInputError(message, fix_hint=fix_hint, rule=rule)


def _read_path(raw: Any, tool: str, arg: str, suffixes: Sequence[str] | None = None) -> Path:
    """A regular file to read; a symlink is judged by what it points to."""
    if not isinstance(raw, str) or not raw.strip():
        raise _input_error(f"{tool} '{arg}' must be a file path string.", "Pass the path of an existing file.")
    given = Path(raw.strip()).expanduser()
    if not given.exists():
        raise _input_error(f"{tool}: file does not exist: {given}",
                           f"Check the path (relative paths start from {Path.cwd()}).", rule="file_not_found")
    real = given.resolve()
    if not real.is_file():
        raise _input_error(f"{tool}: {given} is not a regular file.", "Pass a file, not a folder or device.")
    if suffixes is not None and (given.suffix.lower() not in suffixes or real.suffix.lower() != given.suffix.lower()):
        raise _input_error(
            f"{tool} '{arg}' must be a {', '.join(suffixes)} file, not {given.name!r}"
            + (f" (it resolves to {real.name!r})" if real.name != given.name else "") + ".",
            f"Pass a {' or '.join(suffixes)} file.", rule="unsupported_file_type")
    return real


def _out(raw: Any, tool: str) -> str | None:
    from mintfig.mcp_server import _validate_out

    path = _validate_out(raw, tool)
    if path is not None and Path(path).suffix.lower() not in _FIGURE_SUFFIXES:
        raise _input_error(f"{tool} 'out' must end in {', '.join(_FIGURE_SUFFIXES)}.",
                           "Write the figure as .png (spec embedded), .pdf or .svg, or the spec as .json.",
                           rule="invalid_out")
    return path


def _review_out(raw: Any) -> str | None:
    """matter_check's ``review``: a .png or .pdf path mintfig's ``out`` rules allow."""
    from mintfig.mcp_server import _validate_out

    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    if not isinstance(raw, str) or Path(raw.strip()).suffix.lower() not in (".png", ".pdf"):
        raise _input_error("matter_check 'review' must be a path ending in .png or .pdf.",
                           "Name the sheet review.png or review.pdf.", rule="invalid_out")
    return _validate_out(raw, "matter_check")  # the folder and overwrite rules of 'out'


def _bundle_dir(raw: Any, tool: str) -> str | None:
    """A folder to write a bundle into: an existing folder, or a new one under the working
    directory or the system temp directory (the rule mintfig applies to ``out``)."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    if not isinstance(raw, str):
        raise _input_error(f"{tool} 'bundle' must be a folder path string.", "Pass a folder such as 'figure_bundle'.")
    given = Path(raw.strip()).expanduser()
    if not given.is_absolute():
        given = Path.cwd() / given
    real = given.resolve()
    if real.exists() and not real.is_dir():
        raise _input_error(f"{tool} 'bundle' {real} exists and is not a folder.", "Choose a new folder name.",
                           rule="invalid_out")
    if not real.exists():
        roots = [Path.cwd().resolve(), Path(tempfile.gettempdir()).resolve()]
        if not any(real == r or r in real.parents for r in roots):
            raise _input_error(f"{tool} will not create the folder {real} outside the working directory.",
                               "Write into an existing folder, or a new one under the working directory.",
                               rule="invalid_out")
    return str(real)


def _strict(args: Mapping[str, Any]) -> bool:
    """``strict_claims`` of a call: true unless the caller passed false."""
    value = args.get("strict_claims")
    if value is not None and not isinstance(value, bool):
        raise _input_error("'strict_claims' must be true or false.", "Pass strict_claims=false for a warning.")
    return True if value is None else value


def _figure_kwargs(args: Mapping[str, Any], tool: str) -> dict[str, Any]:
    kw: dict[str, Any] = {k: args[k] for k in ("takeaway", "journal", "columns", "mode", "style", "width", "source",
                                               "kicker", "subtitle", "layout") if args.get(k) is not None}
    kw["strict_claims"] = _strict(args)
    out = _out(args.get("out"), tool)
    if out is not None:
        kw["out"] = out
    return kw


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #


def _figure_result(payload: Any, tool: str, *, review: Mapping[str, Any] | None = None) -> dict[str, Any]:
    import matplotlib.pyplot as plt
    from mintfig.mcp_server import explanation_result

    from .agent import png_bytes

    obj = payload.figure
    exp = getattr(obj, "explanation", obj)
    try:
        data = json.loads(json.dumps(dict(payload), default=str))
        data["tool"] = tool
        if review is not None:
            data["review"] = json.loads(json.dumps(dict(review), default=str))
        brief = {
            "tool": tool,
            "ship": data["ship"],
            "takeaway": data["takeaway"],
            "issues": [{k: i.get(k) for k in ("rule", "severity", "blocks_ship", "message", "fix_hint")} for i in data["issues"]],
            "advisories": [{k: a.get(k) for k in ("rule", "message", "fix_hint")} for a in data["advisories"]],
            "facts": {key: [f.get("sentence") for f in fl] for key, fl in data["facts"].items()},
            "caption": data["caption"],
            "size_mm": data["size_mm"],
            "journal": data["journal"],
            "columns": data["columns"],
            "mode": data["mode"],
            "paths": data["paths"],
            "spec": "in structuredContent.spec (pass it to matter_edit as 'figure')",
        }
        if review is not None:
            brief["review"] = {"path": review["path"], "text": review["text"]}
        png = base64.b64encode(png_bytes(obj)).decode("ascii")
        return explanation_result(exp, tool_name=tool, extra_structured=data, summary=brief, png_b64=png)
    finally:
        plt.close(obj.fig)


def _text_result(lines: Sequence[str], structured: Mapping[str, Any]) -> dict[str, Any]:
    body = "\n".join(lines) + "\n\n```json\n" + json.dumps(structured, indent=2, ensure_ascii=False, default=str) + "\n```"
    return {"isError": False, "content": [{"type": "text", "text": body}], "structuredContent": dict(structured)}


# --------------------------------------------------------------------------- #
# Handlers
# --------------------------------------------------------------------------- #


def _tool_inspect(args: Mapping[str, Any]) -> dict[str, Any]:
    from .agent import inspect

    path = _read_path(args.get("path"), "matter_inspect", "path")
    info = inspect(path)
    lines = [f"matter_inspect {Path(info['path']).name}: {info['dataset']} -> {info['suggested_kind'] or 'no registered kind'}",
             info["summary"], *(f"- {f['sentence']}" for f in info["facts"]), *(f"Note: {n}" for n in info["notes"])]
    return _text_result(lines, {"tool": "matter_inspect", **info})


def _tool_figure(args: Mapping[str, Any]) -> dict[str, Any]:
    from mintfig.mcp_server import _ensure_agg_backend

    from .agent import figure

    _ensure_agg_backend()
    files = args.get("files")
    if isinstance(files, str):
        files = [files]
    if files is not None:
        if not isinstance(files, list) or not files:
            raise _input_error("matter_figure 'files' must be a path or a non-empty list of paths.",
                               "Pass files=['structure.cif', 'scan.xye'].")
        files = [str(_read_path(f, "matter_figure", "files")) for f in files]
    panels = args.get("panels")
    if panels is not None and (not isinstance(panels, list) or not all(isinstance(p, Mapping) for p in panels)):
        raise _input_error("matter_figure 'panels' must be a list of panel spec objects.",
                           'Pass panels=[{"kind": "matter.xrd", ...}] or [{"file": "scan.xye"}].')
    if not files and not panels:
        raise _input_error("matter_figure needs 'files' or 'panels'.",
                           "Pass files=['structure.cif'] (see matter_inspect) or panel specs.", rule="missing_argument")
    kw = _figure_kwargs(args, "matter_figure")
    bundle = _bundle_dir(args.get("bundle"), "matter_figure")
    if bundle is not None:
        kw["bundle"] = bundle
    payload = figure(list(panels) if panels else None, files=files, **kw)
    return _figure_result(payload, "matter_figure")


@contextlib.contextmanager
def _matter_check_env() -> Iterator[None]:
    """Point mintfig's script/notebook runner at ``mintmatter.audit:check_matter``."""
    prev_fn = os.environ.get("MINTFIG_CHECK_FN")
    prev_pp = os.environ.get("PYTHONPATH")
    matter_root = str(Path(__file__).resolve().parents[1])
    os.environ["MINTFIG_CHECK_FN"] = "mintmatter.audit:check_matter"
    pp_parts = [p for p in (prev_pp or "").split(os.pathsep) if p]
    if matter_root not in pp_parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([matter_root, *pp_parts])
    try:
        yield
    finally:
        if prev_fn is None:
            os.environ.pop("MINTFIG_CHECK_FN", None)
        else:
            os.environ["MINTFIG_CHECK_FN"] = prev_fn
        if prev_pp is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = prev_pp


def _tool_check(args: Mapping[str, Any]) -> dict[str, Any]:
    from mintfig.mcp_server import MCPServer, _ensure_agg_backend

    from .agent import figure, load_spec

    raw = args.get("path")
    suffix = Path(str(raw or "")).suffix.lower()
    review_out = _review_out(args.get("review"))
    fixed = args.get("review_fixed")
    if fixed is not None and not isinstance(fixed, bool):
        raise _input_error("matter_check 'review_fixed' must be true or false.", "Pass review_fixed=true or omit it.")
    if fixed and review_out is None:
        raise _input_error("matter_check 'review_fixed' needs 'review' (the sheet to write).",
                           "Pass review='review.png' with review_fixed=true.", rule="missing_argument")
    if suffix in _SCRIPT_SUFFIXES and review_out is not None:
        raise _input_error(
            f"matter_check 'review' works on figure specs (.json) and PNGs written by matter_figure, not on a {suffix} file.",
            "Drop 'review' to check the script, or call mm.review(fig, out='review.png') on the figure it draws.",
            rule="unsupported_file_type")
    if suffix in _SCRIPT_SUFFIXES:
        # mintfig's own check runner with mintmatter's domain audit hook: same suffix/symlink
        # rules, interpreter validation, timeout, subprocess with closed stdin, and PNG previews.
        from mintfig.mcp_server import _strict_claims_env

        sub = {k: args[k] for k in ("path", "claim", "python") if args.get(k) is not None}
        with _strict_claims_env(_strict(args)), _matter_check_env():
            result = MCPServer(plugins=False)._tool_mint_check(sub)
        result["structuredContent"]["tool"] = "matter_check"
        first = result["content"][0]
        first["text"] = first["text"].replace("mint_check [", "matter_check [", 1)
        return result
    _ensure_agg_backend()
    path = _read_path(raw, "matter_check", "path", (*_SPEC_SUFFIXES, *_SCRIPT_SUFFIXES))
    payload = figure(load_spec(path), strict_claims=_strict(args))
    brief = None
    if review_out is not None:
        from .review import review, review_brief

        brief = review_brief(review(payload.figure, out=review_out, fixed=bool(fixed)))
    return _figure_result(payload, "matter_check", review=brief)


def _tool_edit(args: Mapping[str, Any]) -> dict[str, Any]:
    from mintfig.mcp_server import _ensure_agg_backend

    from .agent import edit

    _ensure_agg_backend()
    target = args.get("figure")
    if isinstance(target, str):
        target = str(_read_path(target, "matter_edit", "figure", _SPEC_SUFFIXES))
    elif not isinstance(target, Mapping):
        raise _input_error("matter_edit 'figure' must be a spec object or a .json/.png path.",
                           "Pass the 'spec' of a previous matter_figure result, or the file it wrote.")
    kw = _figure_kwargs(args, "matter_edit")
    if args.get("panels") is not None:
        kw["panels"] = args["panels"]
    if args.get("drop") is not None:
        kw["drop"] = args["drop"]
    payload = edit(target, **kw)
    return _figure_result(payload, "matter_edit")


_HANDLERS = {
    "matter_inspect": _tool_inspect,
    "matter_figure": _tool_figure,
    "matter_check": _tool_check,
    "matter_edit": _tool_edit,
}


def register() -> None:
    """Add the four tools to mintfig's MCP server (the ``mintfig.mcp`` entry point)."""
    from mintfig.mcp_server import register_tool

    for definition in tool_definitions():
        register_tool(definition, _HANDLERS[definition["name"]], replace=True)
