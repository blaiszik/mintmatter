"""``mintmatter``: inspect data files, build, check and edit materials figures from a shell.

Exit codes follow mintfig: ``0`` ship (or success), ``1`` the figure needs a fix, ``2`` an
error (bad input, unreadable file, failing script). Every command takes ``--json``; under
``--json`` errors are JSON on stdout too. Colour is on only for a terminal (``--no-color``,
``NO_COLOR`` and ``TERM=dumb`` turn it off; ``FORCE_COLOR`` turns it on for a pipe).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

__all__ = ["main"]

_SCHEMA_VERSION = "0.2"
_EPILOG = (
    "Exit codes: 0 ship (or success), 1 the figure needs a fix, 2 error. "
    "Loop: mintmatter inspect FILE -> mintmatter plot FILES --takeaway '...' --out fig.png -> "
    "mintmatter edit fig.png --set a.zone_axis=[0,0,1] --journal jacs --columns single --out fig2.png."
)


# --------------------------------------------------------------------------- #
# Output helpers
# --------------------------------------------------------------------------- #


def _use_color(no_color: bool) -> bool:
    """On for a TTY, off for a pipe (agents read pipes); the same rule as mintfig's CLI."""
    if no_color or os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("TERM", "").strip().lower() == "dumb":
        return False
    force = os.environ.get("FORCE_COLOR", "").strip().lower()
    if force:
        return force not in {"0", "false", "no"}
    try:
        return sys.stdout.isatty()
    except (AttributeError, ValueError):
        return False


class _Out:
    def __init__(self, color: bool) -> None:
        self.color = color

    def paint(self, text: str, code: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.color else text

    def verdict(self, ship: bool) -> str:
        return self.paint("SHIP", "1;32") if ship else self.paint("FIX", "1;31")


def _dump(payload: Any) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))


def _fail(args: argparse.Namespace, message: str, fix_hint: str, rule: str | None = None) -> int:
    if getattr(args, "as_json", False):
        payload: dict[str, Any] = {"schema_version": _SCHEMA_VERSION, "ok": False, "error": message, "fix_hint": fix_hint}
        if rule:
            payload["rule"] = rule
        _dump(payload)
    else:
        print(f"Error: {message}", file=sys.stderr)
        print(f"Fix hint: {fix_hint}", file=sys.stderr)
    return 2


def _columns(raw: str | None) -> str | float | None:
    if raw is None:
        return None
    try:
        return float(raw.lower().removesuffix("mm"))
    except ValueError:
        return raw


def _print_payload(payload: Mapping[str, Any], out: _Out) -> None:
    where = payload["paths"].get("figure") or payload["paths"].get("spec") or "(not saved; pass --out)"
    target = f"{payload['journal']}, {payload['columns']}, {payload['mode']}" if payload["journal"] else f"screen, {payload['mode']}"
    w, h = payload["size_mm"]
    print(f"{out.verdict(payload['ship'])}  {where}  {w} x {h} mm  ({target})")
    print(f"Takeaway: {payload['takeaway']}")
    for panel in payload["panels"]:
        print(f"  {panel['key']}  {panel['kind']}  {panel['title'] or ''}".rstrip())
        for fact in payload["facts"].get(panel["key"], [])[:8]:
            print(f"     - {fact.get('sentence')}")
    for issue in payload["issues"]:
        mark = out.paint("blocks ship", "31") if issue.get("blocks_ship") else issue.get("severity", "warning")
        print(f"Issue [{issue.get('rule')}, {mark}]: {issue.get('message')}")
        print(f"  fix: {issue.get('fix_hint')}")
    for adv in payload["advisories"]:
        print(f"Advisory [{adv.get('rule')}]: {adv.get('message')}")
        print(f"  fix: {adv.get('fix_hint')}")
    print(f"Caption: {payload['caption']}")
    if payload["paths"].get("bundle"):
        print(f"Bundle: {payload['paths']['bundle']}")


def _finish(payload: Any, args: argparse.Namespace, *, review: Mapping[str, Any] | None = None) -> int:
    import matplotlib.pyplot as plt

    fig = getattr(payload, "figure", None)
    if fig is not None:
        plt.close(fig.fig)
    data = dict(payload)
    if review is not None:
        data["review"] = dict(review)
    if args.as_json:
        _dump({"schema_version": _SCHEMA_VERSION, "ok": True, **data})
    else:
        _print_payload(data, _Out(_use_color(args.no_color)))
        if review is not None:
            print(f"Review sheet: {review['path']}")
            print(review["text"])
    return 0 if data["ship"] else 1


def _guard(fn: Any) -> Any:
    """Run a command; ExplainError (and unreadable input) becomes exit 2 with its fix hint."""

    def run(args: argparse.Namespace) -> int:
        from mintfig import ExplainError

        try:
            return fn(args)
        except ExplainError as exc:
            msg = str(exc).split(" Fix: ")[0]
            return _fail(args, msg, getattr(exc, "fix_hint", None) or "See the message above.", getattr(exc, "rule", None))
        except (OSError, ValueError) as exc:
            return _fail(args, f"{type(exc).__name__}: {exc}", "Check the paths and arguments, then run again.")

    return run


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #


@_guard
def _cmd_inspect(args: argparse.Namespace) -> int:
    from .agent import inspect

    info = inspect(args.file)
    if args.as_json:
        _dump({"schema_version": _SCHEMA_VERSION, "ok": True, **info})
        return 0
    out = _Out(_use_color(args.no_color))
    print(f"{out.paint(info['dataset'], '1')} ({info['format']}): {info['summary']}")
    for fact in info["facts"]:
        print(f"  - {fact['sentence']}")
    for note in info["notes"]:
        print(f"Note: {note}")
    if info["call"]:
        print(f"Suggested: {info['suggested_kind']} ({info['reason']})")
        print(f"  {info['call']['cli']}")
    else:
        print(f"Suggested: none ({info['reason']})")
    return 0


@_guard
def _cmd_plot(args: argparse.Namespace) -> int:
    from .agent import figure

    payload = figure(files=list(args.files), takeaway=args.takeaway, journal=args.journal,
                     columns=_columns(args.columns), mode=args.mode, style=args.style,
                     out=args.out, bundle=args.bundle, strict_claims=not args.no_strict_claims, **_extras(args))
    return _finish(payload, args)


def _patches(args: argparse.Namespace) -> dict[str, dict[str, Any]] | None:
    from mintfig import ExplainError

    patches: dict[str, dict[str, Any]] = {}
    if args.panels:
        try:
            loaded = json.loads(args.panels)
        except json.JSONDecodeError as exc:
            raise ExplainError(f"--panels is not valid JSON ({exc}).",
                               fix_hint='Pass --panels \'{"a": {"zone_axis": [0, 0, 1]}}\'.') from exc
        if not isinstance(loaded, dict):
            raise ExplainError("--panels must be a JSON object.", fix_hint='Pass --panels \'{"a": {"zone_axis": [0, 0, 1]}}\'.')
        patches.update({str(key): patch for key, patch in loaded.items()})  # edit() checks each patch
    for item in args.set or []:
        target, sep, raw = item.partition("=")
        key, dot, arg = target.partition(".")
        if not sep or not dot or not key or not arg:
            raise ExplainError(f"--set {item!r} is not PANEL.ARGUMENT=VALUE.",
                               fix_hint="Pass --set a.zone_axis=[0,0,1] (the value is JSON; a bare word is a string).")
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        if not isinstance(patches.get(key.strip()), dict):
            patches[key.strip()] = {}
        patches[key.strip()][arg.strip()] = value
    return patches or None


@_guard
def _cmd_edit(args: argparse.Namespace) -> int:
    from .agent import edit

    if args.out is None and not args.as_json:
        return _fail(args, "mintmatter edit needs --out <path> (or --json to print the edited spec).",
                     "Pass --out edited.png (the spec is embedded) or --out edited.json.")
    payload = edit(args.figure, takeaway=args.takeaway, journal=args.journal, columns=_columns(args.columns),
                   mode=args.mode, style=args.style, panels=_patches(args), drop=args.drop or None, out=args.out,
                   strict_claims=not args.no_strict_claims, **_extras(args))
    return _finish(payload, args)


@_guard
def _cmd_check(args: argparse.Namespace) -> int:
    path = Path(args.target).expanduser()
    suffix = path.suffix.lower()
    if suffix not in {".json", ".png", ".py", ".ipynb"}:
        return _fail(args, f"cannot check {path.name!r}: expected a figure .json or .png, a .py script or an .ipynb notebook.",
                     "For a data file run `mintmatter inspect FILE` or `mintmatter plot FILE`.")
    if not path.is_file():
        return _fail(args, f"file not found: {path}", "Check the path (relative paths resolve from the current directory).")
    review_out = Path(args.review).expanduser() if args.review else None
    if args.fixed and review_out is None:
        return _fail(args, "--fixed needs --review OUT (the before/after sheet to write).",
                     "Run `mintmatter check fig.png --review review.png --fixed`.")
    if review_out is not None and review_out.suffix.lower() not in {".png", ".pdf"}:
        return _fail(args, f"--review writes a .png or .pdf sheet, not {review_out.name!r}.",
                     "Name the sheet review.png or review.pdf.")
    if suffix in {".py", ".ipynb"}:
        if review_out is not None:
            return _fail(args, f"--review works on figure specs (.json) and PNGs written by mintmatter, not on a "
                         f"{suffix} file.",
                         "For a script, call mm.review(fig, out='review.png', fixed=True) on the figure it draws, "
                         "or check it here without --review.")
        return _check_script(args, path)
    from .agent import figure, load_spec

    payload = figure(load_spec(path), strict_claims=not args.no_strict_claims)
    review = None
    if review_out is not None:
        from .review import review as _review
        from .review import review_brief

        review = review_brief(_review(payload.figure, out=review_out, fixed=bool(args.fixed)))
    return _finish(payload, args, review=review)


def _check_script(args: argparse.Namespace, path: Path) -> int:
    from mintfig.figcheck import check_notebook, check_script, format_report

    runner = check_notebook if path.suffix.lower() == ".ipynb" else check_script
    try:
        reports = runner(path, claim=args.claim, python=args.python, isolated=True, timeout=args.timeout,
                         strict_claims=not args.no_strict_claims)
    except Exception as exc:  # noqa: BLE001 - the script's own failure is exit 2
        hint = getattr(exc, "fix_hint", None) or f"Run `python {path}` and fix the error, then check again."
        return _fail(args, f"the script failed: {type(exc).__name__}: {exc}", str(hint))
    if not reports:
        return _fail(args, "the script drew no figure", "Check that it creates a Matplotlib figure at top level.")
    if args.as_json:
        _dump({"schema_version": _SCHEMA_VERSION, "figures": reports})
    else:
        print("\n\n".join(format_report(r) for r in reports))
    return 0 if all(r["ship"] for r in reports) else 1


def _type_text(prop: Mapping[str, Any]) -> str:
    if "enum" in prop:
        return " | ".join(repr(v) for v in prop["enum"])
    if "anyOf" in prop:
        return " | ".join(_type_text(p) for p in prop["anyOf"])
    t = prop.get("type")
    if t == "array":
        if "prefixItems" in prop:
            return "[" + ", ".join(_type_text(p) for p in prop["prefixItems"]) + "]"
        items = prop.get("items")
        return f"list[{_type_text(items)}]" if items else "list"
    if t == "object":
        extra = prop.get("additionalProperties")
        return f"dict[str, {_type_text(extra)}]" if isinstance(extra, Mapping) and extra else "dict"
    if isinstance(t, list):
        return " | ".join(str(x) for x in t)
    return str(t) if t else "any"


@_guard
def _cmd_schema(args: argparse.Namespace) -> int:
    from .schema import schema

    if args.kind is None:
        kinds = schema()
        if args.as_json:
            _dump(kinds)
        else:
            width = max(len(k) for k in kinds)
            for kind, desc in kinds.items():
                print(f"{kind:<{width}}  {desc}")
        return 0
    sch = schema(args.kind)
    if args.as_json:
        _dump(sch)
        return 0
    print(f"{sch['title']}: {sch['description']}")
    print(f"Call: {sch['x-call']}")
    required = set(sch["required"])
    for name, prop in sch["properties"].items():
        if name == "kind":
            continue
        flag = "required" if name in required else f"default {json.dumps(prop.get('default'), ensure_ascii=False)}"
        print(f"  {name}: {_type_text(prop)}  ({flag})")
    if sch.get("examples"):
        print("Example:")
        print(json.dumps(sch["examples"][0], ensure_ascii=False)[:2000])
    return 0


@_guard
def _cmd_kinds(args: argparse.Namespace) -> int:
    from ._core import matter_kinds
    from .schema import schema

    builders = matter_kinds()
    rows = [{"kind": k, "positional": list(builders[k].positional), "description": d} for k, d in schema().items()]
    if args.as_json:
        _dump(rows)
        return 0
    width = max(len(r["kind"]) for r in rows)
    for r in rows:
        print(f"{r['kind']:<{width}}  {r['description']}")
    return 0


# --------------------------------------------------------------------------- #
# Parser
# --------------------------------------------------------------------------- #


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--json", action="store_true", dest="as_json", help="Print the result as JSON (errors too).")
    p.add_argument("--no-color", action="store_true", help="Never colour the output.")


def _strict_option(p: argparse.ArgumentParser) -> None:
    p.add_argument("--no-strict-claims", action="store_true",
                   help="A takeaway number that contradicts a computed fact is a warning, not a blocking error.")


def _figure_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--journal", "-j", default=None,
                   help="Build at this journal's exact width and type scale: nature, science, acs (jacs), wiley, rsc, aps (prb) ...; "
                        "or a slide: slide_16x9 (16:9), slide_4x3 (4:3).")
    p.add_argument("--columns", default=None,
                   help="single, mid, double (default) or millimetres; on a slide: full, two_thirds, half, third.")
    p.add_argument("--mode", choices=["explain", "manuscript"], default=None,
                   help="explain (headline; default) or manuscript (panel tags only, takeaway in the caption; needs --journal).")
    p.add_argument("--style", default=None, help="Visual style (default: the journal's).")
    p.add_argument("--takeaway", "-t", default=None,
                   help="One sentence stating the finding with a number from the facts. Omitted: a neutral title and an advisory.")
    p.add_argument("--out", "-o", default=None, help="Write .png (spec embedded), .pdf, .svg, or .json (spec only).")
    p.add_argument("--width", default=None,
                   help="No journal: a screen width, a mintfig preset (chat, slide ...) or millimetres.")
    p.add_argument("--source", default=None, help="The source line (kept as written; a manuscript puts it in the caption).")
    p.add_argument("--kicker", default=None, help="A short line above the headline.")
    p.add_argument("--subtitle", default=None, help="A line under the headline.")
    p.add_argument("--layout", default=None,
                   help="Panel rows as JSON ('[[\"a\", \"b\"], [\"c\", \"c\"]]') or 'a b; c c'.")
    _strict_option(p)


def _layout(raw: str | None) -> list[list[str]] | None:
    """``--layout``: JSON rows, or rows split by ';' with keys split by spaces or commas."""
    if raw is None:
        return None
    text = raw.strip()
    if text.startswith("["):
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
    return [[k for k in row.replace(",", " ").split() if k] for row in text.split(";") if row.strip()]


def _extras(args: argparse.Namespace) -> dict[str, Any]:
    """The figure settings beyond journal/columns/mode/style that a command was given."""
    out = {"width": _columns(args.width), "source": args.source, "kicker": args.kicker, "subtitle": args.subtitle,
           "layout": _layout(args.layout)}
    return {k: v for k, v in out.items() if v is not None}


def _build_parser() -> argparse.ArgumentParser:
    from . import __version__

    parser = argparse.ArgumentParser(
        prog="mintmatter",
        description="Journal-grade materials and chemistry figures that carry their own computed facts.",
        epilog=_EPILOG,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="command")

    p = sub.add_parser("inspect", help="Show what a data file holds and the numbers worth citing (renders nothing).")
    p.add_argument("file", help="CIF, POSCAR, XYZ, .xy/.xye/.csv, JCAMP-DX, BioLogic .mpt, Gamry .DTA or TIFF.")
    _common(p)
    p.set_defaults(func=_cmd_inspect)

    p = sub.add_parser("plot", help="Build and check a figure from data files, one panel per file.",
                       epilog="Exit codes: 0 ship, 1 fix, 2 error.")
    p.add_argument("files", nargs="+", help="Data files, in panel order.")
    _figure_options(p)
    p.add_argument("--bundle", default=None, help="Also write a submission bundle into this folder.")
    _common(p)
    p.set_defaults(func=_cmd_plot)

    p = sub.add_parser("edit", help="Re-render a saved figure with changes, without the data files.",
                       epilog="Exit codes: 0 ship, 1 fix, 2 error.")
    p.add_argument("figure", help="A .png written by mintmatter (it carries its spec) or a .json spec.")
    _figure_options(p)
    p.add_argument("--set", action="append", metavar="PANEL.ARG=VALUE",
                   help="Patch one panel argument, e.g. a.zone_axis=[0,0,1] (JSON value; null resets). Repeatable.")
    p.add_argument("--panels", default=None, help='Patches as JSON: \'{"a": {"zone_axis": [0, 0, 1]}}\'.')
    p.add_argument("--drop", action="append", metavar="PANEL", help="Remove a panel by key. Repeatable.")
    _common(p)
    p.set_defaults(func=_cmd_edit)

    p = sub.add_parser(
        "check",
        help=(
            "Check a figure spec (.json), a PNG written by mintmatter (it carries its spec), or a Matplotlib "
            "script (.py) / notebook (.ipynb). A script or notebook is executed: it runs in a subprocess with a "
            "timeout and closed stdin, with your user's permissions, so it is not a sandbox. Only check files "
            "you would run yourself."
        ),
        description=(
            "Check a figure spec (.json), a PNG written by mintmatter (it carries its spec), or a Matplotlib "
            "script (.py) / notebook (.ipynb). A script or notebook is executed: it runs in a subprocess with a "
            "timeout and closed stdin, with your user's permissions, so it is not a sandbox. Only check files "
            "you would run yourself."
        ),
        epilog="Exit codes: 0 ship, 1 fix, 2 error.",
    )
    p.add_argument("target", help="figure.json, figure.png, plot.py or analysis.ipynb.")
    p.add_argument("--claim", default=None, help="Script/notebook only: the sentence to check against the data.")
    p.add_argument("--python", default=None, help="Script/notebook only: the interpreter to run it with (default: a .venv beside it).")
    p.add_argument("--timeout", type=float, default=60.0, help="Script/notebook only: seconds before the run is stopped (default 60).")
    p.add_argument("--review", default=None, metavar="OUT",
                   help="Spec/PNG only: also write the review sheet (.png or .pdf), each finding pinned to the figure.")
    p.add_argument("--fixed", action="store_true",
                   help="With --review: a before/after sheet, mm.fix applied to a copy and re-audited.")
    _strict_option(p)
    _common(p)
    p.set_defaults(func=_cmd_check)

    p = sub.add_parser("schema", help="JSON Schema of a panel kind (its arguments and an example); no kind: every kind.")
    p.add_argument("kind", nargs="?", default=None, help="xrd or matter.xrd ...")
    _common(p)
    p.set_defaults(func=_cmd_schema)

    p = sub.add_parser("kinds", help="List the registered panel kinds with one-line descriptions.")
    _common(p)
    p.set_defaults(func=_cmd_kinds)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``mintmatter`` command line; returns the exit code."""
    if not os.environ.get("MPLBACKEND"):
        os.environ["MPLBACKEND"] = "Agg"
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if not getattr(args, "func", None):
        parser.print_help()
        return 2
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
