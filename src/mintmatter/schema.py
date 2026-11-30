"""JSON Schemas for the registered panel kinds, derived from each builder (C12).

``schema("xrd")`` is the JSON Schema (draft 2020-12) of a ``matter.xrd`` panel spec: one
property per builder argument, typed from its type hints, described from its docstring, with
``required`` from the kind's positional arguments that have no default (the keys mintfig's
spec loader requires) and the kind's ``example()`` attached.
``schema()`` maps every registered kind to a one-line description. Kinds are read from the
registry, so a newly registered kind gets a schema with no change here.

:func:`validate` checks a value against the subset of JSON Schema these schemas use, so an
agent (or a test) can check a panel spec without the ``jsonschema`` package.
"""

from __future__ import annotations

import collections.abc as cabc
import inspect
import re
import types
import typing
from collections.abc import Mapping
from typing import Any, Literal, Union

from mintfig._explain.core import ExplainError

from ._core import kind_arguments, matter_kinds, to_jsonable

__all__ = ["schema", "validate"]

_DRAFT = "https://json-schema.org/draft/2020-12/schema"
_SEQUENCES = {list, set, frozenset, cabc.Sequence, cabc.MutableSequence, cabc.Iterable, cabc.Collection,
              cabc.Set, cabc.MutableSet, typing.Sequence, typing.Iterable}
_MAPPINGS = {dict, cabc.Mapping, cabc.MutableMapping, typing.Mapping}


# --------------------------------------------------------------------------- #
# Types -> JSON Schema
# --------------------------------------------------------------------------- #


def _items(tp: Any) -> dict[str, Any]:
    """Array items: numbers may be ``null`` (the spec codec writes NaN as null)."""
    out = _to_schema(tp)
    if out == {"type": "number"}:
        return {"type": ["number", "null"]}
    return out


def _to_schema(tp: Any) -> dict[str, Any]:
    if tp is Any or tp is inspect.Parameter.empty or tp is object:
        return {}
    if tp is type(None) or tp is None:
        return {"type": "null"}
    if tp is bool:
        return {"type": "boolean"}
    if tp is int:
        return {"type": "integer"}
    if tp is float:
        return {"type": "number"}
    if tp is str:
        return {"type": "string"}
    origin, args = typing.get_origin(tp), typing.get_args(tp)
    if origin is Literal:
        return {"enum": list(args)}
    if origin is Union or (hasattr(types, "UnionType") and origin is types.UnionType):
        options: list[dict[str, Any]] = []
        for a in args:
            s = _to_schema(a)
            if s == {}:
                return {}
            if s not in options:
                options.append(s)
        return options[0] if len(options) == 1 else {"anyOf": options}
    if origin is tuple or tp is tuple:
        if not args or (len(args) == 2 and args[1] is Ellipsis):
            return {"type": "array", **({"items": _items(args[0])} if args else {})}
        return {"type": "array", "prefixItems": [_to_schema(a) for a in args], "minItems": len(args), "maxItems": len(args)}
    if origin in _SEQUENCES or tp in _SEQUENCES:
        return {"type": "array", **({"items": _items(args[0])} if args else {})}
    if origin in _MAPPINGS or tp in _MAPPINGS:
        out: dict[str, Any] = {"type": "object"}
        if len(args) == 2:
            out["additionalProperties"] = _to_schema(args[1])
        return out
    name = getattr(tp, "__name__", "") or str(tp)
    if name in {"ndarray", "ArrayLike"} or "ndarray" in str(tp):
        return {"type": "array"}
    if name in {"Path", "PurePath", "PathLike"}:
        return {"type": "string"}
    return {}  # callables, colours, objects: not constrained


def _hints(fn: Any) -> dict[str, Any]:
    """Type hints of ``fn``; per-parameter fallback when some names do not resolve."""
    try:
        return typing.get_type_hints(fn)
    except Exception:  # noqa: BLE001 - a hint naming a TYPE_CHECKING-only import
        out: dict[str, Any] = {}
    glb = dict(getattr(fn, "__globals__", {}))
    glb.update({k: getattr(typing, k) for k in typing.__all__})
    for name, ann in getattr(fn, "__annotations__", {}).items():
        if not isinstance(ann, str):
            out[name] = ann
            continue
        try:
            out[name] = eval(ann, glb)  # the builder's own annotation string
        except Exception:  # noqa: BLE001
            out[name] = Any
    return out


# --------------------------------------------------------------------------- #
# Docstrings
# --------------------------------------------------------------------------- #

_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z`(])")


def _clean(text: str) -> str:
    text = re.sub(r"``([^`]+)``", r"\1", text)
    text = re.sub(r":(?:func|class|data|meth|mod):`~?([^`]+)`", r"\1", text)
    return " ".join(text.split())


def _doc(fn: Any) -> str:
    return inspect.cleandoc(getattr(fn, "__doc__", None) or "")


def _one_line(fn: Any) -> str:
    doc = _doc(fn)
    first = doc.split("\n\n", 1)[0] if doc else ""
    line = _SENTENCE.split(" ".join(first.split()), maxsplit=1)[0] if first else ""
    return _clean(line).rstrip(":") or "No description."


def _param_doc(doc: str, name: str) -> str | None:
    flat = " ".join(doc.split())
    marks = (f"``{name}``", f"``{name}=", f"{name}=")
    for sentence in _SENTENCE.split(flat):
        if any(m in sentence for m in marks):
            text = _clean(sentence)
            return text if len(text) <= 240 else text[:237].rstrip() + "..."
    return None


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #


def _resolve(kind: str) -> str:
    kinds = matter_kinds()
    if not isinstance(kind, str):
        raise ExplainError(f"schema() needs a kind name, got {type(kind).__name__}.",
                           fix_hint=f"Use one of: {', '.join(kinds)}.", rule="unknown_kind")
    full = kind if kind.startswith("matter.") else f"matter.{kind}"
    if full not in kinds:
        import difflib

        close = difflib.get_close_matches(full, list(kinds), n=1)
        hint = f"Did you mean {close[0]!r}? " if close else ""
        raise ExplainError(f"Unknown panel kind {kind!r}.", fix_hint=f"{hint}Use one of: {', '.join(kinds)}.",
                           rule="unknown_kind")
    return full


def schema(kind: str | None = None) -> dict[str, Any]:
    """The JSON Schema of panel kind ``kind`` (``"xrd"`` or ``"matter.xrd"``).

    With no argument: ``{kind: one-line description}`` for every registered kind.
    """
    if kind is None:
        return {name: _one_line(getattr(b, "__wrapped__", b)) for name, b in matter_kinds().items()}
    full = _resolve(kind)
    builder = matter_kinds()[full]
    positional = list(builder.positional)
    example = builder.example
    fn = getattr(builder, "__wrapped__", builder)
    doc = _doc(fn)
    hints = _hints(fn)
    sig = inspect.signature(fn)
    props: dict[str, Any] = {"kind": {"const": full, "description": "The panel kind (optional in a call, required in a figure spec)."}}
    for name in kind_arguments(full):
        param = sig.parameters[name]
        prop = dict(_to_schema(hints.get(name, Any)))
        desc = _param_doc(doc, name)
        if desc:
            prop["description"] = desc
        if param.default is not inspect.Parameter.empty:
            try:
                prop["default"] = to_jsonable(param.default)
            except (TypeError, ExplainError):
                pass
        props[name] = prop
    out: dict[str, Any] = {
        "$schema": _DRAFT,
        "$id": f"mintmatter:{full}",
        "title": full,
        "description": _clean(doc.split("\n\n", 1)[0]) if doc else _one_line(fn),
        "type": "object",
        "properties": props,
        "required": list(builder.required),
        "additionalProperties": False,
        "x-positional": positional,
        "x-call": f"mm.{full.split('.', 1)[1]}({', '.join(positional)}, ...)",
    }
    if example is not None:
        out["examples"] = [to_jsonable(example())]
    return out


_JSON_TYPES = {
    "null": lambda v: v is None,
    "boolean": lambda v: isinstance(v, bool),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "string": lambda v: isinstance(v, str),
    "array": lambda v: isinstance(v, (list, tuple)),
    "object": lambda v: isinstance(v, Mapping),
}


def validate(instance: Any, schema_: Mapping[str, Any], path: str = "$") -> list[str]:
    """Errors (``"$.x[0]: ..."``) of ``instance`` against ``schema_``; ``[]`` when valid.

    Covers what :func:`schema` emits: type, enum, const, anyOf, properties, required,
    additionalProperties, items, prefixItems, minItems, maxItems.
    """
    errors: list[str] = []
    if "const" in schema_ and instance != schema_["const"]:
        errors.append(f"{path}: must be {schema_['const']!r}")
    if "enum" in schema_ and instance not in schema_["enum"]:
        errors.append(f"{path}: {instance!r} is not one of {schema_['enum']!r}")
    if "type" in schema_:
        allowed = schema_["type"] if isinstance(schema_["type"], list) else [schema_["type"]]
        if not any(_JSON_TYPES[t](instance) for t in allowed):
            return [*errors, f"{path}: expected {' or '.join(allowed)}, got {type(instance).__name__}"]
    if "anyOf" in schema_ and all(validate(instance, s, path) for s in schema_["anyOf"]):
        errors.append(f"{path}: matches none of the allowed forms")
    if isinstance(instance, Mapping):
        props = schema_.get("properties", {})
        for req in schema_.get("required", []):
            if req not in instance:
                errors.append(f"{path}: missing required {req!r}")
        extra = schema_.get("additionalProperties", True)
        for key, value in instance.items():
            if key in props:
                errors += validate(value, props[key], f"{path}.{key}")
            elif extra is False:
                errors.append(f"{path}: unexpected property {key!r}")
            elif isinstance(extra, Mapping):
                errors += validate(value, extra, f"{path}.{key}")
    if isinstance(instance, (list, tuple)):
        n = len(instance)
        if "minItems" in schema_ and n < schema_["minItems"]:
            errors.append(f"{path}: needs at least {schema_['minItems']} items, has {n}")
        if "maxItems" in schema_ and n > schema_["maxItems"]:
            errors.append(f"{path}: allows at most {schema_['maxItems']} items, has {n}")
        prefix = schema_.get("prefixItems", [])
        for i, value in enumerate(instance):
            sub = prefix[i] if i < len(prefix) else schema_.get("items")
            if isinstance(sub, Mapping):
                errors += validate(value, sub, f"{path}[{i}]")
    return errors
