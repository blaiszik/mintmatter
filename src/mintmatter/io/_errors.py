"""Error helpers for the readers.

``fail`` is :func:`mintmatter._core.fail`: one implementation for the package, called here
as ``fail(message, fix_hint=...)``.
"""

from __future__ import annotations

from .._core import fail

__all__ = ["fail", "parse_float", "where"]


def where(path: object, line: int | None = None) -> str:
    """``"file.cif"`` or ``"file.cif line 12"`` for messages."""
    name = str(path) if path is not None else "<input>"
    return f"{name} line {line}" if line is not None else name


def parse_float(text: str, *, path: object, line: int | None, what: str) -> float:
    """Float from ``text`` (decimal comma allowed), or an ``ExplainError`` naming the line."""
    try:
        return float(text.strip().replace(",", "."))
    except ValueError:
        fail(
            f"{where(path, line)}: {what} {text.strip()!r} is not a number.",
            fix_hint="Check that the line holds numbers only, in the layout the format expects.",
        )
