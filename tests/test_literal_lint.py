"""C3 item 5: modules that define ``matter_kind`` panels take sizes from ``MatterCtx``.

No numeric literal may be passed as ``fontsize=``, ``labelsize=``, ``linewidth=``, ``lw=``,
``markersize=``, ``ms=`` or (to ``scatter``) ``s=``. Modules are found by AST, so a newly
converted module is checked with no edit here.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import mintmatter

SRC = Path(mintmatter.__file__).resolve().parent
SIZE_KEYWORDS = {"fontsize", "labelsize", "linewidth", "lw", "markersize", "ms"}


def _uses_matter_kind(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else ""
            if name == "matter_kind":
                return True
    return False


def _is_number(node: ast.AST) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        node = node.operand
    return isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool)


def _literal_sizes(tree: ast.AST) -> list[str]:
    found: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        callee = fn.attr if isinstance(fn, ast.Attribute) else fn.id if isinstance(fn, ast.Name) else ""
        for kw in node.keywords:
            if kw.arg is None:
                continue
            checked = kw.arg in SIZE_KEYWORDS or (kw.arg == "s" and callee == "scatter")
            if checked and _is_number(kw.value):
                found.append(f"line {node.lineno}: {callee}({kw.arg}={ast.unparse(kw.value)})")
        # dict literals passed as style kwargs: {"linewidth": 0.7}
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for key, val in zip(node.keys, node.values, strict=True):
                if isinstance(key, ast.Constant) and key.value in SIZE_KEYWORDS and _is_number(val):
                    found.append(f"line {node.lineno}: {{{key.value!r}: {ast.unparse(val)}}}")
    return found


KIND_MODULES = sorted(
    p for p in SRC.rglob("*.py") if p.name != "_core.py" and _uses_matter_kind(ast.parse(p.read_text("utf-8")))
)


def test_converted_modules_are_found() -> None:
    assert any(p.name == "diffraction.py" for p in KIND_MODULES)


@pytest.mark.parametrize("path", KIND_MODULES, ids=[p.name for p in KIND_MODULES])
def test_no_literal_sizes(path: Path) -> None:
    hits = _literal_sizes(ast.parse(path.read_text("utf-8")))
    assert not hits, f"{path.name} passes literal sizes; use MatterCtx (m.lw, m.ms, m.area, m.*_pt): {hits}"
