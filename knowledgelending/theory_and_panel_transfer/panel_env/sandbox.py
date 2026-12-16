"""Closed, AST-validated scalar expression language for Panel Worlds v3."""
from __future__ import annotations

import ast
import numpy as np

FUNCS = {
    k: getattr(np, k)
    for k in (
        "mean", "sum", "std", "min", "max", "argmin", "argmax",
        "abs", "sqrt", "tanh", "sin", "cos", "median", "clip",
    )
}
ALLOWED = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Subscript,
    ast.Slice, ast.Tuple, ast.Constant, ast.Load, ast.Add, ast.Sub, ast.Mult,
    ast.Div, ast.Pow, ast.UAdd, ast.USub, ast.Gt, ast.Lt, ast.Compare,
)


def compile_expr(text: str, names: set[str]):
    """Compile one scalar expression allowing only names in `names` and FUNCS."""
    if not isinstance(text, str) or not text.strip() or len(text) > 200:
        raise ValueError("Expected one non-empty expression of at most 200 characters")
    tree = ast.parse(text, mode="eval")
    nodes = list(ast.walk(tree))
    if len(nodes) > 85:
        raise ValueError("Expression exceeds complexity budget (max 85 AST nodes)")
    indices = {n.slice for n in nodes if isinstance(n, ast.Subscript)}
    for n in nodes:
        if not isinstance(n, ALLOWED):
            raise ValueError(f"Unsupported operation: {type(n).__name__}")
        if isinstance(n, ast.Name) and n.id not in (names | FUNCS.keys()):
            raise ValueError(f"Disallowed or unknown variable: {n.id}")
        if isinstance(n, ast.Constant) and (type(n.value) not in (int, float) or abs(n.value) > 1000):
            raise ValueError("Only bounded numeric constants (|c| <= 1000) are permitted")
        if isinstance(n, ast.Call):
            if (
                not isinstance(n.func, ast.Name)
                or n.func.id not in FUNCS
                or n.keywords
                or len(n.args) != (3 if n.func.id == "clip" else 1)
            ):
                raise ValueError("Use a listed numeric function with its stated arity")
        if isinstance(n, ast.Tuple) and n not in indices:
            raise ValueError("Tuples are only supported as array indices")
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Pow):
            if not isinstance(n.right, ast.Constant) or n.right.value not in (0, 1, 2, 3, 4):
                raise ValueError("Powers must be integers from 0 through 4")
            if any(isinstance(child, ast.Pow) for child in ast.walk(n.left)):
                raise ValueError("Nested powers are not permitted")
    return compile(tree, "<submitted expression>", "eval")


def scalar(code, variables: dict) -> float:
    """Evaluate a compiled expression and assert it returns a finite scalar."""
    value = eval(code, {"__builtins__": {}, **FUNCS}, variables)
    if np.ndim(value) or not np.isfinite(value) or abs(float(value)) > 1e12:
        raise ValueError("Expression must yield a finite scalar per row")
    return float(value)
