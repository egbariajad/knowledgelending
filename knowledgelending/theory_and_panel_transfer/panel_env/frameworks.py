"""Five strictly separated causal modeling frameworks for Panel Worlds v3.

Each framework unlocks ONLY `x` plus its own single causal source:
  - static:         x only
  - outcome_ar:     x + y_past (entity's own past outcomes)
  - covariate_lag:  x + h      (entity's own past covariates)
  - peer_group:     x + p      (3 group-mates' current covariates)
  - market_context: x + m      (other groups' current covariates)
"""
from __future__ import annotations

import numpy as np

from sandbox import compile_expr, scalar

# Source variable unlocked by each framework (always alongside `x`).
FRAMEWORK_VARS: dict[str, set[str]] = {
    "static": {"x"},
    "outcome_ar": {"x", "y_past"},
    "covariate_lag": {"x", "h"},
    "peer_group": {"x", "p"},
    "market_context": {"x", "m"},
}

ALL_FEATURE_NAMES = {"x", "y_past", "h", "p", "m"}

def row_inputs(panel, t: int, i: int) -> dict:
    """Strictly causal view for entity i at step t (never exposes current y or future steps)."""
    return {
        "x": panel.X[t, i],
        "y_past": panel.Y[:t, i],
        "h": panel.X[:t, i],
        "p": panel.X[t, panel.peers[t, i]],
        "m": panel.X[t, panel.others[t, i]],
    }


def eval_features(panel, features: list[str], start: int, end: int, framework: str | None = None) -> np.ndarray:
    """Return array of shape ((end-start)*entities, 3 + len(features)) with [x1, x2, x3, *z]."""
    allowed = FRAMEWORK_VARS[framework] if framework is not None else ALL_FEATURE_NAMES
    compiled = [compile_expr(expression, allowed) for expression in features]
    n_entities = panel.X.shape[1]
    n_feat = len(compiled)
    out = np.empty(((end - start) * n_entities, 3 + n_feat), dtype=float)
    row_idx = 0
    for t in range(start, end):
        for i in range(n_entities):
            ctx = row_inputs(panel, t, i)
            out[row_idx, :3] = ctx["x"]
            for k, code in enumerate(compiled):
                out[row_idx, 3 + k] = scalar(code, ctx)
            row_idx += 1
    return out
