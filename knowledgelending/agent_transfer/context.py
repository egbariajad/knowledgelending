"""The datasets the agent works on, built with the Sec. 2.5 code in theory_and_panel_transfer/."""
import functools
import sys
from types import SimpleNamespace

import numpy as np

import config

sys.path.insert(0, str(config.STUDY))
import panel_transfer as study  # noqa: E402


def source(i):
    """The variable candidate revision i draws on: x1, x2, x3 or y_past."""
    return study.CANDIDATES[i]["id"].split(":")[1]


@functools.lru_cache(maxsize=None)
def get_context(world):
    old = study.fit_old_model(world)
    truth = study.true_source(world)
    n_steps, n_units = study.panel(world, "visible").X.shape[:2]
    return SimpleNamespace(world=world, mechanism=old["mechanism"], type=old["type"], old=old,
                           true_idx=None if truth["candidate"] is None
                           else [c["id"] for c in study.CANDIDATES].index(truth["candidate"]),
                           true_family=None if old["type"] == "null" else study.true_framework(old["mechanism"]),
                           n_steps=n_steps, n_units=n_units)


@functools.lru_cache(maxsize=None)
def family_context(world, family):
    """A revised formulation: the old variables plus `family`'s new features. Holds the term pools as they are (raw)
    and net (each feature minus its least-squares prediction from x1, x2, x3 on the training rows), the intercept-only
    start, and `ideal`: the test R^2 that the fixed net-form search of Sec. 2.5 reaches in this family."""
    old, feats = get_context(world).old, study.family_features(family)
    panels = [study.panel(world, k) for k in ("visible", "hidden_val", "hidden_test")]
    ends = [study.VISIBLE_FIT_END, panels[1].X.shape[0], panels[2].X.shape[0]]
    XZ = [study.feature_matrix(p, feats, study.WARMUP, e, family) for p, e in zip(panels, ends)]
    ys = [p.Y[study.WARMUP:e].ravel() for p, e in zip(panels, ends)]
    overlap = [study.ols_fit(XZ[0][0], XZ[0][1][:, m]) for m in range(len(feats))]
    raw = [study.term_pool(X, Z, feats) for X, Z in XZ]
    net = [study.term_pool(X, np.column_stack([Z[:, m] - study.ols_pred(overlap[m], X) for m in range(len(feats))]), feats)
           for X, Z in XZ]
    frozen = (old["pred_tr"], old["pred_va"], old["pred_te"])
    start_val, start_test = (float(study.r2(y, np.full(len(y), ys[0].mean()))) for y in ys[1:])
    return SimpleNamespace(features=feats, raw=[r[0] for r in raw], names=raw[0][1:], net=[n[0] for n in net], ys=ys,
                           frozen=frozen, start_val=start_val, start_test=start_test,
                           ideal=study.greedy_search([n[0] for n in net], ys, net[0][2] + net[0][3], frozen=frozen)[-1])


@functools.lru_cache(maxsize=None)
def gain_span(world):
    """The gain available in the true family: the better final test R^2 of starting again and of the full refit,
    minus the old model's. The share of it reached is the 'gap closed' of a building round. NaN for null datasets."""
    ctx = get_context(world)
    if ctx.type == "null":
        return float("nan")
    f = family_context(world, ctx.true_family)
    pool = [t for names in f.names for t in names]
    best = max(study.greedy_search(f.raw, f.ys, pool)[-1], study.greedy_search(f.raw, f.ys, pool, initial=ctx.old["terms"])[-1])
    return max(best - ctx.old["test_r2"], 1e-6)


def gap_closed(world, test_r2):
    return (test_r2 - get_context(world).old["test_r2"]) / gain_span(world)
