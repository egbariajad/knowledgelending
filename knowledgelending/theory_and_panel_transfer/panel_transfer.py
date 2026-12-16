"""Sec. 2.5: the fixed algorithms on 32 simulated panels and 5 null panels.

Each panel is split into 432 training rows (the old model's), 4,800 validation rows and 4,800 test rows. The old
formulation F1 predicts y from the current x1, x2, x3; each revision F2 adds one family of new variables z."""
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "panel_env"))
from frameworks import eval_features  # noqa: E402
from world import (MAIN_WORLDS, PILOT_WORLDS, VISIBLE_FIT_END, WARMUP, WORLDS, panel, r2,  # noqa: E402
                   true_feature_expr, true_framework, world_type)

ALL_WORLDS = list(PILOT_WORLDS) + list(MAIN_WORLDS)
OLD_MAX_TERMS = 4          # the old model: forward selection of at most four static terms,
OLD_MIN_GAIN = 0.005       # each raising validation R^2 by at least this much
ACCEPT_GAIN = 0.02         # a candidate revision is accepted when it raises validation R^2 by this much
SEARCH_STEPS = 8           # search steps in the revised formulation
STEP_MIN_GAIN = 1e-4       # a step adds a term only if validation R^2 rises by at least this much
SAMPLE_SIZES = (24, 48, 96, 200, 500, 1500)
DRAWS = 30


def ols_fit(D, y):
    if D.shape[1] == 0:
        return np.array([float(np.mean(y))])
    beta, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(D)), D]), y, rcond=None)
    return beta


def ols_pred(beta, D):
    if D.shape[1] == 0:
        return np.full(len(D), float(beta[0]))
    return beta[0] + D @ beta[1:]


def panel_xy(world_id, kind, start=WARMUP, end=None):
    p = panel(world_id, kind)
    stop = p.X.shape[0] if end is None else end
    return p.X[start:stop].reshape(-1, 3), p.Y[start:stop].ravel()


def static_terms(X):
    x1, x2, x3 = X[:, 0], X[:, 1], X[:, 2]
    return {"x1": x1, "x2": x2, "x3": x3, "x1^2": x1 * x1, "x2^2": x2 * x2, "x3^2": x3 * x3,
            "x1*x2": x1 * x2, "x1*x3": x1 * x3, "x2*x3": x2 * x3}


def fit_old_model(world_id):
    """F1: forward selection over the nine static terms, fitted on the training rows, chosen on validation rows."""
    X_tr, y_tr = panel_xy(world_id, "visible", WARMUP, VISIBLE_FIT_END)
    X_va, y_va = panel_xy(world_id, "hidden_val")
    X_te, y_te = panel_xy(world_id, "hidden_test")
    d_tr, d_va, d_te = static_terms(X_tr), static_terms(X_va), static_terms(X_te)
    selected, best_val, beta = [], 0.0, np.array([float(np.mean(y_tr))])
    for _ in range(OLD_MAX_TERMS):
        best, best_score, best_beta = None, best_val, beta
        for c in d_tr:
            if c in selected:
                continue
            b = ols_fit(np.column_stack([d_tr[t] for t in selected + [c]]), y_tr)
            score = r2(y_va, ols_pred(b, np.column_stack([d_va[t] for t in selected + [c]])))
            if score > best_score:
                best, best_score, best_beta = c, score, b
        if best is None or best_score - best_val < OLD_MIN_GAIN:
            break
        selected.append(best)
        best_val, beta = best_score, best_beta

    def design(d, y):
        return np.column_stack([d[t] for t in selected]) if selected else np.zeros((len(y), 0))

    pred_tr, pred_va, pred_te = (ols_pred(beta, design(d, y)) for d, y in ((d_tr, y_tr), (d_va, y_va), (d_te, y_te)))
    # The size of each variable's contribution to the old model's predictions on the training rows
    weights = [float(np.std(sum((beta[i + 1] * d_tr[t] for i, t in enumerate(selected) if f"x{j + 1}" in t),
                                np.zeros(len(y_tr))))) for j in range(3)]
    return {"mechanism": WORLDS[world_id][0], "type": world_type(WORLDS[world_id][0]), "terms": selected,
            "beta": [float(v) for v in beta], "val_r2": float(r2(y_va, pred_va)), "test_r2": float(r2(y_te, pred_te)),
            "var_weights": weights, "var_ranking": [int(v) for v in np.argsort(-np.array(weights))],
            "pred_tr": pred_tr, "pred_va": pred_va, "pred_te": pred_te, "resid_tr": y_tr - pred_tr}


def true_source(world_id):
    """The hidden influence F1 cannot express: its candidate id, its source variable and its overlap with x1."""
    mech = WORLDS[world_id][0]
    if mech == "null":
        return {"candidate": None, "source": None, "overlap_validation": 0.0}
    framework, feats = true_framework(mech), true_feature_expr(world_id)
    p = panel(world_id, "hidden_val")
    mat = eval_features(p, feats, WARMUP, p.X.shape[0], framework=framework)
    source = "y_past" if framework == "outcome_ar" else next(f"x{j + 1}" for j in range(3) if f", {j}]" in feats[0])
    return {"candidate": f"{framework}:{source}", "source": source,
            "overlap_validation": abs(float(np.corrcoef(mat[:, 0], mat[:, 3])[0, 1]))}


# Sec. 2.5.4: ten candidate revisions, one per source of new information
CANDIDATES = [c for j in range(3) for c in (
    {"id": f"covariate_lag:x{j + 1}", "framework": "covariate_lag",
     "features": [f"h[-1, {j}]", f"h[-2, {j}]", f"h[-3, {j}]", f"mean(h[-9:, {j}])"]},
    {"id": f"peer_group:x{j + 1}", "framework": "peer_group", "features": [f"mean(p[:, {j}])"]},
    {"id": f"market_context:x{j + 1}", "framework": "market_context", "features": [f"mean(m[:, {j}])"]})]
CANDIDATES.append({"id": "outcome_ar:y_past", "framework": "outcome_ar", "features": ["mean(y_past)", "y_past[-1]"]})


def feature_matrix(p, feats, start, end, framework):
    X = p.X[start:end].reshape(-1, 3)
    if not feats:
        return X, np.zeros((len(X), 0))
    return X, np.column_stack([eval_features(p, feats[i:i + 2], start, end, framework=framework)[:, 3:]
                               for i in range(0, len(feats), 2)])


def score_candidate(world_id, cand, old):
    """Residual score: how well the candidate's features predict the old model's training residuals (4 contiguous
    folds). Validation gain: validation R^2 of a fixed degree-2 model with the candidate, minus the old model's."""
    p_tr, p_va = panel(world_id, "visible"), panel(world_id, "hidden_val")
    X_tr, Z_tr = feature_matrix(p_tr, cand["features"], WARMUP, VISIBLE_FIT_END, cand["framework"])
    X_va, Z_va = feature_matrix(p_va, cand["features"], WARMUP, p_va.X.shape[0], cand["framework"])

    def poly2(X, Z):
        cols = [X[:, 0], X[:, 1], X[:, 2], X[:, 0] ** 2, X[:, 1] ** 2, X[:, 2] ** 2, X[:, 0] * X[:, 1]]
        for m in range(Z.shape[1]):
            cols += [Z[:, m], Z[:, m] * Z[:, m], X[:, 0] * Z[:, m]]
        return np.column_stack(cols)

    beta = ols_fit(poly2(X_tr, Z_tr), p_tr.Y[WARMUP:VISIBLE_FIT_END].ravel())
    val_r2 = float(r2(p_va.Y[WARMUP:].ravel(), ols_pred(beta, poly2(X_va, Z_va))))
    r, D = old["resid_tr"], np.column_stack([Z_tr, Z_tr ** 2])
    size, oof = len(r) // 4, np.empty(len(r))
    for f in range(4):
        lo, hi = f * size, len(r) if f == 3 else (f + 1) * size
        keep = np.ones(len(r), dtype=bool)
        keep[lo:hi] = False
        oof[lo:hi] = ols_pred(ols_fit(D[keep], r[keep]), D[lo:hi])
    return {"id": cand["id"], "residual_score": float(r2(r, oof)), "validation_gain": val_r2 - old["val_r2"]}


def rank_revisions(world_id, old, truth):
    scores = [score_candidate(world_id, c, old) for c in CANDIDATES]
    by_residuals = sorted(scores, key=lambda s: -s["residual_score"])
    residual_rank = next((i for i, s in enumerate(by_residuals, 1) if s["id"] == truth["candidate"]), None)
    reliance_rank = None
    if truth["source"] == "y_past":
        reliance_rank = 5.5        # the old model gives past outcomes no weight: their position is uniform
    elif truth["source"] is not None:
        # Rank sources by the old model's variable contributions: three tied candidates per variable, with the
        # past-outcome candidate placed uniformly among the ten positions
        tier = old["var_ranking"].index(["x1", "x2", "x3"].index(truth["source"]))
        reliance_rank = (3 * tier + 2) * 1.1
    best = max(s["validation_gain"] for s in scores)
    return {"true_candidate": truth["candidate"], "source": truth["source"], "scores": scores,
            "residual_rank": residual_rank, "reliance_rank": reliance_rank,
            "best_validation_gain": best, "accepted": best >= ACCEPT_GAIN}


def family_features(framework):
    """The family of new variables supplied to every search (3 features, or 18 for the entity's past measurements)."""
    if framework == "outcome_ar":
        return ["mean(y_past)", "mean(y_past[-20:])", "y_past[-1]"]
    if framework == "covariate_lag":
        return [f for j in range(3) for f in (f"h[-1, {j}]", f"h[-2, {j}]", f"h[-3, {j}]",
                                               f"mean(h[-6:, {j}])", f"mean(h[-9:, {j}])", f"mean(h[-12:, {j}])")]
    letter = {"peer_group": "p", "market_context": "m"}[framework]
    return [f"mean({letter}[:, {j}])" for j in range(3)]


def term_pool(X, Z, names):
    """The nine static terms, and for each new feature z: z, z^2 and x_j * z."""
    terms, pure, products = static_terms(X), [], []
    static = list(terms)
    for m, name in enumerate(names):
        terms[f"z[{name}]"], terms[f"z[{name}]^2"] = Z[:, m], Z[:, m] * Z[:, m]
        pure += [f"z[{name}]", f"z[{name}]^2"]
        for j in range(3):
            terms[f"x{j + 1}*z[{name}]"] = X[:, j] * Z[:, m]
            products.append(f"x{j + 1}*z[{name}]")
    return terms, static, pure, products


def greedy_search(pools, ys, pool, initial=(), frozen=None):
    """Add at each step the term that most improves validation R^2. With `frozen`, the old model's predictions stay
    fixed and the new terms are fitted to its residuals. Returns test R^2 after steps 0..SEARCH_STEPS."""
    (tr, va, te), (y_tr, y_va, y_te) = pools, ys
    base = frozen or (np.zeros_like(y_tr), np.zeros_like(y_va), np.zeros_like(y_te))

    def score(terms):
        cols = [np.column_stack([d[t] for t in terms]) if terms else np.zeros((len(y), 0))
                for d, y in ((tr, y_tr), (va, y_va), (te, y_te))]
        beta = ols_fit(cols[0], y_tr - base[0])
        return float(r2(y_va, base[1] + ols_pred(beta, cols[1]))), float(r2(y_te, base[2] + ols_pred(beta, cols[2])))

    selected = list(initial)
    best_val, best_test = score(selected)
    curve = [best_test]
    for _ in range(SEARCH_STEPS):
        pick, pick_val, pick_test = None, best_val, best_test
        for c in pool:
            if c not in selected:
                v, t = score(selected + [c])
                if v > pick_val:
                    pick, pick_val, pick_test = c, v, t
        if pick is not None and pick_val - best_val >= STEP_MIN_GAIN:
            selected.append(pick)
            best_val, best_test = pick_val, pick_test
        curve.append(best_test)
    return curve


def revise(world_id, old):
    """Secs. 2.5.1-2.5.3 for one structured panel."""
    framework = true_framework(WORLDS[world_id][0])
    names = family_features(framework)
    panels = [panel(world_id, k) for k in ("visible", "hidden_val", "hidden_test")]
    ends = (VISIBLE_FIT_END, panels[1].X.shape[0], panels[2].X.shape[0])
    XZ = [feature_matrix(p, names, WARMUP, e, framework) for p, e in zip(panels, ends)]
    pools = [term_pool(X, Z, names) for X, Z in XZ]
    terms = [p[0] for p in pools]
    _, static, pure, products = pools[0]
    ys = [p.Y[WARMUP:e].ravel() for p, e in zip(panels, ends)]
    frozen = (old["pred_tr"], old["pred_va"], old["pred_te"])

    def lent(design):
        # Net form: replace each new feature by its residual on `design` (fitted on the training rows, inputs only),
        # then build the residual's square and products. An empty design only subtracts the training mean.
        coef = np.linalg.lstsq(np.column_stack([np.ones(len(XZ[0][0])), design[0]]), XZ[0][1], rcond=None)[0]
        net = [term_pool(X, Z - (coef[0] + d @ coef[1:]), names)[0] for (X, Z), d in zip(XZ, design)]
        return greedy_search(net, ys, pure + products, frozen=frozen)

    searches = {
        "starting_again": greedy_search(terms, ys, static + pure + products),
        "full_refit": greedy_search(terms, ys, static + pure + products, initial=old["terms"]),
        "lent_raw": greedy_search(terms, ys, pure + products, frozen=frozen),
        "lent_net": lent([X for X, _ in XZ]),
        "lent_centered": lent([X[:, :0] for X, _ in XZ]),
    }

    # Sec. 2.5.3: the true new feature z is supplied and the terms are fixed; n new labelled rows are drawn from the
    # validation panel, and every fit is scored on the test panel
    true = [eval_features(p, true_feature_expr(world_id), WARMUP, e, framework=framework) for p, e in zip(panels, ends)]
    (X_tr, z_tr), (X_new, z_new), (X_te, z_te) = [(m[:, :3], m[:, 3]) for m in true]
    _, y_new, y_te = ys
    old_new = ols_pred(np.array(old["beta"]), np.column_stack([static_terms(X_new)[t] for t in old["terms"]]))

    def nine(X, z):          # starting again: x1..x3, their squares, z, z^2, x1*z
        return np.column_stack([X[:, 0], X[:, 1], X[:, 2], X[:, 0] ** 2, X[:, 1] ** 2, X[:, 2] ** 2, z, z ** 2, X[:, 0] * z])

    def three(X, z):         # the lent model's new terms
        return np.column_stack([z, z ** 2, X[:, 0] * z])

    def six(X, z):           # leaner refit: the three old terms and the three new terms
        return np.column_stack([*(static_terms(X)[t] for t in old["terms"]), three(X, z)])

    overlap = ols_fit(X_tr, z_tr)          # estimated on the 432 old rows, from inputs only
    net_new, net_te = z_new - ols_pred(overlap, X_new), z_te - ols_pred(overlap, X_te)
    nine_new, nine_te, six_new, six_te = nine(X_new, z_new), nine(X_te, z_te), six(X_new, z_new), six(X_te, z_te)
    net3_new, net3_te = three(X_new, net_new), three(X_te, net_te)
    rng = np.random.default_rng(zlib.crc32(world_id.encode("utf-8")))
    limited = []
    for n in SAMPLE_SIZES:
        runs = {k: [] for k in ("nine_term_refit", "lean_refit", "net_old_rows", "net_new_rows")}
        for _ in range(DRAWS):
            idx = rng.choice(len(y_new), size=n, replace=False)
            resid = y_new[idx] - old_new[idx]
            runs["nine_term_refit"].append(r2(y_te, ols_pred(ols_fit(nine_new[idx], y_new[idx]), nine_te)))
            lean = ols_fit(six_new[idx], y_new[idx])
            runs["lean_refit"].append(r2(y_te, ols_pred(lean, six_te)))
            b = ols_fit(net3_new[idx], resid)
            runs["net_old_rows"].append(r2(y_te, old["pred_te"] + ols_pred(b, net3_te)))
            w = ols_fit(X_new[idx], z_new[idx])          # the overlap estimated on the n new rows instead
            b = ols_fit(three(X_new[idx], z_new[idx] - ols_pred(w, X_new[idx])), resid)
            runs["net_new_rows"].append(r2(y_te, old["pred_te"] + ols_pred(b, three(X_te, z_te - ols_pred(w, X_te)))))
        limited.append({"n": n, **{k: float(np.mean(v)) for k, v in runs.items()}})

    return {"old_test_r2": old["test_r2"], "overlap_training": float(np.corrcoef(z_tr, X_tr[:, 0])[0, 1]),
            "feature_uses_outcomes": framework == "outcome_ar", "searches": searches, "limited_data": limited}


def run_study(world_ids=None):
    worlds = {}
    for w in world_ids or ALL_WORLDS:
        old, truth = fit_old_model(w), true_source(w)
        worlds[w] = {"mechanism": old["mechanism"], "old_terms": old["terms"],
                     "ranking": rank_revisions(w, old, truth),
                     "revision": None if old["type"] == "null" else
                     {"overlap_validation": truth["overlap_validation"], **revise(w, old)}}
    return worlds
