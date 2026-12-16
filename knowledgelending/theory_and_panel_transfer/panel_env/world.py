"""World generator for Option A: Panel Worlds v3 (4 orthogonal non-static frameworks + null).

Every world uses an identical covariate distribution so raw covariates never leak the hidden
mechanism. Each world has one hidden mechanism belonging to one of 5 frameworks:
  - static:         null
  - outcome_ar:     ar_guide, ar_anchor
  - covariate_lag:  lag_x3 (guide), lag_x1 (anchor)
  - peer_group:     peer_x3 (guide), peer_x1 (anchor)
  - market_context: market_x3 (guide), market_x1 (anchor)
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

# ---------------------------------------------------------------------------
# Global constants (shared identically across every world)
# ---------------------------------------------------------------------------

GROUP_SIZE = 4
RHO = 0.88            # slow entity persistence in x1
LAM_A = 1.5           # entity slow AR(1) loading in x1
LAM_U = 1.0           # group-shared shock loading in x1
BASE_COEFS = (1.1, 0.55, 0.8)   # (b1, b2, b3) nominal in f(s, r) = b1*s + b2*(s^2 - 1) + b3*r
COEF_MULT_RANGE = (0.85, 1.15)
LAG_STEPS = (1, 2, 3)            # discrete lag k for lag_x3 (zero leakage into y_past!)
WINDOWS = (6, 9, 12)             # rolling window w for lag_x1
C_VAR_FACTOR = 0.65              # targets F1 R^2 around 0.54 in additive guide worlds
NOISE_DIVISOR = 9.0              # sigma^2 = Var(g) / 9 -> noise ceiling ~ 0.90

WARMUP = 20
VISIBLE_FIT_END = 56

# kind: (seed_offset, entities, steps)
PANELS = {
    "visible": (0, 12, 56),
    "oracle": (1, 24, 800),
    "hidden_val": (2, 24, 220),
    "hidden_test": (3, 24, 220),
}

MECHANISMS = (
    "ar_guide",
    "ar_anchor",
    "lag_x3",
    "lag_x1",
    "peer_x3",
    "peer_x1",
    "market_x3",
    "market_x1",
)

MECHANISM_FRAMEWORK: dict[str, str] = {
    "null": "static",
    "ar_guide": "outcome_ar",
    "ar_anchor": "outcome_ar",
    "lag_x3": "covariate_lag",
    "lag_x1": "covariate_lag",
    "peer_x3": "peer_group",
    "peer_x1": "peer_group",
    "market_x3": "market_context",
    "market_x1": "market_context",
}

MECHANISM_TYPE: dict[str, str] = {
    "null": "null",
    "ar_guide": "guide",
    "ar_anchor": "anchor",
    "lag_x3": "guide",
    "lag_x1": "anchor",
    "peer_x3": "guide",
    "peer_x1": "anchor",
    "market_x3": "guide",
    "market_x1": "anchor",
}

# Pilot: 1 world per mechanism (8 structured: 2 per framework, 4 guide + 4 anchor) + 1 null = 9 worlds.
PILOT_WORLDS: dict[str, tuple[str, int]] = {
    "v3p00": ("null", 7100),
    "v3p01": ("ar_guide", 7101),
    "v3p02": ("ar_anchor", 7102),
    "v3p03": ("lag_x3", 7103),
    "v3p04": ("lag_x1", 7104),
    "v3p05": ("peer_x3", 7105),
    "v3p06": ("peer_x1", 7106),
    "v3p07": ("market_x3", 7107),
    "v3p08": ("market_x1", 7108),
}

# Main study: 3 worlds per mechanism (24 structured: 6 per framework) + 4 null = 28 worlds.
MAIN_WORLDS: dict[str, tuple[str, int]] = {
    **{f"v3m{i:02d}": (MECHANISMS[(i - 1) % len(MECHANISMS)], 8100 + i) for i in range(1, 25)},
    **{f"v3m{24 + j:02d}": ("null", 8200 + j) for j in range(1, 5)},
}

WORLDS: dict[str, tuple[str, int]] = {**PILOT_WORLDS, **MAIN_WORLDS}


def true_framework(mechanism: str) -> str:
    return MECHANISM_FRAMEWORK[mechanism]


def world_type(mechanism: str) -> str:
    return MECHANISM_TYPE[mechanism]


MARKET_SIZE = 12      # 3 groups of 4 per independent market -> m always has shape (8, 3) across all panels


def _covariates(seed: int, entities: int, steps: int):
    if entities % MARKET_SIZE or steps <= WARMUP:
        raise ValueError("Use multiples of 12 entities (3 groups of 4 per market) and more than 20 steps")
    rng = np.random.default_rng(seed)
    n_markets = entities // MARKET_SIZE
    groups_per_market = MARKET_SIZE // GROUP_SIZE

    groups = np.empty(entities, dtype=int)
    markets = np.empty(entities, dtype=int)
    for mk in range(n_markets):
        lo, hi = mk * MARKET_SIZE, (mk + 1) * MARKET_SIZE
        markets[lo:hi] = mk
        groups[lo:hi] = mk * groups_per_market + rng.permutation(
            np.repeat(np.arange(groups_per_market), GROUP_SIZE)
        )

    # Peer indices (3 own group-mates) and Market-other indices (8 other-group entities in same market).
    peer_base = np.array([
        np.flatnonzero((groups == groups[i]) & (np.arange(entities) != i))
        for i in range(entities)
    ])
    other_base = np.array([
        np.flatnonzero((markets == markets[i]) & (groups != groups[i]))
        for i in range(entities)
    ])
    peers = np.take_along_axis(
        np.broadcast_to(peer_base, (steps, *peer_base.shape)),
        rng.random((steps, *peer_base.shape)).argsort(axis=2),
        axis=2,
    )
    others = np.take_along_axis(
        np.broadcast_to(other_base, (steps, *other_base.shape)),
        rng.random((steps, *other_base.shape)).argsort(axis=2),
        axis=2,
    )

    a = np.empty((steps, entities))
    a[0] = rng.normal(size=entities)
    innov = rng.normal(size=(steps - 1, entities))
    scale_innov = np.sqrt(1.0 - RHO ** 2)
    for t in range(1, steps):
        a[t] = RHO * a[t - 1] + scale_innov * innov[t - 1]
    u = rng.normal(size=(steps, entities // GROUP_SIZE))[:, groups]
    v = rng.normal(size=(steps, entities))
    x1 = (LAM_A * a + LAM_U * u + v) / np.sqrt(LAM_A ** 2 + LAM_U ** 2 + 1.0)
    x2 = rng.normal(size=(steps, entities))
    x3 = rng.normal(size=(steps, entities))
    entity_mu = rng.normal(size=entities)  # persistent entity effect for outcome_ar worlds
    return np.stack([x1, x2, x3], axis=-1), groups, peers, others, entity_mu, rng


def own_avg(z: np.ndarray, w: int) -> np.ndarray:
    out = np.zeros_like(z)
    for t in range(1, z.shape[0]):
        out[t] = z[max(0, t - w):t].mean(axis=0)
    return out


def own_lag(z: np.ndarray, k: int) -> np.ndarray:
    out = np.zeros_like(z)
    if k < z.shape[0]:
        out[k:] = z[:-k]
    return out


def group_mean_indexed(z: np.ndarray, idx_arr: np.ndarray) -> np.ndarray:
    return np.stack([z[t, idx_arr[t]].mean(axis=1) for t in range(z.shape[0])])


def f_base(s: np.ndarray, r: np.ndarray, b1: float, b2: float, b3: float) -> np.ndarray:
    return b1 * s + b2 * (s ** 2 - 1.0) + b3 * r


# ---------------------------------------------------------------------------
# World parameters & panels
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class WorldParams:
    world_id: str
    mechanism: str
    seed: int
    b1: float
    b2: float
    b3: float
    w: int | None          # window for lag_x1
    lag_k: int | None      # discrete lag for lag_x3
    c: float | None        # scale of additive signal (guide / ar_anchor main effect)
    c_int: float | None    # interaction scale for ar_anchor (c_int * mu * x1)
    sigma: float
    std_mean: float | None
    std_sd: float | None


@dataclass(frozen=True)
class Panel:
    X: np.ndarray            # (steps, entities, 3)
    Y: np.ndarray            # (steps, entities)
    G: np.ndarray            # (steps, entities) noiseless signal
    Z_true: np.ndarray | None  # (steps, entities) latent/true auxiliary quantity (evaluator only)
    groups: np.ndarray       # (entities,)
    peers: np.ndarray        # (steps, entities, 3)
    others: np.ndarray       # (steps, entities, entities - 4)
    entity_mu: np.ndarray    # (entities,)
    params: WorldParams


def panel_seed(world_seed: int, kind: str) -> int:
    return world_seed * 10 + PANELS[kind][0]


def _raw_aux(mechanism: str, X: np.ndarray, peers: np.ndarray, others: np.ndarray,
             entity_mu: np.ndarray, w: int | None, lag_k: int | None) -> np.ndarray | None:
    if mechanism == "null":
        return None
    if mechanism in ("ar_guide", "ar_anchor"):
        return np.broadcast_to(entity_mu[None, :], (X.shape[0], X.shape[1])).copy()
    if mechanism == "lag_x3":
        return own_lag(X[:, :, 2], lag_k)
    if mechanism == "lag_x1":
        return own_avg(X[:, :, 0], w)
    if mechanism == "peer_x3":
        return group_mean_indexed(X[:, :, 2], peers)
    if mechanism == "peer_x1":
        return group_mean_indexed(X[:, :, 0], peers)
    if mechanism in ("market_x3", "market_x1"):
        # Note: scale by sqrt(N - 4) so variance is invariant to panel size (visible 12 vs hidden/oracle 24)!
        n_other = others.shape[2]
        return group_mean_indexed(X[:, :, 2], others) * np.sqrt(float(n_other))
    raise ValueError(f"Unknown mechanism {mechanism!r}")


def _std_target(mechanism: str, X: np.ndarray, aux: np.ndarray) -> np.ndarray:
    if mechanism in ("lag_x1", "peer_x1"):
        return X[:, :, 0] - aux
    if mechanism == "market_x1":
        # Contrast between current x1 and the standardized panel-wide x3 shock -> strong non-additive cross-term!
        return X[:, :, 0] - aux
    return aux


def _signal(p: WorldParams, X: np.ndarray, aux: np.ndarray | None) -> np.ndarray:
    x1, x2 = X[:, :, 0], X[:, :, 1]
    base = f_base(x1, x2, p.b1, p.b2, p.b3)
    if p.mechanism == "null":
        return base
    s = (_std_target(p.mechanism, X, aux) - p.std_mean) / p.std_sd
    if p.mechanism in ("ar_guide", "lag_x3", "peer_x3", "market_x3"):
        return base + p.c * s
    if p.mechanism == "ar_anchor":
        # Strong persistent entity shift (makes mean(y_past) cleanly monotone in mu_i)
        # PLUS strong entity-by-x1 interaction (creates large anchor_gap!).
        return base + p.c * s + p.c_int * (s * x1)
    if p.mechanism in ("lag_x1", "peer_x1", "market_x1"):
        return f_base(s, x2, p.b1, p.b2, p.b3)
    raise ValueError(f"Unknown mechanism {p.mechanism!r}")


@lru_cache(maxsize=None)
def world_params(world_id: str) -> WorldParams:
    mechanism, seed = WORLDS[world_id]
    rng = np.random.default_rng(seed)
    b1, b2, b3 = (float(base * m) for base, m in zip(BASE_COEFS, rng.uniform(*COEF_MULT_RANGE, size=3)))
    w_draw = int(rng.choice(WINDOWS))
    k_draw = int(rng.choice(LAG_STEPS))
    w = w_draw if mechanism == "lag_x1" else None
    lag_k = k_draw if mechanism == "lag_x3" else None

    _, entities, steps = PANELS["oracle"]
    X, _, peers, others, entity_mu, _ = _covariates(panel_seed(seed, "oracle"), entities, steps)
    aux = _raw_aux(mechanism, X, peers, others, entity_mu, w, lag_k)
    if aux is None:
        std_mean = std_sd = None
    else:
        q = _std_target(mechanism, X, aux)[WARMUP:]
        std_mean, std_sd = float(q.mean()), float(q.std())

    var_base = float(f_base(X[WARMUP:, :, 0], X[WARMUP:, :, 1], b1, b2, b3).var())
    c: float | None = None
    c_int: float | None = None
    if mechanism in ("ar_guide", "lag_x3", "peer_x3", "market_x3"):
        c = float(np.sqrt(C_VAR_FACTOR * var_base))
    elif mechanism == "ar_anchor":
        # Split extra variance ~55% main shift + ~45% interaction with x1 -> clean monotone mean(y_past) AND big anchor_gap
        c = float(np.sqrt(0.45 * var_base))
        c_int = float(np.sqrt(0.45 * var_base))

    provisional = WorldParams(world_id, mechanism, seed, b1, b2, b3, w, lag_k, c, c_int, 0.0, std_mean, std_sd)
    var_g = float(_signal(provisional, X, aux)[WARMUP:].var())
    sigma = float(np.sqrt(var_g / NOISE_DIVISOR))
    return WorldParams(world_id, mechanism, seed, b1, b2, b3, w, lag_k, c, c_int, sigma, std_mean, std_sd)


@lru_cache(maxsize=None)
def panel(world_id: str, kind: str) -> Panel:
    p = world_params(world_id)
    _, entities, steps = PANELS[kind]
    X, groups, peers, others, entity_mu, rng = _covariates(panel_seed(p.seed, kind), entities, steps)
    aux = _raw_aux(p.mechanism, X, peers, others, entity_mu, p.w, p.lag_k)
    G = _signal(p, X, aux)
    Y = G + rng.normal(scale=p.sigma, size=G.shape)
    for arr in (X, Y, G, aux, groups, peers, others, entity_mu):
        if arr is not None:
            arr.setflags(write=False)
    return Panel(X=X, Y=Y, G=G, Z_true=aux, groups=groups, peers=peers, others=others, entity_mu=entity_mu, params=p)


def r2(y: np.ndarray, prediction: np.ndarray) -> float:
    y = np.asarray(y, dtype=float).ravel()
    pred = np.asarray(prediction, dtype=float).ravel()
    denom = float(np.sum((y - y.mean()) ** 2))
    if denom <= 0.0:
        return 0.0
    return float(1.0 - np.sum((y - pred) ** 2) / denom)


def true_feature_expr(world_id: str) -> list[str]:
    """Reference feature expression(s) inside the world's true framework (evaluator only)."""
    p = world_params(world_id)
    m = p.mechanism
    if m == "null":
        return []
    if m in ("ar_guide", "ar_anchor"):
        return ["mean(y_past)"]
    if m == "lag_x3":
        return [f"h[-{p.lag_k}, 2]"]
    if m == "lag_x1":
        return [f"mean(h[-{p.w}:, 0])"]
    if m == "peer_x3":
        return ["mean(p[:, 2])"]
    if m == "peer_x1":
        return ["mean(p[:, 0])"]
    if m in ("market_x3", "market_x1"):
        return ["mean(m[:, 2])"]
    raise ValueError(f"Unknown mechanism {m!r}")
