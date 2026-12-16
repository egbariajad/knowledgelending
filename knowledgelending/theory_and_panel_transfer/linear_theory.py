"""Sec. 2.3: with the old model frozen, adding the new variable as it is (raw form) keeps only 1 - rho^2 of the gain
in population R^2 that a full refit reaches; adding its part unexplained by x (net form) keeps all of it."""
import numpy as np


def raw_fraction(rho):
    return 1.0 - rho ** 2


def simulated_raw_fraction(rho, d=6, n=4000, n_reps=1000, seed=0):
    """Monte Carlo check. y = beta'x + s + e with x ~ N(0, I_d), corr(s, x1) = rho and unit noise. The old model is the
    population fit on x alone, beta + rho * e1. The raw form fits alpha * s to its residuals on n rows. Each fit is
    scored by its exact population error, sigma^2 + ||theta - beta||^2 + (alpha - 1)^2 + 2 rho (theta - beta)_1 (alpha - 1)."""
    rng = np.random.default_rng(seed)
    beta = np.linspace(1.2, 0.2, d)
    old = beta.copy()
    old[0] += rho
    errors = []
    for _ in range(n_reps):
        X = rng.standard_normal((n, d))
        s = rho * X[:, 0] + np.sqrt(1 - rho ** 2) * rng.standard_normal(n)
        y = X @ beta + s + rng.standard_normal(n)
        alpha = s @ (y - X @ old) / (s @ s)
        errors.append(1 + rho ** 2 + (alpha - 1) ** 2 + 2 * rho * rho * (alpha - 1))
    gap = 1 - rho ** 2                       # the old model's error minus the full refit's, both in population
    return (1 + gap - np.mean(errors)) / gap


def run_linear_check():
    return [{"rho": r / 10, "raw_fraction": raw_fraction(r / 10),
             "simulated": float(simulated_raw_fraction(r / 10, seed=100 + r))} for r in range(10)]
