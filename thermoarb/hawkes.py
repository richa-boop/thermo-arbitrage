"""Univariate Hawkes process with exponential kernel and covariate baseline.

    lambda(t) = exp(c0 + c1 * x(t)) + alpha * beta * sum_{t_j < t} exp(-beta (t - t_j))

x(t) is piecewise constant on a grid (here: hourly positive wet-bulb anomaly).
alpha is the branching ratio (expected children per event, < 1 for
stationarity) and 1/beta the mean excitation lifetime. Time unit: hours.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass
class HawkesFit:
    c0: float
    c1: float
    alpha: float
    beta: float
    loglik: float
    n_events: int
    se: dict
    converged: bool

    def baseline(self, x):
        return np.exp(self.c0 + self.c1 * np.asarray(x, float))


def simulate(edges: np.ndarray, x: np.ndarray, c0, c1, alpha, beta, rng) -> np.ndarray:
    """Ogata thinning with a piecewise-constant baseline. edges has len(x)+1."""
    mu = np.exp(c0 + c1 * np.asarray(x, float))
    events = []
    t = float(edges[0])
    excite = 0.0  # excitation intensity at time t
    k = 0
    T = float(edges[-1])
    while t < T:
        while k < len(mu) - 1 and edges[k + 1] <= t:
            k += 1
        bound = mu[k] + excite  # excitation only decays until next event
        dt = rng.exponential(1.0 / bound)
        nxt = edges[k + 1]
        if t + dt >= nxt:
            excite *= np.exp(-beta * (nxt - t))
            t = nxt
            continue
        t += dt
        excite *= np.exp(-beta * dt)
        if rng.uniform() * bound <= mu[k] + excite:
            events.append(t)
            excite += alpha * beta
    return np.asarray(events)


def _excitation_sums(events: np.ndarray, beta: float) -> np.ndarray:
    a = np.zeros(len(events))
    for i in range(1, len(events)):
        a[i] = np.exp(-beta * (events[i] - events[i - 1])) * (1.0 + a[i - 1])
    return a


def loglik(params, events, edges, x):
    c0, c1, alpha, beta = params
    if not (0 < alpha < 1 and beta > 0):
        return -np.inf
    T = edges[-1]
    mu = np.exp(c0 + c1 * x)
    comp = np.sum(mu * np.diff(edges)) + alpha * np.sum(1 - np.exp(-beta * (T - events)))
    if len(events) == 0:
        return -comp
    k = np.clip(np.searchsorted(edges, events, side="right") - 1, 0, len(x) - 1)
    lam = mu[k] + alpha * beta * _excitation_sums(events, beta)
    return np.sum(np.log(lam)) - comp


def _to_natural(theta):
    c0, c1, a, b = theta
    return np.array([c0, c1, 1 / (1 + np.exp(-a)), np.exp(b)])


def fit(events: np.ndarray, edges: np.ndarray, x: np.ndarray) -> HawkesFit:
    events = np.sort(np.asarray(events, float))
    events = events[(events >= edges[0]) & (events < edges[-1])]
    x = np.asarray(x, float)
    rate0 = max(len(events), 1) / (edges[-1] - edges[0])
    best = None
    for a0, b0 in ((0.0, np.log(1.0)), (-1.0, np.log(4.0)), (1.0, np.log(0.5))):
        theta0 = np.array([np.log(rate0 * 0.5), 0.0, a0, b0])
        res = minimize(lambda th: -loglik(_to_natural(th), events, edges, x),
                       theta0, method="L-BFGS-B")
        if best is None or res.fun < best.fun:
            best = res
    nat = _to_natural(best.x)
    se = _standard_errors(nat, events, edges, x)
    return HawkesFit(*nat, loglik=-best.fun, n_events=len(events), se=se,
                     converged=bool(best.success))


def _standard_errors(nat, events, edges, x):
    """Observed-information SEs via a central-difference Hessian."""
    names = ["c0", "c1", "alpha", "beta"]
    f = lambda p: loglik(p, events, edges, x)
    k = len(nat)
    h = np.maximum(np.abs(nat), 1e-2) * 1e-3
    H = np.zeros((k, k))
    for i in range(k):
        for j in range(i, k):
            ei = np.zeros(k); ei[i] = h[i]
            ej = np.zeros(k); ej[j] = h[j]
            H[i, j] = H[j, i] = (f(nat + ei + ej) - f(nat + ei - ej)
                                 - f(nat - ei + ej) + f(nat - ei - ej)) / (4 * h[i] * h[j])
    try:
        cov = np.linalg.inv(-H)
        se = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        se = np.full(k, np.nan)
    return dict(zip(names, se))


def excitation_at(query_times: np.ndarray, events: np.ndarray, alpha, beta) -> np.ndarray:
    """Self-excited part of the intensity just before each query time (uses only past events)."""
    out = np.zeros(len(query_times))
    events = np.sort(events)
    j = 0
    s = 0.0
    t_last = -np.inf
    for i, q in enumerate(query_times):
        while j < len(events) and events[j] < q:
            s = s * np.exp(-beta * (events[j] - t_last)) if np.isfinite(t_last) else 0.0
            s += alpha * beta
            t_last = events[j]
            j += 1
        out[i] = s * np.exp(-beta * (q - t_last)) if np.isfinite(t_last) else 0.0
    return out


def expected_count(mu_now, excite_now, alpha, beta, horizon_h=24.0):
    """Approximate E[N(t, t+h)] holding the baseline at its current level.

    Immigrants arrive at mu and existing excitation decays; each event spawns
    1/(1-alpha) events in total, which is applied to both terms.
    """
    imm = mu_now * horizon_h
    fade = excite_now / beta * (1 - np.exp(-beta * horizon_h))
    return (imm + fade) / (1 - alpha)
