"""Event-driven long-short backtest.

At each close t: take firms whose |FMSS| exceeds the threshold, weight by
signed FMSS (long positive margin shocks, short negative), scale to unit
gross, cap each name at adv_cap x ADV, then (hedged variant) offset the
book's estimated market and energy betas with the factor portfolios.
Held close t -> close t+1. Costs: half-spread + commission on name
turnover, hedge_cost_bps on hedge turnover. Betas use only past returns.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import StrategyConfig
from .stats import ols, perf


def rolling_betas(returns: pd.DataFrame, factors: pd.DataFrame, window: int) -> np.ndarray:
    """betas[t] estimated on days t-window .. t-1 (no look-ahead). Shape (T, N, 2)."""
    R = returns.to_numpy()
    F = factors[["mkt", "energy"]].to_numpy()
    T, N = R.shape
    out = np.full((T, N, 2), np.nan)
    for t in range(window, T):
        X = np.column_stack([np.ones(window), F[t - window:t]])
        b = np.linalg.lstsq(X, R[t - window:t], rcond=None)[0]
        out[t] = b[1:].T
    return out


def run_backtest(signal: pd.DataFrame, returns: pd.DataFrame, factors: pd.DataFrame,
                 firms: pd.DataFrame, threshold: float, cfg: StrategyConfig,
                 betas: np.ndarray | None = None, hedge: bool = True, costs: bool = True) -> dict:
    firms = firms.set_index("firm").loc[signal.columns]
    S = signal.to_numpy()
    R = returns[signal.columns].to_numpy()
    F = factors[["mkt", "energy"]].to_numpy()
    T, N = S.shape
    if betas is None:
        betas = rolling_betas(returns[signal.columns], factors, cfg.beta_window)
    cap = cfg.adv_cap * firms["adv_usd"].to_numpy() / cfg.capital_usd
    tc = (firms["spread_bps"].to_numpy() / 2 + cfg.commission_bps) / 1e4

    W = np.zeros((T, N))
    H = np.zeros((T, 2))
    for t in range(T):
        raw = np.where(np.abs(S[t]) > threshold, S[t], 0.0)
        gross = np.abs(raw).sum()
        if gross == 0 or np.isnan(betas[t]).any():
            continue
        w = np.clip(raw / gross, -cap, cap)
        W[t] = w
        if hedge:
            H[t] = -(w @ betas[t])  # factor positions offsetting book beta

    pnl = np.zeros(T)
    pnl[1:] = (W[:-1] * R[1:]).sum(axis=1) + (H[:-1] * F[1:]).sum(axis=1)
    turnover = np.abs(np.diff(W, axis=0, prepend=np.zeros((1, N))))
    hturn = np.abs(np.diff(H, axis=0, prepend=np.zeros((1, 2))))
    cost = turnover @ tc + hturn.sum(axis=1) * cfg.hedge_cost_bps / 1e4
    if costs:
        pnl[1:] -= cost[:-1]
    pnl = pd.Series(pnl, index=signal.index)
    return dict(pnl=pnl, weights=pd.DataFrame(W, index=signal.index, columns=signal.columns),
                hedges=pd.DataFrame(H, index=signal.index, columns=["mkt", "energy"]),
                active_days=int((np.abs(W).sum(axis=1) > 0).sum()),
                avg_turnover=float(turnover.sum(axis=1).mean()))


def evaluate(pnl: pd.Series, factors: pd.DataFrame, lags=5) -> dict:
    p = perf(pnl.to_numpy(), lags)
    X = np.column_stack([np.ones(len(pnl)), factors.loc[pnl.index, ["mkt", "energy"]].to_numpy()])
    r = ols(pnl.to_numpy(), X, "nw", lags)
    p.update(alpha_ann=float(r["beta"][0] * 252), alpha_t=float(r["t"][0]),
             beta_mkt=float(r["beta"][1]), beta_energy=float(r["beta"][2]))
    return p
