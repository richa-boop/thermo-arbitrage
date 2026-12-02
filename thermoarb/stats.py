from __future__ import annotations

import numpy as np

TRADING_DAYS = 252


def ols(y, X, cov="nw", lags=5, clusters=None):
    """OLS with Newey-West, HC1 or cluster-robust standard errors."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    V = sandwich(X, resid, XtX_inv, cov, lags, clusters)
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    return dict(beta=beta, se=se, t=beta / np.where(se > 0, se, np.nan), resid=resid, n=n)


def sandwich(X, resid, bread, cov="nw", lags=5, clusters=None):
    n, k = X.shape
    u = X * resid[:, None]
    if cov == "nw":
        S = u.T @ u
        for lag in range(1, lags + 1):
            w = 1 - lag / (lags + 1)
            G = u[lag:].T @ u[:-lag]
            S += w * (G + G.T)
    elif cov == "hc1":
        S = u.T @ u * n / max(n - k, 1)
    elif cov == "cluster":
        clusters = np.asarray(clusters)
        uniq, inv = np.unique(clusters, return_inverse=True)
        g = len(uniq)
        sums = np.zeros((g, k))
        np.add.at(sums, inv, u)
        S = sums.T @ sums * (g / max(g - 1, 1)) * ((n - 1) / max(n - k, 1))
    else:
        raise ValueError(cov)
    return bread @ S @ bread


def nw_tstat(x, lags=5):
    x = np.asarray(x, float)
    r = ols(x, np.ones((len(x), 1)), "nw", lags)
    return float(r["t"][0])


def perf(pnl, lags=5):
    pnl = np.asarray(pnl, float)
    if len(pnl) < 2 or np.std(pnl) == 0:
        return dict(ann_return=0.0, ann_vol=0.0, sharpe=0.0, nw_t=0.0, max_dd=0.0)
    eq = np.cumsum(pnl)
    return dict(
        ann_return=float(np.mean(pnl) * TRADING_DAYS),
        ann_vol=float(np.std(pnl, ddof=1) * np.sqrt(TRADING_DAYS)),
        sharpe=float(np.mean(pnl) / np.std(pnl, ddof=1) * np.sqrt(TRADING_DAYS)),
        nw_t=nw_tstat(pnl, lags),
        max_dd=float(np.max(np.maximum.accumulate(eq) - eq)),
    )
