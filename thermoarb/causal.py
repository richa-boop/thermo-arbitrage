"""Diagnostics that separate a causal margin channel from correlation.

1. fundamentals   do FMSS $ shocks show up in reported quarterly operating income?
2. placebo        same strategy on firms whose 'facilities' carry no true exposure
3. permutation    circularly shift the signal in time; p-value of OOS Sharpe
4. facility_shuffle  reassign facilities among same-class firms; does firm-specific
                  exposure beat generic 'consumers lose when it is hot'?
5. iv_2sls        instrument FMSS with exposure-weighted wet-bulb anomaly, controlling
                  for same-day market and energy factor returns
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import evaluate, rolling_betas, run_backtest
from .events import recall
from .stats import ols


def _oos_sharpe(signal, ds, cfg, threshold, betas, oos_mask, hedge=True):
    bdays = signal.index
    bt = run_backtest(signal, ds.returns.loc[bdays, signal.columns], ds.factors.loc[bdays],
                      ds.firms, threshold, cfg, betas, hedge=hedge)
    p = bt["pnl"][oos_mask]
    return float(p.mean() / p.std() * np.sqrt(252)) if p.std() > 0 else 0.0


def _threshold(signal, is_mask, q):
    a = np.abs(signal.to_numpy()[is_mask])
    a = a[a > 0]
    return float(np.quantile(a, q)) if len(a) else 0.0


def fundamentals_test(sig, ds, treated):
    if ds.fundamentals is None:
        return None
    from .analysis import firm_signal
    s = firm_signal(sig, 0.0)  # realized only, in bps of mcap
    dollars = s[treated] * sig["mcap"][[sig["firms"].index(f) for f in treated]] / 1e4
    q_fmss = dollars.groupby(dollars.index.to_period("Q")).sum()
    fund = ds.fundamentals.copy()
    fund.index = pd.PeriodIndex(fund.index, freq="Q")
    common = q_fmss.index.intersection(fund.index)[1:]  # drop warm-up quarter
    x = q_fmss.loc[common, treated].to_numpy().ravel()
    y = fund.loc[common, treated].to_numpy().ravel()
    scale = np.std(x) or 1.0
    r = ols(y / scale, np.column_stack([np.ones_like(x), x / scale]), "hc1")
    return dict(slope=float(r["beta"][1]), t=float(r["t"][1]), n=int(r["n"]),
                corr=float(np.corrcoef(x, y)[0, 1]))


def placebo_test(sig, ds, cfg, main, placebo):
    from .analysis import firm_signal
    if not placebo:
        return None
    s = firm_signal(sig, main["params"]["w_fwd"])[placebo]
    bdays = s.index
    betas = rolling_betas(ds.returns.loc[bdays, placebo], ds.factors.loc[bdays], cfg.beta_window)
    thr = _threshold(s, main["is_mask"], main["params"]["quantile"])
    out = {}
    for name, hedge in (("naive", False), ("hedged", True)):
        bt = run_backtest(s, ds.returns.loc[bdays, placebo], ds.factors.loc[bdays], ds.firms, thr, cfg, betas, hedge)
        out[name] = evaluate(bt["pnl"][main["oos_mask"]], ds.factors, cfg.nw_lags)
        out[name + "_pnl"] = bt["pnl"]
    return out


def permutation_test(ds, cfg, main, rng):
    s = main["signal"]
    oos = main["oos_mask"]
    obs = main["hedged_oos"]["sharpe"]
    T = len(s)
    null = []
    for _ in range(cfg.n_permutations):
        k = int(rng.integers(20, T - 20))
        shifted = pd.DataFrame(np.roll(s.to_numpy(), k, axis=0), index=s.index, columns=s.columns)
        null.append(_oos_sharpe(shifted, ds, cfg, main["params"]["threshold"], main["betas"], oos))
    null = np.array(null)
    return dict(observed=obs, null_mean=float(null.mean()), null_sd=float(null.std()),
                p_value=float((1 + np.sum(null >= obs)) / (len(null) + 1)), null=null)


def facility_shuffle_test(sig, ds, cfg, main, treated, rng):
    from .analysis import firm_signal
    fac = sig["fac"].reset_index(drop=True)
    firm_cls = ds.firms.set_index("firm")["type"].map(
        lambda t: "gen" if t.endswith("gen") else "consumer")
    is_t = fac["firm"].isin(treated).to_numpy()
    obs = main["hedged_oos"]["sharpe"]
    null = []
    for _ in range(cfg.n_shuffles):
        owners = fac["firm"].to_numpy().copy()
        for cls in ("gen", "consumer"):
            sel = np.flatnonzero(is_t & (fac["firm"].map(firm_cls) == cls).to_numpy())
            owners[sel] = owners[rng.permutation(sel)]
        A = np.zeros_like(sig["A"])
        pos = {f: i for i, f in enumerate(sig["firms"])}
        A[np.arange(len(owners)), [pos[o] for o in owners]] = 1.0
        s = firm_signal(sig, main["params"]["w_fwd"], A)[treated]
        thr = _threshold(s, main["is_mask"], main["params"]["quantile"])
        null.append(_oos_sharpe(s, ds, cfg, thr, main["betas"], main["oos_mask"]))
    null = np.array(null)
    return dict(observed=obs, null_mean=float(null.mean()), null_sd=float(null.std()),
                p_value=float((1 + np.sum(null >= obs)) / (len(null) + 1)), null=null)


def iv_2sls(sig, ds, main, treated):
    """r_{i,t+1} = b * FMSS_{i,t} + controls; FMSS instrumented by exposure-weighted heat."""
    from .analysis import firm_signal
    bdays = sig["bdays"]
    s = firm_signal(sig, main["params"]["w_fwd"])
    fac = sig["fac"]
    hedge = ds.firms.set_index("firm")["hedge_est"]
    mcap = pd.Series(sig["mcap"], index=sig["firms"])
    # window-average positive wet-bulb anomaly at each node
    codes = sig["codes"]
    keep = codes < len(bdays)
    # instrument: window mean of exp(c1_hat * positive wet-bulb anomaly), i.e. the
    # weather-only part of the fitted Hawkes baseline (a function of weather alone)
    pos = sig["anom"].clip(lower=0)
    cnt = np.bincount(codes[keep], minlength=len(bdays))
    node_heat = {}
    for n in pos.columns:
        g5 = np.repeat(np.exp(sig["fits"][n].c1 * pos[n].to_numpy()), 12)
        node_heat[n] = np.bincount(codes[keep], weights=g5[keep], minlength=len(bdays)) / np.maximum(cnt, 1)
    Z = pd.DataFrame(0.0, index=bdays, columns=sig["firms"])
    for _, f in fac.iterrows():
        sgn = 1.0 if f["kind"] == "generator" else -1.0
        Z[f["firm"]] += sgn * f["mw"] * (1 - hedge[f["firm"]]) / mcap[f["firm"]] * node_heat[f["node"]] * 1e6
    oos = np.flatnonzero(main["oos_mask"][:-1])
    rows = []
    F = ds.factors.loc[bdays, ["mkt", "energy"]].to_numpy()
    fac_next = F[1:]
    for i, firm in enumerate(treated):
        # abnormal return: strip firm-specific factor exposure with past-only betas;
        # pooled factor controls alone leave (beta_i - mean beta) x factor in the
        # error, which correlates with heat and biases the IV
        b = np.nan_to_num(main["betas"][1:, i, :])
        y = ds.returns.loc[bdays, firm].to_numpy()[1:] - (b * fac_next).sum(axis=1)
        rows.append(np.column_stack([y[oos], s[firm].to_numpy()[:-1][oos], Z[firm].to_numpy()[:-1][oos],
                                     fac_next[oos], oos]))
    D = np.vstack(rows)
    y, x, z, W, dates = D[:, 0], D[:, 1], D[:, 2], np.column_stack([np.ones(len(D)), D[:, 3:5]]), D[:, 5]
    sx, sz = x.std() or 1, z.std() or 1
    x, z = x / sx, z / sz
    first = ols(x, np.column_stack([z, W]), "cluster", clusters=dates)
    xhat = np.column_stack([z, W]) @ first["beta"]
    X2 = np.column_stack([xhat, W])
    bread = np.linalg.pinv(X2.T @ X2)
    beta = bread @ X2.T @ y
    resid = y - np.column_stack([x, W]) @ beta  # structural residuals use actual x
    from .stats import sandwich
    V = sandwich(X2, resid, bread, "cluster", clusters=dates)
    se = np.sqrt(np.diag(V))
    ols_res = ols(y, np.column_stack([x, W]), "cluster", clusters=dates)
    return dict(beta_iv=float(beta[0]), t_iv=float(beta[0] / se[0]),
                first_stage_F=float(first["t"][0] ** 2),
                beta_ols=float(ols_res["beta"][0]), t_ols=float(ols_res["t"][0]), n=len(y),
                units="return per 1 SD of FMSS")


def run_all(sig, ds, cfg, main, treated, placebo, seed=123):
    rng = np.random.default_rng(seed)
    return dict(
        fundamentals=fundamentals_test(sig, ds, treated),
        placebo=placebo_test(sig, ds, cfg, main, placebo),
        permutation=permutation_test(ds, cfg, main, rng),
        facility_shuffle=facility_shuffle_test(sig, ds, cfg, main, treated, rng),
        iv=iv_2sls(sig, ds, main, treated),
    )


def truth_checks(sig, ds):
    """Compare pipeline intermediates to the simulator's ground truth."""
    t = ds.truth
    cfg = t["config"]
    facs = t["facilities"].set_index("facility")
    fac = sig["fac"].set_index("facility")
    mapping_acc = float((fac["node"] == facs.loc[fac.index, "true_node"]).mean())
    rec = [recall(t["true_events"][n], sig["events"][n]) for n in t["true_events"]]
    fits = sig["fits"]
    from .analysis import firm_signal
    s = firm_signal(sig, 0.0)
    true = t["firm_shock"] / t["firms"].set_index("firm")["mcap"] * 1e4
    treated = [f for f in s.columns if t["firms"].set_index("firm").loc[f, "group"] == "treated"]
    a, b = s[treated].to_numpy().ravel(), true[treated].to_numpy().ravel()
    corr = float(np.corrcoef(a, b)[0, 1]) if b.std() > 0 else float("nan")  # nan: no true exposure
    return dict(
        mapping_accuracy=mapping_acc,
        spike_recall_mean=float(np.nanmean(rec)),
        hawkes_alpha_true=cfg.hawkes_alpha,
        hawkes_alpha_mean=float(np.mean([f.alpha for f in fits.values()])),
        hawkes_beta_true=cfg.hawkes_beta,
        hawkes_beta_mean=float(np.mean([f.beta for f in fits.values()])),
        hawkes_c1_true=cfg.hawkes_c1,
        hawkes_c1_mean=float(np.mean([f.c1 for f in fits.values()])),
        signal_truth_corr=corr,
    )
