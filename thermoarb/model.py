"""The prediction equation.

For firm i at the close of day t:

    E[ r_{i,t+1} - beta_i . f_{t+1} ]  =  a  +  g_R * FMSS^R_{i,t}  +  g_F * FMSS^F_{i,t}

    FMSS^R_{i,t} = 1e4 / mcap_i * sum_f s_f (1 - h_i) * sum_{k in window t} (C_{f,k} - Cbar_{f,t}) * dt
    FMSS^F_{i,t} = 1e4 / mcap_i * sum_f s_f (1 - h_i) * E_t[N_{n(f)}(t, t+24h)] * A_{n(f)} * MW^eff_f

  r            next-day close-to-close return; f = (market, energy) factor returns, beta_i rolling
  s_f          +1 generator, -1 consumer;   h_i  hedge ratio
  C_{f,k}      $/h energy margin rate: generators max(LMP - HR*gas - VOM, 0)*MW,
               consumers LMP * MW_IT * PUE(wet-bulb, dry-bulb)
  Cbar         trailing 30-day mean of C;   dt = 5 minutes
  E_t[N]       Hawkes-expected congestion spikes over the next 24h at the facility's node
  A            average spike area ($/MWh x h) at that node
  g_R, g_F     fitted on the training period by pooled OLS, standard errors clustered by date

FMSS is in basis points of market cap, so g is "return per bp of market cap of margin shock".
In the simulator the true g_R equals (1 - phi) * impact_multiple / 1e4, which the tests check.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .analysis import firm_signal
from .stats import ols


def _panel(res: dict, ds, firms: list):
    sig = res["signals"]
    main = res["main"]
    bdays = sig["bdays"]
    R = firm_signal(sig, 0.0)[firms]
    Fw = firm_signal(sig, 1.0)[firms] - R           # forward component alone
    F = ds.factors.loc[bdays, ["mkt", "energy"]].to_numpy()
    betas = main["betas"]                            # (T, N, 2), past-only, ordered as res["treated"]
    col = [res["treated"].index(f) for f in firms]
    rows = []
    for j, (firm, b_idx) in enumerate(zip(firms, col)):
        r = ds.returns.loc[bdays, firm].to_numpy()
        b = np.nan_to_num(betas[:, b_idx, :])
        abn = r - (b * F).sum(axis=1)
        rows.append(pd.DataFrame(dict(date=bdays[:-1], firm=firm, y=abn[1:],
                                      fmss_r=R[firm].to_numpy()[:-1], fmss_f=Fw[firm].to_numpy()[:-1],
                                      valid=~np.isnan(betas[1:, b_idx, 0]))))
    p = pd.concat(rows, ignore_index=True)
    return p[p["valid"]].drop(columns="valid")


def fit_equation(res: dict, ds, firms: list | None = None) -> dict:
    """Fit g_R, g_F on the training period; evaluate out of sample."""
    firms = firms or res["treated"]
    p = _panel(res, ds, firms)
    train_end = res["signals"]["train_end"]
    tr, te = p[p["date"] < train_end], p[p["date"] >= train_end]
    X = lambda d: np.column_stack([np.ones(len(d)), d["fmss_r"], d["fmss_f"]])
    fit = ols(tr["y"].to_numpy(), X(tr), "cluster", clusters=tr["date"].to_numpy())
    a, gR, gF = fit["beta"]
    resid_sd = float(np.std(fit["resid"], ddof=3))

    pred = X(te) @ fit["beta"]
    y = te["y"].to_numpy()
    oos_r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2) if len(y) else np.nan
    # daily cross-sectional rank correlation (information coefficient)
    ics = []
    for _, g in te.assign(pred=pred).groupby("date"):
        if g["pred"].std() > 0 and len(g) > 3:
            ics.append(g["pred"].rank().corr(g["y"].rank()))
    big = np.abs(pred) > np.quantile(np.abs(pred), 0.9) if len(pred) else np.array([], bool)
    hit = float(np.mean(np.sign(pred[big]) == np.sign(y[big]))) if big.any() else np.nan
    return dict(
        a=float(a), g_R=float(gR), g_F=float(gF),
        se=dict(a=float(fit["se"][0]), g_R=float(fit["se"][1]), g_F=float(fit["se"][2])),
        t=dict(g_R=float(fit["t"][1]), g_F=float(fit["t"][2])),
        resid_sd=resid_sd, n_train=len(tr), n_test=len(te),
        oos_r2=float(oos_r2), mean_ic=float(np.mean(ics)) if ics else np.nan,
        ic_t=float(np.mean(ics) / (np.std(ics, ddof=1) / np.sqrt(len(ics)))) if len(ics) > 2 else np.nan,
        hit_rate_top_decile=hit, firms=firms,
    )


def equation_text(eq: dict) -> str:
    """Human-readable fitted equation. Coefficients: bp of next-day return per 1 bp-of-market-cap shock."""
    return (f"E[next-day abnormal return] = {eq['a']*1e4:+.2f} bp "
            f"{'+' if eq['g_R'] >= 0 else '-'} {abs(eq['g_R'])*1e4:.2f} x FMSS_R "
            f"{'+' if eq['g_F'] >= 0 else '-'} {abs(eq['g_F'])*1e4:.2f} x FMSS_F   "
            f"[FMSS in bp of market cap, result in bp; t-stats {eq['t']['g_R']:.1f} and {eq['t']['g_F']:.1f}; "
            f"day-to-day noise SD {eq['resid_sd']*1e4:.0f} bp]")


def predict_latest(res: dict, eq: dict, z: float = 1.645) -> pd.DataFrame:
    """Expected next-day abnormal return for each firm from the most recent close."""
    sig = res["signals"]
    R = firm_signal(sig, 0.0)[eq["firms"]].iloc[-1]
    F = (firm_signal(sig, 1.0)[eq["firms"]] - firm_signal(sig, 0.0)[eq["firms"]]).iloc[-1]
    mu = eq["a"] + eq["g_R"] * R + eq["g_F"] * F
    out = pd.DataFrame(dict(fmss_realized_bps=R, fmss_forward_bps=F, expected_abnormal_return=mu,
                            low_90=mu - z * eq["resid_sd"], high_90=mu + z * eq["resid_sd"]))
    out.index.name = f"as of close {sig['bdays'][-1].date()}"
    return out.sort_values("expected_abnormal_return")
