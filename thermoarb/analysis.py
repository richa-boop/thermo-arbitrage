"""End-to-end pipeline: Dataset -> signals -> backtests -> causal diagnostics."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from . import causal, hawkes
from .backtest import evaluate, rolling_betas, run_backtest
from .config import StrategyConfig
from .data import STEPS_PER_DAY, Dataset, trading_window_codes
from .events import detect_spikes, spike_area
from .fmss import facility_window_shocks, firm_matrix, sign_of, to_bps
from .geo import map_to_nearest_node
from .weather import climatology_anomaly, pue, wet_bulb_stull


def build_signals(ds: Dataset, cfg: StrategyConfig, log=print) -> dict:
    ds.validate()
    idx5 = ds.lmp.index
    idx_h = ds.temp_c.index
    bdays = pd.bdate_range(idx5[0].normalize(), idx5[-1].normalize())
    codes = trading_window_codes(idx5, bdays)
    n_train_days = int(ds.n_days * cfg.train_frac)
    train_end = idx5[0].normalize() + pd.Timedelta(days=n_train_days)
    T_train_h = n_train_days * 24.0

    # 1. facility -> node
    fac = ds.facilities.copy()
    m = map_to_nearest_node(fac, ds.nodes)
    # an explicit node (e.g. the ISO pricing zone the site actually settles in) overrides geography
    override = fac["node"] if "node" in fac.columns else pd.Series(np.nan, index=fac.index)
    override = override.where(override.isin(set(ds.nodes["node"])))
    fac["node"] = override.fillna(m["node"]).to_numpy()
    fac["dist_km"] = m["dist_km"].to_numpy()

    # 2. wet-bulb and anomaly (climatology fitted on training period only)
    tw = pd.DataFrame(wet_bulb_stull(ds.temp_c.to_numpy(), ds.rh.to_numpy()),
                      index=idx_h, columns=ds.temp_c.columns)
    anom, _ = climatology_anomaly(tw, fit_mask=idx_h < train_end)
    pos_anom = anom.clip(lower=0)

    # 3. spike detection
    events = detect_spikes(ds.lmp, cfg.spike_jump_threshold)

    # 4. Hawkes per node on training events; spike area on training data
    edges_train = np.arange(int(T_train_h) + 1, dtype=float)
    fits, areas = {}, {}
    train5 = idx5 < train_end
    for node in ds.nodes["node"]:
        ev = events[node]
        fits[node] = hawkes.fit(ev[ev < T_train_h], edges_train, pos_anom[node].to_numpy()[: int(T_train_h)])
        areas[node] = spike_area(ds.lmp[node][train5], ev[ev < T_train_h], idx5[0])
    log(f"  hawkes fitted on {len(fits)} nodes")

    # 5. realized facility shocks (analyst view)
    hedge = ds.firms.set_index("firm")["hedge_est"]
    gas = ds.gas.to_numpy()
    realized = facility_window_shocks(fac, "node", "kind", hedge, ds.lmp, ds.temp_c, tw,
                                      gas, codes, len(bdays))

    # 6. forward component: Hawkes-expected spike $ over the next 24h at each close
    close_h = ((bdays + pd.Timedelta(hours=16)) - idx5[0]) / pd.Timedelta(hours=1)
    close_h = close_h.to_numpy()
    hour_idx = np.clip(close_h.astype(int) - 1, 0, len(idx_h) - 1)  # last completed hour
    exp_cost_per_mw = {}
    for node, f in fits.items():
        exc = hawkes.excitation_at(close_h, events[node], f.alpha, f.beta)
        mu = f.baseline(pos_anom[node].to_numpy()[hour_idx])
        exp_cost_per_mw[node] = hawkes.expected_count(mu, exc, f.alpha, f.beta) * areas[node]
    forward = np.zeros_like(realized)
    for j, (_, f) in enumerate(fac.iterrows()):
        if f["kind"] == "generator":
            mw_eff = np.full(len(bdays), f["mw"])
        else:
            mw_eff = f["mw"] * pue(f["kind"], tw[f["node"]].to_numpy()[hour_idx],
                                   ds.temp_c[f["node"]].to_numpy()[hour_idx])
        forward[:, j] = sign_of(f["kind"]) * exp_cost_per_mw[f["node"]] * mw_eff * (1 - hedge[f["firm"]])

    firms_list = list(ds.firms["firm"])
    A = firm_matrix(fac, firms_list)
    mcap = ds.firms.set_index("firm").loc[firms_list, "mcap"].to_numpy()
    return dict(bdays=bdays, codes=codes, fac=fac, tw=tw, anom=anom, events=events, fits=fits,
                areas=areas, realized=realized, forward=forward, A=A, mcap=mcap,
                firms=firms_list, train_end=train_end, n_train_days=n_train_days)


def firm_signal(sig: dict, w_fwd: float, A=None) -> pd.DataFrame:
    A = sig["A"] if A is None else A
    dollars = (sig["realized"] + w_fwd * sig["forward"]) @ A
    return pd.DataFrame(to_bps(dollars, sig["mcap"]), index=sig["bdays"], columns=sig["firms"])


def select_and_backtest(sig, ds: Dataset, cfg: StrategyConfig, universe: list, betas=None):
    """Choose threshold and forward weight on the training period, report out-of-sample."""
    bdays = sig["bdays"]
    is_mask = (bdays < sig["train_end"]) & (np.arange(len(bdays)) >= cfg.warmup_days)
    oos_mask = bdays >= sig["train_end"]
    rets = ds.returns.loc[bdays, universe]
    facs = ds.factors.loc[bdays]
    if betas is None:
        betas = rolling_betas(rets, facs, cfg.beta_window)
    grid = []
    for w_fwd in cfg.forward_weights:
        s = firm_signal(sig, w_fwd)[universe]
        absvals = np.abs(s.to_numpy()[is_mask])
        absvals = absvals[absvals > 0]
        for q in cfg.threshold_quantiles:
            thr = float(np.quantile(absvals, q)) if len(absvals) else 0.0
            bt = run_backtest(s, rets, facs, ds.firms, thr, cfg, betas, hedge=True)
            pnl = bt["pnl"][is_mask]
            sr = pnl.mean() / pnl.std() * np.sqrt(252) if pnl.std() > 0 else -np.inf
            grid.append(dict(w_fwd=w_fwd, quantile=q, threshold=thr, is_sharpe=float(sr)))
    best = max(grid, key=lambda g: g["is_sharpe"])
    s = firm_signal(sig, best["w_fwd"])[universe]
    out = dict(params=best, grid=grid, signal=s, betas=betas, is_mask=is_mask, oos_mask=oos_mask)
    for name, hedge, costs in (("naive", False, True), ("hedged", True, True), ("hedged_gross", True, False)):
        bt = run_backtest(s, rets, facs, ds.firms, best["threshold"], cfg, betas, hedge=hedge, costs=costs)
        out[name] = bt
        out[name + "_is"] = evaluate(bt["pnl"][is_mask], facs, cfg.nw_lags)
        out[name + "_oos"] = evaluate(bt["pnl"][oos_mask], facs, cfg.nw_lags)
    return out


def run_pipeline(ds: Dataset, cfg: StrategyConfig | None = None, log=print, causal_tests=True) -> dict:
    cfg = cfg or StrategyConfig()
    t0 = time.time()
    log("building signals ...")
    sig = build_signals(ds, cfg, log)
    treated = list(ds.firms.loc[ds.firms["group"] == "treated", "firm"])
    placebo = list(ds.firms.loc[ds.firms["group"] == "placebo", "firm"])
    log("backtesting treated universe ...")
    main = select_and_backtest(sig, ds, cfg, treated)
    res = dict(signals=sig, main=main, treated=treated, placebo=placebo, cfg=cfg)
    if causal_tests:
        log("causal diagnostics ...")
        res["causal"] = causal.run_all(sig, ds, cfg, main, treated, placebo)
    if ds.truth:
        res["truth_checks"] = causal.truth_checks(sig, ds)
    res["runtime_s"] = time.time() - t0
    log(f"done in {res['runtime_s']:.1f}s")
    return res
