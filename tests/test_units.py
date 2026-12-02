"""Fast unit tests: each component against known answers."""
import numpy as np
import pandas as pd
import pytest

from thermoarb import hawkes
from thermoarb.backtest import evaluate, run_backtest
from thermoarb.config import StrategyConfig
from thermoarb.data import trading_window_codes
from thermoarb.events import detect_spikes, recall
from thermoarb.geo import haversine_km, map_to_nearest_node
from thermoarb.loaders import rh_from_dewpoint
from thermoarb.stats import ols
from thermoarb.weather import climatology_anomaly, pue, wet_bulb_stull


def test_stull_reference_value():
    # Stull (2011) worked example: 20 degC, 50 % RH -> 13.7 degC
    assert wet_bulb_stull(20.0, 50.0) == pytest.approx(13.7, abs=0.05)


def test_wet_bulb_equals_dry_bulb_near_saturation():
    assert wet_bulb_stull(25.0, 99.0) == pytest.approx(25.0, abs=0.6)


def test_wet_bulb_below_dry_bulb():
    t = np.linspace(0, 45, 50)
    for rh in (20, 50, 80):
        assert np.all(wet_bulb_stull(t, rh) < t)


def test_rh_from_dewpoint():
    assert rh_from_dewpoint(20.0, 20.0) == pytest.approx(100.0)
    assert rh_from_dewpoint(30.0, 20.0) == pytest.approx(55.0, abs=1.5)


def test_pue_monotone_in_wet_bulb():
    tw = np.array([10.0, 18.0, 24.0, 28.0])
    p = pue("dc_evap", tw, tw + 6)
    assert np.all(np.diff(p) >= 0) and p[0] == pytest.approx(1.10)


def test_haversine_london_paris():
    assert haversine_km(51.5074, -0.1278, 48.8566, 2.3522) == pytest.approx(343.5, abs=2)


def test_nearest_node():
    nodes = pd.DataFrame(dict(node=["A", "B"], lat=[30.0, 40.0], lon=[-97.0, -77.0]))
    pts = pd.DataFrame(dict(lat=[30.2, 39.5], lon=[-97.1, -76.0]))
    assert list(map_to_nearest_node(pts, nodes)["node"]) == ["A", "B"]


def test_climatology_removes_cycles():
    idx = pd.date_range("2024-01-01", periods=24 * 365 * 2, freq="h")
    doy, hr = idx.dayofyear.to_numpy(), idx.hour.to_numpy()
    rng = np.random.default_rng(0)
    y = 20 + 10 * np.cos(2 * np.pi * (doy - 200) / 365.25) + 5 * np.cos(2 * np.pi * (hr - 15) / 24) + rng.normal(0, 1, len(idx))
    anom, _ = climatology_anomaly(pd.DataFrame({"x": y}, index=idx), fit_mask=idx < "2025-01-01")
    assert abs(anom["x"].mean()) < 0.1 and anom["x"].std() == pytest.approx(1.0, abs=0.1)


def test_hawkes_recovers_parameters():
    rng = np.random.default_rng(3)
    edges = np.arange(24 * 365 * 2 + 1, dtype=float)
    x = np.clip(rng.normal(0, 1.5, len(edges) - 1), 0, None)
    x = pd.Series(x).rolling(48, min_periods=1).mean().to_numpy() * 2
    ev = hawkes.simulate(edges, x, np.log(0.01), 0.6, 0.5, 2.0, rng)
    f = hawkes.fit(ev, edges, x)
    assert f.converged
    assert f.alpha == pytest.approx(0.5, abs=0.08)
    assert f.beta == pytest.approx(2.0, rel=0.25)
    assert f.c1 == pytest.approx(0.6, abs=0.12)
    assert abs(f.c1 - 0.6) < 3 * f.se["c1"]


def test_hawkes_no_excitation_when_poisson():
    rng = np.random.default_rng(4)
    edges = np.arange(20000 + 1, dtype=float)
    ev = np.sort(rng.uniform(0, 20000, 1000))
    f = hawkes.fit(ev, edges, np.zeros(20000))
    assert f.alpha < 0.1


def test_excitation_uses_only_past():
    ev = np.array([1.0, 5.0])
    out = hawkes.excitation_at(np.array([0.5, 1.0, 1.5, 5.0]), ev, 0.5, 2.0)
    assert out[0] == 0 and out[1] == 0          # event at t=1 not counted at t=1
    assert out[2] == pytest.approx(0.5 * 2 * np.exp(-1.0))


def test_spike_detection_recall():
    idx = pd.date_range("2024-01-01", periods=288 * 30, freq="5min")
    rng = np.random.default_rng(5)
    base = 30 + rng.normal(0, 1, len(idx))
    true_bins = np.sort(rng.choice(np.arange(10, len(idx) - 10), 60, replace=False))
    imp = np.zeros(len(idx)); imp[true_bins] = 300 + rng.uniform(0, 500, 60)
    from scipy.signal import lfilter
    lmp = base + lfilter([1], [1, -np.exp(-5 / 25)], imp)
    ev = detect_spikes(pd.DataFrame({"n": lmp}, index=idx), 100)["n"]
    true_h = true_bins * 5 / 60 + 2.5 / 60
    assert recall(true_h, ev) > 0.95
    assert len(ev) <= 62


def test_trading_windows_end_at_close():
    idx = pd.date_range("2024-01-05", periods=288 * 4, freq="5min")  # Fri..Mon
    bdays = pd.bdate_range("2024-01-05", "2024-01-08")
    c = trading_window_codes(idx, bdays)
    s = pd.Series(c, index=idx)
    assert s[pd.Timestamp("2024-01-05 15:55")] == 0
    assert s[pd.Timestamp("2024-01-05 16:00")] == 1      # Friday after close -> Monday
    assert s[pd.Timestamp("2024-01-07 12:00")] == 1
    assert s[pd.Timestamp("2024-01-08 16:00")] == 2      # beyond last close -> dropped


def test_ols_and_nw():
    rng = np.random.default_rng(1)
    X = np.column_stack([np.ones(5000), rng.normal(size=5000)])
    y = 0.5 + 2 * X[:, 1] + rng.normal(size=5000)
    r = ols(y, X, "nw", 5)
    assert r["beta"] == pytest.approx([0.5, 2.0], abs=0.05)
    assert r["se"][1] == pytest.approx(1 / np.sqrt(5000), rel=0.15)


def _toy_market(T=600, N=6, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-01", periods=T)
    firms = [f"F{i}" for i in range(N)]
    F = pd.DataFrame({"mkt": rng.normal(0, 0.01, T), "energy": rng.normal(0, 0.015, T)}, index=idx)
    beta_m, beta_e = rng.uniform(0.5, 1.5, N), rng.uniform(0, 1.5, N)
    R = pd.DataFrame(np.outer(F["mkt"], beta_m) + np.outer(F["energy"], beta_e) + rng.normal(0, 0.01, (T, N)),
                     index=idx, columns=firms)
    meta = pd.DataFrame(dict(firm=firms, adv_usd=1e12, spread_bps=4.0))
    return R, F, meta, rng


def test_backtest_perfect_foresight_and_costs():
    R, F, meta, rng = _toy_market()
    signal = R.shift(-1).fillna(0) * 1e4                 # knows tomorrow's return
    cfg = StrategyConfig(beta_window=60)
    gross = run_backtest(signal, R, F, meta, 0.0, cfg, hedge=False, costs=False)
    net = run_backtest(signal, R, F, meta, 0.0, cfg, hedge=False, costs=True)
    assert evaluate(gross["pnl"].iloc[61:], F)["sharpe"] > 5
    assert (gross["pnl"] - net["pnl"]).iloc[61:].min() >= 0       # costs only subtract


def test_backtest_no_lookahead_on_random_signal():
    R, F, meta, rng = _toy_market(seed=2)
    signal = pd.DataFrame(rng.normal(size=R.shape), index=R.index, columns=R.columns)
    bt = run_backtest(signal, R, F, meta, 0.0, StrategyConfig(beta_window=60), costs=False)
    assert abs(evaluate(bt["pnl"].iloc[61:], F)["nw_t"]) < 3


def test_hedge_removes_factor_exposure():
    R, F, meta, rng = _toy_market(seed=3)
    long_energy = pd.DataFrame(1.0, index=R.index, columns=R.columns)   # all long
    cfg = StrategyConfig(beta_window=120)
    nh = run_backtest(long_energy, R, F, meta, 0.0, cfg, hedge=False, costs=False)
    h = run_backtest(long_energy, R, F, meta, 0.0, cfg, hedge=True, costs=False)
    e_nh = evaluate(nh["pnl"].iloc[121:], F)
    e_h = evaluate(h["pnl"].iloc[121:], F)
    assert e_nh["beta_energy"] > 0.3
    assert abs(e_h["beta_energy"]) < 0.08 and abs(e_h["beta_mkt"]) < 0.08
