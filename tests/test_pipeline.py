"""Integration tests on simulated worlds with known truth."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from thermoarb.analysis import build_signals, firm_signal, run_pipeline
from thermoarb.config import StrategyConfig, WorldConfig
from thermoarb.loaders import export_directory, load_directory
from thermoarb.simulate import simulate_world

CFG = StrategyConfig(n_permutations=100, n_shuffles=50)
quiet = lambda *a: None


@pytest.fixture(scope="module")
def worlds():
    out = {}
    for w in ("causal", "spurious", "null"):
        ds = simulate_world(WorldConfig.world(w, seed=7))
        out[w] = (ds, run_pipeline(ds, CFG, log=quiet))
    return out


def test_physical_layer_recovered(worlds):
    tc = worlds["causal"][1]["truth_checks"]
    assert tc["mapping_accuracy"] >= 0.8
    assert tc["spike_recall_mean"] >= 0.75
    assert tc["hawkes_alpha_mean"] == pytest.approx(0.5, abs=0.1)
    assert tc["hawkes_c1_mean"] == pytest.approx(0.55, abs=0.15)
    assert tc["signal_truth_corr"] > 0.8


def test_causal_world_detected(worlds):
    r = worlds["causal"][1]
    assert r["main"]["hedged_oos"]["sharpe"] > 0
    assert r["causal"]["permutation"]["p_value"] < 0.05
    assert r["causal"]["fundamentals"]["t"] > 2
    assert abs(r["causal"]["placebo"]["hedged"]["alpha_t"]) < 1.96


@pytest.mark.parametrize("world", ["spurious", "null"])
def test_no_false_discovery(worlds, world):
    r = worlds[world][1]
    assert r["main"]["hedged_oos"]["alpha_t"] < 1.96
    assert r["causal"]["permutation"]["p_value"] > 0.05
    assert abs(r["causal"]["iv"]["t_iv"]) < 1.96


def test_fundamentals_distinguish_spurious(worlds):
    assert abs(worlds["spurious"][1]["causal"]["fundamentals"]["t"]) < 1.96
    assert worlds["null"][1]["causal"]["fundamentals"]["t"] > 2


def test_signals_have_no_lookahead():
    """Changing data after a date must not change any signal on or before that date."""
    ds = simulate_world(WorldConfig.world("causal", seed=21, days=500))
    cfg = StrategyConfig()
    base = build_signals(ds, cfg, log=quiet)
    cut = base["train_end"] + pd.Timedelta(days=60)
    lmp2 = ds.lmp.copy()
    lmp2.loc[lmp2.index >= cut] *= 3.0
    temp2 = ds.temp_c.copy()
    temp2.loc[temp2.index >= cut] += 5.0
    pert = build_signals(replace(ds, lmp=lmp2, temp_c=temp2), cfg, log=quiet)
    a = firm_signal(base, 1.0)
    b = firm_signal(pert, 1.0)
    last_close = a.index[a.index + pd.Timedelta(hours=16) <= cut][-1]
    pd.testing.assert_frame_equal(a.loc[:last_close], b.loc[:last_close])
    assert not np.allclose(a.loc[cut:].to_numpy(), b.loc[cut:].to_numpy())


def test_loader_roundtrip(tmp_path):
    ds = simulate_world(WorldConfig.world("causal", seed=5, days=120))
    export_directory(ds, tmp_path)
    ds2 = load_directory(tmp_path)
    np.testing.assert_allclose(ds2.lmp.to_numpy(), ds.lmp.to_numpy(), rtol=1e-5)
    np.testing.assert_allclose(ds2.temp_c.to_numpy(), ds.temp_c.to_numpy())
    np.testing.assert_allclose(ds2.returns[ds.returns.columns].to_numpy(), ds.returns.loc[ds2.returns.index].to_numpy())
    s1 = firm_signal(build_signals(ds, StrategyConfig(), log=quiet), 1.0)
    s2 = firm_signal(build_signals(ds2, StrategyConfig(), log=quiet), 1.0)
    np.testing.assert_allclose(s1.to_numpy(), s2.to_numpy(), rtol=1e-4, atol=1e-6)


def test_null_false_positive_rate():
    """Across many return draws with zero true effect, rejections stay near nominal."""
    from thermoarb.power import power_curve
    ds = simulate_world(WorldConfig.world("null", seed=7))
    sig = build_signals(ds, StrategyConfig(), log=quiet)
    _, summ = power_curve(ds, sig, StrategyConfig(), multiples=(0,), n_seeds=40)
    assert summ["rejection_rate"].iloc[0] <= 0.10


@pytest.mark.parametrize("world,seed", [("causal", 7), ("causal", 11), ("null", 7), ("spurious", 7)])
def test_equation_recovers_true_coefficient(world, seed):
    from thermoarb.model import fit_equation, predict_latest
    cfg = WorldConfig.world(world, seed=seed)
    ds = simulate_world(cfg)
    res = run_pipeline(ds, StrategyConfig(), log=quiet, causal_tests=False)
    eq = fit_equation(res, ds)
    true = (1 - cfg.phi_immediate) * cfg.impact_multiple / 1e4 if cfg.true_exposure else 0.0
    assert abs(eq["g_R"] - true) < 3 * eq["se"]["g_R"]
    if true > 0:
        assert eq["t"]["g_R"] > 3
    pred = predict_latest(res, eq)
    assert len(pred) == len(res["treated"]) and (pred["low_90"] < pred["high_90"]).all()
