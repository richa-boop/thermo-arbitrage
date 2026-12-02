"""Power and size of the design: redraw returns from the same physical world.

For each true effect size (impact_multiple) and seed, returns are redrawn,
the strategy parameters are re-selected in-sample, and we record whether the
out-of-sample hedged alpha is significant (NW t > 1.96), both net of costs
(is it profitable?) and gross (is the effect statistically there?). At effect 0 this is
the false-positive rate, which should sit near the nominal 2.5 % one-sided.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from .analysis import select_and_backtest
from .config import StrategyConfig
from .simulate import draw_returns


def power_curve(ds, sig, cfg: StrategyConfig, multiples=(0, 10, 20, 30, 45, 60, 90), n_seeds=20, seed=1000):
    t = ds.truth
    wcfg = t["config"]
    treated = list(ds.firms.loc[ds.firms["group"] == "treated", "firm"])
    rows = []
    for M in multiples:
        for k in range(n_seeds):
            rng = np.random.default_rng(seed + 7919 * k + int(M * 13))
            rets, facs = draw_returns(replace(wcfg, kappa_energy=wcfg.kappa_energy), t["firms"],
                                      t["firm_shock"], t["heat"], rng, impact_multiple=M)
            d2 = replace(ds, returns=rets, factors=facs)
            res = select_and_backtest(sig, d2, cfg, treated)
            o, g = res["hedged_oos"], res["hedged_gross_oos"]
            rows.append(dict(impact_multiple=M, seed=k, sharpe=o["sharpe"], alpha_t=o["alpha_t"],
                             reject=o["alpha_t"] > 1.96, gross_alpha_t=g["alpha_t"],
                             reject_gross=g["alpha_t"] > 1.96))
    df = pd.DataFrame(rows)
    summary = df.groupby("impact_multiple").agg(rejection_rate=("reject", "mean"),
                                                rejection_rate_gross=("reject_gross", "mean"),
                                                median_sharpe=("sharpe", "median"),
                                                median_alpha_t=("alpha_t", "median")).reset_index()
    return df, summary
