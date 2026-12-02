from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class WorldConfig:
    """Ground-truth parameters for the synthetic world.

    Three preset worlds let us check that the pipeline can tell causation
    from correlation:
      causal   - real margin exposure, market under-reacts (true alpha exists)
      spurious - no real exposure (fully hedged in truth) but heat drives the
                 energy-sector factor: naive backtests look profitable
      null     - real exposure but returns ignore it and no heat confounder
    """

    name: str = "causal"
    seed: int = 7
    start: str = "2024-01-01"
    days: int = 730
    nodes_per_iso: int = 8

    n_datacenter: int = 6
    n_industrial: int = 6
    n_merchant_gen: int = 6
    n_hedged_gen: int = 2
    n_placebo: int = 8

    # Hawkes congestion process (time unit: hours)
    hawkes_c0: float = float(np.log(0.008))  # baseline log-intensity
    hawkes_c1: float = 0.55                   # per degC of positive wet-bulb anomaly
    hawkes_alpha: float = 0.5                 # branching ratio
    hawkes_beta: float = 2.0                  # decay rate per hour
    spike_median: float = 400.0               # $/MWh
    spike_sigma: float = 0.7
    spike_tau_min: float = 25.0

    # Analyst measurement error
    mapping_error_prob: float = 0.15
    hedge_noise: float = 0.10
    cooling_misclass_prob: float = 0.15

    # Return-generating process
    true_exposure: bool = True     # False -> true margin shocks are zero
    impact_multiple: float = 30.0  # days of a shock investors capitalise
    phi_immediate: float = 0.4     # share priced the same day (rest next day)
    kappa_energy: float = 0.008    # energy-factor return per SD of heat
    idio_vol: float = 0.016

    @classmethod
    def world(cls, name: str, **overrides) -> "WorldConfig":
        presets = {
            "causal": dict(),
            "spurious": dict(true_exposure=False),
            "null": dict(impact_multiple=0.0, kappa_energy=0.0),
        }
        if name not in presets:
            raise ValueError(f"unknown world {name!r}; choose from {list(presets)}")
        return replace(cls(name=name), **{**presets[name], **overrides})


@dataclass(frozen=True)
class StrategyConfig:
    train_frac: float = 0.5
    warmup_days: int = 40
    spike_jump_threshold: float = 100.0   # $/MWh jump that flags a new spike
    threshold_quantiles: tuple = (0.6, 0.8, 0.9)
    forward_weights: tuple = (0.0, 1.0)
    beta_window: int = 120
    capital_usd: float = 20e6
    adv_cap: float = 0.05                 # max position as share of ADV
    commission_bps: float = 2.0
    hedge_cost_bps: float = 1.0
    nw_lags: int = 5
    n_permutations: int = 200
    n_shuffles: int = 100
