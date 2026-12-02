"""Thermo-Arbitrage: grid congestion + wet-bulb stress -> equity return dispersion.

Pipeline modules
----------------
geo        facility -> nearest pricing node (haversine)
weather    Stull wet-bulb, harmonic climatology, anomalies, PUE models
events     congestion-spike detection from 5-minute LMPs
hawkes     exponential-kernel Hawkes process with covariate baseline (simulate + MLE)
fmss       Facility Margin Shock Score (realized + Hawkes-forward component)
backtest   market/energy-beta hedged long-short backtest with costs & ADV caps
causal     fundamentals link, placebo, permutation, facility-shuffle, 2SLS
simulate   synthetic world with known ground truth (causal / spurious / null)
loaders    CSV adapters for real ERCOT/PJM/weather/equity data
analysis   end-to-end pipeline
report     HTML report
"""

__version__ = "0.1.0"
