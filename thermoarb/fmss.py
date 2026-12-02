"""Facility Margin Shock Score.

Realized component (per facility, per trading window):
    consumers   shock = -(cost_rate - trailing 30d mean cost_rate) * (1 - hedge) * dt
                cost_rate = LMP * MW_IT * PUE(wet-bulb, dry-bulb)
    generators  shock = +(margin_rate - trailing 30d mean margin_rate) * (1 - hedge) * dt
                margin_rate = max(LMP - heat_rate * gas - VOM, 0) * MW

i.e. the $ deviation of energy margin from its recent run-rate. Positive is
good for margins. Forward component: Hawkes-expected spikes over the next 24h
times the average spike area at the node, converted to $ the same way.
FMSS (bps of market cap) = (realized + w_fwd * forward) / mcap * 1e4.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import STEPS_PER_DAY
from .weather import pue

VOM = 4.0  # $/MWh variable O&M
DT_H = 5 / 60


def facility_rate(kind, mw, heat_rate, lmp5, temp_h, tw_h, gas_daily):
    """$/hour cost (consumers) or gross margin (generators) on the 5-min grid."""
    if kind == "generator":
        gas5 = np.repeat(gas_daily, STEPS_PER_DAY)
        return np.clip(lmp5 - heat_rate * gas5 - VOM, 0, None) * mw
    load = mw * np.repeat(pue(kind, tw_h, temp_h), 12)
    return lmp5 * load


def sign_of(kind) -> float:
    return 1.0 if kind == "generator" else -1.0


def window_shocks(rate5, sign, hedge, codes, n_windows, ref_days=30):
    """Sum of 5-min margin deviations from the trailing run-rate within each window."""
    n_days = len(rate5) // STEPS_PER_DAY
    daily = rate5.reshape(n_days, STEPS_PER_DAY).mean(axis=1)
    ref = pd.Series(daily).rolling(ref_days, min_periods=10).mean().shift(1)
    ref = ref.fillna(pd.Series(daily)).to_numpy()  # warm-up: zero shock
    shock5 = sign * (rate5 - np.repeat(ref, STEPS_PER_DAY)) * (1 - hedge) * DT_H
    keep = codes < n_windows
    return np.bincount(codes[keep], weights=shock5[keep], minlength=n_windows)


def facility_window_shocks(fac: pd.DataFrame, node_col: str, kind_col: str, hedge: pd.Series,
                           lmp: pd.DataFrame, temp: pd.DataFrame, tw: pd.DataFrame,
                           gas: np.ndarray, codes: np.ndarray, n_windows: int) -> np.ndarray:
    """Matrix (n_windows x n_facilities) of realized $ margin shocks."""
    out = np.zeros((n_windows, len(fac)))
    for j, (_, f) in enumerate(fac.iterrows()):
        node = f[node_col]
        rate = facility_rate(f[kind_col], f["mw"], f.get("heat_rate", np.nan),
                             lmp[node].to_numpy(float), temp[node].to_numpy(float),
                             tw[node].to_numpy(float), gas)
        out[:, j] = window_shocks(rate, sign_of(f[kind_col]), hedge[f["firm"]], codes, n_windows)
    return out


def firm_matrix(fac: pd.DataFrame, firms: list) -> np.ndarray:
    A = np.zeros((len(fac), len(firms)))
    pos = {f: i for i, f in enumerate(firms)}
    for j, firm in enumerate(fac["firm"]):
        A[j, pos[firm]] = 1.0
    return A


def to_bps(firm_dollars: np.ndarray, mcap: np.ndarray) -> np.ndarray:
    return firm_dollars / mcap[None, :] * 1e4
