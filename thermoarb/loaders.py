"""Adapters for real data. Each loader returns the shape the Dataset expects.

Expected CSV schemas (long format, one row per observation):

  lmp.csv          timestamp, node, lmp            5-minute settlement/RT LMPs
  nodes.csv        node, iso, lat, lon
  weather.csv      timestamp, node, temp_c, rh     hourly, station matched to each node
  gas.csv          date, price                     daily gas hub price ($/MMBtu)
  facilities.csv   facility, firm, lat, lon, kind, mw, heat_rate
  firms.csv        firm, type, group, mcap, hedge_est, adv_usd, spread_bps
  returns.csv      date, firm, ret                 daily close-to-close simple returns
  factors.csv      date, mkt, energy               e.g. SPY and XLE daily returns
  fundamentals.csv quarter, firm, surprise         optional, $ operating-income surprise

Timestamps must be in one local clock (e.g. US/Central for ERCOT). ISOs publish
interval-ending stamps; shift to interval-beginning before loading.
Possible sources: ERCOT and PJM public market data (the open-source
`gridstatus` Python package wraps both), NOAA ISD / ASOS station data for
temperature and dew point (convert dew point to RH), EIA for Henry Hub gas.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import STEPS_PER_DAY, Dataset


def rh_from_dewpoint(t_c, td_c):
    """Relative humidity (%) from temperature and dew point (Magnus formula)."""
    a, b = 17.625, 243.04
    return 100 * np.exp(a * td_c / (b + td_c)) / np.exp(a * t_c / (b + t_c))


def _wide(df, time_col, value_col, freq):
    w = df.pivot_table(index=time_col, columns="node", values=value_col, aggfunc="mean")
    w.index = pd.to_datetime(w.index)
    start = w.index.min().normalize()
    end = w.index.max().normalize() + pd.Timedelta(days=1)
    full = pd.date_range(start, end, freq=freq, inclusive="left")
    return w.reindex(full).interpolate(limit=12, limit_direction="both").ffill().bfill()


def load_directory(path: str | Path) -> Dataset:
    p = Path(path)
    nodes = pd.read_csv(p / "nodes.csv")
    lmp = _wide(pd.read_csv(p / "lmp.csv"), "timestamp", "lmp", "5min")
    weather = pd.read_csv(p / "weather.csv")
    temp = _wide(weather, "timestamp", "temp_c", "h")
    rh = _wide(weather, "timestamp", "rh", "h")
    # align everything to whole days covered by all sources
    start = max(lmp.index[0], temp.index[0])
    end = min(lmp.index[-1] + pd.Timedelta(minutes=5), temp.index[-1] + pd.Timedelta(hours=1)).floor("D")
    lmp = lmp[(lmp.index >= start) & (lmp.index < end)]
    temp = temp[(temp.index >= start) & (temp.index < end)]
    rh = rh[(rh.index >= start) & (rh.index < end)]
    n_days = len(lmp) // STEPS_PER_DAY
    lmp = lmp.iloc[: n_days * STEPS_PER_DAY]
    temp, rh = temp.iloc[: n_days * 24], rh.iloc[: n_days * 24]
    days = pd.date_range(lmp.index[0], periods=n_days, freq="D")
    gas = pd.read_csv(p / "gas.csv", parse_dates=["date"]).set_index("date")["price"]
    gas = gas.reindex(days).ffill().bfill()
    rets = pd.read_csv(p / "returns.csv", parse_dates=["date"]).pivot(index="date", columns="firm", values="ret")
    bdays = pd.bdate_range(days[0], days[-1])
    rets = rets.reindex(bdays).fillna(0.0)
    factors = pd.read_csv(p / "factors.csv", parse_dates=["date"]).set_index("date").reindex(bdays).fillna(0.0)
    fundamentals = None
    if (p / "fundamentals.csv").exists():
        f = pd.read_csv(p / "fundamentals.csv")
        fundamentals = f.pivot(index="quarter", columns="firm", values="surprise")
    return Dataset(lmp=lmp[nodes["node"]].astype("float32"), nodes=nodes,
                   temp_c=temp[nodes["node"]], rh=rh[nodes["node"]], gas=gas,
                   facilities=pd.read_csv(p / "facilities.csv"), firms=pd.read_csv(p / "firms.csv"),
                   returns=rets, factors=factors, fundamentals=fundamentals).validate()


def export_directory(ds: Dataset, path: str | Path):
    """Write a Dataset in the loader's schema (used to test the loader round-trip)."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    ds.nodes.to_csv(p / "nodes.csv", index=False)
    lmp = ds.lmp.rename_axis("timestamp").reset_index().melt("timestamp", var_name="node", value_name="lmp")
    lmp.to_csv(p / "lmp.csv", index=False)
    t = ds.temp_c.rename_axis("timestamp").reset_index().melt("timestamp", var_name="node", value_name="temp_c")
    h = ds.rh.rename_axis("timestamp").reset_index().melt("timestamp", var_name="node", value_name="rh")
    t.merge(h, on=["timestamp", "node"]).to_csv(p / "weather.csv", index=False)
    ds.gas.rename_axis("date").rename("price").reset_index().to_csv(p / "gas.csv", index=False)
    ds.facilities.to_csv(p / "facilities.csv", index=False)
    ds.firms.to_csv(p / "firms.csv", index=False)
    ds.returns.rename_axis("date").reset_index().melt("date", var_name="firm", value_name="ret").to_csv(
        p / "returns.csv", index=False)
    ds.factors.rename_axis("date").reset_index().to_csv(p / "factors.csv", index=False)
    if ds.fundamentals is not None:
        f = ds.fundamentals.copy()
        f.index = f.index.astype(str)
        f.rename_axis("quarter").reset_index().melt("quarter", var_name="firm", value_name="surprise").to_csv(
            p / "fundamentals.csv", index=False)
