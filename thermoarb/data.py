from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

STEPS_PER_DAY = 288  # 5-minute intervals


@dataclass
class Dataset:
    """Everything the pipeline needs. Synthetic and real data share this shape.

    lmp         5-minute LMP, index = regular 5-min DatetimeIndex starting at midnight,
                columns = node ids
    nodes       [node, iso, lat, lon]
    temp_c, rh  hourly weather at each node (index hourly, columns = node ids)
    gas         daily gas price $/MMBtu (index = calendar days)
    facilities  [facility, firm, lat, lon, kind, mw, heat_rate]
                kind in {dc_evap, dc_dry, industrial, generator}
    firms       [firm, type, group, mcap, hedge_est, adv_usd, spread_bps]
                group in {treated, placebo}
    returns     business-day x firm simple returns (close-to-close)
    factors     business-day x [mkt, energy] tradable factor returns
    fundamentals quarter x firm operating-income surprise in $ (optional)
    truth       ground truth (synthetic only)
    """

    lmp: pd.DataFrame
    nodes: pd.DataFrame
    temp_c: pd.DataFrame
    rh: pd.DataFrame
    gas: pd.Series
    facilities: pd.DataFrame
    firms: pd.DataFrame
    returns: pd.DataFrame
    factors: pd.DataFrame
    fundamentals: pd.DataFrame | None = None
    truth: dict = field(default_factory=dict)

    def validate(self):
        idx = self.lmp.index
        if not isinstance(idx, pd.DatetimeIndex):
            raise TypeError("lmp index must be a DatetimeIndex")
        if (idx[1] - idx[0]) != pd.Timedelta(minutes=5) or not (np.diff(idx.asi8) == np.diff(idx.asi8)[0]).all():
            raise ValueError("lmp must be on a regular 5-minute grid")
        if idx[0] != idx[0].normalize() or len(idx) % STEPS_PER_DAY:
            raise ValueError("lmp must start at midnight and cover whole days")
        missing = set(self.nodes["node"]) - set(self.lmp.columns)
        if missing:
            raise ValueError(f"nodes without LMP: {sorted(missing)[:5]}")
        if len(self.temp_c) * 12 != len(idx):
            raise ValueError("hourly weather must cover the same days as the LMP")
        bad = set(self.facilities["kind"]) - {"dc_evap", "dc_dry", "industrial", "generator"}
        if bad:
            raise ValueError(f"unknown facility kinds {bad}")
        if self.lmp.isna().any().any():
            raise ValueError("lmp contains NaN; fill or drop nodes first")
        return self

    @property
    def n_days(self) -> int:
        return len(self.lmp) // STEPS_PER_DAY


def trading_window_codes(idx5: pd.DatetimeIndex, bdays: pd.DatetimeIndex, close_hour: int = 16):
    """Map each 5-min stamp to the business-day close (16:00) that ends its window.

    Window t runs from the previous business day's close to day t's close, so
    a signal for day t uses only data available at t's close. Stamps after the
    final close get code len(bdays) and are dropped by callers.
    """
    shift = pd.Timedelta(hours=24 - close_hour)
    lbl = (idx5 + shift).normalize()
    return np.searchsorted(bdays.values, lbl.values, side="left")
