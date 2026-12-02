from __future__ import annotations

import numpy as np
import pandas as pd


def wet_bulb_stull(t_c, rh_pct):
    """Wet-bulb temperature (degC) from air temperature and relative humidity.

    Stull (2011), J. Appl. Meteor. Climatol. 50, 2267-2269. Valid for
    RH 5-99 % and T -20..50 degC at sea-level pressure; error within ~1 degC.
    """
    t = np.asarray(t_c, dtype=float)
    rh = np.clip(np.asarray(rh_pct, dtype=float), 5.0, 99.0)
    return (t * np.arctan(0.151977 * np.sqrt(rh + 8.313659))
            + np.arctan(t + rh) - np.arctan(rh - 1.676331)
            + 0.00391838 * rh ** 1.5 * np.arctan(0.023101 * rh)
            - 4.686035)


def _harmonic_design(idx: pd.DatetimeIndex) -> np.ndarray:
    doy = 2 * np.pi * idx.dayofyear.to_numpy() / 365.25
    hr = 2 * np.pi * idx.hour.to_numpy() / 24.0
    cols = [np.ones(len(idx))]
    for k in (1, 2):
        cols += [np.cos(k * doy), np.sin(k * doy), np.cos(k * hr), np.sin(k * hr)]
    # seasonal modulation of the daily cycle
    for a in (np.cos(doy), np.sin(doy)):
        for b in (np.cos(hr), np.sin(hr)):
            cols.append(a * b)
    return np.column_stack(cols)


def climatology_anomaly(df: pd.DataFrame, fit_mask=None):
    """Fit a harmonic (season x hour-of-day) climatology per column.

    The fit uses only rows where ``fit_mask`` is True (the training period) so
    no future information enters the anomalies. Returns (anomaly, climatology).
    """
    X = _harmonic_design(df.index)
    Y = df.to_numpy(dtype=float)
    m = np.ones(len(df), bool) if fit_mask is None else np.asarray(fit_mask, bool)
    beta, *_ = np.linalg.lstsq(X[m], Y[m], rcond=None)
    clim = X @ beta
    return (pd.DataFrame(Y - clim, index=df.index, columns=df.columns),
            pd.DataFrame(clim, index=df.index, columns=df.columns))


def pue(kind: str, tw_c, t_c):
    """Power usage effectiveness / load multiplier by facility type.

    Evaporative cooling degrades with wet-bulb; dry (air-cooled) with dry-bulb.
    Industrial loads are mostly process power with a small cooling share.
    """
    tw = np.asarray(tw_c, float)
    t = np.asarray(t_c, float)
    if kind == "dc_evap":
        return 1.10 + 0.030 * np.clip(tw - 16.0, 0, None)
    if kind == "dc_dry":
        return 1.15 + 0.020 * np.clip(t - 22.0, 0, None)
    if kind == "industrial":
        return 1.0 + 0.004 * np.clip(t - 25.0, 0, None)
    raise ValueError(kind)
