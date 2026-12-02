from __future__ import annotations

import numpy as np
import pandas as pd


def detect_spikes(lmp: pd.DataFrame, jump_threshold: float = 100.0) -> dict:
    """Flag the start of congestion spikes as 5-minute LMP jumps above a threshold.

    Using jumps (not levels) catches new spikes that land on top of a
    decaying earlier one, which matters because spikes cluster. Event time
    is the mid-point of the 5-minute interval, in hours since the first stamp.
    Returns {node: np.ndarray of event times}.
    """
    t0 = lmp.index[0]
    hours = ((lmp.index - t0) / pd.Timedelta(hours=1)).to_numpy()
    step_h = hours[1] - hours[0]
    out = {}
    vals = lmp.to_numpy(dtype=float)
    jumps = np.diff(vals, axis=0, prepend=vals[:1])
    for j, node in enumerate(lmp.columns):
        idx = np.flatnonzero(jumps[:, j] > jump_threshold)
        out[node] = hours[idx] + step_h / 2
    return out


def spike_area(lmp: pd.Series, event_hours: np.ndarray, t_start, window_steps: int = 24,
               baseline_steps: int = 288) -> float:
    """Average $/MWh x hours above a trailing-median baseline in the 2h after a spike."""
    if len(event_hours) == 0:
        return 0.0
    vals = lmp.to_numpy(float)
    base = lmp.rolling(baseline_steps, min_periods=12).median().bfill().to_numpy()
    step_h = ((lmp.index[1] - lmp.index[0]) / pd.Timedelta(hours=1))
    k = np.floor(event_hours / step_h).astype(int)
    areas = []
    for i in k:
        seg = vals[i:i + window_steps] - base[i]
        areas.append(np.clip(seg, 0, None).sum() * step_h)
    return float(np.mean(areas))


def recall(true_times: np.ndarray, detected: np.ndarray, tol_h: float = 5 / 60) -> float:
    if len(true_times) == 0:
        return np.nan
    detected = np.sort(detected)
    pos = np.searchsorted(detected, true_times)
    left = np.abs(true_times - detected[np.clip(pos - 1, 0, len(detected) - 1)])
    right = np.abs(detected[np.clip(pos, 0, len(detected) - 1)] - true_times)
    return float(np.mean(np.minimum(left, right) <= tol_h))
