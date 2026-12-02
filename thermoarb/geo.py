from __future__ import annotations

import numpy as np
import pandas as pd

EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km; broadcasts over numpy arrays."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def map_to_nearest_node(points: pd.DataFrame, nodes: pd.DataFrame,
                        lat_col="lat", lon_col="lon") -> pd.DataFrame:
    """Return node id and distance (km) of the nearest pricing node for each point."""
    d = haversine_km(points[lat_col].to_numpy()[:, None], points[lon_col].to_numpy()[:, None],
                     nodes["lat"].to_numpy()[None, :], nodes["lon"].to_numpy()[None, :])
    j = d.argmin(axis=1)
    return pd.DataFrame({"node": nodes["node"].to_numpy()[j],
                         "dist_km": d[np.arange(len(j)), j]}, index=points.index)
