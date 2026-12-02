"""Fetch real-world data and build a Dataset.

Sources (all free):
  weather   Open-Meteo historical archive + recent forecast-model data (no key)
            https://open-meteo.com  - hourly 2 m temperature and relative humidity
  gas       Henry Hub spot, FRED series DHHNGSP (no key)
  equities  Yahoo Finance via the `yfinance` package; factors: SPY (market), XLE (energy)
  prices    ERCOT settlement point prices and PJM LMPs via the `gridstatus` package.
            PJM needs a free Data Miner 2 API key (https://apiportal.pjm.com), passed as
            pjm_api_key or the PJM_API_KEY environment variable.

All timestamps are converted to US Eastern (the stock-market clock) and made naive.
ERCOT real-time prices are 15-minute and PJM hourly fallbacks are hourly; both are
forward-filled onto the 5-minute grid the pipeline expects.

The starter universe in thermoarb/data/real/ uses city-level facility locations and
rough hedge ratios. Check them against company filings before trusting any result.
"""
from __future__ import annotations

import io
import json
import os
import urllib.parse
import urllib.request
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .loaders import load_directory

UNIVERSE_DIR = Path(__file__).parent / "data" / "real"
CLOCK = "America/New_York"
FACTOR_TICKERS = {"mkt": "SPY", "energy": "XLE"}


class LiveDataError(RuntimeError):
    pass


def _http_get(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "thermoarb/0.1 (research)"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


# ------------------------------------------------------------------ weather
def parse_open_meteo(payload: dict, node: str) -> pd.DataFrame:
    h = payload["hourly"]
    df = pd.DataFrame({"timestamp": pd.to_datetime(h["time"]), "temp_c": h["temperature_2m"],
                       "rh": h["relative_humidity_2m"]})
    df["node"] = node
    return df


def fetch_weather(nodes: pd.DataFrame, start: str, end: str, http_get=_http_get) -> pd.DataFrame:
    """Hourly temperature and RH at each node, in US Eastern local time."""
    archive_end = min(pd.Timestamp(end), pd.Timestamp(date.today() - timedelta(days=6)))
    frames = []
    for _, n in nodes.iterrows():
        base = dict(latitude=n["lat"], longitude=n["lon"], hourly="temperature_2m,relative_humidity_2m",
                    timezone=CLOCK)
        parts = []
        if pd.Timestamp(start) <= archive_end:
            q = dict(base, start_date=start, end_date=archive_end.strftime("%Y-%m-%d"))
            parts.append(parse_open_meteo(json.loads(http_get(
                "https://archive-api.open-meteo.com/v1/archive?" + urllib.parse.urlencode(q))), n["node"]))
        if pd.Timestamp(end) > archive_end:
            past = min(92, (date.today() - max(pd.Timestamp(start), archive_end).date()).days + 1)
            q = dict(base, past_days=past, forecast_days=1)
            parts.append(parse_open_meteo(json.loads(http_get(
                "https://api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode(q))), n["node"]))
        df = pd.concat(parts).drop_duplicates("timestamp", keep="first")
        frames.append(df[(df["timestamp"] >= start) & (df["timestamp"] < pd.Timestamp(end) + pd.Timedelta(days=1))])
    out = pd.concat(frames, ignore_index=True)
    if out[["temp_c", "rh"]].isna().all().any():
        raise LiveDataError("Open-Meteo returned no temperature or humidity values")
    return out


# ------------------------------------------------------------------ gas
def parse_fred_csv(raw: bytes) -> pd.Series:
    df = pd.read_csv(io.BytesIO(raw), na_values=".")
    date_col = [c for c in df.columns if c.lower() in ("date", "observation_date")][0]
    val_col = [c for c in df.columns if c != date_col][0]
    s = pd.to_numeric(df[val_col], errors="coerce")
    s.index = pd.to_datetime(df[date_col])
    return s.dropna()


def fetch_gas(start: str, end: str, http_get=_http_get) -> pd.DataFrame:
    s = parse_fred_csv(http_get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id=DHHNGSP&cosd={start}&coed={end}"))
    s = s[(s.index >= pd.Timestamp(start) - pd.Timedelta(days=10)) & (s.index <= end)]
    if s.empty:
        raise LiveDataError("FRED returned no Henry Hub prices for the range")
    return s.rename("price").rename_axis("date").reset_index()


# ------------------------------------------------------------------ equities
def fetch_equities(tickers: list, start: str, end: str, yf=None):
    """Daily simple returns for tickers + factor ETFs; market cap and $ ADV per ticker."""
    if yf is None:
        try:
            import yfinance as yf
        except ImportError as e:
            raise LiveDataError("pip install yfinance") from e
    allt = list(dict.fromkeys(list(tickers) + list(FACTOR_TICKERS.values())))
    raw = yf.download(allt, start=pd.Timestamp(start) - pd.Timedelta(days=10),
                      end=pd.Timestamp(end) + pd.Timedelta(days=1), auto_adjust=True, progress=False,
                      group_by="column", threads=True)
    if raw is None or len(raw) == 0:
        raise LiveDataError("Yahoo Finance returned no prices")
    close, volume = raw["Close"], raw["Volume"]
    if isinstance(close, pd.Series):
        close, volume = close.to_frame(allt[0]), volume.to_frame(allt[0])
    missing = [t for t in allt if t not in close.columns or close[t].dropna().empty]
    if missing:
        raise LiveDataError(f"no Yahoo prices for {missing}")
    close.index = pd.to_datetime(close.index).tz_localize(None)
    rets = close.pct_change().iloc[1:]
    rets = rets[rets.index >= start]
    stock = rets[list(tickers)].rename_axis("date").reset_index().melt("date", var_name="firm", value_name="ret")
    factors = pd.DataFrame({k: rets[v] for k, v in FACTOR_TICKERS.items()}).rename_axis("date").reset_index()
    dollar_vol = (close * volume).tail(60).mean()
    meta = {}
    for t in tickers:
        mcap = np.nan
        try:
            mcap = float(yf.Ticker(t).fast_info["market_cap"])
        except Exception:
            pass
        meta[t] = dict(mcap=mcap, adv_usd=float(dollar_vol.get(t, np.nan)))
    return stock.dropna(), factors.dropna(), meta


# ------------------------------------------------------------------ power prices
def normalize_price_frame(df: pd.DataFrame, source_tz: str | None = None) -> pd.DataFrame:
    """gridstatus frame -> [timestamp (US Eastern, naive), node, lmp]."""
    tcol = next(c for c in ("Interval Start", "Time", "interval_start_utc", "Interval Start UTC") if c in df.columns)
    vcol = next(c for c in ("LMP", "SPP", "lmp", "spp") if c in df.columns)
    lcol = next(c for c in ("Location", "location", "Location Name") if c in df.columns)
    ts = pd.to_datetime(df[tcol])
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize(source_tz or "UTC", ambiguous="NaT", nonexistent="shift_forward")
    ts = ts.dt.tz_convert(CLOCK).dt.tz_localize(None)
    return pd.DataFrame({"timestamp": ts, "node": df[lcol].astype(str), "lmp": pd.to_numeric(df[vcol], errors="coerce")}).dropna()


def _ercot(locations, start, end, gs):
    iso = gs.Ercot()
    frames, errors = [], []
    for loc_type in ("Trading Hub", "Load Zone"):
        try:
            frames.append(iso.get_spp(date=start, end=end, market=gs.Markets.REAL_TIME_15_MIN, location_type=loc_type))
        except Exception as e:
            errors.append(f"{loc_type}: {e}")
    if not frames:
        raise LiveDataError("ERCOT download failed: " + " | ".join(errors))
    return normalize_price_frame(pd.concat(frames), "US/Central")


def _pjm(locations, start, end, gs, api_key):
    key = api_key or os.environ.get("PJM_API_KEY")
    if not key:
        raise LiveDataError("PJM needs a free Data Miner 2 API key (apiportal.pjm.com); set PJM_API_KEY")
    iso = gs.PJM(api_key=key)
    errors = []
    for market in ("REAL_TIME_5_MIN", "REAL_TIME_HOURLY"):
        try:
            return normalize_price_frame(iso.get_lmp(date=start, end=end, market=market, locations=list(locations)),
                                         "US/Eastern")
        except Exception as e:
            errors.append(f"{market}: {e}")
    raise LiveDataError("PJM download failed: " + " | ".join(errors))


def fetch_prices(nodes: pd.DataFrame, start: str, end: str, pjm_api_key=None, gs=None) -> pd.DataFrame:
    if gs is None:
        try:
            import gridstatus as gs
        except ImportError as e:
            raise LiveDataError("pip install gridstatus") from e
    end_excl = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    frames = []
    for iso, grp in nodes.groupby("iso"):
        fn = _ercot if iso == "ERCOT" else _pjm if iso == "PJM" else None
        if fn is None:
            raise LiveDataError(f"unsupported ISO {iso}")
        df = fn(grp["node"], start, end_excl, gs) if iso == "ERCOT" else fn(grp["node"], start, end_excl, gs, pjm_api_key)
        found = set(df["node"])
        missing = sorted(set(grp["node"]) - found)
        if missing:
            raise LiveDataError(f"{iso}: no prices for {missing}. Available names include: {sorted(found)[:25]}")
        frames.append(df[df["node"].isin(set(grp["node"]))])
    out = pd.concat(frames, ignore_index=True)
    # regular 5-minute grid per node: average duplicates (DST), forward-fill 15-min/hourly prices
    wide = out.pivot_table(index="timestamp", columns="node", values="lmp", aggfunc="mean")
    grid = pd.date_range(pd.Timestamp(start), pd.Timestamp(end_excl), freq="5min", inclusive="left")
    wide = wide.reindex(wide.index.union(grid)).sort_index().ffill().bfill().reindex(grid)
    return wide.rename_axis("timestamp").reset_index().melt("timestamp", var_name="node", value_name="lmp")


# ------------------------------------------------------------------ assemble
def build_live_dataset(start: str, end: str, universe_dir=UNIVERSE_DIR, cache_dir="live_cache",
                       pjm_api_key=None, http_get=_http_get, yf=None, gs=None, log=print):
    """Download everything, write the loader's CSV schema to cache_dir, return the Dataset."""
    u = Path(universe_dir)
    nodes = pd.read_csv(u / "nodes.csv")
    facilities = pd.read_csv(u / "facilities.csv")
    firms = pd.read_csv(u / "firms.csv")
    out = Path(cache_dir)
    out.mkdir(parents=True, exist_ok=True)

    log("prices (gridstatus) ...")
    fetch_prices(nodes, start, end, pjm_api_key, gs).to_csv(out / "lmp.csv", index=False)
    log("weather (Open-Meteo) ...")
    fetch_weather(nodes, start, end, http_get).to_csv(out / "weather.csv", index=False)
    log("gas (FRED) ...")
    fetch_gas(start, end, http_get).to_csv(out / "gas.csv", index=False)
    log("equities (Yahoo) ...")
    stock, factors, meta = fetch_equities(list(firms["firm"]), start, end, yf)
    stock.to_csv(out / "returns.csv", index=False)
    factors.to_csv(out / "factors.csv", index=False)
    for col in ("mcap", "adv_usd"):
        live_vals = firms["firm"].map(lambda f: meta.get(f, {}).get(col, np.nan))
        firms[col] = live_vals.fillna(firms[col]) if col in firms else live_vals
    if firms["mcap"].isna().any():
        raise LiveDataError(f"no market cap for {list(firms.loc[firms['mcap'].isna(), 'firm'])}; fill firms.csv")
    firms["adv_usd"] = firms["adv_usd"].fillna(firms["mcap"] * 0.005)
    nodes.to_csv(out / "nodes.csv", index=False)
    facilities.to_csv(out / "facilities.csv", index=False)
    firms.to_csv(out / "firms.csv", index=False)
    log(f"cached to {out.resolve()}")
    return load_directory(out)
