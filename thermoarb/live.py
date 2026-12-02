"""Fetch real-world data and build a Dataset.

Sources (all free):
  weather   Open-Meteo historical archive + recent forecast-model data (no key)
            https://open-meteo.com  - hourly 2 m temperature and relative humidity
  gas       Henry Hub spot, FRED series DHHNGSP (no key)
  equities  Yahoo Finance via the `yfinance` package; factors: SPY (market), XLE (energy)
  prices    two options:
            "gridstatus_api" (recommended): GridStatus.io hosted API, one free key for both ISOs
                (create at gridstatus.io -> Settings -> API; free plan ~500k rows/month).
                ERCOT: ercot_spp_real_time_15_min. PJM: pjm_lmp_real_time_hourly, falling back to
                pjm_lmp_real_time_5_min resampled to 1 hour (keeps row usage low).
            "gridstatus_lib": the open-source `gridstatus` package straight from the ISOs.
                PJM then needs a Data Miner 2 key (apiportal.pjm.com, approval can take days).

  NEM       Australia: AEMO 5-minute regional prices (no key), monthly "aggregated price and
            demand" files, falling back to the NEMweb MMSDM DISPATCHPRICE archive.

Each universe folder (thermoarb/data/real, thermoarb/data/real_nem) has a market.json that sets
the clock (stock-exchange time zone), the market and energy factor tickers, and the gas source.
All timestamps are converted to that clock and made naive.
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
NEM_UNIVERSE_DIR = Path(__file__).parent / "data" / "real_nem"
CLOCK = "America/New_York"
FACTOR_TICKERS = {"mkt": "SPY", "energy": "XLE"}
BROWSER_UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 (KHTML, like Gecko) "
              "Chrome/130.0 Safari/537.36")


def load_market(universe_dir) -> dict:
    """market.json in the universe folder; defaults reproduce the US setup."""
    cfg = {"name": "custom", "clock": CLOCK, "factors": dict(FACTOR_TICKERS), "gas": {"source": "fred_henry_hub"}}
    f = Path(universe_dir) / "market.json"
    if f.exists():
        cfg.update(json.loads(f.read_text()))
    return cfg


class LiveDataError(RuntimeError):
    pass


def _http_get(url: str, timeout: int = 60, headers: dict | None = None) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "thermoarb/0.1 (research)", **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


# ------------------------------------------------------------------ weather
def parse_open_meteo(payload: dict, node: str) -> pd.DataFrame:
    h = payload["hourly"]
    df = pd.DataFrame({"timestamp": pd.to_datetime(h["time"]), "temp_c": h["temperature_2m"],
                       "rh": h["relative_humidity_2m"]})
    df["node"] = node
    return df


def fetch_weather(nodes: pd.DataFrame, start: str, end: str, http_get=_http_get, clock: str = CLOCK) -> pd.DataFrame:
    """Hourly temperature and RH at each node, in the market's local clock."""
    archive_end = min(pd.Timestamp(end), pd.Timestamp(date.today() - timedelta(days=6)))
    frames = []
    for _, n in nodes.iterrows():
        base = dict(latitude=n["lat"], longitude=n["lon"], hourly="temperature_2m,relative_humidity_2m",
                    timezone=clock)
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
def fetch_equities(tickers: list, start: str, end: str, yf=None, factor_tickers: dict | None = None):
    """Daily simple returns for tickers + factor ETFs; market cap and $ ADV per ticker."""
    if yf is None:
        try:
            import yfinance as yf
        except ImportError as e:
            raise LiveDataError("pip install yfinance") from e
    factor_tickers = factor_tickers or FACTOR_TICKERS
    allt = list(dict.fromkeys(list(tickers) + list(factor_tickers.values())))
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
    factors = pd.DataFrame({k: rets[v] for k, v in factor_tickers.items()}).rename_axis("date").reset_index()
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
def normalize_price_frame(df: pd.DataFrame, source_tz: str | None = None, clock: str = CLOCK) -> pd.DataFrame:
    """gridstatus frame -> [timestamp (US Eastern, naive), node, lmp]."""
    tcol = next(c for c in ("Interval Start", "Time", "interval_start_utc", "Interval Start UTC") if c in df.columns)
    vcol = next(c for c in ("LMP", "SPP", "lmp", "spp") if c in df.columns)
    lcol = next(c for c in ("Location", "location", "Location Name") if c in df.columns)
    ts = pd.to_datetime(df[tcol])
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize(source_tz or "UTC", ambiguous="NaT", nonexistent="shift_forward")
    ts = ts.dt.tz_convert(clock).dt.tz_localize(None)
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
    # regular 5-minute grid per node: average duplicates (DST), forward-fill 15-min/hourly prices
    return to_regular_grid(pd.concat(frames, ignore_index=True), start, end_excl)


# ------------------------------------------------------------------ AEMO (Australia's NEM)
AEMO_PD_URL = "https://aemo.com.au/aemo/data/nem/priceanddemand/PRICE_AND_DEMAND_{ym}_{region}.csv"
NEMWEB_DISPATCHPRICE_URL = ("https://nemweb.com.au/Data_Archive/Wholesale_Electricity/MMSDM/{y}/MMSDM_{y}_{m:02d}/"
                            "MMSDM_Historical_Data_SQLLoader/DATA/PUBLIC_DVD_DISPATCHPRICE_{y}{m:02d}010000.zip")
NEM_TZ = "Australia/Brisbane"   # NEM market time: AEST, no daylight saving


def parse_aemo_price_and_demand(raw: bytes) -> pd.DataFrame:
    """AEMO aggregated price & demand CSV -> [Interval Start (AEST), Location, LMP]. Stamps are period-ending."""
    df = pd.read_csv(io.BytesIO(raw))
    df.columns = [c.strip().upper() for c in df.columns]
    end = pd.to_datetime(df["SETTLEMENTDATE"], format="mixed")
    step = end.sort_values().diff().median()
    step = step if pd.notna(step) and step <= pd.Timedelta(minutes=30) else pd.Timedelta(minutes=5)
    return pd.DataFrame({"Interval Start": end - step, "Location": df["REGION"].astype(str).str.strip(),
                         "LMP": pd.to_numeric(df["RRP"], errors="coerce")})


def parse_mmsdm_dispatchprice(raw: bytes) -> pd.DataFrame:
    """NEMweb MMSDM DISPATCHPRICE (zip of an I/D-row CSV) -> same frame; keeps non-intervention runs."""
    import zipfile
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        text = zf.read(zf.namelist()[0]).decode("utf-8", "replace")
    import csv
    header, rows = None, []
    for parts in csv.reader(io.StringIO(text)):
        if not parts:
            continue
        if parts[0] == "I" and header is None:
            header = [p.upper() for p in parts]
        elif parts[0] == "D":
            rows.append(parts)
    if header is None:
        raise LiveDataError("NEMweb file had no header row")
    width = len(header)
    df = pd.DataFrame([r[:width] + [""] * (width - len(r)) for r in rows], columns=header)
    if "INTERVENTION" in df:
        df = df[pd.to_numeric(df["INTERVENTION"], errors="coerce").fillna(0) == 0]
    end = pd.to_datetime(df["SETTLEMENTDATE"], format="mixed")
    return pd.DataFrame({"Interval Start": end - pd.Timedelta(minutes=5), "Location": df["REGIONID"],
                         "LMP": pd.to_numeric(df["RRP"], errors="coerce")})


def fetch_prices_aemo(nodes: pd.DataFrame, start: str, end_excl: str, clock: str, http_get=_http_get,
                      log=lambda *a: None) -> pd.DataFrame:
    """Monthly AEMO files per region, converted from AEST to the run clock."""
    months = pd.period_range(pd.Timestamp(start), pd.Timestamp(end_excl) - pd.Timedelta(minutes=5), freq="M")
    regions = list(nodes["node"])
    frames = []
    for m in months:
        got, errors = set(), []
        for region in regions:
            url = AEMO_PD_URL.format(ym=m.strftime("%Y%m"), region=region)
            try:
                frames.append(parse_aemo_price_and_demand(http_get(url, headers={"User-Agent": BROWSER_UA})))
                got.add(region)
            except Exception as e:
                errors.append(f"{region}: {e}")
        if len(got) < len(regions):                    # fall back to the NEMweb monthly archive
            try:
                df = parse_mmsdm_dispatchprice(http_get(NEMWEB_DISPATCHPRICE_URL.format(y=m.year, m=m.month),
                                                        headers={"User-Agent": BROWSER_UA}))
                frames.append(df[df["Location"].isin(set(regions) - got)])
            except Exception as e:
                raise LiveDataError(f"AEMO {m}: price files failed ({' | '.join(errors)}) and NEMweb fallback "
                                    f"failed ({e})") from e
        log(f"  AEMO {m} done")
    out = normalize_price_frame(pd.concat(frames, ignore_index=True), NEM_TZ, clock)
    missing = sorted(set(regions) - set(out["node"]))
    if missing:
        raise LiveDataError(f"AEMO returned no prices for {missing}; NEM regions are NSW1, QLD1, VIC1, SA1, TAS1")
    return out


# ------------------------------------------------------------------ GridStatus.io hosted API
GS_API = "https://api.gridstatus.io/v1"
GS_DATASETS = {
    "ERCOT": [("ercot_spp_real_time_15_min", "spp", None)],
    "PJM": [("pjm_lmp_real_time_hourly", "lmp", None), ("pjm_lmp_real_time_5_min", "lmp", "1 hour")],
}


def _gs_get(url, api_key, http_get):
    """GET with the key in a header; turn HTTP errors into messages that include GridStatus's reason."""
    import urllib.error
    try:
        return json.loads(http_get(url, headers={"x-api-key": api_key, "Accept": "application/json"}))
    except urllib.error.HTTPError as e:
        try:
            body = e.read().decode("utf-8", "replace")
            detail = json.loads(body).get("detail", body)
        except Exception:
            detail = ""
        if isinstance(detail, list):  # FastAPI validation errors: [{"loc": [...], "msg": "..."}]
            detail = "; ".join(f"{'.'.join(map(str, d.get('loc', [])))}: {d.get('msg')}" for d in detail)
        raise LiveDataError(f"HTTP {e.code} {e.reason}: {str(detail)[:400]}") from e


def _gs_query(dataset, params, api_key, http_get, max_pages=200):
    """Page through /v1/datasets/{id}/query with cursor pagination; returns list of row dicts."""
    rows, cursor = [], ""
    for _ in range(max_pages):
        body = _gs_get(f"{GS_API}/datasets/{dataset}/query?" + urllib.parse.urlencode(dict(params, cursor=cursor)),
                       api_key, http_get)
        data = body.get("data", [])
        if data and isinstance(data[0], list):        # array_of_arrays variant
            cols = body.get("meta", {}).get("columns") or body.get("columns")
            data = [dict(zip(cols, r)) for r in data]
        rows.extend(data)
        meta = body.get("meta", {})
        cursor = meta.get("cursor")
        if not meta.get("hasNextPage") or not cursor:
            return rows
    raise LiveDataError(f"GridStatus: more than {max_pages} pages for {dataset}; shorten the date range")


def _chunks(start, end_excl, days=90):
    """Split [start, end_excl) into windows; resampled queries are capped (1 hour: 365 days)."""
    t, end = pd.Timestamp(start), pd.Timestamp(end_excl)
    while t < end:
        u = min(t + pd.Timedelta(days=days), end)
        yield t.strftime("%Y-%m-%d"), u.strftime("%Y-%m-%d")
        t = u


def fetch_prices_gridstatus_api(nodes: pd.DataFrame, start: str, end_excl: str, api_key: str | None,
                                http_get=_http_get, log=lambda *a: None) -> pd.DataFrame:
    key = api_key or os.environ.get("GRIDSTATUS_API_KEY")
    if not key:
        raise LiveDataError("GridStatus API key missing: create one at gridstatus.io (Settings -> API) "
                            "and set GRIDSTATUS_API_KEY")
    frames = []
    for iso, grp in nodes.groupby("iso"):
        if iso not in GS_DATASETS:
            raise LiveDataError(f"unsupported ISO {iso}")
        errors = []
        for dataset, vcol, resample in GS_DATASETS[iso]:
            try:
                rows = []
                for node in grp["node"]:                       # one location per request: simplest filter
                    for a, b in _chunks(start, end_excl):
                        params = dict(start_time=a, end_time=b, filter_column="location", filter_value=node,
                                      columns=f"interval_start_utc,location,{vcol}")
                        if resample:
                            params.update(resample_frequency=resample, resample_function="mean")
                        got = _gs_query(dataset, params, key, http_get)
                        if not got and a == start:
                            raise LiveDataError(f"no rows for location {node!r}")
                        rows += got
                    log(f"  {dataset}: {node} done")
            except Exception as e:  # dataset not on plan / renamed / wrong names: try the next one
                errors.append(f"{dataset}: {e}")
                continue
            df = pd.DataFrame(rows)
            frames.append(normalize_price_frame(
                df.rename(columns={"interval_start_utc": "Interval Start", "location": "Location", vcol: "LMP"}),
                "UTC"))
            break
        else:
            hint = ""
            try:
                sample = _gs_query(GS_DATASETS[iso][0][0], dict(start_time=start, end_time=(pd.Timestamp(start)
                                   + pd.Timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%S"), columns="location"),
                                   key, http_get)
                names = sorted({r["location"] for r in sample})
                hint = f" Location names GridStatus has include: {names[:40]}"
            except Exception:
                pass
            raise LiveDataError(f"GridStatus download failed for {iso}. " + " | ".join(errors) + hint)
    return pd.concat(frames, ignore_index=True)


def to_regular_grid(prices: pd.DataFrame, start: str, end_excl: str) -> pd.DataFrame:
    wide = prices.pivot_table(index="timestamp", columns="node", values="lmp", aggfunc="mean")
    grid = pd.date_range(pd.Timestamp(start), pd.Timestamp(end_excl), freq="5min", inclusive="left")
    wide = wide.reindex(wide.index.union(grid)).sort_index().ffill().bfill().reindex(grid)
    return wide.rename_axis("timestamp").reset_index().melt("timestamp", var_name="node", value_name="lmp")


def restrict_universe(nodes, facilities, firms, isos):
    """Keep only nodes in the chosen ISOs, their facilities, and firms that still have a facility."""
    nodes = nodes[nodes["iso"].isin(isos)]
    facilities = facilities[facilities["node"].isin(set(nodes["node"]))]
    firms = firms[firms["firm"].isin(set(facilities["firm"]))]
    if firms.empty:
        raise LiveDataError(f"no companies left with facilities in {isos}")
    return nodes.reset_index(drop=True), facilities.reset_index(drop=True), firms.reset_index(drop=True)


# ------------------------------------------------------------------ assemble
def build_live_dataset(start: str, end: str, universe_dir=UNIVERSE_DIR, cache_dir="live_cache",
                       pjm_api_key=None, http_get=_http_get, yf=None, gs=None, log=print,
                       price_source="auto", gridstatus_api_key=None, isos=None):
    """Download everything, write the loader's CSV schema to cache_dir, return the Dataset.

    universe_dir picks the market (data/real = US, data/real_nem = Australia). price_source "auto" uses
    AEMO for NEM and the GridStatus.io API otherwise; "gridstatus_lib" goes direct to US ISOs.
    """
    u = Path(universe_dir)
    market = load_market(u)
    clock = market["clock"]
    nodes, facilities, firms = pd.read_csv(u / "nodes.csv"), pd.read_csv(u / "facilities.csv"), pd.read_csv(u / "firms.csv")
    if isos is not None:
        nodes, facilities, firms = restrict_universe(nodes, facilities, firms, list(isos))
    out = Path(cache_dir)
    out.mkdir(parents=True, exist_ok=True)

    end_excl = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    if price_source == "auto":
        price_source = "aemo" if set(nodes["iso"]) == {"NEM"} else "gridstatus_api"
    if price_source == "aemo":
        log("prices (AEMO) ...")
        prices = to_regular_grid(fetch_prices_aemo(nodes, start, end_excl, clock, http_get, log), start, end_excl)
    elif price_source == "gridstatus_api":
        log("prices (GridStatus.io API) ...")
        prices = to_regular_grid(fetch_prices_gridstatus_api(nodes, start, end_excl, gridstatus_api_key, http_get,
                                                             log), start, end_excl)
    elif price_source == "gridstatus_lib":
        log("prices (gridstatus library, direct from ISOs) ...")
        prices = fetch_prices(nodes, start, end, pjm_api_key, gs)
    else:
        raise LiveDataError(f"unknown price_source {price_source!r}")
    prices.to_csv(out / "lmp.csv", index=False)
    log("weather (Open-Meteo) ...")
    fetch_weather(nodes, start, end, http_get, clock).to_csv(out / "weather.csv", index=False)
    gas_cfg = market.get("gas", {})
    if gas_cfg.get("source") == "constant":
        days = pd.date_range(start, end, freq="D")
        pd.DataFrame({"date": days, "price": float(gas_cfg.get("price", 10.0))}).to_csv(out / "gas.csv", index=False)
    else:
        log("gas (FRED) ...")
        fetch_gas(start, end, http_get).to_csv(out / "gas.csv", index=False)
    log("equities (Yahoo) ...")
    stock, factors, meta = fetch_equities(list(firms["firm"]), start, end, yf, market["factors"])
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
    (out / "market.json").write_text(json.dumps(market, indent=2))
    log(f"cached to {out.resolve()}")
    return load_directory(out)
