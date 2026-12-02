"""Live-data layer tested against mocked services (the CI box has no internet).

The mocks reproduce the response shapes of Open-Meteo (JSON), FRED (CSV),
yfinance (MultiIndex Close/Volume frame) and gridstatus (Interval Start /
Location / SPP|LMP frames), filled with simulated values, then the whole
pipeline and the prediction equation run on the assembled Dataset.
"""
import io
import json
import urllib.parse

import numpy as np
import pandas as pd
import pytest

from thermoarb import live
from thermoarb.analysis import run_pipeline
from thermoarb.config import StrategyConfig, WorldConfig
from thermoarb.model import fit_equation, predict_latest
from thermoarb.simulate import simulate_world

START, END = "2024-01-01", "2025-06-30"


@pytest.fixture(scope="module")
def mocks():
    days = (pd.Timestamp(END) - pd.Timestamp(START)).days + 1
    sim = simulate_world(WorldConfig.world("causal", seed=4, days=days))
    nodes = pd.read_csv(live.UNIVERSE_DIR / "nodes.csv")
    firms = pd.read_csv(live.UNIVERSE_DIR / "firms.csv")
    sim_nodes = {"ERCOT": [n for n in sim.lmp.columns if n.startswith("ERCOT")],
                 "PJM": [n for n in sim.lmp.columns if n.startswith("PJM")]}
    node_map = {}
    for iso, grp in nodes.groupby("iso"):
        for real, fake in zip(grp["node"], sim_nodes[iso]):
            node_map[real] = fake

    class Ercot:
        def get_spp(self, date, end, market, location_type):
            want = nodes[(nodes.iso == "ERCOT") & (nodes.node.str.startswith("HB_" if location_type == "Trading Hub" else "LZ_"))]
            rows = []
            for real in want["node"]:
                s = sim.lmp[node_map[real]].resample("15min").mean()   # ERCOT RT SPP is 15-minute
                idx = s.index.tz_localize("US/Central", ambiguous="NaT", nonexistent="shift_forward")
                rows.append(pd.DataFrame({"Time": idx, "Interval Start": idx, "Location": real,
                                          "Location Type": location_type, "Market": "REAL_TIME_15_MIN", "SPP": s.values}))
            if not rows:
                raise ValueError("no locations of this type")
            return pd.concat(rows, ignore_index=True)

    class PJM:
        def __init__(self, api_key):
            assert api_key == "test-key"

        def get_lmp(self, date, end, market, locations):
            if market == "REAL_TIME_5_MIN":
                raise RuntimeError("5-minute history not retained that far back")    # exercise fallback
            rows = []
            for real in locations:
                s = sim.lmp[node_map[real]].resample("h").mean()
                idx = s.index.tz_localize("US/Eastern", ambiguous="NaT", nonexistent="shift_forward")
                rows.append(pd.DataFrame({"Interval Start": idx, "Location": real, "LMP": s.values,
                                          "Energy": s.values, "Congestion": 0.0, "Loss": 0.0}))
            return pd.concat(rows, ignore_index=True)

    class Markets:
        REAL_TIME_15_MIN = "REAL_TIME_15_MIN"

    GS = type("GS", (), dict(Markets=Markets, Ercot=Ercot, PJM=PJM))

    calls = {"gs_pages": 0}

    def http_get(url, timeout=60, headers=None):
        q = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))
        if "api.gridstatus.io" in url:
            assert headers["x-api-key"] == "gs-key"
            dataset = urllib.parse.urlsplit(url).path.split("/")[3]
            if dataset == "pjm_lmp_real_time_hourly":
                return json.dumps({"detail": "Dataset not found"}).encode() if False else (_ for _ in ()).throw(
                    RuntimeError("HTTP Error 404: Not Found"))
            locs = q.get("filter_value", "").split(",")
            iso = "ERCOT" if dataset.startswith("ercot") else "PJM"
            step = "15min" if iso == "ERCOT" else "h"
            vcol = "spp" if iso == "ERCOT" else "lmp"
            if "filter_value" not in q:            # location-name listing request
                return json.dumps({"data": [{"location": n} for n in node_map if nodes.set_index("node").loc[n, "iso"] == iso],
                                   "meta": {"hasNextPage": False}}).encode()
            recs = []
            for real in locs:
                if real not in node_map:
                    continue
                s_ = sim.lmp[node_map[real]].resample(step).mean()
                s_ = s_[(s_.index >= q["start_time"]) & (s_.index < q["end_time"])]
                utc = s_.index.tz_localize("US/Eastern", ambiguous="NaT", nonexistent="shift_forward").tz_convert("UTC")
                recs += [{"interval_start_utc": t.isoformat(), "location": real, vcol: float(v)}
                         for t, v in zip(utc, s_.values) if t is not pd.NaT]
            recs.sort(key=lambda r: (r["interval_start_utc"], r["location"]))
            page = int(q.get("cursor") or 0)
            size = 20000
            chunk = recs[page * size:(page + 1) * size]
            more = (page + 1) * size < len(recs)
            calls["gs_pages"] += 1
            return json.dumps({"status_code": 200, "data": chunk,
                               "meta": {"page": page + 1, "page_size": size, "hasNextPage": more,
                                        "cursor": str(page + 1) if more else None}}).encode()
        if "open-meteo" in url:
            lat, lon = float(q["latitude"]), float(q["longitude"])
            real = nodes.loc[(nodes.lat - lat).abs().add((nodes.lon - lon).abs()).idxmin(), "node"]
            fake = node_map[real]
            t, h = sim.temp_c[fake], sim.rh[fake]
            if "archive" in url:
                m = (t.index >= q["start_date"]) & (t.index < pd.Timestamp(q["end_date"]) + pd.Timedelta(days=1))
            else:
                m = t.index >= t.index[-1] - pd.Timedelta(days=int(q["past_days"]))
            return json.dumps({"latitude": lat, "longitude": lon, "timezone": q["timezone"],
                               "hourly_units": {"time": "iso8601", "temperature_2m": "°C", "relative_humidity_2m": "%"},
                               "hourly": {"time": t.index[m].strftime("%Y-%m-%dT%H:%M").tolist(),
                                          "temperature_2m": np.round(t[m].values, 1).tolist(),
                                          "relative_humidity_2m": np.round(h[m].values).astype(int).tolist()}}).encode()
        if "fred" in url:
            g = sim.gas.copy()
            g[g.index.dayofweek >= 5] = np.nan                    # no weekend prints
            txt = "observation_date,DHHNGSP\n" + "\n".join(
                f"{d.date()},{'.' if np.isnan(v) else round(v, 2)}" for d, v in g.items())
            return txt.encode()
        raise AssertionError(url)

    sim_firm_for = {}
    tf = sim.firms.set_index("firm")
    for _, f in firms.iterrows():
        cand = tf[(tf["type"] == f["type"]) & (tf["group"] == "treated")].index
        sim_firm_for[f["firm"]] = cand[len(sim_firm_for) % len(cand)]

    class YF:
        @staticmethod
        def download(tickers, start, end, **k):
            bd = sim.returns.index
            cols = {}
            for t in tickers:
                r = (sim.factors["mkt"] if t == "SPY" else sim.factors["energy"] if t == "XLE"
                     else sim.returns[sim_firm_for[t]])
                px = 100 * np.cumprod(1 + np.r_[0.0, r.values])
                cols[("Close", t)] = px
                cols[("Volume", t)] = np.full(len(px), 2e6)
            idx = bd.insert(0, bd[0] - pd.offsets.BDay(1))
            df = pd.DataFrame(cols, index=idx)
            df.columns = pd.MultiIndex.from_tuples(df.columns, names=["Price", "Ticker"])
            return df

        class Ticker:
            def __init__(self, t):
                self.fast_info = {"market_cap": 30e9}

    return dict(gs=GS, yf=YF, http_get=http_get, calls=calls)


def test_parsers_handle_real_shapes():
    s = live.parse_fred_csv(b"DATE,DHHNGSP\n2024-01-02,2.60\n2024-01-03,.\n")
    assert len(s) == 1 and s.iloc[0] == 2.60
    df = live.normalize_price_frame(pd.DataFrame({
        "Interval Start": pd.to_datetime(["2024-07-01 15:00"]).tz_localize("US/Central"),
        "Location": ["HB_NORTH"], "SPP": [42.0]}))
    assert df["timestamp"].iloc[0] == pd.Timestamp("2024-07-01 16:00")    # converted to Eastern
    with pytest.raises(live.LiveDataError):
        live._pjm(["DOM"], START, END, None, api_key=None)


def test_build_live_dataset_end_to_end(mocks, tmp_path):
    ds = live.build_live_dataset(START, END, cache_dir=tmp_path, pjm_api_key="test-key", log=lambda *a: None,
                                 http_get=mocks["http_get"], yf=mocks["yf"], gs=mocks["gs"],
                                 price_source="gridstatus_lib")
    assert set(ds.lmp.columns) == set(pd.read_csv(live.UNIVERSE_DIR / "nodes.csv")["node"])
    assert ds.lmp.index.freq == "5min" or (ds.lmp.index[1] - ds.lmp.index[0]) == pd.Timedelta(minutes=5)
    assert not ds.lmp.isna().any().any() and not ds.temp_c.isna().any().any()
    res = run_pipeline(ds, StrategyConfig(n_permutations=30, n_shuffles=10), log=lambda *a: None)
    fac = res["signals"]["fac"].set_index("facility")
    assert fac.loc["DLR_Ashburn", "node"] == "DOM"          # explicit zone beats nearest-point geography
    eq = fit_equation(res, ds)
    assert np.isfinite(eq["g_R"]) and np.isfinite(eq["oos_r2"])
    assert len(predict_latest(res, eq)) == len(ds.firms)


def test_missing_location_names_are_reported(mocks):
    nodes = pd.read_csv(live.UNIVERSE_DIR / "nodes.csv")
    bad = nodes.copy()
    bad.loc[0, "node"] = "HB_NOPE"
    with pytest.raises(live.LiveDataError, match="Available names"):
        live.fetch_prices(bad, START, "2024-01-10", "test-key", mocks["gs"])


def test_gridstatus_api_source_end_to_end(mocks, tmp_path):
    ds = live.build_live_dataset(START, END, cache_dir=tmp_path, log=lambda *a: None, http_get=mocks["http_get"],
                                 yf=mocks["yf"], price_source="gridstatus_api", gridstatus_api_key="gs-key")
    assert mocks["calls"]["gs_pages"] > 2                       # pagination exercised
    assert set(ds.lmp.columns) == set(pd.read_csv(live.UNIVERSE_DIR / "nodes.csv")["node"])
    assert not ds.lmp.isna().any().any()
    res = run_pipeline(ds, StrategyConfig(n_permutations=20, n_shuffles=10), log=lambda *a: None)
    assert np.isfinite(fit_equation(res, ds)["g_R"])


def test_ercot_only_universe(mocks, tmp_path):
    ds = live.build_live_dataset(START, END, cache_dir=tmp_path, log=lambda *a: None, http_get=mocks["http_get"],
                                 yf=mocks["yf"], gridstatus_api_key="gs-key", isos=("ERCOT",))
    assert set(ds.nodes["iso"]) == {"ERCOT"}
    assert set(ds.firms["firm"]) == {"VST", "NRG", "EQIX", "DLR", "RIOT", "CIFR", "STLD"}


def test_gridstatus_key_required():
    with pytest.raises(live.LiveDataError, match="GridStatus API key"):
        live.fetch_prices_gridstatus_api(pd.read_csv(live.UNIVERSE_DIR / "nodes.csv"), START, END, None,
                                         http_get=lambda *a, **k: b"{}")


def test_gridstatus_http_error_detail_is_shown():
    import urllib.error
    body = json.dumps({"detail": [{"loc": ["query", "resample_frequency"], "msg": "date range too long",
                                   "type": "value_error"}]}).encode()

    def http_get(url, timeout=60, headers=None):
        raise urllib.error.HTTPError(url, 422, "Unprocessable Entity", {}, io.BytesIO(body))

    nodes = pd.read_csv(live.UNIVERSE_DIR / "nodes.csv")
    with pytest.raises(live.LiveDataError, match="resample_frequency: date range too long"):
        live.fetch_prices_gridstatus_api(nodes[nodes.iso == "PJM"], START, END, "k", http_get=http_get)


def test_gridstatus_requests_are_chunked(mocks):
    seen = []

    def spy(url, timeout=60, headers=None):
        q = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))
        if "resample_frequency" in q:
            span = (pd.Timestamp(q["end_time"]) - pd.Timestamp(q["start_time"])).days
            assert span <= 365, "resampled query over GridStatus's 365-day limit"
        seen.append(q)
        return mocks["http_get"](url, timeout, headers)

    nodes = pd.read_csv(live.UNIVERSE_DIR / "nodes.csv")
    live.fetch_prices_gridstatus_api(nodes, START, END, "gs-key", http_get=spy)
    assert all("," not in q.get("filter_value", "") for q in seen)
    assert any("resample_frequency" in q for q in seen)
