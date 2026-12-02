"""Australia (NEM) data path, tested against mocked AEMO / NEMweb / Open-Meteo / Yahoo responses."""
import io
import json
import urllib.parse
import zipfile

import numpy as np
import pandas as pd
import pytest

from thermoarb import live
from thermoarb.analysis import run_pipeline
from thermoarb.config import StrategyConfig, WorldConfig
from thermoarb.model import fit_equation, predict_latest
from thermoarb.simulate import simulate_world

START, END = "2024-01-01", "2025-05-31"
U = live.NEM_UNIVERSE_DIR


def _aemo_csv(series: pd.Series, region: str) -> bytes:
    """AEMO aggregated price & demand format: period-ENDING stamps in AEST."""
    ends = series.index + pd.Timedelta(minutes=5)
    df = pd.DataFrame({"REGION": region, "SETTLEMENTDATE": ends.strftime("%Y/%m/%d %H:%M:%S"),
                       "TOTALDEMAND": 7000.0, "RRP": np.round(series.values, 2), "PERIODTYPE": "TRADE"})
    return df.to_csv(index=False).encode()


def _mmsdm_zip(frames: dict) -> bytes:
    lines = ["C,NEMP.WORLD,DVD_DISPATCHPRICE,AEMO,PUBLIC,2024/02/01,00:00:00",
             "I,DISPATCH,PRICE,5,SETTLEMENTDATE,RUNNO,REGIONID,DISPATCHINTERVAL,INTERVENTION,RRP,EEP"]
    for region, s in frames.items():
        for t, v in s.items():
            end = (t + pd.Timedelta(minutes=5)).strftime("%Y/%m/%d %H:%M:%S")
            lines.append(f'D,DISPATCH,PRICE,5,"{end}",1,{region},1,0,{v:.2f},0')
            lines.append(f'D,DISPATCH,PRICE,5,"{end}",1,{region},1,1,99999,0')   # intervention run: must be dropped
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("PUBLIC_DVD_DISPATCHPRICE.CSV", "\n".join(lines))
    return buf.getvalue()


@pytest.fixture(scope="module")
def nem():
    days = (pd.Timestamp(END) - pd.Timestamp(START)).days + 1
    sim = simulate_world(WorldConfig.world("causal", seed=9, days=days))
    nodes = pd.read_csv(U / "nodes.csv")
    firms = pd.read_csv(U / "firms.csv")
    node_map = dict(zip(nodes["node"], sim.lmp.columns[:5]))
    broken = {"region": None}            # region whose AEMO file 404s (exercises NEMweb fallback)

    def http_get(url, timeout=60, headers=None):
        q = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))
        if "priceanddemand" in url:
            assert "Mozilla" in headers["User-Agent"]
            name = url.rsplit("/", 1)[1].removesuffix(".csv")       # PRICE_AND_DEMAND_YYYYMM_REGION
            ym, region = name.split("_")[-2:]
            if region == broken["region"] and ym == "202402":
                raise RuntimeError("HTTP Error 404: Not Found")
            s = sim.lmp[node_map[region]]
            s = s[s.index.strftime("%Y%m") == ym]
            return _aemo_csv(s, region)
        if "nemweb.com.au" in url:
            ym = url.split("_")[-1][:6]
            frames = {r: sim.lmp[f][sim.lmp.index.strftime("%Y%m") == ym] for r, f in node_map.items()}
            return _mmsdm_zip(frames)
        if "open-meteo" in url:
            assert q["timezone"] == "Australia/Sydney"
            lat, lon = float(q["latitude"]), float(q["longitude"])
            region = nodes.loc[(nodes.lat - lat).abs().add((nodes.lon - lon).abs()).idxmin(), "node"]
            t, h = sim.temp_c[node_map[region]], sim.rh[node_map[region]]
            if "archive" in url:
                m = (t.index >= q["start_date"]) & (t.index < pd.Timestamp(q["end_date"]) + pd.Timedelta(days=1))
            else:
                m = t.index >= t.index[-1] - pd.Timedelta(days=int(q["past_days"]))
            return json.dumps({"hourly": {"time": t.index[m].strftime("%Y-%m-%dT%H:%M").tolist(),
                                          "temperature_2m": t[m].round(1).tolist(),
                                          "relative_humidity_2m": h[m].round().tolist()}}).encode()
        raise AssertionError(f"unexpected URL {url}")

    tf = sim.firms.set_index("firm")
    pick = {}
    for _, f in firms.iterrows():
        cand = tf[(tf["type"] == f["type"]) & (tf["group"] == "treated")].index
        pick[f["firm"]] = cand[len(pick) % len(cand)]

    class YF:
        @staticmethod
        def download(tickers, start, end, **k):
            for t in ("^AXJO", "^AXEJ"):
                assert t in tickers
            bd = sim.returns.index
            cols = {}
            for t in tickers:
                r = sim.factors["mkt"] if t == "^AXJO" else sim.factors["energy"] if t == "^AXEJ" else sim.returns[pick[t]]
                px = 50 * np.cumprod(1 + np.r_[0.0, r.values])
                cols[("Close", t)], cols[("Volume", t)] = px, np.full(len(px), 1e6)
            df = pd.DataFrame(cols, index=bd.insert(0, bd[0] - pd.offsets.BDay(1)))
            df.columns = pd.MultiIndex.from_tuples(df.columns)
            return df

        class Ticker:
            def __init__(self, t):
                self.fast_info = {"market_cap": 15e9}

    return dict(http_get=http_get, yf=YF, broken=broken, sim=sim)


def test_aemo_parser_period_ending_and_market_time():
    s = pd.Series([10.0, 20.0, 30.0], index=pd.date_range("2024-01-01 00:00", periods=3, freq="5min"))
    df = live.parse_aemo_price_and_demand(_aemo_csv(s, "SA1"))
    assert df["Interval Start"].iloc[0] == pd.Timestamp("2024-01-01 00:00")        # period-ending -> start
    norm = live.normalize_price_frame(df, live.NEM_TZ, "Australia/Sydney")
    assert norm["timestamp"].iloc[0] == pd.Timestamp("2024-01-01 01:00")            # AEST -> AEDT (summer)


def test_mmsdm_parser_drops_intervention_runs():
    s = pd.Series([42.0, 43.0], index=pd.date_range("2024-02-01", periods=2, freq="5min"))
    df = live.parse_mmsdm_dispatchprice(_mmsdm_zip({"VIC1": s}))
    assert len(df) == 2 and df["LMP"].max() < 1000 and set(df["Location"]) == {"VIC1"}


def test_nem_end_to_end_with_fallback(nem, tmp_path):
    nem["broken"]["region"] = "TAS1"
    ds = live.build_live_dataset(START, END, universe_dir=U, cache_dir=tmp_path, log=lambda *a: None,
                                 http_get=nem["http_get"], yf=nem["yf"])
    nem["broken"]["region"] = None
    assert set(ds.lmp.columns) == {"NSW1", "QLD1", "VIC1", "SA1", "TAS1"}
    assert not ds.lmp.isna().any().any()
    assert (ds.gas == 12.0).all()                                   # constant gas from market.json
    assert json.loads((tmp_path / "market.json").read_text())["clock"] == "Australia/Sydney"
    res = run_pipeline(ds, StrategyConfig(n_permutations=20, n_shuffles=10), log=lambda *a: None)
    fac = res["signals"]["fac"].set_index("facility")
    assert fac.loc["RIO_BellBay", "node"] == "TAS1"
    eq = fit_equation(res, ds)
    assert np.isfinite(eq["g_R"]) and len(predict_latest(res, eq)) == 5


def test_unknown_region_reported(nem):
    nodes = pd.DataFrame({"node": ["NSW1", "WA1"], "iso": "NEM", "lat": [0, 0], "lon": [0, 0]})

    def http_get(url, timeout=60, headers=None):
        if "WA1" in url or "nemweb" in url:
            raise RuntimeError("HTTP Error 404: Not Found")
        return nem["http_get"](url, timeout, headers)

    with pytest.raises(live.LiveDataError, match="NEMweb fallback"):
        live.fetch_prices_aemo(nodes, "2024-01-01", "2024-01-03", "Australia/Sydney", http_get)
