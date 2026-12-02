"""Thermo-Arbitrage web app (Streamlit).

Run locally:   streamlit run app.py
Deploy:        see DEPLOY.md (Streamlit Community Cloud or Hugging Face Spaces)
"""
from __future__ import annotations

import io
import tempfile
import zipfile
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from thermoarb.analysis import run_pipeline
from thermoarb.config import StrategyConfig, WorldConfig
import thermoarb.loaders as loaders_mod
from thermoarb.loaders import load_directory
from thermoarb import live
from thermoarb.model import equation_text, fit_equation, predict_latest
from thermoarb.power import power_curve
from thermoarb.simulate import simulate_world

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK2, GRID, AXIS = "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 1.6,
})

st.set_page_config(page_title="Thermo-Arbitrage", layout="wide")


# ---------------------------------------------------------------- computation (cached)
@st.cache_resource(max_entries=6, show_spinner=False)
def run_simulated(world_cfg: WorldConfig, strat_cfg: StrategyConfig):
    ds = simulate_world(world_cfg)
    return ds, run_pipeline(ds, strat_cfg, log=lambda *a: None)


@st.cache_resource(max_entries=2, show_spinner=False)
def run_uploaded(zip_bytes: bytes, strat_cfg: StrategyConfig):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            for member in zf.namelist():
                name = Path(member).name          # flatten folders, block path traversal
                if not name.endswith(".csv"):
                    continue
                (root / name).write_bytes(zf.read(member))
        ds = load_directory(root)
    return ds, run_pipeline(ds, strat_cfg, log=lambda *a: None)


MARKETS = {"US (ERCOT + PJM)": live.UNIVERSE_DIR, "Australia (NEM)": live.NEM_UNIVERSE_DIR}


def live_cache_dir(start, end, source, isos):
    return Path(tempfile.gettempdir()) / f"thermoarb_live_{start}_{end}_{source}_{'-'.join(isos)}"


@st.cache_resource(max_entries=3, show_spinner=False, ttl=6 * 3600)
def run_live(start: str, end: str, source: str, gs_key: str, pjm_key: str, isos: tuple, strat_cfg: StrategyConfig):
    universe = live.NEM_UNIVERSE_DIR if isos == ("NEM",) else live.UNIVERSE_DIR
    ds = live.build_live_dataset(start, end, universe_dir=universe, cache_dir=live_cache_dir(start, end, source, isos),
                                 price_source=source, gridstatus_api_key=gs_key or None,
                                 pjm_api_key=pjm_key or None, isos=None if isos == ("NEM",) else isos,
                                 log=lambda *a: None)
    return ds, run_pipeline(ds, strat_cfg, log=lambda *a: None)


def _secret(name):
    try:
        return st.secrets.get(name, "")
    except Exception:
        return ""


@st.cache_resource(max_entries=2, show_spinner=False)
def run_power(world_cfg: WorldConfig, strat_cfg: StrategyConfig, n_seeds: int):
    ds, res = run_simulated(world_cfg, strat_cfg)
    return power_curve(ds, res["signals"], strat_cfg, n_seeds=n_seeds)


# ---------------------------------------------------------------- sidebar
st.sidebar.title("Thermo-Arbitrage")
source = st.sidebar.radio("Data", ["Simulated world", "Live real-world data", "Upload real data"])

with st.sidebar.expander("Strategy settings", expanded=False):
    train_frac = st.slider("Training share of sample", 0.3, 0.7, 0.5, 0.05)
    capital = st.number_input("Capital ($m)", 1.0, 1000.0, 20.0, 1.0)
    adv_cap = st.slider("Max position (% of ADV)", 1, 20, 5) / 100
    commission = st.slider("Commission (bps)", 0.0, 10.0, 2.0, 0.5)
    n_perm = st.select_slider("Permutations", [50, 100, 200, 500], 200)
    n_shuf = st.select_slider("Facility shuffles", [20, 50, 100, 200], 100)
strat_cfg = StrategyConfig(train_frac=train_frac, capital_usd=capital * 1e6, adv_cap=adv_cap,
                           commission_bps=commission, n_permutations=n_perm, n_shuffles=n_shuf)

world_cfg, upload = None, None
if source == "Simulated world":
    world = st.sidebar.selectbox("World", ["causal", "spurious", "null"],
                                 help="causal: real effect, market reacts late. spurious: no real exposure, "
                                      "heat moves the energy sector. null: margins hit, returns ignore it.")
    seed = st.sidebar.number_input("Seed", 0, 10_000, 7, 1)
    base = WorldConfig.world(world, seed=int(seed))
    with st.sidebar.expander("World parameters", expanded=False):
        days = st.slider("Days simulated", 365, 1095, base.days, 5)
        impact = st.slider("True effect: days of shock capitalised", 0.0, 120.0, float(base.impact_multiple), 5.0)
        phi = st.slider("Share priced same day", 0.0, 1.0, base.phi_immediate, 0.05)
        kappa = st.slider("Heat -> energy-sector confounder (bps per SD)", 0.0, 200.0, float(base.kappa_energy * 1e4), 10.0) / 1e4
        exposure = st.checkbox("Firms truly exposed", base.true_exposure)
        map_err = st.slider("Facility geocoding error rate", 0.0, 0.5, base.mapping_error_prob, 0.05)
        hedge_noise = st.slider("Hedge-ratio estimate noise (SD)", 0.0, 0.4, base.hedge_noise, 0.05)
    world_cfg = replace(base, days=int(days), impact_multiple=impact, phi_immediate=phi, kappa_energy=kappa,
                        true_exposure=exposure, mapping_error_prob=map_err, hedge_noise=hedge_noise)
elif source == "Live real-world data":
    today = pd.Timestamp.today().normalize()
    live_start = st.sidebar.date_input("Start", (today - pd.DateOffset(years=2)).date())
    live_end = st.sidebar.date_input("End", (today - pd.Timedelta(days=1)).date())
    market_name = st.sidebar.radio("Market", list(MARKETS),
                                   help="Australia's NEM settles on 5-minute prices with a very high price cap; "
                                        "AEMO publishes them free, so no key is needed.")
    gs_key = pjm_key = ""
    if market_name == "Australia (NEM)":
        price_source, live_isos = "aemo", ("NEM",)
        st.sidebar.caption("Prices: AEMO (free). Companies: AGL, Origin, NextDC, Rio Tinto smelters, BlueScope. "
                           "Clock: Sydney (ASX close 16:00); factors ASX 200 and ASX 200 Energy.")
    else:
        price_choice = st.sidebar.radio("Power prices from", ["GridStatus.io API", "Direct from ISOs"],
                                        help="GridStatus.io: one free key covers ERCOT and PJM (gridstatus.io -> "
                                             "Settings -> API). Direct: ERCOT needs no key; PJM needs a Data Miner key.")
        price_source = "gridstatus_api" if price_choice == "GridStatus.io API" else "gridstatus_lib"
        if price_source == "gridstatus_api":
            gs_key = st.sidebar.text_input("GridStatus API key", value=_secret("GRIDSTATUS_API_KEY"), type="password",
                                           help="Store it in Streamlit secrets as GRIDSTATUS_API_KEY to skip typing.")
        include_pjm = st.sidebar.checkbox("Include PJM (Mid-Atlantic)", True,
                                          help="Untick for a Texas-only (ERCOT) run: 7 of the 9 companies.")
        if price_source == "gridstatus_lib" and include_pjm:
            pjm_key = st.sidebar.text_input("PJM Data Miner API key", value=_secret("PJM_API_KEY"), type="password")
        live_isos = ("ERCOT", "PJM") if include_pjm else ("ERCOT",)
    st.sidebar.caption("Needs at least ~15 months: one year to fit, the rest to test. Downloads ERCOT/PJM prices, "
                       "Open-Meteo weather, Henry Hub gas and Yahoo prices; the first run can take several minutes.")
else:
    upload = st.sidebar.file_uploader("ZIP of CSVs (schema below)", type="zip")

run_clicked = st.sidebar.button("Run analysis", type="primary")
if run_clicked:
    if source == "Simulated world":
        st.session_state["job"] = ("sim", world_cfg, strat_cfg)
    elif source == "Live real-world data":
        st.session_state["job"] = ("live", (str(live_start), str(live_end), price_source, gs_key, pjm_key,
                                            live_isos), strat_cfg)
    else:
        st.session_state["job"] = ("upload", upload.getvalue() if upload else None, strat_cfg)


# ---------------------------------------------------------------- header
st.title("Thermo-Arbitrage")
st.caption("Does grid congestion plus wet-bulb heat stress predict return gaps between merchant generators and "
           "energy-intensive companies, and is the link causal?")

job = st.session_state.get("job")
if job is None:
    st.info("Pick a data source in the sidebar and press **Run analysis**. A simulated run takes 10-20 seconds.")
    with st.expander("Real-data CSV schema"):
        st.code(loaders_mod.__doc__)
    st.stop()

kind = job[0]
if kind == "upload" and job[1] is None:
    st.warning("Upload a ZIP of CSVs first.")
    st.stop()

with st.spinner("Running pipeline: wet-bulb, spike detection, Hawkes fits, FMSS, backtests, causal tests ..."):
    try:
        if kind == "sim":
            ds, res = run_simulated(job[1], job[2])
        elif kind == "live":
            ds, res = run_live(*job[1], job[2])
        else:
            ds, res = run_uploaded(job[1], job[2])
    except Exception as e:  # show data problems to the user instead of a stack trace
        st.error(f"Could not run the pipeline: {type(e).__name__}: {e}")
        st.stop()

if kind == "live":
    src_name = {"gridstatus_api": "GridStatus.io", "gridstatus_lib": "direct from ISOs", "aemo": "AEMO, Australia"}
    st.success(f"Real data ({src_name.get(job[1][2], job[1][2])}): "
               f"{job[1][0]} to {job[1][1]}, {len(ds.firms)} companies, {len(ds.nodes)} price nodes. "
               "Facility locations and hedge ratios in the starter universe are approximate.", icon="📡")
if kind == "sim":
    st.warning(f"Synthetic data: **{job[1].name}** world, seed {job[1].seed}. "
               "Results test the method, not real markets.", icon="🧪")

m, c = res["main"], res.get("causal", {})
oos = m["oos_mask"]


# ---------------------------------------------------------------- verdict
checks = [
    ("Out-of-sample hedged alpha, net of costs, t > 1.96", m["hedged_oos"]["alpha_t"] > 1.96,
     f"t = {m['hedged_oos']['alpha_t']:.2f}"),
    ("Beats time-shifted signal (permutation p < 0.05)", c["permutation"]["p_value"] < 0.05,
     f"p = {c['permutation']['p_value']:.3f}"),
    ("Firm-specific exposure matters (facility shuffle p < 0.10)", c["facility_shuffle"]["p_value"] < 0.10,
     f"p = {c['facility_shuffle']['p_value']:.3f}"),
]
if c.get("placebo"):
    checks.append(("Placebo firms show no alpha (|t| < 1.96)", abs(c["placebo"]["hedged"]["alpha_t"]) < 1.96,
                   f"t = {c['placebo']['hedged']['alpha_t']:.2f}"))
if c.get("fundamentals"):
    checks.append(("Shocks show up in reported earnings (t > 2)", c["fundamentals"]["t"] > 2,
                   f"t = {c['fundamentals']['t']:.1f}"))
iv = c["iv"]
checks.append((f"Weather-instrumented effect (IV t > 1.96){' - weak instrument' if iv['first_stage_F'] < 10 else ''}",
               iv["t_iv"] > 1.96, f"t = {iv['t_iv']:.2f}, F = {iv['first_stage_F']:.0f}"))

k1, k2, k3, k4 = st.columns(4)
k1.metric("OOS Sharpe, hedged, net", f"{m['hedged_oos']['sharpe']:.2f}")
k2.metric("OOS Sharpe, unhedged, net", f"{m['naive_oos']['sharpe']:.2f}")
k3.metric("Permutation p-value", f"{c['permutation']['p_value']:.3f}")
k4.metric("Causal checks passed", f"{sum(ok for _, ok, _ in checks)} / {len(checks)}")

tabs = st.tabs(["Causal checks", "Prediction equation", "P&L", "Physics", "Power", "Downloads"])

with tabs[0]:
    st.dataframe(pd.DataFrame([dict(check=n, result="✓" if ok else "✗", value=v) for n, ok, v in checks]),
                 hide_index=True)
    st.markdown("Read these together. A profitable unhedged backtest alone proves nothing: heat can move energy "
                "stocks broadly. The permutation, placebo, shuffle and earnings checks ask whether the *firm-specific "
                "margin shock* is what drives returns.")
    rows = []
    for name in ("naive", "hedged", "hedged_gross"):
        for split in ("is", "oos"):
            r = m[f"{name}_{split}"]
            rows.append(dict(strategy=name, sample=split.upper(), sharpe=r["sharpe"], ann_return=r["ann_return"],
                             ann_vol=r["ann_vol"], alpha_t=r["alpha_t"], beta_energy=r["beta_energy"],
                             max_dd=r["max_dd"]))
    st.subheader("Backtest statistics")
    st.dataframe(pd.DataFrame(rows).round(3), hide_index=True)
    p = m["params"]
    st.caption(f"Selected on training data: forward weight {p['w_fwd']}, threshold at the {p['quantile']:.0%} "
               f"quantile of |FMSS| ({p['threshold']:.2f} bps of market cap). Active days: {m['hedged']['active_days']}.")

with tabs[1]:
    eq = fit_equation(res, ds)
    st.latex(r"\mathbb{E}\left[r_{i,t+1}-\hat\beta_i^\top f_{t+1}\right] = a + \gamma_R\,\mathrm{FMSS}^R_{i,t}"
             r" + \gamma_F\,\mathrm{FMSS}^F_{i,t}")
    st.latex(r"\mathrm{FMSS}^R_{i,t}=\frac{10^4}{\mathrm{mcap}_i}\sum_{f\in i} s_f(1-h_i)\sum_{k\in t}"
             r"\left(C_{f,k}-\bar C_{f,t}\right)\Delta t")
    st.latex(r"\mathrm{FMSS}^F_{i,t}=\frac{10^4}{\mathrm{mcap}_i}\sum_{f\in i} s_f(1-h_i)\,"
             r"\mathbb{E}_t\!\left[N_{n(f)}(t,t+24h)\right] A_{n(f)}\,\mathrm{MW}^{\mathrm{eff}}_f")
    st.markdown("C is the facility's $/h energy margin: generators earn max(LMP − heat rate × gas − VOM, 0) × MW; "
                "consumers pay LMP × IT MW × PUE(wet-bulb). C̄ is its 30-day average, s = +1 for generators and −1 "
                "for consumers, h is the hedge ratio, N is the Hawkes-expected number of congestion spikes, and A "
                "is the average spike size at the node.")
    st.code(equation_text(eq), language=None)
    e1, e2, e3, e4 = st.columns(4)
    e1.metric("γ_R (bp per bp)", f"{eq['g_R']*1e4:.2f}", help=f"t = {eq['t']['g_R']:.2f}")
    e2.metric("Out-of-sample R²", f"{eq['oos_r2']*100:.2f}%")
    e3.metric("Mean daily IC", f"{eq['mean_ic']:.3f}", help=f"t = {eq['ic_t']:.2f}")
    e4.metric("Sign hit rate, top 10% signals", f"{eq['hit_rate_top_decile']:.0%}")
    if kind == "sim":
        w = job[1]
        true = (1 - w.phi_immediate) * w.impact_multiple if w.true_exposure else 0.0
        st.caption(f"Ground truth in this simulated world: γ_R = {true:.2f} bp per bp. "
                   f"Estimate: {eq['g_R']*1e4:.2f} ± {1.96*eq['se']['g_R']*1e4:.2f} (95%).")
    st.subheader("Next-day prediction from the latest close")
    pred = predict_latest(res, eq)
    show = pred.copy()
    for c_ in ("expected_abnormal_return", "low_90", "high_90"):
        show[c_] = (show[c_] * 1e4).round(1)
    show.columns = ["FMSS realized (bp)", "FMSS forward (bp)", "Expected abnormal return (bp)",
                    "90% low (bp)", "90% high (bp)"]
    st.dataframe(show.round(3))
    st.caption("Abnormal = after removing the stock's market and energy-sector exposure. The 90% band is wide "
               "because daily stock noise dwarfs the signal; the edge only shows up across many trades.")

with tabs[2]:
    fig, ax = plt.subplots(figsize=(9, 3.4))
    for key, col, lab in (("hedged", BLUE, "Hedged, net"), ("naive", ORANGE, "Unhedged, net")):
        s = m[key]["pnl"][oos]
        ax.plot(s.index, s.cumsum() * 100, color=col, label=lab)
    if c.get("placebo"):
        s = c["placebo"]["hedged_pnl"][oos]
        ax.plot(s.index, s.cumsum() * 100, color=AQUA, label="Placebo firms, hedged")
    ax.axhline(0, color=AXIS, linewidth=0.8)
    ax.set_ylabel("Cumulative OOS return (%)")
    ax.legend(loc="upper left")
    st.pyplot(fig)

    fig, ax = plt.subplots(figsize=(9, 2.8))
    ax.hist(c["permutation"]["null"], bins=30, color=BLUE, alpha=0.85, edgecolor="white")
    ax.axvline(c["permutation"]["observed"], color=ORANGE, linewidth=2)
    ax.set_xlabel("OOS Sharpe with the signal shifted in time (orange: actual)")
    ax.set_ylabel("Count")
    st.pyplot(fig)

with tabs[3]:
    sig = res["signals"]
    node = st.selectbox("Node", list(sig["events"]),
                        index=int(np.argmax([len(v) for v in sig["events"].values()])))
    anom = sig["anom"][node]
    peak = anom.rolling(72).mean().idxmax()
    lo, hi = peak - pd.Timedelta(days=4), peak + pd.Timedelta(days=2)
    lmp = ds.lmp[node][lo:hi]
    ev = ds.lmp.index[0] + pd.to_timedelta(sig["events"][node], unit="h")
    ev = ev[(ev >= lo) & (ev < hi)]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 4.2), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
    a1.plot(lmp.index, lmp.values, color=BLUE, linewidth=1.0, label="5-min LMP")
    a1.scatter(ev, np.interp(ev.asi8, lmp.index.asi8, lmp.values), s=14, color=ORANGE, zorder=3,
               edgecolor="white", linewidth=0.8, label="Detected spike start")
    a1.set_yscale("symlog", linthresh=100)
    a1.set_ylabel("$/MWh")
    a1.legend(loc="upper left")
    a2.plot(anom[lo:hi].index, anom[lo:hi].values, color=AQUA)
    a2.axhline(0, color=AXIS, linewidth=0.8)
    a2.set_ylabel("Wet-bulb anomaly (°C)")
    st.pyplot(fig)

    fits = pd.DataFrame([dict(node=n, events=f.n_events, branching_ratio=f.alpha, decay_per_h=f.beta,
                              heat_sensitivity=f.c1, heat_sensitivity_se=f.se["c1"], converged=f.converged)
                         for n, f in sig["fits"].items()]).round(3)
    st.subheader("Hawkes fits (training period)")
    st.dataframe(fits, hide_index=True)
    if res.get("truth_checks"):
        t = res["truth_checks"]
        st.caption(f"Ground truth: branching {t['hawkes_alpha_true']}, decay {t['hawkes_beta_true']}/h, heat "
                   f"sensitivity {t['hawkes_c1_true']}. Node mapping accuracy {t['mapping_accuracy']:.0%}, spike "
                   f"recall {t['spike_recall_mean']:.0%}, signal-truth correlation {t['signal_truth_corr']:.2f}.")

with tabs[4]:
    if kind != "sim":
        st.info("The power curve needs the simulator's ground truth, so it runs on simulated worlds only.")
    else:
        st.markdown("Redraws returns at several true effect sizes from this physical world and records how often the "
                    "out-of-sample alpha is significant. At zero effect this is the false-positive rate.")
        n_seeds = st.select_slider("Return draws per effect size", [5, 10, 20], 10)
        if st.button("Compute power curve"):
            with st.spinner("Redrawing returns ..."):
                _, summ = run_power(job[1], job[2], n_seeds)
            fig, ax = plt.subplots(figsize=(8, 3))
            ax.plot(summ["impact_multiple"], summ["rejection_rate_gross"] * 100, color=BLUE, marker="o",
                    label="Before costs")
            ax.plot(summ["impact_multiple"], summ["rejection_rate"] * 100, color=ORANGE, marker="o",
                    label="After costs")
            ax.axhline(2.5, color=AXIS, linestyle="--", linewidth=1)
            ax.set_xlabel("True effect: days of a margin shock that investors capitalise")
            ax.set_ylabel("Runs with OOS alpha t > 1.96 (%)")
            ax.set_ylim(0, 105)
            ax.legend(loc="upper left")
            st.pyplot(fig)
            st.dataframe(summ.round(3), hide_index=True)

with tabs[5]:
    st.download_button("FMSS signal (CSV)", m["signal"].to_csv().encode(), "fmss_signal.csv", "text/csv")
    pnl = pd.DataFrame({k: m[k]["pnl"] for k in ("naive", "hedged", "hedged_gross")})
    st.download_button("Daily P&L (CSV)", pnl.to_csv().encode(), "pnl.csv", "text/csv")
    st.download_button("Facility mapping (CSV)", res["signals"]["fac"].to_csv(index=False).encode(),
                       "facilities_mapped.csv", "text/csv")
    if kind == "live":
        d = live_cache_dir(job[1][0], job[1][1], job[1][2], job[1][5])
        if d.exists():
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
                for f in sorted(d.glob("*.csv")):
                    zf.write(f, f.name)
            st.download_button("Downloaded real data (ZIP for 'Upload real data')", buf.getvalue(),
                               f"thermoarb_real_{job[1][0]}_{job[1][1]}.zip", "application/zip")
            st.caption("Save this and re-run later with **Upload real data**: it won't use any more of your "
                       "GridStatus allowance. Keep it private: ISO data licences restrict redistribution.")
