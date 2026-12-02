"""Synthetic ERCOT/PJM world with known ground truth.

The physical layer (weather -> wet-bulb -> Hawkes congestion spikes -> LMP ->
facility margins) is identical in every world. Worlds differ only in how
equity returns respond, so the pipeline can be checked for both power (finds
a real effect) and specificity (rejects a spurious one).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from . import hawkes
from .config import WorldConfig
from .data import STEPS_PER_DAY, Dataset, trading_window_codes
from .fmss import facility_window_shocks, firm_matrix
from .geo import map_to_nearest_node
from .weather import wet_bulb_stull

ISO = {
    "ERCOT": dict(lat=(28.5, 33.5), lon=(-100.5, -95.0), t_mean=20.5, t_amp=10.5, d_amp=6.0, rh=62.0),
    "PJM": dict(lat=(37.5, 41.5), lon=(-81.5, -74.8), t_mean=12.5, t_amp=12.5, d_amp=5.5, rh=66.0),
}

FIRM_TYPES = {
    #               mcap $bn      true hedge     n facilities
    "datacenter": dict(mcap=(20, 80), hedge=(0.50, 0.85), nfac=(2, 4), beta_m=1.10, beta_e=0.10),
    "industrial": dict(mcap=(3, 15), hedge=(0.20, 0.60), nfac=(1, 3), beta_m=1.00, beta_e=0.40),
    "merchant_gen": dict(mcap=(8, 40), hedge=(0.05, 0.35), nfac=(2, 4), beta_m=0.70, beta_e=1.20),
    "hedged_gen": dict(mcap=(30, 60), hedge=(0.95, 0.95), nfac=(2, 4), beta_m=0.50, beta_e=0.60),
}


def _ar1(rng, n, phi, sd, size=None):
    e = rng.normal(0, sd, (n,) if size is None else (n, size))
    return lfilter([1.0], [1.0, -phi], e, axis=0)


def _heatwaves(rng, idx_h, n_per_year=4):
    out = np.zeros(len(idx_h))
    hours = np.arange(len(idx_h))
    for year in sorted(set(idx_h.year)):
        in_year = np.flatnonzero((idx_h.year == year) & (idx_h.dayofyear >= 150) & (idx_h.dayofyear <= 250))
        if len(in_year) == 0:
            continue
        for _ in range(rng.poisson(n_per_year)):
            start = rng.choice(in_year)
            length = rng.integers(3, 9) * 24
            amp = rng.uniform(4, 8)
            w = (hours - start) / length
            mask = (w >= 0) & (w <= 1)
            out[mask] += amp * np.sin(np.pi * w[mask]) ** 2
    return out


def simulate_physical(cfg: WorldConfig, rng) -> dict:
    idx_h = pd.date_range(cfg.start, periods=cfg.days * 24, freq="h")
    idx5 = pd.date_range(cfg.start, periods=cfg.days * STEPS_PER_DAY, freq="5min")
    days = pd.date_range(cfg.start, periods=cfg.days, freq="D")
    nh = len(idx_h)
    doy = idx_h.dayofyear.to_numpy()
    hr = idx_h.hour.to_numpy()

    nodes, temp, rh, tw, anom = [], {}, {}, {}, {}
    load = {}
    for iso, c in ISO.items():
        seasonal = c["t_mean"] + c["t_amp"] * np.cos(2 * np.pi * (doy - 200) / 365.25)
        diurnal = c["d_amp"] * np.cos(2 * np.pi * (hr - 15) / 24)
        rh_cycle = -14 * np.cos(2 * np.pi * (hr - 15) / 24)
        common = _ar1(rng, nh, 0.98, 0.35)
        hw = _heatwaves(rng, idx_h)
        iso_t = []
        for k in range(cfg.nodes_per_iso):
            node = f"{iso}_N{k:02d}"
            lat = rng.uniform(*c["lat"]); lon = rng.uniform(*c["lon"])
            t_off = rng.normal(0, 1.0); rh_off = rng.normal(0, 4.0)
            t = seasonal + t_off + diurnal + common + hw + _ar1(rng, nh, 0.95, 0.3)
            h = np.clip(c["rh"] + rh_off + rh_cycle + 0.8 * hw + _ar1(rng, nh, 0.9, 1.8), 10, 98)
            w = wet_bulb_stull(t, h)
            w_clim = wet_bulb_stull(seasonal + t_off + diurnal, np.clip(c["rh"] + rh_off + rh_cycle, 10, 98))
            temp[node], rh[node], tw[node] = t, h, w
            anom[node] = w - w_clim
            nodes.append(dict(node=node, iso=iso, lat=lat, lon=lon))
            iso_t.append(t)
        cdd = np.clip(np.mean(iso_t, axis=0) - 18, 0, None)
        load[iso] = np.clip(0.5 + 0.035 * cdd + 0.04 * np.cos(2 * np.pi * (hr - 17) / 24)
                            + rng.normal(0, 0.02, nh), 0.35, 1.15)
    nodes = pd.DataFrame(nodes)

    # gas: mean-reverting log price around $3
    lg = np.empty(cfg.days); lg[0] = np.log(3.0)
    for d in range(1, cfg.days):
        lg[d] = lg[d - 1] + 0.05 * (np.log(3.0) - lg[d - 1]) + rng.normal(0, 0.03)
    gas = np.exp(lg)
    gas_h = np.repeat(gas, 24)

    # Hawkes congestion spikes per node, baseline driven by positive wet-bulb anomaly
    edges = np.arange(nh + 1, dtype=float)
    decay = np.exp(-5.0 / cfg.spike_tau_min)
    lmp = {}
    true_events = {}
    for _, n in nodes.iterrows():
        node = n["node"]
        x = np.clip(anom[node], 0, None)
        ev = hawkes.simulate(edges, x, cfg.hawkes_c0, cfg.hawkes_c1, cfg.hawkes_alpha, cfg.hawkes_beta, rng)
        true_events[node] = ev
        mags = np.exp(np.log(cfg.spike_median) + cfg.spike_sigma * rng.normal(size=len(ev)))
        mags *= 1 + 0.1 * x[np.minimum(ev.astype(int), nh - 1)]
        imp = np.zeros(len(idx5))
        np.add.at(imp, np.minimum((ev * 12).astype(int), len(idx5) - 1), mags)
        congestion = lfilter([1.0], [1.0, -decay], imp)
        energy_h = gas_h * (7 + 7 * load[n["iso"]] ** 4) + rng.normal(0, 1.5, nh)
        lmp[node] = np.clip(np.repeat(energy_h, 12) + congestion + rng.normal(0, 1.0, len(idx5)), -50, 5000)

    to_df = lambda d, ix: pd.DataFrame(d, index=ix)[nodes["node"]]
    return dict(idx_h=idx_h, idx5=idx5, days=days, nodes=nodes,
                temp=to_df(temp, idx_h), rh=to_df(rh, idx_h), tw=to_df(tw, idx_h),
                anom=to_df(anom, idx_h), lmp=to_df(lmp, idx5).astype("float32"),
                gas=pd.Series(gas, index=days), true_events=true_events)


def simulate_assets(cfg: WorldConfig, phys: dict, rng):
    nodes = phys["nodes"]
    firms, facs = [], []

    def make_firm(name, ftype, group):
        spec = FIRM_TYPES[ftype]
        mcap = rng.uniform(*spec["mcap"]) * 1e9
        h_true = rng.uniform(*spec["hedge"])
        firms.append(dict(firm=name, type=ftype, group=group, mcap=mcap,
                          hedge_true=h_true if group == "treated" else 1.0,
                          hedge_est=float(np.clip(h_true + rng.normal(0, cfg.hedge_noise), 0, 1)),
                          adv_usd=mcap * rng.uniform(0.003, 0.008),
                          spread_bps=float(np.interp(mcap, [3e9, 80e9], [10, 2])),
                          beta_m=spec["beta_m"] + rng.normal(0, 0.1),
                          beta_e=spec["beta_e"] + rng.normal(0, 0.1)))
        for k in range(rng.integers(spec["nfac"][0], spec["nfac"][1] + 1)):
            iso = rng.choice(list(ISO))
            anchor = nodes[nodes["iso"] == iso].sample(1, random_state=int(rng.integers(1 << 31))).iloc[0]
            lat = anchor["lat"] + rng.normal(0, 0.25)
            lon = anchor["lon"] + rng.normal(0, 0.25)
            if ftype in ("merchant_gen", "hedged_gen"):
                kind, mw, hr = "generator", rng.uniform(200, 700), rng.uniform(9.0, 11.5)
            elif ftype == "datacenter":
                kind, mw, hr = ("dc_evap" if rng.uniform() < 0.7 else "dc_dry"), rng.uniform(80, 300), np.nan
            else:
                kind, mw, hr = "industrial", rng.uniform(100, 400), np.nan
            mis_geo = rng.uniform() < cfg.mapping_error_prob
            kind_est = kind
            if kind.startswith("dc") and rng.uniform() < cfg.cooling_misclass_prob:
                kind_est = "dc_dry" if kind == "dc_evap" else "dc_evap"
            facs.append(dict(facility=f"{name}_F{k}", firm=name, kind=kind_est, true_kind=kind,
                             mw=mw, heat_rate=hr, true_lat=lat, true_lon=lon,
                             lat=lat + (rng.normal(0, 1.2) if mis_geo else 0.0),
                             lon=lon + (rng.normal(0, 1.2) if mis_geo else 0.0)))

    counts = [("datacenter", cfg.n_datacenter), ("industrial", cfg.n_industrial),
              ("merchant_gen", cfg.n_merchant_gen), ("hedged_gen", cfg.n_hedged_gen)]
    for ftype, n in counts:
        for i in range(n):
            make_firm(f"{ftype[:3].upper()}{i:02d}", ftype, "treated")
    placebo_types = ["merchant_gen", "datacenter", "industrial"]
    for i in range(cfg.n_placebo):
        make_firm(f"PLC{i:02d}", placebo_types[i % 3], "placebo")

    firms = pd.DataFrame(firms)
    facs = pd.DataFrame(facs)
    facs["true_node"] = map_to_nearest_node(facs, nodes, "true_lat", "true_lon")["node"].to_numpy()
    if not cfg.true_exposure:
        firms["hedge_true"] = 1.0
    return firms, facs


def true_firm_shocks(cfg, phys, firms, facs):
    bdays = pd.bdate_range(phys["idx5"][0].normalize(), phys["idx5"][-1].normalize())
    codes = trading_window_codes(phys["idx5"], bdays)
    fac_shock = facility_window_shocks(
        facs, "true_node", "true_kind", firms.set_index("firm")["hedge_true"],
        phys["lmp"], phys["temp"], phys["tw"], phys["gas"].to_numpy(), codes, len(bdays))
    A = firm_matrix(facs, list(firms["firm"]))
    firm_shock = pd.DataFrame(fac_shock @ A, index=bdays, columns=firms["firm"])
    # heat index per window: mean positive wet-bulb anomaly over all nodes
    anom5 = np.repeat(np.clip(phys["anom"].to_numpy(), 0, None).mean(axis=1), 12)
    keep = codes < len(bdays)
    cnt = np.bincount(codes[keep], minlength=len(bdays))
    heat = np.bincount(codes[keep], weights=anom5[keep], minlength=len(bdays)) / np.maximum(cnt, 1)
    return bdays, firm_shock, pd.Series(heat, index=bdays)


def draw_returns(cfg: WorldConfig, firms, firm_shock, heat, rng, impact_multiple=None):
    """Factor + true-shock + idiosyncratic returns. Cheap: reused for power curves."""
    M = cfg.impact_multiple if impact_multiple is None else impact_multiple
    bdays = firm_shock.index
    n = len(bdays)
    z = (heat - heat.mean()) / (heat.std() + 1e-12)
    mkt = rng.normal(0.0003, 0.010, n)
    energy = 0.0002 + cfg.kappa_energy * z.to_numpy() + rng.normal(0, 0.012, n)
    S = firm_shock.to_numpy() / firms["mcap"].to_numpy()[None, :]
    S_lag = np.vstack([np.zeros((1, S.shape[1])), S[:-1]])
    impact = M * (cfg.phi_immediate * S + (1 - cfg.phi_immediate) * S_lag)
    eps = rng.normal(0, cfg.idio_vol, S.shape)
    r = (mkt[:, None] * firms["beta_m"].to_numpy()[None, :]
         + energy[:, None] * firms["beta_e"].to_numpy()[None, :] + impact + eps)
    returns = pd.DataFrame(r, index=bdays, columns=firms["firm"])
    factors = pd.DataFrame({"mkt": mkt, "energy": energy}, index=bdays)
    return returns, factors


def draw_fundamentals(firms, firm_shock, rng):
    """Quarterly operating-income surprise = summed true shocks + reporting noise."""
    q = firm_shock.groupby(firm_shock.index.to_period("Q")).sum()
    quarterly_revenue = firms["mcap"].to_numpy() / 4.0 / 4.0  # mcap ~ 4x annual revenue
    noise = rng.normal(0, 1, q.shape) * 0.0015 * quarterly_revenue[None, :]
    return q + noise


def simulate_world(cfg: WorldConfig) -> Dataset:
    rng = np.random.default_rng(cfg.seed)
    phys = simulate_physical(cfg, rng)
    firms, facs = simulate_assets(cfg, phys, rng)
    bdays, firm_shock, heat = true_firm_shocks(cfg, phys, firms, facs)
    returns, factors = draw_returns(cfg, firms, firm_shock, heat, rng)
    fundamentals = draw_fundamentals(firms, firm_shock, rng)
    analyst_firms = firms[["firm", "type", "group", "mcap", "hedge_est", "adv_usd", "spread_bps"]].copy()
    analyst_facs = facs[["facility", "firm", "lat", "lon", "kind", "mw", "heat_rate"]].copy()
    truth = dict(config=cfg, firms=firms, facilities=facs, true_events=phys["true_events"],
                 anom=phys["anom"], firm_shock=firm_shock, heat=heat)
    return Dataset(lmp=phys["lmp"], nodes=phys["nodes"], temp_c=phys["temp"], rh=phys["rh"],
                   gas=phys["gas"], facilities=analyst_facs, firms=analyst_firms,
                   returns=returns, factors=factors, fundamentals=fundamentals,
                   truth=truth).validate()
