"""Run every world over several seeds, the power curve, and write an HTML report."""
from __future__ import annotations

import base64
import io
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .analysis import run_pipeline
from .config import StrategyConfig, WorldConfig
from .power import power_curve
from .simulate import simulate_world

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
WORLDS = ("causal", "spurious", "null")

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlecolor": INK,
    "axes.titlesize": 10, "legend.frameon": False, "lines.linewidth": 1.6,
})


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


EXPECT = {
    "causal": [
        ("OOS hedged Sharpe > 0", lambda r: r["main"]["hedged_oos"]["sharpe"] > 0),
        ("Permutation p < 0.05", lambda r: r["causal"]["permutation"]["p_value"] < 0.05),
        ("Fundamentals t > 2", lambda r: r["causal"]["fundamentals"]["t"] > 2),
        ("Placebo hedged |alpha t| < 1.96", lambda r: abs(r["causal"]["placebo"]["hedged"]["alpha_t"]) < 1.96),
    ],
    "spurious": [
        ("OOS hedged alpha t < 1.96", lambda r: r["main"]["hedged_oos"]["alpha_t"] < 1.96),
        ("Permutation p > 0.05", lambda r: r["causal"]["permutation"]["p_value"] > 0.05),
        ("Fundamentals |t| < 1.96", lambda r: abs(r["causal"]["fundamentals"]["t"]) < 1.96),
        ("IV |t| < 1.96", lambda r: abs(r["causal"]["iv"]["t_iv"]) < 1.96),
    ],
    "null": [
        ("OOS hedged alpha t < 1.96", lambda r: r["main"]["hedged_oos"]["alpha_t"] < 1.96),
        ("Permutation p > 0.05", lambda r: r["causal"]["permutation"]["p_value"] > 0.05),
        ("IV |t| < 1.96", lambda r: abs(r["causal"]["iv"]["t_iv"]) < 1.96),
        ("Fundamentals t > 2 (physics still real)", lambda r: r["causal"]["fundamentals"]["t"] > 2),
    ],
}


def summarize(world, seed, r):
    m, c = r["main"], r["causal"]
    row = dict(world=world, seed=seed,
               w_fwd=m["params"]["w_fwd"], quantile=m["params"]["quantile"],
               naive_sharpe=m["naive_oos"]["sharpe"], hedged_sharpe=m["hedged_oos"]["sharpe"],
               hedged_gross_sharpe=m["hedged_gross_oos"]["sharpe"], hedged_alpha_t=m["hedged_oos"]["alpha_t"],
               active_days=m["hedged"]["active_days"],
               placebo_hedged_sharpe=c["placebo"]["hedged"]["sharpe"],
               perm_p=c["permutation"]["p_value"], shuffle_p=c["facility_shuffle"]["p_value"],
               iv_t=c["iv"]["t_iv"], iv_F=c["iv"]["first_stage_F"], fund_t=c["fundamentals"]["t"])
    row.update({k: v for k, v in r["truth_checks"].items()})
    row["checks"] = [(name, bool(fn(r))) for name, fn in EXPECT[world]]
    return row


def fig_heatwave(ds, sig):
    anom = sig["anom"]
    node = max(sig["events"], key=lambda n: len(sig["events"][n]))
    peak = anom[node].rolling(72).mean().idxmax()
    lo, hi = peak - pd.Timedelta(days=4), peak + pd.Timedelta(days=2)
    lmp = ds.lmp[node][lo:hi]
    ev_h = sig["events"][node]
    ev_t = ds.lmp.index[0] + pd.to_timedelta(ev_h, unit="h")
    ev_t = ev_t[(ev_t >= lo) & (ev_t < hi)]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 4.2), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
    a1.plot(lmp.index, lmp.values, color=BLUE, linewidth=1.0, label="5-min LMP")
    a1.scatter(ev_t, np.interp(ev_t.asi8, lmp.index.asi8, lmp.values), s=14, color=ORANGE, zorder=3,
               edgecolor="white", linewidth=0.8, label="Detected spike start")
    a1.set_yscale("symlog", linthresh=100)
    a1.set_ylabel("$/MWh")
    a1.set_title(f"Heat wave at {node}: congestion spikes cluster as wet-bulb rises", loc="left")
    a1.legend(loc="upper left")
    a2.plot(anom[node][lo:hi].index, anom[node][lo:hi].values, color=AQUA)
    a2.axhline(0, color=AXIS, linewidth=0.8)
    a2.set_ylabel("Wet-bulb anomaly (°C)")
    return _png(fig)


def fig_pnl(runs):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3), sharey=True)
    for ax, w in zip(axes, WORLDS):
        r = runs[(w, min(s for (ww, s) in runs if ww == w))]
        oos = r["main"]["oos_mask"]
        for key, col, lab in (("hedged", BLUE, "Hedged, net"), ("naive", ORANGE, "Unhedged, net")):
            p = r["main"][key]["pnl"][oos]
            ax.plot(p.index, p.cumsum() * 100, color=col, label=lab)
        pp = r["causal"]["placebo"]["hedged_pnl"][oos]
        ax.plot(pp.index, pp.cumsum() * 100, color=AQUA, label="Placebo, hedged")
        ax.axhline(0, color=AXIS, linewidth=0.8)
        ax.set_title(f"{w} world", loc="left")
        ax.tick_params(axis="x", rotation=30)
    axes[0].set_ylabel("Cumulative OOS return (%)")
    axes[0].legend(loc="upper left")
    return _png(fig)


def fig_perm(runs):
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.6), sharey=True)
    for ax, w in zip(axes, WORLDS):
        r = runs[(w, min(s for (ww, s) in runs if ww == w))]
        p = r["causal"]["permutation"]
        ax.hist(p["null"], bins=25, color=BLUE, alpha=0.85, edgecolor="white", linewidth=1)
        ax.axvline(p["observed"], color=ORANGE, linewidth=2)
        ax.set_title(f"{w}: observed Sharpe {p['observed']:.2f}, p = {p['p_value']:.3f}", loc="left")
        ax.set_xlabel("OOS Sharpe with time-shifted signal")
    axes[0].set_ylabel("Count")
    return _png(fig)


def fig_power(summary):
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(summary["impact_multiple"], summary["rejection_rate_gross"] * 100, color=BLUE, marker="o",
            markersize=6, markeredgecolor="white", label="Before costs")
    ax.plot(summary["impact_multiple"], summary["rejection_rate"] * 100, color=ORANGE, marker="o",
            markersize=6, markeredgecolor="white", label="After costs")
    ax.legend(loc="upper left")
    ax.axhline(2.5, color=AXIS, linestyle="--", linewidth=1)
    ax.text(summary["impact_multiple"].max(), 4, "nominal 2.5% false-positive rate", ha="right", color=INK2)
    ax.set_xlabel("True effect: days of a margin shock that investors capitalise")
    ax.set_ylabel("Runs with OOS alpha t > 1.96 (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Power of the design (2 years, 20 return draws per point)", loc="left")
    return _png(fig)


def _table(df, fmt=None):
    fmt = fmt or {}
    cols = [c for c in df.columns]
    head = "".join(f"<th>{c}</th>" for c in cols)
    body = []
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if c in fmt and isinstance(v, (int, float, np.floating)):
                v = fmt[c].format(v)
            cells.append(f"<td>{v}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def build_report(out_dir="out", seeds=(7, 11, 13), n_power_seeds=20, pytest_summary=None, log=print):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cfg = StrategyConfig()
    runs, rows, datasets = {}, [], {}
    for w in WORLDS:
        for s in seeds:
            log(f"[{w} seed {s}]")
            ds = simulate_world(WorldConfig.world(w, seed=s))
            r = run_pipeline(ds, cfg, log=lambda *a: None)
            runs[(w, s)] = r
            datasets[(w, s)] = ds
            rows.append(summarize(w, s, r))
    log("power curve ...")
    ds0 = datasets[("causal", seeds[0])]
    power_df, power_sum = power_curve(ds0, runs[("causal", seeds[0])]["signals"], cfg, n_seeds=n_power_seeds)

    summ = pd.DataFrame([{k: v for k, v in r.items() if k != "checks"} for r in rows])
    summ.to_csv(out / "results_by_world.csv", index=False)
    power_df.to_csv(out / "power_curve_runs.csv", index=False)
    checks = [dict(world=r["world"], seed=r["seed"], check=n, passed=p) for r in rows for n, p in r["checks"]]
    pd.DataFrame(checks).to_csv(out / "expectation_checks.csv", index=False)

    n_pass = sum(c["passed"] for c in checks)
    figs = dict(heat=fig_heatwave(ds0, runs[("causal", seeds[0])]["signals"]),
                pnl=fig_pnl(runs), perm=fig_perm(runs), power=fig_power(power_sum))

    main_cols = ["world", "seed", "naive_sharpe", "hedged_sharpe", "hedged_gross_sharpe", "hedged_alpha_t",
                 "active_days", "placebo_hedged_sharpe", "perm_p", "shuffle_p", "iv_t", "iv_F", "fund_t"]
    f2 = {c: "{:.2f}" for c in main_cols if c not in ("world", "seed", "active_days")}
    f2.update(perm_p="{:.3f}", shuffle_p="{:.3f}", iv_F="{:.0f}")
    truth_cols = ["world", "seed", "mapping_accuracy", "spike_recall_mean", "hawkes_alpha_mean",
                  "hawkes_beta_mean", "hawkes_c1_mean", "signal_truth_corr"]
    tf = {c: "{:.2f}" for c in truth_cols[2:]}
    check_df = pd.DataFrame(checks)
    check_df["passed"] = check_df["passed"].map({True: "✓ pass", False: "✗ fail"})
    piv = check_df.pivot_table(index=["world", "check"], columns="seed", values="passed", aggfunc="first").reset_index()
    piv.columns = [str(c) if not isinstance(c, str) else c for c in piv.columns]
    psum = power_sum.copy()
    for col in ("rejection_rate", "rejection_rate_gross"):
        psum[col] = (psum[col] * 100).map("{:.0f}%".format)
    hit = power_sum[power_sum["rejection_rate_gross"] >= 0.8]
    power_line = (f"Before costs, the design detects the effect in at least 80% of runs once investors capitalise about "
                  f"{int(hit['impact_multiple'].iloc[0])} days of a transitory shock."
                  if len(hit) else
                  f"Even at the largest effect tested ({int(power_sum['impact_multiple'].max())} days capitalised), "
                  f"the before-cost detection rate is only {power_sum['rejection_rate_gross'].max()*100:.0f}%.")
    m30 = power_sum.set_index("impact_multiple").reindex([30]).iloc[0]

    tc = runs[("causal", seeds[0])]["truth_checks"]
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Thermo-Arbitrage verification report</title>
<style>
body{{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;color:{INK};background:#f9f9f9;margin:0}}
main{{max-width:1040px;margin:0 auto;padding:32px 24px 64px;background:#fff}}
h1{{font-size:24px;margin:0 0 4px}} h2{{font-size:17px;margin:36px 0 8px}} p,li{{line-height:1.5;font-size:14px}}
.sub{{color:{INK2};font-size:14px}} img{{max-width:100%}}
table{{border-collapse:collapse;font-size:12px;margin:8px 0;width:100%}}
th,td{{padding:5px 8px;border-bottom:1px solid {GRID};text-align:right}} th{{color:{INK2};font-weight:600}}
td:first-child,th:first-child,td:nth-child(2),th:nth-child(2){{text-align:left}}
.note{{background:#f4f7fb;border-left:3px solid {BLUE};padding:10px 14px;font-size:13px}}
</style></head><body><main>
<h1>Thermo-Arbitrage: pipeline verification report</h1>
<div class="sub">Generated {time.strftime('%Y-%m-%d %H:%M')} · {len(seeds)} seeds × 3 worlds · runtime {time.time()-t0:.0f}s</div>
<p class="note"><b>All data in this report is synthetic.</b> The simulator plants a known truth, so we can check whether the
pipeline recovers what is really there and rejects what is not. It says nothing about whether the effect exists in real
markets. That needs real ERCOT/PJM, weather and equity data (see <code>thermoarb/loaders.py</code>).</p>

<h2>1. Did it work?</h2>
<p>{n_pass} of {len(checks)} pre-registered expectation checks passed.
{('Unit and integration tests: ' + pytest_summary + '.') if pytest_summary else ''}
In the <b>causal</b> world a real margin effect is planted; in the <b>spurious</b> world firms have no true exposure but heat
moves the energy sector (a confounder); in the <b>null</b> world margins are hit but returns ignore it.</p>
{_table(piv)}

<h2>2. Results by world and seed (out-of-sample year)</h2>
<p>Sharpe ratios are annualised, net of costs unless marked gross. Parameters (threshold, forward weight) are chosen on the
first year only. "Hedged" removes the book's rolling market and energy betas with factor portfolios.</p>
{_table(summ[main_cols], f2)}

<h2>3. Cumulative out-of-sample P&amp;L</h2>
<img src="data:image/png;base64,{figs['pnl']}">

<h2>4. Permutation test: is the timing real?</h2>
<p>The signal is shifted circularly in time 200 times, which keeps its distribution and autocorrelation but breaks its
link to returns.</p>
<img src="data:image/png;base64,{figs['perm']}">

<h2>5. Power and false-positive rate</h2>
<p>Returns redrawn 20 times per effect size from the same physical world (causal, seed {seeds[0]}), parameters re-selected
each time. At zero effect the rejection rate is the design's real false-positive rate. {power_line}</p>
<img src="data:image/png;base64,{figs['power']}">
{_table(psum, {'median_sharpe': '{:.2f}', 'median_alpha_t': '{:.2f}'})}

<h2>6. Does each stage recover the planted physics?</h2>
<p>True Hawkes parameters: branching ratio α = {tc['hawkes_alpha_true']}, decay β = {tc['hawkes_beta_true']}/h,
heat sensitivity c₁ = {tc['hawkes_c1_true']}. Estimates are node averages.</p>
{_table(summ[truth_cols], tf)}
<img src="data:image/png;base64,{figs['heat']}">

<h2>7. Known limitations</h2>
<ul>
<li>The estimated decay β is biased low ({tc['hawkes_beta_mean']:.2f} vs {tc['hawkes_beta_true']}) because spikes are
timestamped to 5-minute bins and {100*(1-tc['spike_recall_mean']):.0f}% of spikes are missed (too small, or in the same bin as
another). Branching ratio ({tc['hawkes_alpha_mean']:.2f}) and heat sensitivity ({tc['hawkes_c1_mean']:.2f}) are closer to the truth.</li>
<li>The IV first stage is weak (F &lt; 10) when the selected signal uses only the realized component. Treat the IV as
supporting evidence, not the main test.</li>
<li>One out-of-sample year is a short test. {power_line} At the causal world's own effect size (30 days), the
after-cost alpha is significant in {m30['rejection_rate']*100:.0f}% of runs, so a single strong backtest, like the ones in
section 2, can be partly luck. More years, more firms, or intraday holding periods would raise power.</li>
<li>Congestion is modelled node by node (univariate Hawkes); spatial spill-overs between nodes are a natural extension
(multivariate Hawkes).</li>
</ul>
</main></body></html>"""
    (out / "report.html").write_text(html)
    meta = dict(n_checks=len(checks), n_passed=n_pass, seeds=list(seeds),
                power=power_sum.to_dict(orient="records"), runtime_s=time.time() - t0)
    (out / "summary.json").write_text(json.dumps(meta, indent=2, default=float))
    log(f"report written to {out/'report.html'} ({n_pass}/{len(checks)} checks passed)")
    return meta
