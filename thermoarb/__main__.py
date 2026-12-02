"""Command line.

  python -m thermoarb run --world causal --seed 7      one synthetic world, printed summary
  python -m thermoarb report --out out                 all worlds x seeds + power curve -> out/report.html
  python -m thermoarb real --data path/to/csvs         run the pipeline on real data (see loaders.py)
  python -m thermoarb live --start 2024-01-01 --end 2025-11-30 --gridstatus-key KEY [--ercot-only]
  python -m thermoarb live --market nem --start 2024-01-01 --end 2025-11-30      Australia, no key
                                                       download real data, run everything, print the equation
"""
from __future__ import annotations

import argparse
import json

from .analysis import run_pipeline
from .config import StrategyConfig, WorldConfig


def _print(res):
    m = res["main"]
    print("selected params:", {k: round(v, 3) if isinstance(v, float) else v for k, v in m["params"].items()})
    for k in ("naive_oos", "hedged_oos", "hedged_gross_oos"):
        print(f"{k:18s}", {a: round(b, 3) for a, b in m[k].items()})
    if "causal" in res:
        c = res["causal"]
        print("fundamentals      ", c["fundamentals"])
        print("placebo hedged    ", {a: round(b, 3) for a, b in c["placebo"]["hedged"].items()})
        print("permutation p     ", round(c["permutation"]["p_value"], 3))
        print("facility shuffle p", round(c["facility_shuffle"]["p_value"], 3))
        print("iv                ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in c["iv"].items()})
    if "truth_checks" in res:
        print("truth checks      ", json.dumps(res["truth_checks"], indent=1, default=float))


def _print_equation(res, ds):
    from .model import equation_text, fit_equation, predict_latest
    eq = fit_equation(res, ds)
    print("\nprediction equation (fitted on training period):\n  " + equation_text(eq))
    print(f"  out-of-sample R2 {eq['oos_r2']*100:.2f}%, mean daily IC {eq['mean_ic']:.3f} (t {eq['ic_t']:.2f}), "
          f"top-decile sign hit rate {eq['hit_rate_top_decile']:.0%}")
    p = predict_latest(res, eq)
    print("\nnext-day expected abnormal return (bp):")
    print((p[["expected_abnormal_return", "low_90", "high_90"]] * 1e4).round(1).to_string())


def main(argv=None):
    ap = argparse.ArgumentParser(prog="thermoarb")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--world", default="causal"); r.add_argument("--seed", type=int, default=7)
    rp = sub.add_parser("report"); rp.add_argument("--out", default="out")
    rp.add_argument("--seeds", default="7,11,13"); rp.add_argument("--power-seeds", type=int, default=20)
    rp.add_argument("--pytest-summary", default=None)
    rl = sub.add_parser("real"); rl.add_argument("--data", required=True)
    lv = sub.add_parser("live"); lv.add_argument("--start", required=True); lv.add_argument("--end", required=True)
    lv.add_argument("--pjm-key", default=None); lv.add_argument("--cache", default="live_cache")
    lv.add_argument("--gridstatus-key", default=None)
    lv.add_argument("--source", default="auto", choices=["auto", "gridstatus_api", "gridstatus_lib", "aemo"])
    lv.add_argument("--market", default="us", choices=["us", "nem"])
    lv.add_argument("--ercot-only", action="store_true")
    a = ap.parse_args(argv)

    if a.cmd == "run":
        from .simulate import simulate_world
        ds = simulate_world(WorldConfig.world(a.world, seed=a.seed))
        res = run_pipeline(ds, StrategyConfig())
        _print(res)
        _print_equation(res, ds)
    elif a.cmd == "report":
        from .report import build_report
        build_report(a.out, tuple(int(s) for s in a.seeds.split(",")), a.power_seeds, a.pytest_summary)
    elif a.cmd == "real":
        from .loaders import load_directory
        ds = load_directory(a.data)
        res = run_pipeline(ds, StrategyConfig())
        _print(res)
        _print_equation(res, ds)
    elif a.cmd == "live":
        from .live import NEM_UNIVERSE_DIR, UNIVERSE_DIR, build_live_dataset
        nem = a.market == "nem"
        ds = build_live_dataset(a.start, a.end, universe_dir=NEM_UNIVERSE_DIR if nem else UNIVERSE_DIR,
                                cache_dir=a.cache, pjm_api_key=a.pjm_key, price_source=a.source,
                                gridstatus_api_key=a.gridstatus_key,
                                isos=None if nem else (("ERCOT",) if a.ercot_only else ("ERCOT", "PJM")))
        res = run_pipeline(ds, StrategyConfig())
        _print(res)
        _print_equation(res, ds)


if __name__ == "__main__":
    main()
