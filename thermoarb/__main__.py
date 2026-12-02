"""Command line.

  python -m thermoarb run --world causal --seed 7      one synthetic world, printed summary
  python -m thermoarb report --out out                 all worlds x seeds + power curve -> out/report.html
  python -m thermoarb real --data path/to/csvs         run the pipeline on real data (see loaders.py)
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


def main(argv=None):
    ap = argparse.ArgumentParser(prog="thermoarb")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--world", default="causal"); r.add_argument("--seed", type=int, default=7)
    rp = sub.add_parser("report"); rp.add_argument("--out", default="out")
    rp.add_argument("--seeds", default="7,11,13"); rp.add_argument("--power-seeds", type=int, default=20)
    rp.add_argument("--pytest-summary", default=None)
    rl = sub.add_parser("real"); rl.add_argument("--data", required=True)
    a = ap.parse_args(argv)

    if a.cmd == "run":
        from .simulate import simulate_world
        _print(run_pipeline(simulate_world(WorldConfig.world(a.world, seed=a.seed)), StrategyConfig()))
    elif a.cmd == "report":
        from .report import build_report
        build_report(a.out, tuple(int(s) for s in a.seeds.split(",")), a.power_seeds, a.pytest_summary)
    elif a.cmd == "real":
        from .loaders import load_directory
        _print(run_pipeline(load_directory(a.data), StrategyConfig()))


if __name__ == "__main__":
    main()
