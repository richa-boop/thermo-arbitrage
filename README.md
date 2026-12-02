# Thermo-Arbitrage

Does real-time grid congestion and wet-bulb heat stress predict short-horizon return gaps between merchant power
generators and energy-intensive companies? This repo has the full research pipeline. It also has a simulator that
plants a known answer, so we can check that the pipeline finds a real effect and rejects a fake one before it ever
touches real data.

## Quick start

```bash
pip install -r requirements.txt pytest
python -m pytest -q                                  # 25 tests, ~35 s
python -m thermoarb run --world causal --seed 7      # one synthetic world (~5 s)
python -m thermoarb report --out out                 # 3 worlds x 3 seeds + power curve -> out/report.html (~2 min)
python -m thermoarb real --data path/to/csvs         # your own data, schema in thermoarb/loaders.py
streamlit run app.py                                 # web app; deploy steps in DEPLOY.md
```

## Pipeline

| Step | Module | What it does |
|---|---|---|
| 1 | `geo.py` | Maps each facility to its nearest pricing node (haversine distance) |
| 2 | `weather.py` | Stull (2011) wet-bulb; season x hour climatology fitted on the training year only; PUE models (evaporative cooling follows wet-bulb, dry cooling follows dry-bulb) |
| 3 | `events.py` | Flags congestion-spike starts as 5-minute LMP jumps, so stacked spikes are still caught |
| 4 | `hawkes.py` | Exponential-kernel Hawkes process with a heat-driven baseline: Ogata simulation, exact MLE, Hessian standard errors, 24h expected spike count |
| 5 | `fmss.py` | Facility Margin Shock Score: $ deviation of energy margin from its 30-day run-rate x (1 - hedge), plus a Hawkes-forward term, in bps of market cap |
| 6 | `backtest.py` | Trades at the close on day t, holds to day t+1. Long-short, ADV caps, spread + commission costs, rolling market and energy betas hedged with factor portfolios |
| 7 | `causal.py` | Fundamentals link, placebo firms, circular-shift permutation, facility-shuffle, and 2SLS with weather as the instrument |
| 8 | `power.py` | Redraws returns at different true effect sizes to measure power and the real false-positive rate |

Threshold and forward weight are chosen on year 1. Every reported number is from year 2.

## Synthetic worlds

The physical layer (weather -> wet-bulb -> Hawkes spikes -> LMP -> facility margins) is the same in every world.
Only the way returns respond changes:

* **causal**: firms are really exposed and the market under-reacts (60% of the move comes the next day).
* **spurious**: firms have no real exposure, but heat drives the energy sector. Unhedged backtests can look profitable.
* **null**: margins are really hit, but returns ignore it.

## What the verification shows

See `out/report.html`. In short: the pipeline recovers the planted physics. It separates causal from spurious from
null on every pre-registered check, and its false-positive rate at zero effect is at or below nominal. The power
curve is the sobering part: with one out-of-sample year, the effect has to be large before it is reliably detectable.

## Limits

All results here are synthetic. Whether the effect exists in real markets needs real ERCOT/PJM LMPs, station weather,
facility locations, hedge disclosures and equity returns. Hedge ratios and facility sites are the hardest inputs to
get, and the simulator shows that errors in them weaken the signal.
