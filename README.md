# Thermo-Arbitrage

Does real-time grid congestion and wet-bulb heat stress predict short-horizon return gaps between merchant power
generators and energy-intensive companies? This repo has the full research pipeline. It also has a simulator that
plants a known answer, so we can check that the pipeline finds a real effect and rejects a fake one before it ever
touches real data.

## Quick start

```bash
pip install -r requirements.txt pytest
python -m pytest -q                                  # 41 tests, ~2 min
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

## The prediction equation

For firm *i* at the close of day *t* (`thermoarb/model.py`):

```
E[ r(i,t+1) - beta_i . f(t+1) ] = a + gR * FMSS_R(i,t) + gF * FMSS_F(i,t)

FMSS_R = 1e4/mcap * sum over facilities of  s * (1 - hedge) * sum over 5-min steps of (C - C_30day_avg) * dt
FMSS_F = 1e4/mcap * sum over facilities of  s * (1 - hedge) * E[spikes next 24h] * spike_area * effective MW
C      = generators: max(LMP - heat_rate * gas - VOM, 0) * MW        consumers: LMP * IT_MW * PUE(wet-bulb)
s      = +1 generator, -1 consumer;  f = (market, energy-sector) returns;  beta from the past 120 days
```

gR and gF are fitted on year 1 (pooled OLS, standard errors clustered by date) and scored out of sample by R²,
daily rank IC and sign hit rate. In the simulator the true gR is known: the fit recovers 18 bp per bp as
19.9 ± 1.9, 17.7 ± 3.7 and 24.1 ± 5.6 across three seeds, and about 0 in the null and spurious worlds.

## Real-world data

`thermoarb/live.py` downloads ERCOT and PJM prices (GridStatus.io API, or the open-source gridstatus library
straight from the ISOs), Open-Meteo weather, Henry Hub gas (FRED) and
Yahoo Finance prices for SPY, XLE and the companies in `thermoarb/data/real/`. Those are 9 listed firms
(Vistra, NRG, Talen, Constellation, Equinix, Digital Realty, Riot, Cipher, Steel Dynamics) with 16 facilities,
each assigned to an ERCOT hub or PJM zone.

```bash
python -m thermoarb live --start 2024-01-01 --end 2025-11-30 --gridstatus-key YOUR_KEY        # ERCOT + PJM
python -m thermoarb live --start 2024-01-01 --end 2025-11-30 --source gridstatus_lib --ercot-only   # no key
```

A free GridStatus.io key (gridstatus.io → Settings → API) covers both ISOs. Its free plan is about 500k rows a
month, and a 2-year run uses roughly 350k (ERCOT 15-minute plus PJM hourly). Save the downloaded data as a ZIP
from the app's Downloads tab and reuse it with "Upload real data". The direct route needs no key for ERCOT; PJM
then needs a Data Miner 2 key, which PJM approves manually. Facility locations are city-level and
hedge ratios are rough guesses. Edit the CSVs from company 10-Ks before drawing conclusions. The live fetchers
were tested against mocked responses only (the development box had no internet), so a first real run may
need small fixes if a provider has changed its format; errors name the step that failed.

## Australia (NEM)

`thermoarb/data/real_nem/` runs the same pipeline on Australia's National Electricity Market: 5-minute regional
prices from AEMO (free, no key), Open-Meteo weather, Yahoo prices for AGL, Origin, NextDC, Rio Tinto (smelters,
a large-cap control) and BlueScope, with the ASX 200 and ASX 200 Energy as factors. The clock is Sydney time so
the 16:00 window matches the ASX close. AEMO stamps are period-ending in AEST and are converted on load.
Each universe folder's `market.json` sets its clock, factor tickers and gas source.

```bash
python -m thermoarb live --market nem --start 2024-01-01 --end 2025-11-30
```

Testing the same equation in two markets with different rules (ERCOT and the NEM) is a much stronger check
than one market alone.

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
