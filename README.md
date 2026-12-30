# powercast

Probabilistic forecasts of German day-ahead electricity prices, made every morning before
the auction closes, scored against the real prices.

Every day the day-ahead auction for the German–Luxembourg bidding zone (DE-LU) closes at
12:00 Berlin time and fixes the electricity price of each interval of the next day, called
a market time unit (MTU): one hour before 1 October 2025, 15 minutes since then. This
project forecasts the full probability distribution of every one of those prices, using
only information that was public before the auction closed.

The project asks three questions, answered on a test period of almost six years
(January 2021 – October 2026) that no model or setting saw during development:

1. **Which forecasts are closest to the truth?** Scored with the continuous ranked
   probability score (CRPS) and checked for calibration: does an 80 % interval contain
   the real price 80 % of the time?
2. **Do complex models beat simple ones?** A naive rule, a linear benchmark and
   gradient-boosted trees against a distributional neural network and a pretrained
   time-series foundation model.
3. **Does a better forecast earn more money?** A simulated battery that trades on each
   forecast, profit in euros per year.

For readers new to electricity markets or to probabilistic forecasting,
[`docs/PRIMER.md`](docs/PRIMER.md) explains the data, the models and the questions from
the beginning, defining every term.

## Answers in short

1. **A pretrained foundation model, used without any training on this market, gives the
   best forecasts.** Chronos-2 has a CRPS of 15.4 €/MWh on the test period, 12 % below
   the best simple model (LEAR with quantile regression, 17.5 €/MWh), and has the lowest
   CRPS in every market period. In the year after its weights were published, which it
   cannot have seen, its lead over LEAR is smaller (5 %) but still significant.
2. **The distributional neural network does not beat the linear benchmark** on the test
   period (17.4 vs 17.5 €/MWh, Diebold–Mariano p = 0.4), although it did on validation.
   Gradient-boosted trees are the weakest learned model and badly overconfident.
3. **Mostly yes, but the link is loose.** A 1 MW / 2 MWh battery scheduled on
   Chronos-2 earns 6 700 €/MW/yr more than on the naive forecast (90.6 % of the
   perfect-foresight profit, against 81.7 %), and 2 000 €/MW/yr more than on LEAR. In
   the year after its release, the lead over LEAR (+330 €/MW/yr) is not significant, and
   a network with the same CRPS as LEAR earns 1 200 €/MW/yr more than LEAR. The schedule
   uses only the mean of each forecast distribution, so this tests the mean, not the
   spread.

## The forecast

For delivery day D the forecast uses only information published by **11:00 Berlin time
on day D−1**, an hour before the auction closes at 12:00; the daily job starts from 10:15
and records the actual time each forecast was made. For every market time unit (MTU: an
hour before October 2025, a quarter-hour since) of D it gives the quantiles of the price
at the 99 levels τ = 0.01, 0.02, …, 0.99 (all 99 in the `.npz` files; the `.csv` files
show nine of them).
The published forecast is that of Chronos-2 (M4), the best model on the test period;
the naive forecast (M0), LEAR-QRA (M1) and, from 3 Dec 2026, the recalibrated
Chronos-2 (R-M4) run alongside for comparison.
A new forecast is published every morning by a scheduled GitHub Actions job
(`.github/workflows/daily.yml`) in [`forecasts/live/`](forecasts/live/), together with
the running score of all past live forecasts against the real prices (`track_record.csv`).
GitHub starts scheduled triggers late, by anything from minutes to 11 hours, so the
triggers are spread over the whole day, one every two hours. A run that starts within 8 h
before 10:15 Berlin either waits until 10:15 and forecasts, or, if that is too far off,
sleeps and starts a fresh run of the job, which decides again; a run outside that window
stops at once, so no runner waits all day (`scripts/gate.py`). Every forecast records
when it was made,
whether that was after the 12:00 auction (`late`), and where it ran (`runner`: GitHub
Actions, or `local` for a fallback run by hand). The forecasts for 24–27 Nov 2026 were
made by the local fallback, all before the auction; from 28 Nov the GitHub job makes
them (`runner` in `track_record.csv`; files from before 27 Nov have no `runner` field
and count as local).

## Data

| Series | Source | Resolution | Period |
|---|---|---|---|
| Day-ahead price DE-LU (DE-AT-LU before Oct 2018) | SMARD | 60 min, 15 min from Oct 2025 | Jan 2015 – today |
| Grid operators' day-ahead forecasts of load, wind onshore, wind offshore, solar | SMARD | 15 min | Jan 2015 – today |
| Measured load, wind, solar (cross-check only) | SMARD, Energy-Charts | 15 min | Jan 2015 – today |

SMARD and Energy-Charts agree exactly on all 134 163 common price timestamps; prices
missing on SMARD (20–21 Nov 2026) are taken from Energy-Charts and marked. Raw files are
kept as dated, unmodified copies. Daylight-saving days (23 and 25 hours), gaps and
duplicates are checked automatically (`results/data_checks/`).

No free, reusable daily source of gas or CO₂ prices was found, so the models do not use
fuel prices (see `docs/DECISIONS.md`, D2.4).

## No look-ahead

A backtest is only honest if every model sees exactly what was public at the issue
time. Each input has a publication rule, measured by polling both sources every five
minutes on 23 Nov 2026 (`scripts/probe_publication_times.py`):

| Input | Public at |
|---|---|
| Price of day D | D−1, ≈ 12:45 (after the auction) |
| Load forecast for D | D−1, before 10:15 |
| Wind and solar forecasts for D | D−1, **after 12:00** (not yet public at the auction) |
| Measured values | ≈ 2 h after the interval ends |

So the models use the load forecast for D but the wind and solar forecasts only for D−1
and D−2. Many published benchmarks use the wind and solar forecasts for D; on SMARD these
appear only after the auction, so a model using them could not be run in real time.

`powercast.nopeek.assert_no_peeking` enforces the rules: it replaces every value
published after the issue time with random noise and fails if the model's inputs change.
It runs before every training and forecasting run, on the exact data handed to the
model.

## Method

| ID | Model | Class |
|---|---|---|
| M0 | Naive: price of the same hour one week earlier, plus the empirical quantiles of this rule's errors over the last 364 days | simple |
| M1 | LEAR-QRA: LASSO-estimated (L1-penalised) autoregressive models (Lago et al. 2021) on 4 training windows, combined by quantile regression averaging, QRA (Nowotarski & Weron 2015) | simple |
| M2 | LightGBM gradient-boosted trees with quantile loss | simple |
| M3 | Distributional neural network (Marcjasz et al. 2023), normal and Johnson's SU outputs, 5 random seeds | complex |
| M4 | Chronos-2, a pretrained time-series foundation model, used without retraining | complex |

All models forecast the 24 hourly prices of D. From October 2025 the 96 quarter-hour
prices are obtained by one shared layer that adds the within-hour pattern, predicted from
the within-hour shape of the forecast residual load (load − wind − solar), so model
differences after October 2025 come from the hourly forecasts.

The full evaluation protocol was written before any model was trained:
[`docs/EVALUATION_PLAN.md`](docs/EVALUATION_PLAN.md). In short:

- **Periods:** training from 2015; validation 2019–2020 (all tuning and choices);
  test 2021-01-01 – 2026-10-31, run once with frozen settings, split into four market
  periods: R0 before the gas crisis, R1 gas crisis (Sep 2021 – Dec 2022), R2 after the
  crisis, R3 quarter-hour prices (from Oct 2025).
- **Rolling forward as in real use:** each day is forecast from data before it; models
  are refitted daily (M0, M1) or weekly (M2, M3).
- **Scores:** CRPS, twice the mean pinball loss over the 99 quantile levels, in €/MWh (for a
  point forecast it equals the absolute error); MAE (mean absolute error) of the median;
  coverage of the central 50, 80, 90 and 98 % intervals; PIT (probability integral
  transform) histograms (the rank of the real price within the forecast distribution,
  flat if calibrated). Spikes and negative prices are
  kept and also scored separately.
- **Error bars:** 95 % intervals from a moving-block bootstrap over days (14-day
  blocks); Diebold–Mariano tests before claiming that one model beats another. Both
  are probably somewhat optimistic (see "What did not work, and limits").
- **Battery:** 1 MW / 2 MWh, 90 % round-trip efficiency, at most one cycle per day,
  scheduled by a linear programme on the forecast mean price and paid the real prices.

Every design choice, with the options considered and the evidence, is in
[`docs/DECISIONS.md`](docs/DECISIONS.md); the lab notebook is [`docs/LOG.md`](docs/LOG.md).

## Results

Test period 2021-01-01 – 2026-10-31 (2 130 days, 79 635 prices), run once with settings
frozen on validation. Intervals are 95 % moving-block bootstrap intervals over days. All
tables are produced by `scripts/report.py` from `results/` (full version:
[`results/report_test.md`](results/report_test.md)). Results not shown here are saved
there too: CRPS intervals with 7- and 28-day bootstrap blocks and scores by hour
([`results/evaluation/test.json`](results/evaluation/test.json)), battery profit by market
period ([`results/battery/test.json`](results/battery/test.json)), and the seed spread of
the networks, the memorisation check, Diebold–Mariano tests with 14 and 28 lags, and the
battery profit after the Chronos-2 release
([`results/evaluation/robustness_test.json`](results/evaluation/robustness_test.json)).

**Terms.** *CRPS* (continuous ranked probability score): twice the mean pinball loss over the
99 quantiles, in €/MWh; it rewards forecasts that are both sharp and correct, and equals
the absolute error for a point forecast. *Coverage*: the share of real prices inside
the central 50, 80, 90 or 98 % interval of the forecast (calibrated: the nominal level). *Diebold–Mariano test*:
a paired test on the daily score differences of two models.

| Model | CRPS (€/MWh) | MAE of median (€/MWh) | Coverage 50 / 80 / 90 / 98 % |
|---|---|---|---|
| M0 naive | 33.93 [30.08, 37.62] | 43.46 [38.50, 48.30] | 46.5 / 75.3 / 85.8 / 95.3 |
| M1 LEAR-QRA | 17.49 [15.91, 19.00] | 23.26 [21.18, 25.24] | 47.9 / 76.6 / 86.5 / 95.4 |
| M2 LightGBM | 19.44 [17.32, 21.60] | 25.69 [22.96, 28.38] | 39.4 / 66.2 / 76.9 / 91.3 |
| M3 network, normal | 17.43 [15.61, 19.24] | 23.64 [21.09, 26.21] | 54.4 / 82.9 / 90.6 / 96.6 |
| M3 network, JSU | 17.42 [15.60, 19.20] | 23.36 [20.89, 25.76] | 50.6 / 80.2 / 89.8 / 97.6 |
| **M4 Chronos-2** | **15.42** [14.05, 16.75] | **20.99** [19.11, 22.84] | 48.1 / 78.3 / 89.2 / 97.9 |

The intervals of different models overlap because all models share the same hard days
(the 2022 gas crisis dominates). The paired Diebold–Mariano test removes that shared
variation: M4 beats every other model (p < 0.001); M1 and both M3 are indistinguishable
(p ≥ 0.37); all beat M0 (p < 0.001).

![CRPS by market period](figures/test_crps_by_period.png)

| Model | R0 Jan–Aug 2021 | R1 gas crisis Sep 2021–Dec 2022 | R2 2023–Sep 2025 | R3 15-min, Oct 2025–Oct 2026 |
|---|---|---|---|---|
| M0 | 12.51 [10.60, 14.33] | 62.38 [52.71, 72.88] | 26.19 [23.87, 28.59] | 31.69 [26.45, 34.92] |
| M1 | 6.71 [5.78, 7.82] | 30.50 [27.88, 33.95] | 13.98 [12.91, 14.97] | 16.98 [14.71, 18.63] |
| M2 | 7.66 [6.62, 8.83] | 35.63 [30.94, 41.77] | 14.57 [13.44, 15.59] | 19.12 [16.24, 21.11] |
| M3 normal | 6.74 [5.80, 7.79] | 32.32 [28.57, 37.03] | 13.06 [12.00, 14.02] | 16.75 [14.44, 18.47] |
| M3 JSU | 6.87 [5.88, 8.16] | 32.14 [28.58, 36.56] | 13.14 [12.08, 14.14] | 16.62 [14.30, 18.22] |
| M4 | **5.90** [5.13, 6.73] | **25.59** [23.30, 28.65] | **12.55** [11.55, 13.55] | **16.03** [14.13, 17.70] |

The network beats LEAR after the crisis (R2, p < 0.001) but loses during it (R1,
p = 0.03 for JSU). A plausible reason, not tested here: the network is refitted weekly
on three years dominated by calm prices, while LEAR is refitted daily and includes a
short 56-day window that follows a new price level quickly.

**Seeds.** Each network is an average over five random seeds. A single seed is clearly
worse: CRPS 17.99 ± 0.12 €/MWh (normal) and 17.61 ± 0.09 (JSU), mean ± standard deviation
over the seeds, against 17.43 and 17.42 for the averages; a single seed scores worse
than LEAR (17.49). The seed-to-seed spread is small compared with the gap to Chronos-2.

**Calibration.** Only the JSU network is consistent with calibration at 80 %: its 80 %
interval holds 80.2 % [78.9, 81.6] of the real prices. Chronos-2 is slightly
overconfident (78.3 % [77.2, 79.3]), the naive and LEAR forecasts more so (75.3 % and
76.6 %), and LightGBM's intervals are much too narrow (66.2 %). The network with a normal
distribution is too wide (82.9 %).

![Coverage](figures/test_coverage.png)
![PIT histograms](figures/test_pit.png)

The PIT histogram is the distribution of the forecast's cumulative probability at the
real price: flat if calibrated; peaks at both ends mean too-narrow intervals (M2);
a hump off the centre means biased forecasts (M3 normal: its hump near 0.7 means the
real price tends to lie above the forecast median, so the forecasts are too low).

**Spikes and negative prices** are kept in every score and scored separately: on the
prices above the previous year's 99th percentile, the 80 % interval of the best models
holds only 51–60 % of them; LightGBM's holds 13 %. Details in `results/report_test.md`.

**Time of day.** All models are worst in the evening peak (19:00) and best at night.

![CRPS by hour](figures/test_crps_by_hour.png)

**Battery.** A 1 MW / 2 MWh battery (90 % round-trip efficiency, one cycle per day)
is scheduled each day by a linear programme on the forecast mean price and paid the
real prices. The profit is linear in the prices, so a schedule that maximises the
expected profit needs only the mean of the forecast distribution: this test measures
how good the forecast mean is, not how good its spread is. (Bids that depend on the
price, which the auction allows, could use the spread; they are not simulated.) Perfect foresight earns 75 547 [69 762, 81 821] €/MW/yr; the naive forecast
61 709 [56 277, 67 676].

![Battery profit](figures/test_battery.png)

| Schedule from | Profit above naive (€/MW/yr) | Share of perfect foresight |
|---|---|---|
| M1 LEAR-QRA | +4 722 [+3 894, +5 470] | 87.9 % |
| M2 LightGBM | +2 429 [+1 161, +3 474] | 84.9 % |
| M3 network, normal | +5 296 [+4 381, +6 167] | 88.7 % |
| M3 network, JSU | +5 894 [+4 998, +6 698] | 89.5 % |
| **M4 Chronos-2** | **+6 725** [+5 873, +7 561] | **90.6 %** |

A lower CRPS goes with more profit only loosely. The JSU network has the same CRPS as
LEAR but earns 1 172 [631, 1 720] €/MW/yr more (p < 0.001): CRPS scores the whole
distribution in every slot, while the profit depends only on the forecast mean prices
of each day relative to each other. Chronos-2 earns 2 003 [1 448, 2 643] €/MW/yr more
than LEAR (Diebold–Mariano p = 2.5 × 10⁻¹² on daily profits), but in the year after its
release only 327 [−282, 847] (p = 0.13), and 380 [−157, 837] less than the JSU network
(not significant). Its profit advantage therefore rests on 2021 – Oct 2025.

**Could Chronos-2 have memorised the prices?** Its pretraining data are not fully known.
The weights used are byte-identical to the first published version (30 Oct 2025). On
the 365 days from 1 Nov 2025, which it cannot have seen, it still beats LEAR
(CRPS 16.07 [13.98, 18.00] vs 16.97 [14.53, 18.90] €/MWh, p = 0.003). It also beats both
networks with the planned 7 lags (p = 0.02 and 0.05), but against the JSU network not
with 14 or 28 lags (p = 0.07, 0.10). Memorisation would show as a fall in its lead where its pretraining data end.

| Period | Lead of Chronos-2 over LEAR (CRPS) |
|---|---|
| 2021 / 2022 / 2023 | 12 % / 17 % / 16 % |
| 2024 | 8 % [4, 11] |
| Jan–Sep 2025 | 5.3 % [0.8, 7.3] |
| 365 days after the release | 5.3 % [0.8, 7.8] |

There is no fall at the release date. If the pretraining data run up to the release,
this argues against memorisation. If they end earlier (not known), the fall from 2023 to
2024 could come from a calmer market or from the end of the data; the two cannot be told
apart here.

**Combining and recalibrating: a second look.** Two ideas were tried after the test
period had been scored, with every choice fixed in advance on validation
([plan, section 9](docs/EVALUATION_PLAN.md)). Their test scores are a second look at
the test period.

- *Averaging several models' quantiles* (C*: the two networks and Chronos-2, the best of
  26 combinations on validation, 3 % better than the best single model there) is
  **worse** than Chronos-2 alone on the test period: 15.94 [14.37, 17.45] vs 15.42 €/MWh,
  a difference of 0.52 [0.15, 0.93]. It loses in the gas crisis, where the networks are
  weak, and is level after it.
- *Recalibration* (each day, the forecast's quantile levels are remapped so that the
  past 365 days' real prices would have been calibrated) makes every model's 80 %
  interval hold 79–80 % of the prices. For Chronos-2 it leaves the CRPS unchanged
  (difference −0.006 [−0.065, 0.046] €/MWh) and brings the 80 % coverage from 78.3 % to
  80.1 % [79.1, 81.1]. On validation it raised the CRPS slightly, so by the rule fixed in
  advance it was not chosen.

The published forecast therefore stays Chronos-2 (D10.3); neither idea changes the
battery profit measurably. From 3 Dec 2026 the recalibrated Chronos-2 (R-M4) runs
alongside in the daily job and is scored in the track record (D10.4).

## What did not work, and limits

- **The neural network's tails explode.** Prices are modelled after the transform
  asinh((p − median)/MAD), with MAD the median absolute deviation; far-tail quantiles of
  the network, mapped back with sinh, reached ±∞ on some days. All forecasts are therefore clipped to the auction's price
  limits (−500 and 3 000 / 4 000 €/MWh), a change made before any test score was seen
  and recorded in the evaluation plan. It touches 0.1 % of the JSU network's quantiles.
- **The network's validation advantage did not hold** on the test period: on 2019–2020 it
  beat LEAR clearly (p < 0.001); on 2021–2026 it does not. Choosing among models on two
  calm years did not predict their ranking in a crisis.
- **LightGBM is overconfident.** Quantile models fitted separately per level give
  intervals that are much too narrow (80 % interval: 66 %). Recalibration, added later as
  a second look, brings it to 79 % and lowers its CRPS from 19.44 to 19.03 €/MWh.
- **Combining models did not help.** The combination that was best on validation
  lost to Chronos-2 alone on the test period, as the network's validation advantage did.
- **Wind and solar forecasts for the target day are not usable.** They are published
  around 18:00 on the day before, after the auction, so the models see them only up to
  the day before. Published benchmarks that use them are not comparable.
- **No fuel prices.** No free, reusable daily gas or CO₂ price source was found.
- **The error bars are probably too small.** The bootstrap intervals widen with the
  block length (LEAR's CRPS interval is 2.4, 3.1 and 4.2 €/MWh wide for 7-, 14- and
  28-day blocks), so days are correlated over more than two weeks. The Diebold–Mariano
  p-values (7 lags, as planned) grow with 14 and 28 lags. Chronos-2 against LEAR stays
  significant (after the release p = 0.003, 0.007, 0.016), but Chronos-2 against the
  networks, after the release and in R3, rises from 0.02–0.05 (7 lags) to 0.06–0.10
  (28 lags).
- **The battery tests only the forecast mean.** Whether a better-calibrated distribution
  earns more (for example with a risk-averse trader) is not tested.
- **Publication time of the load forecast.** The backtest assumes the load forecast for
  day D was always public by 11:00 on D−1. This was checked on only two days, in
  November 2026 (10:10 and 10:30); earlier publication times are not recorded.
- **Compute.** Everything ran on CPUs (the GPUs were busy with other work); tuning,
  validation and test runs took about one day on 20 cores.

## Reproduce

Requires Python ≥ 3.12. About 0.2 GB of data; the full backtest takes roughly a day on
20 CPU cores.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,deep]"
pytest

S=2026-11-23                                    # snapshot date (dated raw copies)
python scripts/download_smard.py --date $S
python scripts/download_energycharts.py --date $S
python scripts/build_dataset.py --snapshot $S --ec $S
python scripts/crosscheck_sources.py --smard $S --ec $S

# validation (2019-2020): tuning and choices
python scripts/run_naive.py --snapshot $S --start 2019-01-01 --end 2020-12-31 --window 364
python scripts/run_lear.py  --snapshot $S --start 2018-01-01 --end 2020-12-31
python scripts/run_qra.py   --snapshot $S --points data/forecasts/lear_points/${S}_2018-01-01_2020-12-31.parquet \
                            --window 364 --start 2019-01-01 --end 2020-12-31
python scripts/tune_gbt.py  --snapshot $S
python scripts/tune_ddnn.py --snapshot $S --dist normal      # and --dist jsu
V="--snapshot $S --start 2019-01-01 --end 2020-12-31"
python scripts/run_model.py --model gbt  --config results/tuning/gbt_final.json $V
python scripts/run_model.py --model ddnn --config results/tuning/ddnn_normal_final.json \
                            --seeds 0 1 2 3 4 $V            # and ddnn_jsu_final.json
python scripts/ensemble_seeds.py --snapshot $S --out data/forecasts/ddnn/normal_ens_2019-01-01_2020-12-31.npz \
                            data/forecasts/ddnn/normal_seed{0,1,2,3,4}_2019-01-01_2020-12-31.npz
python scripts/run_model.py --model chronos --variant covariates $V

# test (2021-01-01 - 2026-10-31): the same model commands with these dates; M1 needs the
# LEAR forecasts of 2020 for its first QRA window, so both LEAR files are passed
T="--snapshot $S --start 2021-01-01 --end 2026-10-31"
python scripts/run_naive.py $T --window 364
python scripts/run_lear.py  $T
python scripts/run_qra.py   $T --window 364 --points \
    data/forecasts/lear_points/${S}_2018-01-01_2020-12-31.parquet \
    data/forecasts/lear_points/${S}_2021-01-01_2026-10-31.parquet
python scripts/run_model.py --model gbt  --config results/tuning/gbt_final.json $T
python scripts/run_model.py --model ddnn --config results/tuning/ddnn_normal_final.json --seeds 0 1 2 3 4 $T
python scripts/ensemble_seeds.py ...                        # as above, test files
python scripts/run_model.py --model chronos --variant covariates $T
# then scoring, once (each model as NAME=path to its forecast file)
python scripts/evaluate_models.py --snapshot $S --period test --forecast M0=... --forecast M4=...
python scripts/run_battery.py     --snapshot $S --period test --forecast M0=... --forecast M4=...
python scripts/robustness.py      --snapshot $S
python scripts/make_figures.py --period test
python scripts/report.py --period test
# second look (plan section 9): combination and recalibration
python scripts/postprocess.py make --snapshot $S
# each new forecast as NAME=data/forecasts/post/NAME_2021-01-01_2026-10-31.npz,
# for example Cstar, R-Cstar, R-M4, and the original M4 for comparison
python scripts/evaluate_models.py --snapshot $S --period test --tag _post --forecast M4=... --forecast Cstar=...
python scripts/run_battery.py     --snapshot $S --period test --tag _post --forecast M0=... --forecast Cstar=...
python scripts/postprocess.py tests --snapshot $S
```

The exact commands, run times and outputs of every step are in `docs/LOG.md`.

## Repository layout

```
src/powercast/   library: data, publication rules and no-look-ahead check, features,
                 models, scores, statistics, battery
scripts/         command-line entry points (download, train, evaluate, daily run)
tests/           automated tests
results/         saved scores, tuning results and data checks; every number here comes from them
figures/         plots made from results/ by scripts/make_figures.py
forecasts/live/  the daily forecasts and their track record
docs/            explainer, evaluation plan, decisions, lab notebook
data/            downloaded data and backtest forecasts (not in git; re-created by scripts/)
```

## Data sources and credits

All data are free and openly licensed.

| Source | Data used | Licence | Credit |
|---|---|---|---|
| [SMARD](https://www.smard.de) (Bundesnetzagentur) | Day-ahead prices; load, wind and solar forecasts and measured values | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Bundesnetzagentur \| SMARD.de |
| [Energy-Charts](https://www.energy-charts.info) (Fraunhofer ISE) | Cross-check of SMARD; prices missing on SMARD | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Energy-Charts.info |

Pretrained model: [Chronos-2](https://huggingface.co/amazon/chronos-2) (Amazon, Apache 2.0).

## Licence

MIT, see [LICENSE](LICENSE).
