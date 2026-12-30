# powercast in three pages

A short, up-to-date companion to [PRIMER.md](PRIMER.md), the long version. Each technical
word is in **bold** where it is explained. Numbers are from the saved results and the live
track record up to 3 December 2026.

## 1. The problem

Tomorrow's electricity is sold in the **day-ahead auction**. It closes at 12:00 (Berlin)
and fixes one price per time slot of the **delivery day D**. There were 24 hourly prices
per day until September 2025 and there are 96 quarter-hour prices since October 2025. A
slot is called an **MTU** (market time unit). Prices are in €/MWh (100 €/MWh is
10 ct/kWh) and range from −500 to several hundred.

Plants run from cheapest to dearest: wind and solar, then coal, then gas. The last plant
needed sets the price for everyone. So the main driver is the **residual load**:
consumption minus wind minus solar. High residual load gives **spikes**. A surplus of
wind and sun gives **negative prices**.

The goal is to forecast, before 12:00, the **probability distribution** of each of
tomorrow's prices. The forecast consists of 99 **quantiles**: the τ-quantile is the price
that the real price stays below with probability τ (τ = 0.01 … 0.99). τ = 0.5 is the
**median**. The 0.1 to 0.9 range is the **80 % prediction interval**, which should hold
the real price 80 % of the time. A user (a factory, a battery, a buyer) needs to know how
sure the forecast is, and how likely a spike is.

## 2. Data, and no peeking

- **Sources:** SMARD (Federal Network Agency) and Energy-Charts (Fraunhofer ISE),
  2015 to today. Both are free under CC BY 4.0, and they agree on all 134 163 shared
  prices.
- **Inputs:** past prices, and the grid operators' **day-ahead forecasts** of load, wind
  and solar. Measured values for D are never used, since nobody knows them in advance.
- **No peeking** (no **look-ahead leakage**): only data public at the **issue time**,
  11:00 on D−1, may be used.
  - I measured the publication times. The wind and solar forecasts for D appear at about
    18:00, after the auction, so only those of D−1 and D−2 may be used. Many studies
    use the D values anyway.
  - An automated check replaces everything published after 11:00 with noise and fails
    if a model's input changes.
- **Not used:** gas and CO₂ prices. No free source with a reusable licence was found.

## 3. The models

**Training** means fitting free parameters to past data, as in a least-squares fit.
**Rolling forward** means that to forecast day D, a model is trained only on days before
D, then moves on to D+1. This replays real use, and is called a **backtest**. Every model
forecasts 24 hourly prices; one shared step splits them into quarter-hours.

| Model | What it is | Input | Output |
|---|---|---|---|
| **M0** naive | last week's price, same hour, plus the spread of this rule's past errors | prices, last 364 days | 99 quantiles per hour |
| **M1** LEAR-QRA | linear regression with LASSO (4 training windows), then quantile regression on the 4 forecasts | 199-number vector | 99 quantiles per hour |
| **M2** LightGBM | gradient-boosted trees, one per quantile level | 199 numbers + hour + month | 23 quantiles, interpolated to 99 |
| **M3** network | network that outputs a distribution (normal or Johnson's SU), 5 seeds averaged | 199 numbers | distribution parameters, turned into 99 quantiles |
| **M4** Chronos-2 | pretrained foundation model, used as is | last 8 192 hourly prices; load forecast (past and D); wind+solar forecast (past only) | 21 quantiles, interpolated to 99 |

**The 199-number vector** for day D contains:

- the hourly prices of D−1, D−2, D−3 and D−7 (96 numbers);
- the load forecast for D and D−1 (48);
- the wind+solar forecast for D−1 and D−2 (48);
- the weekday (7).

**Terms in the table:**

- **LASSO**: least squares plus a penalty on the sum of |coefficients|. It sets most
  coefficients to zero, so it selects the inputs that matter.
- **Quantile regression**: fits the τ-quantile instead of the mean. It minimises the
  **pinball loss**, τ·(y − q) if the real price y is above the prediction q, else
  (1 − τ)·(q − y). This is an asymmetric absolute error.
- **Gradient boosting**: a sum of many small decision trees. Each new tree corrects the
  current errors in the direction that lowers the loss, like gradient descent.
- **Distributional network**: trained by maximum likelihood. **Johnson's SU** is a
  normal variable pushed through sinh, which makes it skewed and heavy-tailed.
- **asinh transform**: M1–M3 learn on asinh(scaled price). It is linear near 0,
  logarithmic far out, and accepts negative prices. Quantiles map back exactly.
- **Foundation model, zero-shot**: Chronos-2 (Amazon, October 2025, 120 M parameters)
  was trained by its authors on a huge set of time series of all kinds. **Zero-shot**
  means we do no training at all.
  - Its weights are unchanged and pinned to the published release.
  - Our only choices were its inputs (the load and wind/solar forecasts were chosen
    over prices only, on validation) and the post-processing shared by every model.
  - A **covariate** is an extra input series that drives the target. Load for D is a
    **known-future covariate**; wind+solar is **past-only**.

## 4. Scoring, fairly

- **CRPS** (continuous ranked probability score), in €/MWh, lower is better. It equals
  twice the mean pinball loss over the 99 quantiles. For a single number it reduces to
  the absolute error. It rewards being centred on the truth and also narrow.
- **Calibration**: the 80 % interval should hold about 80 % of real prices; that share
  is the **coverage**. The **PIT** is where the real price fell within the forecast
  distribution, from 0 to 1. Its histogram is flat if the forecast is calibrated and
  U-shaped if the forecast is **overconfident** (intervals too narrow).
- **Periods:**
  - 2015–2018 is used for training only.
  - **Validation** 2019–2020 is where every choice was made.
  - **Test** 2021 – Oct 2026 (2 130 days) was run once, with all choices frozen, as in
    a blind analysis. The plan was written before any model was trained.
  - The test is also split into **market periods**: before the gas crisis, the
    2021–22 crisis, after it, and the quarter-hour era.
- **Error bars** come from a **moving-block bootstrap**: resample 14-day blocks, since
  neighbouring days are correlated, 2 000 times, and quote the middle 95 %.
- **Diebold–Mariano test**: a paired test on the daily CRPS difference between two
  models, which removes the hard days they share. It is like a paired t-test with a
  correlation-aware variance. A win needs p < 0.05 after the **Holm** correction for
  several comparisons.

## 5. Results (test period)

| Model | CRPS €/MWh [95 %] | 80 % interval held |
|---|---|---|
| M0 naive | 33.9 [30.1, 37.6] | 75 % |
| M1 LEAR-QRA | 17.5 [15.9, 19.0] | 77 % |
| M2 LightGBM | 19.4 [17.3, 21.6] | 66 % |
| M3 network, normal / JSU | 17.4 [15.6, 19.2] | 83 % / 80 % |
| **M4 Chronos-2** | **15.4** [14.1, 16.8] | 78 % |

- **Best:** Chronos-2 is 12 % below LEAR-QRA (p < 0.001) and has the lowest CRPS in
  every market period.
- **Complex vs simple:** a split answer. The foundation model wins. The purpose-built
  network does **not** beat LEAR-QRA on test (p ≈ 0.4), although it did on validation.
- **Memorisation check:** Chronos-2 might have seen German prices during pretraining. On
  the 365 days after its release it still beats LEAR-QRA, 16.1 vs 17.0 (p = 0.003), but
  by 5 % instead of 12 %.
  - Memorisation would show as a drop in the lead at the end of the pretraining data.
    There is none at the release: the lead was 16 % in 2023, 8 % in 2024, 5.3 % in
    Jan–Sep 2025 and 5.3 % after the release.
  - If the pretraining data end earlier (not known), the drop after 2023 could be the
    calmer market or the end of the data.
- **Money:** a simulated 1 MW / 2 MWh battery plans each day by **linear programming**
  (exact optimisation of a linear profit under linear limits) at the forecast prices.
  It is then paid the real prices.
  - Profit is linear in price, so the battery needs only each forecast's **mean**.
  - Per MW per year: perfect foresight earns 75 500 €, naive 61 700 €.
  - Chronos-2 earns 6 700 [5 900, 7 600] € more than naive, which is 90.6 % of
    perfect, and 2 000 [1 400, 2 600] € more than LEAR-QRA.
  - But in the year after its release, its lead over LEAR-QRA is only 300
    [−300, 800] €, not significant.
  - Lower CRPS goes with more profit only loosely: the Johnson's SU network has the
    same CRPS as LEAR-QRA but earns 1 200 € more. The profit depends only on how the
    day's forecast mean prices compare with each other.
- **Second look** (planned in writing first):
  - **Combining** models by averaging their quantiles did not help: the best
    combination chosen on validation scored 15.94 vs 15.42 on test.
  - **Recalibration** corrects each forecast using where the real prices fell in its own
    forecasts over the past 365 days. It brought every model's coverage to 79–80 %.
    For Chronos-2 the test CRPS was unchanged, but on validation it rose slightly
    (4.18 to 4.20), so by the rule fixed in advance it was not adopted.

## 6. Running every day

A free GitHub Actions job wakes every 2 hours. A small **gate** script decides whether to
wait for 10:15, hand over to a new run, or stop. At 10:15 the job:

- downloads the new data and applies the no-peeking rules;
- forecasts in about 2 minutes on a CPU;
- publishes the forecast and scores all past live forecasts (`forecasts/live/`).

The published forecast is Chronos-2. Naive, LEAR-QRA and, since 3 Dec, the recalibrated
Chronos-2 run alongside it.

**Lesson:** GitHub's timer is unreliable. Runs started up to 11 h late, and on some days
only 1 of 12 triggers ran. I changed the schedule twice, tested each version against the
observed delays, and kept a local fallback.

**Live** (9 days, 25 Nov – 3 Dec, mean daily CRPS ± standard error):

- M1 42 ± 25, M4 45 ± 26 €/MWh.
- Without 3 Dec, an extreme day (mean price 558 €/MWh, every model far too low):
  M1 16.9 ± 1.7, M4 18.7 ± 2.7.
- This is too few days to conclude anything.

## 7. Limits, plainly

- No fuel or CO₂ prices.
- The error bars are probably a little too small: they grow with the bootstrap block
  length.
- The publication times were checked on only a few days.
- Chronos-2 may have seen some test data during pretraining.
- The battery ignores ageing, fees and its own effect on the price.
- The forecast gives each slot's distribution, not how slots move together.

## 8. Link to energy optimisation

- **Procurement and flexible loads:** move flexible processes to hours where even the
  high quantiles are low, not only the median, to avoid paying for a spike.
- **Batteries and flexible assets:** the backtest links forecast quality to euros.
  Expected profit needs only the mean, but risk limits need the whole distribution
  (e.g. "skip if P(price > 300 €/MWh) > 5 %").
- **Next steps:** fuel and CO₂ prices; **scenarios** (sampled paths of all 24 hours)
  for plans that depend on how the hours move together; a risk-aware battery objective.
- **In one line:** an honest, leak-free probabilistic forecast, tested on six blind
  years with error bars, turned into euros, and running live every day.
