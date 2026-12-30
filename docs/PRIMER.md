# powercast explained from scratch

This note explains the project to a reader trained in physics who knows nothing about
electricity markets or forecasting. Every term is defined where it first appears and
keeps the same name afterwards. Numbers come from the saved results; the full tables
are in the [README](../README.md) and [`results/report_test.md`](../results/report_test.md).

The order is: (1) the data, (2) what the models are trained on, (3) the question each
forecast answers, its input and its output, and the three questions of the project,
(4) the whole project in a few plain paragraphs.

---

## 1. The data

### 1.1 The quantity we forecast: the day-ahead price

Electricity is hard to store, so at every moment the power fed into the grid must equal
the power taken out. Most of it is traded one day in advance, in an auction called the
**day-ahead auction**. Every day at 12:00 (Berlin time) the auction closes, and it fixes
one price for every time slot of the next day. That day is the **delivery day**, called
D throughout; the day before it, when the auction runs, is D−1.

How the auction sets a price: every producer offers an amount of energy at a minimum
price, every buyer bids an amount at a maximum price. Sort the offers by price, from
cheap to expensive: this rising curve is the supply curve. The bids form a falling
demand curve. The price is set where the two curves cross, and every accepted seller
is paid that price, the same for all. Physically, the plants with the lowest running
cost run first: wind and solar (no fuel), then nuclear, lignite (brown coal), hard
coal, and gas last. Fossil plants also pay for their emissions: in the EU a plant must
hand in one emission permit per tonne of CO₂, and these permits are bought on a market.
The most expensive plant that is still needed sets the price.

This explains most of the price physics in this project: when demand is high and wind
and solar are low, expensive gas plants are needed and the price is high. On a windy,
sunny Sunday, cheap power exceeds demand and the price can turn **negative**. Two
reasons: some wind and solar producers receive a subsidy for every MWh they produce,
so they still earn money as long as the negative price is smaller than the subsidy;
and large plants that cannot shut down and restart quickly accept a negative price for
a few hours rather than stop.

- **Unit:** euros per megawatt-hour, **€/MWh**. 1 MWh is the energy of 1 MW for one
  hour; 100 €/MWh is 10 cents per kWh. In this data the price ranges from −500 to
  +936 €/MWh; −500 €/MWh is the lowest price the auction allows.
- **Market time unit (MTU):** the length of one time slot of the auction. It was one
  hour until 30 September 2025 (24 prices per day) and is 15 minutes since 1 October
  2025 (96 prices per day). On the two days a year when clocks change, a day has 23 or
  25 hours (section 2.1 says how this is handled).
- **Bidding zone:** the area that shares one price. Germany and Luxembourg form one
  zone, **DE-LU** (until October 2018 it was Germany–Austria–Luxembourg, DE-AT-LU; the
  two price series are joined at that date).

The price level changed a lot over the years. Mean price and standard deviation of all
prices in each period used later (sections 3.4, 3.5), in €/MWh:

| Period | Mean | Standard deviation |
|---|---|---|
| Validation, 2019–2020 | 34 | 17 |
| R0, Jan–Aug 2021 | 62 | 26 |
| R1, gas crisis, Sep 2021 – Dec 2022 | 218 | 134 |
| R2, 2023 – Sep 2025 | 87 | 52 |
| R3, 15-minute prices, Oct 2025 – Oct 2026 | 109 | 67 |
| Whole test period, 2021 – Oct 2026 | 115 | 88 |

Errors in €/MWh must be read against these levels: an error of 5 €/MWh is large in
2019 and small in 2022.

### 1.2 The other measured quantities

The price depends on how much power is needed and how much cheap power is available.
Four quantities describe this, each a time series in megawatts (MW, a power) on a
15-minute grid:

- **Load:** the total electric power consumed (about 53 GW on average in 2024).
- **Wind onshore** and **wind offshore** generation: power from wind turbines on land
  and at sea.
- **Solar** generation: power from photovoltaic panels.

All four are for Germany alone: this is the only region with every series back to 2015
(`docs/DECISIONS.md`, decision D2.2). Luxembourg, a small part of the bidding zone, is
left out.

Each comes in two versions:

- the **day-ahead forecast**, published by the grid operators (the companies that run
  the high-voltage network) one day before delivery;
- the **measured value**, known only after the fact.

The difference matters. A forecast of tomorrow's price can only use what is known
today, so the models use the published forecasts, never the measured values for the
delivery day.

A derived quantity: the **residual load** = load − wind − solar, the part of demand
that the fuel-burning plants must cover. It is the main driver of the price.

What is **not** used: gas prices and CO₂ permit prices, which also drive the
electricity price. No free daily source whose licence allows reuse was found
(decision D2.4).

### 1.3 Where the data come from

- **SMARD** (run by the Bundesnetzagentur, the German network regulator): prices,
  load, wind and solar, forecasts and measured values, back to January 2015. Main
  source.
- **Energy-Charts** (Fraunhofer ISE, a public research institute): the same kinds of
  data. Used to cross-check SMARD (the two agree exactly on all 134 163 prices they
  share: the hourly prices up to September 2025 and the quarter-hour prices since) and
  to fill two days of prices missing on SMARD (20–21 November 2026).

Both are free, under the CC BY 4.0 licence (free reuse with credit). In total about
0.2 GB; every download is kept unchanged in a folder named by its date, so every
result can be traced back to the exact files.

### 1.4 When each value becomes public

A forecast is honest only if it uses what was really public at the time it was made.
EU law (Regulation 543/2013, in force since 2015) sets the latest time at which each
forecast must be published. These deadlines were checked against reality by querying
both sources every 5 minutes on 23 November 2026:

| Value | Legal deadline | Seen on 23 Nov 2026 |
|---|---|---|
| Price of day D | – | D−1, about 12:45 (right after the auction) |
| Load forecast for D | D−1, 10:00 | D−1, 10:10 (another day: 10:30) |
| Wind and solar forecasts for D | D−1, 18:00 | D−1, 18:04, **after** the auction |
| Measured values | – | about 2 hours after each time slot |

The surprise is the third row: the wind and solar forecasts for D appear only after
the auction has closed. A model run before 12:00 therefore cannot know tomorrow's wind
and solar forecast, only those for today (D−1) and yesterday (D−2). Many published
studies use the forecast for D; on these two sources it is not public before the
auction (other sources, such as ENTSO-E, were not checked).
The same rules are applied to the whole history back to 2015. That is an
assumption, checked only on the days of November 2026, and it can fail in one
direction: the backtest uses the load forecast for D as if it were always public by
11:00. It was public at 10:10 and 10:30 on the two days checked, both later than the
legal deadline; on an earlier day when it came after 11:00, the backtest would have
used it too early.

All forecasts are made from the information public at **11:00 on D−1**, the **issue
time**, one hour before the auction closes. A program check, the **no-peeking check**,
enforces this: it replaces every value published after the issue time by random noise
and fails if the model's input changes at all. It runs before every model run.

---

## 2. What the models are trained on

### 2.1 Common ideas

- **Training** a model means choosing its free parameters so that its forecasts fit
  past data, as in a least-squares fit of a curve to measurements. The days used are
  the **training window**: for example "the last 364 days before D".
- **Hyperparameters** are the choices made before training and not fitted by it: the
  length of the training window, the size of a network, and so on. They are chosen by
  comparing scores on the validation period (section 3.4).
- **Rolling forward:** to forecast day D, a model is trained only on days before D;
  then it moves on to D+1, and so on. This imitates real use, where the future is
  unknown. Some models are retrained every day, others every 7 days (to save
  computing time).
- **The forecast is a distribution, not a number.** Tomorrow's price at 18:00 is
  treated as a random variable. The forecast gives its **quantiles**: the quantile at
  level τ is the value the price stays below with probability τ. The models give 99 of
  them, τ = 0.01, 0.02, …, 0.99. The quantile at τ = 0.5 is the **median**, the single
  best guess. Where a model's quantiles come out in the wrong order (say the 0.3
  quantile above the 0.4 quantile), they are sorted.
- **Prediction intervals.** The range between two quantiles of the forecast: the
  **80 % prediction interval** runs from the 0.1 to the 0.9 quantile, and should hold
  the real price 80 % of the time. Likewise 50 % (0.25 to 0.75), 90 % (0.05 to 0.95)
  and 98 % (0.01 to 0.99). (These are not error bars; error bars on scores are defined
  in section 3.4.)
- **The asinh transform.** Prices have heavy tails: rare spikes to several hundred
  €/MWh, rare drops below zero. Models learn more easily on a compressed scale, so
  models M1, M2 and M3 below work with asinh((p − m)/s) instead of the price p, with m
  the median and s the median absolute deviation (the median of |p − m|) of the
  training window. asinh behaves like a straight line near zero and like a logarithm
  far from it, and unlike a logarithm it accepts negative values. (Astronomers use it
  for the same reason, for the magnitudes of faint sources.) The forecast quantiles are
  mapped back to prices with sinh. This is exact: a monotonic map keeps the order of
  values, so the τ-quantile of the transformed price maps onto the τ-quantile of the
  price.
- **The input vector.** Models M1, M2 and M3 below use the same 199 numbers for each
  delivery day D, all public at the issue time:
  - the 24 hourly prices of D−1, D−2, D−3 and D−7 (96 numbers);
  - the 24 hourly load forecasts for D and for D−1 (48);
  - the 24 hourly forecasts of wind + solar for D−1 and D−2 (48);
  - the day of the week of D, as 7 numbers that are 0 or 1 (7).
- **Always 24 hours.** The models work on 24 hourly slots per day. On the 25-hour day
  of the clock change, the two prices at 02:00 are averaged for training and both get
  the same forecast; on the 23-hour day the missing 02:00 slot is filled for training
  with the mean of 01:00 and 03:00, and its forecast is dropped.
- **Hourly models, quarter-hour prices.** Since October 2025 the auction sets 96
  prices a day, but all models still forecast 24 hourly prices: for training and
  as input, the hourly price is the mean of its four quarter-hour prices. One shared
  extra step then turns the hourly forecast into four quarter-hour forecasts:
  - Within an hour, the quarter-hour prices differ from their hourly mean in a
    partly regular way, following how demand and solar power change within the hour.
    Call this difference δ.
  - Do the same for the residual-load forecast: its quarter-hour value minus its
    hourly mean; call this Δr.
  - δ is predicted by a least-squares fit δ ≈ a·Δr + c, with one constant c for each
    of the 96 quarter-hours of the day. It is fitted on all quarter-hour days known at
    the issue time (from October 2025 on).
  - No peeking here either: for day D this step uses the load forecast for D, but the
    wind and solar forecasts of D−1 at the same clock time, since those of D are not
    yet public.
  - The quarter-hour distribution is obtained by Monte Carlo. A draw from the hourly
    distribution is made by inverse-transform sampling: draw u uniformly between 0 and
    1 and read off the price at level u, interpolating between the 99 quantiles. To
    each of 2 000 such draws add the predicted δ and a randomly drawn past error of the
    δ fit; the 99 quantiles of the 2 000 sums are the forecast.
  - Each time slot gets its own distribution; correlations between slots (if 18:00 is
    expensive, 18:15 probably is too) are not forecast, and no score used here needs
    them.

  Because every model gets the same step, differences between models come from their
  hourly forecasts.

### 2.2 The five models

**M0, naive.** The forecast for tomorrow at 18:00 is the price last week, same day,
at 18:00. The spread around it comes from how wrong this rule was over the last 364
days at the same hour: the 99 quantiles of those past errors are added to last week's
price. Trained on: the prices of the last 364 days (to collect the errors). Nothing
else. This is the reference that any useful model must beat.

**M1, LEAR-QRA** (the standard benchmark of the field, from Lago et al. 2021 and
Nowotarski & Weron 2015). Two stages:

1. **LEAR** (LASSO-estimated autoregressive model). For each of the 24 hours, a linear
   fit of the (transformed) price on the 199 inputs. "Autoregressive" means the price
   is predicted from its own past values. "LASSO" (least absolute shrinkage and
   selection operator) means the fit adds a penalty
   proportional to the sum of the absolute values of the coefficients, which drives
   most of them to exactly zero, so the fit picks out the few inputs that matter. The
   strength of the penalty is chosen by the Akaike information criterion (a standard
   rule that balances goodness of fit against the number of nonzero parameters). This
   gives one number per hour, a point forecast. It is fitted four times, with training
   windows of 56, 84, 364 and 728 days: the short ones follow sudden changes of price
   level, the long ones are more stable. Retrained every day.
2. **QRA** (quantile regression averaging). Ordinary least squares finds the line that
   predicts the mean; **quantile regression** finds the line that predicts the
   τ-quantile instead, by minimising the **pinball loss** rather than the squared
   error. The pinball loss of a value q for a real price y is τ·(y − q) if y is above
   q, and (1 − τ)·(q − y) if y is below: an asymmetric absolute error. Its expected
   value is smallest when q is the true τ-quantile of y (for τ = 0.5 it is half the
   absolute error, minimised by the median). For each hour and each of the 99 levels,
   a linear quantile regression of the real price on the four LEAR forecasts, over the
   last 364 days. This turns four point forecasts into a distribution.

Trained on: the 199 inputs and the real prices of the last 56 to 728 days (LEAR),
then the past LEAR forecasts and real prices of the last 364 days (QRA).

**M2, gradient-boosted trees** (computed with the LightGBM library). A **decision
tree** splits the inputs into boxes by questions such as "is the load forecast above
60 GW?" and predicts a constant in each box. **Gradient boosting** builds a sum of
hundreds of small trees, one after another. The **loss** is the function of
prediction and real value that the fit minimises (squared error for least squares,
the pinball loss here). Each new tree is fitted to the negative gradient of the loss
with respect to the current prediction, evaluated at every training point (for a
squared loss this is just the current residuals), so each step moves the predictions
downhill in the loss, as in gradient descent. Here one model is fitted for each of 23
quantile levels (0.01, 0.02, 0.05, 0.10, 0.15, …, 0.90, 0.95, 0.98, 0.99), with the
pinball loss; the other levels are interpolated.
Inputs: the 199 numbers plus the hour of day and the month. Trained on: the last
1 092 days, retrained every 7 days. Its hyperparameters (tree size, number of trees,
…) were chosen on the validation period.

**M3, distributional neural network** (following Marcjasz et al. 2023). A neural
network here is a flexible function with many parameters (called **weights**): the
input vector goes through two layers, each a matrix multiplication followed by a fixed
nonlinear function. Its output is not a price but, for each of the 24 hours, the
parameters of a probability distribution of the transformed price:

- a **normal distribution**: mean μ and width σ;
- or **Johnson's SU distribution**: X = ξ + λ sinh((Z − γ)/δ) with Z a standard
  normal variable, four parameters ξ, λ, γ, δ. It is a normal variable pushed through
  sinh, so it can be skewed and have heavier tails than a normal distribution.

Both are distributions of the transformed price; mapped back to prices with sinh,
neither is normal any more. Training maximises the likelihood of the real prices
under these distributions (it minimises the negative log-likelihood), exactly as in a
maximum-likelihood fit. Trained on: the 199 inputs and real prices of the last 1 092
days, retrained every 7 days. The weights start from random values, set by a **random
seed** (the number that starts the random-number generator); a different seed gives a
slightly different fitted network. So each network is trained with 5 seeds, and the
forecast is the average of the five networks' quantiles, level by level.

**M4, Chronos-2** (a **pretrained time-series foundation model**, published by Amazon
in October 2025). A large neural network trained by its authors on a very large
collection of time series of all kinds, so that it learned general patterns: daily and
weekly cycles, trends, how a series reacts to an outside driver. It is used here
**without any training on electricity prices**: it is given the last 8 192 hourly
prices (about 341 days) up to the end of D−1, the load forecast (for the past and for
D) and the wind + solar forecast (for the past only), and it returns 21 quantiles
(0.01, 0.05, 0.10, …, 0.95, 0.99) for the next 24 hours; the 99 levels are linearly
interpolated between them. Trained on: nothing in this project. Its training data are
not fully published, so it might have seen German prices before; section 3.5 explains
the check.

**Simple and complex.** M0–M2 are called simple and M3–M4 complex. This follows the
project's question, not a count of parameters: M0–M2 are the well-established,
cheap-to-fit methods of the field; M3–M4 are the neural networks, whose extra cost has
to be justified by a better forecast.

---

## 3. The questions

### 3.1 The question each forecast answers

> Given everything public at 11:00 on day D−1, what is the probability distribution
> of each price of day D?

- **Input:** everything public at the issue time: all prices up to the end of D−1
  (they were fixed by the auction the day before), the load forecast for D, the wind
  and solar forecasts up to D−1, and the calendar (date, day of week).
- **Output:** for each MTU of D (24 hourly prices, or 96 quarter-hour prices since
  October 2025), the 99 quantiles of its distribution.

### 3.2 The three questions of the project

1. **Which forecast distributions are closest to the truth?**
2. **Do complex models (M3, M4) beat simple ones (M0, M1, M2)?** A complex model is
   kept only if it wins.
3. **Does a better forecast earn more money?**

### 3.3 How a distribution is scored

A single real price cannot tell whether a distribution was right, but many days can.
Two properties are measured:

- **The CRPS** (continuous ranked probability score). For a forecast with cumulative
  distribution function F and a real price y it is the integral over all x of
  (F(x) − H(x − y))², with H the step function: the squared distance between the
  forecast's distribution function and the step of the real value. It also equals
  twice the integral over τ from 0 to 1 of the pinball loss (section 2.2) of the
  τ-quantile; with 99 quantiles this integral becomes an average, so here the CRPS is
  twice the average pinball loss over the 99 quantiles. It is in €/MWh and lower is
  better. For a forecast that puts all probability on one number it equals the
  absolute error |y − forecast|, so it generalises the absolute error to
  distributions. It rewards a distribution that is centred on the truth and also
  **sharp**, that is, narrow: of two forecasts that are both honest about their
  uncertainty, the narrower one scores better. A score is computed for every MTU,
  averaged over the MTUs of each day, then over days.
- **Calibration**, which means: events forecast with probability p happen a fraction p
  of the time. Two checks:
  - the **coverage** of a prediction interval is the fraction of real prices that fell
    inside it; calibrated means about 80 % for the 80 % interval;
  - the **PIT** (probability integral transform) of one real price is the forecast
    probability of being below it, that is, where it fell within the forecast
    distribution. For calibrated forecasts PIT values are uniformly distributed between
    0 and 1, so their histogram is flat. A U-shape means the intervals are too narrow
    (overconfident); a hump in the middle means they are too wide; a slope, or a hump
    away from the middle, means the forecast is biased (too high or too low).

### 3.4 How the comparison is kept fair

- **Three periods.**
  - 2015–2018: training data only, never scored.
  - **Validation period** 2019–2020: all hyperparameters and other choices were made
    by comparing scores here.
  - **Test period** 1 January 2021 – 31 October 2026 (2 130 days): run once, at the
    end, with every choice frozen. This is a blind analysis: the test result cannot
    feed back into the choices. The plan was written down before any model was trained
    (`docs/EVALUATION_PLAN.md`).

  Rolling forward continues through the test period: to forecast a test day D, a
  model is retrained on the days before D, test days included. What no forecast ever
  sees is the price of its own day D, and no choice was ever made by looking at test
  scores.
- **Market periods.** The test period contains very different regimes, also scored
  separately: R0 before the gas crisis (January–August 2021); R1 the gas crisis
  (September 2021 – December 2022, when gas prices rose to many times their earlier
  level as supplies from Russia fell, and electricity prices followed); R2 after the crisis (2023 – September
  2025); R3 the 15-minute period (from October 2025). In R3 the CRPS is computed on the
  96 quarter-hour prices; it is also computed on hourly means, to compare with R0–R2.
- **Error bars.** Each score is an average over days, so it has a statistical error.
  Consecutive days are correlated (a cold week is cold every day), so the usual
  σ/√N would be too small. The error is estimated with a **moving-block bootstrap**:
  build a fake test period of the same length from blocks of 14 consecutive days,
  drawn at random with replacement; recompute the score; repeat 2 000 times. The range
  holding the middle 95 % of the 2 000 results is the **error bar** quoted with every
  number, written [low, high]. The block length of 14 days (two weekly cycles) was
  fixed in the plan. As a check, the error bars were recomputed with 7- and 28-day
  blocks: they grow with the block length (for LEAR-QRA the CRPS error bar is 2.4, 3.1
  and 4.2 €/MWh wide for 7, 14 and 28 days). So days stay correlated for longer than
  two weeks, and the 14-day error bars are probably somewhat too small.
- **Paired test.** All models struggle on the same hard days, so their error bars
  overlap even when one model is better on nearly every day. The **Diebold–Mariano
  test** works on the difference of two models' daily CRPS, day by day, which removes
  this shared variation. It is like a paired t-test, with a variance estimate that
  allows for correlation between days up to 7 days apart. It is one-sided (the
  question is "is A better than B?"), and the result is a p-value; "A beats B" is
  claimed only if p < 0.05. When the best of several models is picked, the p-values
  are corrected for the number of comparisons (Holm's method). If, as the bootstrap
  check above suggests, days are correlated over more than 7 days, these p-values are
  somewhat too small as well. Checked afterwards with 14 and 28 days: Chronos-2 against
  LEAR-QRA stays significant everywhere, but Chronos-2 against the networks in the last
  year after the Chronos-2 release (section 3.5) rises from p = 0.02–0.05 to
  0.06–0.10.
- **Spikes and negative prices are kept** in every score, and also scored on their
  own: negative prices, and **spikes**, defined as prices above the 99th percentile of
  the prices of the 365 days before D. They are the hardest and most valuable cases.

### 3.5 The answers, in numbers

Test period, with error bars:

| Model | CRPS (€/MWh) | 80 % interval held the price |
|---|---|---|
| M0 naive | 33.9 [30.1, 37.6] | 75.3 % [72.5, 78.6] |
| M1 LEAR-QRA | 17.5 [15.9, 19.0] | 76.6 % [74.8, 78.5] |
| M2 gradient-boosted trees | 19.4 [17.3, 21.6] | 66.2 % [64.6, 68.1] |
| M3 network, normal | 17.4 [15.6, 19.2] | 82.9 % [81.7, 84.3] |
| M3 network, Johnson's SU | 17.4 [15.6, 19.2] | 80.2 % [78.9, 81.6] |
| M4 Chronos-2 | **15.4** [14.1, 16.8] | 78.3 % [77.2, 79.3] |

(The two networks agree to the rounding shown: 17.43 [15.61, 19.24] and 17.42
[15.60, 19.20]. They differ in calibration.)

1. **Closest to the truth:** Chronos-2, about 12 % below LEAR-QRA, better than every
   other model (Diebold–Mariano p < 0.001). For scale: its CRPS is about 13 % of the
   mean price of the test period (15.4 against 115 €/MWh), and so is its validation
   CRPS (4.4 against 34 €/MWh): the scores differ between periods mainly because the
   price level does. It also has the lowest CRPS in each of the four market
   periods, for example 25.6 against 30.5 €/MWh for LEAR-QRA in the gas crisis, and
   16.0 against 17.0 in R3. On calibration, only the Johnson's SU network's 80 %
   interval is consistent with 80 % within its error bar. Chronos-2 is slightly
   overconfident (78 %), LEAR-QRA a little more (77 %), the normal network slightly
   too cautious (83 %), and the trees clearly overconfident (66 %). The PIT
   histograms agree: U-shaped for the trees, a hump near 0.7 for the normal network
   (its forecasts are too low), mildly U-shaped for the naive forecast and LEAR-QRA,
   close to flat for Chronos-2 and the Johnson's SU network.
   - **Spikes** (as defined in section 3.4) are where every model is weakest: the
     80 % interval holds only 51–60 % of them for LEAR-QRA, the networks and
     Chronos-2, and 13 % for the trees. For **negative prices** it holds 70–75 % for these models and 45 % for
     the trees. Chronos-2 has the lowest CRPS on both.
   - **Time of day:** all models are worst in the evening peak around 19:00 and best
     at night.
2. **Complex against simple:** split. The foundation model wins. The neural network
   does not beat LEAR-QRA on the test period (p ≈ 0.4), although it did on validation
   (CRPS 4.31 against 4.64 €/MWh, p < 0.001). Within the test period it is better
   than LEAR-QRA after the crisis (R2) and worse during it (R1).
   Could Chronos-2 have memorised the prices? Its weights are exactly those published
   on 30 October 2025. On the 365 days after that, which it cannot have seen, it still
   beats LEAR-QRA (16.1 against 17.0 €/MWh, p = 0.003). Its lead there (about 5 %) is
   smaller than over the whole test period (12 %). Memorisation would show as a fall in
   the lead where the pretraining data end. The lead was 12–17 % in 2021–2023, 8 % in
   2024, 5.3 % [0.8, 7.3] in January–September 2025 and 5.3 % [0.8, 7.8] after the
   release: no fall at the release date. If the pretraining data run up to the release,
   this argues against memorisation. If they end earlier (not known), the fall from 2023
   to 2024 could come from a calmer market or from the end of the data; the two cannot be
   told apart. Against the networks, the lead after the release is significant with the
   planned 7-day correlation length (p = 0.02, 0.05) but not with 28 days (0.07, 0.10).
3. **Money:** a simulated battery buys energy when the price is low and sells it
   when the price is high. Its **power** (the fastest it can charge or discharge) is
   1 MW and its **capacity** (the most energy it can store) is 2 MWh; it may sell at
   most one full charge per day, and 10 % of the energy is lost between charging and
   discharging (the round-trip loss), so a full charge of 2 MWh delivers about 1.9 MWh. It trades in the auction's time slots
   (quarter-hours since October 2025) and is assumed too small to move the price.
   Each day its charging plan is chosen by linear programming (an exact optimisation
   of a linear objective under linear constraints) to maximise the profit at the
   forecast prices; it is then paid the real prices.

   Which forecast number does it use? The profit is a sum of price × energy, linear
   in the prices, so its expected value is the profit at the expected prices: a
   battery that maximises its expected profit needs only the **mean** of each forecast
   distribution (computed as the average of its 99 quantiles). This test therefore
   measures the mean of each forecast, not its spread. The spread would matter to an
   owner who also cares about risk, or who bids with prices attached (the auction allows
   this); neither is simulated.

   Profits are in € per year for each MW of battery power. With perfect knowledge of
   the prices the battery would earn 75 500 €/yr; on the naive forecast 61 700.
   Above the naive forecast: LEAR-QRA +4 700, trees +2 400, normal network +5 300,
   Johnson's SU network +5 900, Chronos-2 +6 700 [5 900, 7 600] €/yr. Chronos-2
   earns 2 000 [1 400, 2 600] €/yr more than LEAR-QRA, and reaches 90.6 % of the
   perfect-knowledge profit, against 81.7 % for the naive forecast. A lower CRPS goes
   with more profit only loosely: the Johnson's SU network has the same CRPS as
   LEAR-QRA but earns 1 200 [600, 1 700] €/yr more. CRPS scores the whole distribution
   in every slot; the profit depends only on how the forecast mean prices of a day
   compare with each other. And in the year after the Chronos-2 release, its lead over
   LEAR-QRA is only 300 [−300, 800] €/yr, not significant: its profit advantage rests on
   2021 – October 2025.

---

## 4. The project in plain terms

Every day an auction fixes tomorrow's electricity prices in Germany. The price is
set by the most expensive power plant that is still needed, so it depends mainly on
how much power people will use and how much wind and sun there will be. This project
predicts those prices before the auction closes, using only what was public at that
moment.

Instead of one number per hour, each forecast gives a full probability distribution:
"tomorrow at 18:00, 80 % chance between 90 and 140 €/MWh". That is more useful,
because whoever acts on the forecast (a battery owner, a power plant, an electricity
supplier buying for its customers) needs to know how sure it is. And it can be
checked: over many days, the 80 % ranges should hold the real price 80 % of the time.

Five forecasting methods were compared, from a naive rule ("same as last week") through
the standard linear method of the field (LEAR-QRA) to Chronos-2, a large neural network
trained by others on many kinds of time series. All of them were scored on almost six
years whose results played no part in any choice, including the 2022 energy crisis,
with error bars on every score. Chronos-2, used without any training on this market,
was best. A neural network built for this task was not better than LEAR-QRA, a
negative result reported as such.

Finally the forecasts were turned into money: a simulated battery that buys cheap
and sells dear according to each forecast. Better forecasts earned more: Chronos-2
about 6 700 € per year per MW of battery more than the naive rule.

Chronos-2's forecast now runs on its own every morning, on computers that GitHub (the
website that hosts the code) lends for free. It publishes a forecast of tomorrow's
prices before the auction, together with a running score of all past forecasts
against the real prices (`forecasts/live/`). The naive rule and LEAR-QRA run alongside
it for comparison.
