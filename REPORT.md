# Do global markets tell us what Wall Street will do? — results report

CS 441 final project: Sharma, Chokshi, Joshi, Ranawat. Every number below is
reproduced by `make all`. Detailed tables are in `results/*/summary.md`.

## The question

The proposal asked whether markets that trade before New York (Asia, then
Europe) carry information about the U.S. trading day. We tested that across
four prediction targets, all made before 09:30 ET on day *T*. The model is
trained on 2011–2022 and tested once on **2023-01-03 – 2026-11-13** (971 days).

| # | Target | Question | Answer |
|---|---|---|---|
| 1 | Sign of SPY **open → close** (the proposal) | Do overnight markets predict the U.S. session *after* the open? | **No.** Every model has test AUC ≈ 0.50 |
| 2 | Sign/size of the U.S. **opening gap** (open vs. prior close) | Do overnight markets predict where the U.S. *opens*? | **Yes, strongly.** AUC 0.73 from free daily cash data by ~04:00 ET, and 0.83 with Europe at 09:25 |
| 3 | **Size** of the U.S. day, log(high/low) | Do overnight *magnitudes* predict U.S. volatility beyond VIX? | **Mostly no.** Small gains in turbulent years (2015–22), none in 2023–26 |
| 4 | Gap decomposition (pre-registered) | Does the U.S.-specific part of the gap continue after the open? | **Did not replicate.** Significant in training (p = 0.002), null on test (p = 0.45) |

**One-sentence result:** information from Asia and Europe flows into the U.S.
*opening price* (it explains about 23% of the opening gap from daily cash data
alone, and 54% with Europe's 09:25 level), and once it is in the opening price,
nothing is left to predict the rest of the day.

![timeline](results/figures/information_timeline.png)

*Each point trains only on what is observable by that ET clock time.
Left: the U.S. opening gap becomes steadily more predictable overnight; Asian
closes (03:30) and European trading (05:00+) each add a clear step. Right: the
open→close direction stays at AUC 0.5 at every hour, whatever information is
added.*

## Data and leakage control (summary; details in README)

* **Inputs:** Asian cash closes (Nikkei, Hang Seng, Shanghai), European cash
  opens and prior closes (DAX, CAC, FTSE), prior-day U.S. returns,
  realized volatility and VIX. All are free daily data from Yahoo.
* **The reviewer's yellow flag** (European level at the U.S. open for
  2010–2022) was resolved with **HistData.com free 1-minute index CFD bars
  (Nov 2010–Nov 2026)**. Inside European cash hours these track the cash
  indices at r = 0.98–0.99, which we verified against Yahoo cash indices and
  against 2024–26 Yahoo hourly cash levels.
* **Data issues found and fixed:**
  * HistData's documented timezone is wrong: the files are New York local time
    with DST, not fixed EST.
  * The DAX CFD changes scale by 0.27× from 2020-06 to 2023-12.
  * Isolated bad minute prints.
  * `^GSPC`'s stale opens in 2011–13 (labels use SPY instead).
  * `^FTSE`'s fake opens.
  * Half-day sessions.
* **Leakage:** 13 tests, including perturbation tests that corrupt
  post-09:30 data and check that features are unchanged, a 09:25-snapshot
  timing test under both EST and EDT, a timezone regression test, and a test
  that the timeline never uses a market before it has closed or opened.
* **Protocol:**
  * Hyper-parameters are tuned by expanding-window CV inside 2011–2022, and
    the test block is used once.
  * Uncertainty comes from moving-block bootstrap CIs (10-day blocks) and
    label-permutation p-values, with Holm correction across feature sets.
  * A yearly walk-forward (2015–2026) checks stability.

## Task 1: open → close direction (the original proposal), a null result

| Test 2023–2026 (spec features) | Accuracy | AUC [95% CI] | perm. p |
|---|---|---|---|
| Always up (majority) | 0.542 | 0.500 | — |
| Rule "if Nikkei up, buy" | 0.502 | 0.501 | 0.51 |
| Logistic regression | 0.539 | 0.511 [0.473, 0.546] | 0.27 |
| Gradient boosting | 0.529 | 0.499 [0.461, 0.530] | 0.52 |
| RF / SVM / KNN | 0.52–0.53 | 0.48–0.49 | > 0.75 |

* Nine ablations (Asia only, Europe at 09:25, + futures, + U.S. pre-market,
  …) are all non-significant after the Holm correction.
* Walk-forward 2015–26: AUC 0.49–0.50.
* Regression R² ≈ 0.
* No trading rule beats buy-at-open. "Follow the U.S. gap" is significantly
  *worse* than always-up (McNemar p = 0.009).

## Task 2: the U.S. opening gap, a strong positive result

![gap](results/figures/gap_information_sets.png)

| Test 2023–2026, LogReg | Known by | Accuracy | AUC [95% CI] | Ridge R² |
|---|---|---|---|---|
| Always "gap up" | — | 0.574 | 0.500 | — |
| Prior-day U.S. only | 16:00 | 0.570 | 0.511 | 0.00 |
| Asian cash closes | ~04:00 | 0.615 | 0.659 [0.619, 0.697] | 0.08 |
| Europe cash open only | ~03:00 | 0.662 | 0.720 [0.687, 0.753] | 0.21 |
| **Asia + Europe cash open (main)** | ~04:00 | **0.669** | **0.726 [0.689, 0.762]** | **0.22** |
| + Europe index level at 09:25 | 09:25 | 0.750 | 0.829 [0.802, 0.855] | 0.54 |
| *Benchmark: S&P futures at 09:25* | 09:25 | 0.947 | 0.986 | 0.93 |

* **Model choice barely matters** on the main set: LogReg 0.726, SVM 0.729,
  GBM 0.718, RF 0.716, KNN 0.698. The signal is close to linear.
* **The main model leans most on Europe's open** (DAX and CAC gaps), then on
  Asian intraday moves. It also learned a negative weight on yesterday's U.S.
  return: some of a U.S. move reverses overnight.
* **Walk-forward 2015–2026:** pooled AUC 0.738 [0.720, 0.757], with accuracy
  67.6% vs. 55.3% for always-up. Every single year has AUC between 0.69
  and 0.86. The result is stable, unlike the direction task.
* **The S&P futures benchmark matters for interpretation.** A trader with
  futures access already knows this, so the value is **nowcasting and
  attribution** ("which overseas markets are moving the U.S. open today?")
  rather than a trading edge. Adding international data to futures does not
  help: the futures price already contains it.

## Task 3: size of the U.S. day, mostly explained by U.S. volatility

![vol](results/figures/vol_information_sets.png)

* The day's range is quite predictable at the open (test R² 0.36), but almost
  all of that comes from the HAR baseline (recent ranges, realized volatility,
  VIX).
* International overnight magnitudes alone carry some signal (R² 0.06), but
  on the 2023–26 test they add nothing beyond HAR (best: + |U.S. gap|,
  +0.016, p = 0.12).
* In the 2015–2026 walk-forward they *do* add a small, significant
  improvement (pooled p = 0.001), concentrated in turbulent years (2016,
  2020, 2021) and absent in 2023–26. This is weak evidence that global
  overnight stress matters for U.S. volatility mainly during global crises.

## Task 4: gap decomposition, pre-registered and not replicated

We split the opening gap into the part explained by international markets and
a U.S.-specific residual. On training data (2013–2022) the residual continued
after the open: Spearman +0.058 (p = 0.002), and 57.7% continuation on large
residual days. We **wrote the hypotheses down before looking at the test set**
(`results/decomposition/preregistration.md`). On 2023–26 the effect vanished:
ρ = +0.004 (p = 0.45), with 51.8% continuation (p = 0.34). This is a clean
example of a "significant" in-sample pattern that does not hold out of sample,
the same regime instability seen in `figures/regime_correlations.png`.

## How the markets move together (correlations)

Full tables with 95% block-bootstrap CIs: `results/correlations/summary.md`.

* **There is a clear chain around the clock.** The U.S. session moves Asia
  the next morning (r = +0.37 for the Nikkei, 2011–22). Asia moves Europe's
  open (Nikkei → DAX open gap, r = +0.45). Europe moves the U.S. open (DAX
  open gap → S&P opening gap, r = +0.56; DAX at 09:25 ET → S&P gap, r = +0.78).
* **The chain stops at the U.S. open.** Every overnight market has
  essentially zero correlation with the U.S. *session* (open→close):
  |r| ≤ 0.05 in 2011–22, and no 95% CI excludes zero on the 2023–26 test.
  The same inputs correlate +0.2 to +0.5 with the full close→close day, but
  only because that day includes the gap.
* **The links are stable.** DAX at 09:25 ET vs. the S&P gap is between +0.52
  and +0.86 in every year from 2011 to 2026. Correlations with the session
  are small and flip sign from year to year.
* **The links are stronger in stressed markets.** On days after VIX was
  above its median, DAX at 09:25 ET correlates +0.77 with the S&P gap
  (+0.67 when calm). Correlation with the session stays at 0 in both regimes.
* **The links weakened recently.** Correlations with the U.S. gap are lower
  in 2023–26 than in 2011–22, for example DAX at 09:25 ET +0.58 vs. +0.78.

## Trying to improve the models (no improvement found)

Details: `results/improve/summary.md`. We tried 35 candidates per target:
5 feature recipes (regional averages, volatility-scaled moves, VIX-regime
interactions, rolling-beta "time-varying correlation" features) × 7 models
(L2/L1 logistic regression, a spline GAM-like logistic regression, shallow
gradient boosting, random forest, MLP, and an ensemble). The winner was
chosen by a yearly walk-forward inside 2011–2022 only. Only the winner and
the baseline were then scored on the 2023–26 test, once.

| Target | Baseline test AUC | Selected candidate | Its test AUC | p (gain > 0) |
|---|---|---|---|---|
| Open→close direction | 0.512 | regional + HistGB | 0.490 | 0.85 |
| Opening gap (~04:00 ET) | 0.730 | vol-scaled + L1 LogReg | 0.729 | 0.50 |
| Opening gap (+ 09:25 ET) | 0.829 | base + HistGB | 0.822 | 0.94 |

In validation, the best candidates beat the baseline by only 0.003–0.03 AUC,
and none of that gain held on test. The overnight signal is simple and close
to linear, so plain logistic regression already captures it. The direction
task remains null with every method.

## What we learn

1. **Information moves across time zones into the U.S. opening price, not
   through the U.S. session.** The overnight signal is real and large (Task 2)
   and is fully priced by 09:30 (Task 1). This is the clearest answer to the
   proposal's motivating question.
2. **The target definition decides everything.** The same inputs give AUC 0.73
   for close→open and 0.50 for open→close. A model scored on close→close would
   have looked strong purely because it predicts the gap.
3. **Free data can be made rigorous, but documentation can't be trusted.**
   Every source we used had a silent defect. We caught each one by
   cross-checking against an independent series.
4. **Significance testing and a single held-out test kept us honest.** The best
   of 18 direction ablations reached AUC 0.52 and was not significant after
   the Holm correction. The pre-registered hypothesis that looked
   significant in-sample failed on test.

## Limitations

* **Instrument mix:** the 09:25 European levels come from CFDs, validated
  against the cash indices. A pure cash-index intraday history for 2011–2023
  is not freely available.
* **Missing minute data:** about 0.1–0.3% of 09:25 snapshots are missing. In
  2023 the HistData feed is patchy around 07:00 ET (5% missing). Missing
  levels are treated as "no news".
* **Test length:** the test period is under four years. Regime instability
  means the open→close null could hide a weak, time-varying effect.
* **Tuning before the final runs:** some choices were tuned during
  development: the ridge penalty grid was widened, and the timeline dropped
  rarely-set missing-value flags after a diagnostic showed they produced
  spurious predictions. Both are documented in the code. Neither touched
  Task 1, and Task 4's hypotheses were fixed beforehand.
* **Implementation:** gradient boosting results use scikit-learn's
  HistGradientBoosting, because LightGBM and XGBoost could not load on the
  development machine.

## Reproduce

```bash
make setup && make all     # data (~10 min) → tests → all tasks (~40 min) → figures
```
