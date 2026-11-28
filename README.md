# Predicting S&P 500 Intraday Direction from International Market Signals

CS 441 final project: Sharma, Chokshi, Joshi, Ranawat.

> **Start with [`REPORT.md`](REPORT.md)**, which synthesizes four tasks.
> The original open→close direction task is null (AUC ≈ 0.50). The same
> overnight international data predicts the U.S. **opening gap** strongly
> (AUC 0.73 from free daily cash data by 04:00 ET, 0.83 with Europe at
> 09:25; stable 2015–2026). The overnight information is priced in by the
> open. This README covers the data and the original task in detail.

For each U.S. trading day *T* we predict whether SPY closes above its open,
using only information observable before the U.S. open. As in the proposal,
the inputs are:
* same-day returns of the Nikkei 225, Hang Seng and Shanghai Composite;
* **pre-U.S.-open returns of the FTSE 100, DAX and CAC 40, measured at 09:25 ET**;
* prior-day S&P 500 return and volatility features.

A secondary regression predicts the open-to-close log return.

## Quick start

```bash
make setup        # venv + requirements
make data         # Yahoo daily + HistData 1-minute bars (~250 MB raw, ~10 min) + validation
make test         # leakage / alignment / timezone tests
make experiments  # everything -> results/ (~20 min)
make figures      # results/figures/*.png
make predict      # the morning app (run 04:00-09:30 ET)
.venv/bin/python -m src.predict_today --date 2025-04-09 --no-refresh   # replay a past morning: gap nowcast + market attribution, then direction
```

LightGBM/XGBoost need the OpenMP runtime (`brew install libomp` on macOS). If
neither imports, the code falls back automatically to scikit-learn's
`HistGradientBoostingClassifier`, which implements the same histogram-based
GBDT algorithm. The results in `results/` were produced with that fallback.

## Data: building the proposal's features for the full period

| Source | What | Period | Used for |
|---|---|---|---|
| Yahoo Finance (daily) | SPY, ^VIX, Nikkei, Hang Seng, Shanghai, DAX, CAC, FTSE | 2008– | labels, Asian features, lagged European features, prior-day U.S. features |
| **HistData.com (1-minute, free)** | Index CFDs that track the futures: DAX, CAC, FTSE, S&P 500, Nikkei (plus Euro Stoxx and Hang Seng for validation) | Nov 2010 – Nov 13 2026 | **European level at 09:25 ET** for the proposal's pre-open returns, plus extension features |
| Yahoo Finance (hourly, last 730 days) | DAX, CAC, FTSE, Euro Stoxx cash indices | 2024– | independent cross-check (`src/europe_intraday.py`) |

The sample runs from 2011 (the first full year of minute data) to 2026-11-13
(the last month HistData has published). Raw minute files are git-ignored
because HistData's licence does not allow redistribution. Only small derived
daily snapshots (`data/histdata_snap/`) are committed. `make data` rebuilds
everything.

### Data problems we found and fixed (all checked in `results/histdata_validation.csv` / `data_audit.csv`)

1. **HistData's documented timezone is wrong.** The spec says "EST without
   DST" (fixed UTC−5), but the files are in **New York local time with DST**.
   Evidence:
   * The CME daily futures halt ends at 18:00 in the raw stamps in both
     January and July.
   * Read as New York time, S&P futures at 09:25 ET track SPY's actual opening
     gap with correlation 0.98/0.97 (summer/winter). Read as fixed UTC−5, the
     summer correlation drops to 0.77.

   Under the documented interpretation, every summer snapshot would have been
   taken an hour off. A regression test now guards this.
2. **The DAX CFD changes scale.** From 2020-06-15 to 2023-12-01 it is quoted at
   about 0.27× the index, so any return that spans a switch day is garbage. We
   rescale by the rolling CFD/cash ratio and blank the days next to each
   switch. DAX return correlation with the cash index rose from 0.36 to 0.98.
3. **Half-day sessions and afternoon feed gaps** used to leave no 16:00 ET
   reference price. The reference close is now the nearest bar to 16:00 (or to
   the European cash close): up to 30 minutes before or after it, or back to
   13:00 on half-days. That price is only ever used as *the previous day's*
   reference, so a bar a few minutes after 16:00 carries no day-*T*
   information. The 09:25 ET snapshot is strictly backward-looking and goes
   missing if the feed is more than 30 minutes stale.
4. **`^GSPC`'s Yahoo Open is stale** (it equals the prior close) on 9–26% of
   days in 2011–13, so the labels use SPY's actual opening auction print.
   **`^FTSE`'s Yahoo Open** equals the previous close on about 95% of days, so
   it is not used. FTSE's pre-open level comes from the minute data.

After these fixes, all five European and U.S. CFDs track their cash indices:
return correlations at the European close are 0.97–0.98, and the median level
difference is under 0.35%.

## How the proposal feedback was handled

| Feedback | What we did |
|---|---|
| **Yellow flag:** How do you get European levels at the U.S. open for 2010–2022? Daily data gives only the European close (after the U.S. open → leak), and free intraday history is short. | Yahoo's free intraday history really is only about 730 days. **HistData.com's free 1-minute CFD bars go back to November 2010**, so the proposal's "pre-U.S.-open return" is built as `pre_<mkt>` = log(level at 09:25 ET on T ÷ level at the previous European cash close). The European *daily* close on T is never used for T. Perturbation tests in `tests/test_leakage.py` verify this, and the snapshot test checks that no bar closing after 09:25 ET is read, in both EST and EDT. |
| Holidays and DST when aligning markets | Markets are aligned by **session date with as-of lookups**, never by forward-filling a joined table. When a market is closed (or its minute snapshot is missing), its same-day features are 0 and a `*_closed` or `*_missing` flag is set. Every daily-data boundary (Asian closes 01:00–04:00 ET, European opens 02:00–04:00 ET, European closes 10:30–12:30 ET) has at least 5 h of slack around 09:30 ET. Minute data is converted through tz-aware timestamps, and the snapshot is chosen by New York wall-clock time. |
| "The U.S. open already reflects overnight news … a result near the majority baseline is likely, and significance testing will matter." | Every headline number is tested against the right null: a label-permutation p-value for AUC > 0.5, a 95% moving-block bootstrap CI (10-day blocks), an exact McNemar test vs. always-up, and a **Holm correction** across models and ablations. We also test the reviewer's point directly, with the U.S. opening gap and S&P pre-market futures as feature groups. |
| "Not clear what synthetic or bootstrapped training data would add." | **Dropped.** Resampling the same rows adds no information about the conditional distribution and can break temporal structure. Bootstrapping is used only for **uncertainty estimates** on the test set. |
| Proposal: chronological validation block | Hyper-parameters are tuned by **expanding-window CV** inside 2011–2022 (the last fold *is* the chronological validation block). The 2023–2026 test set is used once. A **walk-forward** (refit every January, tuned on the past only, 2015–2026) checks stability across regimes. |

## Project layout

```
src/config.py           tickers, splits, timing assumptions (read the docstring)
src/data.py             Yahoo download w/ retry, CSV cache, hourly snapshot
src/histdata.py         HistData minute download, timezone handling, DAX repair, snapshots, validation
src/features.py         leakage-free alignment, feature groups, ablation ladder, live features
src/models.py           LogReg (baseline), KNN, SVM-RBF, RandomForest, GBM; expanding-window CV
src/evaluate.py         metrics, permutation / block-bootstrap / McNemar / Holm, strategy P&L
src/run_experiments.py  baselines, models, ablations, regression, strategy, walk-forward -> results/
src/europe_intraday.py  cross-check on Yahoo hourly data (2024-2026)
src/tasks.py            task 2 (opening gap) and task 3 (intraday range) -> results/gap, results/vol
src/timeline.py         overnight information timeline (16:00 -> 09:25 ET) -> results/timeline
src/decomposition.py    task 4, pre-registered gap decomposition -> results/decomposition
src/plots.py            figures
src/predict_today.py    the morning application (live 09:25 European levels from Yahoo 1-min)
tests/test_leakage.py   look-ahead perturbation tests, 09:25 snapshot test, timezone regression test
data/raw, data/intraday, data/histdata_snap   cached / derived data (data/histdata_raw is git-ignored)
results/                summary.md, CSVs, figures/
```

## Results

Full tables are in `results/summary.md` and the figures in `results/figures/`.
Train/CV covers 2011–2022 (n = 3,020). The held-out test covers 2023-01-03 to
2026-11-13 (n = 971), and the up-day rate in the test set is 54.2%.

**Headline: with the proposal's features built exactly to spec, the result is
still null, as the reviewer predicted.**

| Test set (2023–2026), spec features | Accuracy | AUC [95% CI] | perm. p (AUC > .5) |
|---|---|---|---|
| Majority (always up) | 0.542 | 0.500 | — |
| Prev-day momentum | 0.501 | 0.497 | 0.61 |
| Rule "if Nikkei up, buy" | 0.502 | 0.501 | 0.51 |
| Logistic regression (baseline) | 0.539 | 0.511 [0.473, 0.546] | 0.27 |
| KNN | 0.518 | 0.478 [0.442, 0.513] | 0.88 |
| SVM-RBF | 0.524 | 0.486 [0.448, 0.522] | 0.77 |
| Random forest | 0.525 | 0.477 [0.439, 0.511] | 0.88 |
| Gradient boosting | 0.529 | 0.499 [0.461, 0.530] | 0.52 |

* **The proposal's bar (≥ 55% accuracy or AUC ≥ 0.55) is not met.** No model
  beats always-up (all McNemar p > 0.05).
* **Ablations** (`figures/ablation_auc.png`, 9 feature sets × 2 models): none
  is significant after the Holm correction. The best is LogReg on spec + Asian
  futures + European overnight (AUC 0.522, p = 0.12). Europe at 09:25 ET is no
  better than Europe's open gap from daily data.
* **Walk-forward, 2015–2026** (n = 2,985): pooled AUC is 0.493 for LR and 0.498
  for GBM.
* **Regression:** out-of-sample R² vs. the training mean is +0.0003 for ridge
  (p = 0.57) and −0.010 for GBM.
* **Economic check:** always-long open→close has a Sharpe ratio of 0.22. No
  model signal beats it.
* **Why:** European pre-open moves correlate 0.70–0.74 with the U.S. opening
  gap, and S&P futures at 09:25 correlate 0.97 with it. The opening print has
  already absorbed the overnight information.
* **Regime instability** (`figures/regime_correlations.png`): the correlations
  of overnight signals with open→close drift and flip sign. "Follow the U.S.
  gap" is significantly *worse* than always-up in 2023–26 (McNemar p = 0.009).
  The very negative 2025 values are driven largely by April 2025 tariff-shock
  days.

Interpretation: obtaining the minute data removed the reviewer's data concern,
and the answer did not change. By 09:30 ET, overnight international
information is priced into the U.S. open. Open→close direction is close to
unpredictable from these inputs.

### Possible extensions (decide on CV, never by peeking at the test set)

* **Predict intraday *volatility* (|open→close|) instead of direction.** It fits
  the proposal's "size positions" use case and is likely to work, because of
  volatility clustering.
* Add FX (USDJPY, EURUSD) and rates/oil futures at 09:25 ET. HistData has FX
  minute bars too.
* Condition on large overnight moves, which may be the only days with any
  signal.
