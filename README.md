# Global markets and the U.S. trading day

CS 441 (Applied Machine Learning), Fall 2026 final project.
Pratyush Sharma, Nandish Chokshi, Anshul Joshi, Naman Ranawat.

Asia and Europe trade while New York is closed. We asked whether what they do
overnight predicts the S&P 500 the next day. Every input is observable before
the U.S. open at 09:30 ET. All models are trained on 2011–2022 and evaluated
once on a held-out period: 2023-01-03 to 2026-11-13, 971 trading days.

The short answer: overnight markets predict where the U.S. **opens** but not
what it does **after** the open. Once that information is in the opening
price, nothing is left to predict for the rest of the session.

The full write-up is in [`REPORT.md`](REPORT.md). The data card is in
[`DATA.md`](DATA.md).

## Results

| Task | Target | Best test result | Verdict |
|---|---|---|---|
| 1 (original proposal) | SPY closes above its open | AUC 0.51 [0.47, 0.55], p = 0.27 | No signal |
| 2 | Sign of the opening gap (open vs. prior close) | AUC 0.73 with data known by 04:00 ET; 0.83 with Europe at 09:25 ET | Strong and stable |
| 3 | Size of the day, log(high/low) | R² 0.36, almost all from recent U.S. volatility and VIX | International data adds little |
| 4 | Pre-registered gap decomposition | Training p = 0.002; test p = 0.45 | Did not replicate |

On Task 1, logistic regression, gradient boosting, random forest, SVM and KNN
all score between AUC 0.48 and 0.51. None beats always predicting "up" (54.2%
of test days). Across 2015–2026, the opening-gap model's AUC stays between 0.69
and 0.86 every year.

![Information timeline](results/figures/information_timeline.png)

## Running the code

Needs Python 3.10 or newer.

```bash
make setup        # create .venv and install requirements
make test         # 13 leakage, alignment and timezone tests
make experiments  # all four tasks -> results/  (30-40 min)
make figures      # results/figures/*.png
make examples     # replay two past mornings -> results/examples.txt
make demo         # local demo server: replay any morning with the live model
make predict      # run the morning app for today (04:00-09:30 ET)
```

The processed data and derived snapshots are committed, so the commands above
work without downloading anything. The one exception is the clock-time
timeline (`src/timeline.py`), which needs the raw minute bars. Without them it
is skipped and the committed `results/timeline/` is kept. `make data` rebuilds
everything from the original sources: about 10 minutes and 250 MB of minute
bars. The reported
sample is fixed at 2026-11-13 (`SAMPLE_END` in `src/config.py`), so a fresh
download does not change the published numbers.

To replay any past morning with the actual outcome:

```bash
.venv/bin/python -m src.predict_today --date 2025-04-09 --no-refresh
```

Gradient boosting uses LightGBM or XGBoost when they can be imported, and
scikit-learn's `HistGradientBoostingClassifier` otherwise. The committed
results use the scikit-learn version.

## Data

| Source | What | Period |
|---|---|---|
| Yahoo Finance | Daily SPY, VIX, Nikkei 225, Hang Seng, Shanghai, DAX, CAC 40, FTSE 100 | 2008–2026 |
| HistData.com | 1-minute index CFD bars (DAX, CAC, FTSE, S&P 500, Nikkei) | Nov 2010–Nov 2026 |
| Yahoo Finance | Hourly European cash indices, used only as a cross-check | 2024–2026 |

The minute data gives the European index level at 09:25 ET. This answers the
proposal review's main concern: daily data only has the European close, which
comes after the U.S. open. HistData's licence does not allow redistribution,
so only the daily snapshots derived from it are committed.

Every source had a silent defect, each caught by checking it against an
independent series:

- HistData's documentation says fixed EST, but the files are New York time
  with daylight saving. Read the documented way, every summer snapshot would
  be an hour off.
- The DAX CFD is quoted at about 0.27× the index from June 2020 to
  December 2023. We rescale it.
- Yahoo's `^GSPC` open equals the previous close on 9–26% of days in
  2011–2013. Labels therefore use SPY's actual opening print.
- Yahoo's `^FTSE` open equals the previous close on about 95% of days. FTSE's
  pre-open level comes from the minute data instead.

## Method

- **Splits.** Train and validate on 2011–2022 (3,020 days). Test on
  2023-01-03 to 2026-11-13 (971 days), scored once. A yearly walk-forward over
  2015–2026 checks stability.
- **Models.** Logistic regression (baseline), gradient-boosted trees (proposed),
  random forest, SVM-RBF and KNN. Ridge and gradient boosting for the
  regression variants.
- **Tuning.** Small hyperparameter grids chosen by expanding-window
  cross-validation inside the training period, with no shuffling.
- **Significance.** Label-permutation p-values for AUC, 10-day moving-block
  bootstrap confidence intervals, exact McNemar tests against always-up, and a
  Holm correction across models and feature sets.
- **Leakage.** Markets are aligned by session date with as-of lookups.
  `tests/test_leakage.py` corrupts data that only becomes known after the
  U.S. open (same-day U.S. and European closes, later Asian sessions) and
  checks that no feature changes. It also checks that the 09:25 snapshot never
  reads a later bar, under both EST and EDT.

## Response to the proposal feedback

- **European levels at the U.S. open for 2010–2022:** built from HistData
  minute bars, as described above.
- **Holidays and daylight saving:** session-date alignment, explicit
  closed/missing flags, and timezone regression tests.
- **"A result near the majority baseline is likely; significance testing will
  matter":** that is what happened on Task 1, and every claim is tested. The
  same data turned out to predict the opening gap well (Task 2).
- **Synthetic or bootstrapped training data:** dropped. Resampling the same rows
  adds no new information and breaks the time ordering. The bootstrap is used
  only for confidence intervals.

## Repository layout

```
src/
  config.py            tickers, splits, timing assumptions
  data.py              Yahoo downloads and cache
  histdata.py          minute data: download, timezone fix, DAX rescaling, snapshots, validation
  features.py          leak-free feature construction and feature groups
  models.py            model zoo and expanding-window tuning
  evaluate.py          metrics and significance tests
  run_experiments.py   Task 1: models, ablations, regression, strategy check, walk-forward
  tasks.py             Tasks 2 and 3 (opening gap, intraday range)
  timeline.py          predictability by ET clock time, 16:00 to 09:25
  decomposition.py     Task 4 (pre-registered)
  correlations.py      cross-market correlation tables
  improve.py           feature/model search selected on training data only
  europe_intraday.py   cross-check against Yahoo hourly cash indices
  plots.py             figures
  predict_today.py     the morning app: gap nowcast with per-market attribution
  demo.py              local server for the browser demo; runs predict_today.py per request
tests/test_leakage.py
demo/                  browser demo: any morning 2015-2026, what-if sliders, test-set results
data/                  cached daily data, minute-data snapshots, processed dataset
results/               tables (summary.md per task), figures, logs
```
