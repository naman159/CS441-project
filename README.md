# Predicting S&P 500 Intraday Direction from International Market Signals

CS 441 final project: Sharma, Chokshi, Joshi, Ranawat.

For each U.S. trading day *T* we predict whether SPY closes above its open,
using only information observable at 09:30 ET on *T*: Asian closes, European
opens, the prior European and U.S. sessions, and VIX. A secondary regression
predicts the open-to-close log return.

## Quick start

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m src.data                 # download daily data + hourly snapshot (cached in data/)
.venv/bin/python -m pytest -q tests          # leakage / alignment tests
.venv/bin/python -m src.run_experiments      # everything -> results/ (~15 min; --quick skips walk-forward)
.venv/bin/python -m src.europe_intraday      # supplementary experiment for the reviewer's yellow flag
.venv/bin/python -m src.plots                # results/figures/*.png
.venv/bin/python -m src.predict_today        # the morning app (run 04:00-09:30 ET)
.venv/bin/python -m src.predict_today --date 2025-04-09 --no-refresh   # replay a past morning
```

LightGBM/XGBoost need the OpenMP runtime (`brew install libomp` on macOS). If
neither imports, the code falls back automatically to scikit-learn's
`HistGradientBoostingClassifier`, which implements the same histogram-based
GBDT algorithm. The results in `results/` were produced with that fallback.

## How the proposal feedback was handled

| Feedback | What we did |
|---|---|
| **Yellow flag:** How do you get European levels at the U.S. open for 2010–2022? Daily data only gives the European close, which comes ~2 h *after* the U.S. open (leak), and free intraday history is short. | Correct: free hourly data from Yahoo covers only ~730 days (Jan 2024 onward). So the main model uses **only the European *open* on day T** (03:00 ET, always before 09:30), as `dax_gap`/`cac_gap` = log(open_T / close_{T−1}). The European close on T is used **only lagged** (`*_lag` features for T+1). The perturbation tests in `tests/test_leakage.py` show that corrupting Europe's close/high/low on T leaves day-T features unchanged. |
| …and how much is lost by not seeing Europe at 09:30? | `src/europe_intraday.py` snapshots the hourly data and, on 2024–2026, measures Europe at the last hourly bar ending ≤ 09:30 ET. After regressing out the SPY opening gap, Europe's open→09:00 move has ≈0 correlation with SPY open→close, and adding it does **not** raise out-of-sample AUC. The U.S. open has already priced it in, so little is lost. See `results/europe_intraday.md`. |
| FTSE (not raised by the reviewer, found in our audit) | Yahoo's `^FTSE` daily Open equals the previous close on ~95% of days, so it is not a real open. FTSE is used lagged only. |
| Label quality (found in audit) | `^GSPC`'s Yahoo Open equals the prior close on 9–26% of days in 2011–2013 (stale opening print), and the up/down label disagrees with SPY on up to 26% of days. **Labels use SPY's actual opening auction print.** See `results/data_audit.csv`. |
| Holidays and DST when aligning markets | Alignment is by **session date with as-of lookups**, never by forward-filling a joined table. Asia: sessions dated in (T−1, T] are used. Europe: only the open of the session dated T, and closes strictly before T. If a market is closed, its same-day features are 0 and a `*_closed` flag is set; the next session's return spans the gap. DST cannot cause leakage: every boundary (Asian closes 01:00–04:00 ET, European opens 02:00–04:00 ET, European closes 10:30–12:30 ET) has ≥ 5 h slack around 09:30 ET. The hourly experiment filters bars on end time in `America/New_York`, so it is DST-safe too. |
| "The U.S. open already reflects overnight news … a result near the majority baseline is likely, and significance testing will matter." | Every headline number has a test against the right null: a label-permutation p-value for AUC > 0.5, a 95% moving-block-bootstrap CI (10-day blocks, for volatility clustering), an exact McNemar test vs. always-up, a binomial test vs. 50%, and a **Holm correction** across models/ablations. We also add the U.S. opening gap as an explicit feature group, to test the reviewer's point directly. |
| "Not clear what synthetic or bootstrapped training data would add." | **Dropped.** Resampling the same rows adds no new information about the conditional distribution and can break temporal structure. Bootstrapping is used only where it belongs: for **uncertainty estimates** on the test set. |
| Proposal: chronological validation block | Hyper-parameters are tuned by **expanding-window CV** inside 2010–2022 (5 folds; the last fold *is* the chronological validation block). The 2023–present test set is used once. A separate **walk-forward** (refit every January, tuned on the past only, 2015–present) checks stability across regimes. |

## Project layout

```
src/config.py           tickers, splits, timing assumptions (read the docstring)
src/data.py             yfinance download w/ retry, CSV cache, hourly snapshot
src/features.py         leakage-free alignment, feature groups, ablation ladder, live features
src/models.py           LogReg (baseline), KNN, SVM-RBF, RandomForest, GBM; expanding-window CV
src/evaluate.py         metrics, permutation / block-bootstrap / McNemar / Holm, strategy P&L
src/run_experiments.py  baselines, models, ablations, regression, strategy, walk-forward -> results/
src/europe_intraday.py  supplementary experiment (reviewer's yellow flag)
src/plots.py            figures
src/predict_today.py    the morning application
tests/test_leakage.py   perturbation tests for look-ahead bias + live/training parity
data/raw, data/intraday cached market data (the hourly snapshot cannot be re-downloaded later: keep it)
results/                summary.md, CSVs, figures/
```

## Results

Full tables are in `results/summary.md` and the figures in `results/figures/`.
Train/CV covers 2010–2022 (n = 3,272). The held-out test covers 2023-01-03 to
2026-11-27 (n = 980), and the up-day rate in the test set is 54.0%.

**Headline: a null result, as the reviewer predicted. We could not reject
"no signal".**

| Test set (2023–2026) | Accuracy | AUC [95% CI] | perm. p (AUC > .5) |
|---|---|---|---|
| Majority (always up) | 0.540 | 0.500 | — |
| Prev-day momentum | 0.504 | 0.501 | 0.51 |
| Rule "if Nikkei up, buy" | 0.503 | 0.502 | 0.45 |
| Logistic regression (baseline) | 0.530 | 0.500 [0.464, 0.535] | 0.46 |
| KNN | 0.521 | 0.475 [0.438, 0.509] | 0.91 |
| SVM-RBF | 0.540 | 0.485 [0.448, 0.517] | 0.78 |
| Random forest | 0.536 | 0.494 [0.456, 0.530] | 0.60 |
| Gradient boosting | 0.522 | 0.493 [0.456, 0.527] | 0.66 |

* **The proposal's bar (≥ 55% accuracy or AUC ≥ 0.55) is not met.** No model
  beats always-up (all McNemar p > 0.05).
* **Ablations:** no market group (Asia, Europe, all international, plus prior-day
  U.S., plus the U.S. opening gap) gets significantly above AUC 0.5 after the
  Holm correction.
* **Walk-forward, 2015–2026 (n = 2,994, tuned on the past only):** pooled AUC is
  0.509 [0.489, 0.530] for GBM (p = 0.20) and 0.483 for LR.
* **Regression:** out-of-sample R² vs. the training mean is +0.0016 (ridge) and
  +0.0024 (GBM). The block-bootstrap p-values are 0.29 and 0.44.
* **Economic check:** GBM long/flat has a Sharpe ratio of 0.20, against 0.08
  for always-long. That difference is not statistically meaningful at this
  sample size.
* **Europe at 09:00 ET** (2024–2026): adding it changed AUC by −0.032, with a
  95% CI of [−0.077, +0.004]. So the lack of 2010–2022 European intraday data
  is not what limits the model.
* **Regime instability** (`figures/regime_correlations.png`): the correlation
  of overnight and gap signals with open→close drifts and flips sign. "Follow
  the U.S. gap" worked weakly in 2011 and 2020 but was significantly *worse*
  than always-up in 2023–26 (McNemar p = 0.011). The very negative 2025 values
  are driven largely by April 2025 tariff-shock days: on a rank basis
  (Spearman) they are only about −0.10.

Interpretation: by 09:30 ET, overnight international information is already
priced into the U.S. opening print. What happens from the open to the close is
close to unpredictable from these inputs. The methodology (leak-free alignment,
honest splits, significance testing) is the main contribution.

### Possible extensions (decide on CV, never by peeking at the test set)

* **Predict intraday *volatility* (|open→close|) instead of direction.** Overnight
  absolute moves and VIX should predict it strongly (volatility clustering). That
  fits the "size positions" use case in the proposal and would likely give a
  positive result.
* Add other pre-open assets with clean timestamps: FX (USDJPY, EURUSD), U.S.
  Treasury futures, crude oil.
* Condition on high-information days only, e.g. large overnight moves, which
  might be the only days with any signal.
