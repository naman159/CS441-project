# Task 3: predicting the size of the U.S. trading day

Target: log(SPY high_T / low_T), the log of the day's intraday range. Prediction made at 09:30 ET. Baseline: a HAR-style model (yesterday's, 5-day and 22-day average range, realized volatility, VIX). Question: do *magnitudes* of overnight international moves add information beyond U.S. volatility measures?

Train/CV 2011-01-03–2022-12-30 (n=3020); test 2023-01-03–2026-11-13 (n=971).

## Test-set results

`oos_r2`: out-of-sample R² vs. the training mean. `r2_gain_vs_HAR`: reduction in squared error relative to the ridge HAR baseline. `p_not_better_than_HAR`: block-bootstrap p-value.

|                                                                          |   oos_r2 |   corr |   r2_gain_vs_HAR |   p_not_better_than_HAR |
|:-------------------------------------------------------------------------|---------:|-------:|-----------------:|------------------------:|
| ('HAR baseline: prior ranges + realized vol + VIX', 'Ridge')             |   0.3637 | 0.6023 |           0.0000 |                  1.0000 |
| ('HAR baseline: prior ranges + realized vol + VIX', 'GBM-Reg (HistGB)')  |   0.3655 | 0.6044 |           0.0027 |                  0.3955 |
| ('+ |Asia| overnight moves', 'Ridge')                                    |   0.3610 | 0.6010 |          -0.0042 |                  0.6705 |
| ('+ |Asia| overnight moves', 'GBM-Reg (HistGB)')                         |   0.3614 | 0.6006 |          -0.0037 |                  0.6105 |
| ('+ |Asia| + |Europe open|  [MAIN, ~04:00 ET]', 'Ridge')                 |   0.3599 | 0.5998 |          -0.0061 |                  0.6755 |
| ('+ |Asia| + |Europe open|  [MAIN, ~04:00 ET]', 'GBM-Reg (HistGB)')      |   0.3566 | 0.5970 |          -0.0111 |                  0.7410 |
| ('+ |Europe at 09:25 ET|', 'Ridge')                                      |   0.3662 | 0.6046 |           0.0039 |                  0.4165 |
| ('+ |Europe at 09:25 ET|', 'GBM-Reg (HistGB)')                           |   0.3506 | 0.5937 |          -0.0207 |                  0.8830 |
| ('+ |U.S. opening gap| (known at 09:30)', 'Ridge')                       |   0.3738 | 0.6108 |           0.0158 |                  0.1245 |
| ('+ |U.S. opening gap| (known at 09:30)', 'GBM-Reg (HistGB)')            |   0.3596 | 0.6003 |          -0.0064 |                  0.6375 |
| ('International magnitudes only (no U.S. vol info)', 'Ridge')            |   0.0641 | 0.3113 |          -0.4709 |                  1.0000 |
| ('International magnitudes only (no U.S. vol info)', 'GBM-Reg (HistGB)') |   0.0044 | 0.2872 |          -0.5647 |                  1.0000 |

## Main model: standardized ridge coefficients (top 12)

|                  |    coef |
|:-----------------|--------:|
| vix_lag          |  0.2043 |
| range_lag5       |  0.1284 |
| range_lag        |  0.0898 |
| abs_cac_gap      |  0.0625 |
| vix_chg_lag      |  0.0508 |
| range_lag22      |  0.0368 |
| dax_closed       | -0.0282 |
| abs_nikkei_oc    |  0.0270 |
| cac_closed       |  0.0244 |
| abs_hangseng_oc  |  0.0190 |
| spy_rv20         | -0.0172 |
| abs_hangseng_ret | -0.0113 |

## Walk-forward 2015–2026 (ridge, refit each January): main vs. HAR

Pooled MSE reduction vs HAR 95% CI [0.00120, 0.00678], p = 0.001. Years where main beats HAR: 7/12.

|   year |       n |   r2_main |   r2_har |   gain |
|-------:|--------:|----------:|---------:|-------:|
|   2015 | 252.000 |     0.392 |    0.391 |  0.001 |
|   2016 | 252.000 |     0.536 |    0.492 |  0.044 |
|   2017 | 251.000 |     0.703 |    0.699 |  0.005 |
|   2018 | 251.000 |     0.557 |    0.569 | -0.011 |
|   2019 | 252.000 |     0.394 |    0.382 |  0.012 |
|   2020 | 253.000 |     0.719 |    0.687 |  0.032 |
|   2021 | 252.000 |     0.373 |    0.336 |  0.036 |
|   2022 | 251.000 |     0.750 |    0.753 | -0.003 |
|   2023 | 250.000 |     0.299 |    0.314 | -0.016 |
|   2024 | 252.000 |     0.251 |    0.270 | -0.020 |
|   2025 | 250.000 |     0.559 |    0.545 |  0.014 |
|   2026 | 219.000 |     0.201 |    0.207 | -0.006 |