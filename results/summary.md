# Results summary

Generated 2026-11-28 01:14. Train/CV: 2011-01-03–2022-12-30 (n=3020), held-out test: 2023-01-03–2026-11-13 (n=971).
Test up-day rate: **0.542** (majority-class accuracy). Main feature set: *All intl + prior-day U.S. (spec)* (25 features).

## Classification on the held-out test set

`auc_perm_p`: one-sided permutation p-value for AUC > 0.5. `mcnemar_p_vs_majority`: exact McNemar test vs. always-up. CIs: 95% moving-block bootstrap.

| model                               |   accuracy |   auc |   auc_lo |   auc_hi |   auc_perm_p |   mcnemar_p_vs_majority |   precision |   recall |    f1 |   pct_pred_up |
|:------------------------------------|-----------:|------:|---------:|---------:|-------------:|------------------------:|------------:|---------:|------:|--------------:|
| Majority (always up)                |      0.542 | 0.500 |    0.500 |    0.500 |        1.000 |                   1.000 |       0.542 |    1.000 | 0.703 |         1.000 |
| Prev-day momentum (SPY O->C on T-1) |      0.501 | 0.497 |    0.468 |    0.529 |        0.609 |                   0.064 |       0.539 |    0.540 | 0.539 |         0.543 |
| Rule: 'if Nikkei up, buy'           |      0.502 | 0.501 |    0.473 |    0.529 |        0.513 |                   0.082 |       0.543 |    0.510 | 0.525 |         0.509 |
| Rule: follow U.S. opening gap       |      0.486 | 0.480 |    0.450 |    0.510 |        0.909 |                   0.009 |       0.524 |    0.555 | 0.539 |         0.574 |
| LogReg                              |      0.539 | 0.511 |    0.473 |    0.546 |        0.271 |                   0.508 |       0.541 |    0.989 | 0.699 |         0.991 |
| KNN                                 |      0.518 | 0.478 |    0.442 |    0.513 |        0.880 |                   0.098 |       0.537 |    0.810 | 0.645 |         0.818 |
| SVM-RBF                             |      0.524 | 0.486 |    0.448 |    0.522 |        0.768 |                   0.078 |       0.536 |    0.905 | 0.673 |         0.915 |
| RandomForest                        |      0.525 | 0.477 |    0.439 |    0.511 |        0.882 |                   0.185 |       0.539 |    0.863 | 0.663 |         0.868 |
| GBM (HistGB)                        |      0.529 | 0.499 |    0.461 |    0.530 |        0.522 |                   0.437 |       0.545 |    0.798 | 0.648 |         0.794 |

Holm-adjusted AUC p-values (ML models): LogReg=1.000, KNN=1.000, SVM-RBF=1.000, RandomForest=1.000, GBM (HistGB)=1.000

## Ablations by market group (test AUC)

| feature_set                                  |   GBM (HistGB) |   LogReg |
|:---------------------------------------------|---------------:|---------:|
| All international                            |          0.480 |    0.506 |
| All intl + prior-day U.S. (spec)             |          0.499 |    0.511 |
| Asia only                                    |          0.486 |    0.502 |
| Europe open gap only (daily data)            |          0.480 |    0.482 |
| Europe pre-open to 09:25 ET                  |          0.484 |    0.495 |
| Everything (+ futures, U.S. pre-market, gap) |          0.490 |    0.519 |
| Prior-day U.S. only                          |          0.523 |    0.513 |
| Spec + Asian futures + EU overnight          |          0.505 |    0.522 |
| U.S. pre-market (S&P futures) only           |          0.505 |    0.492 |

With CIs / p-values:

|                                                                  |   test_auc |   auc_lo |   auc_hi |   auc_perm_p |   auc_p_holm |
|:-----------------------------------------------------------------|-----------:|---------:|---------:|-------------:|-------------:|
| ('Asia only', 'LogReg')                                          |      0.502 |    0.466 |    0.537 |        0.462 |        1.000 |
| ('Asia only', 'GBM (HistGB)')                                    |      0.486 |    0.445 |    0.524 |        0.773 |        1.000 |
| ('Europe open gap only (daily data)', 'LogReg')                  |      0.482 |    0.444 |    0.513 |        0.844 |        1.000 |
| ('Europe open gap only (daily data)', 'GBM (HistGB)')            |      0.480 |    0.441 |    0.519 |        0.856 |        1.000 |
| ('Europe pre-open to 09:25 ET', 'LogReg')                        |      0.495 |    0.457 |    0.533 |        0.598 |        1.000 |
| ('Europe pre-open to 09:25 ET', 'GBM (HistGB)')                  |      0.484 |    0.443 |    0.519 |        0.794 |        1.000 |
| ('All international', 'LogReg')                                  |      0.506 |    0.470 |    0.541 |        0.360 |        1.000 |
| ('All international', 'GBM (HistGB)')                            |      0.480 |    0.442 |    0.519 |        0.850 |        1.000 |
| ('All intl + prior-day U.S. (spec)', 'LogReg')                   |      0.511 |    0.473 |    0.546 |        0.271 |        1.000 |
| ('All intl + prior-day U.S. (spec)', 'GBM (HistGB)')             |      0.499 |    0.461 |    0.530 |        0.522 |        1.000 |
| ('Spec + Asian futures + EU overnight', 'LogReg')                |      0.522 |    0.486 |    0.557 |        0.116 |        1.000 |
| ('Spec + Asian futures + EU overnight', 'GBM (HistGB)')          |      0.505 |    0.468 |    0.538 |        0.382 |        1.000 |
| ('Prior-day U.S. only', 'LogReg')                                |      0.513 |    0.473 |    0.548 |        0.227 |        1.000 |
| ('Prior-day U.S. only', 'GBM (HistGB)')                          |      0.523 |    0.491 |    0.557 |        0.105 |        1.000 |
| ('U.S. pre-market (S&P futures) only', 'LogReg')                 |      0.492 |    0.459 |    0.527 |        0.668 |        1.000 |
| ('U.S. pre-market (S&P futures) only', 'GBM (HistGB)')           |      0.505 |    0.467 |    0.539 |        0.392 |        1.000 |
| ('Everything (+ futures, U.S. pre-market, gap)', 'LogReg')       |      0.519 |    0.485 |    0.553 |        0.148 |        1.000 |
| ('Everything (+ futures, U.S. pre-market, gap)', 'GBM (HistGB)') |      0.490 |    0.452 |    0.526 |        0.695 |        1.000 |

## Regression variant (open-to-close log return)

| model            |   rmse_bps |   mae_bps |   oos_r2_vs_train_mean |   oos_r2_vs_zero |   sign_accuracy |   corr |   boot_p_mse_not_better |
|:-----------------|-----------:|----------:|-----------------------:|-----------------:|----------------:|-------:|------------------------:|
| Zero (predict 0) |     79.182 |    52.706 |                 -0.001 |            0.000 |           0.001 |  0.000 |                   0.842 |
| Train mean       |     79.144 |    52.602 |                  0.000 |            0.001 |           0.542 | -0.000 |                   1.000 |
| Ridge            |     79.130 |    52.571 |                  0.000 |            0.001 |           0.531 |  0.023 |                   0.566 |
| GBM-Reg (HistGB) |     79.546 |    52.494 |                 -0.010 |           -0.009 |           0.543 | -0.100 |                   0.973 |

## Economic check (SPY open→close, 1 bp per side)

| strategy                |   ann_return |   ann_vol |   sharpe |   hit_rate |   days_in_market |
|:------------------------|-------------:|----------:|---------:|-----------:|-----------------:|
| Always long open->close |        0.028 |     0.127 |    0.217 |      0.542 |            1.000 |
| LogReg long/short       |        0.001 |     0.127 |    0.010 |      0.539 |            1.000 |
| LogReg long/flat        |        0.015 |     0.125 |    0.119 |      0.541 |            0.991 |
| GBM (HistGB) long/short |       -0.032 |     0.127 |   -0.253 |      0.529 |            1.000 |
| GBM (HistGB) long/flat  |        0.008 |     0.101 |    0.080 |      0.545 |            0.794 |

## What drives the model

Logistic regression standardized coefficients (top 10):

|                  |   std_coef |
|:-----------------|-----------:|
| pre_cac          |     0.0253 |
| nikkei_oc        |     0.0234 |
| pre_dax          |     0.0183 |
| vix_chg_lag      |    -0.0174 |
| hangseng_closed  |     0.0174 |
| spy_oc_lag       |    -0.0173 |
| pre_ftse         |     0.0128 |
| shanghai_closed  |     0.0099 |
| cac_lag          |     0.0097 |
| pre_ftse_missing |     0.0092 |

GBM permutation importance on test (drop in AUC, top 10):

|              |   auc_drop_mean |   auc_drop_std |
|:-------------|----------------:|---------------:|
| nikkei_ret   |          0.0083 |         0.0040 |
| spy_oc_lag   |          0.0061 |         0.0039 |
| vix_chg_lag  |          0.0060 |         0.0066 |
| dax_lag      |          0.0058 |         0.0074 |
| hangseng_oc  |          0.0039 |         0.0060 |
| pre_ftse     |          0.0016 |         0.0033 |
| hangseng_ret |          0.0016 |         0.0064 |
| ftse_lag     |          0.0009 |         0.0030 |
| spy_rv20     |          0.0006 |         0.0033 |
| shanghai_oc  |          0.0006 |         0.0044 |

## Walk-forward (yearly refits, 2015–present, tuned on past only)

| model        |        n |   auc |   auc_lo |   auc_hi |   auc_perm_p |   accuracy |   majority_acc |
|:-------------|---------:|------:|---------:|---------:|-------------:|-----------:|---------------:|
| GBM (HistGB) | 2985.000 | 0.498 |    0.477 |    0.518 |        0.570 |      0.515 |          0.536 |
| LogReg       | 2985.000 | 0.493 |    0.471 |    0.512 |        0.751 |      0.534 |          0.536 |

## Minute data (HistData CFDs) validation

Level vs Yahoo cash index, return correlation at the European close, and the timezone check (S&P CFD 09:25 ET vs SPY opening gap, summer vs winter):

| symbol   | first      | last       |   days |   pre_missing_pct |   median_level_vs_cash_pct |   p99_abs_level_vs_cash_pct |   corr_returns_at_eu_close |   tz_check_corr_summer |   tz_check_corr_winter |
|:---------|:-----------|:-----------|-------:|------------------:|---------------------------:|----------------------------:|---------------------------:|-----------------------:|-----------------------:|
| dax      | 2010-11-15 | 2026-11-13 |   4082 |             0.294 |                      0.051 |                       3.716 |                      0.981 |                nan     |                nan     |
| cac      | 2010-11-15 | 2026-11-13 |   4073 |             0.147 |                     -0.008 |                       3.758 |                      0.983 |                nan     |                nan     |
| ftse     | 2010-11-15 | 2026-11-13 |   4049 |             0.222 |                     -0.169 |                       2.986 |                      0.979 |                nan     |                nan     |
| stoxx50  | 2010-11-15 | 2019-02-01 |   2091 |             0.383 |                     -0.326 |                       4.266 |                      0.971 |                nan     |                nan     |
| spx      | 2010-11-15 | 2026-11-13 |   4124 |             0.170 |                     -0.043 |                       2.592 |                    nan     |                  0.982 |                  0.971 |
| nikkei   | 2010-11-15 | 2026-11-13 |   4119 |             0.291 |                      0.052 |                       4.974 |                    nan     |                nan     |                nan     |
| hangseng | 2010-11-15 | 2026-11-13 |   3306 |             0.393 |                     -0.079 |                       4.493 |                    nan     |                nan     |                nan     |

## Data audit

^FTSE Yahoo open equals the previous close on 95.1% of days → FTSE used lagged only.

Share of U.S. days each foreign market was closed (%): {'nikkei_closed': 6.1, 'hangseng_closed': 4.7, 'shanghai_closed': 6.8, 'dax_closed': 1.8, 'cac_closed': 1.0}

|   year |   gspc_stale_open_pct |   label_agreement_gspc_vs_spy_pct |   spy_up_rate_pct |
|-------:|----------------------:|----------------------------------:|------------------:|
|   2011 |                   9.1 |                              83.3 |              53.6 |
|   2012 |                  25.2 |                              74.0 |              54.0 |
|   2013 |                  26.2 |                              88.9 |              60.7 |
|   2014 |                   0.4 |                              85.7 |              55.6 |
|   2015 |                   0.4 |                              83.3 |              49.6 |
|   2016 |                   0.0 |                              87.3 |              55.2 |
|   2017 |                   0.0 |                              87.6 |              53.4 |
|   2018 |                   0.0 |                              95.6 |              50.6 |
|   2019 |                   0.0 |                              94.0 |              54.8 |
|   2020 |                   0.0 |                              92.9 |              58.1 |
|   2021 |                   0.4 |                              91.7 |              54.4 |
|   2022 |                   0.0 |                              94.4 |              50.6 |
|   2023 |                   0.0 |                              93.6 |              58.8 |
|   2024 |                   0.0 |                              92.9 |              53.6 |
|   2025 |                   0.0 |                              95.6 |              52.4 |
|   2026 |                   0.0 |                              93.9 |              51.6 |