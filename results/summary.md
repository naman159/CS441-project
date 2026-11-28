# Results summary

Generated 2026-11-28 00:15. Train/CV: 2010-01-04–2022-12-30 (n=3272), held-out test: 2023-01-03–2026-11-27 (n=980).
Test up-day rate: **0.540** (majority-class accuracy). Main feature set: *All intl + prior-day U.S.* (23 features).

## Classification on the held-out test set

`auc_perm_p`: one-sided permutation p-value for AUC > 0.5. `mcnemar_p_vs_majority`: exact McNemar test vs. always-up. CIs: 95% moving-block bootstrap.

| model                               |   accuracy |   auc |   auc_lo |   auc_hi |   auc_perm_p |   mcnemar_p_vs_majority |   precision |   recall |    f1 |   pct_pred_up |
|:------------------------------------|-----------:|------:|---------:|---------:|-------------:|------------------------:|------------:|---------:|------:|--------------:|
| Majority (always up)                |      0.540 | 0.500 |    0.500 |    0.500 |        1.000 |                   1.000 |       0.540 |    1.000 | 0.701 |         1.000 |
| Prev-day momentum (SPY O->C on T-1) |      0.504 | 0.501 |    0.471 |    0.530 |        0.508 |                   0.109 |       0.541 |    0.541 | 0.541 |         0.540 |
| Rule: 'if Nikkei up, buy'           |      0.503 | 0.502 |    0.472 |    0.532 |        0.451 |                   0.111 |       0.542 |    0.510 | 0.526 |         0.508 |
| Rule: follow U.S. opening gap       |      0.486 | 0.480 |    0.451 |    0.510 |        0.912 |                   0.011 |       0.522 |    0.554 | 0.538 |         0.572 |
| LogReg                              |      0.530 | 0.500 |    0.464 |    0.535 |        0.464 |                   0.132 |       0.536 |    0.957 | 0.687 |         0.963 |
| KNN                                 |      0.521 | 0.475 |    0.438 |    0.509 |        0.907 |                   0.054 |       0.533 |    0.909 | 0.672 |         0.920 |
| SVM-RBF                             |      0.540 | 0.485 |    0.448 |    0.517 |        0.784 |                   1.000 |       0.540 |    1.000 | 0.701 |         1.000 |
| RandomForest                        |      0.536 | 0.494 |    0.456 |    0.530 |        0.603 |                   0.481 |       0.538 |    0.979 | 0.695 |         0.982 |
| GBM (HistGB)                        |      0.522 | 0.493 |    0.456 |    0.527 |        0.657 |                   0.277 |       0.540 |    0.779 | 0.638 |         0.779 |

Holm-adjusted AUC p-values (ML models): LogReg=1.000, KNN=1.000, SVM-RBF=1.000, RandomForest=1.000, GBM (HistGB)=1.000

## Ablations by market group (test AUC)

| feature_set                   |   GBM (HistGB) |   LogReg |
|:------------------------------|---------------:|---------:|
| All international             |          0.479 |    0.496 |
| All intl + U.S. + opening gap |          0.476 |    0.502 |
| All intl + prior-day U.S.     |          0.493 |    0.500 |
| Asia only                     |          0.471 |    0.503 |
| Europe only (open gap + lag)  |          0.495 |    0.485 |
| Prior-day U.S. only           |          0.516 |    0.512 |
| U.S. opening gap only         |          0.494 |    0.482 |

With CIs / p-values:

|                                                   |   test_auc |   auc_lo |   auc_hi |   auc_perm_p |   auc_p_holm |
|:--------------------------------------------------|-----------:|---------:|---------:|-------------:|-------------:|
| ('Asia only', 'LogReg')                           |      0.503 |    0.467 |    0.538 |        0.415 |        1.000 |
| ('Asia only', 'GBM (HistGB)')                     |      0.471 |    0.434 |    0.507 |        0.943 |        1.000 |
| ('Europe only (open gap + lag)', 'LogReg')        |      0.485 |    0.449 |    0.522 |        0.794 |        1.000 |
| ('Europe only (open gap + lag)', 'GBM (HistGB)')  |      0.495 |    0.461 |    0.525 |        0.625 |        1.000 |
| ('All international', 'LogReg')                   |      0.496 |    0.460 |    0.531 |        0.557 |        1.000 |
| ('All international', 'GBM (HistGB)')             |      0.479 |    0.440 |    0.511 |        0.877 |        1.000 |
| ('All intl + prior-day U.S.', 'LogReg')           |      0.500 |    0.464 |    0.535 |        0.464 |        1.000 |
| ('All intl + prior-day U.S.', 'GBM (HistGB)')     |      0.493 |    0.456 |    0.527 |        0.657 |        1.000 |
| ('Prior-day U.S. only', 'LogReg')                 |      0.512 |    0.474 |    0.550 |        0.256 |        1.000 |
| ('Prior-day U.S. only', 'GBM (HistGB)')           |      0.516 |    0.478 |    0.553 |        0.179 |        1.000 |
| ('U.S. opening gap only', 'LogReg')               |      0.482 |    0.452 |    0.515 |        0.829 |        1.000 |
| ('U.S. opening gap only', 'GBM (HistGB)')         |      0.494 |    0.460 |    0.531 |        0.644 |        1.000 |
| ('All intl + U.S. + opening gap', 'LogReg')       |      0.502 |    0.468 |    0.534 |        0.448 |        1.000 |
| ('All intl + U.S. + opening gap', 'GBM (HistGB)') |      0.476 |    0.440 |    0.509 |        0.911 |        1.000 |

## Regression variant (open-to-close log return)

| model            |   rmse_bps |   mae_bps |   oos_r2_vs_train_mean |   oos_r2_vs_zero |   sign_accuracy |   corr |   boot_p_mse_not_better |
|:-----------------|-----------:|----------:|-----------------------:|-----------------:|----------------:|-------:|------------------------:|
| Zero (predict 0) |     80.539 |    53.440 |                 -0.001 |            0.000 |           0.001 |  0.000 |                   0.741 |
| Train mean       |     80.514 |    53.336 |                  0.000 |            0.001 |           0.540 |  0.000 |                   1.000 |
| Ridge            |     80.449 |    53.321 |                  0.002 |            0.002 |           0.532 |  0.041 |                   0.293 |
| GBM-Reg (HistGB) |     80.417 |    53.256 |                  0.002 |            0.003 |           0.541 |  0.088 |                   0.444 |

## Economic check (SPY open→close, 1 bp per side)

| strategy                |   ann_return |   ann_vol |   sharpe |   hit_rate |   days_in_market |
|:------------------------|-------------:|----------:|---------:|-----------:|-----------------:|
| Always long open->close |        0.011 |     0.129 |    0.082 |      0.540 |            1.000 |
| LogReg long/short       |       -0.042 |     0.129 |   -0.323 |      0.530 |            1.000 |
| LogReg long/flat        |       -0.014 |     0.126 |   -0.108 |      0.536 |            0.963 |
| GBM (HistGB) long/short |        0.015 |     0.129 |    0.115 |      0.522 |            1.000 |
| GBM (HistGB) long/flat  |        0.024 |     0.117 |    0.203 |      0.540 |            0.779 |

## What drives the model

Logistic regression standardized coefficients (top 10):

|                 |   std_coef |
|:----------------|-----------:|
| nikkei_oc       |     0.0756 |
| cac_lag         |     0.0643 |
| cac_gap         |     0.0564 |
| spy_oc_lag      |    -0.0562 |
| vix_chg_lag     |    -0.0524 |
| hangseng_closed |     0.0426 |
| shanghai_ret    |    -0.0271 |
| spy_rv5         |     0.0254 |
| spy_rv20        |    -0.0237 |
| nikkei_ret      |    -0.0236 |

GBM permutation importance on test (drop in AUC, top 10):

|                 |   auc_drop_mean |   auc_drop_std |
|:----------------|----------------:|---------------:|
| dax_lag         |          0.0062 |         0.0081 |
| spy_rv20        |          0.0055 |         0.0034 |
| spy_cc_lag      |          0.0037 |         0.0068 |
| spy_rv5         |          0.0028 |         0.0040 |
| hangseng_ret    |          0.0023 |         0.0057 |
| vix_chg_lag     |          0.0021 |         0.0097 |
| nikkei_ret      |          0.0020 |         0.0046 |
| ftse_lag        |          0.0019 |         0.0035 |
| vix_lag         |          0.0004 |         0.0021 |
| hangseng_closed |          0.0001 |         0.0002 |

## Walk-forward (yearly refits, 2015–present, tuned on past only)

| model        |        n |   auc |   auc_lo |   auc_hi |   auc_perm_p |   accuracy |   majority_acc |
|:-------------|---------:|------:|---------:|---------:|-------------:|-----------:|---------------:|
| GBM (HistGB) | 2994.000 | 0.509 |    0.489 |    0.530 |        0.200 |      0.530 |          0.535 |
| LogReg       | 2994.000 | 0.483 |    0.462 |    0.504 |        0.942 |      0.531 |          0.535 |

## Data audit

^FTSE Yahoo open equals the previous close on 95.1% of days → FTSE used lagged only.

Share of U.S. days each foreign market was closed (%): {'nikkei_closed': 6.2, 'hangseng_closed': 4.6, 'shanghai_closed': 6.8, 'dax_closed': 1.7, 'cac_closed': 1.0}

|   year |   gspc_stale_open_pct |   label_agreement_gspc_vs_spy_pct |   spy_up_rate_pct |
|-------:|----------------------:|----------------------------------:|------------------:|
|   2010 |                   1.2 |                              86.9 |              56.3 |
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
|   2026 |                   0.0 |                              93.9 |              50.9 |