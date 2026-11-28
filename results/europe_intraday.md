# Europe at the U.S. open: supplementary experiment

Window: 2024-01-22 – 2026-11-27 (689 U.S. trading days with hourly European data). Europe level taken at the last hourly bar ending ≤ 09:30 ET.

## Correlations

| feature                                      |   corr_with_spy_gap |   corr_with_spy_open_to_close |
|:---------------------------------------------|--------------------:|------------------------------:|
| dax_gap                                      |               0.368 |                        -0.168 |
| cac_gap                                      |               0.342 |                        -0.221 |
| dax_since_close_9et                          |               0.548 |                        -0.136 |
| dax_open_to_9et                              |               0.328 |                         0.003 |
| cac_since_close_9et                          |               0.513 |                        -0.157 |
| cac_open_to_9et                              |               0.350 |                         0.023 |
| ftse_since_close_9et                         |               0.477 |                        -0.154 |
| stoxx50_since_close_9et                      |               0.595 |                        -0.139 |
| stoxx50_open_to_9et                          |               0.566 |                        -0.097 |
| dax_open_to_9et (residual after SPY gap)     |              -0.000 |                         0.036 |
| stoxx50_open_to_9et (residual after SPY gap) |               0.000 |                        -0.053 |

(|r| > 0.076 is roughly significant at 5% for n=689.)

## Expanding-window logistic regression (refit every 20 days, first 200 days burn-in)

| features                    |   n_oos |   auc |   auc_lo |   auc_hi |   auc_perm_p |
|:----------------------------|--------:|------:|---------:|---------:|-------------:|
| A: Europe open gap          | 489.000 | 0.526 |    0.479 |    0.567 |        0.156 |
| B: A + Europe open→09:00 ET | 489.000 | 0.493 |    0.441 |    0.534 |        0.622 |
| A + SPY gap                 | 489.000 | 0.515 |    0.469 |    0.559 |        0.274 |
| B + SPY gap                 | 489.000 | 0.478 |    0.424 |    0.522 |        0.810 |

AUC(B) − AUC(A) = -0.033, 95% block-bootstrap CI [-0.079, +0.003], P(diff ≤ 0) = 0.964.

Caveat: ~2 years is a small sample; treat this as an estimate of the information lost by using the European open instead of the 09:00 ET level, not as a model.