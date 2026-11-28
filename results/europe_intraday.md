# Europe at the U.S. open: supplementary experiment

Window: 2024-01-22 – 2026-11-13 (680 U.S. trading days with hourly European data). Europe level taken at the last hourly bar ending ≤ 09:30 ET.

## Correlations

| feature                                      |   corr_with_spy_gap |   corr_with_spy_open_to_close |
|:---------------------------------------------|--------------------:|------------------------------:|
| dax_gap                                      |               0.381 |                        -0.182 |
| cac_gap                                      |               0.359 |                        -0.234 |
| dax_since_close_9et                          |               0.557 |                        -0.155 |
| dax_open_to_9et                              |               0.324 |                        -0.007 |
| cac_since_close_9et                          |               0.531 |                        -0.175 |
| cac_open_to_9et                              |               0.355 |                         0.012 |
| ftse_since_close_9et                         |               0.490 |                        -0.171 |
| stoxx50_since_close_9et                      |               0.603 |                        -0.156 |
| stoxx50_open_to_9et                          |               0.573 |                        -0.112 |
| dax_open_to_9et (residual after SPY gap)     |               0.000 |                         0.022 |
| stoxx50_open_to_9et (residual after SPY gap) |               0.000 |                        -0.077 |

(|r| > 0.077 is roughly significant at 5% for n=680.)

## Expanding-window logistic regression (refit every 20 days, first 200 days burn-in)

| features                    |   n_oos |   auc |   auc_lo |   auc_hi |   auc_perm_p |
|:----------------------------|--------:|------:|---------:|---------:|-------------:|
| A: Europe open gap          | 480.000 | 0.525 |    0.482 |    0.569 |        0.165 |
| B: A + Europe open→09:00 ET | 480.000 | 0.492 |    0.441 |    0.535 |        0.603 |
| A + SPY gap                 | 480.000 | 0.516 |    0.472 |    0.561 |        0.260 |
| B + SPY gap                 | 480.000 | 0.481 |    0.429 |    0.526 |        0.762 |

AUC(B) − AUC(A) = -0.033, 95% block-bootstrap CI [-0.079, +0.004], P(diff ≤ 0) = 0.960.

Caveat: ~2 years is a small sample; treat this as an estimate of the information lost by using the European open instead of the 09:00 ET level, not as a model.