# Task 4: gap decomposition (pre-registered)

See `preregistration.md` for the hypotheses, written before the test set was examined.

## Verdict on the held-out test set

* H1 (residual gap continues): rho = +0.004, p = 0.446 → **not supported**
* H2 (big residual gaps continue): 51.8% of 197 days, p = 0.335 → **not supported**
* H3 (explained gap related to open→close, two-sided): rho = -0.037, p = 0.255

International markets explain 23% of the variance of the U.S. opening gap on the test set (out of sample).

## Train vs. test

|                            |   train 2013–2022 (exploration) |   TEST 2023–2026 |
|:---------------------------|--------------------------------:|-----------------:|
| n                          |                        2518.000 |          971.000 |
| rho_total_gap_vs_oc        |                           0.062 |           -0.028 |
| H1_rho_residual_vs_oc      |                           0.058 |            0.004 |
| H1_p                       |                           0.002 |            0.446 |
| H2_n_big                   |                         504.000 |          197.000 |
| H2_continuation_rate       |                           0.577 |            0.518 |
| H2_p                       |                           0.000 |            0.335 |
| H3_rho_explained_vs_oc     |                           0.014 |           -0.037 |
| H3_p                       |                           0.476 |            0.255 |
| explained_share_of_gap_var |                           0.385 |            0.230 |

## Test by year (Spearman)

|   Date |       n |   rho_residual_vs_oc |   rho_explained_vs_oc |
|-------:|--------:|---------------------:|----------------------:|
|   2023 | 250.000 |               -0.065 |                 0.019 |
|   2024 | 252.000 |                0.027 |                 0.000 |
|   2025 | 250.000 |               -0.038 |                -0.078 |
|   2026 | 219.000 |                0.117 |                -0.069 |