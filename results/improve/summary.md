# Trying to improve the models

**Selection used 2011–2022 only.** Each candidate (feature recipe × model) was scored by a yearly walk-forward inside the training period (refit on all earlier years, predict 2016, …, 2022; 1,760 validation days). Hyper-parameters were fixed before running. Only the baseline and the single best candidate per target were then scored on the 2023–2026 test set, once.

Feature recipes: `base` (existing features), `regional` (+ equal-weight Asia / Europe averages), `volnorm` (each move ÷ its trailing 60-day volatility), `regime` (+ move × VIX-above-normal interactions), `beta` (+ trailing 120-day beta of the U.S. gap on each region, and beta × today's move — the correlation analysis as features).

## Open→close direction (Task 1, spec features)

Validation 2016–2022, top 8 of 35 candidates (baseline: `base` + `LogReg (C=0.1)`, val AUC 0.497):

| recipe   | model                        |   n_features |   val_auc |   val_acc |   val_worst_year_auc |
|:---------|:-----------------------------|-------------:|----------:|----------:|---------------------:|
| regional | HistGB (shallow)             |           29 |     0.526 |     0.533 |                0.470 |
| volnorm  | HistGB (shallow)             |           25 |     0.523 |     0.531 |                0.422 |
| base     | HistGB (shallow)             |           25 |     0.523 |     0.524 |                0.467 |
| regional | Ensemble (LogReg+HistGB+MLP) |           29 |     0.522 |     0.528 |                0.474 |
| regional | RandomForest                 |           29 |     0.519 |     0.538 |                0.484 |
| volnorm  | LogReg L1 (C=0.05)           |           25 |     0.515 |     0.533 |                0.487 |
| regime   | LogReg L1 (C=0.05)           |           37 |     0.515 |     0.533 |                0.496 |
| volnorm  | RandomForest                 |           25 |     0.514 |     0.524 |                0.465 |

Best model per recipe (validation AUC):

|   regional |   volnorm |   base |   regime |   beta |
|-----------:|----------:|-------:|---------:|-------:|
|      0.526 |     0.523 |  0.523 |    0.515 |  0.513 |

Best model per model type (validation AUC):

|   HistGB (shallow) |   Ensemble (LogReg+HistGB+MLP) |   RandomForest |   LogReg L1 (C=0.05) |   MLP (16) |   LogReg (C=0.1) |   Spline LogReg (GAM-like) |
|-------------------:|-------------------------------:|---------------:|---------------------:|-----------:|-----------------:|---------------------------:|
|              0.526 |                          0.522 |          0.519 |                0.515 |      0.512 |            0.510 |                      0.501 |

**Test 2023–2026 (evaluated once):**

| which    | recipe   | model            |   test_auc |   auc_lo |   auc_hi |   test_acc |   always_majority_acc |   p_auc_gain |   gain_lo |   gain_hi |
|:---------|:---------|:-----------------|-----------:|---------:|---------:|-----------:|----------------------:|-------------:|----------:|----------:|
| baseline | base     | LogReg (C=0.1)   |      0.512 |    0.470 |    0.550 |      0.521 |                 0.542 |      nan     |   nan     |   nan     |
| best     | regional | HistGB (shallow) |      0.490 |    0.452 |    0.522 |      0.522 |                 0.542 |        0.848 |    -0.065 |     0.019 |

## Opening gap, cash data by ~04:00 ET (Task 2 main)

Validation 2016–2022, top 8 of 35 candidates (baseline: `base` + `LogReg (C=0.1)`, val AUC 0.742):

| recipe   | model                        |   n_features |   val_auc |   val_acc |   val_worst_year_auc |
|:---------|:-----------------------------|-------------:|----------:|----------:|---------------------:|
| volnorm  | LogReg L1 (C=0.05)           |           23 |     0.752 |     0.687 |                0.695 |
| beta     | Ensemble (LogReg+HistGB+MLP) |           33 |     0.750 |     0.686 |                0.690 |
| volnorm  | Spline LogReg (GAM-like)     |           23 |     0.749 |     0.686 |                0.697 |
| base     | Ensemble (LogReg+HistGB+MLP) |           23 |     0.749 |     0.675 |                0.696 |
| volnorm  | Ensemble (LogReg+HistGB+MLP) |           23 |     0.749 |     0.683 |                0.700 |
| volnorm  | LogReg (C=0.1)               |           23 |     0.747 |     0.680 |                0.692 |
| volnorm  | RandomForest                 |           23 |     0.747 |     0.679 |                0.702 |
| base     | HistGB (shallow)             |           23 |     0.746 |     0.680 |                0.700 |

Best model per recipe (validation AUC):

|   volnorm |   beta |   base |   regional |   regime |
|----------:|-------:|-------:|-----------:|---------:|
|     0.752 |  0.750 |  0.749 |      0.746 |    0.743 |

Best model per model type (validation AUC):

|   LogReg L1 (C=0.05) |   Ensemble (LogReg+HistGB+MLP) |   Spline LogReg (GAM-like) |   LogReg (C=0.1) |   RandomForest |   HistGB (shallow) |   MLP (16) |
|---------------------:|-------------------------------:|---------------------------:|-----------------:|---------------:|-------------------:|-----------:|
|                0.752 |                          0.750 |                      0.749 |            0.747 |          0.747 |              0.746 |      0.732 |

**Test 2023–2026 (evaluated once):**

| which    | recipe   | model              |   test_auc |   auc_lo |   auc_hi |   test_acc |   always_majority_acc |   p_auc_gain |   gain_lo |   gain_hi |
|:---------|:---------|:-------------------|-----------:|---------:|---------:|-----------:|----------------------:|-------------:|----------:|----------:|
| baseline | base     | LogReg (C=0.1)     |      0.730 |    0.694 |    0.766 |      0.676 |                 0.574 |      nan     |   nan     |   nan     |
| best     | volnorm  | LogReg L1 (C=0.05) |      0.729 |    0.695 |    0.766 |      0.681 |                 0.574 |        0.495 |    -0.011 |     0.011 |

## Opening gap, + Europe at 09:25 ET

Validation 2016–2022, top 8 of 35 candidates (baseline: `base` + `LogReg (C=0.1)`, val AUC 0.890):

| recipe   | model                        |   n_features |   val_auc |   val_acc |   val_worst_year_auc |
|:---------|:-----------------------------|-------------:|----------:|----------:|---------------------:|
| base     | HistGB (shallow)             |           35 |     0.893 |     0.812 |                0.828 |
| beta     | HistGB (shallow)             |           48 |     0.893 |     0.812 |                0.829 |
| base     | Ensemble (LogReg+HistGB+MLP) |           35 |     0.893 |     0.806 |                0.840 |
| regional | HistGB (shallow)             |           40 |     0.892 |     0.817 |                0.827 |
| beta     | LogReg L1 (C=0.05)           |           48 |     0.892 |     0.804 |                0.836 |
| regional | LogReg L1 (C=0.05)           |           40 |     0.892 |     0.802 |                0.836 |
| base     | LogReg L1 (C=0.05)           |           35 |     0.892 |     0.802 |                0.836 |
| volnorm  | HistGB (shallow)             |           35 |     0.892 |     0.809 |                0.837 |

Best model per recipe (validation AUC):

|   base |   beta |   regional |   volnorm |   regime |
|-------:|-------:|-----------:|----------:|---------:|
|  0.893 |  0.893 |      0.892 |     0.892 |    0.892 |

Best model per model type (validation AUC):

|   HistGB (shallow) |   Ensemble (LogReg+HistGB+MLP) |   LogReg L1 (C=0.05) |   Spline LogReg (GAM-like) |   LogReg (C=0.1) |   RandomForest |   MLP (16) |
|-------------------:|-------------------------------:|---------------------:|---------------------------:|-----------------:|---------------:|-----------:|
|              0.893 |                          0.893 |                0.892 |                      0.892 |            0.891 |          0.890 |      0.879 |

**Test 2023–2026 (evaluated once):**

| which    | recipe   | model            |   test_auc |   auc_lo |   auc_hi |   test_acc |   always_majority_acc |   p_auc_gain |   gain_lo |   gain_hi |
|:---------|:---------|:-----------------|-----------:|---------:|---------:|-----------:|----------------------:|-------------:|----------:|----------:|
| baseline | base     | LogReg (C=0.1)   |      0.829 |    0.802 |    0.855 |      0.750 |                 0.574 |      nan     |   nan     |   nan     |
| best     | base     | HistGB (shallow) |      0.822 |    0.793 |    0.848 |      0.749 |                 0.574 |        0.943 |    -0.015 |     0.001 |
