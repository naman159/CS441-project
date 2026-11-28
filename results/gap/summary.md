# Task 2: predicting the U.S. opening gap

Target: sign (classification) and size (regression) of log(SPY open_T / SPY close_{T−1}). All inputs are observable before 09:30 ET. The main model uses only **cash index data from free daily feeds** (Asian closes, European opens / prior closes, prior U.S. day). The 09:25 ET European level comes from minute CFDs, which track the cash indices at r = 0.98–0.99 (`results/histdata_validation.csv`). S&P futures are an *upper-bound benchmark*, not a model input.

Train/CV 2011-01-03–2022-12-30 (n=3020); test 2023-01-03–2026-11-13 (n=971); test gap-up rate 0.574.

## Classifiers on the main (cash, ~04:00 ET) feature set

| model        |   accuracy |   auc |   auc_lo |   auc_hi |   auc_perm_p |   mcnemar_p_vs_majority |   precision |   recall |    f1 |   cv_auc |
|:-------------|-----------:|------:|---------:|---------:|-------------:|------------------------:|------------:|---------:|------:|---------:|
| LogReg       |      0.669 | 0.726 |    0.689 |    0.762 |        0.000 |                   0.000 |       0.704 |    0.731 | 0.717 |    0.751 |
| KNN          |      0.642 | 0.698 |    0.660 |    0.734 |        0.000 |                   0.000 |       0.667 |    0.749 | 0.706 |    0.734 |
| SVM-RBF      |      0.673 | 0.729 |    0.693 |    0.764 |        0.000 |                   0.000 |       0.707 |    0.732 | 0.720 |    0.744 |
| RandomForest |      0.678 | 0.716 |    0.680 |    0.752 |        0.000 |                   0.000 |       0.705 |    0.752 | 0.728 |    0.747 |
| GBM (HistGB) |      0.671 | 0.718 |    0.682 |    0.755 |        0.000 |                   0.000 |       0.708 |    0.727 | 0.717 |    0.746 |

## Information sets (test 2023–2026)

|                                                                |   accuracy |   auc |   auc_lo |   auc_hi |   auc_p_holm |   ridge_oos_r2 |   ridge_p |
|:---------------------------------------------------------------|-----------:|------:|---------:|---------:|-------------:|---------------:|----------:|
| ('Prior-day U.S. only (16:00 ET)', 'LogReg')                   |      0.570 | 0.511 |    0.472 |    0.544 |        0.534 |          0.002 |     0.285 |
| ('Prior-day U.S. only (16:00 ET)', 'GBM (HistGB)')             |      0.513 | 0.501 |    0.463 |    0.537 |        0.534 |          0.002 |     0.285 |
| ('Asia cash closes (~04:00 ET)', 'LogReg')                     |      0.615 | 0.659 |    0.619 |    0.697 |        0.007 |          0.077 |     0.203 |
| ('Asia cash closes (~04:00 ET)', 'GBM (HistGB)')               |      0.618 | 0.656 |    0.618 |    0.694 |        0.007 |          0.077 |     0.203 |
| ('Europe cash open only (~03:00 ET)', 'LogReg')                |      0.662 | 0.720 |    0.687 |    0.753 |        0.007 |          0.209 |     0.000 |
| ('Europe cash open only (~03:00 ET)', 'GBM (HistGB)')          |      0.647 | 0.705 |    0.671 |    0.739 |        0.007 |          0.209 |     0.000 |
| ('Asia + Europe cash open (~04:00 ET) [MAIN]', 'LogReg')       |      0.669 | 0.726 |    0.689 |    0.762 |        0.007 |          0.223 |     0.000 |
| ('Asia + Europe cash open (~04:00 ET) [MAIN]', 'GBM (HistGB)') |      0.671 | 0.718 |    0.682 |    0.755 |        0.007 |          0.223 |     0.000 |
| ('+ Europe index level at 09:25 ET', 'LogReg')                 |      0.750 | 0.829 |    0.802 |    0.855 |        0.007 |          0.537 |     0.000 |
| ('+ Europe index level at 09:25 ET', 'GBM (HistGB)')           |      0.752 | 0.819 |    0.789 |    0.845 |        0.007 |          0.537 |     0.000 |
| ('Benchmark: S&P futures at 09:25 ET', 'LogReg')               |      0.947 | 0.986 |    0.977 |    0.993 |        0.007 |          0.932 |     0.000 |
| ('Benchmark: S&P futures at 09:25 ET', 'GBM (HistGB)')         |      0.946 | 0.986 |    0.977 |    0.993 |        0.007 |          0.932 |     0.000 |
| ('Benchmark + all international', 'LogReg')                    |      0.937 | 0.984 |    0.976 |    0.991 |        0.007 |          0.934 |     0.000 |
| ('Benchmark + all international', 'GBM (HistGB)')              |      0.949 | 0.987 |    0.980 |    0.992 |        0.007 |          0.934 |     0.000 |

## Main model: standardized logistic-regression coefficients (top 10)

|              |   std_coef |
|:-------------|-----------:|
| dax_gap      |      0.446 |
| cac_gap      |      0.341 |
| hangseng_oc  |      0.248 |
| spy_cc_lag   |     -0.201 |
| nikkei_oc    |      0.165 |
| spy_oc_lag   |     -0.164 |
| hangseng_ret |      0.126 |
| nikkei_ret   |      0.122 |
| spy_cc5_lag  |     -0.108 |
| vix_chg_lag  |      0.065 |

## Walk-forward (main set, LogReg, refit each January)

Pooled 2015–2026: AUC 0.738 [0.720, 0.757], accuracy 0.676 vs always-up 0.553.

|   year |       n |   auc |   accuracy |   always_up |
|-------:|--------:|------:|-----------:|------------:|
|   2015 | 252.000 | 0.746 |      0.667 |       0.504 |
|   2016 | 252.000 | 0.755 |      0.683 |       0.508 |
|   2017 | 251.000 | 0.724 |      0.681 |       0.566 |
|   2018 | 251.000 | 0.760 |      0.693 |       0.562 |
|   2019 | 252.000 | 0.743 |      0.663 |       0.583 |
|   2020 | 253.000 | 0.858 |      0.787 |       0.569 |
|   2021 | 252.000 | 0.707 |      0.675 |       0.611 |
|   2022 | 251.000 | 0.687 |      0.602 |       0.546 |
|   2023 | 250.000 | 0.735 |      0.664 |       0.512 |
|   2024 | 252.000 | 0.687 |      0.631 |       0.611 |
|   2025 | 250.000 | 0.779 |      0.712 |       0.596 |
|   2026 | 219.000 | 0.714 |      0.658 |       0.575 |