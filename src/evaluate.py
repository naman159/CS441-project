"""Metrics + significance tests.

The reviewer expects results near the majority baseline, so every headline
number comes with a test against the right null:

  * AUC vs 0.5            : label-permutation p-value + moving-block bootstrap CI
  * accuracy vs baseline  : exact McNemar test on paired per-day correctness
  * accuracy vs 50%       : one-sided exact binomial test
  * regression vs naive   : out-of-sample R^2 and block-bootstrap p-value on MSE diff
  * many models / ablations: Holm correction across the family
Block bootstrap (blocks of 10 trading days) respects volatility clustering.
"""

import numpy as np
from scipy import stats
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score, brier_score_loss)

from .config import SEED


def _block_indices(n, block, rng):
    starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
    return np.concatenate([np.arange(s, s + block) for s in starts])[:n]


def auc_ci(y, s, n_boot=2000, block=10, seed=SEED):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = _block_indices(len(y), block, rng)
        if y[i].min() == y[i].max():
            continue
        vals.append(roc_auc_score(y[i], s[i]))
    return np.percentile(vals, [2.5, 97.5])


def auc_perm_p(y, s, n_perm=2000, seed=SEED):
    """One-sided p-value for H0: AUC = 0.5 (scores carry no information)."""
    rng = np.random.default_rng(seed)
    obs = roc_auc_score(y, s)
    null = np.array([roc_auc_score(rng.permutation(y), s) for _ in range(n_perm)])
    return (1 + (null >= obs).sum()) / (1 + n_perm)


def mcnemar_exact(y, pred_a, pred_b):
    """Two-sided exact McNemar: does model a's accuracy differ from b's?"""
    a_ok, b_ok = pred_a == y, pred_b == y
    n01 = int((a_ok & ~b_ok).sum())
    n10 = int((~a_ok & b_ok).sum())
    if n01 + n10 == 0:
        return 1.0, n01, n10
    p = stats.binomtest(n01, n01 + n10, 0.5).pvalue
    return float(p), n01, n10


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def classification_report(y, s, threshold, baseline_pred=None, proba=True):
    pred = (s > threshold).astype(int)
    out = {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "pct_pred_up": pred.mean(),
        "auc": roc_auc_score(y, s) if np.unique(s).size > 1 else 0.5,
        "binom_p_vs_50": stats.binomtest(int((pred == y).sum()), len(y), 0.5,
                                         alternative="greater").pvalue,
    }
    if np.unique(s).size > 1:
        lo, hi = auc_ci(y, s)
        out.update(auc_lo=lo, auc_hi=hi, auc_perm_p=auc_perm_p(y, s))
    else:
        out.update(auc_lo=0.5, auc_hi=0.5, auc_perm_p=1.0)
    if proba:
        out["brier"] = brier_score_loss(y, np.clip(s, 0, 1))
    if baseline_pred is not None:
        p, n01, n10 = mcnemar_exact(y, pred, baseline_pred)
        out.update(mcnemar_p_vs_majority=p, wins_vs_majority=n01, losses_vs_majority=n10)
    return out, pred


def regression_report(y, yhat, y_train_mean, n_boot=2000, block=10, seed=SEED):
    e_m, e_0, e_mu = (y - yhat) ** 2, y ** 2, (y - y_train_mean) ** 2
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        i = _block_indices(len(y), block, rng)
        diffs.append(e_mu[i].mean() - e_m[i].mean())
    diffs = np.array(diffs)
    return {
        "rmse_bps": np.sqrt(e_m.mean()) * 1e4,
        "mae_bps": np.abs(y - yhat).mean() * 1e4,
        "oos_r2_vs_train_mean": 1 - e_m.sum() / e_mu.sum(),
        "oos_r2_vs_zero": 1 - e_m.sum() / e_0.sum(),
        "sign_accuracy": np.mean(np.sign(yhat) == np.sign(y)),
        "corr": np.corrcoef(yhat, y)[0, 1] if np.std(yhat) > 0 else 0.0,
        "boot_p_mse_not_better": float((diffs <= 0).mean()),
    }


def strategy(ret_oc, signal, cost_bps=1.0):
    """Trade SPY open->close. signal in {-1,0,1}. cost charged per side traded."""
    gross = signal * (np.exp(ret_oc) - 1)
    net = gross - 2 * cost_bps * 1e-4 * np.abs(signal)
    ann = 252
    sharpe = net.mean() / net.std() * np.sqrt(ann) if net.std() > 0 else 0.0
    return {"ann_return": net.mean() * ann, "ann_vol": net.std() * np.sqrt(ann),
            "sharpe": sharpe, "hit_rate": np.mean(gross[signal != 0] > 0) if (signal != 0).any() else np.nan,
            "days_in_market": np.mean(signal != 0)}, net
