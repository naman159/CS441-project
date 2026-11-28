"""Generic experiment runner for the follow-up prediction tasks.

Task 1 (original, src/run_experiments.py): sign of SPY open->close.  Result: null.
Task 2 "gap":  sign / size of the U.S. opening gap  log(SPY open_T / close_{T-1}),
               predicted from information available before 09:30 ET.
Task 3 "vol":  size of the U.S. trading day, log(SPY high_T / low_T),
               predicted at 09:30 ET.

    python -m src.tasks gap
    python -m src.tasks vol
    python -m src.tasks all

Each task writes results/<task>/ (CSVs + summary.md). Same protocol as the main
pipeline: tune by expanding-window CV on 2011-2022, touch the 2023-2026 test
set once, block-bootstrap CIs, permutation / bootstrap p-values, Holm across
feature sets, plus a yearly walk-forward of the main feature set.
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config as C
from . import evaluate as E
from . import features as F
from . import models as M
from .data import load_daily


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def md(df, fmt=".3f"):
    return df.to_markdown(floatfmt=fmt)


# --------------------------------------------------------------------------- #
# Extra columns
# --------------------------------------------------------------------------- #
def add_task_columns(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    spy = load_daily("SPY")
    rng = np.log(spy["High"] / spy["Low"])
    d["target_gap"] = d["spy_gap"]
    d["y_gap"] = (d["spy_gap"] > 0).astype(int)
    d["target_range"] = np.log(rng.reindex(d.index))          # log of the day's high/low range
    d["range_lag"] = np.log(rng.shift(1).reindex(d.index))    # yesterday's range (HAR-style)
    d["range_lag5"] = np.log(rng.rolling(5).mean().shift(1).reindex(d.index))
    d["range_lag22"] = np.log(rng.rolling(22).mean().shift(1).reindex(d.index))
    # Absolute overnight moves (magnitude, not direction) for the volatility task.
    for c in [c for c in d.columns if c.endswith(("_ret", "_oc", "_gap", "_lag"))
              and not c.startswith(("spy_", "target", "range"))] + \
             [c for c in d.columns if c.startswith(("pre_", "on_", "fut_")) and not c.endswith("_missing")]:
        d[f"abs_{c}"] = d[c].abs()
    d["abs_spy_gap"] = d["spy_gap"].abs()
    return d.dropna(subset=["target_range", "range_lag", "range_lag22"])


def task_groups(d):
    g = F.feature_groups(d.columns)
    g["abs_asia"] = [f"abs_{c}" for c in g["asia"] if f"abs_{c}" in d]
    g["abs_europe_open"] = [f"abs_{c}" for c in g["europe_open"] if f"abs_{c}" in d] + \
        [c for c in g["europe_open"] if c.endswith("_closed")]
    g["abs_europe_preopen"] = [f"abs_{c}" for c in g["europe_preopen"] + g["europe_overnight"]
                               if f"abs_{c}" in d]
    g["abs_us_gap"] = ["abs_spy_gap"]
    g["abs_us_premarket"] = ["abs_pre_spx"]
    g["vol_base"] = ["spy_rv5", "spy_rv20", "vix_lag", "vix_chg_lag",
                     "range_lag", "range_lag5", "range_lag22"]
    return {k: [c for c in v if c in d] for k, v in g.items()}


# Information sets, ordered by when they become available (ET).
GAP_SETS = {
    "Prior-day U.S. only (16:00 ET)":                    ["us_lag"],
    "Asia cash closes (~04:00 ET)":                      ["asia", "us_lag"],
    "Europe cash open only (~03:00 ET)":                 ["europe_open", "europe_lag", "us_lag"],
    "Asia + Europe cash open (~04:00 ET) [MAIN]":        ["asia", "europe_open", "europe_lag", "us_lag"],
    "+ Europe index level at 09:25 ET":                  ["asia", "europe_open", "europe_lag", "us_lag",
                                                          "europe_preopen", "europe_overnight"],
    "Benchmark: S&P futures at 09:25 ET":                ["us_premarket"],
    "Benchmark + all international":                     ["asia", "europe_open", "europe_lag", "us_lag",
                                                          "europe_preopen", "europe_overnight", "us_premarket"],
}
GAP_MAIN = "Asia + Europe cash open (~04:00 ET) [MAIN]"

VOL_SETS = {
    "HAR baseline: prior ranges + realized vol + VIX":   ["vol_base"],
    "+ |Asia| overnight moves":                          ["vol_base", "abs_asia"],
    "+ |Asia| + |Europe open|  [MAIN, ~04:00 ET]":       ["vol_base", "abs_asia", "abs_europe_open"],
    "+ |Europe at 09:25 ET|":                            ["vol_base", "abs_asia", "abs_europe_open",
                                                          "abs_europe_preopen"],
    "+ |U.S. opening gap| (known at 09:30)":             ["vol_base", "abs_asia", "abs_europe_open",
                                                          "abs_europe_preopen", "abs_us_gap"],
    "International magnitudes only (no U.S. vol info)":  ["abs_asia", "abs_europe_open", "abs_europe_preopen"],
}
VOL_MAIN = "+ |Asia| + |Europe open|  [MAIN, ~04:00 ET]"


# --------------------------------------------------------------------------- #
# Runners
# --------------------------------------------------------------------------- #
def _clf_eval(name, est, grid, tr, te, cols, ycol):
    params, cv, folds = M.tune(est, grid, tr[cols].values, tr[ycol].values)
    m = M.fit(est, params, tr[cols].values, tr[ycol].values)
    s = M.score(m, te[cols].values)
    proba = M.has_proba(m)
    maj = int(tr[ycol].mean() > 0.5)
    rep, _ = E.classification_report(te[ycol].values, s, 0.5 if proba else 0.0,
                                     np.full(len(te), maj), proba=proba)
    rep.update(cv_auc=cv, params=json.dumps(params))
    return rep, s, m


def _reg_eval(est, grid, tr, te, cols, ycol):
    params, _, _ = M.tune(est, grid, tr[cols].values, tr[ycol].values, task="reg")
    m = M.fit(est, params, tr[cols].values, tr[ycol].values)
    p = m.predict(te[cols].values)
    return E.regression_report(te[ycol].values, p, tr[ycol].mean()), p, m


def _baseline_mse_test(y, p_model, p_base, n_boot=2000, block=10):
    """Block-bootstrap p-value for H0: model MSE >= baseline MSE."""
    rng = np.random.default_rng(C.SEED)
    em, eb = (y - p_model) ** 2, (y - p_base) ** 2
    diffs = [eb[i].mean() - em[i].mean() for i in
             (E._block_indices(len(y), block, rng) for _ in range(n_boot))]
    diffs = np.array(diffs)
    return float((diffs <= 0).mean()), np.percentile(diffs, [2.5, 97.5])


def walk_forward(d, cols, ycol, kind, first_year=2015):
    out = []
    for yr in range(first_year, d.index[-1].year + 1):
        tr, te = d.loc[: f"{yr-1}-12-31"], d.loc[f"{yr}-01-01": f"{yr}-12-31"]
        if kind == "clf":
            est, grid = M.classifiers()["LogReg"]
            p, _, _ = M.tune(est, grid, tr[cols].values, tr[ycol].values, n_splits=4)
            m = M.fit(est, p, tr[cols].values, tr[ycol].values)
            s = M.score(m, te[cols].values)
        else:
            est, grid = M.regressors()["Ridge"]
            p, _, _ = M.tune(est, grid, tr[cols].values, tr[ycol].values, task="reg", n_splits=4)
            m = M.fit(est, p, tr[cols].values, tr[ycol].values)
            s = m.predict(te[cols].values)
        out.append(pd.DataFrame({"date": te.index, "year": yr, "pred": s, "y": te[ycol].values,
                                 "train_mean": tr[ycol].mean()}))
    return pd.concat(out, ignore_index=True)


def run_gap(d):
    out = C.RESULTS_DIR / "gap"
    out.mkdir(parents=True, exist_ok=True)
    g = task_groups(d)
    tr, te = F.split(d)
    L = ["# Task 2: predicting the U.S. opening gap\n",
         "Target: sign (classification) and size (regression) of log(SPY open_T / SPY close_{T−1}). "
         "All inputs are observable before 09:30 ET. The main model uses only **cash index data from "
         "free daily feeds** (Asian closes, European opens / prior closes, prior U.S. day). The 09:25 ET "
         "European level comes from minute CFDs, which track the cash indices at r = 0.98–0.99 "
         "(`results/histdata_validation.csv`). S&P futures are an *upper-bound benchmark*, not a model input.\n",
         f"Train/CV {tr.index[0].date()}–{tr.index[-1].date()} (n={len(tr)}); test "
         f"{te.index[0].date()}–{te.index[-1].date()} (n={len(te)}); test gap-up rate {te.y_gap.mean():.3f}.\n"]

    # --- all classifiers on the main set ---
    cols = F.cols_for(g, GAP_SETS[GAP_MAIN])
    rows, scores = [], {}
    for name, (est, grid) in M.classifiers().items():
        rep, s, _ = _clf_eval(name, est, grid, tr, te, cols, "y_gap")
        rep["model"] = name
        rows.append(rep)
        scores[name] = s
        log(f"  gap clf {name:15s} auc={rep['auc']:.3f} acc={rep['accuracy']:.3f}")
    clf = pd.DataFrame(rows).set_index("model")
    clf.to_csv(out / "classification_main.csv")
    L += ["## Classifiers on the main (cash, ~04:00 ET) feature set\n",
          md(clf[["accuracy", "auc", "auc_lo", "auc_hi", "auc_perm_p", "mcnemar_p_vs_majority",
                  "precision", "recall", "f1", "cv_auc"]])]

    # --- information sets: LogReg + Ridge (+GBM) ---
    rows = []
    for setname, gs in GAP_SETS.items():
        cols = F.cols_for(g, gs)
        for mname in ["LogReg", next(k for k in M.classifiers() if k.startswith("GBM"))]:
            est, grid = M.classifiers()[mname]
            rep, _, _ = _clf_eval(mname, est, grid, tr, te, cols, "y_gap")
            rows.append({"feature_set": setname, "model": mname, "n_features": len(cols),
                         **{k: rep[k] for k in ["accuracy", "auc", "auc_lo", "auc_hi", "auc_perm_p",
                                                "mcnemar_p_vs_majority", "cv_auc"]}})
        est, grid = M.regressors()["Ridge"]
        rr, _, _ = _reg_eval(est, grid, tr, te, cols, "target_gap")
        rows[-1].update(ridge_oos_r2=rr["oos_r2_vs_train_mean"], ridge_corr=rr["corr"],
                        ridge_p=rr["boot_p_mse_not_better"])
        rows[-2].update(ridge_oos_r2=rr["oos_r2_vs_train_mean"], ridge_corr=rr["corr"],
                        ridge_p=rr["boot_p_mse_not_better"])
        log(f"  gap set {setname:45s} auc={rows[-2]['auc']:.3f} r2={rr['oos_r2_vs_train_mean']:.3f}")
    sets = pd.DataFrame(rows)
    sets["auc_p_holm"] = E.holm(sets["auc_perm_p"])
    sets.to_csv(out / "information_sets.csv", index=False)
    L += ["\n## Information sets (test 2023–2026)\n",
          md(sets.set_index(["feature_set", "model"])[["accuracy", "auc", "auc_lo", "auc_hi",
                                                       "auc_p_holm", "ridge_oos_r2", "ridge_p"]])]

    # --- what the main model leans on ---
    cols = F.cols_for(g, GAP_SETS[GAP_MAIN])
    est, grid = M.classifiers()["LogReg"]
    p, _, _ = M.tune(est, grid, tr[cols].values, tr["y_gap"].values)
    m = M.fit(est, p, tr[cols].values, tr["y_gap"].values)
    coef = pd.Series(m.named_steps["m"].coef_[0], index=cols).sort_values(key=np.abs, ascending=False)
    coef.to_csv(out / "logreg_coefficients.csv")
    L += ["\n## Main model: standardized logistic-regression coefficients (top 10)\n",
          md(coef.head(10).to_frame("std_coef"), ".3f")]

    # --- walk-forward ---
    wf = walk_forward(d, cols, "y_gap", "clf")
    wf.to_csv(out / "walk_forward.csv", index=False)
    by = wf.groupby("year").apply(lambda x: pd.Series({
        "n": len(x), "auc": roc_auc_score(x.y, x.pred), "accuracy": ((x.pred > .5) == x.y).mean(),
        "always_up": max(x.y.mean(), 1 - x.y.mean())}), include_groups=False)
    by.to_csv(out / "walk_forward_by_year.csv")
    lo, hi = E.auc_ci(wf.y.values, wf.pred.values)
    L += ["\n## Walk-forward (main set, LogReg, refit each January)\n",
          f"Pooled 2015–2026: AUC {roc_auc_score(wf.y, wf.pred):.3f} [{lo:.3f}, {hi:.3f}], accuracy "
          f"{((wf.pred > .5) == wf.y).mean():.3f} vs always-up {max(wf.y.mean(), 1 - wf.y.mean()):.3f}.\n",
          md(by)]
    (out / "summary.md").write_text("\n".join(L))
    log("gap done")


def run_vol(d):
    out = C.RESULTS_DIR / "vol"
    out.mkdir(parents=True, exist_ok=True)
    g = task_groups(d)
    tr, te = F.split(d)
    y = "target_range"
    L = ["# Task 3: predicting the size of the U.S. trading day\n",
         "Target: log(SPY high_T / low_T), the log of the day's intraday range. Prediction made at "
         "09:30 ET. Baseline: a HAR-style model (yesterday's, 5-day and 22-day average range, "
         "realized volatility, VIX). Question: do *magnitudes* of overnight international moves add "
         "information beyond U.S. volatility measures?\n",
         f"Train/CV {tr.index[0].date()}–{tr.index[-1].date()} (n={len(tr)}); test "
         f"{te.index[0].date()}–{te.index[-1].date()} (n={len(te)}).\n"]
    base_cols = F.cols_for(g, VOL_SETS["HAR baseline: prior ranges + realized vol + VIX"])
    rows, preds = [], {}
    est_r, grid_r = M.regressors()["Ridge"]
    _, p_base, _ = _reg_eval(est_r, grid_r, tr, te, base_cols, y)
    for setname, gs in VOL_SETS.items():
        cols = F.cols_for(g, gs)
        for mname, (est, grid) in M.regressors().items():
            rep, p, _ = _reg_eval(est, grid, tr, te, cols, y)
            pv, ci = _baseline_mse_test(te[y].values, p, p_base)
            e_base = ((te[y].values - p_base) ** 2).sum()
            rows.append({"feature_set": setname, "model": mname, "n_features": len(cols),
                         "oos_r2": rep["oos_r2_vs_train_mean"], "corr": rep["corr"],
                         "r2_gain_vs_HAR": 1 - ((te[y].values - p) ** 2).sum() / e_base,
                         "p_not_better_than_HAR": pv})
            preds[(setname, mname)] = p
            log(f"  vol {setname:50s} {mname:16s} r2={rep['oos_r2_vs_train_mean']:.3f} "
                f"gain={rows[-1]['r2_gain_vs_HAR']:+.3f} p={pv:.3f}")
    res = pd.DataFrame(rows)
    res.to_csv(out / "results.csv", index=False)
    L += ["## Test-set results\n",
          "`oos_r2`: out-of-sample R² vs. the training mean. `r2_gain_vs_HAR`: reduction in squared "
          "error relative to the ridge HAR baseline. `p_not_better_than_HAR`: block-bootstrap p-value.\n",
          md(res.set_index(["feature_set", "model"]).drop(columns="n_features"), ".4f")]
    cols = F.cols_for(g, VOL_SETS[VOL_MAIN])
    est, grid = M.regressors()["Ridge"]
    p, _, _ = M.tune(est, grid, tr[cols].values, tr[y].values, task="reg")
    m = M.fit(est, p, tr[cols].values, tr[y].values)
    coef = pd.Series(m.named_steps["m"].coef_, index=cols).sort_values(key=np.abs, ascending=False)
    coef.to_csv(out / "ridge_coefficients.csv")
    L += ["\n## Main model: standardized ridge coefficients (top 12)\n", md(coef.head(12).to_frame("coef"), ".4f")]
    # walk-forward: main vs HAR
    wf_m = walk_forward(d, cols, y, "reg")
    wf_b = walk_forward(d, base_cols, y, "reg")
    wf = wf_m.assign(pred_har=wf_b.pred.values)
    wf.to_csv(out / "walk_forward.csv", index=False)
    by = wf.groupby("year").apply(lambda x: pd.Series({
        "n": len(x),
        "r2_main": 1 - ((x.y - x.pred) ** 2).sum() / ((x.y - x.train_mean) ** 2).sum(),
        "r2_har": 1 - ((x.y - x.pred_har) ** 2).sum() / ((x.y - x.train_mean) ** 2).sum()}),
        include_groups=False)
    by["gain"] = by.r2_main - by.r2_har
    by.to_csv(out / "walk_forward_by_year.csv")
    pv, ci = _baseline_mse_test(wf.y.values, wf.pred.values, wf.pred_har.values)
    L += ["\n## Walk-forward 2015–2026 (ridge, refit each January): main vs. HAR\n",
          f"Pooled MSE reduction vs HAR 95% CI [{ci[0]:.5f}, {ci[1]:.5f}], p = {pv:.3f}. "
          f"Years where main beats HAR: {(by.gain > 0).sum()}/{len(by)}.\n", md(by, ".3f")]
    (out / "summary.md").write_text("\n".join(L))
    log("vol done")


def load_task_data():
    d = pd.read_parquet(C.PROCESSED) if C.PROCESSED.exists() else F.build_dataset()
    return add_task_columns(d)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["gap", "vol", "all"])
    a = ap.parse_args()
    d = load_task_data()
    log(f"data {d.index[0].date()}..{d.index[-1].date()} n={len(d)}")
    if a.task in ("gap", "all"):
        run_gap(d)
    if a.task in ("vol", "all"):
        run_vol(d)
