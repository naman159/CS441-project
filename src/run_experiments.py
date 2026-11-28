"""End-to-end experiment pipeline.

    python -m src.run_experiments            # everything
    python -m src.run_experiments --quick    # skip walk-forward (faster)

Outputs land in results/ (CSV tables, a markdown summary, predictions).
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from . import config as C
from . import evaluate as E
from . import features as F
from . import models as M
from .data import load_daily


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fmt_table(df, floatfmt=".3f"):
    return df.to_markdown(floatfmt=floatfmt) if hasattr(df, "to_markdown") else df.to_string()


# --------------------------------------------------------------------------- #
def data_audit(d):
    spy, gspc = load_daily("SPY"), load_daily("^GSPC")
    idx = spy.index.intersection(gspc.index)
    lab_spy = spy.loc[idx, "Close"] > spy.loc[idx, "Open"]
    lab_gspc = gspc.loc[idx, "Close"] > gspc.loc[idx, "Open"]
    stale = (gspc["Open"].round(2) == gspc["Close"].shift().round(2))
    rows = []
    for yr in range(d.index[0].year, d.index[-1].year + 1):
        m = idx.year == yr
        rows.append({"year": yr,
                     "gspc_stale_open_pct": 100 * stale[stale.index.year == yr].mean(),
                     "label_agreement_gspc_vs_spy_pct": 100 * (lab_spy[m] == lab_gspc[m]).mean(),
                     "spy_up_rate_pct": 100 * d.loc[str(yr), "y"].mean()})
    audit = pd.DataFrame(rows).set_index("year")
    ftse = load_daily("^FTSE")
    ftse_stale = (ftse["Open"].round(2) == ftse["Close"].shift().round(2)).mean()
    closed = d.filter(like="_closed").mean().mul(100).round(1).to_dict()
    return audit, ftse_stale, closed


def rule_baselines(te, majority_up):
    n = len(te)
    return {
        "Majority (always up)": np.full(n, 1.0 if majority_up else 0.0),
        "Prev-day momentum (SPY O->C on T-1)": (te["spy_oc_lag"] > 0).astype(float).values,
        "Rule: 'if Nikkei up, buy'": (te["nikkei_ret"] > 0).astype(float).values,
        "Rule: follow U.S. opening gap": (te["spy_gap"] > 0).astype(float).values,
    }


def run_classification(tr, te, cols, majority_pred):
    Xtr, ytr = tr[cols].values, tr["y"].values
    Xte, yte = te[cols].values, te["y"].values
    rows, preds, fitted = [], {}, {}
    for name, (est, grid) in M.classifiers().items():
        t0 = time.time()
        params, cv_auc, folds = M.tune(est, grid, Xtr, ytr)
        model = M.fit(est, params, Xtr, ytr)
        s = M.score(model, Xte)
        proba = M.has_proba(model)
        rep, pred = E.classification_report(yte, s, 0.5 if proba else 0.0,
                                            majority_pred, proba=proba)
        rep.update(model=name, cv_auc=cv_auc, last_fold_auc=folds[-1],
                   params=json.dumps(params))
        rows.append(rep)
        preds[name] = s
        fitted[name] = model
        log(f"  {name:18s} cv_auc={cv_auc:.3f} test_auc={rep['auc']:.3f} "
            f"acc={rep['accuracy']:.3f} ({time.time()-t0:.0f}s)")
    return pd.DataFrame(rows).set_index("model"), preds, fitted


def run_ablations(tr, te, groups, majority_pred):
    ests = M.classifiers()
    keep = {k: v for k, v in ests.items() if k == "LogReg" or k.startswith("GBM")}
    rows = []
    for ab_name, gnames in F.ABLATIONS.items():
        if any(not groups[g] for g in gnames):
            continue  # needs minute data that is not available
        cols = F.cols_for(groups, gnames)
        for mname, (est, grid) in keep.items():
            params, cv_auc, _ = M.tune(est, grid, tr[cols].values, tr["y"].values)
            model = M.fit(est, params, tr[cols].values, tr["y"].values)
            s = M.score(model, te[cols].values)
            rep, _ = E.classification_report(te["y"].values, s, 0.5, majority_pred)
            rows.append({"feature_set": ab_name, "model": mname, "n_features": len(cols),
                         "cv_auc": cv_auc, "test_auc": rep["auc"], "auc_lo": rep["auc_lo"],
                         "auc_hi": rep["auc_hi"], "auc_perm_p": rep["auc_perm_p"],
                         "accuracy": rep["accuracy"]})
            log(f"  {ab_name:32s} {mname:15s} test_auc={rep['auc']:.3f} p={rep['auc_perm_p']:.3f}")
    df = pd.DataFrame(rows)
    df["auc_p_holm"] = E.holm(df["auc_perm_p"])
    return df


def run_walk_forward(d, cols, first_year=2015):
    """Expanding window, refit every January, tune only on the past."""
    ests = {k: v for k, v in M.classifiers().items() if k == "LogReg" or k.startswith("GBM")}
    out = []
    for yr in range(first_year, d.index[-1].year + 1):
        tr = d.loc[: f"{yr-1}-12-31"]
        te = d.loc[f"{yr}-01-01": f"{yr}-12-31"]
        for mname, (est, grid) in ests.items():
            params, _, _ = M.tune(est, grid, tr[cols].values, tr["y"].values, n_splits=4)
            model = M.fit(est, params, tr[cols].values, tr["y"].values)
            s = M.score(model, te[cols].values)
            out.append(pd.DataFrame({"date": te.index, "year": yr, "model": mname,
                                     "score": s, "y": te["y"].values,
                                     "ret": te["target_ret"].values}))
        log(f"  walk-forward {yr} done")
    return pd.concat(out, ignore_index=True)


def run_regression(tr, te, cols):
    Xtr, ytr = tr[cols].values, tr["target_ret"].values
    Xte, yte = te[cols].values, te["target_ret"].values
    rows = [{"model": "Zero (predict 0)", **E.regression_report(yte, np.zeros_like(yte), ytr.mean())},
            {"model": "Train mean", **E.regression_report(yte, np.full_like(yte, ytr.mean()), ytr.mean())}]
    for name, (est, grid) in M.regressors().items():
        params, _, _ = M.tune(est, grid, Xtr, ytr, task="reg")
        model = M.fit(est, params, Xtr, ytr)
        rows.append({"model": name, **E.regression_report(yte, model.predict(Xte), ytr.mean()),
                     "params": json.dumps(params)})
        log(f"  {name}: oos_r2={rows[-1]['oos_r2_vs_train_mean']:.4f}")
    return pd.DataFrame(rows).set_index("model")


# --------------------------------------------------------------------------- #
def main(quick=False):
    C.RESULTS_DIR.mkdir(exist_ok=True)
    d = F.build_dataset()
    d.to_parquet(C.PROCESSED)
    tr, te = F.split(d)
    groups = F.feature_groups(d.columns)
    main_groups = F.ABLATIONS[F.MAIN_FEATURE_SET]
    if not groups["europe_preopen"]:
        log("Minute data missing (run `python -m src.histdata`): using daily-only feature set")
        main_groups = F.DAILY_ONLY_MAIN
    cols = F.cols_for(groups, main_groups)
    log(f"train n={len(tr)} test n={len(te)}  main feature set: {F.MAIN_FEATURE_SET} ({len(cols)} cols)")

    audit, ftse_stale, closed = data_audit(d)
    audit.to_csv(C.RESULTS_DIR / "data_audit.csv")

    majority_up = tr["y"].mean() > 0.5
    yte = te["y"].values
    majority_pred = np.full(len(te), int(majority_up))

    # ---- baselines ----
    base_rows = []
    for name, pred in rule_baselines(te, majority_up).items():
        rep, _ = E.classification_report(yte, pred, 0.5, majority_pred, proba=False)
        rep["model"] = name
        base_rows.append(rep)
    baselines = pd.DataFrame(base_rows).set_index("model")

    # ---- main classifiers ----
    log("Classifiers (main feature set):")
    clf, preds, fitted = run_classification(tr, te, cols, majority_pred)
    clf["auc_p_holm"] = E.holm(clf["auc_perm_p"])
    pd.concat([baselines, clf]).to_csv(C.RESULTS_DIR / "classification_test.csv")
    pd.DataFrame({"date": te.index, "y": yte, "ret": te["target_ret"].values,
                  **{k: v for k, v in preds.items()}}).to_csv(
        C.RESULTS_DIR / "test_predictions.csv", index=False)

    # ---- interpretability ----
    lr = fitted["LogReg"]
    coefs = pd.Series(lr.named_steps["m"].coef_[0], index=cols).sort_values(key=np.abs, ascending=False)
    coefs.rename("std_coef").to_csv(C.RESULTS_DIR / "logreg_coefficients.csv")
    gbm_name = next(k for k in fitted if k.startswith("GBM"))
    pi = permutation_importance(fitted[gbm_name], te[cols].values, yte, scoring="roc_auc",
                                n_repeats=30, random_state=C.SEED)
    imp = pd.DataFrame({"auc_drop_mean": pi.importances_mean, "auc_drop_std": pi.importances_std},
                       index=cols).sort_values("auc_drop_mean", ascending=False)
    imp.to_csv(C.RESULTS_DIR / "gbm_permutation_importance.csv")

    # ---- ablations ----
    log("Ablations:")
    abl = run_ablations(tr, te, groups, majority_pred)
    abl.to_csv(C.RESULTS_DIR / "ablations.csv", index=False)

    # ---- regression ----
    log("Regression variant:")
    reg = run_regression(tr, te, cols)
    reg.to_csv(C.RESULTS_DIR / "regression_test.csv")

    # ---- strategy (economic significance) ----
    strat_rows, curves = [], {"date": te.index}
    _, net = E.strategy(te["target_ret"].values, np.ones(len(te)))
    strat_rows.append({"strategy": "Always long open->close", **E.strategy(te["target_ret"].values, np.ones(len(te)))[0]})
    curves["Always long"] = np.cumsum(net)
    for name in ["LogReg", gbm_name]:
        s = preds[name]
        ls = np.where(s > 0.5, 1.0, -1.0)
        lo = np.where(s > 0.5, 1.0, 0.0)
        for label, sig in [("long/short", ls), ("long/flat", lo)]:
            st, net = E.strategy(te["target_ret"].values, sig)
            strat_rows.append({"strategy": f"{name} {label}", **st})
            curves[f"{name} {label}"] = np.cumsum(net)
    strat = pd.DataFrame(strat_rows).set_index("strategy")
    strat.to_csv(C.RESULTS_DIR / "strategy_test.csv")
    pd.DataFrame(curves).to_csv(C.RESULTS_DIR / "strategy_curves.csv", index=False)

    # ---- walk-forward ----
    wf_summary = None
    if not quick:
        log("Walk-forward (2015-present):")
        wf = run_walk_forward(d, cols)
        wf.to_csv(C.RESULTS_DIR / "walk_forward_predictions.csv", index=False)
        rows = []
        from sklearn.metrics import roc_auc_score
        for (m, yr), g in wf.groupby(["model", "year"]):
            rows.append({"model": m, "year": yr, "n": len(g), "auc": roc_auc_score(g.y, g.score),
                         "accuracy": ((g.score > 0.5) == g.y).mean(), "up_rate": g.y.mean()})
        wf_year = pd.DataFrame(rows)
        wf_year.to_csv(C.RESULTS_DIR / "walk_forward_by_year.csv", index=False)
        pooled = []
        for m, g in wf.groupby("model"):
            y, s = g.y.values, g.score.values
            lo, hi = E.auc_ci(y, s)
            pooled.append({"model": m, "n": len(g), "auc": roc_auc_score(y, s), "auc_lo": lo,
                           "auc_hi": hi, "auc_perm_p": E.auc_perm_p(y, s),
                           "accuracy": ((s > 0.5) == y).mean(), "majority_acc": max(y.mean(), 1 - y.mean())})
        wf_summary = pd.DataFrame(pooled).set_index("model")
        wf_summary.to_csv(C.RESULTS_DIR / "walk_forward_pooled.csv")

    write_summary(d, tr, te, cols, audit, ftse_stale, closed, baselines, clf, coefs, imp,
                  abl, reg, strat, wf_summary)
    log("Done. See results/summary.md")


def write_summary(d, tr, te, cols, audit, ftse_stale, closed, baselines, clf, coefs, imp,
                  abl, reg, strat, wf_summary):
    show = ["accuracy", "auc", "auc_lo", "auc_hi", "auc_perm_p", "mcnemar_p_vs_majority",
            "precision", "recall", "f1", "pct_pred_up"]
    full = pd.concat([baselines, clf])
    L = [f"# Results summary\n",
         f"Generated {pd.Timestamp.now():%Y-%m-%d %H:%M}. Train/CV: {tr.index[0].date()}–{tr.index[-1].date()} "
         f"(n={len(tr)}), held-out test: {te.index[0].date()}–{te.index[-1].date()} (n={len(te)}).",
         f"Test up-day rate: **{te.y.mean():.3f}** (majority-class accuracy). Main feature set: "
         f"*{F.MAIN_FEATURE_SET}* ({len(cols)} features).\n",
         "## Classification on the held-out test set\n",
         "`auc_perm_p`: one-sided permutation p-value for AUC > 0.5. `mcnemar_p_vs_majority`: exact "
         "McNemar test vs. always-up. CIs: 95% moving-block bootstrap.\n",
         fmt_table(full[[c for c in show if c in full]]),
         "\nHolm-adjusted AUC p-values (ML models): " +
         ", ".join(f"{k}={v:.3f}" for k, v in clf["auc_p_holm"].items()),
         "\n## Ablations by market group (test AUC)\n",
         fmt_table(abl.pivot(index="feature_set", columns="model", values="test_auc")),
         "\nWith CIs / p-values:\n",
         fmt_table(abl.set_index(["feature_set", "model"])[["test_auc", "auc_lo", "auc_hi", "auc_perm_p", "auc_p_holm"]]),
         "\n## Regression variant (open-to-close log return)\n",
         fmt_table(reg.drop(columns=[c for c in ["params"] if c in reg])),
         "\n## Economic check (SPY open→close, 1 bp per side)\n",
         fmt_table(strat),
         "\n## What drives the model\n",
         "Logistic regression standardized coefficients (top 10):\n",
         fmt_table(coefs.head(10).to_frame("std_coef"), ".4f"),
         "\nGBM permutation importance on test (drop in AUC, top 10):\n",
         fmt_table(imp.head(10), ".4f")]
    if wf_summary is not None:
        L += ["\n## Walk-forward (yearly refits, 2015–present, tuned on past only)\n",
              fmt_table(wf_summary)]
    hv = C.RESULTS_DIR / "histdata_validation.csv"
    if hv.exists():
        L += ["\n## Minute data (HistData CFDs) validation\n",
              "Level vs Yahoo cash index, return correlation at the European close, and the "
              "timezone check (S&P CFD 09:25 ET vs SPY opening gap, summer vs winter):\n",
              fmt_table(pd.read_csv(hv, index_col=0))]
    L += ["\n## Data audit\n",
          f"^FTSE Yahoo open equals the previous close on {100*ftse_stale:.1f}% of days → FTSE used lagged only.\n",
          f"Share of U.S. days each foreign market was closed (%): {closed}\n",
          fmt_table(audit, ".1f")]
    (C.RESULTS_DIR / "summary.md").write_text("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    main(**vars(ap.parse_args()))
