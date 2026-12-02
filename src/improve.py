"""Search for better methods without touching the test set.

    python -m src.improve

Protocol
  1. SELECTION (2011–2022 only). Every (feature recipe × model) candidate is
     scored by a yearly walk-forward inside the training period: refit on all
     years before Y, predict year Y, for Y = 2016..2022 (1,760 days). Hyper-
     parameters are fixed in advance (moderate regularization), so nothing is
     tuned on the validation years beyond choosing the candidate.
  2. TEST (2023–2026, once). Only the baseline and the single best candidate
     per target are refit on 2011–2022 and scored on the test block. A paired
     block-bootstrap tests whether the winner's AUC beats the baseline's.

Targets
  dir      sign of SPY open→close      (Task 1, the proposal)
  gap      sign of the U.S. opening gap, cash data known by ~04:00 ET  (Task 2 main)
  gap925   sign of the U.S. opening gap, + Europe at 09:25 ET          (Task 2 extended)
"""

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from . import config as C
from . import evaluate as E
from . import features as F
from .tasks import load_task_data, task_groups

OUT = C.RESULTS_DIR / "improve"
VAL_YEARS = range(2016, 2023)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# Feature recipes. Each takes the frame + base columns and returns (frame, cols).
# Everything is computed from values known by 09:30 ET on T; rolling quantities
# use only rows strictly before T (shift(1)).
# --------------------------------------------------------------------------- #
def _moves(cols):
    return [c for c in cols if not c.endswith(("_closed", "_missing")) and
            not c.startswith(("spy_rv", "vix_lag"))]


def r_base(d, cols):
    return d, cols


def r_regional(d, cols):
    """Add equal-weight regional averages (less noisy than any single index)."""
    d = d.copy()
    new = []
    groups = {
        "agg_asia_ret": [c for c in cols if c.endswith("_ret") and c.split("_")[0] in ("nikkei", "hangseng", "shanghai")],
        "agg_asia_oc": [c for c in cols if c.endswith("_oc") and not c.startswith("spy")],
        "agg_eu_gap": [c for c in cols if c.endswith("_gap") and c != "spy_gap"],
        "agg_eu_pre": [c for c in cols if c.startswith("pre_") and not c.endswith("_missing")],
        "agg_eu_lag": [c for c in cols if c.endswith("_lag") and c.split("_")[0] in ("dax", "cac", "ftse")],
    }
    for k, g in groups.items():
        if g:
            d[k] = d[g].mean(axis=1)
            new.append(k)
    return d, cols + new


def r_volnorm(d, cols):
    """Divide each move by its own trailing 60-day volatility (past days only)."""
    d = d.copy()
    out = [c for c in cols if c not in _moves(cols)]
    for c in _moves(cols):
        sd = d[c].rolling(60, min_periods=20).std().shift(1)
        d[f"z_{c}"] = (d[c] / sd).clip(-6, 6).fillna(0)
        out.append(f"z_{c}")
    return d, out


def r_regime(d, cols):
    """Let each market's weight depend on the volatility regime (move × VIX)."""
    d = d.copy()
    new = []
    v = (d["vix_lag"] - d["vix_lag"].rolling(250, min_periods=60).mean().shift(1)).fillna(0)
    for c in _moves(cols):
        if c.startswith(("spy_", "vix_")):
            continue
        d[f"x_{c}"] = d[c] * v
        new.append(f"x_{c}")
    return d, cols + new


def r_beta(d, cols):
    """Time-varying correlation: trailing 120-day beta of the U.S. gap on each
    regional average, times today's move (past days only). This is the
    correlation analysis turned into features."""
    d, cols2 = r_regional(d, cols)
    new = []
    for k in [c for c in cols2 if c.startswith("agg_") and c != "agg_eu_lag"]:
        cov = d[k].rolling(120, min_periods=60).cov(d["spy_gap"]).shift(1)
        var = d[k].rolling(120, min_periods=60).var().shift(1)
        b = (cov / var).fillna(0)
        d[f"beta_{k}"] = b
        d[f"bx_{k}"] = b * d[k]
        new += [f"beta_{k}", f"bx_{k}"]
    return d, cols2 + new


RECIPES = {"base": r_base, "regional": r_regional, "volnorm": r_volnorm,
           "regime": r_regime, "beta": r_beta}


# --------------------------------------------------------------------------- #
# Models (fixed hyper-parameters chosen before running; no tuning on validation).
# --------------------------------------------------------------------------- #
def _sc(m):
    return Pipeline([("sc", StandardScaler()), ("m", m)])


class Ensemble:
    """Average of predicted probabilities from several models."""

    def __init__(self, makers):
        self.makers = makers

    def fit(self, X, y):
        self.ms = [mk().fit(X, y) for mk in self.makers]
        return self

    def predict_proba(self, X):
        p = np.mean([m.predict_proba(X)[:, 1] for m in self.ms], axis=0)
        return np.c_[1 - p, p]


MODELS = {
    "LogReg (C=0.1)": lambda: _sc(LogisticRegression(C=0.1, max_iter=5000)),
    "LogReg L1 (C=0.05)": lambda: _sc(LogisticRegression(C=0.05, penalty="l1", solver="liblinear")),
    "Spline LogReg (GAM-like)": lambda: Pipeline([
        ("sc", StandardScaler()), ("sp", SplineTransformer(n_knots=4, degree=3)),
        ("m", LogisticRegression(C=0.05, max_iter=5000))]),
    "HistGB (shallow)": lambda: HistGradientBoostingClassifier(
        learning_rate=0.03, max_iter=300, max_depth=2, min_samples_leaf=80,
        l2_regularization=1.0, random_state=C.SEED),
    "RandomForest": lambda: RandomForestClassifier(
        n_estimators=300, min_samples_leaf=80, max_features=0.5, n_jobs=-1, random_state=C.SEED),
    "MLP (16)": lambda: _sc(MLPClassifier(hidden_layer_sizes=(16,), alpha=1.0, max_iter=2000,
                                          early_stopping=True, random_state=C.SEED)),
    "Ensemble (LogReg+HistGB+MLP)": lambda: Ensemble([
        MODELS["LogReg (C=0.1)"], MODELS["HistGB (shallow)"], MODELS["MLP (16)"]]),
}
BASELINE = ("base", "LogReg (C=0.1)")


def _fit_predict(make, Xtr, ytr, Xte):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return make().fit(Xtr, ytr).predict_proba(Xte)[:, 1]


def validate(d, cols, ycol, make):
    ps, ys = [], []
    for yr in VAL_YEARS:
        tr = d.loc[: f"{yr-1}-12-31"]
        va = d.loc[f"{yr}-01-01": f"{yr}-12-31"]
        ps.append(_fit_predict(make, tr[cols].values, tr[ycol].values, va[cols].values))
        ys.append(va[ycol].values)
    p, y = np.concatenate(ps), np.concatenate(ys)
    yearly = [roc_auc_score(a, b) for a, b in zip(ys, ps)]
    return roc_auc_score(y, p), accuracy_score(y, p > 0.5), float(np.min(yearly))


def paired_auc_p(y, s_new, s_base, n_boot=2000, block=10):
    """One-sided block-bootstrap p-value for H0: AUC(new) <= AUC(base)."""
    rng = np.random.default_rng(C.SEED)
    diffs = []
    for _ in range(n_boot):
        i = E._block_indices(len(y), block, rng)
        if y[i].min() == y[i].max():
            continue
        diffs.append(roc_auc_score(y[i], s_new[i]) - roc_auc_score(y[i], s_base[i]))
    diffs = np.array(diffs)
    return float((diffs <= 0).mean()), np.percentile(diffs, [2.5, 97.5])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = load_task_data()
    g = task_groups(d)
    targets = {
        "dir": ("y", F.cols_for(g, ["asia", "europe_preopen", "europe_lag", "us_lag"]),
                "Open→close direction (Task 1, spec features)"),
        "gap": ("y_gap", F.cols_for(g, ["asia", "europe_open", "europe_lag", "us_lag"]),
                "Opening gap, cash data by ~04:00 ET (Task 2 main)"),
        "gap925": ("y_gap", F.cols_for(g, ["asia", "europe_open", "europe_lag", "us_lag",
                                           "europe_preopen", "europe_overnight"]),
                   "Opening gap, + Europe at 09:25 ET"),
    }
    L = ["# Trying to improve the models\n",
         "**Selection used 2011–2022 only.** Each candidate (feature recipe × model) was scored by a yearly "
         "walk-forward inside the training period (refit on all earlier years, predict 2016, …, 2022; "
         "1,760 validation days). Hyper-parameters were fixed before running. Only the baseline and the "
         "single best candidate per target were then scored on the 2023–2026 test set, once.\n",
         "Feature recipes: `base` (existing features), `regional` (+ equal-weight Asia / Europe averages), "
         "`volnorm` (each move ÷ its trailing 60-day volatility), `regime` (+ move × VIX-above-normal "
         "interactions), `beta` (+ trailing 120-day beta of the U.S. gap on each region, and beta × "
         "today's move — the correlation analysis as features).\n"]
    all_rows, test_rows = [], []
    for tname, (ycol, base_cols, title) in targets.items():
        log(f"== {tname}: {title}")
        rows = []
        built = {r: RECIPES[r](d, base_cols) for r in RECIPES}
        for rname, (dd, cols) in built.items():
            dd = dd.loc[C.SAMPLE_START:]
            for mname, make in MODELS.items():
                auc, acc, worst = validate(dd.loc[:C.TRAIN_END], cols, ycol, make)
                rows.append({"target": tname, "recipe": rname, "model": mname, "n_features": len(cols),
                             "val_auc": auc, "val_acc": acc, "val_worst_year_auc": worst})
                log(f"  {rname:9s} {mname:30s} val_auc={auc:.4f} acc={acc:.3f}")
        res = pd.DataFrame(rows).sort_values("val_auc", ascending=False)
        all_rows.append(res)
        base_row = res[(res.recipe == BASELINE[0]) & (res.model == BASELINE[1])].iloc[0]
        best = res.iloc[0]

        # ---- the one test evaluation ----
        te_scores = {}
        for lbl, (rname, mname) in [("baseline", BASELINE), ("best", (best.recipe, best.model))]:
            dd, cols = built[rname]
            tr, te = dd.loc[C.SAMPLE_START:C.TRAIN_END], dd.loc[C.TEST_START:]
            te_scores[lbl] = _fit_predict(MODELS[mname], tr[cols].values, tr[ycol].values, te[cols].values)
            yte = te[ycol].values
        rows_t = []
        for lbl, (rname, mname) in [("baseline", BASELINE), ("best", (best.recipe, best.model))]:
            s = te_scores[lbl]
            lo, hi = E.auc_ci(yte, s)
            rows_t.append({"target": tname, "which": lbl, "recipe": rname, "model": mname,
                           "test_auc": roc_auc_score(yte, s), "auc_lo": lo, "auc_hi": hi,
                           "test_acc": accuracy_score(yte, s > 0.5),
                           "always_majority_acc": max(yte.mean(), 1 - yte.mean())})
        same = (best.recipe, best.model) == BASELINE
        p, ci = (1.0, [0.0, 0.0]) if same else paired_auc_p(yte, te_scores["best"], te_scores["baseline"])
        rows_t[-1].update(p_auc_gain=p, gain_lo=ci[0], gain_hi=ci[1])
        tt = pd.DataFrame(rows_t)
        test_rows.append(tt)
        log(f"  TEST baseline auc={rows_t[0]['test_auc']:.3f}  best auc={rows_t[1]['test_auc']:.3f} p={p:.3f}")

        L += [f"## {title}\n",
              f"Validation 2016–2022, top 8 of {len(res)} candidates (baseline: `{BASELINE[0]}` + "
              f"`{BASELINE[1]}`, val AUC {base_row.val_auc:.3f}):\n",
              res.head(8).drop(columns="target").to_markdown(index=False, floatfmt=".3f"),
              "\nBest model per recipe (validation AUC):\n",
              res.groupby("recipe").val_auc.max().sort_values(ascending=False).to_frame().T.to_markdown(
                  index=False, floatfmt=".3f"),
              "\nBest model per model type (validation AUC):\n",
              res.groupby("model").val_auc.max().sort_values(ascending=False).to_frame().T.to_markdown(
                  index=False, floatfmt=".3f"),
              "\n**Test 2023–2026 (evaluated once):**\n",
              tt.drop(columns="target").to_markdown(index=False, floatfmt=".3f"), ""]

    pd.concat(all_rows).to_csv(OUT / "validation.csv", index=False)
    pd.concat(test_rows).to_csv(OUT / "test.csv", index=False)
    (OUT / "summary.md").write_text("\n".join(L))
    log("done")


if __name__ == "__main__":
    main()
