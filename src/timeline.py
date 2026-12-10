"""When does the U.S. open become predictable? An overnight information timeline.

For each clock time h between the previous U.S. close and 09:25 ET we train on
ONLY what is observable by h and measure, on the 2023-2026 test set:

  * gap target       sign/size of log(SPY open_T / close_{T-1})
  * open->close      sign of log(SPY close_T / open_T)  (the original task)

Information sets at time h:
  international  prior-day U.S. + Asian CASH closes once each market has closed
                 (Nikkei, Shanghai >= 03:30 ET, Hang Seng >= 05:00 ET under
                 any DST combination) + European index level at h (from 05:00 ET,
                 i.e. inside European cash hours, where the CFD tracks the cash
                 index at r~0.98) relative to the previous European cash close.
  S&P futures    S&P 500 CFD level at h relative to 16:00 ET on T-1 (benchmark).
  combined       both.

    python -m src.timeline
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config as C
from . import evaluate as E
from . import features as F
from . import histdata as H
from . import models as M
from .tasks import add_task_columns, log

# (label, which day the clock time falls on, HH:MM). "P" = evening before T.
TIMES = [("16:00", "P", "15:59"), ("20:00", "P", "19:59"), ("00:00", "T", "00:00"),
         ("02:00", "T", "01:59"), ("03:30", "T", "03:29"), ("05:00", "T", "04:59"),
         ("07:00", "T", "06:59"), ("08:30", "T", "08:29"), ("09:25", "T", "09:24")]
ASIA_AVAILABLE = {"nikkei": "03:30", "shanghai": "03:30", "hangseng": "05:00"}  # Nikkei closes 15:30 JST since 11/2024 = 02:30 EDT
EU_FROM = "05:00"
EU = ["dax", "cac", "ftse"]


def _minutes(h):
    a, b = map(int, h.split(":"))
    return a * 60 + b


def _order(label):
    """Sort key: evening times (P) before morning times (T)."""
    m = _minutes(label)
    return m - 24 * 60 if m >= 16 * 60 else m


def level_at(series, T, P):
    """Snapshot levels for every clock time; returns {label: array over T}."""
    out = {}
    for label, day, hhmm in TIMES:
        dates = P if day == "P" else T
        px, _ = H._snapshot(series, dates, H.ET, hhmm)
        out[label] = px
    return out


def build_timeline_features(d):
    T = d.index
    P = pd.DatetimeIndex(pd.Series(T).shift(1).values)
    T, P = T[1:], P[1:]
    d = d.iloc[1:].copy()
    feats = {}
    spx = H.load_minutes(H.SYMBOLS["spx"][0])
    spx_ref = H.load_snapshot("spx")["p_us_cls"].reindex(P).values
    lv = level_at(spx, T, P)
    for label, _, _ in TIMES:
        feats[("spx", label)] = np.log(lv[label] / spx_ref)
    for name in EU:
        s = H.load_minutes(H.SYMBOLS[name][0])
        eu = H.load_snapshot(name)["p_eu_cls"].dropna()
        i = np.searchsorted(eu.index.values, T.values, side="left") - 1
        ref = eu.values[np.clip(i, 0, None)]
        lv = level_at(s, T, P)
        for label, _, _ in TIMES:
            feats[(name, label)] = np.log(lv[label] / ref)
        log(f"  timeline levels {name}")
    return d, feats


def info_set(d, feats, label, which, groups):
    cols = {}
    t = _order(label)
    if which in ("intl", "both"):
        for c in groups["us_lag"]:
            cols[c] = d[c].values
        for mkt, avail in ASIA_AVAILABLE.items():
            if t >= _order(avail):
                for c in [c for c in groups["asia"] if c.startswith(mkt)]:
                    cols[c] = d[c].values
        if t >= _order(EU_FROM):
            for name in EU:
                cols[f"{name}_lag"] = d[f"{name}_lag"].values if f"{name}_lag" in d else 0
                v = feats[(name, label)]
                cols[f"lvl_{name}"] = np.where(np.isfinite(v), v, 0.0)
    if which in ("spx", "both"):
        v = feats[("spx", label)]
        # Missing snapshot -> 0 ("no news"), deliberately WITHOUT a missing flag: the
        # flag is set on only ~0.4% of training days, so its coefficient is noise
        # (it learned "missing = -1.6%"), and feed gaps are 10x more common in 2023.
        cols["lvl_spx"] = np.where(np.isfinite(v), v, 0.0)
    if not cols:  # nothing known yet -> constant feature (=> AUC 0.5)
        cols["const"] = np.zeros(len(d))
    return pd.DataFrame(cols, index=d.index)


def evaluate_point(X, d, ycls, yreg=None):
    tr_m, te_m = d.index <= C.TRAIN_END, d.index >= C.TEST_START
    est, grid = M.classifiers()["LogReg"]
    Xtr, Xte = X.values[tr_m], X.values[te_m]
    ytr, yte = d[ycls].values[tr_m], d[ycls].values[te_m]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p, _, _ = M.tune(est, grid, Xtr, ytr)
        m = M.fit(est, p, Xtr, ytr)
    s = M.score(m, Xte)
    auc = roc_auc_score(yte, s) if np.std(s) > 0 else 0.5
    lo, hi = E.auc_ci(yte, s) if np.std(s) > 0 else (0.5, 0.5)
    out = {"auc": auc, "auc_lo": lo, "auc_hi": hi, "accuracy": np.mean((s > 0.5) == yte)}
    if yreg:
        est, grid = M.regressors()["Ridge"]
        p, _, _ = M.tune(est, grid, Xtr, d[yreg].values[tr_m], task="reg")
        r = M.fit(est, p, Xtr, d[yreg].values[tr_m])
        e = d[yreg].values[te_m] - r.predict(Xte)
        mu = d[yreg].values[tr_m].mean()
        out["r2"] = 1 - (e ** 2).sum() / ((d[yreg].values[te_m] - mu) ** 2).sum()
    return out


def main():
    if not any((H.RAW / H.SYMBOLS["spx"][0]).glob("*.zip")):
        print("timeline: skipped, needs the raw minute data (run `make data` first); "
              "keeping the existing results/timeline/")
        return
    out = C.RESULTS_DIR / "timeline"
    out.mkdir(parents=True, exist_ok=True)
    d = add_task_columns(pd.read_parquet(C.PROCESSED))
    groups = F.feature_groups(d.columns)
    d, feats = build_timeline_features(d)
    rows = []
    for label, _, _ in TIMES:
        for which, wname in [("intl", "International markets"), ("spx", "S&P futures (benchmark)"),
                             ("both", "Combined")]:
            X = info_set(d, feats, label, which, groups)
            g = evaluate_point(X, d, "y_gap", "target_gap")
            oc = evaluate_point(X, d, "y")
            rows.append({"time_et": label, "info": wname, "n_features": X.shape[1],
                         "gap_auc": g["auc"], "gap_auc_lo": g["auc_lo"], "gap_auc_hi": g["auc_hi"],
                         "gap_acc": g["accuracy"], "gap_r2": g["r2"],
                         "oc_auc": oc["auc"], "oc_auc_lo": oc["auc_lo"], "oc_auc_hi": oc["auc_hi"]})
            log(f"  {label} {wname:25s} gap_auc={g['auc']:.3f} r2={g['r2']:.3f} oc_auc={oc['auc']:.3f}")
    res = pd.DataFrame(rows)
    res.to_csv(out / "curve.csv", index=False)
    L = ["# Overnight information timeline\n",
         "Test set 2023–2026. Each row trains only on what is observable by that ET clock time. "
         "Gap = sign/size of SPY open vs. previous close; OC = sign of SPY close vs. open.\n",
         res.pivot(index="time_et", columns="info", values="gap_auc").loc[[t for t, _, _ in TIMES]]
            .to_markdown(floatfmt=".3f"),
         "\nGap R² (ridge):\n",
         res.pivot(index="time_et", columns="info", values="gap_r2").loc[[t for t, _, _ in TIMES]]
            .to_markdown(floatfmt=".3f"),
         "\nOpen→close AUC:\n",
         res.pivot(index="time_et", columns="info", values="oc_auc").loc[[t for t, _, _ in TIMES]]
            .to_markdown(floatfmt=".3f")]
    (out / "summary.md").write_text("\n".join(L))
    log("timeline done")


if __name__ == "__main__":
    main()
