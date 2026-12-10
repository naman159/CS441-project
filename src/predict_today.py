"""The morning application: P(S&P 500 closes above its open today) + which
markets are pushing the call.

    python -m src.predict_today                  # refresh data, predict today
    python -m src.predict_today --date 2025-04-09 --no-refresh   # replay a past day

Run after ~04:00 ET (all Asian closes in, European opens in) and before 09:30 ET.
Model: logistic regression on the main feature set (interpretable: each
feature's contribution = coefficient x standardized value, in log-odds).
"""

import argparse
import json

import numpy as np
import pandas as pd

from . import config as C
from . import features as F
from . import models as M
from .data import download_daily, load_daily

GROUP_LABEL = {"asia": "Asia (overnight)", "europe_open": "Europe (open gap)",
               "europe_preopen": "Europe (to 09:25 ET)",
               "europe_lag": "Europe (yesterday)", "us_lag": "U.S. (yesterday / VIX)"}


def _live_pre(name, today):
    """log(cash index at last 1-min bar starting <= 09:24 ET today / previous close)."""
    import yfinance as yf
    from .data import load_daily
    ticker = C.MARKETS[name][0]
    m = yf.download(ticker, period="5d", interval="1m", progress=False, multi_level_index=False)
    if m.empty:
        return None
    idx = m.index.tz_convert("America/New_York")
    ok = (idx.tz_localize(None).normalize() == today) & ((idx.hour * 60 + idx.minute) <= 9 * 60 + 24)
    if not ok.any():
        return None
    daily = load_daily(ticker)
    prev = daily.loc[daily.index < today, "Close"]
    return float(np.log(m.loc[ok, "Close"].iloc[-1] / prev.iloc[-1]))


def gap_nowcast(d, x_all, groups, today):
    """Task 2 (the part that works): nowcast the U.S. opening gap and attribute
    it to markets. Uses Europe's 09:25 level when available, else the 04:00 ET
    cash-only set (test AUC 0.83 vs 0.73 in REPORT.md)."""
    names = ["asia", "europe_open", "europe_lag", "us_lag"]
    pre = groups["europe_preopen"]
    if pre and all(x_all.get(f"pre_{n}_missing", 1) == 0 for n in F.PRE_EU):
        names = names + ["europe_preopen"]
    cols = F.cols_for(groups, names)
    y_cls, y_reg = (d["spy_gap"] > 0).astype(int).values, d["spy_gap"].values
    est, grid = M.classifiers()["LogReg"]
    clf = M.fit(est, M.tune(est, grid, d[cols].values, y_cls)[0], d[cols].values, y_cls)
    est, grid = M.regressors()["Ridge"]
    reg = M.fit(est, M.tune(est, grid, d[cols].values, y_reg, task="reg")[0], d[cols].values, y_reg)
    x = x_all[cols].values[None, :]
    p_up, g_hat = clf.predict_proba(x)[0, 1], reg.predict(x)[0]
    sc, r = reg.named_steps["sc"], reg.named_steps["m"]
    contrib = pd.Series(r.coef_ * (x[0] - sc.mean_) / sc.scale_, index=cols)
    label = {**GROUP_LABEL, "europe_preopen": "Europe (to 09:25 ET)"}
    print(f"\nU.S. opening-gap nowcast for {today:%a %Y-%m-%d}  "
          f"({'with' if 'europe_preopen' in names else 'without'} Europe at 09:25 ET)")
    print(f"  Expected S&P open vs. yesterday's close: {100 * g_hat:+.2f}%   P(gap up) = {p_up:.2f}")
    print("  What is moving it (contribution, % of index):")
    for k in sorted(names, key=lambda k: -abs(contrib[groups[k]].sum())):
        v = 100 * contrib[groups[k]].sum()
        bar = ("+" if v > 0 else "-") * min(25, int(abs(v) * 50))
        print(f"    {label[k]:26s} {v:+.2f}%  {bar}")
    return {"p_up": float(p_up), "gap": float(g_hat), "intercept": float(r.intercept_),
            "with_preopen": "europe_preopen" in names, "cols": cols,
            "contrib": {k: float(contrib[groups[k]].sum()) for k in names}}


def main(date=None, refresh=True, shift=None):
    """shift: optional {feature: amount} added to today's inputs (what-if runs)."""
    today = pd.Timestamp(date or pd.Timestamp.now(tz="America/New_York").date())
    if refresh:
        download_daily(refresh=True)
    d = F.build_dataset(today)                     # labelled history strictly before today
    groups = F.feature_groups(d.columns)
    names = F.ABLATIONS[F.MAIN_FEATURE_SET] if groups["europe_preopen"] else F.DAILY_ONLY_MAIN
    cols = F.cols_for(groups, names)

    est, grid = M.classifiers()["LogReg"]
    params, cv_auc, _ = M.tune(est, grid, d[cols].values, d["y"].values)
    model = M.fit(est, params, d[cols].values, d["y"].values)

    x_all = F.live_features(today).astype(float)
    # HistData publishes monthly, so on a live morning the 09:25 ET European
    # levels come from Yahoo 1-minute bars of the cash indices instead.
    for name in F.PRE_EU:
        c = f"pre_{name}"
        if refresh and c in x_all and x_all.get(f"{c}_missing", 0) == 1:
            v = _live_pre(name, today)
            if v is not None:
                x_all[c], x_all[f"{c}_missing"] = v, 0.0
    for c, v in (shift or {}).items():
        x_all[c] += v
    gap = gap_nowcast(d, x_all, groups, today)
    x = x_all[cols]
    if x.isna().any():
        raise SystemExit(f"Missing inputs for {today.date()}: {list(x[x.isna()].index)}")
    p = model.predict_proba(x.values[None, :])[0, 1]

    sc, lr = model.named_steps["sc"], model.named_steps["m"]
    contrib = pd.Series(lr.coef_[0] * (x.values - sc.mean_) / sc.scale_, index=cols)
    by_group = {GROUP_LABEL[g]: contrib[groups[g]].sum() for g in names}

    print(f"\nS&P 500 intraday direction for {today:%a %Y-%m-%d}")
    print(f"  P(close > open) = {p:.3f}   ->  {'UP' if p > 0.5 else 'DOWN'}"
          f"   (base rate in history: {d.y.mean():.3f})")
    print("\n  Contribution to log-odds by market group:")
    for k, v in sorted(by_group.items(), key=lambda kv: -abs(kv[1])):
        print(f"    {k:26s} {v:+.3f}  {'+' * min(20, int(abs(v) * 200)) if v > 0 else '-' * min(20, int(abs(v) * 200))}")
    print("\n  Inputs (log returns, %):")
    for c in [c for c in cols if not c.endswith("_closed") and not c.startswith("vix_lag")]:
        print(f"    {c:16s} {100 * x[c]:+6.2f}")
    closed = [c.replace("_closed", "") for c in cols if c.endswith("_closed") and x[c] == 1]
    if closed:
        print(f"  Closed / not yet open today: {', '.join(closed)}")
    spy = load_daily(C.AUX_TICKERS["spy"])
    actual = None
    if today in spy.index:  # replaying a past morning: show what actually happened
        prev_close = spy.loc[spy.index < today, "Close"].iloc[-1]
        o, c = spy.loc[today, "Open"], spy.loc[today, "Close"]
        actual = {"gap": float(np.log(o / prev_close)), "oc": float(np.log(c / o))}
        print(f"\n  Actual (SPY): opening gap {100 * actual['gap']:+.2f}%, "
              f"open->close {100 * actual['oc']:+.2f}%  ({'UP' if c > o else 'DOWN'})")
    print("\n  Caveat: on the 2023-2026 held-out test this model's AUC was ~0.50; treat the "
          "probability as\n  a description of overnight conditions, not a trading signal. "
          "See results/summary.md.")
    return {"date": str(today.date()), "p_up": float(p), "contrib": by_group,
            "params": json.dumps(params), "gap": gap, "actual": actual,
            "inputs": {c: float(x_all[c]) for c in dict.fromkeys(cols + gap["cols"])
                       if not c.endswith(("_closed", "_missing"))},
            "train": {"n": len(d), "start": str(d.index[0].date()), "end": str(d.index[-1].date())}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=None)
    ap.add_argument("--no-refresh", action="store_true")
    a = ap.parse_args()
    main(a.date, refresh=not a.no_refresh)
