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
from .data import download_daily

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


def main(date=None, refresh=True):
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

    x = F.live_features(today)[cols].astype(float)
    # HistData publishes monthly, so on a live morning the 09:25 ET European
    # levels come from Yahoo 1-minute bars of the cash indices instead.
    for name in F.PRE_EU:
        c = f"pre_{name}"
        if c in x and x.get(f"{c}_missing", 0) == 1:
            v = _live_pre(name, today)
            if v is not None:
                x[c], x[f"{c}_missing"] = v, 0.0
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
    print("\n  Caveat: on the 2023-2026 held-out test this model's AUC was ~0.50; treat the "
          "probability as\n  a description of overnight conditions, not a trading signal. "
          "See results/summary.md.")
    return {"date": str(today.date()), "p_up": p, "contrib": by_group, "params": json.dumps(params)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=None)
    ap.add_argument("--no-refresh", action="store_true")
    a = ap.parse_args()
    main(a.date, refresh=not a.no_refresh)
