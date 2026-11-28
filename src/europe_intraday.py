"""Supplementary experiment for the reviewer's yellow flag.

Q: The main model only sees Europe's OPEN on day T (free daily data cannot
   give Europe's level at 09:30 ET for 2010-2022). How much do we lose?

Free hourly data exists only for the last ~730 days (snapshotted by
`python -m src.data --intraday`). On that window we compute Europe's level
at the last hourly bar that ENDS at or before 09:30 ET (normally 09:00 ET,
DST-safe because we filter on bar end time in America/New_York), and compare:

  A) europe gap at open (what the main model uses)
  B) A + Europe's move from its open to ~09:00 ET

We report (1) how much of Europe's morning is already priced into the SPY
opening gap, (2) correlation of each with SPY's open->close, and (3) expanding
window logistic-regression AUC for A vs B with a paired block-bootstrap test.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C
from . import evaluate as E
from . import features as F
from .data import load_daily, load_intraday

ET = "America/New_York"


def europe_at_us_open(ticker: str) -> pd.Series:
    h = load_intraday(ticker)
    idx = h.index.tz_convert(ET)
    end = idx + pd.Timedelta(hours=1)
    ok = (end.hour * 60 + end.minute) <= 9 * 60 + 30
    h = h[ok].copy()
    h["date"] = idx[ok].tz_localize(None).normalize()
    return h.groupby("date")["Close"].last()   # price at ~09:00 ET on that date


def build():
    d = F.build_dataset()
    rows = {}
    for name, ticker in C.INTRADAY_TICKERS.items():
        p9 = europe_at_us_open(ticker)
        daily = load_daily(ticker)
        T = d.index[d.index.isin(p9.index)]
        prev_close = daily["Close"].reindex(daily.index)
        i_prev = np.searchsorted(daily.index.values, T.values, side="left") - 1
        pc = prev_close.values[i_prev]
        rows[f"{name}_since_close_9et"] = pd.Series(np.log(p9.loc[T].values / pc), index=T)
        if name in ("dax", "cac", "stoxx50"):
            op = daily["Open"].reindex(T).values
            rows[f"{name}_open_to_9et"] = pd.Series(np.log(p9.loc[T].values / op), index=T)
    X = pd.DataFrame(rows).dropna()
    return d.join(X, how="inner")


def expanding_auc(df, cols, min_train=200, step=20):
    scores = np.full(len(df), np.nan)
    for start in range(min_train, len(df), step):
        tr = df.iloc[:start]
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
        m.fit(tr[cols].values, tr.y.values)
        sl = slice(start, min(start + step, len(df)))
        scores[sl] = m.predict_proba(df.iloc[sl][cols].values)[:, 1]
    ok = ~np.isnan(scores)
    return scores[ok], df.y.values[ok]


def main():
    df = build()
    n = len(df)
    lines = [f"# Europe at the U.S. open: supplementary experiment\n",
             f"Window: {df.index[0].date()} – {df.index[-1].date()} ({n} U.S. trading days with "
             f"hourly European data). Europe level taken at the last hourly bar ending ≤ 09:30 ET.\n"]

    cor_rows = []
    for c in [c for c in df.columns if c.endswith(("_9et",)) or c in ("dax_gap", "cac_gap")]:
        cor_rows.append({"feature": c,
                         "corr_with_spy_gap": df[c].corr(df.spy_gap),
                         "corr_with_spy_open_to_close": df[c].corr(df.target_ret)})
    # Residual: Europe's morning NOT explained by the SPY gap
    for c in ["dax_open_to_9et", "stoxx50_open_to_9et"]:
        if c in df:
            beta = np.polyfit(df.spy_gap, df[c], 1)
            resid = df[c] - np.polyval(beta, df.spy_gap)
            cor_rows.append({"feature": f"{c} (residual after SPY gap)",
                             "corr_with_spy_gap": resid.corr(df.spy_gap),
                             "corr_with_spy_open_to_close": resid.corr(df.target_ret)})
    cor = pd.DataFrame(cor_rows).set_index("feature")
    lines += ["## Correlations\n", cor.to_markdown(floatfmt=".3f"),
              f"\n(|r| > {2/np.sqrt(n):.3f} is roughly significant at 5% for n={n}.)\n"]

    A = ["dax_gap", "cac_gap"]
    B = A + ["dax_open_to_9et", "cac_open_to_9et", "stoxx50_open_to_9et", "ftse_since_close_9et"]
    G = ["spy_gap"]
    res = []
    sets = {"A: Europe open gap": A, "B: A + Europe open→09:00 ET": B,
            "A + SPY gap": A + G, "B + SPY gap": B + G}
    scored = {}
    for k, cols in sets.items():
        s, y = expanding_auc(df, cols)
        scored[k] = (s, y)
        lo, hi = E.auc_ci(y, s)
        res.append({"features": k, "n_oos": len(y), "auc": roc_auc_score(y, s), "auc_lo": lo,
                    "auc_hi": hi, "auc_perm_p": E.auc_perm_p(y, s)})
    res = pd.DataFrame(res).set_index("features")

    # Paired block bootstrap: AUC(B) - AUC(A)
    (sa, y), (sb, _) = scored["A: Europe open gap"], scored["B: A + Europe open→09:00 ET"]
    rng = np.random.default_rng(C.SEED)
    diffs = []
    for _ in range(2000):
        i = E._block_indices(len(y), 10, rng)
        diffs.append(roc_auc_score(y[i], sb[i]) - roc_auc_score(y[i], sa[i]))
    diffs = np.array(diffs)
    lines += ["## Expanding-window logistic regression (refit every 20 days, first 200 days burn-in)\n",
              res.to_markdown(floatfmt=".3f"),
              f"\nAUC(B) − AUC(A) = {res.auc.iloc[1]-res.auc.iloc[0]:+.3f}, 95% block-bootstrap CI "
              f"[{np.percentile(diffs,2.5):+.3f}, {np.percentile(diffs,97.5):+.3f}], "
              f"P(diff ≤ 0) = {(diffs<=0).mean():.3f}.\n",
              "Caveat: ~2 years is a small sample; treat this as an estimate of the information "
              "lost by using the European open instead of the 09:00 ET level, not as a model."]
    C.RESULTS_DIR.mkdir(exist_ok=True)
    (C.RESULTS_DIR / "europe_intraday.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
