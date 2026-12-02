"""How do the markets move together?  Correlation analysis (no models).

    python -m src.correlations

Every series is aligned to U.S. trading day T exactly as in features.py, so a
"correlation with the U.S. gap" is between things that are both known by 09:30
ET on T. U.S. targets are split into the two halves of the U.S. day:

    spy_gap     log(open_T / close_{T-1})     overnight, while Asia/Europe trade
    target_ret  log(close_T / open_T)         the U.S. session itself
    spy_cc      spy_gap + target_ret          the full close-to-close day

Outputs results/correlations/*.csv and summary.md. 95% CIs use a moving-block
bootstrap (10-day blocks) so volatility clustering does not make them too narrow.
"""

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C
from . import evaluate as E
from .tasks import load_task_data

OUT = C.RESULTS_DIR / "correlations"

NICE = {
    "nikkei_ret": "Nikkei (overnight)", "hangseng_ret": "Hang Seng (overnight)",
    "shanghai_ret": "Shanghai (overnight)",
    "nikkei_oc": "Nikkei (its own session)", "hangseng_oc": "Hang Seng (its own session)",
    "shanghai_oc": "Shanghai (its own session)",
    "dax_gap": "DAX open gap", "cac_gap": "CAC open gap",
    "pre_dax": "DAX to 09:25 ET", "pre_cac": "CAC to 09:25 ET", "pre_ftse": "FTSE to 09:25 ET",
    "dax_lag": "DAX yesterday", "cac_lag": "CAC yesterday", "ftse_lag": "FTSE yesterday",
    "fut_nikkei": "Nikkei futures overnight", "pre_spx": "S&P futures overnight",
    "spy_cc_lag": "S&P yesterday (close-close)", "spy_oc_lag": "S&P yesterday (session)",
    "spy_gap": "S&P opening gap", "target_ret": "S&P session (open-close)",
    "spy_cc": "S&P full day (close-close)", "vix_chg_lag": "VIX change yesterday",
}
OVERNIGHT = ["nikkei_ret", "hangseng_ret", "shanghai_ret", "nikkei_oc", "hangseng_oc", "shanghai_oc",
             "dax_gap", "cac_gap", "pre_dax", "pre_cac", "pre_ftse",
             "dax_lag", "cac_lag", "ftse_lag", "spy_cc_lag", "spy_oc_lag", "vix_chg_lag"]
TARGETS = ["spy_gap", "target_ret", "spy_cc"]


def block_ci(x, y, n_boot=1000, block=10, seed=C.SEED, method="pearson"):
    rng = np.random.default_rng(seed)
    f = (lambda a, b: np.corrcoef(a, b)[0, 1]) if method == "pearson" else \
        (lambda a, b: stats.spearmanr(a, b)[0])
    vals = [f(x[i], y[i]) for i in (E._block_indices(len(x), block, rng) for _ in range(n_boot))]
    return np.nanpercentile(vals, [2.5, 97.5])


def corr_row(d, a, b, method="pearson"):
    m = d[[a, b]].dropna()
    # Holiday rows set a market's same-day move to 0; exclude them so a closed
    # market does not dilute its correlation.
    for c in (a, b):
        flag = c.split("_")[0] + "_closed"
        if flag in d and c.endswith(("_oc", "_gap")) and c not in ("spy_gap",):
            m = m[d.loc[m.index, flag] == 0]
        miss = c + "_missing"
        if miss in d:
            m = m[d.loc[m.index, miss] == 0]
    x, y = m[a].values, m[b].values
    r = np.corrcoef(x, y)[0, 1] if method == "pearson" else stats.spearmanr(x, y)[0]
    lo, hi = block_ci(x, y, method=method)
    return r, lo, hi, len(m)


def fmt(r, lo, hi):
    star = "" if lo <= 0 <= hi else " *"
    return f"{r:+.2f} [{lo:+.2f}, {hi:+.2f}]{star}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = load_task_data()
    d["spy_cc"] = d["spy_gap"] + d["target_ret"]
    tr, te = d.loc[:C.TRAIN_END], d.loc[C.TEST_START:]
    L = ["# How the markets move together\n",
         "Pearson correlations of daily log returns, aligned to U.S. trading day *T* (everything on a "
         "row is known by the end of that U.S. day; the overnight inputs are known by 09:30 ET). "
         "95% block-bootstrap CIs in brackets; `*` = CI excludes 0. Days when a market was closed "
         "(or its 09:25 snapshot was missing) are dropped for that market.\n",
         f"Sample {d.index[0].date()}–{d.index[-1].date()} (n = {len(d)}); "
         f"2011–2022 n = {len(tr)}, 2023–2026 n = {len(te)}.\n"]

    # 1. Information flow: each overnight move vs. the two halves of the U.S. day.
    rows = []
    for c in OVERNIGHT:
        for name, part in [("2011–2022", tr), ("2023–2026", te)]:
            row = {"input": NICE[c], "period": name}
            for t in TARGETS:
                r, lo, hi, n = corr_row(part, c, t)
                row.update({f"{t}": r, f"{t}_lo": lo, f"{t}_hi": hi, "n": n})
            rows.append(row)
    flow = pd.DataFrame(rows)
    flow.to_csv(OUT / "information_flow.csv", index=False)
    tab = flow.assign(**{NICE[t]: [fmt(r[t], r[f"{t}_lo"], r[f"{t}_hi"]) for _, r in flow.iterrows()]
                         for t in TARGETS})
    L += ["## 1. Where does overnight information go?\n",
          "Correlation of each overnight move with the **U.S. opening gap** (the overnight half of the U.S. "
          "day), the **U.S. session** (open→close, the half the proposal tried to predict) and the "
          "full close→close day.\n",
          tab.set_index(["input", "period"])[[NICE[t] for t in TARGETS]].to_markdown(), ""]

    # 2. The chain of markets around the clock.
    chain = [
        ("S&P yesterday (session)", "spy_oc_lag", "nikkei_ret", "U.S. → Asia"),
        ("S&P yesterday (session)", "spy_oc_lag", "hangseng_ret", "U.S. → Asia"),
        ("S&P yesterday (close-close)", "spy_cc_lag", "dax_gap", "U.S. → Europe open"),
        ("Nikkei session", "nikkei_oc", "dax_gap", "Asia → Europe open"),
        ("Hang Seng session", "hangseng_oc", "dax_gap", "Asia → Europe open"),
        ("DAX open gap", "dax_gap", "spy_gap", "Europe open → U.S. open"),
        ("DAX to 09:25 ET", "pre_dax", "spy_gap", "Europe morning → U.S. open"),
        ("S&P futures overnight", "pre_spx", "spy_gap", "(check) futures → U.S. open"),
        ("S&P opening gap", "spy_gap", "target_ret", "U.S. open → U.S. session"),
        ("S&P session", "target_ret", "dax_lag", "U.S. session ↔ Europe close (same afternoon)"),
    ]
    rows = []
    for lbl, a, b, step in chain:
        row = {"step": step, "pair": f"{lbl} → {NICE.get(b, b)}"}
        for name, part in [("2011–2022", tr), ("2023–2026", te)]:
            if b == "dax_lag":   # dax_lag on T+1 is the DAX day that overlaps the U.S. session on T
                part = part.assign(dax_lag=d["dax_lag"].shift(-1).reindex(part.index))
            r, lo, hi, _ = corr_row(part, a, b)
            row[name] = fmt(r, lo, hi)
            row[f"r_{name}"] = r
        rows.append(row)
    ch = pd.DataFrame(rows)
    ch.to_csv(OUT / "market_chain.csv", index=False)
    L += ["## 2. The chain of markets around the clock\n",
          "Each row asks whether a market's move carries into the next market to trade.\n",
          ch.set_index(["step", "pair"])[["2011–2022", "2023–2026"]].to_markdown(), ""]

    # 3. Cross-market correlation matrix (full sample, trading days only).
    mcols = ["nikkei_oc", "hangseng_oc", "shanghai_oc", "dax_gap", "cac_gap",
             "pre_dax", "pre_cac", "pre_ftse", "spy_gap", "target_ret"]
    open_mask = pd.Series(True, index=d.index)
    for c in mcols:
        flag = c.split("_")[0] + "_closed"
        if flag in d and c.endswith(("_oc", "_gap")) and c != "spy_gap":
            open_mask &= d[flag] == 0
        if c + "_missing" in d:
            open_mask &= d[c + "_missing"] == 0
    mat = d.loc[open_mask, mcols].corr().rename(index=NICE, columns=NICE)
    mat.to_csv(OUT / "matrix.csv")
    L += ["## 3. Correlation matrix (days when every market traded, "
          f"n = {int(open_mask.sum())})\n", mat.to_markdown(floatfmt="+.2f"), ""]

    # 4. Stability year by year.
    pairs = [("pre_dax", "spy_gap"), ("dax_gap", "spy_gap"), ("nikkei_oc", "spy_gap"),
             ("spy_oc_lag", "nikkei_ret"), ("pre_dax", "target_ret"), ("nikkei_oc", "target_ret"),
             ("spy_gap", "target_ret")]
    yr = {}
    for a, b in pairs:
        yr[f"{NICE[a]} ~ {NICE[b]}"] = {y: corr_row(g, a, b)[0] for y, g in d.groupby(d.index.year)}
    yr = pd.DataFrame(yr)
    yr.index.name = "year"
    yr.to_csv(OUT / "by_year.csv")
    L += ["## 4. Year by year\n",
          "The links into the U.S. *open* are large and positive every year. The links into the U.S. "
          "*session* are small and change sign.\n",
          yr.T.to_markdown(floatfmt="+.2f"), ""]

    # 5. Regimes: calm vs stressed (VIX the previous day above its 2011–2022 median).
    thr = tr["vix_lag"].median()
    rows = []
    for a, b in [("pre_dax", "spy_gap"), ("dax_gap", "spy_gap"), ("nikkei_oc", "spy_gap"),
                 ("spy_oc_lag", "nikkei_ret"), ("pre_dax", "target_ret"), ("spy_gap", "target_ret")]:
        row = {"pair": f"{NICE[a]} ~ {NICE[b]}"}
        for name, part in [("calm (VIX below median)", d[d.vix_lag <= thr]),
                           ("stressed (VIX above median)", d[d.vix_lag > thr])]:
            row[name] = fmt(*corr_row(part, a, b)[:3])
        rows.append(row)
    reg = pd.DataFrame(rows).set_index("pair")
    reg.to_csv(OUT / "regimes.csv")
    L += [f"## 5. Calm vs. stressed markets (VIX threshold {np.exp(thr):.1f}, the 2011–2022 median)\n",
          reg.to_markdown(), ""]

    (OUT / "summary.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
