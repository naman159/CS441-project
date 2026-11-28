"""Figures for the report, from the CSVs written by run_experiments.py.

    python -m src.plots
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C

# Validated categorical palette (fixed order) + recessive inks.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 9, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.labelcolor": INK2, "axes.edgecolor": GRID,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "legend.frameon": False, "lines.linewidth": 2,
})


def _ref(ax, x=None, y=None, label=None):
    if y is not None:
        ax.axhline(y, color=INK2, lw=1, ls="--", zorder=1)
    if x is not None:
        ax.axvline(x, color=INK2, lw=1, ls="--", zorder=1)


def model_auc():
    c = pd.read_csv(C.RESULTS_DIR / "classification_test.csv", index_col=0)
    c = c[c["auc_lo"] != c["auc_hi"]].sort_values("auc")
    fig, ax = plt.subplots(figsize=(6.5, 0.38 * len(c) + 1.2))
    y = np.arange(len(c))
    ax.hlines(y, c.auc_lo, c.auc_hi, color=BLUE, lw=2)
    ax.scatter(c.auc, y, s=40, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3)
    _ref(ax, x=0.5)
    ax.set_yticks(y, c.index)
    ax.set_xlabel("Test ROC-AUC (2023–2026), 95% block-bootstrap CI")
    ax.set_title("No model separates up from down days on held-out data")
    ax.grid(axis="y", visible=False)
    fig.savefig(C.FIG_DIR / "model_auc.png"); plt.close(fig)


def ablation_auc():
    a = pd.read_csv(C.RESULTS_DIR / "ablations.csv")
    order = list(dict.fromkeys(a.feature_set))[::-1]
    models = list(dict.fromkeys(a.model))
    fig, ax = plt.subplots(figsize=(6.5, 0.5 * len(order) + 1.2))
    for k, (m, col) in enumerate(zip(models, [BLUE, ORANGE])):
        sub = a[a.model == m].set_index("feature_set").loc[order]
        y = np.arange(len(order)) + (k - 0.5) * 0.28
        ax.hlines(y, sub.auc_lo, sub.auc_hi, color=col, lw=2)
        ax.scatter(sub.test_auc, y, s=36, color=col, edgecolor="white", linewidth=1.5, zorder=3, label=m)
    _ref(ax, x=0.5)
    ax.set_yticks(np.arange(len(order)), order)
    ax.set_xlabel("Test ROC-AUC, 95% CI")
    ax.set_title("Ablation by market group", pad=22)
    ax.legend(loc="lower left", ncols=2, bbox_to_anchor=(0, 1.0), borderaxespad=0.2)
    ax.grid(axis="y", visible=False)
    fig.savefig(C.FIG_DIR / "ablation_auc.png"); plt.close(fig)


def walk_forward():
    p = C.RESULTS_DIR / "walk_forward_by_year.csv"
    if not p.exists():
        return
    w = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    for m, col in zip(dict.fromkeys(w.model), [BLUE, ORANGE]):
        s = w[w.model == m]
        ax.plot(s.year, s.auc, color=col, marker="o", ms=5, mec="white", mew=1.5)
        ax.annotate(m, (s.year.iloc[-1], s.auc.iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", color=INK2)
    _ref(ax, y=0.5)
    ax.set_ylabel("Out-of-sample AUC")
    ax.set_title("Walk-forward AUC by year (refit each January)")
    ax.set_xlim(w.year.min() - 0.5, w.year.max() + 2)
    fig.savefig(C.FIG_DIR / "walk_forward_auc.png"); plt.close(fig)


def regime():
    d = pd.read_parquet(C.PROCESSED)
    win = 252
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    for col, color, lab in [("spy_gap", BLUE, "U.S. opening gap"),
                            ("dax_gap", ORANGE, "DAX opening gap"),
                            ("nikkei_ret", AQUA, "Nikkei overnight return")]:
        r = d[col].rolling(win).corr(d.target_ret)
        ax.plot(r.index, r, color=color, lw=1.3, label=lab)
    _ref(ax, y=0)
    ax.axvspan(pd.Timestamp(C.TEST_START), d.index[-1], color=GRID, alpha=0.5, lw=0)
    ax.text(pd.Timestamp(C.TEST_START), ax.get_ylim()[1], " test period", va="top", color=INK2)
    ax.set_ylabel("Rolling 1-yr corr. with S&P open→close")
    ax.set_title("Pre-open signals change sign across regimes", pad=22)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=3, borderaxespad=0.2)
    ax.set_xlim(d.index[win], d.index[-1])
    fig.savefig(C.FIG_DIR / "regime_correlations.png"); plt.close(fig)


def strategy():
    s = pd.read_csv(C.RESULTS_DIR / "strategy_curves.csv", parse_dates=["date"])
    keep = ["Always long"] + [c for c in s.columns if c.endswith("long/flat")]
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    for c, color in zip(keep, [INK2, BLUE, ORANGE]):
        ax.plot(s.date, 100 * s[c], color=color, lw=1.6)
        ax.annotate(c, (s.date.iloc[-1], 100 * s[c].iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", color=INK2)
    _ref(ax, y=0)
    ax.set_ylabel("Cumulative return, % (1 bp/side)")
    ax.set_title("Trading SPY open→close on the signal, test period")
    ax.set_xlim(s.date.iloc[0], s.date.iloc[-1] + pd.Timedelta(days=330))
    fig.savefig(C.FIG_DIR / "strategy.png"); plt.close(fig)


def main():
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    for f in (model_auc, ablation_auc, walk_forward, regime, strategy):
        f()
    print("figures ->", C.FIG_DIR)




# ----------------------------------------------------------------- follow-up tasks
def timeline():
    p = C.RESULTS_DIR / "timeline" / "curve.csv"
    if not p.exists():
        return
    r = pd.read_csv(p)
    order = list(dict.fromkeys(r.time_et))
    x = np.arange(len(order))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, (col, title) in zip(axes, [("gap", "U.S. opening gap (open vs. prior close)"),
                                       ("oc", "U.S. open → close (original task)")]):
        for info, color in [("International markets", BLUE), ("S&P futures (benchmark)", INK2),
                            ("Combined", ORANGE)]:
            s = r[r["info"] == info].set_index("time_et").loc[order]
            ax.fill_between(x, s[f"{col}_auc_lo"], s[f"{col}_auc_hi"], color=color, alpha=0.12, lw=0)
            ax.plot(x, s[f"{col}_auc"], color=color, lw=2, marker="o", ms=4, mec="white", mew=1, label=info,
                    ls="--" if "benchmark" in info else "-")
        _ref(ax, y=0.5)
        ax.set_xticks(x, order)
        ax.set_xlabel("Clock time (ET) at which the prediction is made")
        ax.set_title(title, fontsize=10)
    axes[0].set_ylabel("Test AUC (2023–2026), 95% CI")
    axes[0].legend(loc="upper left")
    fig.suptitle("Overnight information predicts the U.S. open, not what happens after it",
                 x=0.06, ha="left", fontweight="bold", fontsize=11)
    fig.savefig(C.FIG_DIR / "information_timeline.png"); plt.close(fig)


def gap_sets():
    p = C.RESULTS_DIR / "gap" / "information_sets.csv"
    if not p.exists():
        return
    a = pd.read_csv(p)
    a = a[a.model == "LogReg"].iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.8, 0.45 * len(a) + 1.2))
    y = np.arange(len(a))
    colors = [INK2 if "Benchmark" in f else BLUE for f in a.feature_set]
    ax.hlines(y, a.auc_lo, a.auc_hi, color=colors, lw=2)
    ax.scatter(a.auc, y, s=40, c=colors, edgecolor="white", linewidth=1.5, zorder=3)
    for yi, (auc, acc) in enumerate(zip(a.auc, a.accuracy)):
        ax.annotate(f"acc {acc:.0%}", (a.auc_hi.iloc[yi], yi), xytext=(6, 0), textcoords="offset points",
                    va="center", color=INK2, fontsize=8)
    _ref(ax, x=0.5)
    ax.set_yticks(y, a.feature_set)
    ax.set_xlabel("Test AUC for gap direction (LogReg), 95% CI")
    ax.set_title("Predicting the U.S. opening gap from what is known overnight")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0.45, 1.02)
    fig.savefig(C.FIG_DIR / "gap_information_sets.png"); plt.close(fig)


def vol_sets():
    p = C.RESULTS_DIR / "vol" / "results.csv"
    if not p.exists():
        return
    a = pd.read_csv(p)
    a = a[a.model == "Ridge"].iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.8, 0.45 * len(a) + 1.2))
    y = np.arange(len(a))
    ax.barh(y, a.oos_r2, color=BLUE, height=0.55)
    for yi, (r2, pv) in enumerate(zip(a.oos_r2, a.p_not_better_than_HAR)):
        ax.annotate(f"R² {r2:.3f}" + ("" if "HAR baseline" in a.feature_set.iloc[yi] else f"  (p vs HAR {pv:.3f})"),
                    (max(r2, 0), yi), xytext=(4, 0), textcoords="offset points", va="center", color=INK2, fontsize=8)
    ax.set_yticks(y, a.feature_set)
    ax.set_xlabel("Out-of-sample R², log intraday range (test 2023–2026, ridge)")
    ax.set_title("Predicting how big the U.S. day will be")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(min(0, a.oos_r2.min()) - 0.02, a.oos_r2.max() * 1.45)
    fig.savefig(C.FIG_DIR / "vol_information_sets.png"); plt.close(fig)


def task_walk_forward():
    pg, pv = C.RESULTS_DIR / "gap" / "walk_forward_by_year.csv", C.RESULTS_DIR / "vol" / "walk_forward_by_year.csv"
    if not (pg.exists() and pv.exists()):
        return
    g, v = pd.read_csv(pg), pd.read_csv(pv)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    axes[0].plot(g.year, g.auc, color=BLUE, marker="o", ms=5, mec="white", mew=1.5)
    _ref(axes[0], y=0.5)
    axes[0].set_title("Gap direction: walk-forward AUC (main set)", fontsize=10)
    axes[0].set_ylabel("AUC")
    axes[1].plot(v.year, v.r2_har, color=INK2, marker="o", ms=5, mec="white", mew=1.5, ls="--", label="HAR baseline")
    axes[1].plot(v.year, v.r2_main, color=BLUE, marker="o", ms=5, mec="white", mew=1.5, label="+ international magnitudes")
    _ref(axes[1], y=0)
    axes[1].set_title("Intraday range: walk-forward R²", fontsize=10)
    axes[1].legend(loc="lower left")
    fig.savefig(C.FIG_DIR / "tasks_walk_forward.png"); plt.close(fig)


def main_all():
    main()
    for f in (timeline, gap_sets, vol_sets, task_walk_forward):
        f()


if __name__ == "__main__":
    main_all()
