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


if __name__ == "__main__":
    main()
