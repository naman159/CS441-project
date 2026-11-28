"""Task 4: gap decomposition, run exactly as pre-registered in
results/decomposition/preregistration.md.

Split the U.S. opening gap into the part explained by overnight international
markets (out-of-sample ridge from the cash-only main gap feature set) and a
U.S.-specific residual; test whether either predicts open->close.

    python -m src.decomposition
"""

import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C
from . import features as F
from .tasks import GAP_MAIN, GAP_SETS, add_task_columns, log, task_groups


def _ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 20)))


def perm_p_spearman(x, y, n=5000, seed=C.SEED, alternative="greater"):
    rng = np.random.default_rng(seed)
    obs = stats.spearmanr(x, y).statistic
    null = np.array([stats.spearmanr(x, rng.permutation(y)).statistic for _ in range(n)])
    if alternative == "greater":
        return obs, (1 + (null >= obs).sum()) / (1 + n)
    return obs, (1 + (np.abs(null) >= abs(obs)).sum()) / (1 + n)


def main():
    out = C.RESULTS_DIR / "decomposition"
    out.mkdir(parents=True, exist_ok=True)
    d = add_task_columns(pd.read_parquet(C.PROCESSED))
    cols = F.cols_for(task_groups(d), GAP_SETS[GAP_MAIN])
    tr, te = d.loc[: C.TRAIN_END].copy(), d.loc[C.TEST_START:].copy()

    # Training residuals: yearly expanding out-of-sample predictions (as in the exploration).
    tr["gap_hat"] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for yr in range(2013, 2023):
            a, b = tr.loc[: f"{yr-1}"], tr.loc[str(yr)]
            tr.loc[b.index, "gap_hat"] = _ridge().fit(a[cols], a.target_gap).predict(b[cols])
        te["gap_hat"] = _ridge().fit(tr[cols], tr.target_gap).predict(te[cols])
    tr = tr.dropna(subset=["gap_hat"])
    for x in (tr, te):
        x["gap_res"] = x.target_gap - x.gap_hat
    thr = tr.gap_res.abs().quantile(0.8)  # threshold fixed on training data

    rows = []
    for name, x in [("train 2013–2022 (exploration)", tr), ("TEST 2023–2026", te)]:
        r1, p1 = perm_p_spearman(x.gap_res.values, x.target_ret.values)
        big = x[x.gap_res.abs() > thr]
        k = int((np.sign(big.gap_res) == np.sign(big.target_ret)).sum())
        p2 = stats.binomtest(k, len(big), 0.5, alternative="greater").pvalue
        r3, p3 = perm_p_spearman(x.gap_hat.values, x.target_ret.values, alternative="two-sided")
        r0 = stats.spearmanr(x.target_gap, x.target_ret).statistic
        rows.append({"sample": name, "n": len(x), "rho_total_gap_vs_oc": r0,
                     "H1_rho_residual_vs_oc": r1, "H1_p": p1,
                     "H2_n_big": len(big), "H2_continuation_rate": k / len(big), "H2_p": p2,
                     "H3_rho_explained_vs_oc": r3, "H3_p": p3,
                     "explained_share_of_gap_var": 1 - x.gap_res.var() / x.target_gap.var()})
        log(f"  {name}: H1 rho={r1:+.3f} p={p1:.3f}  H2 rate={k/len(big):.3f} p={p2:.3f}  H3 rho={r3:+.3f}")
    res = pd.DataFrame(rows).set_index("sample")
    res.to_csv(out / "results.csv")
    by = te.groupby(te.index.year).apply(lambda x: pd.Series({
        "n": len(x), "rho_residual_vs_oc": stats.spearmanr(x.gap_res, x.target_ret).statistic,
        "rho_explained_vs_oc": stats.spearmanr(x.gap_hat, x.target_ret).statistic}), include_groups=False)
    t = res.loc["TEST 2023–2026"]
    verdict = []
    verdict.append(f"H1 (residual gap continues): rho = {t.H1_rho_residual_vs_oc:+.3f}, p = {t.H1_p:.3f} → "
                   + ("**supported**" if t.H1_p < 0.05 else "**not supported**"))
    verdict.append(f"H2 (big residual gaps continue): {t.H2_continuation_rate:.1%} of {int(t.H2_n_big)} days, "
                   f"p = {t.H2_p:.3f} → " + ("**supported**" if t.H2_p < 0.05 else "**not supported**"))
    verdict.append(f"H3 (explained gap related to open→close, two-sided): rho = {t.H3_rho_explained_vs_oc:+.3f}, "
                   f"p = {t.H3_p:.3f}")
    L = ["# Task 4: gap decomposition (pre-registered)\n",
         "See `preregistration.md` for the hypotheses, written before the test set was examined.\n",
         "## Verdict on the held-out test set\n", "\n".join(f"* {v}" for v in verdict),
         f"\nInternational markets explain {t.explained_share_of_gap_var:.0%} of the variance of the U.S. "
         "opening gap on the test set (out of sample).\n",
         "## Train vs. test\n", res.T.to_markdown(floatfmt=".3f"),
         "\n## Test by year (Spearman)\n", by.to_markdown(floatfmt=".3f")]
    (out / "summary.md").write_text("\n".join(L))
    log("decomposition done")


if __name__ == "__main__":
    main()
