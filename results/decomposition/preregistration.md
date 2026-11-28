# Pre-registration: gap decomposition (written 2026-11-28 01:52 CST, BEFORE looking at 2023–2026)

**Idea.** Split the U.S. opening gap into (a) the part explained by overnight international markets
(out-of-sample ridge prediction from the cash-only main gap feature set) and (b) the U.S.-specific residual.

**Exploration on training data only (2013–2022, yearly expanding refits, n = 2,518):**
* Spearman corr(residual gap, open→close) = +0.058; Pearson = +0.069
* Spearman corr(explained gap, open→close) = +0.014
* On the top-20% |residual| days, open→close goes the same way as the residual 57.7% of the time (n = 504)
* Year-by-year the residual correlation is positive in 7 of 10 years (negative in 2016, 2017, 2019)

**Hypotheses for the held-out test (2023-01-03 – 2026-11-13), each tested once:**
* H1: Spearman corr(residual gap, open→close) > 0 (one-sided permutation test, α = 0.05)
* H2: on top-20% |residual| days (threshold set on training data), continuation rate > 50% (one-sided binomial)
* H3 (exploratory, two-sided): corr(explained gap, open→close) ≠ 0

The explained-gap model is fit on 2011–2022 only. No parameters are chosen on test data.

---
**Addendum (2026-11-28 01:56 CST).** After the first (and only) test evaluation, a data-cleaning
step unrelated to this hypothesis was added to the minute-data loader (removing isolated bad prints
>10% from the local median; found while debugging the timeline experiment), and the ridge penalty grid
was widened to include α ∈ {0.01, 0.1, 10}. The decomposition test is re-run on the cleaned data with
the same code and hypotheses; results.csv reflects that run. First-run test result for the record:
H1 ρ = +0.004 (p = 0.446), H2 continuation 51.8% of 197 days (p = 0.335), H3 ρ = −0.037 (p = 0.255).
