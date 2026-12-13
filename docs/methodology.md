# Statistical Methodology

StatEval separates two distinct sources of evaluation uncertainty that single-run pass rates collapse:
1. **Task-sampling noise** — your benchmark tasks are a finite sample of the task distribution an agent will encounter in production.
2. **Run-to-run stochasticity** — even at `temperature=0.0`, LLM agents exhibit variance from token sampling, tool-call ordering, and backend non-determinism.

---

## 1. Wilson Score Interval (Single Proportion)

For $c$ successes out of $n$ independent Bernoulli trials with $\hat{p} = c / n$, the naive Wald interval $\hat{p} \pm z \sqrt{\hat{p}(1-\hat{p})/n}$ collapses to zero width at $\hat{p} \in \{0, 1\}$ and can overshoot $[0, 1]$ at small $n$. StatEval uses the Wilson score interval (`stateval.stats.wilson_interval`):

$$\text{center} = \frac{\hat{p} + z^2 / (2n)}{1 + z^2 / n}, \qquad \text{half-width} = \frac{z \sqrt{\hat{p}(1-\hat{p})/n + z^2 / (4n^2)}}{1 + z^2 / n}$$

where $z = \Phi^{-1}(1 - \alpha/2) \approx 1.96$ for 95% confidence. We use Wilson intervals for per-task pass rates, single-run suite pass rates, human verifier audit error rates, and degenerate all-pass/all-fail bootstrap fallbacks. Verified to agree with `statsmodels.stats.proportion.proportion_confint(..., method="wilson")` to $< 10^{-10}$.

---

## 2. Task-Level Cluster Bootstrap

Repeated runs of the same task share task difficulty and are positively correlated ($\text{ICC} > 0$). Pooling all $m \times k$ runs as independent observations understates standard errors and yields anti-conservative confidence intervals:

![Cluster vs Naive Pooled CI Coverage](figures/naive_vs_cluster.png)

In our 400-replicate Monte Carlo experiment ($m = 45$ tasks, $k = 5$ runs), task-level cluster bootstrap maintained **93.5%–93.8%** coverage across low, moderate, and high task heterogeneity, whereas naive pooled bootstrap dropped to **88.2%** (moderate ICC) and **76.8%** (high ICC).

**Procedure (`stateval.stats.cluster_bootstrap_ci`):**
- Given an $m \times k$ task-by-run matrix (NaN for infrastructure errors), drop tasks with 0 valid runs (and report the count).
- For $b = 1, \dots, B$ ($B = 10,000$): sample $m$ task indices with replacement. Optionally (`resample_runs=True`), also resample valid runs within each sampled task. Compute the mean of per-task pass rates $\bar{s}_b$.
- Report the 2.5th and 97.5th percentiles of $\{\bar{s}_b\}$.

---

## 3. Paired Sign-Flip Permutation Test & McNemar Cross-Check

Comparing agents $A$ and $B$ on the **same** $m$ tasks removes shared task-difficulty variance. Let $d_i = \bar{y}_{A,i} - \bar{y}_{B,i}$ for task $i$. Under the null hypothesis of equal performance, the sign of each $d_i$ is exchangeable (`stateval.stats.paired_signflip_test`):

1. Test statistic: $\bar{d} = \frac{1}{m}\sum_{i=1}^m d_i$.
2. Standardized paired effect size: $d_z = \bar{d} / s_d$.
3. Draw $R = 10,000$ independent sign vectors $\epsilon^{(r)} \in \{-1, +1\}^m$ and compute $\bar{d}^{(r)} = \frac{1}{m}\sum_i \epsilon_i^{(r)} d_i$.
4. Two-sided $p$-value with $+1$ continuity correction:
   $$p = \frac{1 + \sum_{r=1}^R \mathbb{I}(|\bar{d}^{(r)}| \ge |\bar{d}|)}{R + 1}$$
5. Report alongside a 95% paired task-level bootstrap CI for $\bar{d}$. For single-run binary outcomes (Attempt 1), StatEval also reports the exact two-sided McNemar binomial test (`stateval.stats.mcnemar_test`).

---

## 4. Multiple Comparisons (Holm-Bonferroni) & Tier Groupings

With $A = 4$ agents, there are $\binom{4}{2} = 6$ pairwise tests; unadjusted testing at $\alpha = 0.05$ inflates the family-wise error rate (FWER). StatEval applies **Holm-Bonferroni** (`stateval.stats.holm_adjust`), which controls FWER $\le \alpha$ uniformly while strictly dominating plain Bonferroni in power. Both raw $p$, Holm $p$, and Benjamini-Hochberg $p$ (`bh_adjust`) are reported.

**Statistical Tiers (`stateval.stats.tiers`):**
1. Rank agents descending by mean pass rate.
2. Tier 1 consists of the top agent plus all remaining agents with $p_{\text{Holm}}(\text{top}, b) \ge \alpha$.
3. Remove Tier 1 and repeat on the remainder.

*Important caveats:* Statistical ties are non-transitive, and $p_{\text{Holm}} \ge \alpha$ means insufficient evidence to separate agents—not proof of equality.

---

## 5. `pass@k` (Capability) vs. `pass^k` (Reliability)

For a task with $n$ valid runs and $c$ successes (`stateval.stats.passk`):

$$\text{pass@}k = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}} \quad (= 1 \text{ if } n-c < k), \qquad \text{pass}^k = \frac{\binom{c}{k}}{\binom{n}{k}} \quad (= 0 \text{ if } c < k)$$

Both are unbiased minimum-variance estimators using all $n$ runs rather than just the first $k$, and are verified against brute-force subset enumeration for $n \le 6$.

---

## 6. Power, Task-Budget Curve, and Variance Decomposition

- **Task-Budget Curve (`stateval.stats.budget_curve`):** Subsamples $m \in \{5, 10, \dots, N\}$ tasks without replacement $R_{\text{sub}}$ times, re-running the paired sign-flip test to plot detection power and directional sign agreement vs. $m$.
- **Classical Paired Sample Size (`classical_sample_size`):**
  $$N \approx \left\lceil \frac{(z_{1-\alpha/2} + z_{\text{power}})^2 \sigma_d^2}{\Delta^2} \right\rceil$$
- **One-Way Variance Decomposition (`stateval.stats.icc_oneway`):** Estimates $\text{ICC}(1)$ from the task-by-run matrix using one-way random-effects ANOVA ($\text{MS}_{\text{between}}$, $\text{MS}_{\text{within}}$, and unbalanced effective cluster size $k_0$) to separate **task share** ($\text{ICC}$) from **run noise share** ($1 - \text{ICC}$).
