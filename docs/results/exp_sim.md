# StatEval Experiment Report: `exp_sim`

**Suite:** 37 tasks × 5 runs per agent (740 total records; 0 infrastructure errors excluded)  
**Bootstrap / Permutation Replicates:** B = 10000, R = 10000, α = 0.05 (Holm-Bonferroni FWER corrected)  
**Models Recorded:** sim-haiku-3-5, sim-sonnet-4

> **Note on Uncertainty:** Single pass rates conflate task-sampling variance and run-to-run stochasticity. Every score below carries a task-level cluster bootstrap 95% confidence interval (`resample_runs=False`).

---

## 1. Agent Summary & Statistical Tiers

| Tier | Agent | Model | Pass Rate (95% CI) | pass@5 | pass^5 | Cost / Run | Cost / Success | Mean Steps | Mean Latency | Pareto |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tier 1** | `sim-a1-selfcorrect` | `sim-sonnet-4` | **80.5%** [72.4, 88.1] | 100.0% | 51.4% | $0.0205 | $0.0254 | 4.19 | 2.60s | ★ |
| **Tier 1** | `sim-a2-no-selfcorrect` | `sim-sonnet-4` | **78.9%** [70.3, 86.5] | 97.3% | 43.2% | $0.0148 | $0.0188 | 3.21 | 1.91s | ★ |
| **Tier 1** | `sim-a3-small-model` | `sim-haiku-3-5` | **69.7%** [60.0, 78.9] | 97.3% | 35.1% | $0.0050 | $0.0072 | 4.30 | 1.31s | ★ |
| **Tier 2** | `sim-a0-baseline` | `sim-sonnet-4` | **35.7%** [25.9, 45.9] | 78.4% | 5.4% | $0.0055 | $0.0154 | 1.64 | 0.90s | — |


![Tier Dot and Whisker Plot](figures/exp_sim/tier_dot_whisker.png)

---

## 2. Pairwise Significance Matrix (Paired Sign-Flip + Holm Correction)

| Agent A | Agent B | Diff (pp) | 95% Paired CI (pp) | Std. Effect ($d_z$) | Raw $p$ | Holm $p$ | BH $p$ | McNemar (Att. 1) $p$ | Significant (Holm) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sim-a1-selfcorrect` | `sim-a2-no-selfcorrect` | +1.6 | [-5.9, +9.2] | +0.07 | 0.7898 | 0.7898 | 0.7898 | 1.0000 | No |
| `sim-a1-selfcorrect` | `sim-a3-small-model` | +10.8 | [+2.7, +19.5] | +0.41 | 0.0218 | 0.0654 | 0.0327 | 1.0000 | No |
| `sim-a1-selfcorrect` | `sim-a0-baseline` | +44.9 | [+35.1, +54.6] | +1.46 | 0.0001 | 0.0006 | 0.0002 | 0.0001 | **Yes** |
| `sim-a2-no-selfcorrect` | `sim-a3-small-model` | +9.2 | [-1.6, +20.0] | +0.27 | 0.1292 | 0.2584 | 0.1550 | 1.0000 | No |
| `sim-a2-no-selfcorrect` | `sim-a0-baseline` | +43.2 | [+34.1, +52.4] | +1.54 | 0.0001 | 0.0006 | 0.0002 | 0.0000 | **Yes** |
| `sim-a3-small-model` | `sim-a0-baseline` | +34.1 | [+24.3, +44.3] | +1.08 | 0.0001 | 0.0006 | 0.0002 | 0.0000 | **Yes** |


---

## 3. Tier Groupings

- **Tier 1:** `sim-a1-selfcorrect`, `sim-a2-no-selfcorrect`, `sim-a3-small-model`
- **Tier 2:** `sim-a0-baseline`


*Caveats:* Statistical ties are not transitive, and failing to reject the null ($p_{\text{Holm}} \ge 0.05$) indicates insufficient evidence to separate agents on 37 tasks—not proof of equivalence.

---

## 4. Capability vs. Reliability (`pass@k` and `pass^k`)

| Agent | k=1 (pass@1 / pass^1) | k=5 pass@5 | k=5 pass^5 | Reliability Gap |
| :--- | :---: | :---: | :---: | :---: |
| `sim-a1-selfcorrect` | 80.5% | 100.0% | 51.4% | 48.6 pp |
| `sim-a2-no-selfcorrect` | 78.9% | 97.3% | 43.2% | 54.1 pp |
| `sim-a3-small-model` | 69.7% | 97.3% | 35.1% | 62.2 pp |
| `sim-a0-baseline` | 35.7% | 78.4% | 5.4% | 73.0 pp |


![pass@k vs pass^k curves](figures/exp_sim/passk_curves.png)

---

## 5. Power & Task-Budget Curve

Comparing `sim-a1-selfcorrect` vs. `sim-a0-baseline`:
- Observed paired difference $|\Delta| = 44.9$ pp, paired SD $\sigma_d = 0.307$
- Classical 80% power sample size for $\Delta = 10$ pp: **74 tasks** (for $\Delta = 15$ pp: **33 tasks**)


![Task-Budget Curve](figures/exp_sim/budget_curve.png)

*Limitation:* Finite-pool subsampling without replacement overstates stability as $m$ approaches $N = 37$.

---

## 6. Exploratory Category Breakdown

![Category Breakdown Heatmap](figures/exp_sim/category_heatmap.png)

*(Exploratory only; not multiplicity-adjusted.)*

---

## 7. Cost vs. Accuracy Pareto Frontier

![Cost vs Accuracy Pareto](figures/exp_sim/cost_vs_accuracy.png)

---

## 8. Variance Decomposition (Task Identity vs. Run Noise)

| Agent | Task Share (ICC) | Run Noise Share (1 - ICC) | MS Between | MS Within |
| :--- | :---: | :---: | :---: | :---: |
| `sim-a0-baseline` | 29.0% | 71.0% | 0.5015 | 0.1649 |
| `sim-a1-selfcorrect` | 21.5% | 78.5% | 0.2943 | 0.1243 |
| `sim-a2-no-selfcorrect` | 24.5% | 75.5% | 0.3327 | 0.1270 |
| `sim-a3-small-model` | 25.3% | 74.7% | 0.4291 | 0.1595 |


![Variance Decomposition](figures/exp_sim/variance_decomposition.png)

---

## 9. Verifier Audit

- **Human Review Sample:** 74 verdicts reviewed
- **Observed Disagreements:** 0 (false passes: 0, false fails: 0)
- **Estimated Verifier Error Rate:** **0.00%** (95% Wilson CI: [0.00%, 4.93%])


---

## 10. Limitations & Threats to Validity

1. **Suite Scope:** Results measure performance on this specific 37-task SQLite sales analysis suite and cannot be generalized as a universal leaderboard ranking.
2. **Binary Scoring:** Deterministic pass/fail verification ignores partial progress and reasoning quality beyond final output correctness.
3. **Simulated vs. Live LLM Runs:** Where `MockAgent` configurations are used, results validate the statistical and operational pipeline under known ground-truth parameters rather than live model API behavior.
4. **Finite-Population Subsampling:** The task-budget curve draws from a fixed pool of $N=37$ tasks, understating variance near $m \approx N$.