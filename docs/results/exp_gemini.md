# StatEval Experiment Report: `exp_gemini`

**Suite:** 37 tasks × 5 runs per agent (740 total records; 0 infrastructure errors excluded)  
**Bootstrap / Permutation Replicates:** B = 10000, R = 10000, α = 0.05 (Holm-Bonferroni FWER corrected)  
**Models Recorded:** gemini-2.5-flash, gemini-2.5-flash-lite

> **Note on Uncertainty:** Single pass rates conflate task-sampling variance and run-to-run stochasticity. Every score below carries a task-level cluster bootstrap 95% confidence interval (`resample_runs=False`).

---

## 1. Agent Summary & Statistical Tiers

| Tier | Agent | Model | Pass Rate (95% CI) | pass@5 | pass^5 | Cost / Run | Cost / Success | Mean Steps | Mean Latency | Pareto |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tier 1** | `gemini-a0-baseline` | `gemini-2.5-flash` | **0.0%** [0.0, 2.0] | 0.0% | 0.0% | $0.0000 | ∞ | 0.00 | 0.00s | ★ |
| **Tier 1** | `gemini-a1-selfcorrect` | `gemini-2.5-flash` | **0.0%** [0.0, 2.0] | 0.0% | 0.0% | $0.0000 | ∞ | 0.00 | 0.00s | ★ |
| **Tier 1** | `gemini-a2-no-selfcorrect` | `gemini-2.5-flash` | **0.0%** [0.0, 2.0] | 0.0% | 0.0% | $0.0000 | ∞ | 0.00 | 0.00s | ★ |
| **Tier 1** | `gemini-a3-flash-lite` | `gemini-2.5-flash-lite` | **0.0%** [0.0, 2.0] | 0.0% | 0.0% | $0.0000 | ∞ | 0.00 | 0.00s | ★ |


![Tier Dot and Whisker Plot](figures/tier_dot_whisker.png)

---

## 2. Pairwise Significance Matrix (Paired Sign-Flip + Holm Correction)

| Agent A | Agent B | Diff (pp) | 95% Paired CI (pp) | Std. Effect ($d_z$) | Raw $p$ | Holm $p$ | BH $p$ | McNemar (Att. 1) $p$ | Significant (Holm) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gemini-a0-baseline` | `gemini-a1-selfcorrect` | +0.0 | [+0.0, +0.0] | +0.00 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | No |
| `gemini-a0-baseline` | `gemini-a2-no-selfcorrect` | +0.0 | [+0.0, +0.0] | +0.00 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | No |
| `gemini-a0-baseline` | `gemini-a3-flash-lite` | +0.0 | [+0.0, +0.0] | +0.00 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | No |
| `gemini-a1-selfcorrect` | `gemini-a2-no-selfcorrect` | +0.0 | [+0.0, +0.0] | +0.00 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | No |
| `gemini-a1-selfcorrect` | `gemini-a3-flash-lite` | +0.0 | [+0.0, +0.0] | +0.00 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | No |
| `gemini-a2-no-selfcorrect` | `gemini-a3-flash-lite` | +0.0 | [+0.0, +0.0] | +0.00 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | No |


---

## 3. Tier Groupings

- **Tier 1:** `gemini-a0-baseline`, `gemini-a1-selfcorrect`, `gemini-a2-no-selfcorrect`, `gemini-a3-flash-lite`


*Caveats:* Statistical ties are not transitive, and failing to reject the null ($p_{\text{Holm}} \ge 0.05$) indicates insufficient evidence to separate agents on 37 tasks—not proof of equivalence.

---

## 4. Capability vs. Reliability (`pass@k` and `pass^k`)

| Agent | k=1 (pass@1 / pass^1) | k=5 pass@5 | k=5 pass^5 | Reliability Gap |
| :--- | :---: | :---: | :---: | :---: |
| `gemini-a0-baseline` | 0.0% | 0.0% | 0.0% | 0.0 pp |
| `gemini-a1-selfcorrect` | 0.0% | 0.0% | 0.0% | 0.0 pp |
| `gemini-a2-no-selfcorrect` | 0.0% | 0.0% | 0.0% | 0.0 pp |
| `gemini-a3-flash-lite` | 0.0% | 0.0% | 0.0% | 0.0 pp |


![pass@k vs pass^k curves](figures/passk_curves.png)

---

## 5. Power & Task-Budget Curve

Comparing `gemini-a0-baseline` vs. `gemini-a3-flash-lite`:
- Observed paired difference $|\Delta| = 0.0$ pp, paired SD $\sigma_d = 0.000$
- Classical 80% power sample size for $\Delta = 10$ pp: **1 tasks** (for $\Delta = 15$ pp: **1 tasks**)


![Task-Budget Curve](figures/budget_curve.png)

*Limitation:* Finite-pool subsampling without replacement overstates stability as $m$ approaches $N = 37$.

---

## 6. Exploratory Category Breakdown

![Category Breakdown Heatmap](figures/category_heatmap.png)

*(Exploratory only; not multiplicity-adjusted.)*

---

## 7. Cost vs. Accuracy Pareto Frontier

![Cost vs Accuracy Pareto](figures/cost_vs_accuracy.png)

---

## 8. Variance Decomposition (Task Identity vs. Run Noise)

| Agent | Task Share (ICC) | Run Noise Share (1 - ICC) | MS Between | MS Within |
| :--- | :---: | :---: | :---: | :---: |
| `gemini-a0-baseline` | 0.0% | 100.0% | 0.0000 | 0.0000 |
| `gemini-a1-selfcorrect` | 0.0% | 100.0% | 0.0000 | 0.0000 |
| `gemini-a2-no-selfcorrect` | 0.0% | 100.0% | 0.0000 | 0.0000 |
| `gemini-a3-flash-lite` | 0.0% | 100.0% | 0.0000 | 0.0000 |


![Variance Decomposition](figures/variance_decomposition.png)

---

## 9. Verifier Audit

- No human review audit CSV attached to this report yet. Run `stateval audit --results <raw_dir> --sample 0.1` to generate the review sheet, then pass `--audit` to `stateval analyze`.


---

## 10. Limitations & Threats to Validity

1. **Suite Scope:** Results measure performance on this specific 37-task SQLite sales analysis suite and cannot be generalized as a universal leaderboard ranking.
2. **Binary Scoring:** Deterministic pass/fail verification ignores partial progress and reasoning quality beyond final output correctness.
3. **Simulated vs. Live LLM Runs:** Where `MockAgent` configurations are used, results validate the statistical and operational pipeline under known ground-truth parameters rather than live model API behavior.
4. **Finite-Population Subsampling:** The task-budget curve draws from a fixed pool of $N=37$ tasks, understating variance near $m \approx N$.