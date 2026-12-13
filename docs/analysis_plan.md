# Pre-Registered Statistical Analysis Plan

**Experiment ID:** `exp_sim` (calibrated simulation benchmark) / `exp_live` (live Anthropic API template)  
**Suite:** `suites/data_analysis` (`split: test`, $N = 37$ held-out tasks; `dev` split $N = 15$ strictly isolated for prompt/suite calibration)  
**Replicates:** $k = 5$ runs per task per agent ($4 \times 37 \times 5 = 740$ scheduled runs)  
**Seed:** `20260101` (controls task-agent-attempt interleaving and all bootstrap/permutation RNGs)

> **Transparency Note:** The committed `results/raw/exp_sim` dataset executes the full StatEval pipeline (async interleaved scheduler, deterministic SQL/set/refusal verifiers, append-only JSONL store, and cost accounting) using calibrated `MockAgent` adapters because no live LLM API key was configured during initial repository build. To run against live Anthropic/LangGraph agents, set `ANTHROPIC_API_KEY` and execute `stateval run --config configs/experiment.example.yaml`.

---

## 1. Hypotheses & Planned Comparisons

We evaluate four configurations:
- **`A0` (`sim-a0-baseline`)**: Single-shot prompt with schema DDL, no SQL execution tools.
- **`A1` (`sim-a1-selfcorrect`)**: LangGraph SQL analyst agent with read-only SQLite tool and SQL self-correction loop.
- **`A2` (`sim-a2-no-selfcorrect`)**: Ablation of `A1` with self-correction disabled.
- **`A3` (`sim-a3-small-model`)**: `A1` architecture on a smaller/cheaper model tier.

**Primary Metric:** Mean per-task pass rate with 95% task-level cluster bootstrap confidence intervals ($B = 10,000$ resamples).

**All-Pairs Comparisons (Holm-Bonferroni Family-Wise Error Control at $\alpha = 0.05$):**
All $\binom{4}{2} = 6$ pairwise comparisons are tested via two-sided paired sign-flip permutation tests ($R = 10,000$ permutations) on per-task pass-rate differences $d_i = \bar{y}_{A,i} - \bar{y}_{B,i}$, paired with 95% paired bootstrap CIs and single-run (attempt 1) exact McNemar cross-checks. Family-wise error rate is controlled across all 6 comparisons via Holm-Bonferroni.

---

## 2. Secondary & Exploratory Analyses

Labeled strictly as **exploratory** (not multiplicity-adjusted):
1. `pass@5` (capability: at least 1 of 5 succeeds) and `pass^5` (reliability: all 5 succeed).
2. Cost per run, cost per success, and Pareto cost-vs-accuracy frontier.
3. Per-category pass rate breakdown (`lookup`, `aggregation`, `join`, `forecast`, `ambiguous`, `unanswerable`, `adversarial`).
4. One-way random-effects variance decomposition (ICC: task share vs. run noise share).
5. Task-budget subsampling curve ($m = 5, 10, \dots, 35, 37$).

---

## 3. Operational & Data-Exclusion Rules

1. **No Peeking / Fixed Sample Size:** $N = 37$ test tasks and $k = 5$ runs per task are fixed prior to execution; no extra runs or tasks are added after inspecting results.
2. **Interleaved Randomized Execution:** Work items `(task, agent, attempt)` are shuffled with seed `20260101` to prevent time-of-day API drift from biasing a single agent.
3. **Infrastructure Error Policy:** Transient timeouts, HTTP 429, and 5xx errors are retried up to 3 times with exponential backoff and jitter. Persistent infrastructure failures are recorded with `infra_error=True, passed=None`, excluded from per-task pass rates (never silently counted as agent failures), and explicitly reported alongside counts of any tasks with zero valid runs.
4. **Verifier Audit:** All tasks pass automated oracle (100% pass), no-op (100% fail), and mutant rejection audits prior to execution, followed by a stratified 10% human-review verdict sheet (`scripts/review_sample.py`) reporting estimated verifier error rate with a 95% Wilson CI.
