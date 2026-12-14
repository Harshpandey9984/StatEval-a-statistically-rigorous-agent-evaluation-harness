# Why Your Agent's "80% Pass Rate" Is Probably Lying to You

*Lessons from building **StatEval**, a statistically rigorous evaluation harness for LLM agents.*

## The Hook: What a Single Pass Rate Hides

Suppose you tweak your SQL analyst agent's prompt, run it once across 37 evaluation tasks, and see its pass rate jump from **70% to 80%**. Ship it, right?

Probably not. That single number hides two independent sources of noise:
1. **Task-sampling noise:** Those 37 tasks are a small draw from all the questions users will ask. Another 37 tasks could easily shift your score by 8–10 percentage points.
2. **Run-to-run stochasticity:** Even at `temperature=0.0`, tool-using agents fail intermittently from API nondeterminism, tool-call ordering, and minor SQL formatting slips.

Recent benchmark audits have shown that many frontier-agent leaderboard gaps sit entirely inside statistical noise—and that bugs in test verifiers can exceed the gaps between models. I built **StatEval** to stop guessing and measure agent improvements like an engineer.

---

## What I Built

**StatEval** is an installable Python library and CLI (`stateval`) designed around three principles:
- **Deterministic separation of execution and analysis:** An async, resume-safe, budget-capped runner writes append-only JSONL `RunRecord`s. Statistical analysis and report generation run offline at zero API cost.
- **Leakage-free deterministic verification:** Agents only see `TaskPublic` (ground-truth SQL and expected values are stripped) and are graded deterministically across `numeric`, `set`, `ordered_set`, `text`, `refusal` (with SHA-256 DB integrity checks), and Phase 2 `pytest` sandboxes.
- **Audited verifiers before trusting scores:** Every task passes an automated 3-stage audit (oracle pass, no-op fail, mutant rejection), plus a stratified 10% human-review sheet with a Wilson CI on verifier error rate.

---

## The Two Statistical Ideas That Change How You Read Results

### 1. Resample Tasks, Not Pooled Runs (Cluster Bootstrap)
If you run 45 tasks 5 times each, you have 225 verdicts—but you do **not** have 225 independent data points. Runs on the same task share task difficulty. In our Monte Carlo validation (400 replicates per regime), pooling all 225 runs as independent produced 95% confidence intervals whose true coverage collapsed to **88.2%** under moderate task heterogeneity and **76.8%** under high heterogeneity—whereas task-level cluster bootstrap maintained **93.5%–93.8%** empirical coverage.

### 2. Paired Sign-Flip Tests + Holm Correction + `pass^k`
Instead of comparing two agents with unpaired intervals, StatEval computes per-task differences $d_i = \bar{y}_{A,i} - \bar{y}_{B,i}$ (canceling out task difficulty), tests them with a 10,000-replicate sign-flip permutation test, and controls family-wise error across all $\binom{A}{2}$ comparisons via **Holm-Bonferroni**.

---

## Concrete Findings from Our Calibrated 4-Agent Simulation (`exp_sim`)

Running 4 calibrated `MockAgent` configurations × 37 held-out `test` tasks × 5 runs (740 simulated runs total; 0 infrastructure errors; 52/52 tasks passing automated oracle, no-op, mutant, and SQL-vs-pandas verification) demonstrates two statistical phenomena a single-run leaderboard completely misses:

1. **A 10.8-point leaderboard lead wasn't statistically separable on 37 tasks—and the cheaper model sat on the Pareto frontier.**  
   `sim-a1-selfcorrect` scored **80.5%** [72.4%, 88.1%] vs. `sim-a3-small-model` at **69.7%** [60.0%, 78.9%]. Before multiplicity correction, the paired test gave $p = 0.0218$; after Holm-Bonferroni correction across 6 comparisons, $p_{\text{Holm}} = 0.0654$—placing `sim-a1-selfcorrect`, `sim-a2-no-selfcorrect` (78.9%), and `sim-a3-small-model` (69.7%) in the **same Tier 1**, while `sim-a3-small-model` cost **4.1× less per run** (\$0.0050 vs. \$0.0205). Power analysis showed that reliably separating a 10 pp difference at 80% power requires **74 tasks**, not 37.
2. **A 48.6-point gap between capability (`pass@5`) and reliability (`pass^5`).**  
   `sim-a1-selfcorrect` achieved **100.0% `pass@5`** (it solved every single task at least once in 5 tries), yet its **`pass^5` was only 51.4%** (succeeding 5/5 times on barely half the suite), with 78.5% of outcome variance driven by run-to-run noise (`1 - ICC`). For production automation, `pass^k` is the metric that matters.

---

## What's Next

The full codebase—including native Google Gemini and Anthropic/LangGraph SQL analyst adapters, 52 dual-verified SQLite tasks, a Phase 2 Docker code-fix scaffold, an interactive FastAPI workbench, 57 unit/property/integration tests, and full Monte Carlo simulations—is open source and ready to run on your own LLM agents:

```bash
stateval run --config configs/experiment.example.yaml --budget-usd 50
```
