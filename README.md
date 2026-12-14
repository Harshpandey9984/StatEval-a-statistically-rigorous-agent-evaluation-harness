# StatEval: A Statistically Rigorous Evaluation Harness for LLM Agents

[![CI](https://github.com/Harshpandey9984/StatEval-a-statistically-rigorous-agent-evaluation-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/Harshpandey9984/StatEval-a-statistically-rigorous-agent-evaluation-harness/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

**StatEval** runs AI agents across a task suite multiple times, checks every outcome with an audited deterministic verifier, and reports scores with **task-level cluster bootstrap confidence intervals, paired sign-flip permutation tests with Holm-Bonferroni correction, statistical tier groupings, `pass@k` vs. `pass^k`, task-budget power curves, variance decomposition (ICC), and cost-vs-accuracy Pareto frontiers.**

> **Honest Scope:** StatEval is **not** a new public benchmark or frontier-model leaderboard. It is a reproducible measurement tool plus an audited task suite and experiment pipeline so you can distinguish real agent improvements from sampling and stochastic noise on your own tasks.

---

## The Problem in One Picture

Most agent evaluations report a single pass rate from a single run (e.g., *"Agent A scored 80.5%"*). That single number hides two independent uncertainties—**which tasks were sampled** and **how reliably the agent behaves across runs**—and leads teams to ship changes that sit inside noise.

![Agent Performance & Statistical Tiers](docs/results/figures/exp_sim/tier_dot_whisker.png)

---

## Quickstart (3 Commands)

```bash
# 1. Install package (use ".[all]" for Anthropic + LangGraph adapters)
pip install -e ".[dev]"

# 2. Audit all 52 tasks (oracle 100% pass, no-op 100% fail, mutant rejection, SQL vs. pandas cross-check)
stateval validate-suite suites/data_analysis

# 3. Run zero-cost smoke experiment, analyze raw JSONL, and generate Markdown + HTML reports
stateval run --config configs/experiment_smoke.yaml
stateval analyze --results results/smoke/raw --out results/smoke/processed
stateval report --processed results/smoke/processed --out results/smoke/report.md

# 4. Launch the interactive web workbench (Overview, Live Playground, Suite Audit, 10% Human Audit)
stateval ui --port 8501
```

### Deploy on Render (1-Click Blueprint)

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/Harshpandey9984/StatEval-a-statistically-rigorous-agent-evaluation-harness)

The repository includes [`render.yaml`](render.yaml) and [`Dockerfile`](Dockerfile) configured with `/health` check and automatic `$PORT` binding. Optionally set `GEMINI_API_KEY` or `ANTHROPIC_API_KEY` in Render Environment Variables (MockAgent & committed `exp_sim` exploration work with zero keys).

To run against **live Google Gemini agents** (zero extra SDK installs required; uses `GEMINI_API_KEY` from [`.env.example`](.env.example)), preview spend with `--dry-run`, and execute:

```bash
stateval run --config configs/experiment_gemini.yaml --dry-run
stateval run --config configs/experiment_gemini.yaml --budget-usd 15
```

Or to run against **live Anthropic / LangGraph SQL agents** (`pip install -e ".[all]"` and `ANTHROPIC_API_KEY`):

```bash
stateval run --config configs/experiment.example.yaml --dry-run
stateval run --config configs/experiment.example.yaml --budget-usd 50
```

---

## Simulated Benchmark Demo (`exp_sim`: 4 Mock Profiles × 37 Test Tasks × 5 Runs = 740 Runs)

> **Transparency Note:** The committed `results/raw/exp_sim` dataset exercises the end-to-end StatEval pipeline (async interleaved scheduler, deterministic SQL/set/refusal verifiers, append-only JSONL store, pricing, and statistics engine) using **calibrated `MockAgent` profiles**, **not live LLM model calls**. Treat these numbers strictly as a deterministic harness demonstration, not real model performance. To run live LLM evaluations, supply `GEMINI_API_KEY` or `ANTHROPIC_API_KEY` via `configs/experiment_gemini.yaml` or `configs/experiment.example.yaml`.

| Tier | Agent | Model | Pass Rate (95% CI) | pass@5 | pass^5 | Cost / Run | Cost / Success | Pareto |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tier 1** | `sim-a1-selfcorrect` | `sim-sonnet-4` | **80.5%** [72.4, 88.1] | 100.0% | 51.4% | $0.0205 | $0.0254 | ★ |
| **Tier 1** | `sim-a2-no-selfcorrect` | `sim-sonnet-4` | **78.9%** [70.3, 86.5] | 97.3% | 43.2% | $0.0148 | $0.0188 | ★ |
| **Tier 1** | `sim-a3-small-model` | `sim-haiku-3-5` | **69.7%** [60.0, 78.9] | 97.3% | 35.1% | $0.0050 | $0.0072 | ★ |
| **Tier 2** | `sim-a0-baseline` | `sim-sonnet-4` | **35.7%** [25.9, 45.9] | 78.4% | 5.4% | $0.0055 | $0.0154 | — |

See the full auto-generated report in [`docs/results/exp_sim.md`](docs/results/exp_sim.md) (and [`docs/results/exp_sim.html`](docs/results/exp_sim.html)).

### Key Findings

1. **Unadjusted $p$-values mislead; Holm correction exposes statistical ties:** `sim-a1-selfcorrect` (80.5%) leads `sim-a3-small-model` (69.7%) by +10.8 pp with raw sign-flip $p = 0.0218$, but after Holm-Bonferroni correction across 6 pairwise comparisons $p_{\text{Holm}} = 0.0654$—placing all three tool-using agents in **Tier 1**, while `sim-a3-small-model` is **4.1× cheaper per run** on the Pareto frontier. Classical power analysis indicates **74 tasks** are needed for 80% power on a 10 pp gap.
2. **Capability (`pass@5`) overstates production reliability (`pass^5`):** `sim-a1-selfcorrect` solves **100.0%** of tasks at least once in 5 tries (`pass@5`), yet succeeds all 5 times (`pass^5`) on only **51.4%** of tasks—a **48.6 pp reliability gap**, with **78.5%** of variance attributable to run-to-run noise (`1 - ICC`).
3. **Naive pooled bootstrap severely under-covers:** In Monte Carlo validation (`scripts/generate_simulation_figure.py`), cluster bootstrap maintained **93.5%–93.8%** coverage for 95% CIs across ICC regimes, while naive pooled bootstrap fell to **76.8%** under high task heterogeneity.
4. **Automated verifier audits:** All **52/52** `data_analysis` tasks passed automated 3-stage checks (`stateval validate-suite`: oracle 100% pass, no-op 100% fail, mutant rejection, and SQL-vs-pandas cross-check), and [`scripts/review_sample.py`](scripts/review_sample.py) generated the 74-row 10% sample sheet ([`audit_sheet.csv`](results/processed/exp_sim/audit_sheet.csv)) ready for human review of live LLM runs.

---

## Statistical & Engineering Architecture

- **Two-Stage Separation:** `stateval run` writes append-only JSONL `RunRecord`s with resume support (`(task_id, agent_id, attempt)`), interleaved ordering, exponential backoff + jitter on transient errors, and a hard USD `BudgetGuard`. `stateval analyze` and `stateval report` run deterministically offline.
- **Leakage Prevention:** Agents receive `TaskPublic`—which strips `reference_sql`, `expected`, `acceptable_answers`, and `hidden_test_path`—and query SQLite via a read-only connection (`?mode=ro` + `PRAGMA query_only = ON`).
- **Statistics Engine (`src/stateval/stats/`):**
  - `wilson_interval` (cross-checked against `statsmodels` to `< 1e-10`)
  - `cluster_bootstrap_ci` & `paired_bootstrap_diff_ci` (vectorized NumPy, Wilson fallback on degenerate 0%/100% cases)
  - `paired_signflip_test` & exact `mcnemar_test`
  - `holm_adjust` & `bh_adjust` (cross-checked against `statsmodels`)
  - `pass_at_k` & `pass_hat_k` (verified against brute-force subset enumeration)
  - `tiers`, `budget_curve`, `classical_sample_size`, and `icc_oneway`
- **Phase 2 Ready:** Includes `DockerSandboxRunner` (`src/stateval/runners/sandbox.py`), `PytestHiddenVerifier`, and sample `suites/code_fix/` Harbor-style tasks.

---

## Repository Structure

```text
stateval/
├── .github/workflows/           # CI (lint, fast tests, suite audit, smoke report) + nightly simulations
├── configs/                     # Experiment, pricing, and per-agent YAML configs
├── docs/
│   ├── analysis_plan.md         # Pre-registered statistical analysis plan
│   ├── methodology.md           # Plain-language statistical derivations & simulation figure
│   ├── limitations.md           # Threats to validity & honest scope
│   ├── task_authoring.md        # Leakage rules & 3-stage audit checklist
│   ├── writeup.md               # Public write-up / blog post
│   └── results/                 # Auto-generated exp_sim Markdown/HTML reports + PNG/SVG plots
├── prompts/                     # Versioned system prompts (hashed in every RunRecord)
├── results/
│   ├── raw/exp_sim/             # Committed append-only JSONL run records (740 runs)
│   └── processed/exp_sim/       # Aggregated CSVs, analysis.json, and 74-row audit_sheet.csv
├── scripts/
│   ├── build_sales_db.py        # Deterministic seeded SQLite sales database builder
│   ├── generate_data_analysis_tasks.py  # Dual-verified (SQL + pandas) 52-task generator
│   ├── generate_simulation_figure.py    # Monte Carlo cluster vs. naive coverage plot
│   └── review_sample.py         # Stratified 10% human-audit sampler & error-rate summarizer
├── src/stateval/                # Core Python package & Typer CLI
├── suites/
│   ├── data_analysis/           # 52 verified tasks (15 dev / 37 test) + sales_v1.sqlite
│   └── code_fix/                # Phase 2 Harbor-style Docker sandbox scaffold
└── tests/                       # Unit, known-answer, Hypothesis property, simulation, & integration tests
```

---

## Documentation

- [`docs/methodology.md`](docs/methodology.md) — Statistical formulas, cluster bootstrap vs. naive pooling, paired tests, Holm correction, and ICC
- [`docs/analysis_plan.md`](docs/analysis_plan.md) — Pre-registered analysis plan & exclusion policy
- [`docs/limitations.md`](docs/limitations.md) — Scope boundaries and threats to validity
- [`docs/task_authoring.md`](docs/task_authoring.md) — How to author and audit new tasks
- [`docs/writeup.md`](docs/writeup.md) — Short public write-up summarizing findings

---

## License

MIT License — see [`LICENSE`](LICENSE). Built by **Harsh Pandey**.
