# Task Authoring Guide

Every task in StatEval is a YAML file under `suites/<suite_name>/tasks/<task_id>.yaml` validated by `stateval.schemas.Task`.

## 1. Leakage & Split Discipline

- **`dev` vs. `test` split:** Place ~25–30% of tasks in `split: dev` for prompt engineering, tool debugging, and difficulty calibration. Never inspect or tune prompts on `split: test` tasks before locking `docs/analysis_plan.md`.
- **No ground-truth leakage:** Agents receive `TaskPublic`, which strictly strips `reference_sql`, `expected`, `acceptable_answers`, `tolerance`, and `hidden_test_path`.
- **No relative dates:** Never write *"last month"* or *"today"*. Always anchor explicit calendar bounds (e.g., *"Q3 2025 (2025-07-01 through 2025-09-30)"*).

## 2. Schema Reference

```yaml
id: sales-agg-02
suite: data_analysis
split: test                    # dev | test
category: aggregation          # lookup | aggregation | join | forecast | ambiguous | unanswerable | adversarial | code_fix
difficulty: medium             # easy | medium | hard
question: What was the total net_amount (rounded to 2 decimals) of completed orders in Q3 2025?
database: dbs/sales_v1.sqlite
reference_sql: SELECT ROUND(SUM(net_amount), 2) FROM orders WHERE status = 'completed' AND order_date BETWEEN '2025-07-01' AND '2025-09-30'
answer_type: numeric           # numeric | set | ordered_set | text | refusal | pytest
expected: 123456.78
acceptable_answers: null       # optional list for ambiguous tasks
tolerance: 0.05
ordered: false
timeout_s: 120
tags: [aggregation, date-filter]
distractor_notes: "gross_amount vs net_amount; forgetting status='completed'"
```

## 3. Quality Checklist

1. **Dual-method ground truth:** Compute `expected` via `reference_sql` AND confirm it independently (e.g., via pandas). Keep a task only when both agree.
2. **Justified tolerance:** Use `0.0` for exact integer counts, `0.01–0.05` for currency sums/averages, and `1.0` for multi-step OLS regressions.
3. **Distractor paths:** Include realistic traps (e.g., `gross_amount` vs `net_amount`, `unit_cost` vs `list_price`, `cancelled`/`returned` statuses) so `baseline` and weaker agents separate cleanly without ceiling or floor saturation.
4. **Automated 3-stage audit:** Run `stateval validate-suite suites/<suite_name>` after adding any task. Every task must pass:
   - **Oracle check:** reference answer passes 100%.
   - **No-op check:** empty, unparseable, and error outputs fail 100%.
   - **Mutant check:** perturbed numbers (+5%, ×10, negated), wrong set elements, reversed ordered sets, empty refusal explanations, and mutated DB hashes all fail 100%.
