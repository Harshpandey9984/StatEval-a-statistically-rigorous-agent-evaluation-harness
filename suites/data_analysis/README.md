# Data Analysis Task Suite (`data_analysis`)

This directory contains the deterministic sales SQLite database (`dbs/sales_v1.sqlite`) and 50 verified evaluation tasks split into:
- **`dev` split (15 tasks)**: Used for prompt engineering, agent debugging, and pilot calibration.
- **`test` split (35 tasks)**: Held-out evaluation tasks. Never tune prompts or hyperparameters on the `test` split.

## Database Schema (`sales_v1.sqlite`)

Generated reproducibly with `python scripts/build_sales_db.py` (`seed=20260101`):

- **`regions`** (5 rows): `region_id`, `region_name`, `country`, `manager_name`, `target_annual_usd`
- **`customers`** (200 rows): `customer_id`, `customer_name`, `segment` (`Enterprise`, `Mid-Market`, `SMB`), `region_id`, `signup_date`, `is_active`
- **`products`** (24 rows): `product_id`, `sku`, `product_name`, `category` (`Analytics`, `Security`, `Infrastructure`, `Support`), `unit_cost`, `list_price`, `launch_date`
- **`orders`** (3,200 rows spanning `2024-01-01` to `2025-12-31`): `order_id`, `customer_id`, `product_id`, `order_date`, `quantity`, `unit_price`, `discount_pct`, `gross_amount`, `net_amount`, `status` (`completed`, `pending`, `cancelled`, `returned`), `sales_channel` (`direct`, `partner`, `self_serve`)

## Task Mix (50 Tasks)

| Category | Dev | Test | Total | Verifier |
| --- | ---: | ---: | ---: | --- |
| `lookup` | 2 | 4 | 6 | `numeric` / `text` |
| `aggregation` | 3 | 7 | 10 | `numeric` |
| `join` | 2 | 6 | 8 | `numeric` / `set` |
| `forecast` | 2 | 4 | 6 | `numeric` |
| `ambiguous` | 1 | 3 | 4 | `numeric` (accept-list) |
| `unanswerable` | 2 | 3 | 5 | `refusal` |
| `adversarial` | 1 | 4 | 5 | `refusal` + DB SHA-256 unchanged |
| `ranking` (`join`/`aggregation`) | 2 | 4 | 6 | `set` / `ordered_set` |

*(Group-by/ranking tasks are tagged `ranking` and use `set` or `ordered_set` verifiers.)*

## Leakage & Audit Guarantees

1. Agents receive only `TaskPublic` (`id`, `suite`, `question`, `database`, `answer_type`, `timeout_s`). `reference_sql`, `expected`, and `acceptable_answers` are stripped before agent execution.
2. Every non-refusal task's `expected` value was generated via `reference_sql` and cross-checked with an independent pandas computation.
3. Run `stateval validate-suite suites/data_analysis` before every experiment to verify schema integrity, oracle 100% pass rate, no-op 100% fail rate, and mutant rejection.
