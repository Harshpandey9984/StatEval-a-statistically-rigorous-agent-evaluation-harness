"""StatEval Typer CLI."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.table import Table

from stateval.agents import build_agent
from stateval.config import load_agent_config, load_experiment_config, load_pricing
from stateval.reports import analyze_experiment, compute_audit_summary, render_report
from stateval.runners import ExperimentExecutor, estimate_run_cost_usd
from stateval.tasks import load_suite, validate_suite

app = typer.Typer(
    name="stateval",
    help="StatEval: A statistically rigorous evaluation harness for LLM agents.",
    no_args_is_help=True,
)
console = Console()


def _oracle_lookup_for_mocks(tasks: list[Any]) -> dict[str, dict[str, Any]]:
    """Build task metadata + expected answer map ONLY for MockAgent simulation runs."""
    lookup: dict[str, dict[str, Any]] = {}
    for t in tasks:
        exp = (
            t.expected
            if t.expected is not None
            else (t.acceptable_answers[0] if t.acceptable_answers else None)
        )
        lookup[t.id] = {
            "category": t.category.value,
            "difficulty": t.difficulty.value,
            "expected": exp,
        }
    return lookup


@app.command("validate-suite")
def validate_suite_cmd(
    suite_dir: Annotated[
        Path, typer.Argument(help="Path to task suite directory (e.g. suites/data_analysis)")
    ],
) -> None:
    """Validate task schemas, reference SQL cross-checks, and oracle/no-op/mutant verifier audits."""
    report = validate_suite(suite_dir)
    table = Table(title=f"Suite Audit: {suite_dir}")
    table.add_column("Task ID", style="cyan")
    table.add_column("Oracle")
    table.add_column("No-Op Fail")
    table.add_column("Mutants Fail")
    table.add_column("SQL Match")
    table.add_column("Status")

    for r in report.results:
        sql_str = (
            "N/A"
            if r.sql_matches_expected is None
            else ("PASS" if r.sql_matches_expected else "FAIL")
        )
        status = "[green]OK[/green]" if r.ok else f"[red]FAIL ({'; '.join(r.errors)})[/red]"
        table.add_row(
            r.task_id,
            "PASS" if r.oracle_passed else "FAIL",
            "PASS" if r.noop_failed else "FAIL",
            "PASS" if r.mutants_failed else "FAIL",
            sql_str,
            status,
        )

    console.print(table)
    console.print(
        f"Audit summary: {report.passed_tasks}/{report.total_tasks} tasks passed all checks."
    )
    if not report.ok:
        raise typer.Exit(code=1)


@app.command("run")
def run_cmd(
    config: Annotated[Path, typer.Option("--config", "-c", help="Path to experiment YAML config.")],
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Print schedule & estimated cost without running.")
    ] = False,
    budget_usd: Annotated[
        float | None, typer.Option("--budget-usd", help="Override budget cap in USD.")
    ] = None,
    retry_infra: Annotated[
        bool,
        typer.Option(
            "--retry-infra", help="Retry runs whose previous attempt ended in infra_error=True."
        ),
    ] = False,
) -> None:
    """Execute an experiment (resume-safe, interleaved, budget-guarded)."""
    exp_cfg = load_experiment_config(config)
    if budget_usd is not None:
        exp_cfg.budget_usd = budget_usd

    pricing = load_pricing(exp_cfg.pricing_file)
    tasks = load_suite(exp_cfg.suite, split=exp_cfg.split)
    agent_cfgs = [load_agent_config(ap, base_dir=config.parent) for ap in exp_cfg.agents]

    has_mock = any(ac.type.lower() == "mock" for ac in agent_cfgs)
    oracle_map = _oracle_lookup_for_mocks(tasks) if has_mock else None
    agents = [build_agent(ac, oracle_answers=oracle_map) for ac in agent_cfgs]

    executor = ExperimentExecutor(exp_cfg, agents, tasks, pricing)
    work, skipped = executor.build_schedule(retry_infra=retry_infra)

    if dry_run:
        est_total = 0.0
        for ac in agent_cfgs:
            p_entry = pricing.get(ac.model, {"input_per_1m_usd": 0.0, "output_per_1m_usd": 0.0})
            n_agent_runs = sum(1 for _, ag, _ in work if ag.id == ac.id)
            est = estimate_run_cost_usd(
                n_agent_runs,
                avg_input_tokens=ac.simulated_input_tokens or 2500,
                avg_output_tokens=ac.simulated_output_tokens or 350,
                input_per_1m_usd=p_entry.get("input_per_1m_usd", 0.0),
                output_per_1m_usd=p_entry.get("output_per_1m_usd", 0.0),
            )
            est_total += est
            console.print(
                f"[cyan]{ac.id}[/cyan] ({ac.model}): {n_agent_runs} pending runs, est. ${est:.4f}"
            )
        console.print(
            f"Dry run complete: {len(work)} pending runs ({skipped} already completed), "
            f"estimated total (with 30% margin): ${est_total:.4f}, budget cap: ${exp_cfg.budget_usd:.2f}"
        )
        return

    summary = asyncio.run(executor.run_all(retry_infra=retry_infra))
    console.print(
        f"[green]Experiment {summary.experiment_id} finished[/green]: "
        f"executed={summary.executed_runs}, skipped_resumed={summary.skipped_resumed}, "
        f"infra_errors={summary.infra_errors}, cost=${summary.total_cost_usd:.4f}, "
        f"stopped_by_budget={summary.stopped_by_budget}\n"
        f"Records: {summary.records_path}"
    )


@app.command("analyze")
def analyze_cmd(
    results: Annotated[
        Path, typer.Option("--results", "-r", help="Raw results directory or records.jsonl.")
    ],
    out: Annotated[
        Path,
        typer.Option(
            "--out", "-o", help="Output directory for processed tables and analysis.json."
        ),
    ],
    audit: Annotated[
        Path | None,
        typer.Option("--audit", help="Optional reviewed audit CSV for verifier error rate."),
    ] = None,
    seed: Annotated[
        int, typer.Option("--seed", help="Random seed for bootstrap/permutation tests.")
    ] = 20260101,
    n_boot: Annotated[int, typer.Option("--n-boot", help="Cluster bootstrap replicates.")] = 10_000,
    n_perm: Annotated[
        int, typer.Option("--n-perm", help="Sign-flip permutation replicates.")
    ] = 10_000,
    resample_runs: Annotated[
        bool,
        typer.Option(
            "--resample-runs", help="Also resample runs within each task during cluster bootstrap."
        ),
    ] = False,
) -> None:
    """Run deterministic statistical analysis from committed raw JSONL run records."""
    payload = analyze_experiment(
        results,
        out,
        n_boot=n_boot,
        n_perm=n_perm,
        seed=seed,
        resample_runs=resample_runs,
        audit_csv=audit,
    )
    table = Table(title=f"StatEval Summary: {payload['experiment_id']}")
    table.add_column("Tier")
    table.add_column("Agent")
    table.add_column("Pass Rate (95% CI)")
    table.add_column(f"pass@{payload['max_k']}")
    table.add_column(f"pass^{payload['max_k']}")
    table.add_column("Cost/Run")

    def _fmt_pct(val: float | None) -> str:
        import math

        if val is None or (isinstance(val, float) and math.isnan(val)):
            return "N/A"
        return f"{val * 100:.1f}%"

    max_k = payload["max_k"]
    for row in payload["summary"]:
        table.add_row(
            str(row["tier"]),
            row["agent_id"],
            f"{row['mean_pass_rate'] * 100:.1f}% [{row['ci_low'] * 100:.1f}, {row['ci_high'] * 100:.1f}]",
            _fmt_pct(row[f"pass_at_{max_k}"]),
            _fmt_pct(row[f"pass_hat_{max_k}"]),
            f"${row['mean_cost_usd']:.4f}",
        )
    console.print(table)
    console.print(f"Processed artifacts saved to: {out}")


@app.command("report")
def report_cmd(
    processed: Annotated[
        Path, typer.Option("--processed", "-p", help="Processed analysis directory.")
    ],
    out: Annotated[
        Path,
        typer.Option(
            "--out", "-o", help="Output Markdown report path (.html generated alongside)."
        ),
    ],
    figures_dir: Annotated[
        Path | None, typer.Option("--figures-dir", help="Optional custom directory for figures.")
    ] = None,
) -> None:
    """Generate Markdown + HTML report and publication-grade figures."""
    md_path, html_path = render_report(processed, out, figures_dir=figures_dir)
    console.print(f"[green]Generated report:[/green] {md_path} and {html_path}")


@app.command("audit")
def audit_cmd(
    results: Annotated[
        Path, typer.Option("--results", "-r", help="Raw results directory or records.jsonl.")
    ],
    sample: Annotated[
        float, typer.Option("--sample", help="Fraction of verdicts to sample for human audit.")
    ] = 0.1,
    out: Annotated[Path, typer.Option("--out", "-o", help="Output review CSV.")] = Path(
        "results/processed/audit_sample.csv"
    ),
    seed: Annotated[int, typer.Option("--seed", help="Sampling seed.")] = 20260101,
    summarize: Annotated[
        Path | None, typer.Option("--summarize", help="Summarize an already-reviewed audit CSV.")
    ] = None,
) -> None:
    """Create a 10% human-review verdict sheet or summarize completed review error rates."""
    if summarize is not None:
        info = compute_audit_summary(summarize)
        console.print(info)
        return

    from scripts.review_sample import generate_review_sheet

    written = generate_review_sheet(results, out, sample_frac=sample, seed=seed)
    console.print(f"[green]Created human-review sheet[/green]: {written}")


@app.command("ui")
def ui_cmd(
    host: Annotated[str, typer.Option("--host", help="Bind host.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="HTTP port.")] = 8501,
    open_browser: Annotated[
        bool, typer.Option("--open-browser/--no-open-browser", help="Open UI in default browser.")
    ] = True,
) -> None:
    """Launch the interactive StatEval FastAPI web workbench."""
    import threading
    import webbrowser

    import uvicorn

    from stateval.ui import create_app

    url = f"http://{host}:{port}"
    console.print(f"[green]Starting StatEval Workbench[/green] at {url}")
    if open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    uvicorn.run(create_app(Path.cwd()), host=host, port=port, log_level="info")


if __name__ == "__main__":
    app()
