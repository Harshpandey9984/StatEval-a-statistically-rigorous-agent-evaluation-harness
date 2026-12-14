"""FastAPI interactive web frontend for StatEval."""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from scripts.review_sample import generate_review_sheet

from stateval.agents import RunContext, build_agent, inspect_sqlite_schema
from stateval.config import load_agent_config, load_pricing
from stateval.cost import compute_cost_usd
from stateval.reports import analyze_experiment, compute_audit_summary, render_report
from stateval.schemas import AgentConfig
from stateval.store import load_run_records, records_to_dataframe
from stateval.tasks import load_suite, validate_suite
from stateval.verifiers import file_sha256, get_verifier

STATIC_DIR = Path(__file__).parent / "static"


class PlaygroundRunRequest(BaseModel):
    suite: str = "data_analysis"
    task_id: str
    agent_config: str = "configs/agents/sim_a1_selfcorrect.yaml"
    api_key: str | None = None
    attempt: int = Field(default=1, ge=1, le=20)
    seed: int = 20260101


class AuditUpdateRequest(BaseModel):
    run_id: str
    human_agrees: bool
    error_type: str = "none"
    reviewer_notes: str = ""


class ReanalyzeRequest(BaseModel):
    n_boot: int = Field(default=2000, ge=200, le=20000)
    n_perm: int = Field(default=2000, ge=200, le=20000)
    resample_runs: bool = False


@contextmanager
def _temp_env_key(api_key: str | None, model: str):
    if not api_key:
        yield
        return
    var_name = "ANTHROPIC_API_KEY" if "claude" in model.lower() else "GEMINI_API_KEY"
    prev = os.environ.get(var_name)
    os.environ[var_name] = api_key
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop(var_name, None)
        else:
            os.environ[var_name] = prev


def _discover_experiments(root: Path) -> list[dict[str, Any]]:
    exps: list[dict[str, Any]] = []
    candidates: list[tuple[str, Path, Path]] = []

    proc_root = root / "results" / "processed"
    if proc_root.exists():
        for d in sorted(proc_root.iterdir()):
            if d.is_dir() and (d / "analysis.json").exists():
                candidates.append((d.name, d, root / "results" / "raw" / d.name))

    smoke_proc = root / "results" / "smoke" / "processed"
    if smoke_proc.exists() and (smoke_proc / "analysis.json").exists():
        candidates.append(("smoke", smoke_proc, root / "results" / "smoke" / "raw"))

    for exp_id, pdir, rdir in candidates:
        meta = json.loads((pdir / "analysis.json").read_text(encoding="utf-8"))
        exps.append(
            {
                "id": exp_id,
                "experiment_id": meta.get("experiment_id", exp_id),
                "n_tasks": meta.get("n_tasks"),
                "runs_per_task": meta.get("runs_per_task"),
                "total_records": meta.get("total_records"),
                "total_infra_errors": meta.get("total_infra_errors", 0),
                "models": meta.get("models", []),
                "has_raw": rdir.exists(),
                "processed_dir": str(pdir),
                "raw_dir": str(rdir),
            }
        )
    return exps


def _resolve_exp_dirs(root: Path, exp_id: str) -> tuple[Path, Path]:
    if exp_id == "smoke":
        return root / "results" / "smoke" / "processed", root / "results" / "smoke" / "raw"
    return root / "results" / "processed" / exp_id, root / "results" / "raw" / exp_id


def create_app(repo_root: Path | None = None) -> FastAPI:
    """Create the StatEval FastAPI application."""
    root = (repo_root or Path.cwd()).resolve()
    app = FastAPI(title="StatEval Interactive UI", version="0.1.0")

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": "0.1.0"}

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        if not html_path.exists():
            raise HTTPException(status_code=404, detail="UI index.html not found")
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/meta")
    def get_meta() -> dict[str, Any]:
        agents_dir = root / "configs" / "agents"
        agent_configs = (
            [f"configs/agents/{p.name}" for p in sorted(agents_dir.glob("*.yaml"))]
            if agents_dir.exists()
            else []
        )
        suites_dir = root / "suites"
        suites = (
            sorted(
                [d.name for d in suites_dir.iterdir() if d.is_dir() and (d / "tasks").exists()],
                key=lambda name: (0 if name == "data_analysis" else 1, name),
            )
            if suites_dir.exists()
            else []
        )
        return {
            "repo_root": str(root),
            "agent_configs": agent_configs,
            "suites": suites,
            "env_keys": {
                "GEMINI_API_KEY": bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")),
                "ANTHROPIC_API_KEY": bool(os.getenv("ANTHROPIC_API_KEY")),
            },
        }

    @app.get("/api/experiments")
    def list_experiments() -> list[dict[str, Any]]:
        return _discover_experiments(root)

    @app.get("/api/experiments/{exp_id}")
    def get_experiment(exp_id: str) -> dict[str, Any]:
        pdir, _ = _resolve_exp_dirs(root, exp_id)
        analysis_file = pdir / "analysis.json"
        if not analysis_file.exists():
            raise HTTPException(status_code=404, detail=f"Experiment {exp_id!r} not found")
        data: dict[str, Any] = json.loads(analysis_file.read_text(encoding="utf-8"))

        import pandas as pd

        for key, fname in (
            ("passk", "passk.csv"),
            ("budget_curve", "budget_curve.csv"),
            ("category_breakdown", "category_breakdown.csv"),
        ):
            fpath = pdir / fname
            if fpath.exists() and fpath.stat().st_size > 0:
                try:
                    data[key] = pd.read_csv(fpath).fillna("").to_dict(orient="records")
                except pd.errors.EmptyDataError:
                    data[key] = []
            else:
                data[key] = []

        # Figure URLs if generated
        real_exp_id = str(data.get("experiment_id", exp_id))
        fig_dir = (
            root / "results" / "smoke" / "figures" / real_exp_id
            if exp_id == "smoke"
            else root / "docs" / "results" / "figures" / real_exp_id
        )
        figures: dict[str, str] = {}
        if fig_dir.exists():
            for png in sorted(fig_dir.glob("*.png")):
                rel = png.relative_to(root).as_posix()
                figures[png.stem] = f"/files/{rel}"
        data["figures"] = figures
        return data

    @app.get("/files/{rel_path:path}")
    def serve_repo_file(rel_path: str) -> FileResponse:
        target = (root / rel_path).resolve()
        allowed_roots = (
            (root / "docs" / "results" / "figures").resolve(),
            (root / "docs" / "figures").resolve(),
            (root / "results" / "smoke" / "figures").resolve(),
        )
        if not any(str(target).startswith(str(ar)) for ar in allowed_roots):
            raise HTTPException(status_code=403, detail="Access denied outside figures directory")
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail="Figure not found")
        return FileResponse(target)

    @app.get("/api/experiments/{exp_id}/runs")
    def get_experiment_runs(
        exp_id: str,
        agent_id: str = Query(default=""),
        category: str = Query(default=""),
        status: str = Query(default=""),
        limit: int = Query(default=100, ge=1, le=500),
    ) -> dict[str, Any]:
        _, rdir = _resolve_exp_dirs(root, exp_id)
        if not rdir.exists():
            raise HTTPException(status_code=404, detail=f"Raw directory not found for {exp_id!r}")
        df = records_to_dataframe(load_run_records(rdir))
        if agent_id:
            df = df[df["agent_id"] == agent_id]
        if category:
            df = df[df["category"] == category]
        if status == "passed":
            df = df[(df["passed"] == True) & (~df["infra_error"])]  # noqa: E712
        elif status == "failed":
            df = df[(df["passed"] == False) & (~df["infra_error"])]  # noqa: E712
        elif status == "infra_error":
            df = df[df["infra_error"] == True]  # noqa: E712

        total_matching = len(df)
        rows = df.head(limit).fillna("").to_dict(orient="records")
        return {"total_matching": total_matching, "rows": rows}

    @app.get("/api/suites/{suite_name}/tasks")
    def list_suite_tasks(suite_name: str) -> list[dict[str, Any]]:
        sdir = root / "suites" / suite_name
        if not sdir.exists():
            raise HTTPException(status_code=404, detail=f"Suite {suite_name!r} not found")
        tasks = load_suite(sdir, split=None)
        return [
            {
                "id": t.id,
                "split": t.split.value,
                "category": t.category.value,
                "difficulty": t.difficulty.value,
                "question": t.question,
                "answer_type": t.answer_type.value,
                "expected": t.expected,
                "acceptable_answers": t.acceptable_answers,
                "tolerance": t.tolerance,
                "tags": t.tags,
                "schema_preview": inspect_sqlite_schema(t.database)[:800] if t.database else "",
            }
            for t in tasks
        ]

    @app.post("/api/suites/{suite_name}/validate")
    def run_suite_validation(suite_name: str) -> dict[str, Any]:
        sdir = root / "suites" / suite_name
        if not sdir.exists():
            raise HTTPException(status_code=404, detail=f"Suite {suite_name!r} not found")
        rep = validate_suite(sdir)
        return {
            "suite_dir": suite_name,
            "total_tasks": rep.total_tasks,
            "passed_tasks": rep.passed_tasks,
            "failed_tasks": rep.failed_tasks,
            "ok": rep.ok,
            "results": [
                {
                    "task_id": r.task_id,
                    "oracle_passed": r.oracle_passed,
                    "noop_failed": r.noop_failed,
                    "mutants_failed": r.mutants_failed,
                    "sql_matches_expected": r.sql_matches_expected,
                    "ok": r.ok,
                    "errors": r.errors,
                }
                for r in rep.results
            ],
        }

    @app.post("/api/playground/run")
    async def playground_run(req: PlaygroundRunRequest) -> dict[str, Any]:
        sdir = root / "suites" / req.suite
        if not sdir.exists():
            raise HTTPException(status_code=404, detail=f"Suite {req.suite!r} not found")
        tasks = load_suite(sdir, split=None)
        matched = [t for t in tasks if t.id == req.task_id]
        if not matched:
            raise HTTPException(status_code=404, detail=f"Task {req.task_id!r} not found")
        task = matched[0]

        cfg_path = (root / req.agent_config).resolve()
        if not cfg_path.exists():
            raise HTTPException(
                status_code=404, detail=f"Agent config not found: {req.agent_config}"
            )
        ac: AgentConfig = load_agent_config(cfg_path, base_dir=root / "configs" / "agents")

        oracle_map = None
        if ac.type.lower() == "mock":
            exp_val = (
                task.expected
                if task.expected is not None
                else (task.acceptable_answers[0] if task.acceptable_answers else None)
            )
            oracle_map = {
                task.id: {
                    "category": task.category.value,
                    "difficulty": task.difficulty.value,
                    "expected": exp_val,
                }
            }

        agent = build_agent(ac, oracle_answers=oracle_map)
        if task.answer_type.value == "pytest" and ac.type.lower() != "mock":
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Task {task.id!r} is a Phase 2 code_fix (pytest) task without a SQLite database. "
                    "Switch Task Suite to 'data_analysis' to test SQL/Gemini agents, or use a MockAgent for code_fix."
                ),
            )
        pricing = load_pricing(root / "configs" / "pricing.yaml")
        db_before = file_sha256(task.database)
        ctx = RunContext(experiment_id="playground", attempt=req.attempt, seed=req.seed)

        try:
            with _temp_env_key(req.api_key, agent.model):
                res = await agent.run(task.to_public(), ctx)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Agent execution failed: {exc}") from exc

        db_after = file_sha256(task.database)
        verdict = get_verifier(task).verify(
            task, res, db_hash_before=db_before, db_hash_after=db_after
        )
        cost = compute_cost_usd(agent.model, res.input_tokens, res.output_tokens, pricing)

        return {
            "task_id": task.id,
            "agent_id": agent.id,
            "model": agent.model,
            "passed": verdict.passed,
            "verdict_reason": verdict.reason,
            "parsed_value": verdict.parsed_value,
            "expected": task.expected,
            "acceptable_answers": task.acceptable_answers,
            "final_answer": res.final_answer,
            "steps": res.steps,
            "input_tokens": res.input_tokens,
            "output_tokens": res.output_tokens,
            "cost_usd": cost,
            "latency_s": res.latency_s,
            "db_integrity_ok": (db_before == db_after),
            "trace": res.trace,
        }

    @app.get("/api/experiments/{exp_id}/audit")
    def get_audit_sheet(exp_id: str) -> dict[str, Any]:
        pdir, rdir = _resolve_exp_dirs(root, exp_id)
        audit_csv = pdir / "audit_sheet.csv"
        if not audit_csv.exists():
            if not rdir.exists():
                raise HTTPException(status_code=404, detail="Raw records not found for audit")
            generate_review_sheet(rdir, audit_csv, sample_frac=0.10, seed=20260101)

        import pandas as pd

        df = pd.read_csv(audit_csv)
        summary = compute_audit_summary(audit_csv)
        return {
            "audit_csv": str(audit_csv),
            "summary": summary,
            "rows": df.fillna("").to_dict(orient="records"),
        }

    @app.post("/api/experiments/{exp_id}/audit")
    def update_audit_row(exp_id: str, req: AuditUpdateRequest) -> dict[str, Any]:
        pdir, _ = _resolve_exp_dirs(root, exp_id)
        audit_csv = pdir / "audit_sheet.csv"
        if not audit_csv.exists():
            raise HTTPException(status_code=404, detail="Audit sheet not found")

        import pandas as pd

        df = pd.read_csv(audit_csv)
        mask = df["run_id"].astype(str) == req.run_id
        if not mask.any():
            raise HTTPException(status_code=404, detail=f"run_id {req.run_id!r} not in audit sheet")
        df.loc[mask, "human_agrees"] = req.human_agrees
        df.loc[mask, "error_type"] = req.error_type
        df.loc[mask, "reviewer_notes"] = req.reviewer_notes
        df.to_csv(audit_csv, index=False)

        return {"summary": compute_audit_summary(audit_csv)}

    @app.post("/api/experiments/{exp_id}/reanalyze")
    def reanalyze_experiment(exp_id: str, req: ReanalyzeRequest) -> dict[str, Any]:
        pdir, rdir = _resolve_exp_dirs(root, exp_id)
        if not rdir.exists():
            raise HTTPException(status_code=404, detail=f"Raw directory not found for {exp_id!r}")
        audit_csv = pdir / "audit_sheet.csv"
        payload = analyze_experiment(
            rdir,
            pdir,
            n_boot=req.n_boot,
            n_perm=req.n_perm,
            resample_runs=req.resample_runs,
            audit_csv=audit_csv if audit_csv.exists() else None,
        )
        out_md = (
            root / "results" / "smoke" / "report.md"
            if exp_id == "smoke"
            else root / "docs" / "results" / f"{exp_id}.md"
        )
        render_report(pdir, out_md)
        return payload

    return app
