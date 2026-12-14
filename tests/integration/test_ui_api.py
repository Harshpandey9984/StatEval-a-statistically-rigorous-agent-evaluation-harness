"""Integration tests for the StatEval interactive FastAPI web UI."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from stateval.ui import create_app


def test_ui_routes_and_playground(repo_root: Path) -> None:
    app = create_app(repo_root)
    client = TestClient(app)

    # 1. Health, Index HTML & meta
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "StatEval Workbench" in r_home.text

    r_meta = client.get("/api/meta")
    assert r_meta.status_code == 200
    meta = r_meta.json()
    assert "data_analysis" in meta["suites"]
    assert any("sim_a1_selfcorrect.yaml" in a for a in meta["agent_configs"])

    # 2. Experiments list + exp_sim detail
    r_exps = client.get("/api/experiments")
    assert r_exps.status_code == 200
    exp_ids = [e["id"] for e in r_exps.json()]
    assert "exp_sim" in exp_ids

    r_exp = client.get("/api/experiments/exp_sim")
    assert r_exp.status_code == 200
    exp_data = r_exp.json()
    assert exp_data["n_tasks"] == 37
    assert len(exp_data["summary"]) == 4
    assert "tier_dot_whisker" in exp_data["figures"]

    # 3. Raw RunRecord filtering
    r_runs = client.get("/api/experiments/exp_sim/runs?agent_id=sim-a1-selfcorrect&limit=10")
    assert r_runs.status_code == 200
    assert len(r_runs.json()["rows"]) == 10

    # 4. Suite tasks & validation
    r_tasks = client.get("/api/suites/data_analysis/tasks")
    assert r_tasks.status_code == 200
    assert len(r_tasks.json()) == 52

    r_val = client.post("/api/suites/code_fix/validate")
    assert r_val.status_code == 200
    assert r_val.json()["ok"] is True

    # 5. Live Playground run with MockAgent
    r_pg = client.post(
        "/api/playground/run",
        json={
            "suite": "data_analysis",
            "task_id": "sales-join-01",
            "agent_config": "configs/agents/sim_a1_selfcorrect.yaml",
            "attempt": 1,
        },
    )
    assert r_pg.status_code == 200
    pg = r_pg.json()
    assert pg["task_id"] == "sales-join-01"
    assert pg["db_integrity_ok"] is True
    assert isinstance(pg["passed"], bool)

    # 6. 10% Audit sheet endpoint
    r_aud = client.get("/api/experiments/exp_sim/audit")
    assert r_aud.status_code == 200
    assert len(r_aud.json()["rows"]) == 74
    assert r_aud.json()["summary"]["reviewed_count"] == 0
