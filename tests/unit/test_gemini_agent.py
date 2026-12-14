"""Unit tests for native Gemini baseline and tool-using analyst adapters (mocked HTTP transport)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from stateval.agents import RunContext, build_agent
from stateval.agents.gemini_agent import GeminiAPIError, GeminiBaselineAgent, GeminiToolAnalystAgent
from stateval.runners.retry import is_transient_error
from stateval.schemas import AgentConfig, AnswerType, TaskPublic


def _sample_task(db_path: str) -> TaskPublic:
    return TaskPublic(
        id="t-gem",
        suite="data_analysis",
        question="How many regions are in the database?",
        database=db_path,
        answer_type=AnswerType.NUMERIC,
    )


def test_build_agent_routes_gemini() -> None:
    b = build_agent(AgentConfig(id="g0", type="gemini_baseline", model="gemini-2.5-flash"))
    assert isinstance(b, GeminiBaselineAgent)
    a = build_agent(AgentConfig(id="g1", type="langgraph", model="gemini-2.5-flash"))
    assert isinstance(a, GeminiToolAnalystAgent)


def test_gemini_429_is_transient_and_parses_retry_after() -> None:
    err = GeminiAPIError(429, "Rate limit exceeded", retry_after_s=12.5)
    assert is_transient_error(err) is True
    assert err.retry_after_s == 12.5

    # Network/DNS disconnects (httpx.ConnectError) must be classified as transient infra errors
    dns_err = httpx.ConnectError("[Errno 11001] getaddrinfo failed")
    assert is_transient_error(dns_err) is True

    from stateval.agents.gemini_agent import _parse_retry_after_s

    resp = httpx.Response(
        429,
        text='{"error":{"code":429,"message":"Please retry in 37.4s."}}',
    )
    assert _parse_retry_after_s(resp) == pytest.approx(37.4)


@pytest.mark.asyncio
async def test_gemini_baseline_and_tool_loop(
    monkeypatch: pytest.MonkeyPatch, data_analysis_suite: Path
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    db_path = str(data_analysis_suite / "dbs" / "sales_v1.sqlite")
    task = _sample_task(db_path)
    ctx = RunContext(experiment_id="exp_g", attempt=1, seed=1)

    # 1. Baseline single-turn response
    def _baseline_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {"value": 5, "can_answer": True, "explanation": "5 regions"}
                                    )
                                }
                            ]
                        }
                    }
                ],
                "usageMetadata": {"promptTokenCount": 120, "candidatesTokenCount": 25},
            },
        )

    b_agent = GeminiBaselineAgent(
        AgentConfig(id="g0", type="gemini_baseline", model="gemini-2.5-flash"),
        transport=httpx.MockTransport(_baseline_handler),
    )
    res0 = await b_agent.run(task, ctx)
    assert res0.input_tokens == 120
    assert res0.output_tokens == 25
    assert json.loads(res0.final_answer)["value"] == 5

    # 2. Tool analyst multi-step loop: bad SQL -> self-correction -> valid SQL -> final JSON
    call_count = 0

    def _tool_handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "role": "model",
                                "parts": [
                                    {
                                        "functionCall": {
                                            "name": "run_sql",
                                            "args": {
                                                "sql": "SELECT COUNT(*) FROM non_existent_table"
                                            },
                                        }
                                    }
                                ],
                            }
                        }
                    ],
                    "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 20},
                },
            )
        if call_count == 2:
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "role": "model",
                                "parts": [
                                    {
                                        "functionCall": {
                                            "name": "run_sql",
                                            "args": {"sql": "SELECT COUNT(*) FROM regions"},
                                        }
                                    }
                                ],
                            }
                        }
                    ],
                    "usageMetadata": {"promptTokenCount": 150, "candidatesTokenCount": 20},
                },
            )
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {"value": 5, "can_answer": True, "explanation": "Verified"}
                                    )
                                }
                            ],
                        }
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 180,
                    "candidatesTokenCount": 30,
                    "thoughtsTokenCount": 10,
                },
            },
        )

    t_agent = GeminiToolAnalystAgent(
        AgentConfig(id="g1", type="gemini_analyst", model="gemini-2.5-flash", self_correction=True),
        transport=httpx.MockTransport(_tool_handler),
    )
    res1 = await t_agent.run(task, ctx)
    assert res1.steps == 3
    assert res1.input_tokens == 430
    assert res1.output_tokens == 80
    assert json.loads(res1.final_answer)["value"] == 5
