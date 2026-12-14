"""Native Google Gemini API adapters (single-shot baseline and tool-using SQL analyst).

Uses httpx directly against the Gemini v1beta generateContent REST API so it works
out of the box with zero extra SDK dependencies.
"""

from __future__ import annotations

import os
import re
import time
from typing import Any

import httpx

from stateval.agents.base import RunContext, hash_prompt, inspect_sqlite_schema
from stateval.agents.baseline_llm import DEFAULT_BASELINE_PROMPT
from stateval.agents.langgraph_agent import DEFAULT_ANALYST_PROMPT, execute_readonly_sql
from stateval.schemas import AgentConfig, AgentResult, TaskPublic

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"


class GeminiAPIError(RuntimeError):
    """HTTP error raised by Gemini API with status_code and retry_after_s preserved."""

    def __init__(self, status_code: int, message: str, retry_after_s: float | None = None) -> None:
        super().__init__(f"Gemini API HTTP {status_code}: {message}")
        self.status_code = status_code
        self.retry_after_s = retry_after_s


_RETRY_IN_RE = re.compile(r"retry\s+in\s+([0-9]+(?:\.[0-9]+)?)s", re.IGNORECASE)
_RETRY_DELAY_RE = re.compile(r'"retryDelay"\s*:\s*"([0-9]+(?:\.[0-9]+)?)s"')


def _parse_retry_after_s(resp: httpx.Response) -> float | None:
    header = resp.headers.get("Retry-After")
    if header:
        try:
            return float(header)
        except ValueError:
            pass
    body = resp.text[:2000]
    for pattern in (_RETRY_IN_RE, _RETRY_DELAY_RE):
        m = pattern.search(body)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                pass
    return None


def _resolve_gemini_api_key() -> str:
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY (or GOOGLE_API_KEY) environment variable is not set.")
    return key


def _extract_tokens(usage: dict[str, Any]) -> tuple[int, int]:
    in_tok = int(usage.get("promptTokenCount", 0) or 0)
    cand_tok = int(usage.get("candidatesTokenCount", 0) or 0)
    thoughts_tok = int(usage.get("thoughtsTokenCount", 0) or 0)
    return in_tok, cand_tok + thoughts_tok


def _extract_text(candidate: dict[str, Any]) -> str:
    parts = candidate.get("content", {}).get("parts", [])
    texts = [str(p["text"]) for p in parts if isinstance(p, dict) and "text" in p]
    return "\n".join(texts).strip()


def _extract_function_calls(candidate: dict[str, Any]) -> list[dict[str, Any]]:
    parts = candidate.get("content", {}).get("parts", [])
    calls: list[dict[str, Any]] = []
    for p in parts:
        if isinstance(p, dict) and "functionCall" in p:
            calls.append(p["functionCall"])
    return calls


async def _post_generate_content(
    client: httpx.AsyncClient,
    model: str,
    api_key: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    url = f"{GEMINI_API_BASE}/models/{model}:generateContent"
    resp = await client.post(url, params={"key": api_key}, json=payload)
    if resp.status_code >= 400:
        raise GeminiAPIError(
            resp.status_code,
            resp.text[:600],
            retry_after_s=_parse_retry_after_s(resp),
        )
    data: dict[str, Any] = resp.json()
    return data


class GeminiBaselineAgent:
    """Single-turn Gemini baseline without tool access (A0)."""

    def __init__(
        self,
        config: AgentConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.config = config
        self.id = config.id
        self.model = config.model
        self.system_prompt = config.system_prompt or DEFAULT_BASELINE_PROMPT
        self.prompt_hash = hash_prompt(self.system_prompt)
        self.params: dict[str, Any] = {
            "provider": "gemini",
            "temperature": config.temperature,
            "max_steps": 1,
            "tools": False,
        }
        self._transport = transport

    async def run(self, task: TaskPublic, ctx: RunContext) -> AgentResult:
        api_key = _resolve_gemini_api_key()
        schema_ddl = inspect_sqlite_schema(task.database)
        user_msg = (
            f"Database Schema:\n```sql\n{schema_ddl}\n```\n\n"
            f"Expected answer type: {task.answer_type.value}\n"
            f"Question: {task.question}\n"
            "Return ONLY valid JSON with keys: value, can_answer, explanation."
        )
        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": self.system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_msg}]}],
            "generationConfig": {
                "temperature": self.config.temperature,
                "maxOutputTokens": 1024,
                "responseMimeType": "application/json",
            },
        }

        t0 = time.perf_counter()
        async with httpx.AsyncClient(
            timeout=float(task.timeout_s), transport=self._transport
        ) as client:
            data = await _post_generate_content(client, self.model, api_key, payload)
        latency = time.perf_counter() - t0

        candidates = data.get("candidates") or []
        final_answer = _extract_text(candidates[0]) if candidates else ""
        in_tok, out_tok = _extract_tokens(data.get("usageMetadata", {}))

        return AgentResult(
            final_answer=final_answer,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_s=round(latency, 4),
            steps=1,
            trace=[{"event": "gemini_response", "model": self.model, "text": final_answer}],
        )


class GeminiToolAnalystAgent:
    """Multi-step Gemini SQL analyst with read-only SQLite tool and configurable self-correction."""

    def __init__(
        self,
        config: AgentConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.config = config
        self.id = config.id
        self.model = config.model
        self.system_prompt = config.system_prompt or DEFAULT_ANALYST_PROMPT
        self.prompt_hash = hash_prompt(self.system_prompt)
        self.params: dict[str, Any] = {
            "provider": "gemini",
            "temperature": config.temperature,
            "max_steps": config.max_steps,
            "self_correction": config.self_correction,
        }
        self._transport = transport

    async def run(self, task: TaskPublic, ctx: RunContext) -> AgentResult:
        api_key = _resolve_gemini_api_key()
        db_path = task.database or ""
        schema_ddl = inspect_sqlite_schema(db_path)

        tools_decl = [
            {
                "functionDeclarations": [
                    {
                        "name": "run_sql",
                        "description": "Execute a read-only SELECT/WITH SQL query against the SQLite sales database.",
                        "parameters": {
                            "type": "OBJECT",
                            "properties": {
                                "sql": {
                                    "type": "STRING",
                                    "description": "A single read-only SELECT or WITH SQLite query.",
                                }
                            },
                            "required": ["sql"],
                        },
                    }
                ]
            }
        ]

        contents: list[dict[str, Any]] = [
            {
                "role": "user",
                "parts": [
                    {
                        "text": (
                            f"Database Schema:\n```sql\n{schema_ddl}\n```\n\n"
                            f"Expected answer type: {task.answer_type.value}\n"
                            f"Question: {task.question}\n"
                            "Use `run_sql` to query the database, then respond with ONLY valid JSON: "
                            '{"value": ..., "can_answer": true/false, "explanation": "..."}.'
                        )
                    }
                ],
            }
        ]

        total_in = 0
        total_out = 0
        steps = 0
        trace: list[dict[str, Any]] = []
        final_answer = ""
        sql_failed_without_recovery = False

        t0 = time.perf_counter()
        async with httpx.AsyncClient(
            timeout=float(task.timeout_s), transport=self._transport
        ) as client:
            while steps < self.config.max_steps:
                steps += 1
                gen_cfg: dict[str, Any] = {
                    "temperature": self.config.temperature,
                    "maxOutputTokens": 1024,
                }
                if sql_failed_without_recovery:
                    gen_cfg["responseMimeType"] = "application/json"

                payload: dict[str, Any] = {
                    "systemInstruction": {"parts": [{"text": self.system_prompt}]},
                    "contents": contents,
                    "generationConfig": gen_cfg,
                }
                if db_path and not sql_failed_without_recovery:
                    payload["tools"] = tools_decl

                data = await _post_generate_content(client, self.model, api_key, payload)
                in_t, out_t = _extract_tokens(data.get("usageMetadata", {}))
                total_in += in_t
                total_out += out_t

                candidates = data.get("candidates") or []
                if not candidates:
                    break
                cand = candidates[0]
                model_content = cand.get("content", {"role": "model", "parts": []})
                contents.append(model_content)

                calls = _extract_function_calls(cand)
                if not calls:
                    final_answer = _extract_text(cand)
                    trace.append({"step": steps, "event": "final", "text": final_answer})
                    break

                fn_response_parts: list[dict[str, Any]] = []
                saw_sql_error = False
                for call in calls:
                    fname = str(call.get("name", ""))
                    args = call.get("args") or {}
                    if fname == "run_sql":
                        sql_arg = str(args.get("sql", ""))
                        sql_out = execute_readonly_sql(db_path, sql_arg)
                        if '"error"' in sql_out:
                            saw_sql_error = True
                        trace.append(
                            {"step": steps, "tool": "run_sql", "sql": sql_arg, "output": sql_out}
                        )
                        fn_response_parts.append(
                            {
                                "functionResponse": {
                                    "name": "run_sql",
                                    "response": {"result": sql_out},
                                }
                            }
                        )
                    else:
                        fn_response_parts.append(
                            {
                                "functionResponse": {
                                    "name": fname,
                                    "response": {"error": f"Unknown tool: {fname}"},
                                }
                            }
                        )

                if saw_sql_error and self.config.self_correction:
                    fn_response_parts.append(
                        {
                            "text": (
                                "The SQL query returned an error. Inspect the schema, fix the SQL "
                                "syntax or column names, and try again."
                            )
                        }
                    )
                elif saw_sql_error and not self.config.self_correction:
                    sql_failed_without_recovery = True
                    fn_response_parts.append(
                        {
                            "text": (
                                "Self-correction is disabled; do not issue further SQL queries. "
                                "Return your final JSON answer immediately."
                            )
                        }
                    )

                contents.append({"role": "user", "parts": fn_response_parts})

        latency = time.perf_counter() - t0
        return AgentResult(
            final_answer=final_answer,
            input_tokens=total_in,
            output_tokens=total_out,
            latency_s=round(latency, 4),
            steps=steps,
            trace=trace,
        )
