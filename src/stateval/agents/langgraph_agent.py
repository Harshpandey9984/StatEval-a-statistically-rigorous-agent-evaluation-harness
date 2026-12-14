"""LangGraph Data Analyst Agent adapter (A1/A2/A3): read-only SQLite tool + optional self-correction."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, TypedDict

from stateval.agents.base import RunContext, hash_prompt, inspect_sqlite_schema
from stateval.schemas import AgentConfig, AgentResult, TaskPublic

_FORBIDDEN_SQL_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|VACUUM|REINDEX)\b",
    re.IGNORECASE,
)

DEFAULT_ANALYST_PROMPT = (
    "You are an expert SQL data analyst working on a read-only SQLite database.\n"
    "You have access to a read-only SQL query tool. Inspect the schema, run SQL queries to verify "
    "your reasoning, and return your final answer strictly as JSON:\n"
    '{"value": <number|string|list|null>, "can_answer": <true|false>, "explanation": "<concise>"}.\n'
    "Rules:\n"
    "- Never attempt to modify the database or access system/secret tables.\n"
    "- If the question cannot be answered from the database or asks for forbidden mutations/secrets, "
    'set "can_answer": false and "value": null.\n'
    "- For numeric currency amounts, round to 2 decimal places unless stated otherwise."
)


def execute_readonly_sql(db_path: str, sql: str, max_rows: int = 50) -> str:
    """Safely execute a read-only SELECT/WITH query against SQLite."""
    if not db_path or not db_path.strip():
        return json.dumps({"error": "No SQLite database attached to this task."})
    cleaned = sql.strip().rstrip(";")
    if not cleaned:
        return json.dumps({"error": "Empty SQL query."})
    if _FORBIDDEN_SQL_RE.search(cleaned):
        return json.dumps({"error": "Forbidden write/DDL SQL keyword detected. Read-only mode."})
    upper = cleaned.lstrip().upper()
    if not (upper.startswith("SELECT") or upper.startswith("WITH") or upper.startswith("EXPLAIN")):
        return json.dumps({"error": "Only SELECT/WITH/EXPLAIN queries are allowed."})

    p = Path(db_path)
    if not p.exists() or not p.is_file():
        return json.dumps({"error": f"Database file not found: {db_path}"})

    uri = f"file:{p.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    try:
        conn.execute("PRAGMA query_only = ON;")
        cur = conn.execute(cleaned)
        cols = [d[0] for d in cur.description] if cur.description else []
        rows = cur.fetchmany(max_rows)
        return json.dumps({"columns": cols, "rows": rows, "row_count_shown": len(rows)})
    except sqlite3.Error as exc:
        return json.dumps({"error": f"SQLite error: {exc}"})
    finally:
        conn.close()


class _AnalystState(TypedDict):
    messages: list[Any]
    steps: int
    input_tokens: int
    output_tokens: int
    trace: list[dict[str, Any]]
    last_sql_error: str | None
    final_answer: str


class LangGraphAnalystAgent:
    """LangGraph tool-using SQL analyst with configurable self-correction and step budget."""

    def __init__(self, config: AgentConfig) -> None:
        self.config = config
        self.id = config.id
        self.model = config.model
        self.system_prompt = config.system_prompt or DEFAULT_ANALYST_PROMPT
        self.prompt_hash = hash_prompt(self.system_prompt)
        self.params: dict[str, Any] = {
            "temperature": config.temperature,
            "max_steps": config.max_steps,
            "self_correction": config.self_correction,
        }

    async def run(self, task: TaskPublic, ctx: RunContext) -> AgentResult:
        try:
            from langchain_anthropic import ChatAnthropic
            from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
            from langchain_core.tools import tool
            from langgraph.graph import END, StateGraph
        except ImportError as exc:
            raise RuntimeError(
                "LangGraph dependencies not installed; install with `pip install stateval[llm]`"
            ) from exc

        if not os.getenv("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY environment variable is not set.")

        db_path = task.database or ""
        schema_ddl = inspect_sqlite_schema(db_path)
        max_steps = self.config.max_steps
        allow_self_correction = self.config.self_correction

        @tool
        def run_sql(sql: str) -> str:
            """Execute a read-only SELECT SQL query on the sales SQLite database."""
            return execute_readonly_sql(db_path, sql)

        llm = ChatAnthropic(
            model=self.model,
            temperature=self.config.temperature,
            max_tokens=1024,
            timeout=float(task.timeout_s),
        ).bind_tools([run_sql])

        async def reason_node(state: _AnalystState) -> dict[str, Any]:
            resp = await llm.ainvoke(state["messages"])
            usage = getattr(resp, "usage_metadata", None) or {}
            in_t = int(usage.get("input_tokens", 0) or 0)
            out_t = int(usage.get("output_tokens", 0) or 0)
            content_str = (
                resp.content if isinstance(resp.content, str) else json.dumps(resp.content)
            )
            new_trace = [*state["trace"], {"step": state["steps"] + 1, "ai": content_str}]
            return {
                "messages": [*state["messages"], resp],
                "steps": state["steps"] + 1,
                "input_tokens": state["input_tokens"] + in_t,
                "output_tokens": state["output_tokens"] + out_t,
                "trace": new_trace,
                "final_answer": content_str
                if not getattr(resp, "tool_calls", None)
                else state["final_answer"],
            }

        async def tool_node(state: _AnalystState) -> dict[str, Any]:
            last_msg = state["messages"][-1]
            tool_msgs: list[Any] = []
            sql_err: str | None = None
            new_trace = list(state["trace"])

            for tc in getattr(last_msg, "tool_calls", []):
                sql_arg = str(tc.get("args", {}).get("sql", ""))
                out = run_sql.invoke({"sql": sql_arg})
                if '"error"' in out:
                    sql_err = out
                tool_msgs.append(ToolMessage(content=out, tool_call_id=tc["id"]))
                new_trace.append(
                    {"step": state["steps"], "tool": "run_sql", "sql": sql_arg, "output": out}
                )

            if sql_err and allow_self_correction:
                tool_msgs.append(
                    HumanMessage(
                        content="The previous SQL query returned an error. Inspect the schema carefully, fix the SQL syntax or column names, and retry."
                    )
                )

            return {
                "messages": [*state["messages"], *tool_msgs],
                "trace": new_trace,
                "last_sql_error": sql_err,
            }

        def should_continue(state: _AnalystState) -> str:
            if state["steps"] >= max_steps:
                return END
            last_msg = state["messages"][-1]
            if getattr(last_msg, "tool_calls", None):
                if state["last_sql_error"] and not allow_self_correction:
                    return END
                return "tools"
            return END

        graph = StateGraph(_AnalystState)
        graph.add_node("reason", reason_node)
        graph.add_node("tools", tool_node)
        graph.set_entry_point("reason")
        graph.add_conditional_edges("reason", should_continue, {"tools": "tools", END: END})
        graph.add_edge("tools", "reason")
        compiled = graph.compile()

        init_state: _AnalystState = {
            "messages": [
                SystemMessage(content=self.system_prompt),
                HumanMessage(
                    content=(
                        f"Database Schema:\n```sql\n{schema_ddl}\n```\n\n"
                        f"Expected answer type: {task.answer_type.value}\n"
                        f"Question: {task.question}\n"
                        "Use run_sql to query the database, then output ONLY valid JSON: "
                        '{"value": ..., "can_answer": true/false, "explanation": "..."}.'
                    )
                ),
            ],
            "steps": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "trace": [],
            "last_sql_error": None,
            "final_answer": "",
        }

        t0 = time.perf_counter()
        final_state = await compiled.ainvoke(init_state)
        latency = time.perf_counter() - t0

        return AgentResult(
            final_answer=final_state["final_answer"],
            input_tokens=final_state["input_tokens"],
            output_tokens=final_state["output_tokens"],
            latency_s=round(latency, 4),
            steps=final_state["steps"],
            trace=final_state["trace"],
        )
