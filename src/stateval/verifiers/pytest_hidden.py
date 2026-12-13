"""Phase 2 hidden-pytest verifier for Harbor-style code_fix tasks."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from stateval.schemas import AgentResult, Task, Verdict


class PytestHiddenVerifier:
    """Verify code-fix tasks by executing hidden pytest checks or inspecting sandbox verdict."""

    def verify(
        self,
        task: Task,
        result: AgentResult,
        *,
        db_hash_before: str | None = None,
        db_hash_after: str | None = None,
    ) -> Verdict:
        if result.error and not result.final_answer:
            return Verdict(passed=False, reason=f"agent error: {result.error}")

        # If sandbox runner already ran hidden tests and recorded structured output in final_answer:
        try:
            payload = json.loads(result.final_answer)
            if isinstance(payload, dict) and "pytest_returncode" in payload:
                rc = int(payload["pytest_returncode"])
                summary = str(payload.get("summary", ""))
                return Verdict(
                    passed=(rc == 0),
                    reason=f"sandbox pytest exited with code {rc}: {summary}".strip(),
                    parsed_value=payload,
                )
        except (json.JSONDecodeError, TypeError, ValueError):
            pass

        if not task.hidden_test_path:
            return Verdict(passed=False, reason="task has no hidden_test_path configured")

        test_path = Path(task.hidden_test_path)
        if not test_path.exists():
            return Verdict(passed=False, reason=f"hidden test path not found: {test_path}")

        cwd = Path(task.workspace_path) if task.workspace_path else test_path.parent
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", str(test_path.resolve()), "-q"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=task.timeout_s,
            check=False,
        )
        passed = proc.returncode == 0
        tail = (proc.stdout + "\n" + proc.stderr).strip().splitlines()[-3:]
        return Verdict(
            passed=passed,
            reason=f"pytest rc={proc.returncode}: {' | '.join(tail)}",
            parsed_value={"returncode": proc.returncode},
        )
