"""Phase 2 Harbor-style Docker sandbox runner for isolated code_fix tasks."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from stateval.schemas import AgentResult, TaskPublic


@dataclass
class SandboxConfig:
    """Resource limits and Docker settings for isolated code-fix task execution."""

    image: str = "stateval-sandbox:latest"
    use_docker: bool = False
    memory_limit: str = "1g"
    cpus: str = "1.0"
    network_disabled: bool = True
    timeout_s: int = 120


def docker_available() -> bool:
    """Return True if the Docker daemon is reachable on PATH."""
    if shutil.which("docker") is None:
        return False
    proc = subprocess.run(["docker", "info"], capture_output=True, text=True, check=False)
    return proc.returncode == 0


class DockerSandboxRunner:
    """Execute a code-fix workspace + hidden test verification inside an isolated container."""

    def __init__(self, config: SandboxConfig | None = None) -> None:
        self.config = config or SandboxConfig()

    def run_hidden_tests_in_sandbox(
        self,
        task: TaskPublic,
        hidden_test_path: Path,
        *,
        patch_fn: object | None = None,
    ) -> AgentResult:
        """Copy workspace to an isolated temp dir, apply optional patch, and run pytest in Docker (or subprocess fallback)."""
        if not task.workspace_path:
            return AgentResult(error="Task has no workspace_path", infra_error=True)

        src_ws = Path(task.workspace_path)
        if not src_ws.exists():
            return AgentResult(error=f"Workspace not found: {src_ws}", infra_error=True)

        with tempfile.TemporaryDirectory(prefix="stateval_sbx_") as tmp:
            tmp_ws = Path(tmp) / "workspace"
            shutil.copytree(src_ws, tmp_ws)
            hidden_dest = tmp_ws / "_hidden_test.py"
            shutil.copy2(hidden_test_path, hidden_dest)

            if callable(patch_fn):
                patch_fn(tmp_ws)

            if self.config.use_docker and docker_available():
                cmd = [
                    "docker",
                    "run",
                    "--rm",
                    "--memory",
                    self.config.memory_limit,
                    "--cpus",
                    self.config.cpus,
                    *(["--network", "none"] if self.config.network_disabled else []),
                    "-v",
                    f"{tmp_ws.resolve()}:/workspace",
                    "-w",
                    "/workspace",
                    self.config.image,
                    "python",
                    "-m",
                    "pytest",
                    "_hidden_test.py",
                    "-q",
                ]
            else:
                cmd = [sys.executable, "-m", "pytest", str(hidden_dest), "-q"]

            proc = subprocess.run(
                cmd,
                cwd=str(tmp_ws),
                capture_output=True,
                text=True,
                timeout=self.config.timeout_s,
                check=False,
            )
            summary = (proc.stdout or proc.stderr).strip().splitlines()[-1:] or [""]
            payload = {"pytest_returncode": proc.returncode, "summary": summary[0]}
            return AgentResult(final_answer=json.dumps(payload), steps=1)
