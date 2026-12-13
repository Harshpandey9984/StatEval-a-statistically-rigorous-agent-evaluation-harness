"""Shared pytest fixtures for StatEval tests."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def data_analysis_suite(repo_root: Path) -> Path:
    return repo_root / "suites" / "data_analysis"


@pytest.fixture(scope="session")
def code_fix_suite(repo_root: Path) -> Path:
    return repo_root / "suites" / "code_fix"
