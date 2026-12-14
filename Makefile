.PHONY: install test test-slow lint typecheck smoke report db

PYTHON ?= python

install:
	$(PYTHON) -m pip install -e ".[all]"

test:
	$(PYTHON) -m pytest -m "not slow"

test-slow:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check src tests scripts
	$(PYTHON) -m ruff format --check src tests scripts

typecheck:
	$(PYTHON) -m mypy src

db:
	$(PYTHON) scripts/build_sales_db.py

smoke:
	$(PYTHON) -m stateval.cli validate-suite suites/data_analysis
	$(PYTHON) -m stateval.cli run --config configs/experiment_smoke.yaml
	$(PYTHON) -m stateval.cli analyze --results results/smoke/raw --out results/smoke/processed
	$(PYTHON) -m stateval.cli report --processed results/smoke/processed --out results/smoke/report.md

report:
	$(PYTHON) -m stateval.cli analyze --results results/raw/exp_sim --out results/processed/exp_sim
	$(PYTHON) -m stateval.cli report --processed results/processed/exp_sim --out docs/results/exp_sim.md

ui:
	$(PYTHON) -m stateval.cli ui --port 8501
