FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

# Install package and runtime dependencies first for layer caching
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir .

# Copy suites, configs, prompts, scripts, and committed benchmark artifacts
COPY configs ./configs
COPY prompts ./prompts
COPY scripts ./scripts
COPY suites ./suites
COPY results/raw/exp_sim ./results/raw/exp_sim
COPY results/processed/exp_sim ./results/processed/exp_sim
COPY docs/results/exp_sim.md docs/results/exp_sim.html ./docs/results/
COPY docs/results/figures/exp_sim ./docs/results/figures/exp_sim

EXPOSE 8501

CMD ["sh", "-c", "python -m stateval.cli ui --host 0.0.0.0 --port ${PORT:-8501} --no-open-browser"]
