.DEFAULT_GOAL := check

install:            ## sync the environment from the lockfile
	uv sync --frozen

lint:               ## ruff lint + format check (no file changes)
	uv run ruff check .
	uv run ruff format --check .

format:             ## auto-fix lint issues + format
	uv run ruff check --fix .
	uv run ruff format .

typecheck:          ## mypy (paths configured in pyproject.toml)
	uv run mypy

test:               ## pytest
	uv run pytest

check: lint typecheck test   ## M0 gate: lint + type check + tests

clean:              ## remove caches
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov
	find . -type d -name __pycache__ -prune -exec rm -rf {} +

.PHONY: install lint format typecheck test check clean
