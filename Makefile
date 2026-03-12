.PHONY: install dev lint test docker-build clean

# ── Install ─────────────────────────────────────────────────────────────────

## install: install the package with ALL optional dependencies
install:
	pip install -e ".[all]"

## dev: install with dev dependencies only (lighter, no GPU packages)
dev:
	pip install -e ".[dev]"

# ── Quality ──────────────────────────────────────────────────────────────────

## lint: run ruff (style + imports) and mypy (type checking)
lint:
	ruff check src tests
	mypy src

## fmt: auto-fix formatting issues with ruff
fmt:
	ruff check --fix src tests
	ruff format src tests

# ── Tests ────────────────────────────────────────────────────────────────────

## test: run pytest with verbose output
test:
	pytest -v

## test-cov: run pytest with HTML coverage report
test-cov:
	pytest -v --cov=src/hoopsvision --cov-report=html --cov-report=term-missing

# ── Docker ───────────────────────────────────────────────────────────────────

## docker-build: build the production Docker image
docker-build:
	docker build -t hoopsvision:latest .

# ── Housekeeping ─────────────────────────────────────────────────────────────

## clean: remove generated artefacts and caches
clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".ruff_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "htmlcov" -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	@echo "Clean complete."

## help: show this help message
help:
	@grep -E '^## ' Makefile | sed 's/## /  /'
