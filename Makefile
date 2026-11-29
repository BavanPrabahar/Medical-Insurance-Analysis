.DEFAULT_GOAL := help
PYTHON ?= python

.PHONY: help install db test-db db-stop run docker-run test lint format clean

help: ## List the available targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  %-11s %s\n", $$1, $$2}'

install: ## Install runtime and development dependencies
	$(PYTHON) -m pip install -r requirements-dev.txt

db: ## Start PostgreSQL in Docker and wait until it is healthy
	docker compose up -d --wait db

test-db: db ## Create the disposable insurance_test database used by the tests
	docker compose exec db sh -c 'createdb -U "$$POSTGRES_USER" insurance_test 2>/dev/null || true'

db-stop: ## Stop PostgreSQL (the data stays in a Docker volume)
	docker compose stop db

run: ## Run the whole pipeline against the database configured in .env
	$(PYTHON) -m insurance_analyzer all

docker-run: ## Run the whole pipeline inside Docker (no local Python needed)
	mkdir -p data models reports
	docker compose run --rm --build app all

test: ## Run the tests (export TEST_DATABASE_URL to include the PostgreSQL tests)
	$(PYTHON) -m pytest

lint: ## Lint and check formatting
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

format: ## Format the code and apply safe lint fixes
	$(PYTHON) -m ruff format .
	$(PYTHON) -m ruff check --fix .

clean: ## Remove caches and the locally saved model
	rm -rf .pytest_cache .ruff_cache models
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
