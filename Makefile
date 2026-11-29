.DEFAULT_GOAL := help
SHELL := /bin/bash

help: ## Show targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

setup: ## Install dependencies (uv)
	uv sync

lint: ## Ruff lint + format check, mypy
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy src

test: ## Unit and integration tests with coverage
	uv run pytest

pipeline: ## Train -> gate -> promote locally (SQLite registry)
	uv run mlops pipeline --approver "$$USER"

serve: ## Serve the champion on :8080
	MLFLOW_TRACKING_URI=sqlite:///mlflow.db uv run mlops serve

up: ## Full stack: MLflow, training, scoring, Prometheus, Grafana
	docker compose up --build -d
	@echo "Scoring http://localhost:8080/docs  MLflow http://localhost:5000  Grafana http://localhost:3000"

traffic: ## Send drifted traffic to the stack, then run the drift job
	uv run python scripts/send_traffic.py --rows 1500 --drift 0.7
	docker compose run --rm trainer mlops drift /predictions/predictions.jsonl || true

down: ## Stop the stack and delete its volumes
	docker compose down -v

k8s-validate: ## Render every overlay and validate against Kubernetes schemas
	@for o in deploy/k8s/overlays/*/; do echo "== $$o"; kubectl kustomize $$o | kubeconform -strict -summary -schema-location default -schema-location 'https://raw.githubusercontent.com/datreeio/CRDs-catalog/main/{{.Group}}/{{.ResourceKind}}_{{.ResourceAPIVersion}}.json'; done

k8s-local: ## Deploy to a local cluster (OrbStack, kind, Docker Desktop)
	docker compose build scoring
	kubectl apply -k deploy/k8s/overlays/local
	kubectl -n ml-platform wait --for=condition=complete job/continuous-training --timeout=300s
	kubectl -n ml-platform rollout status deploy/scoring --timeout=240s

clean: ## Remove local registry, artifacts and reports
	rm -rf mlflow.db mlartifacts reports .pytest_cache .mypy_cache .ruff_cache coverage.xml

.PHONY: help setup lint test pipeline serve up traffic down k8s-validate k8s-local clean
