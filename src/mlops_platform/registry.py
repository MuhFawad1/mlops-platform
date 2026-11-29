"""Model-registry helpers.

Promotion state lives in registered-model *aliases* (``champion``, ``challenger``,
``previous-champion``) instead of the deprecated stages API, and every decision is
written back to the model version as tags, so the registry doubles as the audit trail.
See docs/adr/0001-registry-aliases-over-stages.md.
"""

from __future__ import annotations

import getpass
import os
import subprocess
from pathlib import Path

import mlflow
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

CHAMPION = "champion"
CHALLENGER = "challenger"
PREVIOUS = "previous-champion"


def connect(tracking_uri: str) -> MlflowClient:
    """Point MLflow at a tracking server (or a local SQLite file) and return a client."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    return MlflowClient(tracking_uri=tracking_uri, registry_uri=tracking_uri)


def ensure_experiment(name: str, tracking_uri: str) -> str:
    """Create the experiment on first use.

    With a local SQLite store, artifacts go to ./mlartifacts. With a tracking server,
    the server decides (``--artifacts-destination``), so clients never hold
    object-store credentials.
    """
    existing = mlflow.get_experiment_by_name(name)
    if existing is not None:
        mlflow.set_experiment(experiment_id=existing.experiment_id)
        return str(existing.experiment_id)
    location = None
    if tracking_uri.startswith("sqlite:"):
        location = Path("mlartifacts").resolve().as_uri()
    experiment_id = mlflow.create_experiment(name, artifact_location=location)
    mlflow.set_experiment(experiment_id=experiment_id)
    return str(experiment_id)


def version_for_alias(client: MlflowClient, name: str, alias: str) -> str | None:
    try:
        return str(client.get_model_version_by_alias(name, alias).version)
    except MlflowException:
        return None


def latest_version(client: MlflowClient, name: str) -> ModelVersion:
    versions = client.search_model_versions(f"name = '{name}'")
    if not versions:
        raise LookupError(f"no versions registered for model '{name}'")
    return max(versions, key=lambda mv: int(mv.version))


def git_sha() -> str:
    """Commit that produced the model; CI provides GITHUB_SHA, locally ask git."""
    if sha := os.environ.get("GITHUB_SHA"):
        return sha
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],  # noqa: S607 - git resolved from PATH on purpose
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return out.stdout.strip() or "unknown"


def actor() -> str:
    """Identity recorded as ``trained_by``; CI provides GITHUB_ACTOR."""
    return os.environ.get("GITHUB_ACTOR") or getpass.getuser()
