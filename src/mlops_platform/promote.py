"""Governed promotion and rollback.

Promotion only moves registry aliases; serving resolves ``models:/<name>@champion``,
so a promotion or rollback takes effect on the next rollout without rebuilding images.
Rules enforced here map to change-management controls (SOX ITGC):
the version must have passed the gate, an approver must be named, and (optionally)
the approver must not be the person who trained the model.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from mlflow.tracking import MlflowClient

from mlops_platform import registry


class PromotionError(RuntimeError):
    """Raised when a promotion or rollback violates release policy."""


@dataclass(frozen=True)
class Promotion:
    model_name: str
    version: str
    previous_version: str | None
    approved_by: str
    approved_at: str
    action: str


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def promote(
    client: MlflowClient,
    model_name: str,
    *,
    approver: str,
    version: str | None = None,
    require_segregation_of_duties: bool = False,
) -> Promotion:
    if not approver.strip():
        raise PromotionError("an approver is required for every promotion")
    version = version or registry.version_for_alias(client, model_name, registry.CHALLENGER)
    if version is None:
        raise PromotionError("no challenger to promote; run the quality gate first")

    model_version = client.get_model_version(model_name, version)
    if model_version.tags.get("gate.status") != "passed":
        raise PromotionError(f"version {version} has not passed the quality gate")
    if require_segregation_of_duties and model_version.tags.get("trained_by") == approver:
        raise PromotionError("segregation of duties: the approver cannot be the trainer")

    previous = registry.version_for_alias(client, model_name, registry.CHAMPION)
    if previous == version:
        raise PromotionError(f"version {version} is already the champion")

    approved_at = _now()
    client.set_registered_model_alias(model_name, registry.CHAMPION, version)
    if previous is not None:
        client.set_registered_model_alias(model_name, registry.PREVIOUS, previous)
    if registry.version_for_alias(client, model_name, registry.CHALLENGER) == version:
        client.delete_registered_model_alias(model_name, registry.CHALLENGER)
    client.set_model_version_tag(model_name, version, "approved_by", approver)
    client.set_model_version_tag(model_name, version, "approved_at", approved_at)
    return Promotion(model_name, version, previous, approver, approved_at, "promote")


def rollback(client: MlflowClient, model_name: str, *, approver: str) -> Promotion:
    """Swap champion and previous-champion; running it twice restores the original."""
    if not approver.strip():
        raise PromotionError("an approver is required for every rollback")
    previous = registry.version_for_alias(client, model_name, registry.PREVIOUS)
    if previous is None:
        raise PromotionError("no previous champion recorded; nothing to roll back to")
    current = registry.version_for_alias(client, model_name, registry.CHAMPION)

    approved_at = _now()
    client.set_registered_model_alias(model_name, registry.CHAMPION, previous)
    if current is not None:
        client.set_registered_model_alias(model_name, registry.PREVIOUS, current)
        client.set_model_version_tag(model_name, current, "rolled_back_by", approver)
        client.set_model_version_tag(model_name, current, "rolled_back_at", approved_at)
    return Promotion(model_name, previous, current, approver, approved_at, "rollback")
