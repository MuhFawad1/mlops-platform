"""End-to-end lifecycle against a real (SQLite-backed) MLflow registry."""

from __future__ import annotations

import pytest

from mlops_platform import data, model_card, promote, registry
from mlops_platform.config import GatePolicy, PipelineConfig
from mlops_platform.evaluate import evaluate
from mlops_platform.serving.app import load_from_registry
from mlops_platform.train import DataContractError, train


def alias(client: object, cfg: PipelineConfig, name: str) -> str | None:
    return registry.version_for_alias(client, cfg.model_name, name)  # type: ignore[arg-type]


def test_train_gate_promote_and_rollback(cfg: PipelineConfig, tracking_uri: str) -> None:
    client = registry.connect(tracking_uri)

    first = train(cfg, tracking_uri=tracking_uri)
    report = evaluate(cfg, tracking_uri=tracking_uri, version=first.model_version)
    assert report.passed
    assert report.champion_version is None
    assert alias(client, cfg, registry.CHALLENGER) == "1"

    promote.promote(client, cfg.model_name, approver="model-risk")
    assert alias(client, cfg, registry.CHAMPION) == "1"
    assert alias(client, cfg, registry.CHALLENGER) is None
    tags = client.get_model_version(cfg.model_name, "1").tags
    assert tags["approved_by"] == "model-risk"
    assert tags["gate.status"] == "passed"
    assert tags["data_fingerprint"] == first.data_fingerprint
    assert "git_sha" in tags

    second = train(cfg, tracking_uri=tracking_uri)
    report = evaluate(cfg, tracking_uri=tracking_uri)
    assert report.candidate_version == second.model_version == "2"
    assert report.champion_version == "1"
    assert "no_regression_vs_champion" in {c.name for c in report.checks}
    promote.promote(client, cfg.model_name, approver="model-risk")
    assert (alias(client, cfg, registry.CHAMPION), alias(client, cfg, registry.PREVIOUS)) == (
        "2",
        "1",
    )

    rolled = promote.rollback(client, cfg.model_name, approver="sre-on-call")
    assert rolled.version == "1"
    assert (alias(client, cfg, registry.CHAMPION), alias(client, cfg, registry.PREVIOUS)) == (
        "1",
        "2",
    )
    assert client.get_model_version(cfg.model_name, "2").tags["rolled_back_by"] == "sre-on-call"

    served = load_from_registry(f"models:/{cfg.model_name}@champion")
    assert (served.name, served.version) == (cfg.model_name, "1")
    probabilities = served.scorer.predict_proba(data.generate(5, seed=9).drop(columns="defaulted"))
    assert probabilities.shape == (5, 2)


def test_candidate_failing_the_gate_cannot_be_promoted(
    cfg: PipelineConfig, tracking_uri: str
) -> None:
    strict = cfg.model_copy(update={"gate": GatePolicy(min_roc_auc=0.99)})
    result = train(strict, tracking_uri=tracking_uri)
    report = evaluate(strict, tracking_uri=tracking_uri)
    assert not report.passed
    client = registry.connect(tracking_uri)
    assert alias(client, strict, registry.CHALLENGER) is None
    with pytest.raises(promote.PromotionError, match="quality gate"):
        promote.promote(client, strict.model_name, approver="x", version=result.model_version)


def test_segregation_of_duties(
    cfg: PipelineConfig, tracking_uri: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GITHUB_ACTOR", "data-scientist")
    train(cfg, tracking_uri=tracking_uri)
    evaluate(cfg, tracking_uri=tracking_uri)
    client = registry.connect(tracking_uri)
    with pytest.raises(promote.PromotionError, match="segregation of duties"):
        promote.promote(
            client, cfg.model_name, approver="data-scientist", require_segregation_of_duties=True
        )
    result = promote.promote(
        client, cfg.model_name, approver="model-risk", require_segregation_of_duties=True
    )
    assert result.approved_by == "model-risk"


def test_promotion_and_rollback_guards(cfg: PipelineConfig, tracking_uri: str) -> None:
    client = registry.connect(tracking_uri)
    train(cfg, tracking_uri=tracking_uri)
    with pytest.raises(promote.PromotionError, match="no challenger"):
        promote.promote(client, cfg.model_name, approver="x")
    evaluate(cfg, tracking_uri=tracking_uri)
    with pytest.raises(promote.PromotionError, match="approver"):
        promote.promote(client, cfg.model_name, approver=" ")
    promote.promote(client, cfg.model_name, approver="x")
    with pytest.raises(promote.PromotionError, match="already the champion"):
        promote.promote(client, cfg.model_name, approver="x", version="1")
    with pytest.raises(promote.PromotionError, match="nothing to roll back"):
        promote.rollback(client, cfg.model_name, approver="x")


def test_training_rejects_contract_violations(cfg: PipelineConfig, tracking_uri: str) -> None:
    frame = data.generate(500, seed=1)
    frame.loc[0, "credit_utilization"] = 3.0
    with pytest.raises(DataContractError, match="credit_utilization"):
        train(cfg, tracking_uri=tracking_uri, frame=frame)


def test_model_card_is_built_from_registry_metadata(cfg: PipelineConfig, tracking_uri: str) -> None:
    train(cfg, tracking_uri=tracking_uri)
    report = evaluate(cfg, tracking_uri=tracking_uri)
    client = registry.connect(tracking_uri)
    promote.promote(client, cfg.model_name, approver="model-risk")
    card = model_card.render(client, report)
    assert f"# Model card: {cfg.model_name} v1" in card
    assert "| Approved by | model-risk |" in card
    assert "| Quality gate | passed |" in card
