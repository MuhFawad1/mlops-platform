from __future__ import annotations

from pathlib import Path

import yaml
from typer.testing import CliRunner

from mlops_platform.cli import app
from mlops_platform.config import PipelineConfig

runner = CliRunner()


def test_continuous_training_and_drift_commands(
    cfg: PipelineConfig, tracking_uri: str, tmp_path: Path
) -> None:
    config = tmp_path / "pipeline.yaml"
    config.write_text(yaml.safe_dump(cfg.model_dump()))
    reports = tmp_path / "reports"
    common = ["--config", str(config), "--tracking-uri", tracking_uri]

    result = runner.invoke(
        app, ["pipeline", *common, "--report-dir", str(reports), "--approver", "demo"]
    )
    assert result.exit_code == 0, result.output
    assert "Quality gate PASSED" in result.output
    assert (reports / "model_card.md").read_text().startswith("# Model card")

    stable, drifted = tmp_path / "stable.jsonl", tmp_path / "drifted.jsonl"
    assert runner.invoke(app, ["simulate", "--out", str(stable), "--rows", "1500"]).exit_code == 0
    assert (
        runner.invoke(
            app, ["simulate", "--out", str(drifted), "--rows", "1500", "--drift", "0.9"]
        ).exit_code
        == 0
    )
    assert runner.invoke(app, ["drift", str(stable), *common]).exit_code == 0
    result = runner.invoke(app, ["drift", str(drifted), *common, "--report-dir", str(reports)])
    assert result.exit_code == 2, result.output
    assert "retrain recommended" in (reports / "drift_report.md").read_text()


def test_promote_without_challenger_fails_cleanly(
    cfg: PipelineConfig, tracking_uri: str, tmp_path: Path
) -> None:
    config = tmp_path / "pipeline.yaml"
    config.write_text(yaml.safe_dump(cfg.model_dump()))
    common = ["--config", str(config), "--tracking-uri", tracking_uri]
    assert runner.invoke(app, ["train", *common]).exit_code == 0
    result = runner.invoke(app, ["promote", "--approver", "x", *common])
    assert result.exit_code == 1
    assert "promotion refused" in result.output
    result = runner.invoke(app, ["rollback", "--approver", "x", *common])
    assert result.exit_code == 1
