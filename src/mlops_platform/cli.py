"""Command-line entry points used locally, in CI/CT workflows and in Kubernetes jobs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import mlflow
import pandas as pd
import typer

from mlops_platform import data, drift, model_card, promote, registry
from mlops_platform.config import PipelineConfig
from mlops_platform.evaluate import GateReport, evaluate
from mlops_platform.schema import FEATURES, validate_frame
from mlops_platform.train import train

app = typer.Typer(help="Train, gate, promote, serve and monitor models.", no_args_is_help=True)

ConfigOpt = Annotated[Path, typer.Option("--config", "-c", help="Pipeline config (YAML).")]
TrackingOpt = Annotated[
    str, typer.Option("--tracking-uri", envvar="MLFLOW_TRACKING_URI", help="MLflow tracking URI.")
]
ReportDirOpt = Annotated[
    Path, typer.Option("--report-dir", envvar="MLOPS_REPORT_DIR", help="Where reports are written.")
]
ApproverOpt = Annotated[str, typer.Option("--approver", envvar="APPROVER", help="Who approves.")]

DEFAULT_CONFIG = Path("configs/pipeline.yaml")
DEFAULT_TRACKING = "sqlite:///mlflow.db"


def _write_gate_report(report: GateReport, report_dir: Path) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "gate_report.json").write_text(json.dumps(report.to_dict(), indent=2))
    (report_dir / "gate_report.md").write_text(report.to_markdown())


def _github_output(path: Path | None, **values: str) -> None:
    if path is None:
        return
    with path.open("a", encoding="utf-8") as fh:
        for key, value in values.items():
            fh.write(f"{key}={value}\n")


@app.command("train")
def train_cmd(
    config: ConfigOpt = DEFAULT_CONFIG,
    tracking_uri: TrackingOpt = DEFAULT_TRACKING,
) -> None:
    """Train a candidate and register it as a new model version."""
    result = train(PipelineConfig.load(config), tracking_uri=tracking_uri)
    typer.echo(
        f"registered version {result.model_version} "
        f"(holdout ROC AUC {result.metrics.roc_auc:.4f}, run {result.run_id})"
    )


@app.command("evaluate")
def evaluate_cmd(
    config: ConfigOpt = DEFAULT_CONFIG,
    tracking_uri: TrackingOpt = DEFAULT_TRACKING,
    version: Annotated[str | None, typer.Option(help="Defaults to the latest version.")] = None,
    report_dir: ReportDirOpt = Path("reports"),
) -> None:
    """Run the quality gate; exits 1 when the candidate is rejected."""
    report = evaluate(PipelineConfig.load(config), tracking_uri=tracking_uri, version=version)
    _write_gate_report(report, report_dir)
    typer.echo(report.to_markdown())
    raise typer.Exit(code=0 if report.passed else 1)


@app.command("promote")
def promote_cmd(
    approver: ApproverOpt,
    config: ConfigOpt = DEFAULT_CONFIG,
    tracking_uri: TrackingOpt = DEFAULT_TRACKING,
    version: Annotated[str | None, typer.Option(help="Defaults to the challenger.")] = None,
    segregation_of_duties: Annotated[
        bool, typer.Option(help="Reject approvals by the person who trained the model.")
    ] = False,
) -> None:
    """Promote the challenger to champion (records approver and timestamp)."""
    cfg = PipelineConfig.load(config)
    client = registry.connect(tracking_uri)
    try:
        result = promote.promote(
            client,
            cfg.model_name,
            approver=approver,
            version=version,
            require_segregation_of_duties=segregation_of_duties,
        )
    except promote.PromotionError as exc:
        typer.echo(f"promotion refused: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(
        f"{result.model_name} v{result.version} is now champion "
        f"(previous: {result.previous_version}, approved by {result.approved_by})"
    )


@app.command("rollback")
def rollback_cmd(
    approver: ApproverOpt,
    config: ConfigOpt = DEFAULT_CONFIG,
    tracking_uri: TrackingOpt = DEFAULT_TRACKING,
) -> None:
    """Point champion back at the previous champion."""
    cfg = PipelineConfig.load(config)
    try:
        result = promote.rollback(registry.connect(tracking_uri), cfg.model_name, approver=approver)
    except promote.PromotionError as exc:
        typer.echo(f"rollback refused: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"{result.model_name}: champion rolled back to v{result.version}")


@app.command("pipeline")
def pipeline_cmd(
    config: ConfigOpt = DEFAULT_CONFIG,
    tracking_uri: TrackingOpt = DEFAULT_TRACKING,
    report_dir: ReportDirOpt = Path("reports"),
    approver: Annotated[
        str | None, typer.Option(help="Promote right away (local demo only).")
    ] = None,
    github_output: Annotated[
        Path | None, typer.Option(envvar="GITHUB_OUTPUT", help="Write step outputs here.")
    ] = None,
) -> None:
    """Continuous training: train -> quality gate -> model card (-> promote)."""
    cfg = PipelineConfig.load(config)
    result = train(cfg, tracking_uri=tracking_uri)
    typer.echo(f"trained version {result.model_version}")
    report = evaluate(cfg, tracking_uri=tracking_uri, version=result.model_version)
    _write_gate_report(report, report_dir)
    typer.echo(report.to_markdown())
    _github_output(
        github_output, version=result.model_version, gate="passed" if report.passed else "failed"
    )
    if not report.passed:
        raise typer.Exit(code=1)
    client = registry.connect(tracking_uri)
    if approver:
        promote.promote(client, cfg.model_name, approver=approver, version=result.model_version)
        typer.echo(f"promoted version {result.model_version} (approved by {approver})")
    card = model_card.render(client, report)
    (report_dir / "model_card.md").write_text(card)
    mlflow.MlflowClient().log_text(result.run_id, card, "model_card.md")


@app.command("drift")
def drift_cmd(
    predictions: Annotated[Path, typer.Argument(help="JSON-lines prediction log.")],
    config: ConfigOpt = DEFAULT_CONFIG,
    tracking_uri: TrackingOpt = DEFAULT_TRACKING,
    alias: Annotated[str, typer.Option(help="Model alias whose reference is used.")] = "champion",
    report_dir: ReportDirOpt = Path("reports"),
) -> None:
    """Compare recent production inputs with the training reference.

    Exit codes: 0 stable, 2 retraining recommended (so a scheduler can trigger CT).
    """
    cfg = PipelineConfig.load(config)
    client = registry.connect(tracking_uri)
    version = client.get_model_version_by_alias(cfg.model_name, alias)
    reference = mlflow.artifacts.load_dict(f"runs:/{version.run_id}/reference/feature_stats.json")
    current = pd.read_json(predictions, lines=True)
    violations = validate_frame(current, require_target=False)
    if violations:
        typer.echo(f"warning: prediction log has contract violations: {violations}", err=True)
    report = drift.detect(
        reference,
        current[FEATURES],
        warn=cfg.drift.psi_warn,
        alert=cfg.drift.psi_alert,
        min_alerting_features=cfg.drift.min_alerting_features,
    )
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "drift_report.json").write_text(json.dumps(report.to_dict(), indent=2))
    (report_dir / "drift_report.md").write_text(report.to_markdown())
    typer.echo(report.to_markdown())
    raise typer.Exit(code=2 if report.retrain_recommended else 0)


@app.command("simulate")
def simulate_cmd(
    out: Annotated[Path, typer.Option(help="Where to write JSON-lines requests.")],
    rows: int = 2_000,
    drift_level: Annotated[float, typer.Option("--drift", min=0.0, max=1.0)] = 0.0,
    seed: int = 42,
) -> None:
    """Generate production-like requests (optionally drifted) for demos and tests."""
    frame = data.generate(rows, seed=seed, drift=drift_level)[FEATURES]
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_json(out, orient="records", lines=True)
    typer.echo(f"wrote {rows} records to {out} (drift={drift_level})")


@app.command("serve")
def serve_cmd(
    host: str = "127.0.0.1",
    port: int = 8080,
) -> None:
    """Run the scoring API (uvicorn)."""
    import uvicorn

    uvicorn.run("mlops_platform.serving.app:create_app", factory=True, host=host, port=port)
