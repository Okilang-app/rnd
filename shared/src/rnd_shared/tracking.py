"""Optional MLflow tracking. No-op unless MLFLOW_TRACKING_URI is set and mlflow is installed."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


def log_run(
    experiment: str,
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    artifacts: list[Path] | None = None,
) -> bool:
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        return False
    try:
        import mlflow  # type: ignore
    except ImportError:
        return False
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({k: str(v)[:250] for k, v in params.items()})
        mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v == v})
        for a in artifacts or []:
            mlflow.log_artifact(str(a))
    return True
