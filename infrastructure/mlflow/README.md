# MLflow

Tracking backend: PostgreSQL database `mlflow`. Artifacts: MinIO bucket `mlflow-artifacts`
(proxied through the MLflow server via `--serve-artifacts`, so clients need no S3 creds).

Experiments are separated per project: `learning-behavior`, `speech-recognition`.
Logging is a no-op unless `MLFLOW_TRACKING_URI` is set **and** `mlflow` is installed
(`uv sync --extra tracking` in `shared`, or `uv pip install mlflow`).

```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
uv run lb train
```
