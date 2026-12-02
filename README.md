# OKI R&D monorepo

Two independent, reproducible research projects:

| project | path | CLI |
|---|---|---|
| Learning Behavior Intelligence | [projects/learning-behavior](projects/learning-behavior/README.md) | `lb` |
| Multilingual Speech Intelligence | [projects/speech-recognition](projects/speech-recognition/README.md) | `sr` |

Shared contracts live in [`shared/`](shared/src/rnd_shared) (`rnd_shared`): annotation records +
review workflow, Cohen κ / per-label agreement, adjudication, approved-only export, dataset
manifests, deterministic JSONL IO with quarantine, HMAC pseudonyms, withdrawal/retention,
cluster bootstrap, optional MLflow logging.

## Architecture
```
raw immutable inputs ─► validate/normalize (quarantine invalid) ─► annotation tasks (Label Studio)
  ─► independent human labels ─► agreement (before adjudication) ─► adjudicated gold (approved only)
  ─► versioned dataset + manifest (DVC) ─► learner/speaker-disjoint splits ─► train ─► evaluate
  ─► metrics.json + report.md (+ MLflow if configured)
```
Infrastructure (`docker-compose.yml`, all on 127.0.0.1): PostgreSQL 16 (MLflow + Label Studio
DBs), MinIO (MLflow artifacts, DVC remotes), MLflow 2.16, Label Studio 1.13. Pipelines run
without it; it is needed only for real annotation and experiment tracking.

## Start
```bash
brew install uv ffmpeg          # or see https://docs.astral.sh/uv/ ; ffmpeg optional
make setup                      # uv sync --frozen (Python 3.11)
make test                       # offline unit tests
make demo-learning              # synthetic vertical slice
make demo-speech                # synthetic non-speech fixtures + mock ASR
cp .env.example .env            # set real values, then:
make infra-up                   # Postgres, MinIO (+buckets), MLflow :5000, Label Studio :8080
```
Other targets: `make lint`, `make format`, `make test-integration`, `make infra-down`,
`make clean-outputs`. Data versioning: [docs/dvc.md](docs/dvc.md). Progress log and decisions:
[docs/PROGRESS.md](docs/PROGRESS.md).

## Ground rules
Synthetic data and mock models verify pipelines only — never report them as findings. No real
personal data, audio, weights or secrets in Git. No production or paid external APIs. Opaque
IDs; identity mappings outside research storage; pseudonymization is not anonymization. Model
suggestions are never gold labels. See [CLAUDE.md](CLAUDE.md).
