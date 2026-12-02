# CLAUDE.md — OKI R&D monorepo

Research code, not production. Priorities: dataset quality, measurable experiments, runnable local
pipelines. Never claim results that were not measured; synthetic runs are pipeline checks only.

## Commands
- `make setup` (uv sync --frozen) · `make lint` · `make test` · `make demo-learning` · `make demo-speech`
- CLIs: `uv run lb --help`, `uv run sr --help`
- Integration (opt-in): `make infra-up` then `make test-integration`

## Rules
- Python 3.11, uv workspace (`shared`, `projects/*`). Keep deps scoped per package; heavy ML optional extras.
- No secrets, raw personal data, audio, model weights or datasets in Git (DVC + MinIO instead).
- Opaque IDs only; identity mappings outside research storage; pseudonymization ≠ anonymization.
- No calls to OKI production or paid external APIs; no network in unit tests; model downloads explicit.
- Model/rule suggestions are never gold labels. Agreement is computed before adjudication.
- Features must use strictly-past information; splits are learner-/speaker-disjoint.
- Record decisions, commands and limitations in `docs/PROGRESS.md`.
