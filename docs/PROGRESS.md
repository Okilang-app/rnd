# Progress log

## 2026-12-02 — Phases 1–6 (initial implementation)

Starting state: empty Git repo (branch `develop`, no commits). Toolchain: Python 3.11
(Homebrew), uv 0.13.12 (installed via Homebrew during this session), FFmpeg present, Docker 29.

### Decisions
- **uv workspace** with three packages (`rnd-shared`, `learning-behavior`, `speech-recognition`);
  root is a virtual project. Heavy deps are extras: `learning-behavior[dkt]` (torch),
  `speech-recognition[whisper]` (faster-whisper), `rnd-shared[tracking]` (mlflow).
- **pandas + pyarrow** for tables/Parquet; Polars not added (no need yet, one less dependency).
- **Label Studio integration via plain JSON + REST** (no SDK dependency). Rule/ASR suggestions
  imported as `predictions` → `origin="model"`, which the `AnnotationRecord` validator forbids
  from ever being approved.
- **Annotator identity**: Label Studio `completed_by` is HMAC-pseudonymized at import
  (`RND_PSEUDONYM_SECRET`); `--allow-dev-secret` only for synthetic demos.
- **Splits**: hash-based (seeded) learner/speaker-disjoint assignment → stable when data grows;
  speech duplicates by checksum are union-found with speakers so they cannot straddle splits.
- **BKT** fitted by vectorized grid search (CPU, ~1 s) rather than EM — simple, deterministic.
- **Faster-whisper** chosen for the local Whisper baseline (CPU int8 friendly);
  `local_files_only` unless `--allow-download`.
- **Speech fine-tuning** (`sr train`) intentionally not implemented: prints prerequisites. A
  measured baseline on licensed speech must come first.
- **DVC** documented ([dvc.md](dvc.md)) but not initialised (not installed; avoids adding it
  to the lockfile/CI).
- Docker images pinned (postgres 16.4, MinIO 2024-08-17, mc, Label Studio 1.13.1, MLflow 2.16.2
  custom image with psycopg2 + boto3); all ports bound to 127.0.0.1.

### Commands run
```bash
brew install uv
uv sync
uv run lb demo          # 120 learners, 12,000 events, 6 injected invalid rows quarantined
uv run sr demo          # 99 valid recordings, 6 invalid quarantined; 4 invalid segments quarantined
uv run ruff check . && uv run ruff format --check .
uv run pytest -q        # 39 passed, 1 deselected (integration)
docker compose --env-file .env.example config -q
```

### Results (SYNTHETIC — pipeline checks only, not findings)
Learning behavior, test learners (n≈1,745 graded events, 18 learners), ROC-AUC:
global 0.50, skill frequency 0.52, logistic regression 0.79, BKT 0.79. Delayed recall AUC:
exponential 0.69, HLR 0.72. The generator is BKT-like, so these numbers only show the pipeline
works end-to-end; they say nothing about real learners.

Speech: mock ASR on tone fixtures yields WER numbers by construction (seeded perturbation);
they are meaningless as ASR performance and the report says so.

### Not executed / unresolved
- `make infra-up` and the Label Studio integration test (`pytest -m integration`) — not run
  (would pull ~2 GB of images; needs `.env` + an API token). `docker compose config` validated.
- Real Whisper baseline (`sr evaluate --asr whisper`) — no licensed speech corpus or model
  weights available; path is implemented but unexecuted.
- DKT (`lb train --models ...,dkt`) — PyTorch not installed; code present, untested.
- MLflow logging is exercised only as a no-op (no tracking server running).
- Pronunciation scoring is a prototype with illustrative variant pairs; needs expert lexicon.
- Speech LS export parsing assumes region results share `id` (Label Studio default).

### Next research steps
1. Run infra + integration test; pilot Label Studio with 2 annotators on 200 interactions.
2. Obtain consented/licensed kk + non-native en speech (with consent scope covering training)
   and run the Whisper baseline.
3. Replace synthetic learning data with a de-identified OKI export (requires authorization).
4. Implement XLS-R CTC fine-tuning; run active-learning budget curves.
