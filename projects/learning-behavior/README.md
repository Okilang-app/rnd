# Learning Behavior Intelligence

Research pipeline for learner interaction data: validated contracts → annotation (Label Studio)
→ versioned leakage-safe datasets → knowledge-tracing baselines → evaluation → recommendation
prototype. **All bundled data is synthetic; metrics from it are pipeline checks, not findings.**

## Research questions
1. Does sequential interaction history improve next-response correctness prediction over simple
   accuracy baselines?
2. Which observable signals predict delayed recall and recurring errors?
3. Does skill-aware scheduling improve retention vs. a fixed schedule? (needs the A/B study in
   [docs/ab_study_design.md](docs/ab_study_design.md); not answerable offline)

## Quickstart (CPU, offline)
```bash
make setup                 # from repo root
uv run lb demo             # whole slice, ~10 s compute
# or step by step:
uv run lb generate --inject-invalid          # 120 learners × 100 events, seeded, synthetic
uv run lb ingest                             # validate / dedupe / quarantine -> parquet
uv run lb export-tasks --n 200 --simulate-annotators data/interim/annotation/label_studio_export.json
uv run lb import-labels --allow-dev-secret   # agreement, adjudication, gold export
uv run lb build-dataset --created-at 2026-01-01T00:00:00+00:00
uv run lb train                              # metrics.json + report.md
uv run lb evaluate                           # print report
uv run lb recommend --learner L00002
```
Outputs (git-ignored): `data/raw|interim|processed|quarantine`, `experiments/runs/baseline/`.
For real annotation drop `--simulate-annotators`, annotate in Label Studio
(`infrastructure/label-studio/learning_behavior.xml`), export JSON and run
`lb import-labels --export <file>` with `RND_PSEUDONYM_SECRET` set.

## Data contracts (`src/learning_behavior/schemas.py`, schema `lb-1.0.0`)
| record | fields |
|---|---|
| Learner | learner_id (opaque), consent_ref?, target_language?, self_reported_proficiency? (CEFR), synthetic. Extra fields rejected → no names/emails |
| Exercise | exercise_id, content_version, target_language, skill_ids (`skill` or `skill.subskill`), exercise_type, difficulty∈[0,1], expected_answer?, prompt? |
| Interaction | event_id, learner_id, session_id, exercise_id, event_type (attempt/skip/abandon), timestamp_utc (tz-aware UTC), attempt_index≥1, response_time_ms? (0–1h), hint_count, correctness? (only for attempts), response? (sanitized, ≤500 chars), source_version |
| InteractionAnnotation (payload) | skill_ids, error_categories[], observable_behavior, evidence, uncertainty (confident/uncertain/insufficient_evidence), taxonomy_version |
| DelayedRecall | recall_id, learner_id, skill_id, assessment_time, interval_since_practice_hours, outcome |

Ingestion checks: schema/ranges, UTC timestamps, exact duplicates (dropped, idempotent),
conflicting duplicate IDs, foreign keys (learner, exercise), missingness report. Invalid rows go
to `data/quarantine/*.quarantine.jsonl` with a reason. Annotation records use the shared
`AnnotationRecord` (task/source id, schema version, annotator pseudonym, payload, uncertainty,
review state, timestamps, revision history).

Example interaction:
```json
{"event_id":"e0000000012","learner_id":"L00000","session_id":"L00000-s001","exercise_id":"ex0042",
 "event_type":"attempt","timestamp_utc":"2026-01-06T09:14:02+00:00","attempt_index":2,
 "response_time_ms":9120,"hint_count":1,"correctness":false,
 "response":"[synthetic wrong answer 12]","source_version":"synthetic-v1"}
```

## Annotation
Guidelines with examples/counterexamples: [docs/annotation_guidelines.md](docs/annotation_guidelines.md).
Objective behavior comes from deterministic rules (`annotation.rule_behavior`) and is shown to
annotators only as a Label Studio *prediction*; pedagogical error categories are human labels.
Agreement (Cohen κ for behavior, per-label κ + positive agreement for multilabel errors) is
computed **before** adjudication; disagreements go to `needs_review.jsonl`; reviewer decisions
are applied with `lb import-labels --decisions decisions.json`; only approved/adjudicated human
labels are exported to `gold.jsonl`.

## Methodology
- **Features** (`features.py`): prior attempts/accuracy (global + skill, smoothed), recent skill
  accuracy, prior hint rate, log time gaps, attempt index, difficulty, skill one-hot. Strictly
  past events only; current hints/response time/outcome excluded. Tested by tampering with
  future events (`tests/test_features_splits.py`).
- **Splits**: learner-disjoint 70/15/15 by `sha256(seed:learner_id)`; returning-learner
  evaluation = chronological 80/20 within training learners (`chrono_test`). Scaler fitted on
  training rows only (sklearn pipeline).
- **Models**: global frequency, skill frequency, logistic regression, BKT (per-skill grid-search
  MLE); optional DKT (`uv sync --extra dkt`, `lb train --models ...,dkt`) — not run by default.
- **Metrics**: ROC-AUC, PR-AUC, log loss, Brier, ECE + reliability bins, n, positive rate,
  learner-level cluster-bootstrap 95% CIs.
- **Retention**: exponential forgetting (global τ, MLE) vs half-life regression
  (Settles & Meeder 2016) on delayed-recall assessments of test learners.
- **Recommendation**: rank skills by `0.6·(1−BKT mastery) + 0.4·(1−predicted recall)`, with
  per-skill explanations. Heuristic; no causal claim.

## Limitations
Synthetic generator follows a BKT-like process, so BKT is favoured by construction. Mastery is
a latent estimate. Simulated annotators make agreement numbers meaningless. Recommendation
benefit is untested. DKT path unexecuted (PyTorch not installed by default).

## Troubleshooting
- `RND_PSEUDONYM_SECRET not set` → set it in `.env` (real data) or pass `--allow-dev-secret` (synthetic only).
- `missing learners.jsonl|csv` → run `lb generate` or point `--raw` to your export dir.
- `DKT needs PyTorch` → `uv sync --extra dkt`.
