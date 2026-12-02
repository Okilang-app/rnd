from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from learning_behavior.ingest import ingest_dir
from learning_behavior.schemas import Exercise, InteractionAnnotation, Learner


def test_fixture_size_and_validation(pipeline):
    s = pipeline["summary"]
    assert s["learners"]["valid"] >= 100
    assert s["interactions"]["valid"] >= 10_000
    assert s["interactions"]["quarantined"] == 6  # every injected invalid row is quarantined


def test_ingest_idempotent(pipeline, tmp_path):
    ingest_dir(pipeline["raw"], tmp_path / "a", tmp_path / "qa")
    for name in ("interactions", "learners"):
        assert (tmp_path / "a" / f"{name}.parquet").read_bytes() == (
            pipeline["ingested"] / f"{name}.parquet"
        ).read_bytes()


def test_no_identity_fields():
    with pytest.raises(ValidationError):
        Learner(learner_id="L1x", name="Alice")  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        Learner(learner_id="alice@example.com")


def test_skill_taxonomy_and_subskills():
    Exercise(
        exercise_id="ex1",
        content_version="c",
        target_language="en",
        skill_ids=["grammar.past_tense"],
        exercise_type="fill_blank",
        difficulty=0.5,
    )
    with pytest.raises(ValidationError):
        Exercise(
            exercise_id="ex1",
            content_version="c",
            target_language="en",
            skill_ids=["personality.grit"],
            exercise_type="fill_blank",
            difficulty=0.5,
        )


def test_annotation_payload_rules():
    InteractionAnnotation(uncertainty="insufficient_evidence")
    with pytest.raises(ValidationError):
        InteractionAnnotation(uncertainty="confident")
    a = InteractionAnnotation(
        observable_behavior="repeated_attempt", error_categories=["morphology", "spelling"]
    )
    assert len(a.error_categories) == 2


def test_timestamp_must_be_utc():
    from learning_behavior.schemas import DelayedRecall

    with pytest.raises(ValidationError):
        DelayedRecall(
            recall_id="r1",
            learner_id="L1",
            skill_id="grammar",
            assessment_time=datetime(2026, 1, 1),
            interval_since_practice_hours=1,
            outcome=True,
            source_version="x",
        )
    DelayedRecall(
        recall_id="r1",
        learner_id="L1",
        skill_id="grammar",
        assessment_time=datetime(2026, 1, 1, tzinfo=UTC),
        interval_since_practice_hours=1,
        outcome=True,
        source_version="x",
    )
