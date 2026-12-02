"""Versioned data contracts for learning behavior data.

Mastery/knowledge is a latent model estimate, never an observed field. No psychological traits.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = "lb-1.0.0"
TAXONOMY_VERSION = "lb-taxonomy-1.0.0"

OPAQUE_ID = r"^[A-Za-z0-9][A-Za-z0-9_\-]{1,63}$"


class Skill(StrEnum):
    vocabulary = "vocabulary"
    grammar = "grammar"
    listening = "listening"
    reading = "reading"
    speaking = "speaking"


class ErrorCategory(StrEnum):
    lexical_selection = "lexical_selection"
    morphology = "morphology"
    syntax = "syntax"
    spelling = "spelling"
    comprehension = "comprehension"
    other = "other"
    unknown = "unknown"


class ObservableBehavior(StrEnum):
    independent_correct = "independent_correct"
    hint_assisted = "hint_assisted"
    repeated_attempt = "repeated_attempt"
    skipped = "skipped"
    incomplete = "incomplete"


class ExerciseType(StrEnum):
    multiple_choice = "multiple_choice"
    fill_blank = "fill_blank"
    translation = "translation"
    listening_choice = "listening_choice"
    speaking_prompt = "speaking_prompt"


class EventType(StrEnum):
    attempt = "attempt"
    skip = "skip"
    abandon = "abandon"


CEFR = Literal["A1", "A2", "B1", "B2", "C1", "C2"]


def _check_skill_id(s: str) -> str:
    root = s.split(".", 1)[0]
    if root not in Skill.__members__:
        raise ValueError(f"unknown skill root '{root}' (subskills: '<skill>.<subskill>')")
    return s


def _utc(v: datetime) -> datetime:
    if v.tzinfo is None:
        raise ValueError("timestamp must be timezone-aware UTC")
    if v.utcoffset() != UTC.utcoffset(None):
        raise ValueError("timestamp must be UTC")
    return v


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Learner(_Strict):
    """No names, emails or free-text identity fields (extra fields are rejected)."""

    learner_id: str = Field(pattern=OPAQUE_ID)
    consent_ref: str | None = None
    target_language: str | None = None
    self_reported_proficiency: CEFR | None = None
    synthetic: bool = False


class Exercise(_Strict):
    exercise_id: str = Field(pattern=OPAQUE_ID)
    content_version: str
    target_language: str
    skill_ids: list[str] = Field(min_length=1)
    exercise_type: ExerciseType
    difficulty: float = Field(ge=0, le=1)
    expected_answer: str | None = None
    prompt: str | None = None

    @field_validator("skill_ids")
    @classmethod
    def _skills(cls, v: list[str]) -> list[str]:
        return [_check_skill_id(s) for s in v]

    @property
    def primary_skill(self) -> str:
        return self.skill_ids[0].split(".", 1)[0]


class Interaction(_Strict):
    event_id: str = Field(pattern=OPAQUE_ID)
    learner_id: str = Field(pattern=OPAQUE_ID)
    session_id: str = Field(pattern=OPAQUE_ID)
    exercise_id: str = Field(pattern=OPAQUE_ID)
    event_type: EventType
    timestamp_utc: datetime
    attempt_index: int = Field(ge=1, le=20)
    response_time_ms: int | None = Field(default=None, ge=0, le=3_600_000)
    hint_count: int = Field(ge=0, le=10)
    correctness: bool | None = None
    response: str | None = Field(default=None, max_length=500)
    source_version: str

    @field_validator("timestamp_utc")
    @classmethod
    def _ts(cls, v: datetime) -> datetime:
        return _utc(v)

    @model_validator(mode="after")
    def _consistency(self) -> Interaction:
        if self.event_type != EventType.attempt and self.correctness is not None:
            raise ValueError("only attempt events can carry correctness")
        return self


class InteractionAnnotation(_Strict):
    """Label payload for one interaction (stored inside rnd_shared AnnotationRecord)."""

    skill_ids: list[str] = Field(default_factory=list)
    error_categories: list[ErrorCategory] = Field(default_factory=list)
    observable_behavior: ObservableBehavior | None = None
    evidence: str = Field(default="", max_length=1000)
    uncertainty: Literal["confident", "uncertain", "insufficient_evidence"] = "confident"
    taxonomy_version: str = TAXONOMY_VERSION

    @field_validator("skill_ids")
    @classmethod
    def _skills(cls, v: list[str]) -> list[str]:
        return [_check_skill_id(s) for s in v]

    @model_validator(mode="after")
    def _check(self) -> InteractionAnnotation:
        if self.uncertainty != "insufficient_evidence" and self.observable_behavior is None:
            raise ValueError("observable_behavior required unless insufficient_evidence")
        return self


class DelayedRecall(_Strict):
    recall_id: str = Field(pattern=OPAQUE_ID)
    learner_id: str = Field(pattern=OPAQUE_ID)
    skill_id: str
    assessment_time: datetime
    interval_since_practice_hours: float = Field(gt=0, le=24 * 365)
    outcome: bool
    source_version: str

    @field_validator("assessment_time")
    @classmethod
    def _ts(cls, v: datetime) -> datetime:
        return _utc(v)

    @field_validator("skill_id")
    @classmethod
    def _skill(cls, v: str) -> str:
        return _check_skill_id(v)
