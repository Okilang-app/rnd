"""Speech data contracts. Transcription (what was said) is separate from pronunciation
assessment (how it was said). Never infer identity or demographics from voice."""

from __future__ import annotations

import unicodedata
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = "sr-1.0.0"
OPAQUE_ID = r"^[A-Za-z0-9][A-Za-z0-9_\-]{1,63}$"

# Licenses accepted for research storage. Extend only after legal review.
ALLOWED_LICENSES = {
    "CC0-1.0",
    "CC-BY-4.0",
    "CC-BY-SA-4.0",
    "internal-consented",
    "synthetic-test-fixture",
}


class Language(StrEnum):
    kk = "kk"
    en = "en"
    ru = "ru"
    kk_ru = "kk-ru"  # code-switched segment


class RecordingCondition(StrEnum):
    studio = "studio"
    quiet_room = "quiet_room"
    noisy = "noisy"
    telephone = "telephone"
    unknown = "unknown"


class SpeakingStyle(StrEnum):
    scripted = "scripted"
    spontaneous = "spontaneous"


def _text_ok(v: str | None) -> str | None:
    if v is None:
        return v
    if "�" in v:
        raise ValueError("transcript contains U+FFFD (encoding damage)")
    if unicodedata.normalize("NFC", v) != v:
        raise ValueError("transcript must be NFC-normalized")
    return v


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Recording(_Strict):
    recording_id: str = Field(pattern=OPAQUE_ID)
    speaker_id: str = Field(pattern=OPAQUE_ID, description="opaque; mapping kept outside")
    language: Language
    native_language_self_reported: str | None = None
    consent_ref: str | None = None
    source: str
    license: str
    audio_uri: str
    checksum_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    sample_rate: int = Field(ge=8000, le=192000)
    duration_ms: int = Field(gt=0, le=3 * 3600 * 1000)
    recording_condition: RecordingCondition = RecordingCondition.unknown
    speaking_style: SpeakingStyle = SpeakingStyle.scripted
    prompt_text: str | None = None
    synthetic: bool = False

    @field_validator("license")
    @classmethod
    def _lic(cls, v: str) -> str:
        if v not in ALLOWED_LICENSES:
            raise ValueError(f"license '{v}' not in allowlist {sorted(ALLOWED_LICENSES)}")
        return v

    @field_validator("prompt_text")
    @classmethod
    def _pt(cls, v):
        return _text_ok(v)


class WordTimestamp(_Strict):
    word: str
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)


class Segment(_Strict):
    segment_id: str = Field(pattern=OPAQUE_ID)
    recording_id: str = Field(pattern=OPAQUE_ID)
    start_ms: int = Field(ge=0)
    end_ms: int = Field(gt=0)
    language: Language
    verbatim_transcript: str = Field(
        description="what was actually said incl. [hes] [noise] [unclear] and partial words-"
    )
    normalized_transcript: str | None = None
    word_timestamps: list[WordTimestamp] = Field(default_factory=list)
    quality_flags: list[
        Literal[
            "overlap_speech",
            "clipping",
            "low_volume",
            "background_noise",
            "truncated",
            "unintelligible",
        ]
    ] = Field(default_factory=list)

    @field_validator("verbatim_transcript", "normalized_transcript")
    @classmethod
    def _t(cls, v):
        return _text_ok(v)

    @model_validator(mode="after")
    def _bounds(self) -> Segment:
        if self.end_ms <= self.start_ms:
            raise ValueError("end_ms must be > start_ms")
        for w in self.word_timestamps:
            if not (self.start_ms <= w.start_ms <= w.end_ms <= self.end_ms):
                raise ValueError(f"word timestamp outside segment: {w.word}")
        return self


class PhonemeError(StrEnum):
    correct = "correct"
    substitution = "substitution"
    deletion = "deletion"
    insertion = "insertion"
    acceptable_variant = "acceptable_variant"
    uncertain = "uncertain"


class PhonemeItem(_Strict):
    expected: str | None
    observed: str | None
    start_ms: int | None = None
    end_ms: int | None = None
    label: PhonemeError


class PhoneticAnnotation(_Strict):
    """EXPERIMENTAL: requires trained linguistic review before use as gold."""

    segment_id: str
    lexicon_version: str
    expected_phonemes: list[str]
    observed_phonemes: list[str]
    items: list[PhonemeItem]
    evidence: str = ""
    reviewer: str | None = None


class FluencyAnnotation(_Strict):
    segment_id: str
    pauses_ms: list[int] = Field(default_factory=list)
    repetitions: int = Field(default=0, ge=0)
    hesitations: int = Field(default=0, ge=0)
    rubric_scores: dict[str, float] | None = None
