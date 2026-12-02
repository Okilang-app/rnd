"""Annotation records, review workflow, inter-annotator agreement and adjudication.

Rules enforced here:
- model suggestions (origin="model") are never treated as gold and never exported as labels
- agreement is computed on independent human labels BEFORE adjudication
- only approved/adjudicated labels are exported
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Iterable, Sequence
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ReviewState(StrEnum):
    draft = "draft"
    submitted = "submitted"
    in_review = "in_review"
    approved = "approved"
    rejected = "rejected"
    adjudicated = "adjudicated"


EXPORTABLE_STATES = {ReviewState.approved, ReviewState.adjudicated}


class Revision(BaseModel):
    revised_at: datetime
    revised_by: str
    change: str
    previous_payload: dict[str, Any] | None = None
    previous_state: ReviewState | None = None


class AnnotationRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    annotation_id: str
    task_id: str
    source_id: str
    schema_version: str
    annotator: str = Field(description="Pseudonym only; never a name or email")
    origin: Literal["human", "model", "rule"] = "human"
    label_payload: dict[str, Any]
    confidence: float | None = Field(default=None, ge=0, le=1)
    uncertain: bool = False
    review_state: ReviewState = ReviewState.submitted
    created_at: datetime
    updated_at: datetime
    revisions: list[Revision] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self) -> AnnotationRecord:
        if "@" in self.annotator:
            raise ValueError("annotator must be a pseudonym, not an email")
        if self.updated_at < self.created_at:
            raise ValueError("updated_at before created_at")
        if self.origin != "human" and self.review_state in EXPORTABLE_STATES:
            raise ValueError("non-human suggestions cannot be approved as gold labels")
        return self

    def revise(
        self,
        by: str,
        change: str,
        *,
        payload: dict | None = None,
        state: ReviewState | None = None,
        at: datetime | None = None,
    ) -> AnnotationRecord:
        at = at or datetime.now(UTC)
        rev = Revision(
            revised_at=at,
            revised_by=by,
            change=change,
            previous_payload=self.label_payload if payload is not None else None,
            previous_state=self.review_state if state is not None else None,
        )
        return self.model_copy(
            update={
                "label_payload": payload if payload is not None else self.label_payload,
                "review_state": state if state is not None else self.review_state,
                "updated_at": at,
                "revisions": [*self.revisions, rev],
            }
        )


# ---------------------------------------------------------------- agreement


def cohen_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    """Cohen's kappa for two raters over the same items. Returns nan for empty input,
    1.0 when both raters use a single identical category (no variance)."""
    if len(a) != len(b):
        raise ValueError("rater sequences differ in length")
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb.get(k, 0) for k in ca) / (n * n)
    if pe == 1.0:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1 - pe)


def per_label_agreement(
    a: Sequence[Iterable[str]], b: Sequence[Iterable[str]], labels: Iterable[str]
) -> dict[str, dict[str, float]]:
    """Multilabel agreement: per label, binary kappa + positive specific agreement."""
    sa = [set(x) for x in a]
    sb = [set(x) for x in b]
    out: dict[str, dict[str, float]] = {}
    for lab in labels:
        ya = [lab in s for s in sa]
        yb = [lab in s for s in sb]
        both = sum(x and y for x, y in zip(ya, yb, strict=True))
        pos = sum(ya) + sum(yb)
        out[lab] = {
            "n_items": float(len(ya)),
            "prevalence_a": sum(ya) / len(ya) if ya else float("nan"),
            "prevalence_b": sum(yb) / len(yb) if yb else float("nan"),
            "kappa": cohen_kappa(ya, yb),
            "positive_agreement": (2 * both / pos) if pos else float("nan"),
        }
    return out


def paired_human_labels(
    records: Iterable[AnnotationRecord], extract: Callable[[dict], Any]
) -> tuple[list[str], list[Any], list[Any]]:
    """For tasks with >=2 independent human annotations, return (task_ids, first, second),
    ordered by annotator pseudonym for determinism."""
    by_task: dict[str, dict[str, AnnotationRecord]] = defaultdict(dict)
    for r in records:
        if r.origin == "human" and r.review_state != ReviewState.rejected:
            by_task[r.task_id].setdefault(r.annotator, r)
    tids, first, second = [], [], []
    for tid in sorted(by_task):
        anns = by_task[tid]
        if len(anns) < 2:
            continue
        k1, k2 = sorted(anns)[:2]
        tids.append(tid)
        first.append(extract(anns[k1].label_payload))
        second.append(extract(anns[k2].label_payload))
    return tids, first, second


# ---------------------------------------------------------------- adjudication


class AdjudicationOutcome(BaseModel):
    gold: list[AnnotationRecord]
    needs_review: list[str]
    single_annotated: list[str]


def adjudicate(
    records: Iterable[AnnotationRecord],
    key: Callable[[dict], Hashable],
    decisions: dict[str, dict] | None = None,
    adjudicator: str = "adjudicator",
    at: datetime | None = None,
) -> AdjudicationOutcome:
    """Combine independent human annotations into gold labels.

    - all human annotators agree (by `key`) -> gold with state=adjudicated
    - disagreement -> needs_review unless `decisions[task_id]` supplies the reviewer payload
    - single annotation: only becomes gold if its state is already `approved`
    """
    at = at or datetime.now(UTC)
    decisions = decisions or {}
    by_task: dict[str, list[AnnotationRecord]] = defaultdict(list)
    for r in records:
        if r.origin == "human" and r.review_state != ReviewState.rejected:
            by_task[r.task_id].append(r)
    gold, review, single = [], [], []
    for tid in sorted(by_task):
        anns = sorted(by_task[tid], key=lambda r: (r.annotator, r.annotation_id))
        base = anns[0]
        if tid in decisions:
            payload = decisions[tid]
            change = "reviewer decision"
        elif len(anns) == 1:
            if base.review_state == ReviewState.approved:
                gold.append(base)
            else:
                single.append(tid)
            continue
        elif len({key(a.label_payload) for a in anns}) == 1:
            payload = base.label_payload
            change = f"unanimous agreement of {len(anns)} annotators"
        else:
            review.append(tid)
            continue
        gold.append(
            AnnotationRecord(
                annotation_id=f"gold-{tid}",
                task_id=tid,
                source_id=base.source_id,
                schema_version=base.schema_version,
                annotator=adjudicator,
                origin="human",
                label_payload=payload,
                uncertain=any(a.uncertain for a in anns),
                review_state=ReviewState.adjudicated,
                created_at=at,
                updated_at=at,
                revisions=[
                    Revision(
                        revised_at=at,
                        revised_by=adjudicator,
                        change=f"{change}; sources={[a.annotation_id for a in anns]}",
                    )
                ],
            )
        )
    return AdjudicationOutcome(gold=gold, needs_review=review, single_annotated=single)


def export_approved(records: Iterable[AnnotationRecord]) -> list[AnnotationRecord]:
    """Approved human labels only. Model/rule suggestions are never exported as labels."""
    return sorted(
        (r for r in records if r.origin == "human" and r.review_state in EXPORTABLE_STATES),
        key=lambda r: (r.task_id, r.annotation_id),
    )
