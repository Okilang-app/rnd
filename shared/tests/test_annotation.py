from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from rnd_shared.annotation import (
    AnnotationRecord,
    ReviewState,
    adjudicate,
    cohen_kappa,
    export_approved,
    paired_human_labels,
    per_label_agreement,
)

T = datetime(2026, 1, 1, tzinfo=UTC)


def rec(task, ann, label, origin="human", state=ReviewState.submitted):
    return AnnotationRecord(
        annotation_id=f"{task}-{ann}",
        task_id=task,
        source_id=f"src-{task}",
        schema_version="t-1",
        annotator=ann,
        origin=origin,
        label_payload={"y": label},
        review_state=state,
        created_at=T,
        updated_at=T,
    )


def test_kappa_known_values():
    assert cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    # po=0.8, pe=0.5 -> 0.6
    a = ["y"] * 5 + ["n"] * 5
    b = ["y", "y", "y", "y", "n", "n", "n", "n", "n", "y"]
    assert cohen_kappa(a, b) == pytest.approx(0.6)
    assert cohen_kappa(["a", "a"], ["a", "a"]) == 1.0


def test_per_label_agreement():
    out = per_label_agreement([{"x"}, {"x", "y"}, set()], [{"x"}, {"x"}, {"y"}], ["x", "y"])
    assert out["x"]["kappa"] == 1.0
    assert out["y"]["positive_agreement"] == 0.0


def test_email_rejected_and_model_never_gold():
    with pytest.raises(ValidationError):
        rec("t", "someone@example.com", 1)
    with pytest.raises(ValidationError):
        rec("t", "model-v1", 1, origin="model", state=ReviewState.approved)


def test_adjudication_and_export_approved_only():
    rs = [
        rec("t1", "a1", 1),
        rec("t1", "a2", 1),  # agree
        rec("t2", "a1", 1),
        rec("t2", "a2", 0),  # disagree
        rec("t3", "a1", 0),  # single, not approved
        rec("t4", "a1", 0, state=ReviewState.approved),
        rec("t1", "m", 0, origin="model"),  # model suggestion ignored
    ]
    tids, f, s = paired_human_labels(rs, lambda p: p["y"])
    assert tids == ["t1", "t2"] and f == [1, 1] and s == [1, 0]
    out = adjudicate(rs, key=lambda p: p["y"], at=T)
    assert out.needs_review == ["t2"] and out.single_annotated == ["t3"]
    out2 = adjudicate(rs, key=lambda p: p["y"], decisions={"t2": {"y": 0}}, at=T)
    gold = {g.task_id: g.label_payload["y"] for g in export_approved(out2.gold)}
    assert gold == {"t1": 1, "t2": 0, "t4": 0}


def test_revision_history():
    r = rec("t", "a", 1).revise("rev1", "fix", payload={"y": 0}, state=ReviewState.approved, at=T)
    assert r.label_payload == {"y": 0} and r.revisions[0].previous_payload == {"y": 1}
