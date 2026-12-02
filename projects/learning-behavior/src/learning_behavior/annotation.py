"""Label Studio task generation, label import, adjudication and gold export.

Deterministic rule outputs are attached as Label Studio *predictions* (model suggestions)
and are never stored as human gold labels.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import ValidationError

from rnd_shared.annotation import AnnotationRecord, ReviewState
from rnd_shared.labelstudio import (
    annotator_pseudonym,
    make_task,
    parse_time,
    results_by_name,
)
from rnd_shared.privacy import Pseudonymizer

from .schemas import SCHEMA_VERSION, ErrorCategory, InteractionAnnotation, ObservableBehavior

RULE_VERSION = "lb-rules-1.0.0"
CONFIG_PATH = (
    Path(__file__).resolve().parents[4] / "infrastructure/label-studio/learning_behavior.xml"
)


def rule_behavior(row: dict) -> ObservableBehavior:
    """Deterministic objective behavior from logged fields (no pedagogical judgement)."""
    if row["event_type"] == "skip":
        return ObservableBehavior.skipped
    if row["correctness"] is None or pd.isna(row["correctness"]):
        return ObservableBehavior.incomplete
    if int(row["attempt_index"]) > 1:
        return ObservableBehavior.repeated_attempt
    if int(row["hint_count"]) > 0:
        return (
            ObservableBehavior.hint_assisted
            if row["correctness"]
            else ObservableBehavior.incomplete
        )
    return (
        ObservableBehavior.independent_correct
        if row["correctness"]
        else ObservableBehavior.incomplete
    )


def select_for_annotation(interactions: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Sample ambiguous cases (incorrect attempts with a response) for human review."""
    cand = interactions[
        (interactions["event_type"] == "attempt")
        & (interactions["correctness"] == False)  # noqa: E712
        & interactions["response"].notna()
    ]
    return cand.sample(n=min(n, len(cand)), random_state=seed).sort_values("event_id")


def build_tasks(sample: pd.DataFrame, exercises: pd.DataFrame) -> list[dict]:
    ex = exercises.set_index("exercise_id")
    tasks = []
    for row in sample.to_dict("records"):
        e = ex.loc[row["exercise_id"]]
        beh = rule_behavior(row)
        data = {
            "interaction_id": row["event_id"],
            "exercise_id": row["exercise_id"],
            "skill_ids": ", ".join(e["skill_ids"]),
            "prompt": e["prompt"] or "",
            "expected_answer": e["expected_answer"] or "",
            "response": row["response"] or "",
            "correctness": str(row["correctness"]),
            "attempt_index": int(row["attempt_index"]),
            "hint_count": int(row["hint_count"]),
        }
        pred = {
            "model_version": RULE_VERSION,
            "result": [
                {
                    "from_name": "behavior",
                    "to_name": "response",
                    "type": "choices",
                    "value": {"choices": [beh.value]},
                }
            ],
        }
        tasks.append(make_task(f"lb-{row['event_id']}", data, predictions=[pred]))
    return tasks


def simulate_annotator_export(
    tasks: list[dict], n_annotators: int = 2, seed: int = 0, noise: float = 0.15
) -> list[dict]:
    """SYNTHETIC: fake a Label Studio JSON export from simulated annotators, to exercise the
    round-trip. Never use for research conclusions."""
    rng = np.random.default_rng(seed)
    errs = [e.value for e in ErrorCategory]
    out = []
    for ti, t in enumerate(tasks):
        true_err = errs[(ti * 7) % 5]
        anns = []
        for a in range(n_annotators):
            err = true_err if rng.random() > noise else errs[int(rng.integers(len(errs)))]
            beh = t["predictions"][0]["result"][0]["value"]["choices"][0]
            if rng.random() < noise / 2:
                beh = [b.value for b in ObservableBehavior][int(rng.integers(5))]
            result = [
                {
                    "from_name": "behavior",
                    "to_name": "response",
                    "type": "choices",
                    "value": {"choices": [beh]},
                },
                {
                    "from_name": "errors",
                    "to_name": "response",
                    "type": "choices",
                    "value": {"choices": [err]},
                },
                {
                    "from_name": "skills",
                    "to_name": "response",
                    "type": "choices",
                    "value": {"choices": [t["data"]["skill_ids"].split(".")[0]]},
                },
                {
                    "from_name": "evidence",
                    "to_name": "response",
                    "type": "textarea",
                    "value": {"text": [f"simulated evidence by annotator {a}"]},
                },
                {
                    "from_name": "uncertainty",
                    "to_name": "response",
                    "type": "choices",
                    "value": {"choices": ["uncertain" if rng.random() < 0.1 else "confident"]},
                },
            ]
            anns.append(
                {
                    "id": ti * 10 + a,
                    "completed_by": 1000 + a,
                    "result": result,
                    "was_cancelled": False,
                    "created_at": "2026-02-01T10:00:00Z",
                    "updated_at": "2026-02-01T10:05:00Z",
                }
            )
        out.append({**t, "id": ti + 1, "annotations": anns})
    return out


def _payload_from_result(result: list[dict]) -> dict:
    by = results_by_name(result)

    def choices(name):
        return [c for item in by.get(name, []) for c in item["value"].get("choices", [])]

    def text(name):
        return " ".join(t for item in by.get(name, []) for t in item["value"].get("text", []))

    beh = choices("behavior")
    unc = choices("uncertainty")
    return {
        "skill_ids": choices("skills"),
        "error_categories": choices("errors"),
        "observable_behavior": beh[0] if beh else None,
        "evidence": text("evidence"),
        "uncertainty": unc[0] if unc else "confident",
    }


def import_export(
    export: list[dict], pseudo: Pseudonymizer
) -> tuple[list[AnnotationRecord], list[dict]]:
    """Parse a Label Studio JSON export into AnnotationRecords. Invalid -> quarantine.
    Human annotations and model predictions are kept in separate origin buckets."""
    records, quarantine = [], []
    for task in export:
        tid = task["data"]["task_id"]
        src = task["data"]["interaction_id"]
        for kind, items in (
            ("human", task.get("annotations", [])),
            ("model", task.get("predictions", [])),
        ):
            for ann in items:
                if ann.get("was_cancelled"):
                    continue
                try:
                    payload = InteractionAnnotation.model_validate(
                        _payload_from_result(ann["result"])
                    ).model_dump(mode="json")
                    created = parse_time(ann.get("created_at"))
                    who = (
                        annotator_pseudonym(ann.get("completed_by"), pseudo)
                        if kind == "human"
                        else ann.get("model_version", "model")
                    )
                    records.append(
                        AnnotationRecord(
                            annotation_id=f"{tid}:{kind}:{ann.get('id', who)}",
                            task_id=tid,
                            source_id=src,
                            schema_version=SCHEMA_VERSION,
                            annotator=who,
                            origin=kind,
                            label_payload=payload,
                            uncertain=payload["uncertainty"] != "confident",
                            review_state=ReviewState.submitted,
                            created_at=created,
                            updated_at=max(created, parse_time(ann.get("updated_at"))),
                        )
                    )
                except (ValidationError, KeyError, ValueError) as e:
                    quarantine.append({"task_id": tid, "origin": kind, "reason": str(e)[:500]})
    records.sort(key=lambda r: r.annotation_id)
    return records, quarantine


def label_key(payload: dict) -> tuple:
    """Equality key used for adjudication: behavior + error set + skill set."""
    return (
        payload.get("observable_behavior"),
        tuple(sorted(payload["error_categories"])),
        tuple(sorted(payload["skill_ids"])),
    )


def now() -> datetime:
    return datetime.now(UTC).replace(microsecond=0)
