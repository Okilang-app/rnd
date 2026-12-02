import json

import pandas as pd

from learning_behavior import annotation as ann
from rnd_shared.annotation import adjudicate, export_approved
from rnd_shared.labelstudio import load_export, write_tasks
from rnd_shared.privacy import Pseudonymizer


def test_tasks_roundtrip_through_label_studio_format(pipeline, tmp_path):
    inter = pd.read_parquet(pipeline["ingested"] / "interactions.parquet")
    ex = pd.read_parquet(pipeline["ingested"] / "exercises.parquet")
    tasks = ann.build_tasks(ann.select_for_annotation(inter, 30, 0), ex)
    assert len(tasks) == 30
    export = ann.simulate_annotator_export(tasks, seed=1)
    p = tmp_path / "export.json"
    write_tasks(p, export)
    records, quarantine = ann.import_export(load_export(p), Pseudonymizer("k"))
    assert not quarantine
    human = [r for r in records if r.origin == "human"]
    model = [r for r in records if r.origin == "model"]
    assert len(human) == 60 and len(model) == 30
    assert {r.source_id for r in human} == {t["data"]["interaction_id"] for t in tasks}
    assert all(r.annotator.startswith("ann_") for r in human)
    # idempotent re-import
    again, _ = ann.import_export(load_export(p), Pseudonymizer("k"))
    assert [r.model_dump_json() for r in again] == [r.model_dump_json() for r in records]
    gold = export_approved(adjudicate(records, key=ann.label_key).gold)
    assert gold and all(g.origin == "human" and g.annotator == "adjudicator" for g in gold)
    json.dumps([g.model_dump(mode="json") for g in gold])


def test_invalid_annotation_quarantined(tmp_path):
    export = [
        {
            "data": {"task_id": "t1", "interaction_id": "e1"},
            "annotations": [
                {
                    "id": 1,
                    "completed_by": 5,
                    "result": [
                        {
                            "from_name": "errors",
                            "to_name": "response",
                            "type": "choices",
                            "value": {"choices": ["not_a_category"]},
                        }
                    ],
                }
            ],
        }
    ]
    recs, q = ann.import_export(export, Pseudonymizer("k"))
    assert not recs and len(q) == 1


def test_rule_behavior():
    base = {"event_type": "attempt", "attempt_index": 1, "hint_count": 0}
    assert ann.rule_behavior({**base, "correctness": True}).value == "independent_correct"
    assert (
        ann.rule_behavior({**base, "correctness": True, "hint_count": 1}).value == "hint_assisted"
    )
    assert (
        ann.rule_behavior({**base, "correctness": False, "attempt_index": 2}).value
        == "repeated_attempt"
    )
    assert ann.rule_behavior({**base, "event_type": "skip", "correctness": None}).value == "skipped"
