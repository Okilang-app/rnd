"""Opt-in Label Studio round trip against a running instance (make infra-up).

LABEL_STUDIO_URL=http://127.0.0.1:8080 LABEL_STUDIO_API_KEY=... uv run pytest -m integration
"""

import json
import os
import urllib.request
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration
URL = os.environ.get("LABEL_STUDIO_URL", "http://127.0.0.1:8080").rstrip("/")
KEY = os.environ.get("LABEL_STUDIO_API_KEY", "")


def _req(method, path, body=None):
    if not URL.startswith(("http://127.0.0.1", "http://localhost")):
        pytest.skip("integration tests only run against a local Label Studio")
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(
        f"{URL}{path}",
        data=data,
        method=method,
        headers={"Authorization": f"Token {KEY}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(r, timeout=30) as resp:  # noqa: S310 - local only
        raw = resp.read()
        return json.loads(raw) if raw else None


@pytest.mark.skipif(not KEY, reason="LABEL_STUDIO_API_KEY not set")
def test_learning_behavior_roundtrip():
    from learning_behavior import annotation as ann
    from rnd_shared.privacy import Pseudonymizer

    cfg = (
        Path(__file__).resolve().parents[2] / "infrastructure/label-studio/learning_behavior.xml"
    ).read_text()
    proj = _req("POST", "/api/projects", {"title": "rnd-integration-test", "label_config": cfg})
    try:
        task = {
            "data": {
                "task_id": "lb-it-1",
                "interaction_id": "e1",
                "exercise_id": "ex1",
                "skill_ids": "grammar.cases",
                "prompt": "p",
                "expected_answer": "a",
                "response": "Қате жауап",
                "correctness": "False",
                "attempt_index": 1,
                "hint_count": 0,
            }
        }
        _req("POST", f"/api/projects/{proj['id']}/import", [task])
        tasks = _req("GET", f"/api/tasks?project={proj['id']}")
        tid = (tasks["tasks"] if isinstance(tasks, dict) else tasks)[0]["id"]
        _req(
            "POST",
            f"/api/tasks/{tid}/annotations",
            {
                "result": [
                    {
                        "from_name": "behavior",
                        "to_name": "response",
                        "type": "choices",
                        "value": {"choices": ["incomplete"]},
                    },
                    {
                        "from_name": "errors",
                        "to_name": "response",
                        "type": "choices",
                        "value": {"choices": ["morphology"]},
                    },
                ]
            },
        )
        export = _req("GET", f"/api/projects/{proj['id']}/export?exportType=JSON")
        recs, q = ann.import_export(export, Pseudonymizer("integration"))
        assert not q and recs[0].label_payload["error_categories"] == ["morphology"]
        assert export[0]["data"]["response"] == "Қате жауап"
    finally:
        _req("DELETE", f"/api/projects/{proj['id']}")
