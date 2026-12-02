"""Minimal Label Studio JSON task/export helpers (no SDK dependency).

Export format reference: Label Studio "JSON" export -> list of tasks each with
`annotations[].result[]` items of shape {from_name, to_name, type, value, id?}.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .privacy import Pseudonymizer


def make_task(
    task_id: str, data: dict[str, Any], predictions: list[dict] | None = None
) -> dict[str, Any]:
    task: dict[str, Any] = {"data": {"task_id": task_id, **data}}
    if predictions:
        # Model suggestions travel separately from human annotations.
        task["predictions"] = predictions
    return task


def write_tasks(path: Path, tasks: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(tasks, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def load_export(path: Path) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Label Studio JSON export must be a list of tasks")
    return data


def parse_time(s: str | None) -> datetime:
    if not s:
        return datetime(1970, 1, 1, tzinfo=UTC)
    dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def annotator_pseudonym(completed_by: Any, pseudo: Pseudonymizer) -> str:
    """Label Studio may export user ids or user dicts containing emails; never keep them raw."""
    if isinstance(completed_by, dict):
        raw = completed_by.get("id") or completed_by.get("email") or "unknown"
    else:
        raw = completed_by if completed_by is not None else "unknown"
    return pseudo.pseudonym(str(raw), prefix="ann")


def results_by_name(result: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for item in result:
        out.setdefault(item.get("from_name", ""), []).append(item)
    return out
