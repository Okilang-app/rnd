"""JSONL/CSV ingestion -> validated normalized Parquet, with dedupe and quarantine."""

from __future__ import annotations

import csv
from collections.abc import Iterator
from pathlib import Path

import pandas as pd

from rnd_shared.io import IngestResult, read_jsonl, validate_records, write_jsonl

from .schemas import DelayedRecall, Exercise, Interaction, Learner

TABLES = {
    "learners": (Learner, "learner_id"),
    "exercises": (Exercise, "exercise_id"),
    "interactions": (Interaction, "event_id"),
    "delayed_recall": (DelayedRecall, "recall_id"),
}


def _read_csv(path: Path) -> Iterator[tuple[int, dict | None, str | None]]:
    import json

    with path.open(encoding="utf-8", newline="") as f:
        for i, row in enumerate(csv.DictReader(f), start=2):
            obj = {}
            for k, v in row.items():
                if v == "":
                    obj[k] = None
                elif k == "skill_ids":
                    obj[k] = json.loads(v) if v.startswith("[") else v.split("|")
                else:
                    obj[k] = v
            yield i, obj, None


def read_any(path: Path):
    return _read_csv(path) if path.suffix == ".csv" else read_jsonl(path)


def ingest_dir(raw_dir: Path, out_dir: Path, quarantine_dir: Path) -> dict[str, dict]:
    """Ingest learners, exercises, interactions, delayed_recall. Idempotent: same input ->
    byte-identical outputs. Extra raw files named `<table>*.jsonl` (e.g. interactions_extra)
    are appended in sorted order."""
    results: dict[str, IngestResult] = {}
    summary: dict[str, dict] = {}
    for name in ["learners", "exercises", "interactions", "delayed_recall"]:
        model, key = TABLES[name]
        paths = sorted(p for p in raw_dir.glob(f"{name}*") if p.suffix in (".jsonl", ".csv"))
        if not paths:
            raise FileNotFoundError(f"missing {name}.jsonl|csv in {raw_dir}")

        def raw_iter(paths=paths):
            for p in paths:
                for ln, obj, err in read_any(p):
                    yield ln, obj, (err if err is None else f"{p.name}: {err}")

        learners = (
            {r.learner_id for r in results["learners"].valid} if "learners" in results else set()
        )
        exercises = (
            {r.exercise_id for r in results["exercises"].valid} if "exercises" in results else set()
        )

        def fk(rec, name=name, learners=learners, exercises=exercises):
            if name in ("interactions", "delayed_recall") and rec.learner_id not in learners:
                return f"foreign_key: unknown learner_id {rec.learner_id}"
            if name == "interactions" and rec.exercise_id not in exercises:
                return f"foreign_key: unknown exercise_id {rec.exercise_id}"
            return None

        res = validate_records(raw_iter(), model, key, name, extra_checks=fk)
        results[name] = res
        out_dir.mkdir(parents=True, exist_ok=True)
        rows = [r.model_dump(mode="json") for r in res.valid]
        df = pd.DataFrame(rows)
        for col in ("timestamp_utc", "assessment_time"):
            if col in df:
                df[col] = pd.to_datetime(df[col], utc=True)
        df = df.sort_values(key).reset_index(drop=True)
        df.to_parquet(out_dir / f"{name}.parquet", index=False)
        write_jsonl(quarantine_dir / f"{name}.quarantine.jsonl", res.quarantined)
        summary[name] = res.summary()
    summary["missingness"] = missingness(pd.read_parquet(out_dir / "interactions.parquet"))
    return summary


def missingness(df: pd.DataFrame) -> dict[str, float]:
    return {c: round(float(df[c].isna().mean()), 4) for c in df.columns if df[c].isna().any()}
