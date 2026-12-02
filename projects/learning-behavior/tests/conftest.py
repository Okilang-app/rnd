from pathlib import Path

import pytest

from learning_behavior.dataset import build_dataset
from learning_behavior.ingest import ingest_dir
from learning_behavior.synthetic import generate, invalid_examples
from rnd_shared.io import write_jsonl


@pytest.fixture(scope="session")
def pipeline(tmp_path_factory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("lb")
    raw = root / "raw"
    learners, exercises, inter, recall = generate(n_learners=100, events_per_learner=100, seed=3)
    write_jsonl(raw / "learners.jsonl", learners)
    write_jsonl(raw / "exercises.jsonl", exercises)
    write_jsonl(raw / "interactions.jsonl", inter)
    write_jsonl(raw / "delayed_recall.jsonl", recall)
    write_jsonl(raw / "interactions_invalid.jsonl", invalid_examples())
    summary = ingest_dir(raw, root / "ingested", root / "quarantine")
    build_dataset(root / "ingested", root / "ds", "test-v1", seed=0)
    return {
        "root": root,
        "raw": raw,
        "ingested": root / "ingested",
        "ds": root / "ds",
        "summary": summary,
    }
