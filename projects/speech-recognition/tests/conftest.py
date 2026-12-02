import pytest

from speech_recognition.fixtures import build
from speech_recognition.ingest import ingest


@pytest.fixture(scope="session")
def fx(tmp_path_factory):
    root = tmp_path_factory.mktemp("sr")
    meta = build(root / "fx", seed=1)
    summary = ingest(
        root / "fx/recordings.jsonl",
        root / "fx/segments.jsonl",
        root / "fx",
        root / "ing",
        root / "q",
        root / "conv",
    )
    return {"root": root, "meta": meta, "summary": summary}
