from datetime import UTC, datetime

from pydantic import BaseModel

from rnd_shared.io import read_jsonl, validate_records, write_jsonl
from rnd_shared.privacy import Pseudonymizer, apply_retention, apply_withdrawals
from rnd_shared.stats import cluster_bootstrap_ci


class R(BaseModel):
    id: str
    v: int


def test_validate_quarantine_dedupe(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text(
        '{"id":"a","v":1}\n{"id":"a","v":1}\n{"id":"a","v":2}\nnot json\n{"id":"b"}\n'
        '{"id":"c","v":3}\n',
        encoding="utf-8",
    )
    res = validate_records(
        read_jsonl(p), R, "id", "x", extra_checks=lambda r: "fk" if r.id == "c" else None
    )
    assert [r.id for r in res.valid] == ["a"]
    assert res.exact_duplicates == 1
    reasons = [q["reason"].split(":")[0] for q in res.quarantined]
    assert reasons == ["conflicting_duplicate_id", "json_decode_error", "schema", "fk"]


def test_unicode_roundtrip(tmp_path):
    p = tmp_path / "u.jsonl"
    write_jsonl(p, [{"t": "Сәлем, қалың қалай? ңғүұһі"}])
    assert "қалың" in p.read_text(encoding="utf-8")
    assert next(read_jsonl(p))[1]["t"] == "Сәлем, қалың қалай? ңғүұһі"


def test_pseudonym_stable_and_keyed():
    a, b = Pseudonymizer("k1"), Pseudonymizer("k2")
    assert a.pseudonym("x") == a.pseudonym("x") != b.pseudonym("x")


def test_withdrawal_and_retention():
    rs = [
        {"learner_id": "L1", "ts": "2020-01-01T00:00:00+00:00"},
        {"learner_id": "L2", "ts": "2026-01-01T00:00:00+00:00"},
    ]
    kept, n = apply_withdrawals(rs, {"L1"}, ["learner_id"])
    assert n == 1 and kept[0]["learner_id"] == "L2"
    kept, n = apply_retention(rs, "ts", 365, datetime(2026, 6, 1, tzinfo=UTC))
    assert n == 1


def test_cluster_bootstrap():
    import numpy as np

    y = np.array([1, 0, 1, 1, 0, 1])
    ci = cluster_bootstrap_ci(["a", "a", "b", "b", "c", "c"], lambda i: y[i].mean(), n_boot=100)
    assert ci["n_groups"] == 3 and ci["ci_low"] <= ci["point"] <= ci["ci_high"]
