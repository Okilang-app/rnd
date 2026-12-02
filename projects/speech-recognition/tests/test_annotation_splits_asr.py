import json

import pandas as pd

from rnd_shared.labelstudio import load_export, write_tasks
from rnd_shared.privacy import Pseudonymizer
from speech_recognition import annotation as ann
from speech_recognition.active_learning import compare_at_budgets, rank_uncertainty
from speech_recognition.evaluate import evaluate
from speech_recognition.models.asr import MockASR
from speech_recognition.models.pronunciation import classify, detection_prf
from speech_recognition.splits import duplicate_audio, speaker_split


def test_label_studio_roundtrip_unicode_and_timestamps(tmp_path):
    text = "[hes] Сәлеметсіз бе, қалыңыз қалай? ңғүұһі"
    tasks = ann.build_tasks([{"recording_id": "rec1", "language": "kk", "duration_ms": 1530}])
    export = ann.simulate_double_transcription(
        tasks, {"rec1": {"verbatim_transcript": text, "end_ms": 1530, "language": "kk"}}
    )
    export[0]["annotations"][0]["result"][0]["value"].update({"start": 0.125, "end": 1.53})
    export[0]["annotations"][0]["result"][1]["value"].update({"start": 0.125, "end": 1.53})
    p = tmp_path / "e.json"
    write_tasks(p, export)
    assert "Сәлеметсіз" in p.read_text(encoding="utf-8")
    recs, q = ann.import_export(load_export(p), Pseudonymizer("k"))
    assert not q
    seg = recs[0].label_payload["segments"][0]
    assert seg["verbatim_transcript"] == text
    assert (seg["start_ms"], seg["end_ms"]) == (125, 1530)
    out = tmp_path / "gold.jsonl"
    out.write_text(
        json.dumps(recs[0].model_dump(mode="json"), ensure_ascii=False), encoding="utf-8"
    )
    assert (
        json.loads(out.read_text(encoding="utf-8"))["label_payload"]["segments"][0][
            "verbatim_transcript"
        ]
        == text
    )


def test_speaker_isolation_and_duplicates(fx):
    recs = pd.read_parquet(fx["root"] / "ing/recordings.parquet").to_dict("records")
    split = speaker_split(recs, seed=0)
    spk_splits: dict = {}
    for r in recs:
        spk_splits.setdefault(r["speaker_id"], set()).add(split[r["recording_id"]])
    assert all(len(v) == 1 for v in spk_splits.values())
    for group in duplicate_audio(recs):
        assert len({split[g] for g in group}) == 1
    assert speaker_split(list(reversed(recs)), seed=0) == split


def test_mock_asr_evaluation_offline(fx, tmp_path):
    ing = fx["root"] / "ing"
    recs = pd.read_parquet(ing / "recordings.parquet")
    segs = pd.read_parquet(ing / "segments.parquet")
    split = dict.fromkeys(recs["recording_id"], "test")
    asr = MockASR(dict(zip(segs["recording_id"], segs["verbatim_transcript"], strict=True)))
    r = evaluate(asr, segs, recs, split, tmp_path, "t", n_boot=20, is_mock=True)
    assert "MOCK" in r["warning"] and "NOT A MODEL" in r["model_version"]
    o = r["overall"]
    assert 0 < o["normalized_wer"]["rate"] < 1 and o["n_speakers"] > 1
    assert set(r["by_language"]) >= {"kk", "en"}
    assert "MOCK" in (tmp_path / "report.md").read_text()


def test_active_learning_harness():
    scores = {"a": 0.9, "b": 0.1, "c": 0.5}
    assert rank_uncertainty(list(scores), scores) == ["a", "c", "b"]
    res = compare_at_budgets(list(scores), scores, [1, 2], lambda ids: float(len(ids)))
    assert res["uncertainty"] == [1.0, 2.0] and res["random_mean"] == [1.0, 2.0]


def test_pronunciation_prototype():
    items = classify(["k", "æ", "t"], ["k", "ɑ", "t", "s"], "en")
    assert [i["label"] for i in items] == ["correct", "substitution", "correct", "insertion"]
    assert classify(["ɹ"], ["r"], "en")[0]["label"] == "acceptable_variant"
    m = detection_prf(
        [["correct", "substitution", "uncertain"]], [["correct", "substitution", "substitution"]]
    )
    assert (m["tp"], m["fp"], m["fn"]) == (1, 0, 0) and "experimental" in m["status"]
