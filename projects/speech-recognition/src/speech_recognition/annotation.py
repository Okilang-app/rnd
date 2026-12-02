"""Label Studio transcription tasks, export import (Unicode + timestamps preserved),
double-transcription agreement (annotator WER/CER) and gold export.

Configs: infrastructure/label-studio/speech_transcription.xml and speech_phonemes.xml.
"""

from __future__ import annotations

import unicodedata
from pathlib import Path

import numpy as np
from pydantic import ValidationError

from rnd_shared.annotation import AnnotationRecord, ReviewState, paired_human_labels
from rnd_shared.labelstudio import annotator_pseudonym, make_task, parse_time
from rnd_shared.privacy import Pseudonymizer

from .metrics import corpus
from .normalize import normalize
from .schemas import SCHEMA_VERSION, Segment

LS_LOCAL_FILES_PREFIX = "/data/local-files/?d="


def build_tasks(
    recordings: list[dict],
    ls_document_root: str = "speech",
    predictions: dict[str, str] | None = None,
) -> list[dict]:
    """`audio` points at Label Studio local-file storage (see infrastructure README).
    Optional ASR predictions are attached as LS predictions, never as annotations."""
    tasks = []
    for r in sorted(recordings, key=lambda r: r["recording_id"]):
        data = {
            "audio": f"{LS_LOCAL_FILES_PREFIX}{ls_document_root}/{r['recording_id']}.wav",
            "recording_id": r["recording_id"],
            "language_hint": r["language"],
            "prompt_text": r.get("prompt_text") or "",
        }
        preds = None
        if predictions and r["recording_id"] in predictions:
            preds = [
                {
                    "model_version": "asr-suggestion",
                    "result": [
                        {
                            "id": "p1",
                            "from_name": "transcription",
                            "to_name": "audio",
                            "type": "textarea",
                            "value": {
                                "start": 0.0,
                                "end": r["duration_ms"] / 1000,
                                "text": [predictions[r["recording_id"]]],
                            },
                        }
                    ],
                }
            ]
        tasks.append(make_task(f"sr-{r['recording_id']}", data, predictions=preds))
    return tasks


def _regions(result: list[dict]) -> list[dict]:
    by_id: dict[str, dict] = {}
    for item in result:
        rid = item.get("id") or f"{item['value'].get('start')}-{item['value'].get('end')}"
        reg = by_id.setdefault(rid, {"flags": []})
        v = item["value"]
        reg["start"], reg["end"] = v.get("start"), v.get("end")
        if item["type"] == "labels":
            reg["language"] = v["labels"][0]
        elif item["type"] == "textarea":
            reg["text"] = "\n".join(v.get("text", []))
        elif item["type"] == "choices" and item.get("from_name") == "quality":
            reg["flags"] = v.get("choices", [])
    return sorted(by_id.values(), key=lambda r: (r["start"] or 0, r["end"] or 0))


def import_export(
    export: list[dict], pseudo: Pseudonymizer
) -> tuple[list[AnnotationRecord], list[dict]]:
    records, quarantine = [], []
    for task in export:
        tid, rec_id = task["data"]["task_id"], task["data"]["recording_id"]
        default_lang = task["data"].get("language_hint", "kk")
        for kind, items in (
            ("human", task.get("annotations", [])),
            ("model", task.get("predictions", [])),
        ):
            for ann in items:
                if ann.get("was_cancelled"):
                    continue
                try:
                    segs = []
                    for i, reg in enumerate(_regions(ann["result"]), 1):
                        text = unicodedata.normalize("NFC", reg.get("text", ""))
                        seg = Segment(
                            segment_id=f"{rec_id}-r{i}",
                            recording_id=rec_id,
                            start_ms=round(reg["start"] * 1000),
                            end_ms=round(reg["end"] * 1000),
                            language=reg.get("language", default_lang),
                            verbatim_transcript=text,
                            quality_flags=reg["flags"],
                        )
                        segs.append(seg.model_dump(mode="json"))
                    if not segs:
                        raise ValueError("annotation has no regions")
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
                            source_id=rec_id,
                            schema_version=SCHEMA_VERSION,
                            annotator=who,
                            origin=kind,
                            label_payload={"segments": segs},
                            review_state=ReviewState.submitted,
                            created_at=created,
                            updated_at=max(created, parse_time(ann.get("updated_at"))),
                        )
                    )
                except (ValidationError, KeyError, ValueError, TypeError) as e:
                    quarantine.append({"task_id": tid, "origin": kind, "reason": str(e)[:500]})
    records.sort(key=lambda r: r.annotation_id)
    return records, quarantine


def full_text(payload: dict) -> str:
    return " ".join(s["verbatim_transcript"] for s in payload["segments"])


def label_key(payload: dict) -> str:
    return normalize(full_text(payload))


def annotator_agreement(records: list[AnnotationRecord]) -> dict:
    """Inter-annotator WER/CER on double-transcribed tasks (annotator 1 as reference;
    symmetric in S+D+I count, normalized by annotator-1 length)."""
    tids, a, b = paired_human_labels(records, full_text)
    if not tids:
        return {"n_double_transcribed": 0}
    na = [normalize(x) for x in a]
    nb = [normalize(x) for x in b]
    return {
        "n_double_transcribed": len(tids),
        "raw_wer": corpus(a, b, "word").as_dict(),
        "raw_cer": corpus(a, b, "char").as_dict(),
        "normalized_wer": corpus(na, nb, "word").as_dict(),
        "normalized_cer": corpus(na, nb, "char").as_dict(),
    }


def simulate_double_transcription(
    tasks: list[dict], references: dict[str, dict], seed: int = 0
) -> list[dict]:
    """SYNTHETIC demo export: annotator A copies the reference; annotator B sometimes drops
    a word or the hesitation tag. Exercises the round-trip and agreement code only."""
    rng = np.random.default_rng(seed)
    out = []
    for i, t in enumerate(tasks):
        ref = references[t["data"]["recording_id"]]
        anns = []
        for a in range(2):
            text = ref["verbatim_transcript"]
            words = text.split()
            if a == 1 and len(words) > 3 and rng.random() < 0.3:
                del words[int(rng.integers(1, len(words)))]
                text = " ".join(words)
            dur = ref["end_ms"] / 1000
            anns.append(
                {
                    "id": i * 10 + a,
                    "completed_by": 2000 + a,
                    "was_cancelled": False,
                    "created_at": "2026-03-01T09:00:00Z",
                    "updated_at": "2026-03-01T09:02:00Z",
                    "result": [
                        {
                            "id": f"r{i}",
                            "from_name": "language",
                            "to_name": "audio",
                            "type": "labels",
                            "value": {"start": 0.0, "end": dur, "labels": [ref["language"]]},
                        },
                        {
                            "id": f"r{i}",
                            "from_name": "transcription",
                            "to_name": "audio",
                            "type": "textarea",
                            "value": {"start": 0.0, "end": dur, "text": [text]},
                        },
                    ],
                }
            )
        out.append({**t, "id": i + 1, "annotations": anns})
    return out


def config_path(name: str) -> Path:
    return Path(__file__).resolve().parents[4] / "infrastructure/label-studio" / name
