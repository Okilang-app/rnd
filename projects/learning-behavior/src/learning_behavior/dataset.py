"""Versioned dataset build: ingested tables + approved labels -> features + splits + manifest."""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd

from rnd_shared.io import read_jsonl
from rnd_shared.manifest import DatasetManifest, file_entries, now_utc, write_manifest

from .features import FEATURE_VERSION, build_features
from .schemas import SCHEMA_VERSION
from .splits import SPLIT_POLICY, chronological_split, learner_split


def build_dataset(
    ingested: Path,
    out: Path,
    version: str,
    seed: int = 0,
    gold_labels: Path | None = None,
    synthetic: bool = True,
    created_at: datetime | None = None,
    source: str = "synthetic generator",
    license: str = "internal-synthetic",
    consent_scope: str = "n/a (synthetic)",
) -> DatasetManifest:
    inter = pd.read_parquet(ingested / "interactions.parquet")
    ex = pd.read_parquet(ingested / "exercises.parquet")
    recall = pd.read_parquet(ingested / "delayed_recall.parquet")
    feats = build_features(inter, ex)
    split = learner_split(feats["learner_id"], seed=seed)
    feats["split"] = feats["learner_id"].map(split)
    feats["chrono"] = None
    tr = feats["split"] == "train"
    feats.loc[tr, "chrono"] = chronological_split(feats[tr])
    recall["split"] = recall["learner_id"].map(split)

    out.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(out / "features.parquet", index=False)
    recall.to_parquet(out / "delayed_recall.parquet", index=False)
    (out / "splits.json").write_text(json.dumps(split, indent=0, sort_keys=True) + "\n")
    files = [out / "features.parquet", out / "delayed_recall.parquet", out / "splits.json"]
    label_dist: dict[str, dict[str, int]] = {
        "correctness": {
            str(k): int(v)
            for k, v in feats["label"]
            .astype("string")
            .fillna("null")
            .value_counts()
            .sort_index()
            .items()
        },
        "delayed_recall_outcome": {
            str(k): int(v) for k, v in recall["outcome"].value_counts().sort_index().items()
        },
    }
    n_gold = 0
    if gold_labels and gold_labels.exists():
        gold = [o for _, o, e in read_jsonl(gold_labels) if e is None]
        n_gold = len(gold)
        beh = Counter(g["label_payload"].get("observable_behavior") for g in gold)
        err = Counter(c for g in gold for c in g["label_payload"]["error_categories"])
        label_dist["annotation_behavior"] = dict(sorted((str(k), v) for k, v in beh.items()))
        label_dist["annotation_error_category"] = dict(sorted(err.items()))
        target = out / "annotations_gold.jsonl"
        target.write_bytes(gold_labels.read_bytes())
        files.append(target)
    split_counts = {
        s: {"learners": int(g["learner_id"].nunique()), "events": int(len(g))}
        for s, g in feats.groupby("split")
    }
    m = DatasetManifest(
        dataset_name="learning-behavior",
        dataset_version=version,
        schema_version=SCHEMA_VERSION,
        source=source,
        license=license,
        consent_scope=consent_scope,
        synthetic=synthetic,
        created_at=created_at or now_utc(),
        files=file_entries(out, files),
        record_counts={
            "events": len(feats),
            "learners": int(feats["learner_id"].nunique()),
            "graded_events": int(feats["label"].notna().sum()),
            "delayed_recall": len(recall),
            "gold_annotations": n_gold,
        },
        label_distribution=label_dist,
        split_policy=SPLIT_POLICY,
        split_counts=split_counts,
        preprocessing_version=FEATURE_VERSION,
        seed=seed,
        known_limitations=[
            "SYNTHETIC data: validates the pipeline only; no research conclusions."
            if synthetic
            else "Real data: see consent scope and data card.",
            "Mastery is a latent model estimate, not observed ground truth.",
            "Annotation labels in the demo come from simulated annotators.",
        ],
    )
    write_manifest(m, out / "manifest.json")
    return m
