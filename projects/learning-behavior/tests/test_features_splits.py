from datetime import UTC, datetime

import pandas as pd

from learning_behavior.dataset import build_dataset
from learning_behavior.features import FEATURES, build_features
from learning_behavior.splits import learner_split


def test_no_future_label_leakage(pipeline):
    inter = pd.read_parquet(pipeline["ingested"] / "interactions.parquet")
    ex = pd.read_parquet(pipeline["ingested"] / "exercises.parquet")
    base = build_features(inter, ex).set_index("event_id")
    lid = inter["learner_id"].iloc[0]
    mine = inter[inter["learner_id"] == lid].sort_values("timestamp_utc")
    cutoff = mine["timestamp_utc"].iloc[len(mine) // 2]
    future = (inter["learner_id"] == lid) & (inter["timestamp_utc"] >= cutoff)
    tampered = inter.copy()
    graded = future & tampered["correctness"].notna()
    tampered.loc[graded, "correctness"] = ~tampered.loc[graded, "correctness"].astype(bool)
    tampered.loc[future, "hint_count"] = 9
    tampered.loc[future, "response_time_ms"] = 1
    after = build_features(tampered, ex).set_index("event_id")
    past_and_current = mine[mine["timestamp_utc"] <= cutoff]["event_id"]
    pd.testing.assert_frame_equal(
        base.loc[past_and_current, FEATURES], after.loc[past_and_current, FEATURES]
    )
    # and future rows really changed (the test is not vacuous)
    later = mine[mine["timestamp_utc"] > cutoff]["event_id"]
    assert not base.loc[later, FEATURES].equals(after.loc[later, FEATURES])


def test_learner_disjoint_deterministic_splits(pipeline):
    ds = pd.read_parquet(pipeline["ds"] / "features.parquet")
    per = ds.groupby("learner_id")["split"].nunique()
    assert (per == 1).all()
    sets = {s: set(g["learner_id"]) for s, g in ds.groupby("split")}
    assert sets["train"].isdisjoint(sets["test"]) and sets["val"].isdisjoint(sets["test"])
    ids = sorted(ds["learner_id"].unique())
    assert learner_split(ids, seed=0) == learner_split(list(reversed(ids)), seed=0)
    chrono = ds[ds["split"] == "train"].groupby("learner_id")
    for _, g in list(chrono)[:10]:
        assert (
            g.loc[g["chrono"] == "chrono_train", "timestamp_utc"].max()
            <= g.loc[g["chrono"] == "chrono_test", "timestamp_utc"].min()
        )


def test_dataset_build_deterministic(pipeline, tmp_path):
    t = datetime(2026, 1, 1, tzinfo=UTC)
    a = build_dataset(pipeline["ingested"], tmp_path / "a", "v", seed=0, created_at=t)
    b = build_dataset(pipeline["ingested"], tmp_path / "b", "v", seed=0, created_at=t)
    assert a.content_checksum == b.content_checksum
    assert (tmp_path / "a/manifest.json").read_text() == (tmp_path / "b/manifest.json").read_text()
    m = a.model_dump()
    for key in (
        "schema_version",
        "license",
        "consent_scope",
        "split_policy",
        "preprocessing_version",
        "label_distribution",
        "known_limitations",
    ):
        assert m[key]
