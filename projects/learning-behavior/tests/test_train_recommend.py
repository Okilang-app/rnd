import json

import pandas as pd

from learning_behavior.recommend import recommend
from learning_behavior.train import run


def test_train_baselines_and_recommend(pipeline, tmp_path):
    r = run(
        pipeline["ds"],
        tmp_path,
        models=["global_frequency", "skill_frequency", "logistic_regression", "bkt"],
        n_boot=20,
    )
    data = json.loads((tmp_path / "metrics.json").read_text())
    assert data["synthetic"] and "SYNTHETIC" in data["warning"]
    for name in ("global_frequency", "logistic_regression", "bkt"):
        t = data["task_next_response"][name]["test"]
        assert t["n"] > 0 and 0 <= t["brier"] <= 1 and "roc_auc_ci" in t
    assert "exponential_forgetting" in data["task_delayed_recall"]
    assert "SYNTHETIC" in (tmp_path / "report.md").read_text()

    import pickle

    bkt = pickle.loads((tmp_path / "models/bkt.pkl").read_bytes())
    hlr = pickle.loads((tmp_path / "models/half_life_regression.pkl").read_bytes())
    feats = pd.read_parquet(pipeline["ds"] / "features.parquet")
    lid = feats["learner_id"].iloc[0]
    now = feats.loc[feats["learner_id"] == lid, "timestamp_utc"].max() + pd.Timedelta(days=1)
    recs = recommend(lid, feats, bkt, hlr, now.to_pydatetime())
    assert [x["rank"] for x in recs] == list(range(1, 6))
    assert recs == sorted(recs, key=lambda x: -x["score"])
    assert all(x["explanation"] for x in recs)
    assert r["task_next_response"]["bkt"]["params"]
