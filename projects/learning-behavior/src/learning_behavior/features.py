"""Leakage-safe chronological features. Every feature for event t uses only events < t
(strictly earlier in the learner's ordered history). Current-event outcome, hints and
response time are excluded because they are not known before the response."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .schemas import Skill

FEATURE_VERSION = "lb-features-1.0.0"
SKILLS = [s.value for s in Skill]
NUMERIC_FEATURES = [
    "prior_attempts",
    "prior_accuracy",
    "prior_skill_attempts",
    "prior_skill_accuracy",
    "prior_hint_rate",
    "log_gap_since_last_s",
    "log_gap_since_skill_s",
    "attempt_index",
    "difficulty",
    "prior_skill_recent_accuracy",
]
FEATURES = NUMERIC_FEATURES + [f"skill_{s}" for s in SKILLS]


def order_events(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(["learner_id", "timestamp_utc", "event_id"]).reset_index(drop=True)


def build_features(
    interactions: pd.DataFrame,
    exercises: pd.DataFrame,
    prior_alpha: float = 1.0,
    prior_mean: float = 0.5,
) -> pd.DataFrame:
    ex = exercises[["exercise_id", "skill_ids", "difficulty"]].copy()
    ex["skill"] = ex["skill_ids"].map(lambda s: list(s)[0].split(".", 1)[0])
    df = order_events(
        interactions.merge(ex[["exercise_id", "skill", "difficulty"]], on="exercise_id", how="left")
    )
    graded = df["correctness"].notna()
    y = df["correctness"].astype("float").fillna(0.0)
    g = graded.astype(float)
    grp = df.groupby("learner_id", sort=False)

    def shifted_cumsum(s, by):
        return s.groupby(by, sort=False).cumsum() - s

    df["prior_attempts"] = shifted_cumsum(g, df["learner_id"])
    prior_correct = shifted_cumsum(y, df["learner_id"])
    df["prior_accuracy"] = (prior_correct + prior_alpha * prior_mean) / (
        df["prior_attempts"] + prior_alpha
    )
    keys = [df["learner_id"], df["skill"]]
    df["prior_skill_attempts"] = g.groupby(keys, sort=False).cumsum() - g
    psc = y.groupby(keys, sort=False).cumsum() - y
    df["prior_skill_accuracy"] = (psc + prior_alpha * prior_mean) / (
        df["prior_skill_attempts"] + prior_alpha
    )
    h = df["hint_count"].astype(float)
    n_prior = grp.cumcount()
    df["prior_hint_rate"] = (
        h.groupby(df["learner_id"], sort=False).cumsum() - h
    ) / n_prior.replace(0, np.nan)
    df["prior_hint_rate"] = df["prior_hint_rate"].fillna(0.0)
    ts = df["timestamp_utc"].astype("int64") / 1e9
    gap = ts - ts.groupby(df["learner_id"], sort=False).shift(1)
    df["log_gap_since_last_s"] = np.log1p(gap.fillna(0).clip(lower=0))
    skill_gap = ts - ts.groupby(keys, sort=False).shift(1)
    df["log_gap_since_skill_s"] = np.log1p(skill_gap.fillna(30 * 86400).clip(lower=0))
    # rolling accuracy over the previous 5 graded skill attempts (shifted => past only)
    yy = df["correctness"].astype("float")
    df["prior_skill_recent_accuracy"] = (
        yy.groupby(keys, sort=False)
        .transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
        .fillna(prior_mean)
    )
    for s in SKILLS:
        df[f"skill_{s}"] = (df["skill"] == s).astype(float)
    df["attempt_index"] = df["attempt_index"].astype(float)
    df["label"] = df["correctness"]
    keep = [
        "event_id",
        "learner_id",
        "session_id",
        "exercise_id",
        "timestamp_utc",
        "skill",
        "event_type",
        "hint_count",
        *FEATURES,
        "label",
    ]
    return df[keep]


def model_rows(features: pd.DataFrame) -> pd.DataFrame:
    """Rows usable as next-response prediction targets (graded attempts only)."""
    return features[features["label"].notna()].assign(label=lambda d: d["label"].astype(int))
