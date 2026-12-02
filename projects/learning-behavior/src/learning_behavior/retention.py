"""Delayed recall models.

- ExponentialForgetting: p = exp(-t / tau), single global tau fit by MLE (grid).
- HalfLifeRegression (Settles & Meeder 2016): h = 2^(theta . x), p = 2^(-t / h),
  fit by gradient descent on squared error in p plus L2. Features are practice-history
  counts strictly before the assessment.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HLR_FEATURES = ["bias", "sqrt_prior_correct", "sqrt_prior_incorrect"]


def recall_features(recall: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """Join practice counts (events before assessment_time) for each learner-skill."""
    graded = features[features["label"].notna()]
    rows = []
    for r in recall.itertuples(index=False):
        h = graded[
            (graded["learner_id"] == r.learner_id)
            & (graded["skill"] == r.skill_id)
            & (graded["timestamp_utc"] < r.assessment_time)
        ]
        c = float(h["label"].sum())
        rows.append(
            {
                "recall_id": r.recall_id,
                "learner_id": r.learner_id,
                "skill": r.skill_id,
                "t_hours": r.interval_since_practice_hours,
                "bias": 1.0,
                "sqrt_prior_correct": np.sqrt(c),
                "sqrt_prior_incorrect": np.sqrt(len(h) - c),
                "label": int(r.outcome),
            }
        )
    return pd.DataFrame(rows)


class ExponentialForgetting:
    name = "exponential_forgetting"

    def fit(self, df: pd.DataFrame) -> ExponentialForgetting:
        taus = np.geomspace(1, 24 * 365, 400)
        t, y = df["t_hours"].to_numpy(), df["label"].to_numpy()
        p = np.clip(np.exp(-t[None, :] / taus[:, None]), 1e-6, 1 - 1e-6)
        ll = (y * np.log(p) + (1 - y) * np.log(1 - p)).sum(1)
        self.tau_ = float(taus[int(np.argmax(ll))])
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return np.exp(-df["t_hours"].to_numpy() / self.tau_)


class HalfLifeRegression:
    name = "half_life_regression"

    def __init__(self, lr: float = 0.01, l2: float = 0.01, epochs: int = 2000):
        self.lr, self.l2, self.epochs = lr, l2, epochs

    def fit(self, df: pd.DataFrame) -> HalfLifeRegression:
        X = df[HLR_FEATURES].to_numpy(float)
        t, y = df["t_hours"].to_numpy(float), df["label"].to_numpy(float)
        th = np.zeros(X.shape[1])
        th[0] = np.log2(48.0)
        for _ in range(self.epochs):
            h = 2 ** (X @ th)
            p = 2 ** (-t / h)
            # d p / d theta = p * ln2 * (t/h) * ln2 * x
            grad = ((p - y) * p * (np.log(2) ** 2) * (t / h))[:, None] * X
            th -= self.lr * (grad.mean(0) + self.l2 * th)
        self.theta_ = th
        return self

    def half_life(self, df: pd.DataFrame) -> np.ndarray:
        return 2 ** (df[HLR_FEATURES].to_numpy(float) @ self.theta_)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return 2 ** (-df["t_hours"].to_numpy(float) / self.half_life(df))
