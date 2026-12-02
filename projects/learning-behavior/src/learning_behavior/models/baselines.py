from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..features import FEATURES


class GlobalFrequency:
    name = "global_frequency"

    def fit(self, df: pd.DataFrame) -> GlobalFrequency:
        self.p_ = float(df["label"].mean())
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return np.full(len(df), self.p_)


class SkillFrequency:
    """Per-skill training accuracy with Laplace smoothing toward the global rate."""

    name = "skill_frequency"

    def __init__(self, alpha: float = 10.0):
        self.alpha = alpha

    def fit(self, df: pd.DataFrame) -> SkillFrequency:
        self.global_ = float(df["label"].mean())
        g = df.groupby("skill")["label"].agg(["sum", "count"])
        self.p_ = ((g["sum"] + self.alpha * self.global_) / (g["count"] + self.alpha)).to_dict()
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return df["skill"].map(self.p_).fillna(self.global_).to_numpy(dtype=float)


class LogisticModel:
    """Scaler is fitted on training rows only (inside the pipeline)."""

    name = "logistic_regression"

    def __init__(self, C: float = 1.0, seed: int = 0):
        self.C, self.seed = C, seed

    def fit(self, df: pd.DataFrame) -> LogisticModel:
        self.pipe_ = make_pipeline(
            StandardScaler(), LogisticRegression(C=self.C, max_iter=1000, random_state=self.seed)
        )
        self.pipe_.fit(df[FEATURES].to_numpy(dtype=float), df["label"].to_numpy())
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.pipe_.predict_proba(df[FEATURES].to_numpy(dtype=float))[:, 1]

    def coefficients(self) -> dict[str, float]:
        return dict(zip(FEATURES, self.pipe_[-1].coef_[0].round(4).tolist(), strict=True))
