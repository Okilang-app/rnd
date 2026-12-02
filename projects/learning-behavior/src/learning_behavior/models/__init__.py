"""Next-response correctness models. All expose fit(df)/predict_proba(df) on feature rows."""

from .baselines import GlobalFrequency, LogisticModel, SkillFrequency
from .bkt import BKT

REGISTRY = {
    "global_frequency": GlobalFrequency,
    "skill_frequency": SkillFrequency,
    "logistic_regression": LogisticModel,
    "bkt": BKT,
}

__all__ = ["BKT", "REGISTRY", "GlobalFrequency", "LogisticModel", "SkillFrequency"]
