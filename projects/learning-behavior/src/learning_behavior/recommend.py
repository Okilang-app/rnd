"""Next-skill recommendation PROTOTYPE.

score = w_m * (1 - mastery) + w_u * review_urgency, where mastery is the BKT latent
estimate and urgency = 1 - predicted recall (half-life regression) given time since the
skill was last practised. A ranking heuristic — no causal learning benefit is claimed
without a randomized prospective evaluation (see docs/ab_study_design.md).
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from .features import SKILLS
from .models.bkt import BKT
from .retention import HalfLifeRegression


def recommend(
    learner_id: str,
    features: pd.DataFrame,
    bkt: BKT,
    hlr: HalfLifeRegression,
    now: datetime,
    w_mastery: float = 0.6,
    w_urgency: float = 0.4,
) -> list[dict]:
    hist = features[
        (features["learner_id"] == learner_id)
        & features["label"].notna()
        & (features["timestamp_utc"] <= now)
    ].copy()
    if hist.empty:
        raise ValueError(f"no graded history for learner {learner_id}")
    hist["label"] = hist["label"].astype(int)
    mastery = bkt.mastery(hist)
    out = []
    for s in SKILLS:
        h = hist[hist["skill"] == s]
        if h.empty:
            hours, n_c, n_i = None, 0.0, 0.0
            p_recall = 0.0
        else:
            hours = (now - h["timestamp_utc"].max()).total_seconds() / 3600
            n_c = float(h["label"].sum())
            n_i = float(len(h) - n_c)
            row = pd.DataFrame(
                [
                    {
                        "bias": 1.0,
                        "sqrt_prior_correct": np.sqrt(n_c),
                        "sqrt_prior_incorrect": np.sqrt(n_i),
                        "t_hours": hours,
                    }
                ]
            )
            p_recall = float(hlr.predict_proba(row)[0])
        m = mastery.get(s, 0.0)
        urgency = 1 - p_recall
        score = w_mastery * (1 - m) + w_urgency * urgency
        why = [f"estimated mastery {m:.2f} (BKT latent estimate, not observed)"]
        if hours is None:
            why.append("never practised")
        else:
            why.append(f"last practised {hours:.0f}h ago; predicted recall {p_recall:.2f}")
        why.append(f"history: {int(n_c)} correct / {int(n_i)} incorrect")
        out.append(
            {
                "skill": s,
                "score": round(score, 4),
                "mastery": round(m, 4),
                "review_urgency": round(urgency, 4),
                "explanation": "; ".join(why),
            }
        )
    out.sort(key=lambda r: (-r["score"], r["skill"]))
    for i, r in enumerate(out, 1):
        r["rank"] = i
    return out
