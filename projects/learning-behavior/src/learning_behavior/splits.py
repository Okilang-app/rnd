"""Leakage-safe splits.

1. learner-disjoint train/validation/test (primary): deterministic hash of learner_id + seed.
2. chronological within-learner split for *returning learners* (train learners only):
   early history -> chrono_train, later history -> chrono_test.
"""

from __future__ import annotations

import hashlib

import pandas as pd

SPLIT_POLICY = (
    "learner-disjoint 70/15/15 by sha256(seed:learner_id); plus per-learner chronological "
    "80/20 split of train learners for returning-learner evaluation"
)


def _bucket(learner_id: str, seed: int) -> float:
    h = hashlib.sha256(f"{seed}:{learner_id}".encode()).hexdigest()
    return int(h[:12], 16) / 16**12


def learner_split(
    learner_ids, seed: int = 0, val: float = 0.15, test: float = 0.15
) -> dict[str, str]:
    out = {}
    for lid in sorted(set(learner_ids)):
        b = _bucket(lid, seed)
        out[lid] = "test" if b < test else "val" if b < test + val else "train"
    return out


def chronological_split(df: pd.DataFrame, frac: float = 0.8) -> pd.Series:
    """Return 'chrono_train'/'chrono_test' per row: first `frac` of each learner's events."""
    d = df.sort_values(["learner_id", "timestamp_utc", "event_id"])
    rank = d.groupby("learner_id").cumcount()
    size = d.groupby("learner_id")["event_id"].transform("size")
    lab = (rank < (size * frac).round()).map({True: "chrono_train", False: "chrono_test"})
    return lab.reindex(df.index)
