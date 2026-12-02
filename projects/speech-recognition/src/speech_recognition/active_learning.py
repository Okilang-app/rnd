"""Active learning: rank unlabeled segments by uncertainty or disagreement and compare
against seeded random sampling at equal labeling budgets on a FIXED held-out test set."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from .metrics import word_counts
from .normalize import normalize


def uncertainty_from_logprob(avg_logprob: float | None) -> float:
    return 1.0 if avg_logprob is None else float(1 - np.exp(avg_logprob))


def disagreement(hyp_a: str, hyp_b: str) -> float:
    a, b = normalize(hyp_a), normalize(hyp_b)
    c = word_counts(a, b)
    return (c.sub + c.dele + c.ins) / max(c.ref, 1)


def rank_uncertainty(pool_ids: Sequence[str], scores: dict[str, float]) -> list[str]:
    return sorted(pool_ids, key=lambda i: (-scores[i], i))


def rank_random(pool_ids: Sequence[str], seed: int) -> list[str]:
    ids = sorted(pool_ids)
    rng = np.random.default_rng(seed)
    return [ids[i] for i in rng.permutation(len(ids))]


def compare_at_budgets(
    pool_ids: Sequence[str],
    scores: dict[str, float],
    budgets: Sequence[int],
    train_eval: Callable[[list[str]], float],
    seeds: Sequence[int] = (0, 1, 2),
) -> dict:
    """`train_eval(labeled_ids) -> test metric` must train on exactly those ids and evaluate
    on the same fixed held-out test set every time."""
    unc = rank_uncertainty(pool_ids, scores)
    out = {"budgets": list(budgets), "uncertainty": [], "random_mean": [], "random_runs": []}
    for b in budgets:
        out["uncertainty"].append(train_eval(unc[:b]))
        runs = [train_eval(rank_random(pool_ids, s)[:b]) for s in seeds]
        out["random_runs"].append(runs)
        out["random_mean"].append(float(np.mean(runs)))
    return out
