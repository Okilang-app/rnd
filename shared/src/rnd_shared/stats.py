"""Group-level (cluster) bootstrap confidence intervals."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np


def cluster_bootstrap_ci(
    groups: Sequence,
    metric: Callable[[np.ndarray], float],
    n_boot: int = 500,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float]:
    """Resample whole groups (learners/speakers) with replacement.

    `metric(idx)` receives row indices into the original data and returns a scalar.
    Resamples where the metric is undefined (nan/raises ValueError) are skipped and counted.
    """
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    rows_by_group = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    point = float(metric(np.arange(len(groups))))
    rng = np.random.default_rng(seed)
    vals = []
    failed = 0
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([rows_by_group[g] for g in pick])
        try:
            v = float(metric(idx))
        except ValueError:
            failed += 1
            continue
        if np.isnan(v):
            failed += 1
            continue
        vals.append(v)
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2]) if vals else (np.nan, np.nan)
    return {
        "point": point,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_groups": int(len(uniq)),
        "n_boot_ok": len(vals),
        "n_boot_failed": failed,
    }
