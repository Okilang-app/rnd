"""Metrics: ROC-AUC, PR-AUC, log loss, Brier, calibration (ECE + reliability bins),
sample sizes, class balance, learner-level bootstrap CIs."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from rnd_shared.stats import cluster_bootstrap_ci


def calibration(y: np.ndarray, p: np.ndarray, bins: int = 10) -> dict:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    table, ece = [], 0.0
    for b in range(bins):
        m = idx == b
        if not m.any():
            continue
        conf, acc = float(p[m].mean()), float(y[m].mean())
        ece += m.mean() * abs(conf - acc)
        table.append(
            {"bin": b, "n": int(m.sum()), "mean_pred": round(conf, 4), "observed": round(acc, 4)}
        )
    return {"ece": round(float(ece), 4), "bins": table}


def binary_metrics(
    y: np.ndarray, p: np.ndarray, groups: np.ndarray | None = None, n_boot: int = 300, seed: int = 0
) -> dict:
    y = np.asarray(y).astype(int)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    two = len(np.unique(y)) == 2
    m = {
        "n": int(len(y)),
        "positive_rate": round(float(y.mean()), 4) if len(y) else None,
        "roc_auc": float(roc_auc_score(y, p)) if two else None,
        "pr_auc": float(average_precision_score(y, p)) if two else None,
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
        "calibration": calibration(y, p),
    }
    if groups is not None and two:
        m["n_learners"] = int(len(np.unique(groups)))
        m["roc_auc_ci"] = cluster_bootstrap_ci(
            groups, lambda i: roc_auc_score(y[i], p[i]), n_boot=n_boot, seed=seed
        )
        m["log_loss_ci"] = cluster_bootstrap_ci(
            groups, lambda i: log_loss(y[i], p[i], labels=[0, 1]), n_boot=n_boot, seed=seed
        )
    return m
