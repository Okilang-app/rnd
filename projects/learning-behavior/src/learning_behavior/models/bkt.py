"""Bayesian Knowledge Tracing (Corbett & Anderson 1994), one parameter set per skill,
fitted by grid search maximizing training log-likelihood. Prediction for each event uses
only the learner's earlier observed outcomes on that skill (online forward pass)."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

GRID = {
    "p_init": [0.2, 0.4, 0.6, 0.8],
    "p_learn": [0.02, 0.08, 0.15, 0.3],
    "p_guess": [0.1, 0.2, 0.3, 0.4],
    "p_slip": [0.03, 0.08, 0.15, 0.25],
}


def _forward(obs: np.ndarray, learner: np.ndarray, P: np.ndarray):
    """Vectorized over parameter rows P (k x 4). Returns predictions (n x k) and posterior
    p(known) after the final observation of each learner (dict learner -> (k,))."""
    p_init, p_learn, p_guess, p_slip = P.T
    n = len(obs)
    preds = np.empty((n, len(P)))
    state: dict = {}
    for i in range(n):
        lid = learner[i]
        pk = state.get(lid, p_init)
        p_correct = pk * (1 - p_slip) + (1 - pk) * p_guess
        preds[i] = p_correct
        if obs[i] == 1:
            post = pk * (1 - p_slip) / np.maximum(p_correct, 1e-9)
        else:
            post = pk * p_slip / np.maximum(1 - p_correct, 1e-9)
        state[lid] = post + (1 - post) * p_learn
    return preds, state


class BKT:
    name = "bkt"

    def fit(self, df: pd.DataFrame) -> BKT:
        grid = np.array(list(itertools.product(*GRID.values())))
        grid = grid[grid[:, 2] + grid[:, 3] < 1]  # identifiability: guess + slip < 1
        self.params_: dict[str, dict[str, float]] = {}
        for skill, d in df.sort_values(["learner_id", "timestamp_utc", "event_id"]).groupby(
            "skill"
        ):
            y = d["label"].to_numpy()
            preds, _ = _forward(y, d["learner_id"].to_numpy(), grid)
            p = np.clip(preds, 1e-6, 1 - 1e-6)
            ll = (y[:, None] * np.log(p) + (1 - y[:, None]) * np.log(1 - p)).sum(0)
            best = grid[int(np.argmax(ll))]
            self.params_[skill] = dict(zip(GRID, best.round(4).tolist(), strict=True))
        return self

    def _P(self, skill: str) -> np.ndarray:
        return np.array([list(self.params_[skill].values())])

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Online: each prediction conditions only on earlier rows of `df` for that learner.
        `df` must contain the learner's full graded history in time order up to each event."""
        out = pd.Series(np.nan, index=df.index)
        d = df.sort_values(["learner_id", "timestamp_utc", "event_id"])
        for skill, g in d.groupby("skill"):
            if skill not in self.params_:
                continue
            preds, _ = _forward(g["label"].to_numpy(), g["learner_id"].to_numpy(), self._P(skill))
            out.loc[g.index] = preds[:, 0]
        return out.fillna(0.5).to_numpy()

    def mastery(self, history: pd.DataFrame) -> dict[str, float]:
        """Latent P(known) per skill after a single learner's graded history."""
        out = {}
        for skill, p in self.params_.items():
            g = history[history["skill"] == skill].sort_values(["timestamp_utc", "event_id"])
            if g.empty:
                out[skill] = p["p_init"]
                continue
            _, state = _forward(g["label"].to_numpy(), g["learner_id"].to_numpy(), self._P(skill))
            out[skill] = float(next(iter(state.values()))[0])
        return out
