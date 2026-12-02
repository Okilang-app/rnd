"""OPTIONAL Deep Knowledge Tracing (Piech et al. 2015) — requires `uv sync --extra dkt`.

Not part of the default pipeline: add only after baselines are validated. GRU over
(skill, correctness) one-hot inputs; output at step t predicts correctness at t+1 for the
skill of event t+1, so step t never sees its own label.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..features import SKILLS


def _require_torch():
    try:
        import torch  # noqa: F401
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("DKT needs PyTorch: uv sync --extra dkt") from e
    import torch

    return torch


class DKT:
    name = "dkt"

    def __init__(
        self,
        hidden: int = 32,
        epochs: int = 5,
        lr: float = 1e-2,
        seed: int = 0,
        device: str = "cpu",
    ):
        self.hidden, self.epochs, self.lr, self.seed, self.device = hidden, epochs, lr, seed, device

    def _seqs(self, df):
        k = len(SKILLS)
        sidx = {s: i for i, s in enumerate(SKILLS)}
        for _, g in df.sort_values(["learner_id", "timestamp_utc", "event_id"]).groupby(
            "learner_id", sort=True
        ):
            sk = g["skill"].map(sidx).to_numpy()
            y = g["label"].to_numpy().astype(int)
            x = np.zeros((len(g), 2 * k), dtype=np.float32)
            x[np.arange(len(g)), sk + k * y] = 1.0
            yield g.index.to_numpy(), sk, y, x

    def fit(self, df: pd.DataFrame) -> DKT:
        torch = _require_torch()
        torch.manual_seed(self.seed)
        k = len(SKILLS)
        self.rnn_ = torch.nn.GRU(2 * k, self.hidden, batch_first=True).to(self.device)
        self.out_ = torch.nn.Linear(self.hidden, k).to(self.device)
        opt = torch.optim.Adam([*self.rnn_.parameters(), *self.out_.parameters()], lr=self.lr)
        seqs = list(self._seqs(df))
        for _ in range(self.epochs):
            for _, sk, y, x in seqs:
                if len(y) < 2:
                    continue
                h, _ = self.rnn_(torch.tensor(x[None, :-1], device=self.device))
                logits = self.out_(h)[0]
                tgt_sk = torch.tensor(sk[1:], device=self.device)
                lo = logits.gather(1, tgt_sk[:, None])[:, 0]
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    lo, torch.tensor(y[1:], dtype=torch.float32, device=self.device)
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        torch = _require_torch()
        out = pd.Series(0.5, index=df.index)
        with torch.no_grad():
            for idx, sk, _y, x in self._seqs(df):
                if len(idx) < 2:
                    continue
                h, _ = self.rnn_(torch.tensor(x[None, :-1], device=self.device))
                p = torch.sigmoid(self.out_(h)[0]).cpu().numpy()
                out.loc[idx[1:]] = p[np.arange(len(idx) - 1), sk[1:]]
        return out.to_numpy()
