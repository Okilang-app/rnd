"""Corpus-level WER/CER with explicit substitution/deletion/insertion counts.

WER = (S + D + I) / N_ref_words, summed over the corpus (not averaged per utterance).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from rnd_shared.stats import cluster_bootstrap_ci


@dataclass
class EditCounts:
    sub: int = 0
    dele: int = 0
    ins: int = 0
    ref: int = 0

    def __add__(self, o: EditCounts) -> EditCounts:
        return EditCounts(self.sub + o.sub, self.dele + o.dele, self.ins + o.ins, self.ref + o.ref)

    @property
    def rate(self) -> float:
        if self.ref == 0:
            return float("nan") if (self.ins == 0) else float("inf")
        return (self.sub + self.dele + self.ins) / self.ref

    def as_dict(self) -> dict:
        return {
            "substitutions": self.sub,
            "deletions": self.dele,
            "insertions": self.ins,
            "ref_units": self.ref,
            "rate": self.rate,
        }


def align(ref: Sequence, hyp: Sequence) -> list[tuple[str, object, object]]:
    """Levenshtein alignment -> list of (op, ref_tok, hyp_tok), op in {eq, sub, del, ins}.
    Tie-break order is deterministic: eq/sub, then del, then ins."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=np.int32)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            c = 0 if ref[i - 1] == hyp[j - 1] else 1
            d[i, j] = min(d[i - 1, j - 1] + c, d[i - 1, j] + 1, d[i, j - 1] + 1)
    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("eq" if ref[i - 1] == hyp[j - 1] else "sub", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            ops.append(("del", ref[i - 1], None))
            i -= 1
        else:
            ops.append(("ins", None, hyp[j - 1]))
            j -= 1
    return ops[::-1]


def counts(ref: Sequence, hyp: Sequence) -> EditCounts:
    c = EditCounts(ref=len(ref))
    for op, _, _ in align(ref, hyp):
        if op == "sub":
            c.sub += 1
        elif op == "del":
            c.dele += 1
        elif op == "ins":
            c.ins += 1
    return c


def word_counts(ref: str, hyp: str) -> EditCounts:
    return counts(ref.split(), hyp.split())


def char_counts(ref: str, hyp: str) -> EditCounts:
    return counts(list(" ".join(ref.split())), list(" ".join(hyp.split())))


def corpus(refs: Sequence[str], hyps: Sequence[str], unit: str = "word") -> EditCounts:
    f = word_counts if unit == "word" else char_counts
    total = EditCounts()
    for r, h in zip(refs, hyps, strict=True):
        total = total + f(r, h)
    return total


def corpus_rate_with_ci(refs, hyps, speakers, unit="word", n_boot=300, seed=0) -> dict:
    per = [
        (word_counts if unit == "word" else char_counts)(r, h)
        for r, h in zip(refs, hyps, strict=True)
    ]
    errs = np.array([c.sub + c.dele + c.ins for c in per], dtype=float)
    ref_n = np.array([c.ref for c in per], dtype=float)

    def metric(idx):
        return errs[idx].sum() / ref_n[idx].sum() if ref_n[idx].sum() else float("nan")

    tot = EditCounts()
    for c in per:
        tot = tot + c
    return {
        **tot.as_dict(),
        "n_utterances": len(per),
        "speaker_bootstrap": cluster_bootstrap_ci(speakers, metric, n_boot=n_boot, seed=seed),
    }
