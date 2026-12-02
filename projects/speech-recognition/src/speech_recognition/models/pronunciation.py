"""EXPERIMENTAL pronunciation scoring prototype.

Scope: given expected and observed phoneme sequences (from expert annotation or a future
forced aligner), align them and classify each position. A validated language-specific
lexicon and acoustic model are REQUIRED before any claim about real phoneme accuracy.
ASR confidence is NOT used as pronunciation correctness.
"""

from __future__ import annotations

from typing import Protocol

from ..metrics import align

STATUS = "experimental — not expert-validated"

# Illustrative acceptable-variant pairs. Must be replaced by a reviewed variant inventory.
ACCEPTABLE_VARIANTS: dict[str, set[frozenset[str]]] = {
    "en": {frozenset({"ɹ", "r"}), frozenset({"ɒ", "ɑ"}), frozenset({"t", "ɾ"})},
    "kk": {frozenset({"q", "k"}), frozenset({"ʁ", "ɣ"})},
}


class Aligner(Protocol):
    """Forced aligner interface (e.g. MFA / wav2vec2-phoneme). Not implemented here."""

    def align(self, audio_path: str, expected_phonemes: list[str], language: str) -> list[dict]: ...


def classify(expected: list[str], observed: list[str], language: str = "en") -> list[dict]:
    variants = ACCEPTABLE_VARIANTS.get(language, set())
    out = []
    for op, e, o in align(expected, observed):
        if op == "eq":
            label = "correct"
        elif op == "sub":
            label = "acceptable_variant" if frozenset({e, o}) in variants else "substitution"
        elif op == "del":
            label = "deletion"
        else:
            label = "insertion"
        out.append({"expected": e, "observed": o, "label": label})
    return out


def phoneme_error_rate(expected: list[str], observed: list[str], language: str = "en") -> float:
    items = classify(expected, observed, language)
    errs = sum(i["label"] in ("substitution", "deletion", "insertion") for i in items)
    return errs / max(len(expected), 1)


def detection_prf(gold: list[list[str]], pred: list[list[str]]) -> dict:
    """Error detection P/R/F1 over aligned positions. Inputs: per-utterance label lists
    (same lengths). Positive class = true pronunciation error (sub/del/ins);
    acceptable variants and correct are negatives; `uncertain` gold positions are excluded."""
    tp = fp = fn = 0
    neg = {"correct", "acceptable_variant"}
    for g_seq, p_seq in zip(gold, pred, strict=True):
        for g, p in zip(g_seq, p_seq, strict=True):
            if g == "uncertain":
                continue
            ge, pe = g not in neg, p not in neg
            tp += ge and pe
            fp += (not ge) and pe
            fn += ge and not pe
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if tp else 0.0
    return {
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "status": STATUS,
    }
