"""Speaker-disjoint splits. Recordings with identical audio checksums are forced into the
same split (connected components over speaker<->checksum) to prevent duplicate leakage."""

from __future__ import annotations

import hashlib
from collections import defaultdict

SPLIT_POLICY = (
    "speaker-disjoint 70/15/15 by sha256(seed:component) where components join "
    "speakers sharing identical audio checksums; prompt overlap reported"
)


def _components(recordings: list[dict]) -> dict[str, str]:
    parent: dict[str, str] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for r in recordings:
        union(f"spk:{r['speaker_id']}", f"sum:{r['checksum_sha256']}")
    return {r["speaker_id"]: find(f"spk:{r['speaker_id']}") for r in recordings}


def speaker_split(
    recordings: list[dict], seed: int = 0, val: float = 0.15, test: float = 0.15
) -> dict[str, str]:
    """Return recording_id -> split."""
    comp = _components(recordings)
    out = {}
    for r in recordings:
        h = hashlib.sha256(f"{seed}:{comp[r['speaker_id']]}".encode()).hexdigest()
        b = int(h[:12], 16) / 16**12
        out[r["recording_id"]] = "test" if b < test else "val" if b < test + val else "train"
    return out


def duplicate_audio(recordings: list[dict]) -> list[list[str]]:
    by = defaultdict(list)
    for r in recordings:
        by[r["checksum_sha256"]].append(r["recording_id"])
    return sorted(sorted(v) for v in by.values() if len(v) > 1)


def prompt_overlap(recordings: list[dict], split: dict[str, str]) -> dict:
    by: dict[str, set] = defaultdict(set)
    for r in recordings:
        if r.get("prompt_text"):
            by[split[r["recording_id"]]].add(r["prompt_text"])
    tr = by.get("train", set())
    return {
        s: {"prompts": len(p), "shared_with_train": len(p & tr)}
        for s, p in sorted(by.items())
        if s != "train"
    }
