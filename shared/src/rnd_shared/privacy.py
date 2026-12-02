"""Privacy controls: keyed pseudonyms, withdrawal propagation, retention.

Pseudonymization is NOT anonymization: pseudonymous research data remains personal data
under most regimes. The secret and any identity mapping must live outside research storage.
"""

from __future__ import annotations

import hashlib
import hmac
import os
from collections.abc import Iterable
from datetime import datetime, timedelta
from typing import Any

DEV_SECRET = "insecure-dev-secret-for-synthetic-data-only"


class Pseudonymizer:
    def __init__(self, secret: str):
        if not secret:
            raise ValueError("empty pseudonym secret")
        self._key = secret.encode()

    @classmethod
    def from_env(cls, allow_dev: bool = False) -> Pseudonymizer:
        secret = os.environ.get("RND_PSEUDONYM_SECRET", "")
        if not secret or secret.startswith("change-me"):
            if not allow_dev:
                raise RuntimeError(
                    "RND_PSEUDONYM_SECRET not set; refusing to pseudonymize real identifiers"
                )
            secret = DEV_SECRET
        return cls(secret)

    def pseudonym(self, raw_id: str, prefix: str = "id", length: int = 12) -> str:
        digest = hmac.new(self._key, raw_id.encode(), hashlib.sha256).hexdigest()
        return f"{prefix}_{digest[:length]}"


def apply_withdrawals(
    records: Iterable[dict[str, Any]], withdrawn: set[str], id_fields: Iterable[str]
) -> tuple[list[dict[str, Any]], int]:
    """Drop every record referencing a withdrawn subject in any of `id_fields`.
    Returns (kept, removed_count). Callers must also rebuild derived datasets."""
    fields = list(id_fields)
    kept, removed = [], 0
    for r in records:
        if any(str(r.get(f)) in withdrawn for f in fields):
            removed += 1
        else:
            kept.append(r)
    return kept, removed


def apply_retention(
    records: Iterable[dict[str, Any]], ts_field: str, max_age_days: int, now: datetime
) -> tuple[list[dict[str, Any]], int]:
    cutoff = now - timedelta(days=max_age_days)
    kept, removed = [], 0
    for r in records:
        ts = r[ts_field]
        if isinstance(ts, str):
            ts = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        if ts < cutoff:
            removed += 1
        else:
            kept.append(r)
    return kept, removed
