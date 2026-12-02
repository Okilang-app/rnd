"""Deterministic JSONL IO, checksums and generic validate/dedupe/quarantine ingestion."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

M = TypeVar("M", bound=BaseModel)


def _default(o: Any) -> Any:
    if isinstance(o, datetime | date):
        return o.isoformat()
    if isinstance(o, Enum):
        return o.value
    if isinstance(o, BaseModel):
        return o.model_dump(mode="json")
    raise TypeError(f"not JSON serializable: {type(o)}")


def dumps(obj: Any) -> str:
    """Canonical JSON: sorted keys, UTF-8 preserved (no \\u escapes for Cyrillic)."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, default=_default)


def write_jsonl(path: str | Path, records: Iterable[Any]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in records:
            if isinstance(r, BaseModel):
                r = r.model_dump(mode="json")
            f.write(dumps(r) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> Iterator[tuple[int, dict | None, str | None]]:
    """Yield (line_number, object_or_None, parse_error_or_None). Never raises on bad lines."""
    with Path(path).open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                yield i, None, f"json_decode_error: {e}"
                continue
            if not isinstance(obj, dict):
                yield i, None, "not_an_object"
                continue
            yield i, obj, None


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass
class IngestResult:
    valid: list = field(default_factory=list)
    quarantined: list[dict] = field(default_factory=list)
    exact_duplicates: int = 0

    def summary(self) -> dict[str, int]:
        return {
            "valid": len(self.valid),
            "quarantined": len(self.quarantined),
            "exact_duplicates_dropped": self.exact_duplicates,
        }


def validate_records(
    raw: Iterable[tuple[int, dict | None, str | None]],
    model: type[M],
    id_field: str,
    source: str,
    extra_checks: Callable[[M], str | None] | None = None,
) -> IngestResult:
    """Validate raw records against a Pydantic model.

    - parse/validation failures -> quarantine with reason
    - exact duplicate (same id, same content) -> dropped (idempotent re-import)
    - conflicting duplicate (same id, different content) -> both later copies quarantined
    - extra_checks (e.g. foreign keys) returning a reason -> quarantine
    """
    res = IngestResult()
    seen: dict[str, str] = {}
    for lineno, obj, err in raw:
        where = f"{source}:{lineno}"
        if err is not None:
            res.quarantined.append({"where": where, "reason": err, "record": None})
            continue
        try:
            rec = model.model_validate(obj)
        except ValidationError as e:
            reasons = "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())
            res.quarantined.append({"where": where, "reason": f"schema: {reasons}", "record": obj})
            continue
        key = str(getattr(rec, id_field))
        canon = dumps(rec.model_dump(mode="json"))
        if key in seen:
            if seen[key] == canon:
                res.exact_duplicates += 1
            else:
                res.quarantined.append(
                    {"where": where, "reason": f"conflicting_duplicate_id: {key}", "record": obj}
                )
            continue
        if extra_checks is not None and (reason := extra_checks(rec)):
            res.quarantined.append({"where": where, "reason": reason, "record": obj})
            continue
        seen[key] = canon
        res.valid.append(rec)
    return res
