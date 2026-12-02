"""Dataset release manifests. Every released dataset version carries one."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from .io import sha256_file

MANIFEST_SCHEMA_VERSION = "manifest-1.0.0"


class FileEntry(BaseModel):
    path: str
    sha256: str
    bytes: int
    records: int | None = None


class DatasetManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    manifest_schema_version: str = MANIFEST_SCHEMA_VERSION
    dataset_name: str
    dataset_version: str
    schema_version: str
    source: str
    license: str
    consent_scope: str
    synthetic: bool
    created_at: datetime
    files: list[FileEntry]
    record_counts: dict[str, int]
    label_distribution: dict[str, dict[str, int]] = Field(default_factory=dict)
    split_policy: str
    split_counts: dict[str, dict[str, int]] = Field(default_factory=dict)
    preprocessing_version: str
    seed: int | None = None
    known_limitations: list[str] = Field(default_factory=list)

    @property
    def content_checksum(self) -> str:
        """Checksum over file checksums only (independent of created_at)."""
        import hashlib

        h = hashlib.sha256()
        for f in sorted(self.files, key=lambda x: x.path):
            h.update(f"{f.path}:{f.sha256}\n".encode())
        return h.hexdigest()


def file_entries(root: Path, paths: list[Path], records: dict[str, int] | None = None):
    records = records or {}
    out = []
    for p in sorted(paths):
        rel = str(p.relative_to(root))
        out.append(
            FileEntry(
                path=rel, sha256=sha256_file(p), bytes=p.stat().st_size, records=records.get(rel)
            )
        )
    return out


def write_manifest(manifest: DatasetManifest, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = manifest.model_dump_json(indent=2)
    path.write_text(data + "\n", encoding="utf-8")


def now_utc() -> datetime:
    return datetime.now(UTC).replace(microsecond=0)
