"""Manifest ingestion: schema, license, file existence, checksum, audio format, declared
vs. actual sample rate/duration, segment bounds and overlaps. Invalid -> quarantine.
Valid audio is converted to 16 kHz mono copies; originals are untouched."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import pandas as pd

from rnd_shared.io import read_jsonl, sha256_file, validate_records, write_jsonl

from .audio import convert_to_16k_mono, probe_wav, quality, read_wav
from .normalize import normalize
from .schemas import Recording, Segment

DURATION_TOLERANCE_MS = 50


def resolve(uri: str, audio_root: Path) -> Path:
    if uri.startswith("file://"):
        return Path(uri[7:])
    if "://" in uri:
        raise ValueError(f"remote audio URIs are not fetched by ingest: {uri}")
    return (audio_root / uri).resolve()


def ingest(
    manifest: Path,
    segments: Path | None,
    audio_root: Path,
    out: Path,
    quarantine: Path,
    converted: Path,
) -> dict:
    def audio_check(rec: Recording) -> str | None:
        try:
            p = resolve(rec.audio_uri, audio_root)
        except ValueError as e:
            return str(e)
        if not p.exists():
            return f"missing_audio: {rec.audio_uri}"
        if sha256_file(p) != rec.checksum_sha256:
            return "checksum_mismatch"
        try:
            info = probe_wav(p)
        except Exception as e:  # noqa: BLE001 - any decode failure is a quarantine reason
            return f"unreadable_audio: {type(e).__name__}: {e}"
        if info.sample_rate != rec.sample_rate:
            return f"sample_rate_mismatch: declared {rec.sample_rate}, actual {info.sample_rate}"
        if abs(info.duration_ms - rec.duration_ms) > DURATION_TOLERANCE_MS:
            return f"duration_mismatch: declared {rec.duration_ms}, actual {info.duration_ms}"
        return None

    res = validate_records(
        read_jsonl(manifest), Recording, "recording_id", manifest.name, extra_checks=audio_check
    )
    rows = []
    for rec in res.valid:
        src = resolve(rec.audio_uri, audio_root)
        x, sr = read_wav(src)
        dst = converted / f"{rec.recording_id}.wav"
        conv = convert_to_16k_mono(src, dst)
        rows.append(
            {
                **rec.model_dump(mode="json"),
                "quality": quality(x, sr),
                "converted_uri": str(dst),
                "converted_sha256": sha256_file(dst),
                "conversion": conv["method"],
            }
        )
    out.mkdir(parents=True, exist_ok=True)
    rec_df = pd.DataFrame(rows).sort_values("recording_id").reset_index(drop=True)
    rec_df["quality_flags"] = rec_df["quality"].map(lambda q: q["flags"])
    rec_df.drop(columns=["quality"]).to_parquet(out / "recordings.parquet", index=False)
    write_jsonl(quarantine / "recordings.quarantine.jsonl", res.quarantined)
    summary = {"recordings": res.summary()}

    if segments is not None:
        durations = {r.recording_id: r.duration_ms for r in res.valid}
        seen: dict[str, list[tuple[int, int, str]]] = defaultdict(list)

        def seg_check(s: Segment) -> str | None:
            if s.recording_id not in durations:
                return f"foreign_key: unknown or quarantined recording {s.recording_id}"
            if s.end_ms > durations[s.recording_id] + DURATION_TOLERANCE_MS:
                return "segment_exceeds_recording"
            for a, b, other in seen[s.recording_id]:
                if s.start_ms < b and a < s.end_ms and "overlap_speech" not in s.quality_flags:
                    return f"overlapping_segment_with {other} (flag overlap_speech if genuine)"
            seen[s.recording_id].append((s.start_ms, s.end_ms, s.segment_id))
            return None

        sres = validate_records(
            read_jsonl(segments), Segment, "segment_id", segments.name, extra_checks=seg_check
        )
        srows = []
        for s in sres.valid:
            d = s.model_dump(mode="json")
            if d["normalized_transcript"] is None:
                d["normalized_transcript"] = normalize(s.verbatim_transcript, s.language)
            srows.append(d)
        seg_df = pd.DataFrame(srows).sort_values("segment_id").reset_index(drop=True)
        seg_df.to_parquet(out / "segments.parquet", index=False)
        write_jsonl(quarantine / "segments.quarantine.jsonl", sres.quarantined)
        summary["segments"] = sres.summary()
    return summary
