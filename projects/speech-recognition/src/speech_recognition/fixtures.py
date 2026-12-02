"""SYNTHETIC fixtures: NON-SPEECH audio (tones/noise) paired with hand-written text so the
pipeline can run offline. These are NOT speech benchmarks and must never be reported as such.
"""

from __future__ import annotations

import json
from pathlib import Path

from rnd_shared.io import sha256_file, write_jsonl

from .audio import generate_fixture, probe_wav

TEXTS = {
    "kk": [
        "Сәлеметсіз бе, менің атым Айгүл.",
        "Бүгін ауа райы өте жақсы.",
        "[hes] Мен қазақ тілін үйре- үйреніп жүрмін.",
        "Кітапхана қай жерде орналасқан?",
        "Рахмет, сау болыңыз!",
        "Біз ертең Алматыға барамыз.",
    ],
    "en": [
        "I would like a cup of tea, please.",
        "The train leaves at 7 o'clock.",
        "She is [hes] reading a book in the park.",
        "Where is the nearest bank?",
        "Thank you very much for your help.",
        "We are going to the museum tomorrow.",
    ],
    "kk-ru": ["Мен сегодня жұмысқа барамын.", "Давай ертең кездесейік."],
}
CONDITIONS = ["quiet_room", "noisy", "studio", "telephone"]


def build(out: Path, n_speakers: int = 20, seed: int = 0) -> dict:
    audio_dir = out / "audio"
    recs, segs = [], []
    langs = ["kk", "en"]
    k = 0
    for s in range(n_speakers):
        spk = f"spk{s:03d}"
        lang = langs[s % 2]
        texts = TEXTS[lang] + (TEXTS["kk-ru"] if lang == "kk" and s % 4 == 0 else [])
        for text in texts[:4] if s % 3 else texts:
            k += 1
            rid = f"rec{k:04d}"
            sr = [16000, 22050, 44100][k % 3]
            ch = 2 if k % 5 == 0 else 1
            kind = ["tone", "chirp", "noise"][k % 3]
            p = generate_fixture(
                audio_dir / f"{rid}.wav",
                kind=kind,
                sr=sr,
                channels=ch,
                seconds=1.0 + (k % 4) * 0.25,
                seed=seed + k,
                freq=220 + 20 * (k % 10),
            )
            info = probe_wav(p)
            seg_lang = "kk-ru" if text in TEXTS["kk-ru"] else lang
            recs.append(
                {
                    "recording_id": rid,
                    "speaker_id": spk,
                    "language": seg_lang,
                    "source": "synthetic tone fixture",
                    "license": "synthetic-test-fixture",
                    "audio_uri": f"audio/{rid}.wav",
                    "checksum_sha256": sha256_file(p),
                    "sample_rate": info.sample_rate,
                    "duration_ms": info.duration_ms,
                    "recording_condition": CONDITIONS[k % 4],
                    "speaking_style": "spontaneous" if "[hes]" in text else "scripted",
                    "prompt_text": text.replace("[hes] ", "").replace("үйре- ", ""),
                    "synthetic": True,
                }
            )
            segs.append(
                {
                    "segment_id": f"{rid}-s1",
                    "recording_id": rid,
                    "start_ms": 0,
                    "end_ms": info.duration_ms,
                    "language": seg_lang,
                    "verbatim_transcript": text,
                }
            )
    # duplicate audio uploaded under a different speaker -> must land in the same split
    dup = dict(recs[0], recording_id="rec9001", speaker_id="spk900")
    recs.append(dup)
    segs.append(dict(segs[0], segment_id="rec9001-s1", recording_id="rec9001"))
    good = len(recs)
    # deliberately invalid rows (quarantine demo)
    bad_audio = audio_dir / "corrupt.wav"
    bad_audio.write_bytes(b"this is not a wav file")
    base = dict(recs[1])
    invalid = [
        dict(base, recording_id="bad001", audio_uri="audio/does_not_exist.wav"),
        dict(base, recording_id="bad002", checksum_sha256="0" * 64),
        dict(base, recording_id="bad003", sample_rate=48000),
        dict(base, recording_id="bad004", license="scraped-from-youtube"),
        dict(
            base,
            recording_id="bad005",
            audio_uri="audio/corrupt.wav",
            checksum_sha256=sha256_file(bad_audio),
        ),
        dict(base, recording_id="bad006", duration_ms=base["duration_ms"] + 5000),
    ]
    bad_segs = [
        {
            "segment_id": "badseg1",
            "recording_id": recs[2]["recording_id"],
            "start_ms": 500,
            "end_ms": 400,
            "language": "en",
            "verbatim_transcript": "x",
        },
        {
            "segment_id": "badseg2",
            "recording_id": recs[2]["recording_id"],
            "start_ms": 0,
            "end_ms": 300,
            "language": "en",
            "verbatim_transcript": "overlap",
        },
        {
            "segment_id": "badseg3",
            "recording_id": "bad001",
            "start_ms": 0,
            "end_ms": 300,
            "language": "en",
            "verbatim_transcript": "orphan",
        },
        {
            "segment_id": "badseg4",
            "recording_id": recs[3]["recording_id"],
            "start_ms": 0,
            "end_ms": 300,
            "language": "kk",
            "verbatim_transcript": "Сәлем �",
        },
    ]
    write_jsonl(out / "recordings.jsonl", recs + invalid)
    write_jsonl(out / "segments.jsonl", segs + bad_segs)
    (out / "README.txt").write_text(
        "SYNTHETIC NON-SPEECH FIXTURES. Audio is tones/noise; transcripts are hand-written.\n"
        "For pipeline tests only. Not a speech benchmark.\n",
        encoding="utf-8",
    )
    meta = {
        "recordings_valid": good,
        "recordings_invalid": len(invalid),
        "segments": len(segs),
        "segments_invalid": len(bad_segs),
    }
    (out / "fixture_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta
