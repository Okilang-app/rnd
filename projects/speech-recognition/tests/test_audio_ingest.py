import numpy as np
import pandas as pd
import pytest

from rnd_shared.io import read_jsonl, sha256_file
from speech_recognition.audio import (
    convert_to_16k_mono,
    energy_vad,
    ffmpeg_available,
    generate_fixture,
    probe_wav,
    quality,
    read_wav,
)


def test_invalid_files_quarantined(fx):
    s = fx["summary"]
    assert s["recordings"]["quarantined"] == fx["meta"]["recordings_invalid"]
    assert s["recordings"]["valid"] == fx["meta"]["recordings_valid"]
    assert s["segments"]["quarantined"] == fx["meta"]["segments_invalid"]
    reasons = {
        o["reason"].split(":")[0]
        for _, o, _ in read_jsonl(fx["root"] / "q/recordings.quarantine.jsonl")
    }
    assert {
        "missing_audio",
        "checksum_mismatch",
        "sample_rate_mismatch",
        "unreadable_audio",
        "duration_mismatch",
        "schema",
    } == reasons


def test_converted_audio_is_16k_mono(fx):
    recs = pd.read_parquet(fx["root"] / "ing/recordings.parquet")
    for uri in recs["converted_uri"].head(10):
        info = probe_wav(uri)
        assert (info.sample_rate, info.channels, info.sample_width) == (16000, 1, 2)


@pytest.mark.parametrize(
    "use_ffmpeg",
    [
        False,
        pytest.param(
            True, marks=pytest.mark.skipif(not ffmpeg_available(), reason="ffmpeg not installed")
        ),
    ],
)
def test_conversion_reproducible(tmp_path, use_ffmpeg):
    src = generate_fixture(tmp_path / "s.wav", "chirp", sr=44100, channels=2, seconds=0.5)
    before = sha256_file(src)
    convert_to_16k_mono(src, tmp_path / "a.wav", use_ffmpeg=use_ffmpeg)
    convert_to_16k_mono(src, tmp_path / "b.wav", use_ffmpeg=use_ffmpeg)
    assert sha256_file(tmp_path / "a.wav") == sha256_file(tmp_path / "b.wav")
    assert sha256_file(src) == before  # original untouched
    assert abs(probe_wav(tmp_path / "a.wav").duration_ms - 500) <= 1


def test_quality_and_vad(tmp_path):
    x, sr = read_wav(generate_fixture(tmp_path / "c.wav", "clipped", sr=16000))
    assert "clipping" in quality(x, sr)["flags"]
    x, sr = read_wav(generate_fixture(tmp_path / "z.wav", "silence", sr=16000))
    assert "mostly_silence" in quality(x, sr)["flags"]
    tone = np.concatenate([np.zeros(8000), 0.3 * np.sin(np.arange(16000) / 5), np.zeros(8000)])
    regions = energy_vad(tone.astype(np.float32), 16000)
    assert len(regions) == 1 and abs(regions[0][0] - 500) <= 20
