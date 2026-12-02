"""Audio IO, validation, conversion (16 kHz mono PCM16) and quality checks.

Originals are never modified; converted copies go to a separate directory.
Fixture generator produces NON-SPEECH signals (tones/noise) for pipeline tests only.
"""

from __future__ import annotations

import shutil
import subprocess
import wave
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

TARGET_SR = 16000


@dataclass
class AudioInfo:
    sample_rate: int
    channels: int
    sample_width: int
    n_frames: int

    @property
    def duration_ms(self) -> int:
        return round(1000 * self.n_frames / self.sample_rate)

    def as_dict(self) -> dict:
        return {**asdict(self), "duration_ms": self.duration_ms}


def probe_wav(path: Path) -> AudioInfo:
    with wave.open(str(path), "rb") as w:
        if w.getcomptype() != "NONE":
            raise ValueError(f"unsupported compression {w.getcomptype()}")
        return AudioInfo(w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes())


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    """Return float32 samples in [-1, 1], shape (n, channels)."""
    with wave.open(str(path), "rb") as w:
        sw, ch, sr = w.getsampwidth(), w.getnchannels(), w.getframerate()
        raw = w.readframes(w.getnframes())
    if sw == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2**31
    elif sw == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128) / 128.0
    else:
        raise ValueError(f"unsupported sample width {sw}")
    return x.reshape(-1, ch), sr


def write_wav(path: Path, samples: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    x = samples if samples.ndim == 2 else samples[:, None]
    pcm = (np.clip(x, -1, 1) * 32767).round().astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(x.shape[1])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def generate_fixture(
    path: Path,
    kind: str = "tone",
    sr: int = 44100,
    seconds: float = 1.0,
    channels: int = 1,
    seed: int = 0,
    freq: float = 440.0,
) -> Path:
    """NON-SPEECH fixture. kinds: tone, chirp, noise, silence, clipped."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(sr * seconds)) / sr
    if kind == "tone":
        x = 0.3 * np.sin(2 * np.pi * freq * t)
    elif kind == "chirp":
        x = 0.3 * np.sin(2 * np.pi * (200 + 800 * t / max(seconds, 1e-9)) * t)
    elif kind == "noise":
        x = 0.05 * rng.standard_normal(len(t))
    elif kind == "silence":
        x = np.zeros(len(t))
    elif kind == "clipped":
        x = np.clip(1.5 * np.sin(2 * np.pi * freq * t), -1, 1)
    else:
        raise ValueError(kind)
    if kind in ("tone", "chirp", "clipped"):
        x = x + 0.002 * rng.standard_normal(len(t))  # seeded dither: unique per seed
    write_wav(path, np.repeat(x[:, None], channels, axis=1).astype(np.float32), sr)
    return path


def quality(samples: np.ndarray, sr: int) -> dict:
    mono = samples.mean(axis=1) if samples.ndim == 2 else samples
    rms = float(np.sqrt(np.mean(mono**2))) if len(mono) else 0.0
    frame = max(1, sr // 50)
    n = len(mono) // frame
    fr = mono[: n * frame].reshape(n, frame) if n else np.zeros((0, frame))
    energy = np.sqrt((fr**2).mean(1)) if n else np.zeros(0)
    flags = []
    clip_ratio = float(np.mean(np.abs(mono) >= 0.999)) if len(mono) else 0.0
    silence_ratio = float(np.mean(energy < 1e-3)) if n else 1.0
    if clip_ratio > 0.001:
        flags.append("clipping")
    if rms < 0.005:
        flags.append("low_volume")
    if silence_ratio > 0.95:
        flags.append("mostly_silence")
    return {
        "rms_dbfs": round(20 * np.log10(max(rms, 1e-10)), 2),
        "clip_ratio": round(clip_ratio, 5),
        "silence_ratio": round(silence_ratio, 4),
        "dc_offset": round(float(mono.mean()) if len(mono) else 0.0, 5),
        "flags": flags,
    }


def energy_vad(
    samples: np.ndarray,
    sr: int,
    threshold_db: float = -40.0,
    frame_ms: int = 20,
    min_gap_ms: int = 200,
) -> list[tuple[int, int]]:
    """Simple energy VAD -> [(start_ms, end_ms)]. Not a speech detector: tones count."""
    mono = samples.mean(axis=1) if samples.ndim == 2 else samples
    frame = sr * frame_ms // 1000
    n = len(mono) // frame
    if n == 0:
        return []
    e = 20 * np.log10(np.sqrt((mono[: n * frame].reshape(n, frame) ** 2).mean(1)) + 1e-10)
    active = e > threshold_db
    regions, start = [], None
    for i, a in enumerate(active):
        if a and start is None:
            start = i
        if not a and start is not None:
            regions.append([start * frame_ms, i * frame_ms])
            start = None
    if start is not None:
        regions.append([start * frame_ms, n * frame_ms])
    merged: list[list[int]] = []
    for r in regions:
        if merged and r[0] - merged[-1][1] < min_gap_ms:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return [tuple(r) for r in merged]


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def convert_to_16k_mono(src: Path, dst: Path, use_ffmpeg: bool | None = None) -> dict:
    """Convert to 16 kHz mono PCM16 WAV. Reproducible: bit-exact flags, metadata stripped.
    Falls back to a numpy resampler (WAV input only) when FFmpeg is unavailable."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    use_ffmpeg = ffmpeg_available() if use_ffmpeg is None else use_ffmpeg
    if use_ffmpeg:
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(src),
            "-map_metadata",
            "-1",
            "-fflags",
            "+bitexact",
            "-flags:a",
            "+bitexact",
            "-ac",
            "1",
            "-ar",
            str(TARGET_SR),
            "-sample_fmt",
            "s16",
            "-c:a",
            "pcm_s16le",
            str(dst),
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        method = "ffmpeg"
    else:
        x, sr = read_wav(src)
        mono = x.mean(axis=1)
        if sr != TARGET_SR:
            n_out = round(len(mono) * TARGET_SR / sr)
            mono = np.interp(np.arange(n_out) * sr / TARGET_SR, np.arange(len(mono)), mono)
        write_wav(dst, mono.astype(np.float32), TARGET_SR)
        method = "numpy-linear (fallback; lower quality than ffmpeg)"
    info = probe_wav(dst)
    return {"method": method, **info.as_dict()}
