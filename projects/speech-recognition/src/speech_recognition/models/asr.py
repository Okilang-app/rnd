"""ASR adapters.

- MockASR: deterministic offline stand-in used in CI and demos. NOT a model; its output is a
  seeded perturbation of the reference and must never be reported as ASR performance.
- WhisperASR: local faster-whisper baseline. Model download is explicit: pass
  allow_download=True (CLI: --allow-download) or pre-populate the model directory.
"""

from __future__ import annotations

import hashlib
import platform
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from ..normalize import normalize


@dataclass
class ASRResult:
    text: str
    avg_logprob: float | None
    model_version: str
    decoding: dict = field(default_factory=dict)
    runtime_s: float = 0.0
    segments: list[dict] = field(default_factory=list)


class ASRAdapter(Protocol):
    model_version: str

    def transcribe(self, audio: Path, language: str | None = None) -> ASRResult: ...


class MockASR:
    model_version = "mock-asr-0 (NOT A MODEL)"

    def __init__(self, references: dict[str, str], error_rate: float = 0.15, seed: int = 0):
        self.references, self.error_rate, self.seed = references, error_rate, seed

    def transcribe(self, audio: Path, language: str | None = None) -> ASRResult:
        key = Path(audio).stem
        h = int(hashlib.sha256(f"{self.seed}:{key}".encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(h)
        words = normalize(self.references.get(key, ""), language or "en").split()
        out = []
        for w in words:
            r = rng.random()
            if r < self.error_rate / 3:
                continue  # deletion
            if r < 2 * self.error_rate / 3:
                out.append(w[::-1])  # substitution
                continue
            out.append(w)
            if r > 1 - self.error_rate / 3:
                out.append("uh")  # insertion
        n_err = abs(len(out) - len(words)) + sum(a != b for a, b in zip(out, words, strict=False))
        return ASRResult(
            text=" ".join(out),
            avg_logprob=float(-0.1 - 0.3 * n_err / max(len(words), 1) - 0.05 * rng.random()),
            model_version=self.model_version,
            decoding={"mock": True},
        )


class WhisperASR:
    def __init__(
        self,
        model_size: str = "small",
        model_dir: Path | None = None,
        device: str = "cpu",
        compute_type: str = "int8",
        beam_size: int = 5,
        allow_download: bool = False,
    ):
        try:
            from faster_whisper import WhisperModel  # type: ignore
        except ImportError as e:
            raise RuntimeError("install the optional extra: uv sync --extra whisper") from e
        self.decoding = {
            "beam_size": beam_size,
            "temperature": 0.0,
            "condition_on_previous_text": False,
            "vad_filter": False,
        }
        self.model_version = f"faster-whisper-{model_size}-{compute_type}"
        self.model = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
            download_root=str(model_dir) if model_dir else None,
            local_files_only=not allow_download,
        )

    def transcribe(self, audio: Path, language: str | None = None) -> ASRResult:
        lang = None if language in (None, "kk-ru") else language
        t0 = time.time()
        segs, _info = self.model.transcribe(str(audio), language=lang, **self.decoding)
        segs = list(segs)
        text = " ".join(s.text.strip() for s in segs)
        lp = float(np.mean([s.avg_logprob for s in segs])) if segs else None
        return ASRResult(
            text=text,
            avg_logprob=lp,
            model_version=self.model_version,
            decoding={**self.decoding, "language": lang},
            runtime_s=time.time() - t0,
            segments=[{"start": s.start, "end": s.end, "text": s.text} for s in segs],
        )


def hardware() -> dict:
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
    }
