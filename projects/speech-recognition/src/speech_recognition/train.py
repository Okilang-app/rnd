"""Fine-tuning entry point (XLS-R / wav2vec2 CTC or Whisper).

STATUS: NOT IMPLEMENTED in this phase, intentionally. The research plan requires a measured
Whisper baseline on a licensed Kazakh / non-native English corpus first. This module checks
prerequisites and explains what is missing, instead of pretending to train.
"""

from __future__ import annotations

import importlib.util


def check_prerequisites() -> dict:
    have = {
        m: importlib.util.find_spec(m) is not None
        for m in ("torch", "transformers", "datasets", "faster_whisper")
    }
    gpu = False
    if have["torch"]:
        import torch

        gpu = bool(torch.cuda.is_available() or torch.backends.mps.is_available())
    return {
        "packages": have,
        "accelerator": gpu,
        "implemented": False,
        "next_steps": [
            "1. Obtain licensed speech corpus with consent scope covering model training.",
            "2. Run `sr evaluate --asr whisper` baseline and record results.",
            "3. Implement CTC fine-tuning (XLS-R 300M) on speaker-disjoint train split.",
            "4. Compare against baseline on the identical fixed test split.",
        ],
    }
