# Multilingual Speech Intelligence

Kazakh and English (Russian / Kazakh–Russian code-switching as extensions) speech data pipeline:
validated metadata + audio → 16 kHz conversion → Label Studio transcription → double
transcription agreement → speaker-disjoint datasets → ASR evaluation (WER/CER) → active learning
selection. Transcription (*what was said*) is kept separate from pronunciation assessment
(*how it was said*).

**The bundled audio is synthetic NON-SPEECH (tones/noise) and the ASR in the demo is a mock.
Nothing produced by `sr demo` is an ASR benchmark.**

## Quickstart (CPU, offline)
```bash
make setup
uv run sr demo
# step by step
uv run sr fixtures                       # data/fixtures_generated: wavs + recordings/segments JSONL (+ invalid rows)
uv run sr ingest                         # validate, quarantine, convert to 16k mono (originals untouched)
uv run sr export-tasks --simulate        # LS tasks (+ SYNTHETIC double-transcription export)
uv run sr import-labels --allow-dev-secret   # annotator WER/CER, adjudication, gold
uv run sr build-dataset                  # speaker-disjoint splits + manifest
uv run sr evaluate                       # mock ASR -> experiments/runs/mock-asr/{metrics.json,report.md}
uv run sr active-learning --budget 5     # uncertainty vs seeded random selection
uv run sr train                          # prints fine-tuning prerequisites (not implemented yet)
```

### Optional: real Whisper baseline (unexecuted here)
Requires a **licensed** speech dataset ingested with the same manifest format and an explicit
model download:
```bash
uv sync --extra whisper
uv run sr ingest --root /path/to/licensed_corpus
uv run sr build-dataset --version kk-en-pilot-v1
uv run sr evaluate --asr whisper --whisper-size small --allow-download --model-dir ~/models/whisper
```
`sr evaluate --asr whisper` refuses to run on synthetic fixtures. GPU profile: `--device cuda`
(edit `compute_type` in `configs/whisper_baseline.toml`).

## Data contracts (`schemas.py`, schema `sr-1.0.0`)
| record | fields |
|---|---|
| Recording | recording_id, speaker_id (opaque), language (kk/en/ru/kk-ru), native_language_self_reported?, consent_ref?, source, license (allowlist), audio_uri, checksum_sha256, sample_rate, duration_ms, recording_condition, speaking_style (scripted/spontaneous), prompt_text?, synthetic |
| Segment | segment_id, recording_id, start_ms, end_ms, language, verbatim_transcript, normalized_transcript?, word_timestamps[], quality_flags[] |
| PhoneticAnnotation (experimental) | segment_id, lexicon_version, expected/observed phonemes, items[{expected, observed, start/end, label: correct/substitution/deletion/insertion/acceptable_variant/uncertain}], evidence, reviewer |
| FluencyAnnotation | segment_id, pauses_ms[], repetitions, hesitations, rubric_scores? |

Ingest validation: schema, license allowlist, file exists, SHA-256 matches, WAV decodable,
declared vs actual sample rate and duration (±50 ms), segment bounds, overlapping segments
(allowed only with `overlap_speech` flag), NFC text without U+FFFD. Invalid → `data/quarantine`.
Speaker identity or demographics are never inferred from audio.

Example segment:
```json
{"segment_id":"rec0003-s1","recording_id":"rec0003","start_ms":0,"end_ms":1500,"language":"kk",
 "verbatim_transcript":"[hes] Мен қазақ тілін үйре- үйреніп жүрмін.",
 "normalized_transcript":"мен қазақ тілін үйреніп жүрмін"}
```

## Annotation
Guidelines: [docs/transcription_guidelines.md](docs/transcription_guidelines.md). Configs:
`infrastructure/label-studio/speech_transcription.xml`, `speech_phonemes.xml` (experimental).
ASR output may be attached as LS *predictions* only. Double-transcription subset → annotator
WER/CER (raw and normalized) before adjudication; agreement = identical normalized text,
otherwise `needs_review`.

## Evaluation methodology
- Corpus-level WER = (S + D + I) / N_ref words (sums, not utterance means); CER on characters
  (whitespace collapsed). Raw (verbatim incl. tags) and normalized (`normalize.py`, version
  `sr-norm-1.0.0`) both reported.
- Breakdowns per language and recording condition; utterance and speaker counts;
  speaker-level cluster bootstrap 95% CIs.
- Provenance in `metrics.json`: model version, decoding settings, dataset version, normalizer,
  seed, runtime, hardware.
- Splits: speaker-disjoint; recordings with identical audio checksums are forced into one split;
  prompt overlap with train reported in the manifest.
- Pronunciation (`models/pronunciation.py`): alignment-based phoneme classification, PER and
  error-detection P/R/F1 vs gold — **experimental**; needs a validated lexicon, forced aligner and
  expert-reviewed gold. ASR confidence is not used as pronunciation correctness.
- Active learning: uncertainty (1−exp(avg log-prob)) or two-model disagreement vs seeded random at
  equal budgets on a fixed test set (`active_learning.compare_at_budgets`).
Research plan: [docs/evaluation_plan.md](docs/evaluation_plan.md).

## Limitations
No real speech in the repo; mock ASR; pronunciation scoring unvalidated; fine-tuning not
implemented; energy VAD detects energy, not speech; numbers are not verbalized in normalization v1.

## Troubleshooting
- `ffmpeg not found` → `brew install ffmpeg` / `apt install ffmpeg`; otherwise a numpy linear
  resampler is used (marked in `conversion`, lower quality, WAV input only).
- `install the optional extra` → `uv sync --extra whisper`.
- Whisper fails offline → pass `--allow-download` once or `--model-dir` with pre-downloaded weights.
- Label Studio cannot play audio → check local-files storage path (`infrastructure/label-studio/README.md`).
