# Speech research evaluation plan

## RQ1 — Domain adaptation for Kazakh ASR and non-native English ASR
Baseline: faster-whisper small/medium, zero-shot, fixed decoding (beam 5, T=0). Adapted:
XLS-R 300M CTC fine-tuned on the OKI train split (and/or Whisper LoRA). Same speaker-disjoint test
set, reported raw + normalized WER/CER, by language, condition, scripted vs spontaneous, with
speaker-bootstrap CIs. Data: licensed/consented corpus; target ≥20 h kk, ≥10 h non-native en,
≥100 speakers per language before drawing conclusions.

## RQ2 — Phoneme-level pronunciation errors vs acceptable variants
Requires: versioned kk/en lexicons with variant inventories reviewed by linguists; forced
aligner (e.g. MFA or wav2vec2-phoneme); ≥2 expert annotators per item on a calibration set.
Metrics: inter-expert agreement (κ per error type), PER, error detection P/R/F1 with acceptable
variants as negatives, correlation with expert rubric scores. Status: experimental until gold exists.

## RQ3 — Uncertainty sampling for annotation efficiency
Pool/test fixed in advance. At budgets {5, 10, 20, 40}% of the pool compare uncertainty and
disagreement sampling against ≥3 seeded random runs; outcome = test WER after fine-tuning on the
selected labels. Report annotation-hours saved at equal WER with CIs over seeds.

## Reporting rules
Every run records model version, decoding settings, dataset version + manifest checksum,
normalizer version, seed, runtime and hardware. Unavailable benchmarks are listed explicitly as
"not measured".
