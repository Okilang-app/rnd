# Transcription guidelines (verbatim, v1)

Transcribe **what was actually said**, not what the prompt says. Never replace a learner's
utterance with the expected sentence.

| phenomenon | convention | example |
|---|---|---|
| hesitation / filled pause | `[hes]` | `[hes] мен барамын` |
| partial word | word fragment + `-` | `үйре- үйреніп` |
| repetition | write every repetition | `the the train` |
| unintelligible | `[unclear]` | `I want [unclear] please` |
| noise / laughter | `[noise]`, `[laugh]` | |
| mispronounced but identifiable word | write the intended word in standard spelling; mark pronunciation separately in the phoneme project | |
| code-switching | write each word in its own script; region language `kk-ru` | `Мен сегодня жұмысқа барамын` |
| numbers | as spoken in words if clearly spoken as words; digits only if unclear | |

Kazakh letters must be preserved exactly: ә ғ қ ң ө ұ ү һ і (never substitute Russian look-alikes
or Latin). Text is stored NFC. Punctuation: sentence-final only; casing as standard orthography.

Segments: one region per continuous utterance; boundaries at pauses > 300 ms where possible;
mark `overlap_speech`, `clipping`, `low_volume`, `background_noise`, `truncated`,
`unintelligible` flags per region.

Quality control: ≥10% double-transcribed blind; report annotator WER/CER; retrain annotators
when normalized WER between annotators > 10% on scripted speech.

Phoneme labeling is a separate task performed only by trained linguistic reviewers.
