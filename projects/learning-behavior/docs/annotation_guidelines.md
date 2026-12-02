# Annotation guidelines — learning behavior (taxonomy lb-taxonomy-1.0.0)

Label what is **observable** in the logged interaction. Do not infer motivation, personality,
ability or any psychological trait. If the evidence does not support a label, choose
`insufficient_evidence` rather than guessing.

## 1. Observable behavior (one)
| label | definition | example | counterexample |
|---|---|---|---|
| independent_correct | correct on first attempt, no hints | attempt=1, hints=0, correct | correct after a hint → hint_assisted |
| hint_assisted | correct after ≥1 hint on this attempt | hints=1, correct | hint requested but answer wrong → incomplete/repeated_attempt |
| repeated_attempt | attempt_index > 1 (any outcome) | second try after an error | first attempt that is wrong → incomplete |
| skipped | learner skipped the item | event_type=skip | blank response submitted → incomplete |
| incomplete | submitted but not correct, or not gradable | wrong first attempt; empty answer | — |

## 2. Error categories (multiple allowed; only for incorrect responses)
| label | use when | example (target → response) | not this |
|---|---|---|---|
| lexical_selection | wrong word with plausible meaning/form | "make a photo" for "take a photo" | misspelled right word → spelling |
| morphology | wrong inflection/case/agreement/tense | "goed"; kk "кітапта" for "кітапқа" | wrong word order → syntax |
| syntax | word order / structure | "I yesterday went" | single wrong ending → morphology |
| spelling | right word, wrong orthography | "recieve" | wrong word → lexical_selection |
| comprehension | answer shows the prompt/text was misunderstood | answers a different question | random guess with no evidence → unknown |
| other | identifiable error not covered above | punctuation-only error if graded | — |
| unknown | wrong, but cause cannot be determined | empty or unrelated answer | — |

## 3. Skills (multiple allowed)
Roots: vocabulary, grammar, listening, reading, speaking. Subskills use `root.subskill`
(versioned; propose new ones to the taxonomy owner, do not invent ad hoc).

## 4. Evidence and certainty
Quote the part of the response that supports the label. Mark `uncertain` when two labels are
plausible; mark `insufficient_evidence` when the log does not allow a decision.

## 5. Process
- Double annotation on a random ≥20% subset; annotators work independently (hide others' labels).
- Rule pre-annotations are suggestions; confirm or correct them.
- Agreement is reported before adjudication (Cohen κ behavior; per-label κ + positive agreement
  for errors). Target κ ≥ 0.6 before scaling; revise guidelines if lower.
- Disagreements are adjudicated by a reviewer; decision and rationale go into revision history.
