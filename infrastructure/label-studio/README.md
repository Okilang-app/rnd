# Label Studio

Labeling configs (paste into *Project → Settings → Labeling Interface → Code*):

| file | project |
|---|---|
| `learning_behavior.xml` | learning-behavior interaction annotation |
| `speech_transcription.xml` | verbatim transcription + segment language |
| `speech_phonemes.xml` | EXPERIMENTAL phoneme error labeling |

## Round trip (manual)

1. `make infra-up`, open http://127.0.0.1:8080 and sign in with `LABEL_STUDIO_USERNAME/PASSWORD`.
2. Create a project, paste the config.
3. Import tasks: `lb export-tasks` → `projects/learning-behavior/data/interim/annotation/tasks.json`;
   `sr export-tasks` → `projects/speech-recognition/data/interim/annotation/tasks.json`.
4. Audio: converted audio must be visible to Label Studio local storage. The compose file mounts
   `projects/speech-recognition/data/interim/audio16k` read-only at `/label-studio/files/speech`;
   add *Local files* storage with absolute path `/label-studio/files/speech` (tasks reference
   `/data/local-files/?d=speech/<recording_id>.wav`).
5. Annotate (≥2 independent annotators on the double-annotation subset; hide others' work).
6. Export → JSON, then `lb import-labels --export <file>` / `sr import-labels --export <file>`.

Rule/ASR suggestions are imported as `predictions` and stored with `origin=model`; they are
never exported as gold. Annotator identities are converted to HMAC pseudonyms on import
(`RND_PSEUDONYM_SECRET`).

Automated round-trip test (opt-in): `LABEL_STUDIO_API_KEY=... uv run pytest -m integration`.
