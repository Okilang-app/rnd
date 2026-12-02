# Data versioning with DVC (+ MinIO)

Large assets (raw data, audio, processed datasets, model weights) are tracked by DVC, never Git.
DVC is not a workspace dependency (keeps CI light); install it as a tool:

```bash
uv tool install "dvc[s3]==3.55.2"
dvc init                              # once, at repo root; commit .dvc/ and .dvcignore
dvc remote add -d minio-lb s3://dvc-learning-behavior
dvc remote modify minio-lb endpointurl http://127.0.0.1:9000
# credentials stay local (not committed):
dvc remote modify --local minio-lb access_key_id "$MINIO_ROOT_USER"
dvc remote modify --local minio-lb secret_access_key "$MINIO_ROOT_PASSWORD"
```

Version a dataset release:

```bash
uv run lb build-dataset --version lb-real-2027-01 --real --created-at 2027-01-15T00:00:00+00:00
dvc add projects/learning-behavior/data/processed/lb-real-2027-01
git add projects/learning-behavior/data/processed/lb-real-2027-01.dvc
git commit -m "data: lb-real-2027-01 (manifest checksum <...>)"
dvc push
```

Speech audio uses a separate remote/bucket (`dvc-speech-recognition`) with restricted access.

Withdrawal / deletion: remove the subject from raw inputs (`rnd_shared.privacy.apply_withdrawals`),
rebuild every derived dataset version that contained them, `dvc push`, then run `dvc gc --cloud`
with the team's retention policy to purge unreferenced blobs. Older Git commits still point to
DVC hashes — garbage collection on the remote is what actually deletes the data.

Status: documented, **not initialised** in this repo yet (DVC not installed on the dev machine).
