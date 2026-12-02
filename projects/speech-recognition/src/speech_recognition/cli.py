"""`sr` command line interface for the speech pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from rnd_shared.annotation import adjudicate, export_approved
from rnd_shared.io import write_jsonl
from rnd_shared.labelstudio import load_export, write_tasks
from rnd_shared.manifest import DatasetManifest, file_entries, now_utc, write_manifest
from rnd_shared.privacy import Pseudonymizer

from . import annotation as ann
from .normalize import NORMALIZER_VERSION
from .schemas import SCHEMA_VERSION
from .splits import SPLIT_POLICY, duplicate_audio, prompt_overlap, speaker_split

PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / "data"
D = {
    "fixtures": DATA / "fixtures_generated",
    "ingested": DATA / "interim" / "ingested",
    "converted": DATA / "interim" / "audio16k",
    "quarantine": DATA / "quarantine",
    "annotation": DATA / "interim" / "annotation",
    "dataset": DATA / "processed" / "sr-synthetic-v1",
    "run": PROJECT / "experiments" / "runs" / "mock-asr",
}


def _p(x) -> Path:
    return Path(x)


def cmd_fixtures(a):
    from .fixtures import build

    print(json.dumps(build(_p(a.out), seed=a.seed), indent=2))
    print("NOTE: synthetic NON-SPEECH audio; for pipeline tests only.")


def cmd_ingest(a):
    from .ingest import ingest

    root = _p(a.root)
    s = ingest(
        root / "recordings.jsonl",
        root / "segments.jsonl",
        root,
        _p(a.out),
        _p(a.quarantine),
        _p(a.converted),
    )
    print(json.dumps(s, indent=2))


def cmd_export_tasks(a):
    recs = pd.read_parquet(_p(a.ingested) / "recordings.parquet").to_dict("records")
    tasks = ann.build_tasks(recs)
    out = _p(a.out)
    write_tasks(out / "tasks.json", tasks)
    print(
        f"wrote {len(tasks)} tasks -> {out / 'tasks.json'}\nconfig: "
        f"{ann.config_path('speech_transcription.xml')}"
    )
    if a.simulate:
        segs = pd.read_parquet(_p(a.ingested) / "segments.parquet")
        refs = {s["recording_id"]: s for s in segs.to_dict("records")}
        export = ann.simulate_double_transcription(
            [t for t in tasks if t["data"]["recording_id"] in refs], refs, seed=a.seed
        )
        write_tasks(out / "label_studio_export.json", export)
        print(
            f"SYNTHETIC simulated double-transcription export -> {out / 'label_studio_export.json'}"
        )


def cmd_import_labels(a):
    pseudo = Pseudonymizer.from_env(allow_dev=a.allow_dev_secret)
    records, q = ann.import_export(load_export(_p(a.export)), pseudo)
    out = _p(a.out)
    human = [r for r in records if r.origin == "human"]
    agreement = ann.annotator_agreement(human)
    outcome = adjudicate(human, key=ann.label_key)
    gold = export_approved(outcome.gold)
    write_jsonl(out / "annotations_all.jsonl", records)
    write_jsonl(out / "annotations.quarantine.jsonl", q)
    write_jsonl(out / "gold.jsonl", gold)
    write_jsonl(out / "needs_review.jsonl", [{"task_id": t} for t in outcome.needs_review])
    rep = {
        "records": len(records),
        "human": len(human),
        "quarantined": len(q),
        "gold": len(gold),
        "needs_review": len(outcome.needs_review),
        "agreement": agreement,
    }
    (out / "agreement.json").write_text(
        json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {k: v for k, v in rep.items() if k != "agreement"}
            | {"annotator_normalized_wer": agreement.get("normalized_wer", {}).get("rate")},
            indent=2,
        )
    )


def cmd_build_dataset(a):
    ing = _p(a.ingested)
    recs = pd.read_parquet(ing / "recordings.parquet")
    segs = pd.read_parquet(ing / "segments.parquet")
    rl = recs.to_dict("records")
    split = speaker_split(rl, seed=a.seed)
    out = _p(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "splits.json").write_text(json.dumps(split, indent=0, sort_keys=True) + "\n")
    recs.assign(split=recs["recording_id"].map(split)).to_parquet(
        out / "recordings.parquet", index=False
    )
    segs.assign(split=segs["recording_id"].map(split)).to_parquet(
        out / "segments.parquet", index=False
    )
    synthetic = bool(recs["synthetic"].all())
    counts = {
        s: {
            "recordings": int((recs["recording_id"].map(split) == s).sum()),
            "speakers": int(recs.loc[recs["recording_id"].map(split) == s, "speaker_id"].nunique()),
        }
        for s in ("train", "val", "test")
    }
    m = DatasetManifest(
        dataset_name="speech-recognition",
        dataset_version=a.version,
        schema_version=SCHEMA_VERSION,
        source=", ".join(sorted(recs["source"].unique())),
        license=", ".join(sorted(recs["license"].unique())),
        consent_scope="n/a (synthetic)" if synthetic else "see consent_ref per recording",
        synthetic=synthetic,
        created_at=now_utc(),
        files=file_entries(
            out, [out / "splits.json", out / "recordings.parquet", out / "segments.parquet"]
        ),
        record_counts={
            "recordings": len(recs),
            "segments": len(segs),
            "speakers": int(recs["speaker_id"].nunique()),
        },
        label_distribution={
            "language": {
                str(k): int(v) for k, v in segs["language"].value_counts().sort_index().items()
            },
            "recording_condition": {
                str(k): int(v)
                for k, v in recs["recording_condition"].value_counts().sort_index().items()
            },
        },
        split_policy=SPLIT_POLICY,
        split_counts=counts,
        preprocessing_version=f"audio16k-ffmpeg; {NORMALIZER_VERSION}",
        seed=a.seed,
        known_limitations=[
            "SYNTHETIC NON-SPEECH audio; transcripts hand-written"
            if synthetic
            else "see data card",
            f"duplicate audio groups: {duplicate_audio(rl)}",
            f"prompt overlap vs train: {prompt_overlap(rl, split)}",
        ],
    )
    write_manifest(m, out / "manifest.json")
    print(
        json.dumps(
            {
                "split_counts": counts,
                "duplicates": duplicate_audio(rl),
                "prompt_overlap": prompt_overlap(rl, split),
            },
            indent=2,
        )
    )


def cmd_evaluate(a):
    from .evaluate import evaluate

    ds = _p(a.dataset)
    recs = pd.read_parquet(ds / "recordings.parquet")
    segs = pd.read_parquet(ds / "segments.parquet")
    split = json.loads((ds / "splits.json").read_text())
    manifest = json.loads((ds / "manifest.json").read_text())
    if a.asr == "mock":
        from .models.asr import MockASR

        refs = dict(zip(segs["recording_id"], segs["verbatim_transcript"], strict=True))
        asr = MockASR(refs, seed=a.seed)
    else:
        if manifest["synthetic"]:
            sys.exit(
                "refusing to run a real ASR model on synthetic tone fixtures: "
                "point --dataset at a licensed speech dataset"
            )
        from .models.asr import WhisperASR

        asr = WhisperASR(
            a.whisper_size,
            model_dir=_p(a.model_dir) if a.model_dir else None,
            device=a.device,
            allow_download=a.allow_download,
        )
    r = evaluate(
        asr,
        segs,
        recs,
        split,
        _p(a.out),
        manifest["dataset_version"],
        seed=a.seed,
        eval_split=a.split,
        is_mock=a.asr == "mock",
    )
    print((_p(a.out) / "report.md").read_text())
    return r


def cmd_active_learning(a):
    from .active_learning import rank_random, rank_uncertainty, uncertainty_from_logprob

    hyp = pd.read_json(_p(a.run) / "hypotheses.jsonl", lines=True)
    scores = {r.segment_id: uncertainty_from_logprob(r.avg_logprob) for r in hyp.itertuples()}
    ids = list(scores)
    print(
        json.dumps(
            {
                "budget": a.budget,
                "uncertainty_selection": rank_uncertainty(ids, scores)[: a.budget],
                "random_selection": rank_random(ids, a.seed)[: a.budget],
                "note": "selection only; budget-curve comparison needs a trainable model "
                "(active_learning.compare_at_budgets)",
            },
            indent=2,
        )
    )


def cmd_train(a):
    from .train import check_prerequisites

    print(json.dumps(check_prerequisites(), indent=2))


def cmd_demo(a):
    steps = [
        ["fixtures"],
        ["ingest"],
        ["export-tasks", "--simulate"],
        ["import-labels", "--allow-dev-secret"],
        ["build-dataset"],
        ["evaluate"],
        ["active-learning"],
    ]
    for s in steps:
        print(f"\n$ sr {' '.join(s)}", flush=True)
        main(s)


def parser():
    p = argparse.ArgumentParser(prog="sr", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fixtures", help="write SYNTHETIC non-speech audio fixtures")
    f.add_argument("--out", default=D["fixtures"])
    f.add_argument("--seed", type=int, default=0)
    f.set_defaults(fn=cmd_fixtures)
    i = sub.add_parser("ingest", help="validate manifest + audio, convert to 16k mono")
    i.add_argument(
        "--root", default=D["fixtures"], help="dir with recordings.jsonl, segments.jsonl and audio"
    )
    i.add_argument("--out", default=D["ingested"])
    i.add_argument("--quarantine", default=D["quarantine"])
    i.add_argument("--converted", default=D["converted"])
    i.set_defaults(fn=cmd_ingest)
    e = sub.add_parser("export-tasks", help="Label Studio transcription tasks")
    e.add_argument("--ingested", default=D["ingested"])
    e.add_argument("--out", default=D["annotation"])
    e.add_argument(
        "--simulate",
        action="store_true",
        help="also write a SYNTHETIC double-transcription export (demo)",
    )
    e.add_argument("--seed", type=int, default=0)
    e.set_defaults(fn=cmd_export_tasks)
    m = sub.add_parser("import-labels", help="import LS export, annotator WER/CER, adjudicate")
    m.add_argument("--export", default=D["annotation"] / "label_studio_export.json")
    m.add_argument("--out", default=D["annotation"])
    m.add_argument("--allow-dev-secret", action="store_true")
    m.set_defaults(fn=cmd_import_labels)
    b = sub.add_parser("build-dataset", help="speaker-disjoint splits + manifest")
    b.add_argument("--ingested", default=D["ingested"])
    b.add_argument("--out", default=D["dataset"])
    b.add_argument("--version", default="sr-synthetic-v1")
    b.add_argument("--seed", type=int, default=0)
    b.set_defaults(fn=cmd_build_dataset)
    v = sub.add_parser("evaluate", help="run ASR adapter on a split; WER/CER report")
    v.add_argument("--dataset", default=D["dataset"])
    v.add_argument("--out", default=D["run"])
    v.add_argument("--asr", choices=["mock", "whisper"], default="mock")
    v.add_argument("--whisper-size", default="small")
    v.add_argument("--model-dir", default=None)
    v.add_argument("--device", default="cpu")
    v.add_argument(
        "--allow-download", action="store_true", help="explicitly allow downloading model weights"
    )
    v.add_argument("--split", default="test")
    v.add_argument("--seed", type=int, default=0)
    v.set_defaults(fn=cmd_evaluate)
    al = sub.add_parser("active-learning", help="rank segments by ASR uncertainty vs random")
    al.add_argument("--run", default=D["run"])
    al.add_argument("--budget", type=int, default=5)
    al.add_argument("--seed", type=int, default=0)
    al.set_defaults(fn=cmd_active_learning)
    t = sub.add_parser("train", help="fine-tuning prerequisites (not implemented yet)")
    t.set_defaults(fn=cmd_train)
    d = sub.add_parser("demo", help="full offline synthetic vertical slice")
    d.set_defaults(fn=cmd_demo)
    return p


def main(argv=None) -> int:
    a = parser().parse_args(argv)
    a.fn(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
