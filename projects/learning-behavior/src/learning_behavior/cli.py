"""`lb` command line interface. Primary pipeline entry point (notebooks are secondary)."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from rnd_shared.annotation import adjudicate, cohen_kappa, export_approved, paired_human_labels
from rnd_shared.annotation import per_label_agreement as pla
from rnd_shared.io import write_jsonl
from rnd_shared.labelstudio import load_export, write_tasks
from rnd_shared.privacy import Pseudonymizer

from . import annotation as ann
from .schemas import ErrorCategory, InteractionAnnotation

PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / "data"
DEFAULTS = {
    "raw": DATA / "raw" / "synthetic",
    "ingested": DATA / "interim" / "ingested",
    "quarantine": DATA / "quarantine",
    "tasks": DATA / "interim" / "annotation" / "tasks.json",
    "export": DATA / "interim" / "annotation" / "label_studio_export.json",
    "labels": DATA / "interim" / "annotation",
    "dataset": DATA / "processed" / "lb-synthetic-v1",
    "run": PROJECT / "experiments" / "runs" / "baseline",
}


def _p(s) -> Path:
    return Path(s)


def cmd_generate(a):
    from .synthetic import generate, invalid_examples

    learners, exercises, inter, recall = generate(a.learners, a.events_per_learner, seed=a.seed)
    out = _p(a.out)
    write_jsonl(out / "learners.jsonl", learners)
    write_jsonl(out / "exercises.jsonl", exercises)
    write_jsonl(out / "interactions.jsonl", inter)
    write_jsonl(out / "delayed_recall.jsonl", recall)
    if a.inject_invalid:
        write_jsonl(out / "interactions_invalid.jsonl", invalid_examples())
    print(
        json.dumps(
            {
                "learners": len(learners),
                "exercises": len(exercises),
                "interactions": len(inter),
                "delayed_recall": len(recall),
                "synthetic": True,
                "out": str(out),
            },
            indent=2,
        )
    )


def cmd_ingest(a):
    from .ingest import ingest_dir

    summary = ingest_dir(_p(a.raw), _p(a.out), _p(a.quarantine))
    print(json.dumps(summary, indent=2))


def cmd_export_tasks(a):
    inter = pd.read_parquet(_p(a.ingested) / "interactions.parquet")
    ex = pd.read_parquet(_p(a.ingested) / "exercises.parquet")
    tasks = ann.build_tasks(ann.select_for_annotation(inter, a.n, a.seed), ex)
    write_tasks(_p(a.out), tasks)
    print(f"wrote {len(tasks)} Label Studio tasks -> {a.out}\nlabeling config: {ann.CONFIG_PATH}")
    if a.simulate_annotators:
        export = ann.simulate_annotator_export(tasks, seed=a.seed)
        write_tasks(_p(a.simulate_annotators), export)
        print(f"SYNTHETIC simulated annotator export -> {a.simulate_annotators}")


def cmd_import_labels(a):
    pseudo = Pseudonymizer.from_env(allow_dev=a.allow_dev_secret)
    records, quarantine = ann.import_export(load_export(_p(a.export)), pseudo)
    out = _p(a.out)
    human = [r for r in records if r.origin == "human"]
    write_jsonl(out / "annotations_all.jsonl", records)
    write_jsonl(out / "annotations.quarantine.jsonl", quarantine)
    # Agreement BEFORE adjudication, on independent human labels only.
    _, b1, b2 = paired_human_labels(human, lambda p: p["observable_behavior"])
    _, e1, e2 = paired_human_labels(human, lambda p: p["error_categories"])
    agreement = {
        "n_double_annotated": len(b1),
        "behavior_cohen_kappa": cohen_kappa(b1, b2) if b1 else None,
        "error_category_per_label": pla(e1, e2, [e.value for e in ErrorCategory]) if e1 else {},
    }
    decisions = {}
    if a.decisions:
        decisions = {
            k: InteractionAnnotation.model_validate(v).model_dump(mode="json")
            for k, v in json.loads(_p(a.decisions).read_text()).items()
        }
    outcome = adjudicate(human, key=ann.label_key, decisions=decisions)
    gold = export_approved(outcome.gold)
    write_jsonl(out / "gold.jsonl", gold)
    write_jsonl(out / "needs_review.jsonl", [{"task_id": t} for t in outcome.needs_review])
    report = {
        "records": len(records),
        "human": len(human),
        "model_suggestions": len(records) - len(human),
        "quarantined": len(quarantine),
        "agreement": agreement,
        "gold": len(gold),
        "needs_review": len(outcome.needs_review),
        "single_annotated_unapproved": len(outcome.single_annotated),
    }
    (out / "agreement.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "agreement"}
            | {"behavior_kappa": agreement["behavior_cohen_kappa"]},
            indent=2,
        )
    )


def cmd_build_dataset(a):
    from .dataset import build_dataset

    created = datetime.fromisoformat(a.created_at) if a.created_at else None
    gold = _p(a.labels) / "gold.jsonl" if a.labels else None
    m = build_dataset(
        _p(a.ingested),
        _p(a.out),
        a.version,
        seed=a.seed,
        gold_labels=gold,
        created_at=created,
        synthetic=not a.real,
    )
    print(
        json.dumps(
            {
                "version": m.dataset_version,
                "content_checksum": m.content_checksum,
                "record_counts": m.record_counts,
                "split_counts": m.split_counts,
            },
            indent=2,
        )
    )


def cmd_train(a):
    from .train import run

    models = a.models.split(",") if a.models else None
    r = run(_p(a.dataset), _p(a.out), models=models, seed=a.seed, n_boot=a.n_boot)
    for name, res in r["task_next_response"].items():
        t = res["test"]
        print(
            f"{name:22s} test AUC={t['roc_auc']:.3f} logloss={t['log_loss']:.3f} "
            f"brier={t['brier']:.3f}"
        )
    print(f"metrics -> {_p(a.out) / 'metrics.json'}\nreport  -> {_p(a.out) / 'report.md'}")
    if r["warning"]:
        print(f"NOTE: {r['warning']}")


def cmd_evaluate(a):
    r = json.loads((_p(a.run) / "metrics.json").read_text())
    print((_p(a.run) / "report.md").read_text())
    return r


def cmd_recommend(a):
    from .recommend import recommend

    feats = pd.read_parquet(_p(a.dataset) / "features.parquet")
    models = _p(a.run) / "models"
    with (models / "bkt.pkl").open("rb") as f:
        bkt = pickle.load(f)  # noqa: S301 - local artifacts produced by `lb train`
    with (models / "half_life_regression.pkl").open("rb") as f:
        hlr = pickle.load(f)  # noqa: S301
    lid = a.learner or sorted(feats.loc[feats["split"] == "test", "learner_id"].unique())[0]
    now = (
        pd.Timestamp(a.now)
        if a.now
        else feats.loc[feats["learner_id"] == lid, "timestamp_utc"].max() + pd.Timedelta(days=2)
    )
    recs = recommend(lid, feats, bkt, hlr, now.to_pydatetime())
    print(
        json.dumps(
            {
                "learner_id": lid,
                "as_of": now.isoformat(),
                "ranking": recs,
                "disclaimer": "heuristic prototype; no causal benefit claimed",
            },
            indent=2,
        )
    )


def cmd_demo(a):
    seed = a.seed
    run_ = [
        ["generate", "--seed", str(seed), "--inject-invalid"],
        ["ingest"],
        ["export-tasks", "--simulate-annotators", str(DEFAULTS["export"])],
        ["import-labels", "--allow-dev-secret"],
        ["build-dataset", "--seed", str(seed)],
        ["train", "--seed", str(seed)],
        ["recommend"],
    ]
    for argv in run_:
        print(f"\n$ lb {' '.join(argv)}", flush=True)
        main(argv)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="lb", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="write seeded SYNTHETIC raw data")
    g.add_argument("--out", default=DEFAULTS["raw"])
    g.add_argument("--learners", type=int, default=120)
    g.add_argument("--events-per-learner", type=int, default=100)
    g.add_argument("--seed", type=int, default=7)
    g.add_argument(
        "--inject-invalid",
        action="store_true",
        help="also write deliberately invalid rows to exercise quarantine",
    )
    g.set_defaults(fn=cmd_generate)
    i = sub.add_parser("ingest", help="validate, dedupe, quarantine -> parquet")
    i.add_argument("--raw", default=DEFAULTS["raw"])
    i.add_argument("--out", default=DEFAULTS["ingested"])
    i.add_argument("--quarantine", default=DEFAULTS["quarantine"])
    i.set_defaults(fn=cmd_ingest)
    e = sub.add_parser("export-tasks", help="Label Studio tasks for ambiguous interactions")
    e.add_argument("--ingested", default=DEFAULTS["ingested"])
    e.add_argument("--out", default=DEFAULTS["tasks"])
    e.add_argument("--n", type=int, default=200)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument(
        "--simulate-annotators",
        default=None,
        help="path: also write a SYNTHETIC double-annotated export (demo only)",
    )
    e.set_defaults(fn=cmd_export_tasks)
    m = sub.add_parser("import-labels", help="import LS export, agreement, adjudicate")
    m.add_argument("--export", default=DEFAULTS["export"])
    m.add_argument("--out", default=DEFAULTS["labels"])
    m.add_argument("--decisions", default=None, help="JSON {task_id: payload} reviewer decisions")
    m.add_argument(
        "--allow-dev-secret",
        action="store_true",
        help="use an insecure dev pseudonym key (synthetic data only)",
    )
    m.set_defaults(fn=cmd_import_labels)
    b = sub.add_parser("build-dataset", help="features + splits + manifest")
    b.add_argument("--ingested", default=DEFAULTS["ingested"])
    b.add_argument("--labels", default=DEFAULTS["labels"])
    b.add_argument("--out", default=DEFAULTS["dataset"])
    b.add_argument("--version", default="lb-synthetic-v1")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--created-at", default=None, help="fix manifest timestamp (reproducibility)")
    b.add_argument("--real", action="store_true", help="mark dataset as real (not synthetic)")
    b.set_defaults(fn=cmd_build_dataset)
    t = sub.add_parser("train", help="fit baselines, write metrics.json + report.md")
    t.add_argument("--dataset", default=DEFAULTS["dataset"])
    t.add_argument("--out", default=DEFAULTS["run"])
    t.add_argument(
        "--models",
        default=None,
        help="comma list: global_frequency,skill_frequency,logistic_regression,bkt,dkt",
    )
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--n-boot", type=int, default=300)
    t.set_defaults(fn=cmd_train)
    v = sub.add_parser("evaluate", help="print the report of a training run")
    v.add_argument("--run", default=DEFAULTS["run"])
    v.set_defaults(fn=cmd_evaluate)
    r = sub.add_parser("recommend", help="ranked next-skill list with explanations")
    r.add_argument("--dataset", default=DEFAULTS["dataset"])
    r.add_argument("--run", default=DEFAULTS["run"])
    r.add_argument("--learner", default=None)
    r.add_argument("--now", default=None, help="ISO timestamp (UTC)")
    r.set_defaults(fn=cmd_recommend)
    d = sub.add_parser("demo", help="run the full synthetic vertical slice")
    d.add_argument("--seed", type=int, default=7)
    d.set_defaults(fn=cmd_demo)
    return p


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    a.fn(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
