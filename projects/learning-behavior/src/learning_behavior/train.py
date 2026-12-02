"""Reproducible training + evaluation for next-response correctness and delayed recall."""

from __future__ import annotations

import json
import pickle
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from rnd_shared.tracking import log_run

from .evaluate import binary_metrics
from .features import model_rows
from .models import REGISTRY
from .retention import ExponentialForgetting, HalfLifeRegression, recall_features

DEFAULT_MODELS = ["global_frequency", "skill_frequency", "logistic_regression", "bkt"]


def _eval_on(model, context: pd.DataFrame, mask: pd.Series, seed: int) -> dict:
    """Predict over the full history of the involved learners (`context`) so sequential
    models condition on earlier events, then score only rows in `mask`."""
    p = pd.Series(model.predict_proba(context), index=context.index)
    rows = context[mask]
    return binary_metrics(
        rows["label"].to_numpy(),
        p[mask].to_numpy(),
        groups=rows["learner_id"].to_numpy(),
        seed=seed,
    )


def run(
    dataset: Path, out: Path, models: list[str] | None = None, seed: int = 0, n_boot: int = 300
) -> dict:
    t0 = time.time()
    manifest = json.loads((dataset / "manifest.json").read_text())
    feats = pd.read_parquet(dataset / "features.parquet")
    rows = model_rows(feats)
    train = rows[rows["split"] == "train"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "models").mkdir(exist_ok=True)
    results: dict = {
        "synthetic": manifest["synthetic"],
        "warning": (
            "SYNTHETIC DATA — pipeline check only; metrics are not research findings"
            if manifest["synthetic"]
            else None
        ),
        "dataset_version": manifest["dataset_version"],
        "dataset_checksum": {f["path"]: f["sha256"] for f in manifest["files"]},
        "seed": seed,
        "hardware": {"platform": platform.platform(), "python": platform.python_version()},
        "task_next_response": {},
        "task_delayed_recall": {},
    }
    for name in models or DEFAULT_MODELS:
        if name == "dkt":
            from .models.dkt import DKT

            m = DKT(seed=seed)
        else:
            cls = REGISTRY[name]
            m = cls(seed=seed) if name == "logistic_regression" else cls()
        np.random.seed(seed)
        m.fit(train)
        res = {}
        for split in ("val", "test"):
            ctx = rows[rows["split"] == split]
            res[split] = _eval_on(m, ctx, pd.Series(True, index=ctx.index), seed)
        # returning-learner chronological evaluation: model trained on chrono_train rows only
        m2 = type(m)(**({"seed": seed} if name in ("logistic_regression", "dkt") else {}))
        m2.fit(train[train["chrono"] == "chrono_train"])
        res["chrono_test"] = _eval_on(m2, train, train["chrono"] == "chrono_test", seed)
        if name == "logistic_regression":
            res["coefficients"] = m.coefficients()
        if name == "bkt":
            res["params"] = m.params_
        results["task_next_response"][name] = res
        with (out / "models" / f"{name}.pkl").open("wb") as f:
            pickle.dump(m, f)

    recall = pd.read_parquet(dataset / "delayed_recall.parquet")
    rf = recall_features(recall, feats)
    rf["split"] = rf["learner_id"].map(
        feats.drop_duplicates("learner_id").set_index("learner_id")["split"]
    )
    rtrain, rtest = rf[rf["split"] == "train"], rf[rf["split"] == "test"]
    for m in (ExponentialForgetting(), HalfLifeRegression()):
        m.fit(rtrain)
        results["task_delayed_recall"][m.name] = binary_metrics(
            rtest["label"].to_numpy(),
            m.predict_proba(rtest),
            groups=rtest["learner_id"].to_numpy(),
            seed=seed,
        )
        with (out / "models" / f"{m.name}.pkl").open("wb") as f:
            pickle.dump(m, f)
    results["runtime_s"] = round(time.time() - t0, 2)
    (out / "metrics.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    (out / "report.md").write_text(render_report(results), encoding="utf-8")
    flat = {
        f"{n}.test.{k}": v
        for n, r in results["task_next_response"].items()
        for k, v in r["test"].items()
        if isinstance(v, float)
    }
    log_run(
        "learning-behavior",
        f"train-{manifest['dataset_version']}",
        {
            "seed": seed,
            "dataset_version": manifest["dataset_version"],
            "models": ",".join(models or DEFAULT_MODELS),
        },
        flat,
        [out / "metrics.json", out / "report.md"],
    )
    return results


def _fmt(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


def _ci(m, key):
    c = m.get(f"{key}_ci")
    return "" if not c else f" [{_fmt(c['ci_low'])}, {_fmt(c['ci_high'])}]"


def render_report(r: dict) -> str:
    lines = ["# Learning behavior — experiment report", ""]
    if r["warning"]:
        lines += [f"> **{r['warning']}**", ""]
    lines += [
        f"Dataset version: `{r['dataset_version']}` · seed {r['seed']} · "
        f"runtime {r.get('runtime_s')}s · {r['hardware']['platform']}",
        "",
        "## Next-response correctness",
        "",
    ]
    for split in ("test", "chrono_test", "val"):
        lines += [
            f"### Split: {split}",
            "",
            "| model | n | learners | pos rate | ROC-AUC [95% CI] | PR-AUC | log loss "
            "[95% CI] | Brier | ECE |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for name, res in r["task_next_response"].items():
            m = res[split]
            lines.append(
                f"| {name} | {m['n']} | {m.get('n_learners', '')} | {m['positive_rate']} | "
                f"{_fmt(m['roc_auc'])}{_ci(m, 'roc_auc')} | {_fmt(m['pr_auc'])} | "
                f"{_fmt(m['log_loss'])}{_ci(m, 'log_loss')} | {_fmt(m['brier'])} | "
                f"{m['calibration']['ece']} |"
            )
        lines.append("")
    lines += [
        "## Delayed recall (test learners)",
        "",
        "| model | n | ROC-AUC [95% CI] | log loss | Brier | ECE |",
        "|---|---|---|---|---|---|",
    ]
    for name, m in r["task_delayed_recall"].items():
        lines.append(
            f"| {name} | {m['n']} | {_fmt(m['roc_auc'])}{_ci(m, 'roc_auc')} | "
            f"{_fmt(m['log_loss'])} | {_fmt(m['brier'])} | {m['calibration']['ece']} |"
        )
    lines += [
        "",
        "CIs: learner-level cluster bootstrap. Splits are learner-disjoint; "
        "`chrono_test` = later history of training learners (returning-learner setting).",
        "",
        "No causal claims: recommendation quality requires a randomized prospective "
        "study (see docs/ab_study_design.md).",
        "",
    ]
    return "\n".join(lines)
