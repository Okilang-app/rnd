"""ASR evaluation: raw + normalized WER/CER, per language and recording condition,
speaker counts and speaker-bootstrap CIs, with full run provenance."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from rnd_shared.tracking import log_run

from .metrics import corpus_rate_with_ci
from .models.asr import ASRAdapter, hardware
from .normalize import NORMALIZER_VERSION, normalize


def _scores(df: pd.DataFrame, n_boot: int, seed: int) -> dict:
    spk = df["speaker_id"].tolist()
    out = {"n_utterances": len(df), "n_speakers": int(df["speaker_id"].nunique())}
    for kind, ref_col, hyp_col in (
        ("raw", "ref_raw", "hyp_raw"),
        ("normalized", "ref_norm", "hyp_norm"),
    ):
        for unit in ("word", "char"):
            r = corpus_rate_with_ci(
                df[ref_col].tolist(), df[hyp_col].tolist(), spk, unit, n_boot=n_boot, seed=seed
            )
            out[f"{kind}_{'wer' if unit == 'word' else 'cer'}"] = r
    return out


def evaluate(
    asr: ASRAdapter,
    segments: pd.DataFrame,
    recordings: pd.DataFrame,
    split: dict[str, str],
    out: Path,
    dataset_version: str,
    seed: int = 0,
    n_boot: int = 300,
    eval_split: str = "test",
    is_mock: bool = False,
) -> dict:
    t0 = time.time()
    rec = recordings.set_index("recording_id")
    rows = []
    for s in segments.sort_values("segment_id").to_dict("records"):
        rid = s["recording_id"]
        if split.get(rid) != eval_split:
            continue
        r = rec.loc[rid]
        res = asr.transcribe(Path(r["converted_uri"]), language=s["language"])
        rows.append(
            {
                "segment_id": s["segment_id"],
                "recording_id": rid,
                "speaker_id": r["speaker_id"],
                "language": s["language"],
                "condition": r["recording_condition"],
                "ref_raw": s["verbatim_transcript"],
                "hyp_raw": res.text,
                "ref_norm": normalize(s["verbatim_transcript"], s["language"]),
                "hyp_norm": normalize(res.text, s["language"]),
                "avg_logprob": res.avg_logprob,
            }
        )
        decoding, version = res.decoding, res.model_version
    if not rows:
        raise ValueError(f"no segments in split '{eval_split}'")
    df = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    df.to_json(out / "hypotheses.jsonl", orient="records", lines=True, force_ascii=False)
    result = {
        "warning": (
            "MOCK ASR on SYNTHETIC NON-SPEECH fixtures — pipeline check only; not an ASR benchmark"
        )
        if is_mock
        else None,
        "model_version": version,
        "decoding": decoding,
        "dataset_version": dataset_version,
        "normalizer_version": NORMALIZER_VERSION,
        "eval_split": eval_split,
        "seed": seed,
        "hardware": hardware(),
        "overall": _scores(df, n_boot, seed),
        "by_language": {k: _scores(g, n_boot, seed) for k, g in df.groupby("language")},
        "by_condition": {k: _scores(g, n_boot, seed) for k, g in df.groupby("condition")},
        "unavailable": [
            "pronunciation metrics (no expert-validated phoneme gold data)",
            "real Kazakh / non-native English benchmarks (no licensed corpus configured)",
        ],
    }
    result["runtime_s"] = round(time.time() - t0, 2)
    (out / "metrics.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
    )
    (out / "report.md").write_text(render(result), encoding="utf-8")
    o = result["overall"]
    log_run(
        "speech-recognition",
        f"eval-{dataset_version}",
        {"model_version": version, "dataset_version": dataset_version, "seed": seed},
        {
            "normalized_wer": o["normalized_wer"]["rate"],
            "normalized_cer": o["normalized_cer"]["rate"],
        },
        [out / "metrics.json", out / "report.md"],
    )
    return result


def _row(name, s):
    def f(k):
        m = s[k]
        b = m["speaker_bootstrap"]
        return f"{m['rate']:.3f} [{b['ci_low']:.3f}, {b['ci_high']:.3f}]"

    return (
        f"| {name} | {s['n_utterances']} | {s['n_speakers']} | {f('raw_wer')} | "
        f"{f('normalized_wer')} | {f('raw_cer')} | {f('normalized_cer')} |"
    )


def render(r: dict) -> str:
    lines = ["# Speech recognition — evaluation report", ""]
    if r["warning"]:
        lines += [f"> **{r['warning']}**", ""]
    lines += [
        f"Model `{r['model_version']}` · decoding `{json.dumps(r['decoding'])}` · "
        f"dataset `{r['dataset_version']}` · normalizer `{r['normalizer_version']}` · "
        f"split `{r['eval_split']}` · seed {r['seed']} · runtime {r['runtime_s']}s · "
        f"{r['hardware']['platform']}",
        "",
        "| group | utts | speakers | raw WER [95% CI] | norm WER | raw CER | norm CER |",
        "|---|---|---|---|---|---|---|",
        _row("overall", r["overall"]),
    ]
    lines += [_row(f"lang={k}", v) for k, v in r["by_language"].items()]
    lines += [_row(f"cond={k}", v) for k, v in r["by_condition"].items()]
    lines += [
        "",
        "CIs: speaker-level cluster bootstrap. WER = (S+D+I)/N summed over corpus.",
        "",
        "## Not measured / unavailable",
        "",
    ]
    lines += [f"- {u}" for u in r["unavailable"]]
    return "\n".join(lines) + "\n"
