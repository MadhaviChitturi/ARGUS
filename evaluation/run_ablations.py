"""Baseline and ablation experiment runner writing structured results to evaluation/reports/."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable

from evaluation.eval_classification import evaluate_classification

DEFAULT_REPORT_PATH = Path("evaluation/reports/ablation_results.json")


def run_ablation_suite(
    benchmark_pairs: list[dict[str, Any]],
    predictors: dict[str, Callable[[dict[str, Any]], str]],
    output_path: str | Path = DEFAULT_REPORT_PATH,
) -> dict[str, Any]:
    """Evaluate multiple baseline/ablation predictors on the same benchmark and save JSON report."""
    y_true = [str(row.get("adjudication") or row["relation_label"]) for row in benchmark_pairs]
    results: dict[str, Any] = {}

    for name, predict_fn in predictors.items():
        y_pred = [predict_fn(row) for row in benchmark_pairs]
        metrics = evaluate_classification(y_true, y_pred)

        # False-positive audit: compatible pairs (CONSISTENT/CLARIFICATION/REVISION) flagged as CONTRADICTION
        fp_compatible = [
            row.get("pair_id", idx)
            for idx, (row, t, p) in enumerate(zip(benchmark_pairs, y_true, y_pred))
            if t in {"CONSISTENT", "CLARIFICATION", "REVISION"} and p == "CONTRADICTION"
        ]
        results[name] = {
            **metrics,
            "false_positive_contradictions_on_compatible": len(fp_compatible),
            "false_positive_pair_ids": fp_compatible,
        }

    report = {
        "benchmark_size": len(benchmark_pairs),
        "experiments": results,
    }
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _nli_only_stub(row: dict[str, Any]) -> str:
    return str(row.get("nli_only_pred", "INSUFFICIENT_CONTEXT"))


def _llm_only_stub(row: dict[str, Any]) -> str:
    return str(row.get("llm_only_pred", "INSUFFICIENT_CONTEXT"))


def _hybrid_stub(row: dict[str, Any]) -> str:
    return str(row.get("hybrid_pred", row.get("relation_label", "INSUFFICIENT_CONTEXT")))


if __name__ == "__main__":
    bench_path = Path(
        sys.argv[1] if len(sys.argv) > 1 else "data/annotations/benchmark_template.json"
    )
    pairs = json.loads(bench_path.read_text(encoding="utf-8"))
    report = run_ablation_suite(
        benchmark_pairs=pairs,
        predictors={
            "nli_only": _nli_only_stub,
            "llm_only": _llm_only_stub,
            "hybrid_nli_llm": _hybrid_stub,
        },
    )
    print(json.dumps(report, indent=2))
