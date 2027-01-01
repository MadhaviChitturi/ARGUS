"""Unit tests for Phase 6 evaluation metrics and ablation runner."""

from __future__ import annotations

import json
from pathlib import Path

from evaluation.eval_asr_diarization import (
    compute_der,
    compute_timestamp_alignment_error,
    compute_wer,
)
from evaluation.eval_classification import evaluate_classification
from evaluation.eval_retrieval import evaluate_retrieval
from evaluation.run_ablations import run_ablation_suite


def test_asr_diarization_and_timestamp_metrics() -> None:
    assert compute_wer("no funds were allocated", "no funds were allocated") == 0.0
    assert compute_wer("no funds were allocated", "no funds allocated") == 0.25

    ref_turns = [{"start_seconds": 0.0, "end_seconds": 4.0, "speaker_id": "S1"}]
    pred_turns = [{"start_seconds": 0.0, "end_seconds": 4.0, "speaker_id": "S1"}]
    assert compute_der(ref_turns, pred_turns) == 0.0

    err = compute_timestamp_alignment_error(
        [{"start_seconds": 10.0, "end_seconds": 20.0}],
        [{"start_seconds": 10.5, "end_seconds": 19.5}],
    )
    assert err["mean_abs_error_seconds"] == 0.5
    assert err["max_abs_error_seconds"] == 0.5


def test_retrieval_metrics() -> None:
    queries = [
        {"relevant_ids": ["C2"], "ranked_ids": ["C1", "C2", "C3"]},
        {"relevant_ids": ["C5"], "ranked_ids": ["C5", "C6"]},
    ]
    res = evaluate_retrieval(queries, ks=(1, 5))
    assert res["recall@1"] == 0.5
    assert res["recall@5"] == 1.0
    assert res["mrr"] == 0.75


def test_classification_and_ablation_runner(tmp_path: Path) -> None:
    pairs = [
        {"pair_id": "P1", "relation_label": "CONTRADICTION"},
        {"pair_id": "P2", "relation_label": "REVISION"},
        {"pair_id": "P3", "relation_label": "CONSISTENT"},
        {"pair_id": "P4", "relation_label": "CLARIFICATION"},
        {"pair_id": "P5", "relation_label": "INSUFFICIENT_CONTEXT"},
    ]
    out_file = tmp_path / "ablation_results.json"
    report = run_ablation_suite(
        benchmark_pairs=pairs,
        predictors={
            "perfect": lambda row: row["relation_label"],
            "always_contradict": lambda _: "CONTRADICTION",
        },
        output_path=out_file,
    )
    assert report["experiments"]["perfect"]["macro_f1"] == 1.0
    assert report["experiments"]["always_contradict"]["false_positive_contradictions_on_compatible"] == 3
    assert out_file.exists()
    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert saved["benchmark_size"] == 5

    cls_res = evaluate_classification(
        ["CONTRADICTION", "REVISION"],
        ["CONTRADICTION", "CONTRADICTION"],
    )
    assert cls_res["accuracy"] == 0.5
