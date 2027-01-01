"""Evaluation metrics for ASR (WER), speaker diarization (DER), and timestamp alignment."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


def compute_wer(reference: str, hypothesis: str) -> float:
    """Compute Word Error Rate using Levenshtein edit distance on whitespace tokens."""
    ref_words = reference.lower().split()
    hyp_words = hypothesis.lower().split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0

    dp = list(range(len(hyp_words) + 1))
    for i, r_word in enumerate(ref_words, start=1):
        prev = dp[0]
        dp[0] = i
        for j, h_word in enumerate(hyp_words, start=1):
            cur = dp[j]
            cost = 0 if r_word == h_word else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return round(dp[-1] / len(ref_words), 4)


def compute_der(
    reference_turns: list[dict[str, Any]],
    predicted_turns: list[dict[str, Any]],
    step_seconds: float = 0.25,
) -> float:
    """Compute frame-sampled Diarization Error Rate (missed + false alarm + speaker confusion)."""
    if not reference_turns:
        return 0.0

    max_end = max(
        [float(t["end_seconds"]) for t in reference_turns]
        + [float(t["end_seconds"]) for t in predicted_turns]
    )
    if max_end <= 0:
        return 0.0

    def _active_speakers(turns: list[dict[str, Any]], ts: float, key: str) -> set[str]:
        return {
            str(t[key])
            for t in turns
            if float(t["start_seconds"]) <= ts < float(t["end_seconds"])
        }

    total_ref_speech = 0
    total_errors = 0
    t = 0.0
    while t < max_end:
        ref_spk = _active_speakers(reference_turns, t, "speaker_id")
        pred_spk = _active_speakers(predicted_turns, t, "speaker_id")
        total_ref_speech += len(ref_spk)
        if ref_spk or pred_spk:
            missed = len(ref_spk - pred_spk)
            false_alarm = len(pred_spk - ref_spk)
            confusion = 0
            if ref_spk and pred_spk and ref_spk != pred_spk:
                overlap_count = min(len(ref_spk), len(pred_spk)) - len(ref_spk & pred_spk)
                confusion = max(0, overlap_count)
                missed = max(0, len(ref_spk) - len(pred_spk))
                false_alarm = max(0, len(pred_spk) - len(ref_spk))
            total_errors += missed + false_alarm + confusion
        t += step_seconds

    return round(total_errors / max(total_ref_speech, 1), 4)


def compute_timestamp_alignment_error(
    reference_segments: list[dict[str, Any]],
    predicted_segments: list[dict[str, Any]],
) -> dict[str, float]:
    """Compute mean and max absolute boundary timestamp error (seconds) for paired segments."""
    n = min(len(reference_segments), len(predicted_segments))
    if n == 0:
        return {"mean_abs_error_seconds": 0.0, "max_abs_error_seconds": 0.0}

    errors: list[float] = []
    for ref, pred in zip(reference_segments[:n], predicted_segments[:n]):
        start_err = abs(float(ref["start_seconds"]) - float(pred["start_seconds"]))
        end_err = abs(float(ref["end_seconds"]) - float(pred["end_seconds"]))
        errors.extend([start_err, end_err])

    return {
        "mean_abs_error_seconds": round(sum(errors) / len(errors), 4),
        "max_abs_error_seconds": round(max(errors), 4),
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python evaluation/eval_asr_diarization.py <eval_input.json>")
        sys.exit(1)
    payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    wer = compute_wer(payload.get("reference_text", ""), payload.get("hypothesis_text", ""))
    der = compute_der(payload.get("reference_turns", []), payload.get("predicted_turns", []))
    ts_err = compute_timestamp_alignment_error(
        payload.get("reference_segments", []), payload.get("predicted_segments", [])
    )
    print(json.dumps({"wer": wer, "der": der, **ts_err}, indent=2))
