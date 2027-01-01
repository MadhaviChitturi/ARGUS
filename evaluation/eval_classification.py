"""5-class contradiction/stance classification evaluation: Macro-F1, Precision, Recall, Confusion Matrix."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

LABELS: tuple[str, ...] = (
    "CONTRADICTION",
    "REVISION",
    "CONSISTENT",
    "CLARIFICATION",
    "INSUFFICIENT_CONTEXT",
)


def evaluate_classification(
    y_true: list[str],
    y_pred: list[str],
    labels: tuple[str, ...] = LABELS,
) -> dict[str, Any]:
    """Compute per-class precision/recall/F1, Macro-F1, accuracy, and confusion matrix."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")

    matrix: dict[str, dict[str, int]] = {
        true_lbl: {pred_lbl: 0 for pred_lbl in labels} for true_lbl in labels
    }
    correct = 0
    for t, p in zip(y_true, y_pred):
        if t in matrix and p in matrix[t]:
            matrix[t][p] += 1
        if t == p:
            correct += 1

    per_class: dict[str, dict[str, float]] = {}
    f1_scores: list[float] = []
    for lbl in labels:
        tp = matrix[lbl][lbl]
        fp = sum(matrix[other][lbl] for other in labels if other != lbl)
        fn = sum(matrix[lbl][other] for other in labels if other != lbl)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        per_class[lbl] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": tp + fn,
        }
        f1_scores.append(f1)

    total = len(y_true)
    return {
        "total_examples": total,
        "accuracy": round(correct / total, 4) if total > 0 else 0.0,
        "macro_f1": round(sum(f1_scores) / len(labels), 4),
        "per_class": per_class,
        "confusion_matrix": matrix,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python evaluation/eval_classification.py <predictions.json>")
        sys.exit(1)
    rows = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    y_true = [r["true_label"] for r in rows]
    y_pred = [r["pred_label"] for r in rows]
    print(json.dumps(evaluate_classification(y_true, y_pred), indent=2))
