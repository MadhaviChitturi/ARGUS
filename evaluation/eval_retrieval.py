"""Retrieval evaluation metrics: Recall@K, MRR, and nDCG@K."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any


def recall_at_k(relevant_ids: set[str], ranked_ids: list[str], k: int) -> float:
    """Fraction of relevant items found in the top-K retrieved results."""
    if not relevant_ids:
        return 0.0
    hits = len(relevant_ids & set(ranked_ids[:k]))
    return hits / len(relevant_ids)


def reciprocal_rank(relevant_ids: set[str], ranked_ids: list[str]) -> float:
    """Reciprocal rank of the first relevant item."""
    for idx, item_id in enumerate(ranked_ids, start=1):
        if item_id in relevant_ids:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(relevant_ids: set[str], ranked_ids: list[str], k: int) -> float:
    """Normalized Discounted Cumulative Gain at K with binary relevance."""
    if not relevant_ids:
        return 0.0
    dcg = 0.0
    for idx, item_id in enumerate(ranked_ids[:k], start=1):
        if item_id in relevant_ids:
            dcg += 1.0 / math.log2(idx + 1)

    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_retrieval(queries: list[dict[str, Any]], ks: tuple[int, ...] = (1, 5, 10)) -> dict[str, float]:
    """Aggregate Recall@K, MRR, and nDCG@K across a list of retrieval query records."""
    if not queries:
        return {"mrr": 0.0, **{f"recall@{k}": 0.0 for k in ks}, **{f"ndcg@{k}": 0.0 for k in ks}}

    mrr_sum = 0.0
    recalls = {k: 0.0 for k in ks}
    ndcgs = {k: 0.0 for k in ks}

    for q in queries:
        rel = set(q["relevant_ids"])
        ranked = list(q["ranked_ids"])
        mrr_sum += reciprocal_rank(rel, ranked)
        for k in ks:
            recalls[k] += recall_at_k(rel, ranked, k)
            ndcgs[k] += ndcg_at_k(rel, ranked, k)

    n = len(queries)
    metrics: dict[str, float] = {"mrr": round(mrr_sum / n, 4)}
    for k in ks:
        metrics[f"recall@{k}"] = round(recalls[k] / n, 4)
        metrics[f"ndcg@{k}"] = round(ndcgs[k] / n, 4)
    return metrics


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python evaluation/eval_retrieval.py <retrieval_eval.json>")
        sys.exit(1)
    data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    print(json.dumps(evaluate_retrieval(data), indent=2))
