"""Unit tests for FAISS vector retrieval, metadata filtering, and persistence."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from backend.app.claims.extractor import AtomicClaim
from backend.app.claims.normalizer import normalize_claim
from backend.app.retrieval.vector_store import ClaimVectorStore, build_embedding_text


def _fake_embed(texts: list[str]) -> np.ndarray:
    """Deterministic 4-D embedding based on keyword presence for unit testing."""
    vecs = []
    for t in texts:
        low = t.lower()
        vecs.append(
            [
                1.0 if "funding" in low or "allocated" in low else 0.1,
                1.0 if "nhs" in low or "healthcare" in low else 0.1,
                1.0 if "rail" in low or "transport" in low else 0.1,
                0.2,
            ]
        )
    return np.asarray(vecs, dtype=np.float32)


def _make_claim(
    claim_id: str,
    speaker_id: str,
    start_seconds: float,
    text: str,
    topic: str,
    obj: str,
) -> AtomicClaim:
    claim = AtomicClaim(
        claim_id=claim_id,
        speaker_id=speaker_id,
        session_id="SESSION_01",
        start_seconds=start_seconds,
        end_seconds=start_seconds + 5.0,
        claim_text=text,
        subject="government",
        predicate="allocated",
        object=obj,
        topic=topic,
        polarity="positive",
        modality="asserted",
        source_span=text,
        extraction_confidence=0.9,
    )
    return normalize_claim(claim)


def test_build_embedding_text_includes_normalized_context() -> None:
    c = _make_claim("C_1", "SPEAKER_01", 10.0, "Funds were allocated.", "healthcare", "NHS")
    emb_text = build_embedding_text(c)
    assert "National Health Service" in emb_text
    assert "topic: healthcare" in emb_text


def test_search_candidates_filters_and_prioritizes_same_speaker() -> None:
    store = ClaimVectorStore(embed_fn=_fake_embed)
    c1 = _make_claim("C_1", "SPEAKER_01", 10.0, "No funding allocated to NHS.", "healthcare", "NHS")
    c2 = _make_claim("C_2", "SPEAKER_02", 20.0, "Funding allocated to NHS.", "healthcare", "NHS")
    c3 = _make_claim("C_3", "SPEAKER_01", 30.0, "Rail budget increased.", "transport", "rail")
    c4 = _make_claim("C_4", "SPEAKER_01", 100.0, "New NHS funding allocated.", "healthcare", "NHS")

    store.add_claims([c1, c2, c3, c4])

    results = store.search_candidates(
        query_claim=c4,
        top_k=5,
        topic="healthcare",
        before_timestamp=100.0,
    )
    ids = [r.claim_id for r in results]
    assert "C_4" not in ids
    assert "C_3" not in ids
    assert ids[0] == "C_1"
    assert results[0].same_speaker is True


def test_save_and_load_persistence(tmp_path: Path) -> None:
    store = ClaimVectorStore(embed_fn=_fake_embed)
    c1 = _make_claim("C_1", "SPEAKER_01", 10.0, "Funding allocated to NHS.", "healthcare", "NHS")
    store.add_claims([c1])

    save_dir = tmp_path / "faiss_store"
    store.save(save_dir)

    loaded = ClaimVectorStore.load(save_dir, embed_fn=_fake_embed)
    assert loaded.id_list == ["C_1"]
    hits = loaded.search_candidates("NHS funding", speaker_id="SPEAKER_01", top_k=1)
    assert len(hits) == 1
    assert hits[0].claim_id == "C_1"
    assert hits[0].similarity_score > 0.9
