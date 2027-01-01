"""FAISS vector store and Sentence Transformers retrieval for candidate claim matching."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from pydantic import BaseModel, Field

from backend.app.claims.extractor import AtomicClaim


class RetrievedCandidate(BaseModel):
    """Candidate historical claim returned by semantic + metadata retrieval."""

    claim_id: str
    similarity_score: float
    same_speaker: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


def build_embedding_text(claim: AtomicClaim) -> str:
    """Build embedding input combining claim_text with normalised topic and entity context."""
    parts = [claim.claim_text.strip(), f"topic: {claim.topic.strip()}"]
    if claim.normalized_context is not None:
        ctx = claim.normalized_context
        parts.append(f"entities: {ctx.resolved_subject} | {ctx.resolved_object}")
        if ctx.normalized_time_reference:
            parts.append(f"time: {ctx.normalized_time_reference}")
    else:
        parts.append(f"entities: {claim.subject} | {claim.object}")
        if claim.time_reference:
            parts.append(f"time: {claim.time_reference}")
    return " ; ".join(parts)


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return arr / norms


def _get_faiss() -> Any:
    import faiss

    return faiss


def _load_sentence_transformer(model_name: str) -> Any:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


class ClaimVectorStore:
    """Local FAISS IndexFlatIP store with metadata filtering and disk persistence."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        embed_fn: Optional[Callable[[list[str]], np.ndarray]] = None,
        dimension: Optional[int] = None,
    ) -> None:
        self.model_name = model_name or os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )
        self._embed_fn = embed_fn
        self._model: Any = None
        self.dimension = dimension
        self.index: Any = (
            _get_faiss().IndexFlatIP(dimension) if dimension is not None else None
        )
        self.id_list: list[str] = []
        self.metadata_by_id: dict[str, dict[str, Any]] = {}

    def _encode(self, texts: list[str]) -> np.ndarray:
        if self._embed_fn is not None:
            raw = self._embed_fn(texts)
        else:
            if self._model is None:
                self._model = _load_sentence_transformer(self.model_name)
            raw = self._model.encode(texts, convert_to_numpy=True)
        return _l2_normalize(raw)

    def add_claims(self, claims: list[AtomicClaim]) -> int:
        """Embed and index a batch of AtomicClaim objects."""
        if not claims:
            return 0

        texts = [build_embedding_text(c) for c in claims]
        vectors = self._encode(texts)

        if self.index is None:
            self.dimension = int(vectors.shape[1])
            self.index = _get_faiss().IndexFlatIP(self.dimension)

        self.index.add(vectors)
        for claim in claims:
            self.id_list.append(claim.claim_id)
            self.metadata_by_id[claim.claim_id] = claim.model_dump()
        return len(claims)

    def search_candidates(
        self,
        query_claim: AtomicClaim | str,
        top_k: int = 10,
        speaker_id: Optional[str] = None,
        topic: Optional[str] = None,
        exclude_claim_id: Optional[str] = None,
        before_timestamp: Optional[float] = None,
    ) -> list[RetrievedCandidate]:
        """Retrieve semantically similar claims filtered by metadata and prioritising same speaker."""
        if self.index is None or self.index.ntotal == 0:
            return []

        if isinstance(query_claim, AtomicClaim):
            query_text = build_embedding_text(query_claim)
            query_speaker = speaker_id or query_claim.speaker_id
            effective_exclude = exclude_claim_id or query_claim.claim_id
        else:
            query_text = query_claim
            query_speaker = speaker_id
            effective_exclude = exclude_claim_id

        query_vec = self._encode([query_text])
        fetch_k = min(self.index.ntotal, max(top_k * 5, 50))
        scores, indices = self.index.search(query_vec, fetch_k)

        candidates: list[RetrievedCandidate] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.id_list):
                continue
            cid = self.id_list[idx]
            if effective_exclude and cid == effective_exclude:
                continue

            meta = self.metadata_by_id[cid]
            if speaker_id is not None and meta.get("speaker_id") != speaker_id:
                continue
            if topic is not None and topic.lower() not in str(meta.get("topic", "")).lower():
                continue
            if before_timestamp is not None and float(meta.get("start_seconds", 0.0)) >= before_timestamp:
                continue

            is_same_speaker = bool(query_speaker and meta.get("speaker_id") == query_speaker)
            candidates.append(
                RetrievedCandidate(
                    claim_id=cid,
                    similarity_score=round(float(score), 4),
                    same_speaker=is_same_speaker,
                    metadata=meta,
                )
            )

        candidates.sort(key=lambda c: (c.same_speaker, c.similarity_score), reverse=True)
        return candidates[:top_k]

    def save(self, directory: str | Path) -> None:
        """Persist FAISS index and metadata mapping to disk."""
        if self.index is None:
            raise ValueError("Cannot save an empty ClaimVectorStore.")
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        _get_faiss().write_index(self.index, str(out_dir / "index.faiss"))
        payload = {
            "model_name": self.model_name,
            "dimension": self.dimension,
            "id_list": self.id_list,
            "metadata_by_id": self.metadata_by_id,
        }
        (out_dir / "metadata.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(
        cls,
        directory: str | Path,
        embed_fn: Optional[Callable[[list[str]], np.ndarray]] = None,
    ) -> ClaimVectorStore:
        """Load a persisted FAISS index and metadata mapping from disk."""
        in_dir = Path(directory)
        payload = json.loads((in_dir / "metadata.json").read_text(encoding="utf-8"))
        store = cls(
            model_name=payload.get("model_name"),
            embed_fn=embed_fn,
            dimension=payload.get("dimension"),
        )
        store.index = _get_faiss().read_index(str(in_dir / "index.faiss"))
        store.id_list = payload["id_list"]
        store.metadata_by_id = payload["metadata_by_id"]
        return store
