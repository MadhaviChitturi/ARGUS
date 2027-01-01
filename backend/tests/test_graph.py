"""Unit tests for Neo4j client constraints, upserts, and temporal graph queries."""

from __future__ import annotations

from typing import Any, Optional

import pytest

from backend.app.claims.extractor import AtomicClaim
from backend.app.graph.neo4j_client import CONSTRAINT_STATEMENTS, Neo4jClient
from backend.app.graph.queries import (
    get_session_graph,
    get_speaker_timeline,
    update_review_decision,
    upsert_claim_and_links,
    upsert_claim_relation,
    upsert_visual_event,
)
from backend.app.reasoning.hybrid_reasoner import ComparisonFinding
from backend.app.reasoning.nli_classifier import NLIResult


class _RecordingClient(Neo4jClient):
    """In-memory fake Neo4jClient recording executed Cypher queries and returning canned rows."""

    def __init__(self, responses: Optional[list[list[dict[str, Any]]]] = None) -> None:
        super().__init__(uri="bolt://fake", user="neo4j", password="pw")
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._responses = list(responses or [])

    def run_query(
        self, cypher: str, parameters: Optional[dict[str, Any]] = None
    ) -> list[dict[str, Any]]:
        self.calls.append((cypher, parameters or {}))
        return self._responses.pop(0) if self._responses else []


def test_ensure_constraints_runs_all_six_statements() -> None:
    client = _RecordingClient()
    stmts = client.ensure_constraints()
    assert len(stmts) == len(CONSTRAINT_STATEMENTS) == 6
    assert len(client.calls) == 6
    assert any("VisualEvent" in s for s, _ in client.calls)


def test_upsert_claim_and_relation_provenance() -> None:
    client = _RecordingClient()
    claim = AtomicClaim(
        claim_id="C_1",
        speaker_id="SPEAKER_01",
        session_id="SESSION_01",
        start_seconds=12.0,
        end_seconds=19.0,
        claim_text="No funds were allocated.",
        subject="government",
        predicate="allocated",
        object="funds",
        topic="budget",
        polarity="negative",
        modality="asserted",
        source_span="No funds were allocated.",
        extraction_confidence=0.91,
    )
    upsert_claim_and_links(client, claim, speaker_name="MP Smith", identity_status="verified", identity_confidence=0.95)
    assert "MERGE (c:Claim" in client.calls[0][0]
    assert client.calls[0][1]["claim_id"] == "C_1"

    finding = ComparisonFinding(
        claim_a_id="C_1",
        claim_b_id="C_2",
        relation_label="CONTRADICTION",
        display_label="Potential Contradiction",
        rationale="Direct polarity conflict.",
        temporal_and_scope_check="Same period.",
        evidence_span_a="No funds were allocated.",
        evidence_span_b="Funds were allocated.",
        confidence=0.88,
        nli_scores=NLIResult(
            label="contradiction", entailment=0.05, contradiction=0.85, neutral=0.10, model_name="deberta"
        ),
        model_version="nli=deberta|llm=qwen",
    )
    upsert_claim_relation(client, finding, finding_id="F_001")
    rel_cypher, rel_params = client.calls[1]
    assert "CONTRADICTS" in rel_cypher
    assert rel_params["finding_id"] == "F_001"
    assert rel_params["nli_score"] == 0.85
    assert rel_params["llm_confidence"] == 0.88
    assert rel_params["model_version"] == "nli=deberta|llm=qwen"


def test_upsert_visual_event_aligns_with_session_and_claim() -> None:
    client = _RecordingClient()
    upsert_visual_event(
        client,
        event_id="VE_1",
        session_id="SESSION_01",
        event_type="head_turn",
        start_seconds=14.0,
        end_seconds=15.5,
        description="Speaker turned toward bench.",
        confidence=0.72,
        claim_id="C_1",
    )
    assert len(client.calls) == 2
    assert "OBSERVED_DURING" in client.calls[0][0]
    assert "ALIGNS_WITH" in client.calls[1][0]


def test_get_session_graph_and_timeline_and_review_update() -> None:
    canned_claims = [
        {
            "speaker_id": "SPEAKER_01",
            "speaker_name": "MP Smith",
            "claim_id": "C_1",
            "claim_text": "Claim one",
            "start_seconds": 10.0,
            "topic": "budget",
        }
    ]
    canned_rels = [
        {
            "source": "C_1",
            "target": "C_2",
            "relation_type": "CONTRADICTS",
            "finding_id": "F_001",
            "reviewer_status": "pending_review",
            "confidence": 0.88,
        }
    ]
    canned_timeline = [{"claim_id": "C_1", "topic": "budget"}]
    canned_review = [{"finding_id": "F_001", "reviewer_status": "confirmed", "reviewer_notes": "Verified clip"}]

    client = _RecordingClient(responses=[canned_claims, canned_rels, canned_timeline, canned_review])

    graph = get_session_graph(client, "SESSION_01")
    assert len(graph["nodes"]) == 3
    assert len(graph["edges"]) == 3

    timeline = get_speaker_timeline(client, "SPEAKER_01", topic="budget")
    assert timeline == canned_timeline

    updated = update_review_decision(client, "F_001", "confirmed", "Verified clip")
    assert updated["reviewer_status"] == "confirmed"

    empty_client = _RecordingClient(responses=[[]])
    with pytest.raises(KeyError):
        update_review_decision(empty_client, "F_MISSING", "rejected")
