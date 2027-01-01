"""Cypher upsert operations and temporal graph queries for ARGUS."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from backend.app.claims.extractor import AtomicClaim
from backend.app.graph.neo4j_client import Neo4jClient
from backend.app.reasoning.hybrid_reasoner import ComparisonFinding

_RELATION_EDGE_MAP: dict[str, str] = {
    "CONSISTENT": "SUPPORTS",
    "CONTRADICTION": "CONTRADICTS",
    "REVISION": "REVISED_BY",
    "CLARIFICATION": "CLARIFIES",
    "INSUFFICIENT_CONTEXT": "INSUFFICIENT_CONTEXT",
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def upsert_session(
    client: Neo4jClient,
    session_id: str,
    source_name: str,
    session_date: str,
) -> None:
    """Create or update a Session node."""
    cypher = """
    MERGE (s:Session {session_id: $session_id})
    SET s.source_name = $source_name,
        s.session_date = $session_date
    """
    client.run_query(
        cypher,
        {"session_id": session_id, "source_name": source_name, "session_date": session_date},
    )


def upsert_claim_and_links(
    client: Neo4jClient,
    claim: AtomicClaim,
    speaker_name: Optional[str] = None,
    identity_status: str = "unknown",
    identity_confidence: float = 0.0,
    evidence_id: Optional[str] = None,
    clip_path: Optional[str] = None,
) -> None:
    """Upsert Speaker, Claim, Topic, Session, Evidence nodes and structural edges."""
    ev_id = evidence_id or f"EV_{claim.claim_id}"
    cypher = """
    MERGE (sp:Speaker {speaker_id: $speaker_id})
    SET sp.speaker_name = COALESCE($speaker_name, sp.speaker_name),
        sp.identity_status = $identity_status,
        sp.identity_confidence = $identity_confidence

    MERGE (sess:Session {session_id: $session_id})

    MERGE (t:Topic {name: $topic})

    MERGE (c:Claim {claim_id: $claim_id})
    SET c.claim_text = $claim_text,
        c.subject = $subject,
        c.predicate = $predicate,
        c.object = $object,
        c.polarity = $polarity,
        c.quantity = $quantity,
        c.time_reference = $time_reference,
        c.modality = $modality,
        c.start_seconds = $start_seconds,
        c.end_seconds = $end_seconds,
        c.source_span = $source_span,
        c.extraction_confidence = $extraction_confidence

    MERGE (ev:Evidence {evidence_id: $evidence_id})
    SET ev.source_span = $source_span,
        ev.start_seconds = $start_seconds,
        ev.end_seconds = $end_seconds,
        ev.clip_path = $clip_path

    MERGE (sp)-[:MADE]->(c)
    MERGE (c)-[:ABOUT]->(t)
    MERGE (c)-[:OCCURRED_IN]->(sess)
    MERGE (c)-[:EVIDENCED_BY]->(ev)
    """
    client.run_query(
        cypher,
        {
            "speaker_id": claim.speaker_id,
            "speaker_name": speaker_name,
            "identity_status": identity_status,
            "identity_confidence": identity_confidence,
            "session_id": claim.session_id,
            "topic": claim.topic,
            "claim_id": claim.claim_id,
            "claim_text": claim.claim_text,
            "subject": claim.subject,
            "predicate": claim.predicate,
            "object": claim.object,
            "polarity": claim.polarity,
            "quantity": claim.quantity,
            "time_reference": claim.time_reference,
            "modality": claim.modality,
            "start_seconds": claim.start_seconds,
            "end_seconds": claim.end_seconds,
            "source_span": claim.source_span,
            "extraction_confidence": claim.extraction_confidence,
            "evidence_id": ev_id,
            "clip_path": clip_path,
        },
    )


def upsert_claim_relation(
    client: Neo4jClient,
    finding: ComparisonFinding,
    finding_id: str,
) -> None:
    """Create a provenance-tracked relation edge between Claim A and Claim B."""
    edge_type = _RELATION_EDGE_MAP.get(finding.relation_label, "INSUFFICIENT_CONTEXT")
    cypher = f"""
    MATCH (a:Claim {{claim_id: $claim_a_id}})
    MATCH (b:Claim {{claim_id: $claim_b_id}})
    MERGE (a)-[r:{edge_type} {{finding_id: $finding_id}}]->(b)
    SET r.relation_label = $relation_label,
        r.display_label = $display_label,
        r.model_version = $model_version,
        r.nli_score = $nli_score,
        r.llm_confidence = $llm_confidence,
        r.rationale = $rationale,
        r.created_at = $created_at,
        r.reviewer_status = COALESCE(r.reviewer_status, 'pending_review')
    """
    client.run_query(
        cypher,
        {
            "claim_a_id": finding.claim_a_id,
            "claim_b_id": finding.claim_b_id,
            "finding_id": finding_id,
            "relation_label": finding.relation_label,
            "display_label": finding.display_label,
            "model_version": finding.model_version,
            "nli_score": finding.nli_scores.contradiction,
            "llm_confidence": finding.confidence,
            "rationale": finding.rationale,
            "created_at": _utc_now_iso(),
        },
    )


def upsert_visual_event(
    client: Neo4jClient,
    event_id: str,
    session_id: str,
    event_type: str,
    start_seconds: float,
    end_seconds: float,
    description: str,
    confidence: float,
    claim_id: Optional[str] = None,
) -> None:
    """Upsert a VisualEvent node linked to a Session and optionally aligned to a Claim."""
    cypher = """
    MERGE (v:VisualEvent {event_id: $event_id})
    SET v.event_type = $event_type,
        v.start_seconds = $start_seconds,
        v.end_seconds = $end_seconds,
        v.description = $description,
        v.confidence = $confidence,
        v.separate_from_claim_reasoning = true

    WITH v
    MATCH (s:Session {session_id: $session_id})
    MERGE (v)-[:OBSERVED_DURING]->(s)
    """
    client.run_query(
        cypher,
        {
            "event_id": event_id,
            "session_id": session_id,
            "event_type": event_type,
            "start_seconds": start_seconds,
            "end_seconds": end_seconds,
            "description": description,
            "confidence": confidence,
        },
    )

    if claim_id:
        align_cypher = """
        MATCH (v:VisualEvent {event_id: $event_id})
        MATCH (c:Claim {claim_id: $claim_id})
        MERGE (v)-[:ALIGNS_WITH]->(c)
        """
        client.run_query(align_cypher, {"event_id": event_id, "claim_id": claim_id})


def get_speaker_timeline(
    client: Neo4jClient,
    speaker_id: str,
    topic: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Retrieve chronological claims for a speaker, optionally filtered by topic."""
    cypher = """
    MATCH (sp:Speaker {speaker_id: $speaker_id})-[:MADE]->(c:Claim)-[:OCCURRED_IN]->(s:Session)
    MATCH (c)-[:ABOUT]->(t:Topic)
    WHERE $topic IS NULL OR toLower(t.name) CONTAINS toLower($topic)
    OPTIONAL MATCH (c)-[r:SUPPORTS|CONTRADICTS|REVISED_BY|CLARIFIES|INSUFFICIENT_CONTEXT]->(other:Claim)
    RETURN c.claim_id AS claim_id,
           c.claim_text AS claim_text,
           c.start_seconds AS start_seconds,
           c.end_seconds AS end_seconds,
           c.modality AS modality,
           c.time_reference AS time_reference,
           s.session_id AS session_id,
           s.session_date AS session_date,
           t.name AS topic,
           collect({
               finding_id: r.finding_id,
               relation_type: type(r),
               target_claim_id: other.claim_id,
               reviewer_status: r.reviewer_status,
               llm_confidence: r.llm_confidence
           }) AS relations
    ORDER BY s.session_date ASC, c.start_seconds ASC
    """
    return client.run_query(cypher, {"speaker_id": speaker_id, "topic": topic})


def get_session_graph(client: Neo4jClient, session_id: str) -> dict[str, Any]:
    """Return nodes and edges for a session formatted for frontend visualisation."""
    nodes_cypher = """
    MATCH (sp:Speaker)-[:MADE]->(c:Claim)-[:OCCURRED_IN]->(s:Session {session_id: $session_id})
    MATCH (c)-[:ABOUT]->(t:Topic)
    RETURN sp.speaker_id AS speaker_id,
           sp.speaker_name AS speaker_name,
           c.claim_id AS claim_id,
           c.claim_text AS claim_text,
           c.start_seconds AS start_seconds,
           t.name AS topic
    """
    edges_cypher = """
    MATCH (a:Claim)-[:OCCURRED_IN]->(:Session {session_id: $session_id})
    MATCH (a)-[r:SUPPORTS|CONTRADICTS|REVISED_BY|CLARIFIES|INSUFFICIENT_CONTEXT]->(b:Claim)
    RETURN a.claim_id AS source,
           b.claim_id AS target,
           type(r) AS relation_type,
           r.finding_id AS finding_id,
           r.reviewer_status AS reviewer_status,
           r.llm_confidence AS confidence
    """
    claim_rows = client.run_query(nodes_cypher, {"session_id": session_id})
    relation_rows = client.run_query(edges_cypher, {"session_id": session_id})

    nodes: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []

    for row in claim_rows:
        sp_id = row["speaker_id"]
        c_id = row["claim_id"]
        t_id = f"topic:{row['topic']}"
        nodes.setdefault(
            sp_id,
            {"id": sp_id, "type": "speaker", "label": row.get("speaker_name") or sp_id},
        )
        nodes.setdefault(
            c_id,
            {
                "id": c_id,
                "type": "claim",
                "label": row["claim_text"],
                "start_seconds": row.get("start_seconds"),
            },
        )
        nodes.setdefault(t_id, {"id": t_id, "type": "topic", "label": row["topic"]})
        edges.append({"source": sp_id, "target": c_id, "type": "MADE"})
        edges.append({"source": c_id, "target": t_id, "type": "ABOUT"})

    for rel in relation_rows:
        edges.append(
            {
                "source": rel["source"],
                "target": rel["target"],
                "type": rel["relation_type"],
                "finding_id": rel.get("finding_id"),
                "reviewer_status": rel.get("reviewer_status"),
                "confidence": rel.get("confidence"),
            }
        )

    return {"session_id": session_id, "nodes": list(nodes.values()), "edges": edges}


def update_review_decision(
    client: Neo4jClient,
    finding_id: str,
    decision: str,
    reviewer_notes: Optional[str] = None,
) -> dict[str, Any]:
    """Update reviewer_status and notes on a claim relation edge by finding_id."""
    cypher = """
    MATCH ()-[r {finding_id: $finding_id}]->()
    SET r.reviewer_status = $decision,
        r.reviewer_notes = $reviewer_notes,
        r.reviewed_at = $reviewed_at
    RETURN r.finding_id AS finding_id,
           r.reviewer_status AS reviewer_status,
           r.reviewer_notes AS reviewer_notes,
           r.reviewed_at AS reviewed_at
    """
    rows = client.run_query(
        cypher,
        {
            "finding_id": finding_id,
            "decision": decision,
            "reviewer_notes": reviewer_notes,
            "reviewed_at": _utc_now_iso(),
        },
    )
    if not rows:
        raise KeyError(f"Finding edge not found in graph: {finding_id}")
    return rows[0]
