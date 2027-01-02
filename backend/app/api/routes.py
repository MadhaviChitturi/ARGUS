"""FastAPI REST endpoints implementing Appendix B of the ARGUS blueprint."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.app.api.db import ClaimRecord, FindingRecord, ReviewRecord, SessionRecord, get_db
from backend.app.claims.extractor import AtomicClaim, extract_claims_from_segment
from backend.app.claims.normalizer import normalize_claim
from backend.app.evidence.clip_retriever import retrieve_paired_evidence
from backend.app.graph.neo4j_client import Neo4jClient
from backend.app.graph.queries import (
    get_session_graph,
    update_review_decision,
    upsert_claim_and_links,
    upsert_claim_relation,
    upsert_session,
)
from backend.app.ingestion.media_ingest import MediaManifest, ingest_media
from backend.app.reasoning.hybrid_reasoner import HybridReasoner
from backend.app.retrieval.vector_store import ClaimVectorStore
from backend.app.speech.diarize import SpeakerTurn, diarize_audio
from backend.app.speech.speaker_mapper import SessionTranscript, align_and_save_transcript
from backend.app.speech.transcribe import TranscriptSegment, load_existing_transcript, transcribe_audio
from evaluation.run_ablations import _hybrid_stub, _llm_only_stub, _nli_only_stub, run_ablation_suite

router = APIRouter(prefix="/api", tags=["argus"])

VECTOR_STORE_DIR = Path("data/manifests/faiss_store")
EVAL_REPORT_PATH = Path("evaluation/reports/ablation_results.json")
BENCHMARK_PATH = Path("data/annotations/benchmark_template.json")


class CreateSessionRequest(BaseModel):
    session_id: str
    source_name: str
    session_date: str
    media_path: Optional[str] = None
    media_offset_seconds: float = 0.0


class TranscribeRequest(BaseModel):
    existing_transcript_path: Optional[str] = None
    model_size: str = "base"
    language: Optional[str] = "en"


class DiarizeRequest(BaseModel):
    verified_mapping: dict[str, str] = Field(default_factory=dict)
    num_speakers: Optional[int] = None


class ClaimSearchRequest(BaseModel):
    query_text: str
    top_k: int = 10
    speaker_id: Optional[str] = None
    topic: Optional[str] = None


class ClaimCompareRequest(BaseModel):
    claim_a_id: str
    claim_b_id: str


class ReviewRequest(BaseModel):
    decision: Literal["confirm", "reject", "mark_as_revision", "flag_insufficient_evidence"]
    reviewer_notes: Optional[str] = None


def _get_vector_store() -> ClaimVectorStore:
    if (VECTOR_STORE_DIR / "metadata.json").exists():
        return ClaimVectorStore.load(VECTOR_STORE_DIR)
    return ClaimVectorStore()


def _try_neo4j_sync(fn: Any, *args: Any, **kwargs: Any) -> None:
    """Sync to Neo4j when available; skip gracefully if Neo4j is not running."""
    try:
        with Neo4jClient() as client:
            fn(client, *args, **kwargs)
    except Exception:
        pass


@router.get("/sessions")
def list_sessions(db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    rows = db.query(SessionRecord).order_by(SessionRecord.created_at.desc()).all()
    return [
        {
            "session_id": r.session_id,
            "source_name": r.source_name,
            "session_date": r.session_date,
            "status": r.status,
            "manifest_path": r.manifest_path,
            "transcript_path": r.transcript_path,
        }
        for r in rows
    ]


@router.post("/sessions")
def create_session(req: CreateSessionRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    existing = db.get(SessionRecord, req.session_id)
    if existing:
        raise HTTPException(status_code=409, detail=f"Session {req.session_id} already exists.")

    manifest_path = ""
    status = "created"
    if req.media_path:
        manifest = ingest_media(
            media_path=req.media_path,
            session_id=req.session_id,
            source_name=req.source_name,
            session_date=req.session_date,
            media_offset_seconds=req.media_offset_seconds,
        )
        manifest_path = f"data/manifests/{req.session_id}_manifest.json"
        status = "ingested"

    record = SessionRecord(
        session_id=req.session_id,
        source_name=req.source_name,
        session_date=req.session_date,
        media_path=req.media_path or "",
        manifest_path=manifest_path,
        media_offset_seconds=req.media_offset_seconds,
        status=status,
    )
    db.add(record)
    db.commit()
    _try_neo4j_sync(upsert_session, req.session_id, req.source_name, req.session_date)

    return {"session_id": record.session_id, "status": record.status, "manifest_path": manifest_path}


@router.post("/sessions/{session_id}/transcribe")
def transcribe_session(
    session_id: str,
    req: TranscribeRequest = TranscribeRequest(),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    session = db.get(SessionRecord, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    if req.existing_transcript_path:
        segments = load_existing_transcript(req.existing_transcript_path)
    else:
        if not session.manifest_path or not Path(session.manifest_path).exists():
            raise HTTPException(status_code=400, detail="Session has no media manifest for ASR.")
        manifest = MediaManifest.model_validate_json(
            Path(session.manifest_path).read_text(encoding="utf-8")
        )
        segments = transcribe_audio(
            manifest.audio_path, model_size=req.model_size, language=req.language
        )

    out_file = Path("data/sample_metadata") / f"{session_id}_asr.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps([s.model_dump() for s in segments], indent=2), encoding="utf-8")

    session.transcript_path = out_file.as_posix()
    session.status = "transcribed"
    db.commit()
    return {"session_id": session_id, "segment_count": len(segments), "transcript_path": session.transcript_path}


@router.post("/sessions/{session_id}/diarize")
def diarize_session(
    session_id: str,
    req: DiarizeRequest = DiarizeRequest(),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    session = db.get(SessionRecord, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    if not session.transcript_path or not Path(session.transcript_path).exists():
        raise HTTPException(status_code=400, detail="Run transcription before diarization.")

    raw_segs = json.loads(Path(session.transcript_path).read_text(encoding="utf-8"))
    segments = [TranscriptSegment.model_validate(s) for s in raw_segs]

    turns: list[SpeakerTurn] = []
    if session.manifest_path and Path(session.manifest_path).exists():
        manifest = MediaManifest.model_validate_json(
            Path(session.manifest_path).read_text(encoding="utf-8")
        )
        turns = diarize_audio(manifest.audio_path, num_speakers=req.num_speakers)

    combined = align_and_save_transcript(
        session_id=session_id,
        segments=segments,
        turns=turns,
        verified_mapping=req.verified_mapping,
    )
    combined_path = f"data/sample_metadata/{session_id}_transcript.json"
    session.transcript_path = combined_path
    session.status = "diarized"
    db.commit()
    return {
        "session_id": session_id,
        "speaker_count": len(combined.speakers),
        "speakers": [s.model_dump() for s in combined.speakers],
        "transcript_path": combined_path,
    }


@router.post("/sessions/{session_id}/extract-claims")
def extract_session_claims(session_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    session = db.get(SessionRecord, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    if not session.transcript_path or not Path(session.transcript_path).exists():
        raise HTTPException(status_code=400, detail="Transcript not found for session.")

    payload = json.loads(Path(session.transcript_path).read_text(encoding="utf-8"))
    transcript = SessionTranscript.model_validate(payload)

    extracted_claims: list[AtomicClaim] = []
    for seg in transcript.segments:
        raw_claims = extract_claims_from_segment(
            session_id=session_id,
            speaker_id=seg.speaker_id,
            start_seconds=seg.start_seconds,
            end_seconds=seg.end_seconds,
            segment_text=seg.text,
        )
        for idx, claim in enumerate(raw_claims, start=1):
            claim.claim_id = f"{session_id}_C_{len(extracted_claims) + 1:05d}"
            norm = normalize_claim(claim)
            extracted_claims.append(norm)

            db.merge(
                ClaimRecord(
                    claim_id=norm.claim_id,
                    session_id=session_id,
                    speaker_id=norm.speaker_id,
                    speaker_name=seg.speaker_name,
                    identity_status=seg.identity_status,
                    identity_confidence=seg.identity_confidence,
                    start_seconds=norm.start_seconds,
                    end_seconds=norm.end_seconds,
                    topic=norm.topic,
                    claim_text=norm.claim_text,
                    source_span=norm.source_span,
                    modality=norm.modality,
                    polarity=norm.polarity,
                    time_reference=norm.time_reference,
                    extraction_confidence=norm.extraction_confidence,
                    payload_json=norm.model_dump_json(),
                )
            )
            _try_neo4j_sync(
                upsert_claim_and_links,
                norm,
                speaker_name=seg.speaker_name,
                identity_status=seg.identity_status,
                identity_confidence=seg.identity_confidence,
            )

    if extracted_claims:
        store = _get_vector_store()
        store.add_claims(extracted_claims)
        store.save(VECTOR_STORE_DIR)

    session.status = "claims_extracted"
    db.commit()
    return {"session_id": session_id, "claim_count": len(extracted_claims)}


@router.post("/claims/search")
def search_claims(req: ClaimSearchRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    store = _get_vector_store()
    if store.index is not None and store.index.ntotal > 0:
        hits = store.search_candidates(
            query_claim=req.query_text,
            top_k=req.top_k,
            speaker_id=req.speaker_id,
            topic=req.topic,
        )
        return {"results": [h.model_dump() for h in hits]}

    query = db.query(ClaimRecord)
    if req.speaker_id:
        query = query.filter(ClaimRecord.speaker_id == req.speaker_id)
    if req.topic:
        query = query.filter(ClaimRecord.topic.ilike(f"%{req.topic}%"))
    rows = query.limit(req.top_k).all()
    return {
        "results": [
            {
                "claim_id": r.claim_id,
                "similarity_score": 1.0 if req.query_text.lower() in r.claim_text.lower() else 0.5,
                "same_speaker": bool(req.speaker_id and r.speaker_id == req.speaker_id),
                "metadata": json.loads(r.payload_json),
            }
            for r in rows
        ]
    }


@router.post("/claims/compare")
def compare_claims(req: ClaimCompareRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    rec_a = db.get(ClaimRecord, req.claim_a_id)
    rec_b = db.get(ClaimRecord, req.claim_b_id)
    if not rec_a or not rec_b:
        raise HTTPException(status_code=404, detail="One or both claims not found.")

    claim_a = AtomicClaim.model_validate_json(rec_a.payload_json)
    claim_b = AtomicClaim.model_validate_json(rec_b.payload_json)

    reasoner = HybridReasoner()
    finding = reasoner.compare_claims(claim_a, claim_b)
    finding_id = f"F_{uuid.uuid4().hex[:10]}"

    db.add(
        FindingRecord(
            finding_id=finding_id,
            claim_a_id=claim_a.claim_id,
            claim_b_id=claim_b.claim_id,
            relation_label=finding.relation_label,
            display_label=finding.display_label,
            rationale=finding.rationale,
            temporal_and_scope_check=finding.temporal_and_scope_check,
            confidence=finding.confidence,
            nli_scores_json=finding.nli_scores.model_dump_json(),
            assumptions_json=json.dumps(finding.assumptions),
            model_version=finding.model_version,
            prompt_version=finding.prompt_version,
            reviewer_status="pending_review",
        )
    )
    db.commit()
    _try_neo4j_sync(upsert_claim_relation, finding, finding_id=finding_id)

    return {"finding_id": finding_id, **finding.model_dump(), "reviewer_status": "pending_review"}


@router.get("/speakers/{speaker_id}/timeline")
def speaker_timeline(
    speaker_id: str,
    topic: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    query = db.query(ClaimRecord).filter(ClaimRecord.speaker_id == speaker_id)
    if topic:
        query = query.filter(ClaimRecord.topic.ilike(f"%{topic}%"))
    claims = query.order_by(ClaimRecord.start_seconds.asc()).all()

    claim_ids = [c.claim_id for c in claims]
    findings = (
        db.query(FindingRecord)
        .filter(
            (FindingRecord.claim_a_id.in_(claim_ids)) | (FindingRecord.claim_b_id.in_(claim_ids))
        )
        .all()
        if claim_ids
        else []
    )

    return {
        "speaker_id": speaker_id,
        "claims": [
            {
                "claim_id": c.claim_id,
                "session_id": c.session_id,
                "speaker_name": c.speaker_name,
                "identity_status": c.identity_status,
                "identity_confidence": c.identity_confidence,
                "topic": c.topic,
                "claim_text": c.claim_text,
                "source_span": c.source_span,
                "start_seconds": c.start_seconds,
                "end_seconds": c.end_seconds,
                "modality": c.modality,
                "time_reference": c.time_reference,
            }
            for c in claims
        ],
        "findings": [
            {
                "finding_id": f.finding_id,
                "claim_a_id": f.claim_a_id,
                "claim_b_id": f.claim_b_id,
                "relation_label": f.relation_label,
                "display_label": f.display_label,
                "confidence": f.confidence,
                "reviewer_status": f.reviewer_status,
            }
            for f in findings
        ],
    }


@router.get("/findings/{finding_id}/evidence")
def get_finding_evidence(finding_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    finding = db.get(FindingRecord, finding_id)
    if not finding:
        raise HTTPException(status_code=404, detail="Finding not found.")

    rec_a = db.get(ClaimRecord, finding.claim_a_id)
    rec_b = db.get(ClaimRecord, finding.claim_b_id)
    if not rec_a or not rec_b:
        raise HTTPException(status_code=404, detail="Associated claims not found.")

    sess_a = db.get(SessionRecord, rec_a.session_id)
    sess_b = db.get(SessionRecord, rec_b.session_id)

    paired_clips: Optional[dict[str, Any]] = None
    if (
        sess_a
        and sess_b
        and sess_a.manifest_path
        and sess_b.manifest_path
        and Path(sess_a.manifest_path).exists()
        and Path(sess_b.manifest_path).exists()
    ):
        try:
            manifest_a = MediaManifest.model_validate_json(
                Path(sess_a.manifest_path).read_text(encoding="utf-8")
            )
            manifest_b = MediaManifest.model_validate_json(
                Path(sess_b.manifest_path).read_text(encoding="utf-8")
            )
            paired = retrieve_paired_evidence(
                finding_id=finding_id,
                claim_a=AtomicClaim.model_validate_json(rec_a.payload_json),
                manifest_a=manifest_a,
                claim_b=AtomicClaim.model_validate_json(rec_b.payload_json),
                manifest_b=manifest_b,
            )
            paired_clips = paired.model_dump()
        except Exception:
            paired_clips = None

    return {
        "finding_id": finding.finding_id,
        "relation_label": finding.relation_label,
        "display_label": finding.display_label,
        "rationale": finding.rationale,
        "temporal_and_scope_check": finding.temporal_and_scope_check,
        "confidence": finding.confidence,
        "nli_scores": json.loads(finding.nli_scores_json),
        "assumptions": json.loads(finding.assumptions_json),
        "model_version": finding.model_version,
        "prompt_version": finding.prompt_version,
        "reviewer_status": finding.reviewer_status,
        "claim_a": {
            "claim_id": rec_a.claim_id,
            "session_id": rec_a.session_id,
            "speaker_id": rec_a.speaker_id,
            "speaker_name": rec_a.speaker_name,
            "identity_status": rec_a.identity_status,
            "identity_confidence": rec_a.identity_confidence,
            "claim_text": rec_a.claim_text,
            "source_span": rec_a.source_span,
            "start_seconds": rec_a.start_seconds,
            "end_seconds": rec_a.end_seconds,
        },
        "claim_b": {
            "claim_id": rec_b.claim_id,
            "session_id": rec_b.session_id,
            "speaker_id": rec_b.speaker_id,
            "speaker_name": rec_b.speaker_name,
            "identity_status": rec_b.identity_status,
            "identity_confidence": rec_b.identity_confidence,
            "claim_text": rec_b.claim_text,
            "source_span": rec_b.source_span,
            "start_seconds": rec_b.start_seconds,
            "end_seconds": rec_b.end_seconds,
        },
        "clips": paired_clips,
        "visual_observations": [],
        "visual_disclaimer": "Visual observations are separate from claim consistency reasoning and never establish deception.",
    }


@router.get("/graph/{session_id}")
def get_graph(session_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    try:
        with Neo4jClient() as client:
            graph = get_session_graph(client, session_id)
            if graph.get("nodes"):
                return graph
    except Exception:
        pass

    claims = db.query(ClaimRecord).filter(ClaimRecord.session_id == session_id).all()
    if not claims:
        raise HTTPException(status_code=404, detail="No graph data found for session.")

    nodes: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []
    claim_ids = [c.claim_id for c in claims]

    for c in claims:
        nodes.setdefault(
            c.speaker_id,
            {"id": c.speaker_id, "type": "speaker", "label": c.speaker_name or c.speaker_id},
        )
        nodes[c.claim_id] = {
            "id": c.claim_id,
            "type": "claim",
            "label": c.claim_text,
            "start_seconds": c.start_seconds,
        }
        topic_id = f"topic:{c.topic}"
        nodes.setdefault(topic_id, {"id": topic_id, "type": "topic", "label": c.topic})
        edges.append({"source": c.speaker_id, "target": c.claim_id, "type": "MADE"})
        edges.append({"source": c.claim_id, "target": topic_id, "type": "ABOUT"})

    findings = (
        db.query(FindingRecord)
        .filter(
            (FindingRecord.claim_a_id.in_(claim_ids)) | (FindingRecord.claim_b_id.in_(claim_ids))
        )
        .all()
    )
    for f in findings:
        edges.append(
            {
                "source": f.claim_a_id,
                "target": f.claim_b_id,
                "type": f.relation_label,
                "finding_id": f.finding_id,
                "reviewer_status": f.reviewer_status,
                "confidence": f.confidence,
            }
        )

    return {"session_id": session_id, "nodes": list(nodes.values()), "edges": edges}


@router.post("/reviews/{finding_id}")
def review_finding(
    finding_id: str,
    req: ReviewRequest,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    finding = db.get(FindingRecord, finding_id)
    if not finding:
        raise HTTPException(status_code=404, detail="Finding not found.")

    finding.reviewer_status = req.decision
    db.add(
        ReviewRecord(
            finding_id=finding_id,
            decision=req.decision,
            reviewer_notes=req.reviewer_notes,
        )
    )
    db.commit()
    _try_neo4j_sync(update_review_decision, finding_id, req.decision, req.reviewer_notes)

    return {
        "finding_id": finding_id,
        "reviewer_status": finding.reviewer_status,
        "reviewer_notes": req.reviewer_notes,
    }


@router.get("/evaluation/report")
def get_evaluation_report() -> dict[str, Any]:
    """Return precomputed ablation results or compute live from the benchmark template."""
    if EVAL_REPORT_PATH.exists():
        data = json.loads(EVAL_REPORT_PATH.read_text(encoding="utf-8"))
        return {"source": EVAL_REPORT_PATH.name, **data}

    if BENCHMARK_PATH.exists():
        pairs = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
        report = run_ablation_suite(
            benchmark_pairs=pairs,
            predictors={
                "nli_only": _nli_only_stub,
                "llm_only": _llm_only_stub,
                "hybrid_nli_llm": _hybrid_stub,
            },
            output_path=EVAL_REPORT_PATH,
        )
        return {"source": BENCHMARK_PATH.name, **report}

    raise HTTPException(
        status_code=404,
        detail="Neither evaluation report nor benchmark template was found.",
    )
