"""Integration tests for ARGUS FastAPI endpoints using an isolated SQLite database."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.api.db import create_session_factory, get_db
from backend.app.claims.extractor import AtomicClaim
from backend.app.reasoning.hybrid_reasoner import ComparisonFinding
from backend.app.reasoning.nli_classifier import NLIResult
from backend.main import app


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    db_path = tmp_path / "test_argus.db"
    factory = create_session_factory(f"sqlite:///{db_path.as_posix()}")

    def override_get_db():
        db = factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    monkeypatch.setattr("backend.app.api.routes._try_neo4j_sync", lambda *a, **kw: None)
    monkeypatch.setattr("backend.app.api.routes.VECTOR_STORE_DIR", tmp_path / "faiss_store")

    with TestClient(app) as tc:
        yield tc
    app.dependency_overrides.clear()


def test_health_and_session_lifecycle(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"

    # 1. Create session
    create_resp = client.post(
        "/api/sessions",
        json={
            "session_id": "S_TEST_01",
            "source_name": "UK Hansard",
            "session_date": "2025-02-10",
        },
    )
    assert create_resp.status_code == 200
    assert create_resp.json()["session_id"] == "S_TEST_01"

    # 2. Load existing transcript
    aligned_file = tmp_path / "aligned.json"
    aligned_file.write_text(
        json.dumps(
            {
                "segments": [
                    {"start_seconds": 10.0, "end_seconds": 15.0, "text": "No funds were allocated."},
                    {"start_seconds": 50.0, "end_seconds": 55.0, "text": "We allocated 50 million."},
                ]
            }
        ),
        encoding="utf-8",
    )
    t_resp = client.post(
        "/api/sessions/S_TEST_01/transcribe",
        json={"existing_transcript_path": aligned_file.as_posix()},
    )
    assert t_resp.status_code == 200
    assert t_resp.json()["segment_count"] == 2

    # 3. Diarize (empty turns -> ambiguous/unverified speaker mapping check)
    d_resp = client.post("/api/sessions/S_TEST_01/diarize", json={"verified_mapping": {}})
    assert d_resp.status_code == 200
    assert d_resp.json()["speakers"][0]["identity_status"] == "ambiguous"
    assert d_resp.json()["speakers"][0]["identity_confidence"] < 0.5

    # 4. Extract claims (mock LLM)
    def fake_extract(session_id: str, speaker_id: str, start_seconds: float, end_seconds: float, segment_text: str):
        return [
            AtomicClaim(
                claim_id="",
                speaker_id=speaker_id,
                session_id=session_id,
                start_seconds=start_seconds,
                end_seconds=end_seconds,
                claim_text=segment_text,
                subject="government",
                predicate="allocated",
                object="funds",
                topic="budget",
                polarity="negative" if "No" in segment_text else "positive",
                modality="asserted",
                source_span=segment_text,
                extraction_confidence=0.9,
            )
        ]

    monkeypatch.setattr("backend.app.api.routes.extract_claims_from_segment", fake_extract)
    monkeypatch.setattr(
        "backend.app.api.routes.ClaimVectorStore.save",
        lambda self, directory: None,
    )
    monkeypatch.setattr(
        "backend.app.api.routes.ClaimVectorStore.add_claims",
        lambda self, claims: len(claims),
    )

    e_resp = client.post("/api/sessions/S_TEST_01/extract-claims")
    assert e_resp.status_code == 200
    assert e_resp.json()["claim_count"] == 2

    # 5. Speaker timeline
    tl_resp = client.get("/api/speakers/SPEAKER_UNKNOWN/timeline")
    assert tl_resp.status_code == 200
    claims = tl_resp.json()["claims"]
    assert len(claims) == 2

    # 6. Compare claims (mock HybridReasoner)
    monkeypatch.setattr(
        "backend.app.api.routes.HybridReasoner.compare_claims",
        lambda self, ca, cb: ComparisonFinding(
            claim_a_id=ca.claim_id,
            claim_b_id=cb.claim_id,
            relation_label="CONTRADICTION",
            display_label="Potential Contradiction",
            rationale="Opposite funding statements in the same session.",
            temporal_and_scope_check="Same budget topic.",
            evidence_span_a=ca.source_span,
            evidence_span_b=cb.source_span,
            confidence=0.87,
            nli_scores=NLIResult(
                label="contradiction", entailment=0.05, contradiction=0.85, neutral=0.10, model_name="mock"
            ),
            model_version="mock-v1",
        ),
    )
    cmp_resp = client.post(
        "/api/claims/compare",
        json={"claim_a_id": claims[0]["claim_id"], "claim_b_id": claims[1]["claim_id"]},
    )
    assert cmp_resp.status_code == 200
    finding_id = cmp_resp.json()["finding_id"]
    assert cmp_resp.json()["display_label"] == "Potential Contradiction"

    # 7. Evidence endpoint
    ev_resp = client.get(f"/api/findings/{finding_id}/evidence")
    assert ev_resp.status_code == 200
    assert ev_resp.json()["claim_a"]["source_span"] == "No funds were allocated."

    # 8. Graph endpoint
    g_resp = client.get("/api/graph/S_TEST_01")
    assert g_resp.status_code == 200
    assert len(g_resp.json()["nodes"]) >= 3

    # 9. Review decision
    rev_resp = client.post(
        f"/api/reviews/{finding_id}",
        json={"decision": "confirm", "reviewer_notes": "Confirmed from transcript."},
    )
    assert rev_resp.status_code == 200
    assert rev_resp.json()["reviewer_status"] == "confirm"


def test_evaluation_report_endpoint(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report_path = tmp_path / "ablation_results.json"
    bench_path = tmp_path / "benchmark_template.json"
    bench_path.write_text(
        json.dumps(
            [
                {
                    "pair_id": "P1",
                    "relation_label": "CONTRADICTION",
                    "nli_only_pred": "CONSISTENT",
                    "llm_only_pred": "CONTRADICTION",
                    "hybrid_pred": "CONTRADICTION",
                }
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr("backend.app.api.routes.EVAL_REPORT_PATH", report_path)
    monkeypatch.setattr("backend.app.api.routes.BENCHMARK_PATH", bench_path)

    # First call computes from benchmark_template.json and caches to report_path
    resp1 = client.get("/api/evaluation/report")
    assert resp1.status_code == 200
    body1 = resp1.json()
    assert body1["source"] == "benchmark_template.json"
    assert body1["benchmark_size"] == 1
    assert body1["experiments"]["hybrid_nli_llm"]["accuracy"] == 1.0
    assert report_path.exists()

    # Second call reads directly from cached ablation_results.json
    resp2 = client.get("/api/evaluation/report")
    assert resp2.status_code == 200
    body2 = resp2.json()
    assert body2["source"] == "ablation_results.json"
    assert body2["benchmark_size"] == 1
