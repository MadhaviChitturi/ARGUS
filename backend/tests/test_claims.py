"""Unit tests for LLM claim extraction, source_span verification, retry logic, and normalisation."""

from __future__ import annotations

import json
from typing import Any

import pytest

from backend.app.claims.extractor import AtomicClaim, extract_claims_from_segment
from backend.app.claims.normalizer import normalize_claim


def _valid_claim_payload(source_span: str) -> list[dict[str, Any]]:
    return [
        {
            "claim_id": "",
            "speaker_id": "SPEAKER_01",
            "session_id": "SESSION_01",
            "start_seconds": 10.0,
            "end_seconds": 18.5,
            "claim_text": "No additional funding was allocated to the NHS.",
            "subject": "government",
            "predicate": "allocated",
            "object": "NHS",
            "topic": "healthcare funding",
            "polarity": "negative",
            "quantity": "£50 million",
            "time_reference": "FY 2024-25",
            "conditions": ["if approved"],
            "modality": "asserted",
            "source_span": source_span,
            "extraction_confidence": 0.92,
        }
    ]


def test_extract_claims_valid(monkeypatch: pytest.MonkeyPatch) -> None:
    segment = "The government has not allocated £50 million to the NHS in FY 2024-25."
    payload = json.dumps(_valid_claim_payload("not allocated £50 million to the NHS"))

    monkeypatch.setattr(
        "backend.app.claims.extractor._call_chat_completion",
        lambda **_: f"```json\n{payload}\n```",
    )

    claims = extract_claims_from_segment("SESSION_01", "SPEAKER_01", 10.0, 18.5, segment)
    assert len(claims) == 1
    assert claims[0].claim_id == "SESSION_01_C_00001"
    assert claims[0].polarity == "negative"


def test_extract_claims_retries_once_on_bad_json(monkeypatch: pytest.MonkeyPatch) -> None:
    segment = "No additional funding was allocated to the project."
    valid_json = json.dumps(_valid_claim_payload("No additional funding was allocated"))
    responses = iter(["{not valid json", valid_json])

    calls: list[list[dict[str, str]]] = []

    def fake_call(messages: list[dict[str, str]], **_: Any) -> str:
        calls.append(messages)
        return next(responses)

    monkeypatch.setattr("backend.app.claims.extractor._call_chat_completion", fake_call)

    claims = extract_claims_from_segment("SESSION_01", "SPEAKER_01", 10.0, 18.5, segment)
    assert len(claims) == 1
    assert len(calls) == 2
    assert "Validation failed" in calls[1][-1]["content"]


def test_extract_claims_rejects_ungrounded_source_span(monkeypatch: pytest.MonkeyPatch) -> None:
    segment = "We reviewed the infrastructure budget."
    bad_payload = json.dumps(_valid_claim_payload("This quote does not exist in segment"))

    monkeypatch.setattr(
        "backend.app.claims.extractor._call_chat_completion",
        lambda **_: bad_payload,
    )

    with pytest.raises(ValueError, match="Claim extraction failed after retry"):
        extract_claims_from_segment("SESSION_01", "SPEAKER_01", 0.0, 5.0, segment)


def test_normalize_claim_preserves_verbatim_fields() -> None:
    claim = AtomicClaim(
        claim_id="C_001",
        speaker_id="SPEAKER_01",
        session_id="SESSION_01",
        start_seconds=10.0,
        end_seconds=18.5,
        claim_text="It will allocate ₹100 crore to the NHS.",
        subject="it",
        predicate="will allocate",
        object="NHS",
        topic="healthcare",
        polarity="positive",
        quantity="₹100 crore",
        time_reference="2025/26",
        conditions=["if approved"],
        modality="planned",
        source_span="It will allocate ₹100 crore to the NHS",
        extraction_confidence=0.9,
    )

    norm = normalize_claim(claim, entity_aliases={"it": "Department of Health"}, reference_year=2026)

    assert norm.claim_text == claim.claim_text
    assert norm.source_span == claim.source_span
    assert norm.normalized_context is not None
    assert norm.normalized_context.resolved_subject == "Department of Health"
    assert norm.normalized_context.resolved_object == "National Health Service"
    assert norm.normalized_context.normalized_quantity == {
        "raw": "₹100 crore",
        "value": 1_000_000_000.0,
        "unit": "crore",
        "currency": "INR",
    }
    assert norm.normalized_context.temporal_bucket == "present"
    assert norm.normalized_context.normalized_time_reference == "FY2025-2026"
