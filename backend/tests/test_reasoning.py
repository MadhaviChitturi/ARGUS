"""Unit tests for hybrid NLI + LLM contradiction reasoning across all 5 labels."""

from __future__ import annotations

import json
from typing import Any

import pytest

from backend.app.claims.extractor import AtomicClaim
from backend.app.claims.normalizer import normalize_claim
from backend.app.reasoning.hybrid_reasoner import HybridReasoner
from backend.app.reasoning.nli_classifier import NLIResult


class _FakeNLI:
    def __init__(self, label: str = "neutral", p_contra: float = 0.2) -> None:
        self._res = NLIResult(
            label=label,  # type: ignore[arg-type]
            entailment=0.2,
            contradiction=p_contra,
            neutral=round(max(0.0, 0.8 - p_contra), 4),
            model_name="fake-deberta-nli",
        )

    def predict(self, premise: str, hypothesis: str) -> NLIResult:
        return self._res


def _make_claim(
    claim_id: str,
    text: str,
    session_id: str = "SESSION_01",
    time_ref: str = "FY 2025-26",
    confidence: float = 0.9,
) -> AtomicClaim:
    c = AtomicClaim(
        claim_id=claim_id,
        speaker_id="SPEAKER_01",
        session_id=session_id,
        start_seconds=10.0,
        end_seconds=18.0,
        claim_text=text,
        subject="government",
        predicate="allocated",
        object="project",
        topic="infrastructure",
        polarity="positive",
        time_reference=time_ref,
        modality="asserted",
        source_span=text,
        extraction_confidence=confidence,
    )
    return normalize_claim(c)


@pytest.mark.parametrize(
    ("label", "expected_display", "rationale"),
    [
        ("CONTRADICTION", "Potential Contradiction", "Opposite funding claims for the same period."),
        ("REVISION", "Revision / Position Change", "Speaker explicitly updated policy in later session."),
        ("CONSISTENT", "Consistent", "Phase 1 ₹100 crore is compatible with ₹150 crore total project."),
        ("CLARIFICATION", "Clarification", "Later statement narrows the earlier scope without conflict."),
        ("INSUFFICIENT_CONTEXT", "Insufficient Context", "Missing reporting window details."),
    ],
)
def test_hybrid_reasoner_all_five_labels(
    monkeypatch: pytest.MonkeyPatch,
    label: str,
    expected_display: str,
    rationale: str,
) -> None:
    claim_a = _make_claim("C_A", "Phase 1 received ₹100 crore.", session_id="SESSION_01")
    claim_b = _make_claim("C_B", "The entire project cost ₹150 crore.", session_id="SESSION_02")

    llm_response = json.dumps(
        {
            "relation_label": label,
            "rationale": rationale,
            "temporal_and_scope_check": "Checked scope and time period.",
            "assumptions": [],
            "evidence_span_a": claim_a.source_span,
            "evidence_span_b": claim_b.source_span,
            "confidence": 0.88,
        }
    )
    monkeypatch.setattr(
        "backend.app.reasoning.hybrid_reasoner._call_reasoning_llm",
        lambda **_: llm_response,
    )

    reasoner = HybridReasoner(nli_classifier=_FakeNLI(label="contradiction", p_contra=0.75))  # type: ignore[arg-type]
    finding = reasoner.compare_claims(claim_a, claim_b)

    assert finding.relation_label == label
    assert finding.display_label == expected_display
    assert finding.prompt_version == "reasoning_v1.0"
    assert "fake-deberta-nli" in finding.model_version
    assert finding.nli_scores.contradiction == 0.75


def test_low_extraction_confidence_abstains_conservatively(monkeypatch: pytest.MonkeyPatch) -> None:
    claim_a = _make_claim("C_A", "Funds were allocated.", confidence=0.35)
    claim_b = _make_claim("C_B", "No funds were allocated.", confidence=0.92)

    def should_not_call(**_: Any) -> str:
        raise AssertionError("LLM should not be called when extraction confidence is too low.")

    monkeypatch.setattr("backend.app.reasoning.hybrid_reasoner._call_reasoning_llm", should_not_call)

    reasoner = HybridReasoner(nli_classifier=_FakeNLI(), min_extraction_confidence=0.5)  # type: ignore[arg-type]
    finding = reasoner.compare_claims(claim_a, claim_b)

    assert finding.relation_label == "INSUFFICIENT_CONTEXT"
    assert finding.confidence == 0.0
