"""Hybrid NLI + contextual LLM contradiction and stance reasoning engine."""

from __future__ import annotations

import json
import os
import re
from typing import Any, Literal, Optional

import httpx
from pydantic import BaseModel, Field, ValidationError

from backend.app.claims.extractor import AtomicClaim
from backend.app.reasoning.nli_classifier import NLIClassifier, NLIResult
from backend.app.reasoning.prompts import format_reasoning_prompt

RelationLabel = Literal[
    "CONTRADICTION",
    "REVISION",
    "CONSISTENT",
    "CLARIFICATION",
    "INSUFFICIENT_CONTEXT",
]

PROMPT_VERSION = "reasoning_v1.0"

_DISPLAY_LABELS: dict[RelationLabel, str] = {
    "CONTRADICTION": "Potential Contradiction",
    "REVISION": "Revision / Position Change",
    "CONSISTENT": "Consistent",
    "CLARIFICATION": "Clarification",
    "INSUFFICIENT_CONTEXT": "Insufficient Context",
}


class _LLMReasoningPayload(BaseModel):
    relation_label: RelationLabel
    rationale: str
    temporal_and_scope_check: str
    assumptions: list[str] = Field(default_factory=list)
    evidence_span_a: str
    evidence_span_b: str
    confidence: float = Field(..., ge=0.0, le=1.0)


class ComparisonFinding(BaseModel):
    """Auditable comparison result for a pair of claims."""

    claim_a_id: str
    claim_b_id: str
    relation_label: RelationLabel
    display_label: str
    rationale: str
    temporal_and_scope_check: str
    assumptions: list[str] = Field(default_factory=list)
    evidence_span_a: str
    evidence_span_b: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    nli_scores: NLIResult
    model_version: str
    prompt_version: str = PROMPT_VERSION


def _strip_code_fences(raw: str) -> str:
    cleaned = raw.strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else cleaned


def _call_reasoning_llm(
    messages: list[dict[str, str]],
    api_base: str,
    api_key: str,
    model: str,
    timeout_seconds: float = 60.0,
) -> str:
    url = f"{api_base.rstrip('/')}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {"model": model, "messages": messages, "temperature": 0.0}
    with httpx.Client(timeout=timeout_seconds) as client:
        response = client.post(url, headers=headers, json=payload)
        response.raise_for_status()
        data = response.json()
    return data["choices"][0]["message"]["content"]


class HybridReasoner:
    """Combines DeBERTa NLI signal with contextual LLM reasoning and conservative guards."""

    def __init__(
        self,
        nli_classifier: Optional[NLIClassifier] = None,
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
        llm_model: Optional[str] = None,
        min_extraction_confidence: float = 0.5,
        min_contradiction_confidence: float = 0.55,
    ) -> None:
        self.nli_classifier = nli_classifier or NLIClassifier()
        self.api_base = api_base or os.getenv("LLM_API_BASE", "http://localhost:11434/v1")
        self.api_key = api_key or os.getenv("LLM_API_KEY", "not-needed-for-local")
        self.llm_model = llm_model or os.getenv("LLM_MODEL", "qwen2.5:7b-instruct")
        self.min_extraction_confidence = min_extraction_confidence
        self.min_contradiction_confidence = min_contradiction_confidence

    def compare_claims(self, claim_a: AtomicClaim, claim_b: AtomicClaim) -> ComparisonFinding:
        """Compare an earlier claim (A) and later claim (B) with conservative abstention."""
        nli_result = self.nli_classifier.predict(claim_a.claim_text, claim_b.claim_text)
        model_version = f"nli={nli_result.model_name}|llm={self.llm_model}"

        if (
            claim_a.extraction_confidence < self.min_extraction_confidence
            or claim_b.extraction_confidence < self.min_extraction_confidence
        ):
            return ComparisonFinding(
                claim_a_id=claim_a.claim_id,
                claim_b_id=claim_b.claim_id,
                relation_label="INSUFFICIENT_CONTEXT",
                display_label=_DISPLAY_LABELS["INSUFFICIENT_CONTEXT"],
                rationale=(
                    "Extraction confidence for one or both claims is below the conservative "
                    f"threshold ({self.min_extraction_confidence:.2f}); abstaining from comparison."
                ),
                temporal_and_scope_check="Skipped due to low extraction confidence.",
                assumptions=["Low extraction confidence may indicate incomplete transcript context."],
                evidence_span_a=claim_a.source_span,
                evidence_span_b=claim_b.source_span,
                confidence=0.0,
                nli_scores=nli_result,
                model_version=model_version,
                prompt_version=PROMPT_VERSION,
            )

        norm_a = claim_a.normalized_context.model_dump_json() if claim_a.normalized_context else "{}"
        norm_b = claim_b.normalized_context.model_dump_json() if claim_b.normalized_context else "{}"

        system_prompt, user_prompt = format_reasoning_prompt(
            nli_label=nli_result.label,
            p_entail=nli_result.entailment,
            p_contra=nli_result.contradiction,
            p_neutral=nli_result.neutral,
            time_a=f"{claim_a.start_seconds}s-{claim_a.end_seconds}s ({claim_a.time_reference or 'unspecified'})",
            session_a=claim_a.session_id,
            topic_a=claim_a.topic,
            claim_text_a=claim_a.claim_text,
            norm_a=norm_a,
            source_span_a=claim_a.source_span,
            time_b=f"{claim_b.start_seconds}s-{claim_b.end_seconds}s ({claim_b.time_reference or 'unspecified'})",
            session_b=claim_b.session_id,
            topic_b=claim_b.topic,
            claim_text_b=claim_b.claim_text,
            norm_b=norm_b,
            source_span_b=claim_b.source_span,
        )

        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        parsed: Optional[_LLMReasoningPayload] = None
        last_error: Optional[Exception] = None
        for attempt in range(2):
            raw_reply = _call_reasoning_llm(
                messages=messages,
                api_base=self.api_base,
                api_key=self.api_key,
                model=self.llm_model,
            )
            try:
                data = json.loads(_strip_code_fences(raw_reply))
                parsed = _LLMReasoningPayload.model_validate(data)
                break
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                last_error = exc
                if attempt == 0:
                    messages.append({"role": "assistant", "content": raw_reply})
                    messages.append(
                        {
                            "role": "user",
                            "content": f"Invalid JSON ({exc}). Return ONLY schema-valid JSON.",
                        }
                    )

        if parsed is None:
            raise ValueError(f"Hybrid reasoning failed after retry: {last_error}")

        label = parsed.relation_label
        assumptions = list(parsed.assumptions)
        if label == "CONTRADICTION" and parsed.confidence < self.min_contradiction_confidence:
            label = "INSUFFICIENT_CONTEXT"
            assumptions.append(
                f"Downgraded from CONTRADICTION because confidence {parsed.confidence:.2f} "
                f"< {self.min_contradiction_confidence:.2f}."
            )

        return ComparisonFinding(
            claim_a_id=claim_a.claim_id,
            claim_b_id=claim_b.claim_id,
            relation_label=label,
            display_label=_DISPLAY_LABELS[label],
            rationale=parsed.rationale,
            temporal_and_scope_check=parsed.temporal_and_scope_check,
            assumptions=assumptions,
            evidence_span_a=parsed.evidence_span_a,
            evidence_span_b=parsed.evidence_span_b,
            confidence=parsed.confidence,
            nli_scores=nli_result,
            model_version=model_version,
            prompt_version=PROMPT_VERSION,
        )
