"""LLM-based atomic claim extraction with Pydantic validation and source_span verification."""

from __future__ import annotations

import json
import os
import re
from typing import Any, Literal, Optional

import httpx
from pydantic import BaseModel, Field, ValidationError

from backend.app.claims.prompts import format_claim_extraction_prompt

Polarity = Literal["positive", "negative"]
Modality = Literal["asserted", "planned", "conditional", "hypothetical", "denied"]


class NormalizedContext(BaseModel):
    """Conservative normalisation metadata attached without altering verbatim claim fields."""

    resolved_subject: str
    resolved_object: str
    resolved_entities: dict[str, str] = Field(default_factory=dict)
    normalized_quantity: Optional[dict[str, Any]] = None
    temporal_bucket: Literal["past", "present", "future", "unspecified"] = "unspecified"
    normalized_time_reference: Optional[str] = None
    polarity_normalized: str
    modality_normalized: str
    conditions: list[str] = Field(default_factory=list)


class AtomicClaim(BaseModel):
    """Schema-constrained atomic claim extracted from a transcript segment."""

    claim_id: str = ""
    speaker_id: str
    session_id: str
    start_seconds: float = Field(..., ge=0.0)
    end_seconds: float = Field(..., ge=0.0)
    claim_text: str = Field(..., min_length=1)
    subject: str
    predicate: str
    object: str
    topic: str
    polarity: Polarity
    quantity: Optional[str] = None
    time_reference: Optional[str] = None
    conditions: list[str] = Field(default_factory=list)
    modality: Modality
    source_span: str = Field(..., min_length=1)
    extraction_confidence: float = Field(..., ge=0.0, le=1.0)
    normalized_context: Optional[NormalizedContext] = None


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.lower().split())


def verify_source_span(source_span: str, segment_text: str) -> bool:
    """Verify source_span is a non-empty verbatim substring (case/whitespace normalised)."""
    span_norm = _normalize_whitespace(source_span)
    seg_norm = _normalize_whitespace(segment_text)
    return bool(span_norm) and span_norm in seg_norm


def _strip_code_fences(raw: str) -> str:
    cleaned = raw.strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else cleaned


def _call_chat_completion(
    messages: list[dict[str, str]],
    api_base: str,
    api_key: str,
    model: str,
    timeout_seconds: float = 60.0,
) -> str:
    url = f"{api_base.rstrip('/')}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
    }
    with httpx.Client(timeout=timeout_seconds) as client:
        response = client.post(url, headers=headers, json=payload)
        response.raise_for_status()
        data = response.json()
    return data["choices"][0]["message"]["content"]


def _parse_and_validate_claims(
    raw_content: str,
    segment_text: str,
    session_id: str,
    speaker_id: str,
    start_seconds: float,
    end_seconds: float,
) -> list[AtomicClaim]:
    parsed = json.loads(_strip_code_fences(raw_content))
    if not isinstance(parsed, list):
        raise ValueError("Expected a JSON array of claims.")

    claims: list[AtomicClaim] = []
    for idx, item in enumerate(parsed, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Claim item at index {idx - 1} must be a JSON object.")

        item.setdefault("session_id", session_id)
        item.setdefault("speaker_id", speaker_id)
        item.setdefault("start_seconds", start_seconds)
        item.setdefault("end_seconds", end_seconds)

        claim = AtomicClaim.model_validate(item)
        if not verify_source_span(claim.source_span, segment_text):
            raise ValueError(
                f"source_span '{claim.source_span}' is not a verbatim substring of the segment."
            )
        if not claim.claim_id.strip():
            claim.claim_id = f"{session_id}_C_{idx:05d}"
        claims.append(claim)
    return claims


def extract_claims_from_segment(
    session_id: str,
    speaker_id: str,
    start_seconds: float,
    end_seconds: float,
    segment_text: str,
    api_base: Optional[str] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
) -> list[AtomicClaim]:
    """Extract and validate atomic claims from a transcript segment, retrying once on failure."""
    if not segment_text.strip():
        return []

    resolved_base = api_base or os.getenv("LLM_API_BASE", "http://localhost:11434/v1")
    resolved_key = api_key or os.getenv("LLM_API_KEY", "not-needed-for-local")
    resolved_model = model or os.getenv("LLM_MODEL", "qwen2.5:7b-instruct")

    system_prompt, user_prompt = format_claim_extraction_prompt(
        session_id=session_id,
        speaker_id=speaker_id,
        start_seconds=start_seconds,
        end_seconds=end_seconds,
        segment_text=segment_text,
    )
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    last_error: Optional[Exception] = None
    for attempt in range(2):
        raw_reply = _call_chat_completion(
            messages=messages,
            api_base=resolved_base,
            api_key=resolved_key,
            model=resolved_model,
        )
        try:
            return _parse_and_validate_claims(
                raw_content=raw_reply,
                segment_text=segment_text,
                session_id=session_id,
                speaker_id=speaker_id,
                start_seconds=start_seconds,
                end_seconds=end_seconds,
            )
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            last_error = exc
            if attempt == 0:
                messages.append({"role": "assistant", "content": raw_reply})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Validation failed: {exc}. "
                            "Fix the JSON output, ensure every source_span is an exact verbatim "
                            "substring of the transcript segment, and return ONLY a valid JSON array."
                        ),
                    }
                )

    raise ValueError(f"Claim extraction failed after retry: {last_error}")
