"""Conservative claim normalisation for entities, quantities, and temporal scope."""

from __future__ import annotations

import re
from typing import Any, Literal, Optional

from backend.app.claims.extractor import AtomicClaim, NormalizedContext

DEFAULT_ABBREVIATIONS: dict[str, str] = {
    "uk": "United Kingdom",
    "u.k.": "United Kingdom",
    "nhs": "National Health Service",
    "hm": "His Majesty's",
    "gdp": "Gross Domestic Product",
    "obr": "Office for Budget Responsibility",
}

_MULTIPLIERS: dict[str, float] = {
    "thousand": 1_000.0,
    "million": 1_000_000.0,
    "billion": 1_000_000_000.0,
    "crore": 10_000_000.0,
    "lakh": 100_000.0,
}

_CURRENCY_SYMBOLS: dict[str, str] = {
    "£": "GBP",
    "$": "USD",
    "€": "EUR",
    "₹": "INR",
}


def _resolve_entity_text(
    text: str,
    aliases: dict[str, str],
    resolved_map: dict[str, str],
) -> str:
    stripped = text.strip()
    lowered = stripped.lower()
    if lowered in aliases:
        target = aliases[lowered]
        resolved_map[stripped] = target
        return target
    return stripped


def normalize_quantity(quantity: Optional[str]) -> Optional[dict[str, Any]]:
    """Parse numeric quantity, multiplier/unit, and currency conservatively."""
    if not quantity or not quantity.strip():
        return None

    raw = quantity.strip()
    currency = next((code for sym, code in _CURRENCY_SYMBOLS.items() if sym in raw), None)

    num_match = re.search(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?", raw)
    if not num_match:
        return {"raw": raw, "value": None, "unit": None, "currency": currency}

    base_val = float(num_match.group(0).replace(",", ""))
    lowered = raw.lower()

    multiplier = 1.0
    unit: Optional[str] = "%" if "%" in raw else None
    for word, factor in _MULTIPLIERS.items():
        if re.search(rf"\b{word}s?\b", lowered):
            multiplier = factor
            unit = word
            break

    return {
        "raw": raw,
        "value": base_val * multiplier,
        "unit": unit,
        "currency": currency,
    }


def classify_temporal_reference(
    time_reference: Optional[str],
    modality: str,
    reference_year: int = 2026,
) -> tuple[Literal["past", "present", "future", "unspecified"], Optional[str]]:
    """Classify temporal scope into past/present/future/unspecified and normalise fiscal years."""
    if not time_reference or not time_reference.strip():
        if modality == "planned":
            return "future", None
        return "unspecified", None

    raw = time_reference.strip()
    lowered = raw.lower()

    fy_match = re.search(r"(?:fy|financial year|fiscal year)?\s*(20\d{2})\s*[-/]\s*(\d{2,4})", lowered)
    normalized_ref = raw
    if fy_match:
        start_yr = int(fy_match.group(1))
        end_part = fy_match.group(2)
        end_yr = int(end_part) if len(end_part) == 4 else int(f"{str(start_yr)[:2]}{end_part}")
        normalized_ref = f"FY{start_yr}-{end_yr}"
        if end_yr < reference_year:
            return "past", normalized_ref
        if start_yr > reference_year:
            return "future", normalized_ref
        return "present", normalized_ref

    if any(tok in lowered for tok in ("last year", "previous", "prior", "former", "ago", "yesterday")):
        return "past", normalized_ref
    if any(tok in lowered for tok in ("next year", "upcoming", "future", "by 20", "will", "planned")):
        return "future", normalized_ref
    if any(tok in lowered for tok in ("current", "this year", "today", "now", "present")):
        return "present", normalized_ref

    year_match = re.search(r"\b(19\d{2}|20\d{2})\b", lowered)
    if year_match:
        yr = int(year_match.group(1))
        if yr < reference_year:
            return "past", str(yr)
        if yr > reference_year:
            return "future", str(yr)
        return "present", str(yr)

    return "unspecified", normalized_ref


def normalize_claim(
    claim: AtomicClaim,
    entity_aliases: Optional[dict[str, str]] = None,
    reference_year: int = 2026,
) -> AtomicClaim:
    """Attach NormalizedContext to a claim WITHOUT altering claim_text or source_span."""
    merged_aliases = {**DEFAULT_ABBREVIATIONS}
    if entity_aliases:
        merged_aliases.update({k.lower(): v for k, v in entity_aliases.items()})

    resolved_entities: dict[str, str] = {}
    resolved_subject = _resolve_entity_text(claim.subject, merged_aliases, resolved_entities)
    resolved_object = _resolve_entity_text(claim.object, merged_aliases, resolved_entities)

    temporal_bucket, norm_time = classify_temporal_reference(
        claim.time_reference, claim.modality, reference_year=reference_year
    )

    norm_ctx = NormalizedContext(
        resolved_subject=resolved_subject,
        resolved_object=resolved_object,
        resolved_entities=resolved_entities,
        normalized_quantity=normalize_quantity(claim.quantity),
        temporal_bucket=temporal_bucket,
        normalized_time_reference=norm_time,
        polarity_normalized=claim.polarity,
        modality_normalized=claim.modality,
        conditions=list(claim.conditions),
    )

    return claim.model_copy(update={"normalized_context": norm_ctx})
