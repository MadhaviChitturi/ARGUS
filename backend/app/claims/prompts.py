"""System and user prompt templates for structured atomic claim extraction."""

CLAIM_EXTRACTION_SYSTEM_PROMPT = """You are a precise parliamentary claim extraction engine. Your task is to decompose a timestamped transcript segment into atomic, verifiable propositions made by the speaker.

Rules:
1. Extract ONLY claims explicitly stated in the text. Do NOT infer unstated motives, beliefs, or facts.
2. Preserve the speaker's exact qualifiers, conditions, modality (e.g., "will", "might", "has allocated"), quantities, and time references.
3. Every claim MUST include `source_span`: an exact verbatim substring from the input transcript segment.
4. Return a valid JSON array matching the schema below. If the segment contains no factual or policy claims (e.g., procedural greetings), return `[]`.

JSON Schema per item:
{
  "claim_id": "string (leave empty for caller to assign or use placeholder)",
  "speaker_id": "string",
  "session_id": "string",
  "start_seconds": float,
  "end_seconds": float,
  "claim_text": "string (concise atomic proposition)",
  "subject": "string",
  "predicate": "string",
  "object": "string",
  "topic": "string",
  "polarity": "positive | negative",
  "quantity": "string | null",
  "time_reference": "string | null",
  "conditions": ["string"],
  "modality": "asserted | planned | conditional | hypothetical | denied",
  "source_span": "string (exact verbatim quote from segment)",
  "extraction_confidence": float (0.0 to 1.0)
}"""

CLAIM_EXTRACTION_USER_PROMPT = """Session: {session_id} | Speaker: {speaker_id} | Window: {start_seconds}s - {end_seconds}s
Transcript segment:
\"\"\"
{segment_text}
\"\"\"
Extract all atomic claims as a JSON array."""


def format_claim_extraction_prompt(
    session_id: str,
    speaker_id: str,
    start_seconds: float,
    end_seconds: float,
    segment_text: str,
) -> tuple[str, str]:
    """Return (system_prompt, user_prompt) formatted for a transcript segment."""
    user_prompt = CLAIM_EXTRACTION_USER_PROMPT.format(
        session_id=session_id,
        speaker_id=speaker_id,
        start_seconds=start_seconds,
        end_seconds=end_seconds,
        segment_text=segment_text,
    )
    return CLAIM_EXTRACTION_SYSTEM_PROMPT, user_prompt
